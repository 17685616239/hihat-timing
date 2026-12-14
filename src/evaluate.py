"""One prediction per target per seed. Aggregate metrics, not predictions."""

from pathlib import Path
import csv, numpy as np
from .decision import choose, combine
from .model import features, forward, matrix, decode

ROOT = Path(__file__).resolve().parents[1]


def write(folder, name, rows):
    with (folder / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def score(e):
    return np.array(
        [
            e.mean(),
            np.median(e),
            np.percentile(e, 90),
            *[(e <= t).mean() * 100 for t in [20, 40, 80]],
        ]
    )


def run_models(x, folder):
    from run import SEEDS

    m, b = features(x)
    preds = {
        k: v[None, :]
        for k, v in [
            ("last", x[:, -1]),
            ("med4", np.median(x[:, -4:], axis=1)),
            ("med8", m),
            ("med16", np.median(x, axis=1)),
            ("repeat", x[np.arange(len(x)), -1 - b["dist"].argmin(1)]),
        ]
    }
    for mode in ["raw", "wide", "match", "full"]:
        X = matrix(b, mode)
        preds[mode] = np.zeros((len(SEEDS), len(x)))
        for j, s in enumerate(SEEDS):
            seen = np.zeros(len(x))
            for f in range(1, 6):
                z = np.load(folder / f"{mode}_f{f}_s{s}.npz")
                te = z["idx"]
                preds[mode][j, te] = decode(
                    forward(X[te], [z["p" + str(k)] for k in range(6)])[2], m[te]
                )
                seen[te] += 1
            assert (seen == 1).all()
    return preds


def evaluate():
    from run import SEEDS, FOLDS

    out = ROOT / "results"
    z = np.load(ROOT / "data/windows.npz")
    x = z["x"]
    y = z["y"]
    d = z["drummer"]
    tid = z["track"]
    n = len(y)
    m, b = features(x)
    preds = run_models(x, out)
    lin = np.zeros(n)
    folds = []
    epochs = []
    for i, pair in enumerate(FOLDS):
        va = FOLDS[(i + 1) % 5]
        tr = ~np.isin(d, pair + va)
        te = np.isin(d, pair)
        X = np.column_stack((b["raw"], np.ones(n)))
        A = X[tr]
        v = np.log(y[tr] / m[tr])
        weights = np.linalg.solve(A.T @ A + np.diag([1.0] * 16 + [0.0]), A.T @ v)
        lin[te] = decode(X[te] @ weights, m[te])
        folds.append(
            dict(
                fold=i + 1,
                test=repr(pair),
                valid=repr(va),
                n_train=tr.sum(),
                n_valid=np.isin(d, va).sum(),
                n_test=te.sum(),
            )
        )
        for mode in ["raw", "wide", "match", "full"]:
            for s in SEEDS:
                q = np.load(out / f"{mode}_f{i+1}_s{s}.npz")
                assert np.array_equal(q["idx"], np.where(te)[0])
                assert np.allclose(
                    preds[mode][SEEDS.index(s), te], q["pred"], rtol=1e-5
                )
                epochs.append(
                    dict(
                        mode=mode,
                        seed=s,
                        fold=i + 1,
                        best_epoch=int(q["epoch"]),
                        val_mae=q["valid"].min(),
                    )
                )
    write(out, "folds", folds)
    write(out, "epochs", epochs)
    preds["ridge"] = lin[None, :]
    mad = np.median(abs(x[:, -8:] - m[:, None]), 1) / m
    preds["switch"] = np.where(mad < 0.1, m, preds["full"])
    err = {k: abs(p - y) for k, p in preds.items()}
    labels = ["mae", "medae", "p90", "hit20", "hit40", "hit80"]
    rows = []
    scores = []
    for k, e in err.items():
        u = np.stack([score(t) for t in e])
        rows.append(
            dict(
                method=k,
                **dict(zip(labels, u.mean(0))),
                sd_mae=u[:, 0].std(ddof=1) if len(u) > 1 else 0,
                sd_hit40=u[:, 4].std(ddof=1) if len(u) > 1 else 0,
            )
        )
        for j, v in enumerate(u):
            scores.append(
                dict(
                    method=k,
                    seed=SEEDS[j] if len(u) > 1 else "-",
                    **dict(zip(labels, v)),
                )
            )
    write(out, "metrics", rows)
    write(out, "seeds", scores)
    groups = []
    for label, mask in [(f"D{i}", d == i) for i in range(1, 11)] + [
        ("short", y <= 1000),
        ("long", y > 1000),
        ("steady", mad < 0.1),
        ("variable", mad >= 0.1),
        ("all", y > 0),
    ]:
        r = dict(group=label, n=mask.sum(), tracks=len(set(tid[mask])))
        for k in ["med8", "med16", "raw", "full", "switch"]:
            e = err[k][:, mask]
            r[k + "_mae"] = e.mean()
            r[k + "_hit40"] = (e <= 40).mean() * 100
        groups.append(r)
    write(out, "groups", groups)
    # Matched cluster resampling, each drummer receives equal weight.
    rng = np.random.default_rng(2026)
    ids = rng.integers(0, 10, (20000, 10))
    boot = []
    for key in ["mae", "hit40"]:
        for name in ["med8", "med16", "raw", "match", "wide", "ridge"]:
            u = np.array(
                [
                    [
                        (
                            err[k][:, d == i].mean()
                            if key == "mae"
                            else (err[k][:, d == i] <= 40).mean() * 100
                        )
                        for k in ["full", name]
                    ]
                    for i in range(1, 11)
                ]
            )
            diff = u[:, 0] - u[:, 1]
            q = np.quantile(diff[ids].mean(1), [0.025, 0.975])
            boot.append(
                dict(
                    stat=key,
                    ref=name,
                    full_macro=u[:, 0].mean(),
                    ref_macro=u[:, 1].mean(),
                    difference=diff.mean(),
                    low=q[0],
                    high=q[1],
                    wins=int(((diff < 0) if key == "mae" else (diff > 0)).sum()),
                )
            )
    write(out, "paired", boot)
    # A gate sweep is exploratory, not a separately validated network.
    sweep = []
    for t in [
        0,
        0.03,
        0.05,
        0.075,
        0.10,
        0.125,
        0.15,
        0.20,
        0.25,
        0.30,
        0.40,
        0.50,
        1.0,
    ]:
        e = np.where(mad < t, err["med8"], err["full"])
        sweep.append(
            dict(
                threshold=t,
                fraction_median=(mad < t).mean(),
                mae=e.mean(),
                hit40=(e <= 40).mean() * 100,
            )
        )
    write(out, "switch", sweep)
    # Compare the two predictors on all allowed time tolerances.
    write(
        out,
        "tolerance",
        [
            dict(
                t_ms=t,
                **{
                    k: 100 * (err[k] <= t).mean()
                    for k in ["med16", "raw", "full", "med8"]
                },
            )
            for t in range(0, 201, 2)
        ],
    )
    # Choose between a periodic correction and the 16-interval median.
    # For each fold/seed tune only on validation performers, with a baseline constraint.
    predgate = np.zeros_like(preds["full"])
    selections = []
    med16 = preds["med16"][0]
    for j, s in enumerate(SEEDS):
        for i, pair in enumerate(FOLDS):
            va = np.isin(d, FOLDS[(i + 1) % 5])
            te = np.isin(d, pair)
            Z = np.load(out / f"full_f{i+1}_s{s}.npz")
            vpred = decode(
                forward(matrix(b, "full")[va], [Z["p" + str(k)] for k in range(6)])[2],
                m[va],
            )
            valid_loss, T = choose(vpred, med16[va], y[va])
            predgate[j, te] = combine(preds["full"][j, te], med16[te], T)
            selections.append(
                dict(seed=s, fold=i + 1, threshold=T, valid_mae=valid_loss)
            )
    write(out, "gate_selection", selections)
    write(
        out,
        "gate_metrics",
        [
            dict(seed=s, **dict(zip(labels, score(abs(predgate[j] - y)))))
            for j, s in enumerate(SEEDS)
        ],
    )
    # Apply identical selection to the ablations; assess feature value after gating.
    controls = []
    for mode in ["raw", "wide", "match"]:
        X = matrix(b, mode)
        for j, s in enumerate(SEEDS):
            res = np.zeros(len(y))
            ths = []
            for i, pair in enumerate(FOLDS):
                va = np.isin(d, FOLDS[(i + 1) % 5])
                te = np.isin(d, pair)
                Z = np.load(out / f"{mode}_f{i+1}_s{s}.npz")
                vp = decode(
                    forward(X[va], [Z["p" + str(k)] for k in range(6)])[2], m[va]
                )
                _, T = choose(vp, med16[va], y[va])
                ths.append(T)
                res[te] = combine(preds[mode][j, te], med16[te], T)
            controls.append(
                dict(
                    model=mode,
                    seed=s,
                    thresholds=repr(ths),
                    **dict(zip(labels, score(abs(res - y)))),
                )
            )
    write(out, "gate_controls", controls)
    ge = abs(predgate - y)
    delta = (ge - err["med16"]).mean(0)
    combo = predgate != med16
    parts = []
    for lab, mask in [(f"D{i}", d == i) for i in range(1, 11)] + [
        ("short", y <= 1000),
        ("long", y > 1000),
        ("all", y > 0),
    ]:
        parts.append(
            dict(
                group=lab,
                n=mask.sum(),
                mae=ge[:, mask].mean(),
                hit40=(ge[:, mask] <= 40).mean() * 100,
                net_pct=combo[:, mask].mean() * 100,
                diff=delta[mask].mean(),
                delta_hit=(
                    (ge[:, mask] <= 40).mean() - (err["med16"][:, mask] <= 40).mean()
                )
                * 100,
            )
        )
    write(out, "gate_groups", parts)
    write(
        out,
        "gate_bootstrap",
        [
            dict(
                stat=k,
                mean=(v := np.array([p[k] for p in parts[:10]])).mean(),
                low=np.percentile(v[ids].mean(1), 2.5),
                high=np.percentile(v[ids].mean(1), 97.5),
            )
            for k in ["diff", "delta_hit"]
        ],
    )
    write(
        out,
        "gate_tolerance",
        [dict(t_ms=t, gate=100 * (ge <= t).mean()) for t in range(0, 201, 2)],
    )
    write(
        out,
        "gate_changes",
        [
            dict(
                group=lab,
                n3=mask.sum(),
                median_mae=np.broadcast_to(err["med16"], ge.shape)[mask].mean(),
                net_mae=err["full"][mask].mean(),
                gate_mae=ge[mask].mean(),
                median_hit40=(
                    np.broadcast_to(err["med16"], ge.shape)[mask] <= 40
                ).mean()
                * 100,
                gate_hit40=(ge[mask] <= 40).mean() * 100,
            )
            for lab, mask in [("net", combo), ("median", ~combo)]
        ],
    )
    # Representative cases near the chosen quantiles of signed change on switched events.
    cases = []
    use = np.where(combo[0] & (y <= 1000) & (x.max(1) <= 1000))[0]
    diff = ge[0, use] - err["med16"][0, use]
    for q in [0.1, 0.5, 0.9]:
        h = np.argmin(abs(diff - np.quantile(diff, q)))
        i = use[h]
        cases.append(
            dict(
                quantile=q,
                row=i,
                track=tid[i],
                event=z["idx"][i],
                target_ms=y[i],
                median=med16[i],
                net=preds["full"][0, i],
                change=diff[h],
                history=" ".join("%.2f" % v for v in x[i]),
            )
        )
    write(out, "cases", cases)
    # Deterministic illustration: first clear long/short motif satisfying stated tolerances.
    mask = (
        (b["dist"][:, 1] < 0.09)
        & (b["dist"][:, 0] > 0.45)
        & (x[:, -1] < 800)
        & (x[:, -2] < 800)
    )
    i = np.where(mask)[0][0]
    write(
        out,
        "example",
        [
            dict(
                row=i,
                track=tid[i],
                event=z["idx"][i],
                current_ms=z["time"][i],
                history=" ".join("%.3f" % v for v in x[i]),
                truth=y[i],
                **{k: v[0, i] for k, v in preds.items()},
            )
        ],
    )
    print("Wrote tables to", out)


if __name__ == "__main__":
    evaluate()
