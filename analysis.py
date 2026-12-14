"""Paired outcomes of the gate and a control using only recent dispersion."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from pathlib import Path
import csv, numpy as np
from src.model import matrix, features, forward, decode
from src.evaluate import write
from src.decision import combine
from run import FOLDS, SEEDS

root = Path(__file__).resolve().parent


def main():
    data = np.load(root / "data/windows.npz")
    x, y, dr = data["x"], data["y"], data["drummer"]
    med = np.median(x, axis=1)
    m, blocks = features(x)
    X = matrix(blocks, "full")
    dispersion = np.median(abs(x - med[:, None]), axis=1) / med
    out = root / "results"
    with (out / "gate_selection.csv").open() as f:
        thresholds = {
            (int(r["seed"]), int(r["fold"])): float(r["threshold"])
            for r in csv.DictReader(f)
        }
    pairs = []
    stats = []
    extra = []
    for seed in SEEDS:
        net = np.zeros(len(y))
        gate = np.zeros_like(net)
        control = np.zeros_like(net)
        for i, group in enumerate(FOLDS):
            te = np.isin(dr, group)
            va = np.isin(dr, FOLDS[(i + 1) % 5])
            w = np.load(out / f"full_f{i+1}_s{seed}.npz")
            p = decode(forward(X, [w[f"p{k}"] for k in range(6)])[2], m)
            net[te] = p[te]
            gate[te] = combine(net[te], med[te], thresholds[seed, i + 1])
            candidates = []
            for r in [
                0,
                0.01,
                0.02,
                0.03,
                0.05,
                0.075,
                0.1,
                0.125,
                0.15,
                0.20,
                0.25,
                0.30,
                0.40,
                0.50,
                1,
                np.inf,
            ]:
                ve = abs(np.where(dispersion[va] > r, p[va], med[va]) - y[va])
                if (ve <= 40).sum() >= (abs(med[va] - y[va]) <= 40).sum():
                    candidates.append((ve.mean(), r))
            _, r = min(candidates)
            control[te] = np.where(dispersion[te] > r, p[te], med[te])
            extra.append(dict(seed=seed, fold=i + 1, cutoff=r))
        a = abs(med - y)
        g = abs(gate - y)
        sw = gate != med
        for k, mask in [
            ("both", (a <= 40) & (g <= 40)),
            ("gained", (a > 40) & (g <= 40)),
            ("lost", (a <= 40) & (g > 40)),
            ("neither", (a > 40) & (g > 40)),
        ]:
            u = mask & sw
            pairs.append(
                dict(
                    seed=seed,
                    change=k,
                    n=int(u.sum()),
                    contribution_ms=float((a[u] - g[u]).sum() / len(y)),
                    base_mae=a[u].mean() if u.any() else 0,
                    gate_mae=g[u].mean() if u.any() else 0,
                )
            )
        for name, p in [
            ("med16", med),
            ("net", net),
            ("gate", gate),
            ("dispersion", control),
        ]:
            e = abs(p - y)
            stats.append(
                dict(
                    seed=seed,
                    method=name,
                    mae=e.mean(),
                    hit40=100 * (e <= 40).mean(),
                    use_net=100 * (med != p).mean(),
                    over200=100 * (e > 200).mean(),
                    over500=100 * (e > 500).mean(),
                )
            )
    write(out, "transitions", pairs)
    write(out, "control", stats)
    write(out, "control_thresholds", extra)


if __name__ == "__main__":
    main()
