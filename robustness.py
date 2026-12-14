"""Offline timestamp-error stress test with unchanged models and thresholds."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from src.evaluate import ROOT, write
from src.model import features, matrix, forward, decode
from src.decision import combine
from run import FOLDS, SEEDS
import numpy as np, csv


def main():
    z = np.load(ROOT / "data/windows.npz")
    x = z["x"]
    y = z["y"]
    d = z["drummer"]
    ids = z["track"]
    res = ROOT / "results"
    with (res / "gate_selection.csv").open() as f:
        ts = {
            (int(r["seed"]), int(r["fold"])): float(r["threshold"])
            for r in csv.DictReader(f)
        }
    rng = np.random.default_rng(202612)
    # One perturbation per physical onset, shared across overlapping windows.
    offsets = np.zeros((len(y), 17))
    for track in np.unique(ids):
        pos = np.where(ids == track)[0]
        offsets[pos] = np.lib.stride_tricks.sliding_window_view(
            rng.uniform(-1, 1, len(pos) + 16), 17
        )
    rows = []
    for jitter in [0, 5, 10, 15]:
        obs = x + jitter * np.diff(offsets, axis=1)
        target = y - jitter * offsets[:, -1]
        assert obs.min() > 0
        m, b = features(obs)
        X = matrix(b, "full")
        med = np.median(obs, axis=1)
        for seed in SEEDS:
            p = np.zeros(len(x))
            for fold, pair in enumerate(FOLDS, 1):
                te = np.isin(d, pair)
                W = np.load(res / f"full_f{fold}_s{seed}.npz")
                pred = decode(
                    forward(X[te], [W["p" + str(k)] for k in range(6)])[2], m[te]
                )
                p[te] = combine(pred, med[te], ts[seed, fold])
            for model, h in [("gate", p), ("med16", med)]:
                e = abs(h - target)
                rows.append(
                    dict(
                        jitter=jitter,
                        method=model,
                        seed=seed,
                        mae=e.mean(),
                        hit40=100 * (e <= 40).mean(),
                    )
                )
    write(res, "jitter", rows)


if __name__ == "__main__":
    main()
