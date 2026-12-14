"""Transfer the frozen hi-hat model to ride bow, bell and edge (51/53/59)."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import csv, numpy as np
from src.prepare import extract, ROOT
from src.model import features, matrix, decode, forward
from src.decision import combine
from src.evaluate import write, score
from run import SEEDS, FOLDS


def main():
    path = ROOT / "data/ride_windows.npz"
    if not path.exists():
        extract(True)
    z = np.load(path)
    d = z["drummer"]
    x = z["x"]
    y = z["y"]
    res = ROOT / "results"
    m, b = features(x)
    X = matrix(b, "full")
    med = np.median(x, axis=1)
    with (res / "gate_selection.csv").open() as f:
        ts = {
            (int(r["seed"]), int(r["fold"])): float(r["threshold"])
            for r in csv.DictReader(f)
        }
    rows = []
    for seed in SEEDS:
        pred = np.zeros(len(x))
        gate = np.zeros(len(x))
        seen = np.zeros(len(x))
        for fold, pair in enumerate(FOLDS, 1):
            te = np.isin(d, pair)
            W = np.load(res / f"full_f{fold}_s{seed}.npz")
            pred[te] = decode(
                forward(X[te], [W["p" + str(k)] for k in range(6)])[2], m[te]
            )
            gate[te] = combine(pred[te], med[te], ts[seed, fold])
            seen[te] += 1
        assert (seen == 1).all()
        for k, v in [("med16", med), ("full", pred), ("gate", gate)]:
            e = abs(v - y)
            rows.append(
                dict(
                    seed=seed,
                    method=k,
                    windows=len(y),
                    tracks=len(set(z["track"])),
                    drummers=len(set(d)),
                    mae=e.mean(),
                    hit40=(e <= 40).mean() * 100,
                    p90=np.percentile(e, 90),
                )
            )
    write(res, "transfer", rows)


if __name__ == "__main__":
    main()
