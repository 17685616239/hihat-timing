"""Read one chronological 16-gap history and output a prediction, all in ms."""

import csv, argparse, numpy as np
from src.model import inference
from pathlib import Path

base = Path(__file__).resolve().parent


def predict(x, fold=2, seed=11):
    x = np.asarray(x, dtype=float)
    if x.shape != (16,) or not np.isfinite(x).all() or x.min() < 40:
        raise ValueError("Supply 16 finite inter-onset gaps >= 40 ms, oldest first.")
    med = np.median(x)
    net = inference(x, base / f"results/full_f{fold}_s{seed}.npz")[0]
    with (base / "results/gate_selection.csv").open() as f:
        T = next(
            float(r["threshold"])
            for r in csv.DictReader(f)
            if int(r["fold"]) == fold and int(r["seed"]) == seed
        )
    return float(med), float(net), T, float(net if abs(net - med) > T else med)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fold", type=int, default=2, choices=range(1, 6))
    p.add_argument("--seed", type=int, choices=[11, 29, 47], default=11)
    p.add_argument(
        "--gaps", type=float, nargs=16, help="16 consecutive onset intervals in ms"
    )
    a = p.parse_args()
    g = a.gaps if a.gaps else np.load(base / "data/windows.npz")["x"][22992]
    print(
        "Median = %.3f ms | Network = %.3f ms | Threshold = %.0f ms | Final = %.3f ms"
        % predict(g, a.fold, a.seed)
    )
