"""Run from the package root. Exact splits are by drummer, never by window."""

import os

for k in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[k] = "1"
import numpy as np
from pathlib import Path
from src.model import features, matrix, train, forward, decode
import csv, argparse, time
from concurrent.futures import ProcessPoolExecutor

ROOT = Path(__file__).resolve().parent
FOLDS = [(8, 4), (1, 9), (5, 10), (7, 3), (2, 6)]
SEEDS = [11, 29, 47]


def fit_job(args):
    fold, mode, seed, epochs, folder = args
    z = np.load(ROOT / "data/windows.npz")
    x = z["x"]
    y = z["y"]
    d = z["drummer"]
    te = np.nonzero(np.isin(d, FOLDS[fold]))[0]
    va = np.nonzero(np.isin(d, FOLDS[(fold + 1) % 5]))[0]
    tr = np.nonzero(~np.isin(d, FOLDS[fold] + FOLDS[(fold + 1) % 5]))[0]
    m, blocks = features(x)
    X = matrix(blocks, mode)
    W, ep, hist = train(X, m, y, tr, va, seed, epochs, 67 if mode == "wide" else 48)
    p = decode(forward(X[te], W)[2], m[te])
    file = folder / f"{mode}_f{fold+1}_s{seed}.npz"
    np.savez_compressed(
        file,
        idx=te,
        pred=p,
        epoch=ep,
        valid=hist,
        **{"p" + str(i): v for i, v in enumerate(W)},
    )
    print(file.name, ep, round(np.mean(abs(p - y[te])), 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument(
        "--quick", action="store_true", help="Tiny smoke test; writes only to smoke/"
    )
    a = parser.parse_args()
    folder = ROOT / ("smoke" if a.quick else "results")
    folder.mkdir(exist_ok=True)
    if not (ROOT / "data/windows.npz").is_file():
        from fetch_data import ensure_data

        ensure_data()
        from src.prepare import extract

        extract()
    jobs = [
        (i, mode, s, 2 if a.quick else 24, folder)
        for s in (SEEDS[:1] if a.quick else SEEDS)
        for mode in (["full"] if a.quick else ["full", "raw", "match", "wide"])
        for i in range(1 if a.quick else 5)
    ]
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        list(pool.map(fit_job, jobs))
    if not a.quick:
        from src.evaluate import evaluate

        evaluate()
