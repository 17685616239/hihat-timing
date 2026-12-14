"""Checks on independent fold membership, saved weights and causal feature mapping."""

import csv, numpy as np
from pathlib import Path
from src.model import features, inference
from src.decision import choose, combine
from run import FOLDS, SEEDS
from demo import predict

p = Path(__file__).resolve().parent
z = np.load(p / "data/windows.npz")
d = z["drummer"]
x = z["x"]
y = z["y"]
t = z["time"]
assert x.shape == (114598, 16) and len(set(z["track"])) == 385
same = z["track"][1:] == z["track"][:-1]
assert np.allclose(np.diff(t)[same], y[:-1][same])
assert np.allclose(x[1:, -1][same], y[:-1][same])
assert len(set(sum(FOLDS, ()))) == 10
for i, f in enumerate(FOLDS):
    test = np.isin(d, f)
    valid = np.isin(d, FOLDS[(i + 1) % 5])
    train = ~(test | valid)
    assert not (test & valid).any() and len(set(d[train])) == 6
    for seed in SEEDS:
        w = p / f"results/full_f{i+1}_s{seed}.npz"
        v = np.load(w)
        assert np.array_equal(v["idx"], np.flatnonzero(test))
        assert np.allclose(inference(x[test][:25], w), v["pred"][:25], rtol=2e-5)
        assert int(v["epoch"]) == np.argmin(v["valid"]) + 1
        assert sum(v[f"p{k}"].size for k in range(6)) == 2785
a = np.array([[300.0, 150.0] * 8])
m, b = features(a)
assert m[0] == 225 and np.isclose(b["dist"][0, 0], np.log(2)) and b["dist"][0, 1] == 0
assert np.allclose(features(a * 2)[1]["vote"], b["vote"])
assert combine(np.array([300]), np.array([240]), 60)[0] == 240
assert choose(np.array([900]), np.array([200]), np.array([195]))[1] == np.inf
assert np.isclose(predict(x[22992])[3], 269.069, atol=0.01)
with (p / "results/gate_metrics.csv").open() as f:
    scores = list(csv.DictReader(f))
assert abs(np.mean([float(v["mae"]) for v in scores]) - 89.83) < 0.1
print(
    "PASS: window alignment, held-out drummers, model reload, period features, gate and report benchmark."
)

with (p / "results/transitions.csv").open() as f:
    transitions = list(csv.DictReader(f))
for seed in SEEDS:
    r = [t for t in transitions if int(t["seed"]) == seed]
    q = next(t for t in scores if int(t["seed"]) == seed)
    base = abs(np.median(x, axis=1) - y)
    assert np.isclose(
        sum(float(v["contribution_ms"]) for v in r), base.mean() - float(q["mae"])
    )
    counts = {v["change"]: int(v["n"]) for v in r}
    hit = (sum(base <= 40) + counts["gained"] - counts["lost"]) / len(y) * 100
    assert np.isclose(hit, float(q["hit40"]))
print("PASS: paired changes account for all mean errors and hit rates.")
