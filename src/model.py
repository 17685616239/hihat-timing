"""Causal period features and two-hidden-layer regressor, in milliseconds."""

import numpy as np

LAGS = (1, 2, 3, 4, 5, 6, 7, 8)


def features(x):
    x = np.asarray(x, dtype=np.float64).reshape(-1, 16)
    m = np.median(x[:, -8:], axis=1)
    h = np.log(x / m[:, None]).clip(-2, 2)
    j = np.arange(1, 9)
    # A candidate repeats the interval p positions back. Compare only known pairs.
    a = h[:, -j]
    d = np.stack([abs(h[:, -8:] - h[:, 8 - p : 16 - p]).mean(1) for p in LAGS], axis=1)
    w = np.exp(-d / 0.15)
    blocks = {"raw": h, "dist": d, "vote": w * a}
    return m, blocks


def matrix(blocks, mode):
    keys = {
        "raw": ["raw"],
        "wide": ["raw"],
        "match": ["raw", "dist"],
        "full": ["raw", "dist", "vote"],
    }[mode]
    return np.column_stack([blocks[k] for k in keys]).astype("float32")


def forward(X, P):
    a = np.maximum(0, X @ P[0] + P[1])
    b = np.maximum(0, a @ P[2] + P[3])
    return a, b, (b @ P[4] + P[5]).ravel()


def decode(z, m):
    return np.maximum(40, m * np.exp(np.clip(z, -2, 2)))


def train(X, m, y, tr, va, seed, epochs=24, width=48):
    rng = np.random.default_rng(seed)
    w = [X.shape[1], width, 24, 1]
    P = []
    for i, j in zip(w, w[1:]):
        P.extend(
            [
                (rng.standard_normal((i, j)) * np.sqrt(2 / i)).astype("float32"),
                np.zeros(j, "f"),
            ]
        )
    P[-2] *= 0.1
    M = [np.zeros_like(p) for p in P]
    V = [np.zeros_like(p) for p in P]
    target = np.log(y / m).astype("float32")
    best = np.inf
    step = 0
    history = []
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        ids = rng.permutation(tr)
        for i in range(0, len(ids), 512):
            k = ids[i : i + 512]
            x = X[k]
            a, b, z = forward(x, P)
            err = z - target[k]
            g = (err / np.sqrt(err**2 + 0.03**2) / len(k))[:, None]
            db = (g @ P[4].T) * (b > 0)
            da = (db @ P[2].T) * (a > 0)
            gradients = (x.T @ da, da.sum(0), a.T @ db, db.sum(0), b.T @ g, g.sum(0))
            step += 1
            lr = 0.002 * (1 - 0.9**step) ** (-1) * np.sqrt(1 - 0.999**step)
            for p, u, v, r in zip(P, M, V, gradients):
                u *= 0.9
                u += 0.1 * r
                v *= 0.999
                v += 0.001 * r * r
                p -= lr * u / (np.sqrt(v) + 1e-8)
        pred = decode(forward(X[va], P)[2], m[va])
        score = np.mean(abs(pred - y[va]))
        history.append(score)
        if score < best:
            best = score
            best_epoch = epoch
            weights = [p.copy() for p in P]
    return weights, best_epoch, history


def inference(x, file):
    z = np.load(file)
    m, b = features(x)
    return decode(forward(matrix(b, "full"), [z["p" + str(i)] for i in range(6)])[2], m)
