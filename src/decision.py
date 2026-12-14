"""Choose the disagreement threshold on validation data only."""

import numpy as np

GRID = (0, 10, 20, 30, 40, 60, 80, 120, 160, 240, 400, np.inf)


def combine(net, median, t):
    return np.where(abs(net - median) > t, net, median)


def choose(net, median, target):
    base = abs(median - target)
    options = []
    for t in GRID:
        e = abs(combine(net, median, t) - target)
        if (e <= 40).sum() >= (base <= 40).sum():
            options.append((e.mean(), t))
    return min(options)
