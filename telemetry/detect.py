"""Turn prediction errors into anomalies, following section 3.2 and 3.3 of Hundman et al.

There is no fixed threshold. In each window the threshold is the one that removes the most
mean and spread from the errors while flagging the fewest points and sequences.
"""
import numpy as np
import pandas as pd

BATCH = 70  # new points handled per step
WINDOW = 30  # batches of history per step
BUFFER = 100  # points added on each side of a flagged error
PRUNE = 0.13  # smallest relative drop that separates an anomaly from the rest
SPAN = 105  # smoothing, 5% of the window
HISTORY = 250


def smooth(errors):
    s = pd.Series(errors).ewm(span=SPAN).mean().to_numpy().copy()
    s[:HISTORY] = s[: 2 * HISTORY].mean()
    return s


def runs(mask):
    """(first, last) of every run of True longer than one point."""
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2]) if b - a > 1]


def widen(mask, n):
    c = np.cumsum(np.r_[np.zeros(n + 1, int), mask, np.zeros(n, int)])
    return c[2 * n + 1:] - c[: len(mask)] > 0


def find_threshold(e, mean, sd):
    best, eps = -np.inf, mean + 12 * sd
    if sd == 0:
        return eps
    for z in np.arange(2.5, 12, 0.5):
        t = mean + z * sd
        above = e >= t
        if not above.any():
            continue
        rest = e[~above]
        flagged = widen(above, BUFFER - 1)
        n_seq, n = len(runs(flagged)), flagged.sum()
        gain = (mean - rest.mean()) / mean + (sd - rest.std()) / sd
        score = gain / (n_seq**2 + n)
        if score >= best and n_seq <= 5 and n < 0.5 * len(e):
            best, eps = score, t
    return eps


def prune(flagged, e, highest_normal):
    """Drop sequences whose peak is not clearly above the next highest one."""
    seqs = runs(flagged)
    peaks = np.array([e[a : b + 1].max() for a, b in seqs])
    order = np.argsort(-peaks)
    ladder = np.r_[peaks[order], highest_normal]
    drops = (ladder[:-1] - ladder[1:]) / ladder[:-1]
    big = np.flatnonzero(drops >= PRUNE)
    keep = order[: big[-1] + 1] if len(big) else []
    out = np.zeros_like(flagged)
    for i in keep:
        out[seqs[i][0] : seqs[i][1] + 1] = True
    return out


def detect(errors, values):
    """Anomalous (start, end) ranges, as positions in `errors`."""
    s, n = smooth(errors), len(errors)
    window = WINDOW
    while n < BATCH * window:
        window -= 1
    steps = (n - BATCH * window) // BATCH
    skip = 0 if n < 1800 else HISTORY if n < 2500 else 2 * HISTORY
    found = np.zeros(n, bool)

    for i in range(steps + 1):
        a = i * BATCH
        b = n if i == steps else a + window * BATCH
        e, v = s[a:b], values[a:b]
        mean, sd = e.mean(), e.std()
        spread = np.subtract(*np.percentile(v, [95, 5]))
        too_small = sd <= 0.05 * v.std() and e.max() <= 0.05 * spread
        if too_small or e.max() <= 0.05:
            continue
        # only the newest points are decided on, except in the first window
        fresh = np.arange(b - a) >= (skip if i == 0 else b - a - BATCH)
        new = np.zeros(b - a, bool)
        for side in (e, 2 * mean - e):  # unusually high errors, then unusually low
            eps = find_threshold(side, mean, sd)
            above = (side >= eps) & (side > 0.05 * spread)
            flagged = widen(above, BUFFER) & fresh
            if runs(flagged):
                normal = side[~(flagged | found[a:b])]
                new |= prune(flagged, side, normal.max())
        found[a:b] |= new
    return runs(found)


def score(found, truth):
    """Event counts (tp, fp, fn): one overlapping point is enough for a match."""
    matched, fp = set(), 0
    for a, b in found:
        touching = [i for i, (c, d) in enumerate(truth) if a <= d and c <= b]
        if touching:
            matched.add(touching[0])  # as in JPL's code, a detection earns one label
        else:
            fp += 1
    return len(matched), fp, len(truth) - len(matched)
