"""Score the LSTM against simpler detectors on the same labels, with the same rules."""
import numpy as np
import pandas as pd

from . import data
from .detect import detect, runs, score, widen

DOCS = data.DATA.parent / "docs"


def from_predictions(predicted, values):
    """Predictions start at step 250. Returns ranges as positions in the test data."""
    h = data.HISTORY
    n = min(len(predicted), len(values) - h)
    real = values[h : h + n]
    return [(a + h, b + h) for a, b in detect(np.abs(predicted[:n] - real), real)]


def out_of_range(channel, margin=0.05):
    """No learning: flag values outside the range seen in training."""
    train, test = data.load(channel, "train")[:, 0], data.load(channel, "test")[:, 0]
    pad = margin * max(np.ptp(train), 0.1)
    outside = (test < train.min() - pad) | (test > train.max() + pad)
    return runs(widen(outside, 100)) if outside.any() else []


def last_value(channel):
    """The next value is the current one."""
    v = data.load(channel, "test")[:, 0]
    return from_predictions(v[data.HISTORY - 1 : -1], v)


def lstm(seed):
    def f(channel):
        p = np.load(data.DATA / "predictions" / f"seed{seed}" / f"{channel}.npy")
        return from_predictions(p, data.load(channel, "test")[:, 0])

    return f


def jpl(channel):
    p = np.load(data.DATA / "jpl_y_hat" / f"{channel}.npy").ravel()
    return from_predictions(p, data.load(channel, "test")[:, 0])


def table(methods):
    rows = []
    labels = data.load_labels()
    for name, f in methods.items():
        found = {c: f(c) for c in labels.chan_id.unique()}
        for r in labels.itertuples():
            tp, fp, fn = score(found[r.chan_id], r.anomaly_sequences)
            flagged = sum(b - a + 1 for a, b in found[r.chan_id])
            rows.append((name, r.spacecraft, r.chan_id, tp, fp, fn, flagged, r.num_values))
    cols = ["method", "spacecraft", "channel", "tp", "fp", "fn", "flagged", "points"]
    return pd.DataFrame(rows, columns=cols)


def summary(df, by):
    t = df.groupby(by, sort=False)[["tp", "fp", "fn", "flagged", "points"]].sum()
    t["precision"] = t.tp / (t.tp + t.fp)
    t["recall"] = t.tp / (t.tp + t.fn)
    t["f1"] = 2 * t.tp / (2 * t.tp + t.fp + t.fn)
    t["share_flagged"] = t.flagged / t.points
    return t.drop(columns=["flagged", "points"]).round(3)


def main():
    seeds = sorted((data.DATA / "predictions").glob("seed*"))
    methods = {f"LSTM seed {p.name[4:]}": lstm(p.name[4:]) for p in seeds}
    methods |= {"JPL's 2018 LSTM": jpl, "Last value": last_value, "Out of range": out_of_range}
    df = table(methods)
    DOCS.mkdir(exist_ok=True)
    df.to_csv(DOCS / "channels.csv", index=False)
    total = summary(df, "method")
    total.to_csv(DOCS / "results.csv")
    print(total, "\n")
    print(summary(df, ["method", "spacecraft"]))


if __name__ == "__main__":
    main()
