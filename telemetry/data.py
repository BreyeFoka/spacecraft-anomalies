"""SMAP and Curiosity telemetry with JPL's anomaly labels (Hundman et al., 2018).

JPL's own download link no longer works, so the arrays come from a Hugging Face copy of
the same archive. The labels come from JPL's repository.
"""
import ast
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DATA = Path(__file__).resolve().parent.parent / "data"
MIRROR = "https://huggingface.co/datasets/appleparan/telemanom/resolve/main/data/data"
LABELS = "https://raw.githubusercontent.com/khundman/telemanom/master/labeled_anomalies.csv"
JPL_RUN = "2018-05-19_15.00.10"
HISTORY = 250


def fetch(url, path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    tmp = path.with_suffix(".part")
    tmp.write_bytes(r.content)
    tmp.rename(path)


def load_labels():
    fetch(LABELS, DATA / "labeled_anomalies.csv")
    df = pd.read_csv(DATA / "labeled_anomalies.csv")
    df["anomaly_sequences"] = df.anomaly_sequences.map(ast.literal_eval)
    return df


def download():
    jobs = []
    for c in load_labels().chan_id.unique():
        jobs += [
            (f"{MIRROR}/train/{c}.npy", DATA / "train" / f"{c}.npy"),
            (f"{MIRROR}/test/{c}.npy", DATA / "test" / f"{c}.npy"),
            (f"{MIRROR}/{JPL_RUN}/y_hat/{c}.npy", DATA / "jpl_y_hat" / f"{c}.npy"),
        ]
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda j: fetch(*j), jobs))


def load(channel, split):
    """Array of (time, inputs). Column 0 is the telemetry value, the rest are command flags."""
    return np.load(DATA / split / f"{channel}.npy").astype(np.float32)
