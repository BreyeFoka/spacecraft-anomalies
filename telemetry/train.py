"""Train every channel in parallel and save the predictions on the test data."""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

from . import data, model


def run(channel, seed):
    out = data.DATA / "predictions" / f"seed{seed}" / f"{channel}.npy"
    if out.exists():
        return channel, None
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)  # three times faster on a CPU
    net, val = model.train(data.load(channel, "train"), seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, model.one_step(net, data.load(channel, "test")))
    return channel, val


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    data.download()
    channels = data.load_labels().chan_id.unique()
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = [pool.submit(run, c, a.seed) for c in channels]
        for i, j in enumerate(as_completed(jobs), 1):
            c, val = j.result()
            print(f"{i}/{len(jobs)} {c} val {val} {time.time() - t0:.0f}s", flush=True)
