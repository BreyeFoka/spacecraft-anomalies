"""Chart for the README."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import data
from .detect import smooth
from .evaluate import DOCS, lstm

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8a8a8a"
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED, "axes.titlelocation": "left", "axes.titleweight": "bold",
    "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID, "legend.frameon": False,
    "savefig.dpi": 160, "savefig.bbox": "tight"})


def channel(name, path, seed=0):
    labels = data.load_labels()
    truth = sum(labels[labels.chan_id == name].anomaly_sequences, [])
    v = data.load(name, "test")[:, 0]
    p = np.load(data.DATA / "predictions" / f"seed{seed}" / f"{name}.npy")
    h, t = data.HISTORY, np.arange(len(v))
    fig, (a, b) = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True, height_ratios=[2, 1])
    a.plot(t, v, color=GREY, lw=0.8, label="Telemetry")
    a.plot(t[h : h + len(p)], p, color=BLUE, lw=0.8, label="LSTM prediction")
    b.plot(t[h : h + len(p)], smooth(np.abs(p - v[h : h + len(p)])), color=INK, lw=1.2)
    for ax in (a, b):
        for i, (s, e) in enumerate(truth):
            ax.axvspan(s, e, color=ORANGE, alpha=0.25, lw=0, label="Labelled by JPL" if i == 0 else None)
        for i, (s, e) in enumerate(lstm(seed)(name)):
            ax.plot([s, e], [0, 0], transform=ax.get_xaxis_transform(), color=BLUE, lw=6,
                    solid_capstyle="butt", label="Flagged by the detector" if i == 0 else None)
        ax.grid(axis="y")
    a.set_title(f"Channel {name}")
    a.set_ylabel("Scaled value")
    b.set_ylabel("Smoothed error")
    b.set_xlabel("Time step")
    a.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.08), handlelength=1.4)
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    import sys

    name = sys.argv[1] if len(sys.argv) > 1 else "A-7"
    channel(name, DOCS / f"{name}.png")
