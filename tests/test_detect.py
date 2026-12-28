import numpy as np
import torch

from telemetry.detect import detect, prune, runs, score, smooth, widen
from telemetry.model import AHEAD, Forecaster, futures, one_step


def test_runs_skips_single_points():
    m = np.array([1, 0, 1, 1, 0, 1, 1, 1], bool)
    assert runs(m) == [(2, 3), (5, 7)]


def test_widen():
    m = np.zeros(20, bool)
    m[[0, 10]] = True
    assert np.flatnonzero(widen(m, 2)).tolist() == [0, 1, 2, 8, 9, 10, 11, 12]


def test_finds_one_burst_and_nothing_in_noise():
    rng = np.random.default_rng(0)
    values = np.sin(np.arange(6000) / 50)
    errors = np.abs(rng.normal(0, 0.05, 6000))
    assert detect(errors, values) == []
    errors[4000:4100] += 1
    (a, b), = detect(errors, values)
    assert a <= 4000 and b >= 4100 and b - a < 700


def test_prune_drops_peaks_close_to_normal():
    e = np.full(50, 1.0)
    e[10:13], e[30:33] = 5.0, 1.05
    flagged = np.zeros(50, bool)
    flagged[10:13] = flagged[30:33] = True
    assert runs(prune(flagged, e, 1.0)) == [(10, 12)]


def test_score_counts_events():
    truth = [[100, 200], [500, 600]]
    assert score([(150, 160), (190, 250), (300, 310)], truth) == (1, 1, 1)
    assert score([], truth) == (0, 0, 2)


def test_smooth_replaces_the_start():
    s = smooth(np.r_[np.ones(250) * 9, np.ones(750)])
    assert np.ptp(s[:250]) == 0


def test_predictions_only_use_the_past():
    torch.manual_seed(0)
    x = np.random.default_rng(0).normal(size=(400, 3)).astype(np.float32)
    net = Forecaster(3)
    before = one_step(net, x)
    assert len(before) == 150  # steps 250 to 399
    x[330:] += 5
    after = one_step(net, x)
    # position i predicts step 250 + i, so step 330 itself must not change
    assert np.allclose(before[:81], after[:81], atol=1e-6)
    assert not np.allclose(before[81:], after[81:], atol=1e-3)


def test_futures_line_up():
    s = np.arange(50, dtype=np.float32)[:, None]
    f = futures(s)
    assert f.shape[1] == AHEAD and f[7, 0] == 7 and f[7, 9] == 16
