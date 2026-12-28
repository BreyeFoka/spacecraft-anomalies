"""One small LSTM per channel that predicts the next values from the past.

JPL's version feeds a separate 250 step window for every prediction. Here the network reads
long chunks and predicts at every step after a 250 step warm-up, so each prediction still has
at least 250 steps of history but the work is shared. That makes it practical on a CPU.
"""
import numpy as np
import torch
from torch import nn

from .data import HISTORY

AHEAD = 10
TARGETS = 250  # predictions scored per chunk


class Forecaster(nn.Module):
    def __init__(self, inputs, hidden=80, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(inputs, hidden, 2, batch_first=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, AHEAD)

    def forward(self, x):
        """Predictions made after each step from the 250th on."""
        h, _ = self.lstm(x)
        return self.out(self.drop(h[:, HISTORY - 1 :]))


def futures(series):
    """futures(s)[i] holds the 10 telemetry values that start at step i."""
    return torch.from_numpy(
        np.lib.stride_tricks.sliding_window_view(series[:, 0], AHEAD).copy()
    )


def train(series, seed=0, steps=600, check=20, patience=8, batch=8):
    torch.manual_seed(seed)
    x, y = torch.from_numpy(series), futures(series)
    # the last 20% in time is held out and none of its values are seen in training
    cut = HISTORY + int(0.8 * (len(series) - HISTORY))
    n = min(TARGETS, cut - HISTORY - AHEAD)  # short channels get shorter chunks
    last_start = cut - HISTORY - n - AHEAD
    model = Forecaster(series.shape[1])
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    best, best_state, wait = np.inf, None, 0
    for step in range(1, steps + 1):
        model.train()
        starts = torch.randint(0, last_start + 1, (batch,)).tolist()
        xb = torch.stack([x[s : s + HISTORY + n - 1] for s in starts])
        yb = torch.stack([y[s + HISTORY : s + HISTORY + n] for s in starts])
        loss = nn.functional.mse_loss(model(xb), yb)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % check == 0:
            val = ((one_step(model, series[cut - HISTORY :]) - series[cut:, 0]) ** 2).mean()
            wait = 0 if val < 0.99 * best else wait + 1
            if val < best:
                best = float(val)
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, best


@torch.no_grad()
def one_step(model, series):
    """Prediction of every value from step 250 on, using only the steps before it."""
    model.eval()
    x = torch.from_numpy(series)
    return model(x[None, :-1])[0, :, 0].numpy()
