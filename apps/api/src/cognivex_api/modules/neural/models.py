"""PyTorch models: an LSTM forecaster and a tabular autoencoder.

These mirror the scratch versions in `cognivex_ml.nn`. PyTorch adds optimised kernels, the MPS
(Apple GPU) and CUDA backends, and a mature autograd. Training here runs on CPU because the
models are tiny: device transfer would cost more than it saves.
"""

import numpy as np
import torch
from torch import nn


class DemandLSTM(nn.Module):
    """Input: (batch, window, 1) scaled counts. Output: the next `horizon` days."""

    def __init__(self, hidden: int = 32, horizon: int = 7) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden, batch_first=True)
        self.head = nn.Linear(hidden, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h, _) = self.lstm(x)
        out: torch.Tensor = self.head(h[-1])
        return out


class AutoEncoder(nn.Module):
    """Compress to a 2-D bottleneck and reconstruct; reconstruction error = anomaly score.

    Pitfall found while building this: a plain autoencoder *extrapolates*. A fat-finger order
    (quantity 900) lies on the same value/quantity direction as normal orders, so it was
    reconstructed almost perfectly and ranked ~150th-1500th of 1,875. The fix is a **bounded
    decoder**: outputs are squashed to +/- `clip` robust units (3 * tanh(x / 3)), so extreme
    inputs *cannot* be reproduced and their error grows with how extreme they are.
    """

    def __init__(self, n_features: int, bottleneck: int = 2, clip: float = 3.0) -> None:
        super().__init__()
        self.clip = clip
        self.encoder = nn.Sequential(nn.Linear(n_features, 8), nn.ReLU(), nn.Linear(8, bottleneck))
        self.decoder = nn.Sequential(nn.Linear(bottleneck, 8), nn.ReLU(), nn.Linear(8, n_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.decoder(self.encoder(x))
        out: torch.Tensor = self.clip * torch.tanh(raw / self.clip)
        return out


def make_windows(series: np.ndarray, window: int, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    X, Y = [], []
    for start in range(len(series) - window - horizon + 1):
        X.append(series[start : start + window])
        Y.append(series[start + window : start + window + horizon])
    return np.array(X)[..., None], np.array(Y)
