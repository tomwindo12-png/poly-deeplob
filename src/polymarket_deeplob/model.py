# Adapted from the original local DeepLOB/Trainer implementation.
# Algorithms retained; package imports and command-line entry points made portable.
"""Shared DeepLOB-inspired V0 model and deterministic masked preprocessing."""
from __future__ import annotations
import numpy as np
import torch
from torch import nn

NORMALIZATION = "prices_2p_minus1_sizes_log1p_div10_masked_v1"
CLASSES = ["DOWN", "FLAT", "UP"]


def transform_features(features, mask):
    """(..., T, 40) -> (..., 2, T, 40); no full-dataset fitted statistics."""
    x = np.asarray(features, dtype=np.float32).copy()
    m = np.asarray(mask, dtype=np.float32)
    if x.shape != m.shape or x.shape[-1] != 40:
        raise ValueError("Expected matching LOB and mask arrays with 40 features")
    if not np.isfinite(x).all() or not np.isfinite(m).all():
        raise ValueError("Nonfinite input")
    if np.any((m != 0) & (m != 1)) or np.any(x[..., 1::2] < 0):
        raise ValueError("Mask must be binary; sizes must be nonnegative")
    x[..., 0::2] = 2 * x[..., 0::2] - 1
    x[..., 1::2] = np.log1p(x[..., 1::2]) / 10.0
    x *= m
    return np.stack([x, m], axis=-3)


class DeepLOB(nn.Module):
    """Spatial convolutions -> temporal Inception -> LSTM -> horizon heads.

    Adaptation, not an exact reproduction of the equity DeepLOB paper:
    adds a presence-mask channel, preserves T, and predicts five horizons.
    """
    def __init__(self, horizons=5, channels=16, hidden=64):
        super().__init__()
        self.architecture = dict(horizons=horizons, channels=channels, hidden=hidden)
        def block(in_channels, kernel, stride=(1, 1), padding=(0, 0)):
            return [nn.Conv2d(in_channels, channels, kernel, stride=stride, padding=padding),
                    nn.LeakyReLU(0.01)]
        self.spatial = nn.Sequential(
            *block(2, (1, 2), (1, 2)),
            *block(channels, (3, 1), padding=(1, 0)),
            *block(channels, (1, 2), (1, 2)),
            *block(channels, (3, 1), padding=(1, 0)),
            *block(channels, (1, 10)),
        )
        self.branch3 = nn.Sequential(nn.Conv1d(channels, channels, 1), nn.LeakyReLU(0.01),
                                     nn.Conv1d(channels, channels, 3, padding=1), nn.LeakyReLU(0.01))
        self.branch5 = nn.Sequential(nn.Conv1d(channels, channels, 1), nn.LeakyReLU(0.01),
                                     nn.Conv1d(channels, channels, 5, padding=2), nn.LeakyReLU(0.01))
        self.branch_pool = nn.Sequential(nn.MaxPool1d(3, stride=1, padding=1),
                                        nn.Conv1d(channels, channels, 1), nn.LeakyReLU(0.01))
        self.lstm = nn.LSTM(channels * 3, hidden, batch_first=True)
        self.head = nn.Linear(hidden, horizons * 3)

    def forward(self, x):
        x = self.spatial(x).squeeze(-1)
        x = torch.cat([self.branch3(x), self.branch5(x), self.branch_pool(x)], dim=1)
        x, _ = self.lstm(x.transpose(1, 2))
        return self.head(x[:, -1]).reshape(-1, self.architecture["horizons"], 3)


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if ckpt.get("checkpoint_version") != 1 or ckpt.get("normalization") != NORMALIZATION:
        raise ValueError("Unsupported checkpoint or normalization version")
    if ckpt.get("classes") != CLASSES:
        raise ValueError("Checkpoint class order mismatch")
    if ckpt.get("config", {}).get("feature_version") != "lob_top10_mask_v1":
        raise ValueError("Checkpoint feature schema mismatch")
    model = DeepLOB(**ckpt["architecture"]).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    return model, ckpt
