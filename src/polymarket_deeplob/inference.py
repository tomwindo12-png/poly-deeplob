"""Offline inference on one raw top-10 window (no network or trading)."""
from pathlib import Path

import numpy as np
import torch

from .model import CLASSES, load_checkpoint, transform_features


def predict_window(checkpoint, window, device="cpu"):
    """Return five class distributions from an NPZ with features/mask [T,40]."""
    model, metadata = load_checkpoint(checkpoint, device=device)
    history = metadata["config"]["history"]
    with np.load(Path(window), allow_pickle=False) as data:
        if set(data.files) != {"features", "mask"}:
            raise ValueError("Window NPZ must contain exactly features and mask")
        features, mask = data["features"], data["mask"]
    if features.shape != (history, 40) or mask.shape != features.shape:
        raise ValueError(f"Expected features/mask shape ({history}, 40)")
    values = transform_features(features, mask)
    with torch.inference_mode():
        probabilities = model(torch.from_numpy(values[None]).to(device)).softmax(-1)[0].cpu().numpy()
    return {
        "target": "selected token mid-price movement; not settlement probability",
        "outcome": metadata["config"]["outcome"],
        "classes": CLASSES,
        "horizons": [
            {"horizon_ms": int(horizon), "predicted_class": CLASSES[int(p.argmax())],
             "probabilities": {name: float(p[i]) for i, name in enumerate(CLASSES)}}
            for horizon, p in zip(metadata["config"]["horizons_ms"], probabilities)
        ],
    }
