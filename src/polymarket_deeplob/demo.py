"""NEW packaging helper: train the existing model on entirely synthetic windows.

This is an offline software demonstration, not a historical experiment or a
source of financial performance evidence. It does not reconstruct exchange data.
The optimization steps follow the existing research trainer; dataset generation,
the compact loop, CLI integration and report are new demonstration scaffolding.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .inference import predict_window
from .model import CLASSES, NORMALIZATION, DeepLOB, load_checkpoint, transform_features

HORIZONS_MS = [1000, 2000, 3000, 5000, 10000]
NOTICE = (
    "SYNTHETIC SOFTWARE DEMO ONLY: generated books, labels, losses and predictions "
    "are not historical research results, calibrated probabilities or trading evidence."
)


def synthetic_windows(samples, history, *, seed):
    """Generate independent toy top-10 windows and five artificial future labels.

    Each synthetic step represents one second. Features contain only the history;
    labels use subsequent generated mid-prices. The feature order is ten repeats
    of bid price, bid size, ask price, ask size. Deep levels can be absent.
    The 0.006 label threshold is a toy choice, not a research configuration.
    """
    if min(samples, history) < 1:
        raise ValueError("Samples and history must be positive")
    rng = np.random.default_rng(seed)
    offsets = np.asarray(HORIZONS_MS) // 1000
    steps = history + int(offsets.max())
    drift = rng.choice([-0.0015, 0.0, 0.0015], (samples, 1))
    increments = drift + rng.normal(0, 0.0015, (samples, steps))
    mid = np.clip(0.5 + np.cumsum(increments, axis=1), 0.1, 0.9)
    levels = np.arange(10)[None, None, :]
    half_spread = rng.uniform(0.002, 0.004, (samples, history, 1))
    bids = mid[:, :history, None] - half_spread - 0.002 * levels
    asks = mid[:, :history, None] + half_spread + 0.002 * levels
    sizes = rng.lognormal(2.0, 0.5, (samples, history, 10, 2))
    features = np.empty((samples, history, 10, 4), dtype=np.float32)
    features[..., 0], features[..., 2] = bids, asks
    features[..., 1], features[..., 3] = sizes[..., 0], sizes[..., 1]
    present = rng.random((samples, history, 10)) > 0.15
    present[..., 0] = True
    mask = np.repeat(present[..., None], 4, axis=-1).astype(np.float32)
    features *= mask
    moves = mid[:, history - 1 + offsets] - mid[:, history - 1, None]
    labels = np.where(moves > 0.006, 2, np.where(moves < -0.006, 0, 1)).astype(np.int64)
    return features.reshape(samples, history, 40), mask.reshape(samples, history, 40), labels


def _validate_settings(epochs, train_samples, validation_samples, history, batch_size, channels, hidden, lr):
    values = (epochs, train_samples, validation_samples, history, batch_size, channels, hidden)
    if any(not isinstance(value, int) or isinstance(value, bool) or value < 1 for value in values):
        raise ValueError("Epochs, sample counts, dimensions and batch size must be positive integers")
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("Learning rate must be finite and positive")


def run_demo(output, *, epochs=3, train_samples=48, validation_samples=24, history=16,
             batch_size=8, channels=16, hidden=64, lr=0.001, seed=42):
    """Train, select by synthetic validation loss, save, reload and infer on CPU.

    Output must be new or empty; existing files are never overwritten. Defaults
    retain the model's original channel/hidden sizes. Tests may use smaller sizes.
    Reproducibility is tested within one CPU/software environment, not promised
    bit-for-bit across different PyTorch versions or hardware.
    """
    _validate_settings(epochs, train_samples, validation_samples, history, batch_size, channels, hidden, lr)
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**32:
        raise ValueError("Seed must be an integer from 0 through 2**32 - 1")
    output = Path(output).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Output must be a new or empty directory; nothing has been overwritten")
    output.mkdir(parents=True, exist_ok=True)
    train_features, train_mask, train_labels = synthetic_windows(train_samples, history, seed=seed)
    val_features, val_mask, val_labels = synthetic_windows(validation_samples, history, seed=seed + 1)
    x_train = torch.from_numpy(transform_features(train_features, train_mask))
    y_train = torch.from_numpy(train_labels)
    x_val = torch.from_numpy(transform_features(val_features, val_mask))
    y_val = torch.from_numpy(val_labels)
    previous_threads = torch.get_num_threads()
    previous_determinism = torch.are_deterministic_algorithms_enabled()
    try:
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = DeepLOB(len(HORIZONS_MS), channels, hidden)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            criterion = nn.CrossEntropyLoss()
            generator = torch.Generator().manual_seed(seed)
            history_rows = []
            best_loss = float("inf")
            best_state = None
            best_epoch = 0
            for epoch in range(1, epochs + 1):
                model.train()
                order = torch.randperm(train_samples, generator=generator)
                train_sum = 0.0
                for begin in range(0, train_samples, batch_size):
                    selected = order[begin:begin + batch_size]
                    x, y = x_train[selected], y_train[selected]
                    # Retained optimization pattern from the existing research trainer.
                    optimizer.zero_grad(set_to_none=True)
                    loss = criterion(model(x).reshape(-1, 3), y.reshape(-1))
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite training loss")
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    train_sum += float(loss.detach()) * len(y)
                model.eval()
                with torch.inference_mode():
                    validation_loss = float(criterion(model(x_val).reshape(-1, 3), y_val.reshape(-1)))
                if not math.isfinite(validation_loss):
                    raise ValueError("Nonfinite validation loss")
                history_rows.append({"epoch": epoch, "train_loss": train_sum / train_samples,
                                     "validation_loss": validation_loss})
                if validation_loss < best_loss - 1e-6:
                    best_loss, best_epoch = validation_loss, epoch
                    best_state = copy.deepcopy(model.state_dict())
            model.load_state_dict(best_state)
            model.eval()
            with torch.inference_mode():
                reference = model(x_val[:1]).clone()
            checkpoint = {
                "checkpoint_version": 1, "normalization": NORMALIZATION, "classes": CLASSES,
                "architecture": model.architecture, "state_dict": best_state,
                "config": {"feature_version": "lob_top10_mask_v1", "history": history,
                           "outcome": "UP", "horizons_ms": HORIZONS_MS},
                "synthetic_demo": True, "notice": NOTICE, "seed": seed,
                "best_epoch": best_epoch, "validation_loss": best_loss,
            }
            checkpoint_path = output / "synthetic_model.pt"
            with checkpoint_path.open("xb") as stream:
                torch.save(checkpoint, stream)
            window_path = output / "synthetic_window.npz"
            with window_path.open("xb") as stream:
                np.savez_compressed(stream, features=val_features[0], mask=val_mask[0])
            reloaded, _ = load_checkpoint(checkpoint_path)
            with torch.inference_mode():
                actual = reloaded(x_val[:1])
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            prediction = predict_window(checkpoint_path, window_path)
    finally:
        torch.use_deterministic_algorithms(previous_determinism)
        torch.set_num_threads(previous_threads)
    report = {
        "notice": NOTICE, "device": "cpu", "seed": seed,
        "runtime": {"torch": str(torch.__version__), "numpy": str(np.__version__)},
        "architecture": model.architecture,
        "samples": {"train": train_samples, "validation": validation_samples},
        "best_epoch": best_epoch, "history": history_rows,
        "checkpoint_reload_max_abs_difference": float((actual - reference).abs().max()),
        "prediction": prediction,
    }
    with (output / "synthetic_report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report
