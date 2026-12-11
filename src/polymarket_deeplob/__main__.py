"""Offline demonstration and inference command-line entry points."""
from __future__ import annotations

import argparse
import json

from .demo import run_demo
from .inference import predict_window


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Train/save/reload on synthetic books, CPU only")
    demo.add_argument("--output", required=True, help="New or empty output directory")
    demo.add_argument("--epochs", type=int, default=3)
    demo.add_argument("--train-samples", type=int, default=48)
    demo.add_argument("--validation-samples", type=int, default=24)
    demo.add_argument("--history", type=int, default=16)
    demo.add_argument("--batch-size", type=int, default=8)
    demo.add_argument("--channels", type=int, default=16)
    demo.add_argument("--hidden", type=int, default=64)
    demo.add_argument("--lr", type=float, default=0.001)
    demo.add_argument("--seed", type=int, default=42)
    predict = commands.add_parser("predict", help="Infer from an explicitly supplied checkpoint and window")
    predict.add_argument("--checkpoint", required=True)
    predict.add_argument("--window", required=True)
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    try:
        result = run_demo(**args) if command == "demo" else predict_window(**args)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
