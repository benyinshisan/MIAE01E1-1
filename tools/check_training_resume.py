"""Inspect the runner and a local checkpoint without starting training."""

import argparse
from collections.abc import Mapping
from pathlib import Path
import pickle
import re
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", type=Path)
    parser.add_argument(
        "--trusted-full", action="store_true",
        help="validate a full checkpoint produced by a run you trust",
    )
    args = parser.parse_args()
    runner = subprocess.run(
        [sys.executable, "-m", "miae01_dqn.runner", "--help"],
        capture_output=True, text=True,
    )
    if runner.returncode:
        parser.exit(runner.returncode, runner.stderr or runner.stdout)

    options = set(re.findall(r"(?m)^\s+(--[\w-]+)(?=\s|,|$)", runner.stdout))
    for label, tokens in (
        ("save", ("save-checkpoint", "checkpoint-every")),
        ("resume", ("resume", "load-checkpoint")),
    ):
        matches = sorted(option for option in options if any(token in option for token in tokens))
        print(f"Runner {label} options: {', '.join(matches) or 'none found'}")

    if args.checkpoint is None:
        if args.trusted_full:
            parser.error("--trusted-full requires a checkpoint path")
        return
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint file not found: {args.checkpoint}")

    if args.trusted_full:
        from miae01_dqn.checkpoint import CheckpointError, load_checkpoint

        try:
            state = load_checkpoint(args.checkpoint, decode_buffer=False)
        except CheckpointError as exc:
            parser.error(str(exc))
        print(f"Full checkpoint: step {state['step']}, device {state['device']}")
        print("Keep metrics.jsonl from the same run when resuming.")
    else:
        import torch

        try:
            state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        except pickle.UnpicklingError:
            parser.error("cannot inspect as weights; use --trusted-full only for checkpoints you trust")
        if not isinstance(state, Mapping):
            parser.error("expected a checkpoint containing named fields")
        if set(state) == {"policy", "target", "optimizer", "rng"}:
            print("Agent state only. Trainer progress, replay buffer and environment state are absent.")

    print(f"Saved fields: {', '.join(sorted(map(str, state)))}")


if __name__ == "__main__":
    main()
