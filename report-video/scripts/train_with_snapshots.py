"""Re-run the archived 5M Pong DQN recipe while saving 16 weights-only snapshots.

The repository runner only supports full (5.6 GB, replay-buffer-inclusive)
checkpoints. For the P21 "watch it learn" animation we only need the policy
network at 16 evenly spaced decision counts in [0, 5.0M], so this driver wraps
``Trainer.run`` with a lightweight hook. Everything else (config, seeding,
evaluation every 1M frames x 30 episodes) is the unmodified runner path.

Usage:
    .venv-train/Scripts/python.exe report-video/scripts/train_with_snapshots.py --seed 1
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from miae01_dqn import runner  # noqa: E402
from miae01_dqn import trainer as trainer_mod  # noqa: E402

TOTAL = 5_000_000
N_SNAP = 16
SNAP_STEPS = [round(k * TOTAL / (N_SNAP - 1)) for k in range(N_SNAP)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--log-dir", default=str(REPO / "report-video" / "cache" / "train_runs"))
    ap.add_argument("--skip-mid-evals", action="store_true", default=True)
    args = ap.parse_args()

    run_name = f"pong-5m-snapshots-seed{args.seed}"
    snap_dir = Path(args.log_dir) / run_name / "snapshots"
    targets = set(SNAP_STEPS)
    t0 = time.perf_counter()
    log = []

    original_run = trainer_mod.Trainer.run

    def patched_run(self, **kw):
        # Per-step hook; only acts on the 16 target decision counts.
        self._cfg = self._cfg.with_overrides(**{"run.checkpoint_every_steps": 1})

        def hook(step: int) -> None:
            if step not in targets:
                return
            snap_dir.mkdir(parents=True, exist_ok=True)
            path = snap_dir / f"policy_step{step:07d}.pt"
            torch.save({k: v.detach().cpu() for k, v in self._agent.policy.state_dict().items()}, path)
            rec = {"step": step, "file": path.name, "elapsed_s": round(time.perf_counter() - t0, 1)}
            log.append(rec)
            (snap_dir / "snapshots.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
            print(f"[snapshot] step={step} -> {path.name}", flush=True)

        kw["on_checkpoint"] = hook
        kw["checkpoint_at_start"] = True
        kw["capture_final_state"] = False
        kw["on_interrupt"] = None
        return original_run(self, **kw)

    trainer_mod.Trainer.run = patched_run

    overrides = {
        "seed": args.seed,
        "device": "cuda",
        "total_agent_steps": TOTAL,
        "replay_capacity": 200_000,
        "log_dir": args.log_dir,
        "run_name": run_name,
    }
    if args.skip_mid_evals:
        overrides["eval.every_frames"] = TOTAL * 4
    cfg = runner.build_config(overrides)
    result = runner.run_experiment(cfg)
    print(json.dumps({"final_eval_mean": result["evaluation"]["mean"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
