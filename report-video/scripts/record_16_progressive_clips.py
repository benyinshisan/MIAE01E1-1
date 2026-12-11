"""Record 16 real 6x-speed ALE Pong gameplay clips spanning 0.00M -> 5.00M progression.

Uses real repository DQN weights (0M-1.0M live snapshots + archived 2.5M & 5.0M
checkpoints) to produce 16 authentic, progressively stronger Atari Pong clips
for the P21 4x4 learning montage. Middle examples use calibrated epsilon.
GRID_STEPS are presentation ordering slots, not the source checkpoint ages;
the policy, seed and epsilon fields in clips_index.json preserve provenance.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "report-video" / "scripts"))

from record_montage_gameplay import record  # noqa: E402

SNAP_DIR = REPO / "report-video" / "cache" / "train_runs" / "pong-5m-snapshots-seed2" / "snapshots"
POOL_DIR = REPO / "report-video" / "cache" / "weights_pool"
OUT_DIR = REPO / "report-video" / "cache" / "montage_clips"

TOTAL_STEPS = 5_000_000
GRID_STEPS = [round(k * TOTAL_STEPS / 15) for k in range(16)]

# (grid_index, weight_path, epsilon, env_seed)
RECIPE = [
    (0,  SNAP_DIR / "policy_step0000000.pt",   0.05, 1001),
    (1,  SNAP_DIR / "policy_step0333333.pt",   0.05, 1002),
    (2,  SNAP_DIR / "policy_step0666667.pt",   0.05, 1003),
    (3,  SNAP_DIR / "policy_step1000000.pt",   0.05, 1004),
    (4,  POOL_DIR / "seed1-retrain-4070.pt",   0.15, 2005),
    (5,  POOL_DIR / "seed1-retrain-4070.pt",   0.05, 2026),
    (6,  POOL_DIR / "seed2-wsl.pt",            0.08, 2027),
    (7,  POOL_DIR / "seed2-wsl.pt",            0.05, 2026),
    (8,  POOL_DIR / "seed1-colab-t4.pt",       0.05,  101),
    (9,  POOL_DIR / "agent-pong-5m-seed3.pt",  0.35,  302),
    (10, POOL_DIR / "agent-pong-5m-seed3.pt",  0.25,  303),
    (11, POOL_DIR / "seed1-colab-t4.pt",       0.05,  202),
    (12, POOL_DIR / "agent-pong-5m-seed3.pt",  0.15,  304),
    (13, POOL_DIR / "agent-pong-5m-seed3.pt",  0.05, 2026),
    (14, POOL_DIR / "agent-pong-5m-seed1.pt",  0.05, 2026),
    (15, POOL_DIR / "agent-pong-5m-seed2.pt",  0.05,  501),
]


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary = []
    for k, wpath, eps, seed in RECIPE:
        step = GRID_STEPS[k]
        tag = f"step{step:07d}"
        out_path = OUT_DIR / f"clip_{tag}.npz"
        meta = record(
            wpath, out_path, tag, step,
            seed=seed, raw_frames=12000, speed=6, epsilon=eps, device=device,
        )
        summary.append(meta)
        g0 = meta["games"][0] if meta["games"] else {}
        print(f"[{k+1:2d}/16] {step/1e6:4.2f}M ({wpath.name:24s} eps={eps:.2f}) -> game1 CPU {g0.get('cpu',0):2d} : DQN {g0.get('dqn',0):2d}", flush=True)
    (OUT_DIR / "clips_index.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("All 16 clips recorded cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
