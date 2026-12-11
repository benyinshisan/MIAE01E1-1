"""Record real ALE Pong gameplay for a DQN policy snapshot, sped up for the P21 montage.

Each snapshot plays consecutive full games (ε = 0.05, the repository's evaluation
epsilon) from a fixed seed until ``--raw-frames`` emulator frames have been
captured. Nothing is cherry-picked: the clip is simply the first N frames of seed
``--seed``. Every emulator frame (60 Hz) is captured below the frame-skip
wrapper, then groups of ``--speed`` frames are folded into one 60 fps output
frame (crisp max of the last two frames + faint motion-blur of the group), i.e.
the clip plays at ``--speed``x real time.

Output per snapshot: <out>/clip_<tag>.npz  (frames uint8 [T,210,160,3], meta json)

Usage:
  .venv-train/Scripts/python.exe report-video/scripts/record_montage_gameplay.py \
      --snapshots report-video/cache/train_runs/pong-5m-snapshots-seed1/snapshots \
      --out report-video/cache/montage_clips
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import ale_py
import gymnasium as gym
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from miae01_dqn.config import EnvSpec  # noqa: E402
from miae01_dqn.envs import (  # noqa: E402
    FireReset, FrameStack, Grayscale, MaxAndSkip, NoopReset, ResizeObservation,
)
from miae01_dqn.network import QNetwork  # noqa: E402

gym.register_envs(ale_py)


class RawCapture(gym.Wrapper):
    """Sits directly on the ALE env and keeps every RGB emulator frame."""

    def __init__(self, env):
        super().__init__(env)
        self.frames: list[np.ndarray] = []
        self.enabled = True

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        if self.enabled:
            self.frames.append(obs.copy())
        return obs, info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        if self.enabled:
            self.frames.append(obs.copy())
        return obs, r, term, trunc, info


def build_env(spec: EnvSpec):
    """Mirror of EnvFactory._build(episodic_life=False) with RawCapture at the bottom."""
    base = gym.make(spec.env_id, frameskip=spec.frameskip,
                    repeat_action_probability=spec.repeat_action_probability)
    cap = RawCapture(base)
    env = NoopReset(cap, spec.noop_max)
    env = MaxAndSkip(env, spec.action_repeat)
    env = FireReset(env)
    env = ResizeObservation(env, spec.frame_size)
    env = Grayscale(env)
    env = FrameStack(env, spec.frame_stack)
    return env, cap


def load_policy(path: Path, device: torch.device) -> QNetwork:
    net = QNetwork((4, 84, 84), 6).to(device).eval()
    state = torch.load(path, map_location=device, weights_only=False)
    if isinstance(state, dict) and "policy" in state:
        state = state["policy"]
    net.load_state_dict(state)
    return net


def fold(frames: list[np.ndarray], speed: int) -> np.ndarray:
    n = (len(frames) // speed) * speed
    arr = np.stack(frames[:n]).astype(np.float32).reshape(-1, speed, 210, 160, 3)
    crisp = np.maximum(arr[:, -1], arr[:, -2])
    blur = arr.mean(axis=1)
    out = 0.7 * crisp + 0.3 * blur  # crisp sprites + faint motion trail
    return np.clip(out, 0, 255).astype(np.uint8)


def record(policy_path: Path, out_path: Path, tag: str, step: int, *, seed: int,
           raw_frames: int, speed: int, epsilon: float, device: torch.device) -> dict:
    spec = EnvSpec()
    env, cap = build_env(spec)
    net = load_policy(policy_path, device)
    rng = np.random.default_rng(seed)
    games = []
    obs, _ = env.reset(seed=seed)
    score_l = score_r = 0
    game_start = 0
    with torch.inference_mode():
        while len(cap.frames) < raw_frames:
            if rng.random() < epsilon:
                action = int(rng.integers(6))
            else:
                q = net(torch.as_tensor(obs[None], device=device))
                action = int(q.argmax(1).item())
            obs, reward, term, trunc, _ = env.step(action)
            if reward > 0:
                score_r += 1
            elif reward < 0:
                score_l += 1
            if term or trunc:
                games.append({"cpu": score_l, "dqn": score_r, "complete": True,
                              "raw_frames": len(cap.frames) - game_start})
                score_l = score_r = 0
                game_start = len(cap.frames)
                obs, _ = env.reset()
    if score_l or score_r:
        games.append({"cpu": score_l, "dqn": score_r, "complete": False,
                      "raw_frames": len(cap.frames) - game_start})
    env.close()
    clip = fold(cap.frames[:raw_frames], speed)
    meta = {"tag": tag, "step": step, "policy": policy_path.name, "seed": seed,
            "epsilon": epsilon, "speed": speed, "raw_frames": raw_frames,
            "out_frames": int(clip.shape[0]), "games": games}
    np.savez_compressed(out_path, frames=clip, meta=json.dumps(meta))
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshots", required=True)
    ap.add_argument("--extra", nargs="*", default=[],
                    help="additional tag=step=path entries, e.g. final=5000000=agent.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--raw-frames", type=int, default=15000)
    ap.add_argument("--speed", type=int, default=6)
    ap.add_argument("--epsilon", type=float, default=0.05)
    ap.add_argument("--only", nargs="*", type=int, default=None)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for p in sorted(Path(args.snapshots).glob("policy_step*.pt")):
        step = int(p.stem.replace("policy_step", ""))
        jobs.append((f"step{step:07d}", step, p))
    for e in args.extra:
        tag, step, path = e.split("=", 2)
        jobs.append((tag, int(step), Path(path)))
    summary = []
    for tag, step, p in jobs:
        if args.only is not None and step not in args.only:
            continue
        meta = record(p, out / f"clip_{tag}.npz", tag, step, seed=args.seed,
                      raw_frames=args.raw_frames, speed=args.speed,
                      epsilon=args.epsilon, device=device)
        summary.append(meta)
        print(json.dumps({k: meta[k] for k in ("tag", "step", "out_frames", "games")}), flush=True)
    idx = out / "clips_index.json"
    old = json.loads(idx.read_text(encoding="utf-8")) if idx.exists() else []
    merged = {m["tag"]: m for m in old}
    merged.update({m["tag"]: m for m in summary})
    idx.write_text(json.dumps(sorted(merged.values(), key=lambda m: (m["step"], m["tag"])), indent=2),
                   encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
