"""Focused tests for tools/pong_imitation_eval.py (no real arena)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from miae01_dqn.pong_challenger import ManifestCase


ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "pong_imitation_eval", ROOT / "tools" / "pong_imitation_eval.py"
)
assert _SPEC is not None and _SPEC.loader is not None
tool = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(tool)


def test_observation_hashes_are_found_in_nested_evidence():
    first = "a" * 64
    second = "b" * 64
    third = "c" * 64
    document = {
        "cases": [{"obs_sha256": first}],
        "summary": {"pools": {"top_k": {"observation_hashes": [second]}}},
        "trial_rows": [{"actual_obs_sha256": third, "score": [0, 1]}],
        "target_sha256": "d" * 64,
    }
    assert set(tool._walk_observation_hashes(document)) == {first, second, third}


class _FakeArena:
    def __init__(self, *, max_frames: int):
        self.max_frames = max_frames
        self._step = 0

    def reset(self, seed: int, prefix=()):
        self._step = 0
        return np.zeros((4, 84, 84), dtype=np.uint8)

    def step(self, right: int, left: int):
        obs = np.zeros((4, 84, 84), dtype=np.uint8)
        self._step += 1
        if self._step == 1:
            return obs, -1.0, 1.0, False, False, {
                "score": (0, 1),
                "event": "normal_point",
                "frames": 4,
            }
        return obs, -1.0, 0.0, True, False, {
            "score": (0, 1),
            "event": "serve_penalty",
            "frames": 8,
        }

    def close(self):
        pass


def test_rollout_attributes_ordinary_points_and_serve_penalties():
    case = ManifestCase(
        id="case-1",
        split="holdout",
        seed=70000,
        prefix=(),
        failure=False,
        obs_sha256="0" * 64,
    )
    game = tool._rollout_case(
        case,
        target_policy=lambda obs: 0,
        challenger_policy=lambda obs: 0,
        teacher=False,
        ball_tracker=None,
        arena_factory=_FakeArena,
        max_frames=18000,
    )
    assert game["score"] == {"right": 0, "left": 1}
    assert game["raw_rewards"] == {"right": -2.0, "left": 1.0}
    assert game["ordinary_points"] == 1
    assert game["ordinary_points_left"] == 1
    assert game["serve_penalties"] == 1
    assert game["serve_penalties_right"] == 1
    assert game["serve_penalties_left"] == 0
