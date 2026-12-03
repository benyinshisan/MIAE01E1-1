"""Issue #44: pure helpers for the deterministic up/down Q probe."""

import numpy as np
import pytest

from miae01_dqn.q_compare import (
    ball_position,
    build_summary,
    classify_pair,
    wilson_interval,
)

SAMPLING = {
    "field_x": [4, 155],
    "field_y": [34, 193],
    "ball_area": 8,
    "ball_width": 2,
    "ball_height": 4,
    "ball_rgb": [236, 236, 236],
}
PROTOCOL = {
    "checkpoint": {"path": "unused", "sha256": "0" * 64},
    "fork": {"action_pair": {"up": 2, "down": 3}},
    "statistics": {"q_tie_abs_tol": 1e-6, "confidence": 0.95},
    "outcome": {"minimum_valid_pairs": 20},
}


def test_ball_position_uses_unique_small_component_inside_field():
    rgb = np.zeros((210, 160, 3), dtype=np.uint8)
    rgb[100:104, 50:52] = [236, 236, 236]
    assert ball_position(rgb, SAMPLING) == (50, 100)

    rgb[100:104, 60:62] = [236, 236, 236]
    assert ball_position(rgb, SAMPLING) is None

    rgb[:] = 0
    rgb[10:14, 50:52] = [236, 236, 236]  # score area, outside the playing field
    assert ball_position(rgb, SAMPLING) is None


def test_wilson_interval_bounds_and_degenerate_cases():
    low, high = wilson_interval(8, 10, 0.95)
    assert 0.49 < low < 0.50
    assert 0.94 < high < 0.95
    assert wilson_interval(0, 0, 0.95) == (0.0, 1.0)
    with pytest.raises(ValueError):
        wilson_interval(1, 2, 0.80)


def _branch(name, outcome, *, sha="same", q=None):
    return {
        "branch": name,
        "first_action": 2 if name == "up" else 3,
        "status": "complete",
        "prefix_rewards": [],
        "steps": 10,
        "actions": [2],
        "q_trace": [],
        "outcome": outcome,
        "score_step": 9,
        "terminal": True,
        "fork_obs_sha256": sha,
        "fork_q": q or [0.0, 0.0, 0.5, 0.1, 0.0, 0.0],
    }


def _sample():
    return {
        "candidate_id": "seed44000_t43",
        "opening_seed": 44000,
        "decision_index": 43,
        "prefix_actions": [],
        "fork_ball": {"x": 101, "y": 51},
        "fork_right_paddle_top": 39,
        "fork_obs_sha256": "same",
        "fork_q": [0.0, 0.0, 0.5, 0.1, 0.0, 0.0],
    }


def test_classify_valid_pair_marks_winning_action_q_advantage():
    record = classify_pair(
        _sample(), _branch("up", "loss"), _branch("down", "win"), PROTOCOL
    )
    assert record["pair_status"] == "valid"
    assert record["replay_verified"]
    assert record["winner"] == "down"
    assert record["q_advantage"] == "lower"
    assert record["loser_q"] == pytest.approx(0.5)


def test_classify_rejects_fork_observation_mismatch():
    record = classify_pair(
        _sample(),
        _branch("up", "loss", sha="other"),
        _branch("down", "win"),
        PROTOCOL,
    )
    assert record["pair_status"] == "replay_mismatch"
    assert not record["replay_verified"]


def test_summary_is_inconclusive_below_frozen_minimum():
    summary = build_summary([], PROTOCOL)
    assert summary["sample_total"] == 0
    assert summary["valid_pairs"] == 0
    assert summary["verdict"] == "inconclusive"
    assert "minimum 20" in summary["verdict_reason"]
