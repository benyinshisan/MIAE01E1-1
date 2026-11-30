"""Focused tests for the read-only policy-conditioned search plan and pools."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


MODULE = _load(
    "run_pong_policy_conditioned_search_test",
    ROOT / "tools" / "run_pong_policy_conditioned_search.py",
)


def test_plan_freezes_seed_ranges_and_budget():
    plan = MODULE.build_plan(opponent="ball", enabled=False)
    assert plan["arms"] == ["uniform", "top_k"]
    assert plan["development_family_seeds"] == [71000, 71063]
    assert plan["candidate_family_seeds"] == [71100, 71163]
    assert plan["validations_per_arm"] == 64
    assert plan["frame_budget_per_arm"] == 64 * 4096
    assert plan["max_frames_per_validation"] == 4096
    assert plan["prefix_replay"].startswith("included")
    assert plan["enabled"] is False
    assert plan["candidate_pool_target"] == 256


def test_plan_rejects_low_or_overlapping_ranges(monkeypatch):
    monkeypatch.setattr(MODULE, "DEVELOPMENT_RANGE", (70000, 70063))
    with pytest.raises(ValueError):
        MODULE.build_plan(opponent="ball", enabled=False)
    monkeypatch.setattr(MODULE, "DEVELOPMENT_RANGE", (71100, 71163))
    with pytest.raises(ValueError):
        MODULE.build_plan(opponent="ball", enabled=False)


def test_gate_requires_passed_formal_gate_file(tmp_path):
    gate = tmp_path / "formal-gate.json"
    gate.write_text(json.dumps({"passed": False}))
    with pytest.raises(MODULE.GateError):
        MODULE.load_formal_gate(gate)
    gate.write_text(json.dumps({"passed": True, "mean_win_rate": 0.5}))
    loaded = MODULE.load_formal_gate(gate)
    assert loaded["passed"] is True and len(loaded["sha256"]) == 64
    other = tmp_path / "gate.json"
    other.write_text(json.dumps({"passed": True}))
    with pytest.raises(MODULE.GateError):
        MODULE.load_formal_gate(other)


def test_student_opponent_reads_only_latest_decision_stack():
    calls = []
    marker = np.full((4, 84, 84), 7, dtype=np.uint8)

    def policy(stack):
        calls.append(stack)
        return 3

    class Arena:
        @property
        def rgb(self):
            raise AssertionError("opponent must not read the rendered frame")

        def _stack_array(self):
            return marker

    assert MODULE.student_opponent(policy)(Arena()) == 3
    assert len(calls) == 1 and calls[0] is marker


def _trial(ordinal, start, outcome="target_conceded", label=True):
    return {
        "case_id": f"case-{ordinal}",
        "seed": 100 + ordinal,
        "outcome": outcome,
        "label": label,
        "actual_obs_sha256": start,
        "executed_prefix": [[1, 1]],
        "ordinal": ordinal,
        "steps": 10,
        "frames": 40,
        "score": [0, 1],
        "continuation_seed": ordinal,
    }


def test_failure_pool_deduplicates_starts_and_excludes_history():
    duplicate = "a" * 64
    unique = "b" * 64
    history = "c" * 64
    trials = [
        _trial(0, duplicate),
        _trial(1, duplicate),
        _trial(2, history),
        _trial(3, unique),
        _trial(4, "d" * 64, outcome="target_scored", label=False),
    ]
    pool, report = MODULE.build_failure_pool(trials, history_hashes={history})
    assert [entry["start_sha256"] for entry in pool] == [duplicate, unique]
    assert report["labeled_concessions"] == 4
    assert report["duplicate_start_hashes"] == 1
    assert report["history_start_hashes"] == 1
    assert report["unique_failures"] == 2


def test_equal_size_pools_truncate_deterministically():
    pools = {
        "uniform": [{"start_sha256": "a"}, {"start_sha256": "b"}, {"start_sha256": "c"}],
        "top_k": [{"start_sha256": "d"}],
    }
    trimmed, size = MODULE.equal_size_failure_pools(pools)
    assert size == 1
    assert trimmed["uniform"] == [{"start_sha256": "a"}]
    assert trimmed["top_k"] == [{"start_sha256": "d"}]


def test_generated_families_are_deterministic_and_separated():
    development = MODULE.family(71000, "development")
    candidate = MODULE.family(71100, "search")
    assert development.family_id == MODULE.family(71000, "development").family_id
    assert development.family_id != candidate.family_id
    assert development.seed == 71000 and candidate.seed == 71100
