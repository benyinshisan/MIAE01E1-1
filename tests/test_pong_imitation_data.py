"""Focused tests for the Pong imitation-data collector."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tools.pong_imitation_data import (
    PHASE_LEFT_WAITING,
    PHASE_RALLY,
    PHASE_RIGHT_WAITING,
    _atomic_savez,
    _load_openings,
    build_metadata,
    build_schedule,
    collect_cases,
    family_of,
    phase_from_ram,
    split_budget,
)


class FakeCase(SimpleNamespace):
    def prefix_list(self):
        return [[int(right), int(left)] for right, left in self.prefix]


def make_case(case_id, seed):
    observation = np.full((4, 84, 84), int(seed) % 251, dtype=np.uint8)
    digest = hashlib.sha256(observation.tobytes()).hexdigest()
    return FakeCase(
        id=case_id,
        split="holdout",
        seed=int(seed),
        prefix=(),
        failure=False,
        obs_sha256=digest,
    )


class FakeArena:
    """Small deterministic arena with the shared surface used by the tool."""

    def __init__(self, max_frames=18000, end_after=None):
        self.max_frames = int(max_frames)
        self.end_after = end_after
        self._seed = 0
        self._step_index = 0
        self._obs = np.zeros((4, 84, 84), dtype=np.uint8)
        self.ram = np.zeros(128, dtype=np.uint8)
        self.rgb = np.zeros((210, 160, 3), dtype=np.uint8)
        self.score = (0, 0)
        self.frames = 0
        self.closed = False

    def reset(self, seed, prefix=()):
        self._seed = int(seed)
        self._step_index = 0
        self._obs = np.full((4, 84, 84), self._seed % 251, dtype=np.uint8)
        self.ram = np.zeros(128, dtype=np.uint8)
        self.ram[0x0C] = 0
        self.ram[0x12] = 0
        self.score = (0, 0)
        self.frames = 4 * len(prefix)
        return self._obs.copy()

    def step(self, right, left):
        self._step_index += 1
        self.frames += 4
        if self._step_index == 1:
            self.ram[0x0C] = 0x40
            self.ram[0x12] = 0
        else:
            self.ram[0x0C] = 0
            self.ram[0x12] = 1
        self._obs = np.full(
            (4, 84, 84),
            (self._seed + 3 * self._step_index) % 251,
            dtype=np.uint8,
        )
        terminated = self.end_after is not None and self._step_index >= self.end_after
        return (
            self._obs.copy(),
            0.0,
            0.0,
            terminated,
            False,
            {"event": None, "score": self.score, "frames": self.frames},
        )

    def close(self):
        self.closed = True


def fake_teacher(arena):
    if (int(arena.ram[0x0C]) >> 4) != 0:
        return 2
    return 1


def fake_target(observation):
    return 3


def fake_student(observation):
    return 4


def run_collect(decisions=4, cases=None, student=False, end_after=None, audit_steps=2):
    if cases is None:
        cases = [make_case("train-70000", 70000), make_case("train-70001", 70001)]
    families = [family_of(case.id, seed=case.seed) for case in cases]
    factory = lambda max_frames: FakeArena(max_frames=max_frames, end_after=end_after)
    return collect_cases(
        cases,
        families,
        decisions,
        seed=1234,
        arena_factory=factory,
        teacher=fake_teacher,
        target_policy=fake_target,
        student_policy=fake_student if student else None,
        audit_steps=audit_steps,
    )


def test_phase_codes_follow_ram_motion_and_owner():
    ram = np.zeros(128, dtype=np.uint8)
    ram[0x0C] = 0x40
    ram[0x12] = 1
    assert phase_from_ram(ram) == PHASE_RALLY
    ram[0x0C] = 0x00
    ram[0x12] = 0
    assert phase_from_ram(ram) == PHASE_LEFT_WAITING
    ram[0x12] = 1
    assert phase_from_ram(ram) == PHASE_RIGHT_WAITING
    ram[0x12] = 0xFF
    assert phase_from_ram(ram) == PHASE_RIGHT_WAITING


def test_family_falls_back_to_seed_not_id_prefix():
    assert family_of("train-70000", seed=70000) == "70000"
    assert family_of("train-70001", seed=70001) == "70001"
    assert family_of("train-70000", explicit="corrections", seed=70000) == "corrections"
    assert family_of("only-id") == "only-id"


def test_budget_is_near_equal_and_covers_families_first():
    caps = split_budget(11, 3)
    assert caps == [4, 4, 3]
    families = ["b", "a", "b", "c", "a", "c"]
    cases = [make_case(f"case-{index}", index) for index in range(len(families))]
    order, case_caps, family_order = build_schedule(cases, families, 11)
    assert family_order == ["a", "b", "c"]
    assert sum(case_caps) == 11
    assert order[:3] == [1, 0, 3]


def test_collection_records_same_step_rows_and_exact_audit():
    result = run_collect(decisions=4, student=False)
    arrays = result["arrays"]
    assert arrays["observations"].shape == (4, 4, 84, 84)
    assert arrays["observations"].dtype == np.uint8
    assert arrays["actions"].tolist() == [1, 2, 1, 2]
    assert arrays["behavior_actions"].tolist() == arrays["actions"].tolist()
    assert arrays["right_actions"].tolist() == [3, 3, 3, 3]
    assert arrays["phases"].tolist() == [1, 0, 1, 0]
    assert arrays["ram_motion"].tolist() == [0x00, 0x40, 0x00, 0x40]
    assert arrays["ram_owner"].tolist() == [0, 0, 0, 0]
    assert arrays["collision_side"].tolist() == [0, 2, 0, 2]
    assert arrays["opening_seeds"].tolist() == [70000, 70000, 70001, 70001]
    assert arrays["case_indices"].tolist() == [0, 0, 1, 1]
    assert arrays["decision_indices"].tolist() == [0, 1, 0, 1]
    assert arrays["observations"][0, 0, 0, 0] == 70000 % 251
    assert arrays["observations"][1, 0, 0, 0] == (70000 + 3) % 251
    assert result["audit"] == {
        "performed": True,
        "case_id": "train-70000",
        "case_index": 0,
        "steps": 2,
        "matched": True,
    }
    assert result["duplicates"]["duplicate_rows"] == 0


def test_student_changes_left_behavior_but_not_labels():
    result = run_collect(decisions=4, student=True)
    arrays = result["arrays"]
    assert arrays["actions"].tolist() == [1, 2, 1, 2]
    assert arrays["behavior_actions"].tolist() == [4, 4, 4, 4]
    assert arrays["right_actions"].tolist() == [3, 3, 3, 3]


def test_termination_stops_collection_without_claiming_win():
    result = run_collect(decisions=5, end_after=2, audit_steps=0)
    assert result["collected"] == 4
    assert result["cases"][0]["stop_reason"] == "terminated"
    assert result["cases"][1]["stop_reason"] == "terminated"


def test_npz_and_metadata_are_atomic_numeric_and_deterministic(tmp_path):
    result = run_collect(decisions=4)
    first = tmp_path / "first.npz"
    second = tmp_path / "second.npz"
    _atomic_savez(first, result["arrays"])
    _atomic_savez(second, result["arrays"])
    assert first.read_bytes() == second.read_bytes()
    with np.load(first) as loaded:
        assert {
            "observations",
            "actions",
            "phases",
            "opening_seeds",
        } <= set(loaded.files)
        assert all(array.dtype.kind != "O" for array in loaded.values())
        assert loaded["phases"].dtype == np.uint8
        assert loaded["opening_seeds"].dtype == np.int64
        assert loaded["observation_hashes"].shape == (4, 32)
    metadata = build_metadata(
        result,
        openings_path="openings.json",
        openings_sha256="a" * 64,
        target_path="agent.pt",
        target_sha256="b" * 64,
        student_path=None,
        student_sha256=None,
        seed=1234,
        max_frames=18000,
        audit_steps=2,
    )
    assert metadata["count"] == 4
    assert metadata["per_class"]["phases"] == {"0": 2, "1": 2}
    assert metadata["per_class"]["teacher_actions"] == {"1": 2, "2": 2}
    assert metadata["controls"]["target_epsilon"] == 0.05
    assert metadata["controls"]["student_epsilon"] == 0.0
    assert metadata["controls"]["jitter"] is False
    assert metadata["replay_audit"]["matched"] is True
    assert len(metadata["rows"]) == 4
    assert metadata["rows"][0][0:8] == [0, 0, 0, 70000, 1, 1, 1, 3]


def test_load_openings_is_load_holdout_compatible(tmp_path):
    path = tmp_path / "openings.json"
    payload = {
        "cases": [
            {
                "id": "train-70000",
                "split": "holdout",
                "seed": 70000,
                "prefix": [[1, 2]],
                "failure": False,
                "obs_sha256": "1" * 64,
            },
            {
                "id": "train-70001",
                "split": "holdout",
                "seed": 70001,
                "prefix": [],
                "failure": False,
                "obs_sha256": "2" * 64,
                "family": "corrections",
            },
        ]
    }
    path.write_text(json.dumps(payload))
    cases, families, raw = _load_openings(path)
    assert [case.id for case in cases] == ["train-70000", "train-70001"]
    assert families == ["70000", "corrections"]
    assert set(raw) == {"train-70000", "train-70001"}
