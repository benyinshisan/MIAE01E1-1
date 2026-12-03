"""Focused tests for the read-only policy-conditioned search plan and pools."""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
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
    assert plan["common_spend_window"] == 4096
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


def _trial(ordinal, start, outcome="target_conceded", label=True, frames=40):
    return {
        "case_id": f"case-{ordinal}",
        "seed": 100 + ordinal,
        "outcome": outcome,
        "label": label,
        "actual_obs_sha256": start,
        "executed_prefix": [[1, 1]],
        "ordinal": ordinal,
        "steps": 10,
        "frames": frames,
        "score": [0, 1],
        "continuation_seed": ordinal,
    }


def _case(case_id, split, digest=None, failure=False):
    return {
        "id": case_id,
        "split": split,
        "seed": 3000 + len(case_id),
        "prefix": [[1, 1]],
        "failure": bool(failure),
        "obs_sha256": digest or hashlib.sha256(case_id.encode()).hexdigest(),
    }


def _arm_result(arm, k):
    rows = []
    for index in range(k):
        concession = index < 2
        rows.append(
            {
                "case_id": f"{arm}-{index}",
                "seed": 2000 + index,
                "outcome": "target_conceded" if concession else "target_scored",
                "label": concession,
                "actual_obs_sha256": hashlib.sha256(
                    f"{arm}:{index}".encode()
                ).hexdigest(),
                "executed_prefix": [[1, 1]],
                "ordinal": index,
                "steps": 2,
                "frames": 10,
                "score": [0, 1],
                "continuation_seed": index,
            }
        )
    summary = {
        "trials": k,
        "outcomes": {"target_conceded": 2, "target_scored": k - 2},
        "distinct_failure_observations": 2,
        "cost": {"rollout_frames": k * 10, "actual_prefix_frames": k * 4},
        "trial_rows": rows,
    }

    class Result:
        def summary(self):
            return summary

    return Result()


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


def test_matched_spend_window_counts_only_complete_trial_prefix():
    trials = [
        _trial(0, "a" * 64, frames=100),
        _trial(1, "b" * 64, frames=200),
        _trial(2, "c" * 64, frames=3900),
        _trial(3, "d" * 64, frames=10),
    ]
    window = MODULE.matched_spend_window(trials, frame_window=4096, history_hashes={"a" * 64})
    assert window["frames_counted"] == 300
    assert window["trials_included"] == 2
    assert window["trials_excluded"] == 2
    assert window["unique_first_failures"] == 1
    assert window["failure_start_sha256"] == ["b" * 64]
    assert window["complete_trials_only"] is True


def test_generated_families_are_deterministic_and_separated():
    development = MODULE.family(71000, "development")
    candidate = MODULE.family(71100, "search")
    assert development.family_id == MODULE.family(71000, "development").family_id
    assert development.family_id != candidate.family_id
    assert development.seed == 71000 and candidate.seed == 71100


def test_current_formal_search_api_signatures():
    fit = inspect.signature(MODULE.fit_and_calibrate)
    assert fit.parameters["epochs"].kind is inspect.Parameter.KEYWORD_ONLY
    collect = inspect.signature(MODULE.collect_manifest)
    for name in ("arena_factory", "target_sha256", "policy", "opponent"):
        assert name in collect.parameters
    run = inspect.signature(MODULE.run_arm)
    for name in ("model", "k", "arena_factory", "policy", "opponent", "seed",
                 "proposal_cap", "max_frames", "protocol_seed"):
        assert name in run.parameters
    assert run.parameters["k"].kind is inspect.Parameter.KEYWORD_ONLY


def _fake_manifest(families, variants, split, *, failures=False):
    cases = []
    for family_index, entry in enumerate(families):
        for variant in range(variants):
            case_id = f"{entry.family_id}:{variant}"
            cases.append(
                {
                    "id": case_id,
                    "split": split,
                    "seed": 1000 + family_index * 10 + variant,
                    "prefix": [[1, 1]],
                    "failure": bool(failures and (family_index + variant) % 2 == 0),
                    "obs_sha256": hashlib.sha256(case_id.encode()).hexdigest(),
                }
            )
    return MODULE.make_manifest(MODULE.TARGET_SHA, cases)


def test_search_uses_chosen_opponent_for_development_and_exact_arm_api(
    tmp_path, monkeypatch,
):
    opponent_calls = []
    fit_calls = []
    arm_calls = []

    def fake_collect_manifest(arena_factory, target_sha256, policy, opponent=None, *,
                              families, variants_per_family, prefix_max_steps,
                              max_attempts_per_variant, max_frames, seed,
                              label_splits, protocol_seed, protocol):
        opponent_calls.append(
            {"opponent": opponent, "label_splits": tuple(label_splits),
             "variants": variants_per_family, "max_frames": max_frames}
        )
        split = "development" if "development" in label_splits else "search"
        manifest = _fake_manifest(
            families, variants_per_family, split, failures=split == "development"
        )
        trial_rows = (
            [{"actual_prefix_frames": 4} for _ in range(len(families) * variants_per_family)]
            if "development" in label_splits else []
        )
        report = {
            "families": len(families),
            "variants_per_family": variants_per_family,
            "attempts": len(families) * variants_per_family + 2,
            "invalid_prefixes": 1,
            "duplicate_observations": 0,
            "outcomes": {},
            "splits": {},
            "trial_rows": trial_rows,
            "protocol": {"prefix_max_steps": 4},
        }
        return manifest, report

    def fake_ensure_features(case, arena_factory, max_frames):
        updated = dict(case)
        updated["features"] = [float(case["seed"]), 1.0]
        return updated

    def fake_fit(features, labels, *, epochs):
        fit_calls.append({"labels": np.asarray(labels), "epochs": epochs})
        return object(), {"train_rows": int(len(labels))}

    def fake_run_arm(arm, pool, *, model, k, arena_factory, policy, opponent,
                     seed, proposal_cap, max_frames, protocol_seed):
        arm_calls.append(
            {"arm": arm, "model": model, "k": k, "opponent": opponent,
             "seed": seed, "proposal_cap": proposal_cap, "max_frames": max_frames,
             "protocol_seed": protocol_seed}
        )
        rows = []
        for index in range(k):
            concession = index < 2
            rows.append(
                {
                    "case_id": f"{arm}-{index}",
                    "seed": 2000 + index,
                    "outcome": "target_conceded" if concession else "target_scored",
                    "label": concession,
                    "actual_obs_sha256": hashlib.sha256(
                        f"{arm}:{index}".encode()
                    ).hexdigest(),
                    "executed_prefix": [[1, 1]],
                    "ordinal": index,
                    "steps": 2,
                    "frames": 10,
                    "score": [0, 1],
                    "continuation_seed": index,
                }
            )
        summary = {
            "trials": k,
            "outcomes": {"target_conceded": 2, "target_scored": k - 2},
            "distinct_failure_observations": 2,
            "cost": {"rollout_frames": k * 10, "actual_prefix_frames": k * 4},
            "trial_rows": rows,
        }

        class Result:
            def summary(self):
                return summary

        return Result()

    monkeypatch.setattr(MODULE, "collect_manifest", fake_collect_manifest)
    monkeypatch.setattr(MODULE, "_ensure_features", fake_ensure_features)
    monkeypatch.setattr(MODULE, "fit_and_calibrate", fake_fit)
    monkeypatch.setattr(MODULE, "run_arm", fake_run_arm)

    student_sha = "e" * 64
    opponent_marker = MODULE.student_opponent(lambda stack: 1)
    plan = MODULE.build_plan(opponent="student", enabled=True)
    result = MODULE._run_search(
        target=lambda stack: 0,
        opponent=opponent_marker,
        student_sha=student_sha,
        gate={"passed": True, "sha256": "f" * 64},
        plan=plan,
        out=tmp_path,
        arena_factory=object(),
    )

    assert [call["label_splits"] for call in opponent_calls] == [
        ("development",), ()
    ]
    assert all(call["opponent"] is opponent_marker for call in opponent_calls)
    assert all(call["max_frames"] == 4096 for call in opponent_calls)
    assert int(fit_calls[0]["labels"].sum()) == 32
    assert fit_calls[0]["epochs"] == 200
    assert [call["arm"] for call in arm_calls] == ["uniform", "top_k"]
    assert all(call["opponent"] is opponent_marker for call in arm_calls)
    assert all(call["k"] == 64 for call in arm_calls)
    assert all(call["max_frames"] == 4096 for call in arm_calls)
    assert all(call["protocol_seed"] == MODULE.SEED for call in arm_calls)
    assert all(call["proposal_cap"] == 256 for call in arm_calls)
    assert result["counts"]["development_failures"] == 32
    assert result["counts"]["requested"] == {
        "development_labels": 64, "candidate_cases": 256
    }
    assert result["counts"]["obtained"] == {
        "development_labels": 64,
        "candidate_cases": 256,
        "eligible_unique_candidates": 256,
    }
    assert result["counts"]["shortfalls"] == {
        "development_labels": 0,
        "candidate_collection": 0,
        "candidate_eligible": 0,
    }
    development_stats = result["counts"]["development_collection"]
    assert development_stats["label_trial_attempts"] == 64
    assert development_stats["prefix_setup"]["generation_attempts"] == 66
    assert development_stats["prefix_setup"]["invalid_prefixes"] == 1
    assert development_stats["prefix_setup"]["label_trial_actual_prefix_frames"] == 256
    assert result["protocol"]["left_policy"] == {
        "kind": "student",
        "frozen": True,
        "epsilon": 0.0,
        "sha256": student_sha,
        "reseeded": False,
    }
    assert result["matched_spend"]["minimum_cumulative_actual_window"][
        "model_independent"
    ] is True
    assert result["matched_spend"]["minimum_cumulative_actual_window"][
        "trials_scheduled_per_arm"
    ] == 64
    assert result["failure_pools"]["equal_size_training_pool"]["size"] == 2
    assert result["matched_spend"]["prespecified_common_window"]["uniform"][
        "trials_included"
    ] == 64
    assert result["protocol"]["development_opponent"] == "student"


def test_collection_recovery_rejects_changed_identity(tmp_path):
    families = [MODULE.family(71000, "development")]
    identity = MODULE.collection_identity(
        stage="development",
        opponent="student",
        student_sha="a" * 64,
        families=families,
        variants=1,
        label_splits=("development",),
        max_frames=4096,
    )
    path = tmp_path / "development-collection.json"
    changed = dict(identity)
    changed["student_sha256"] = "b" * 64
    path.write_text(json.dumps({"identity": changed, "manifest": {}, "report": {}}))
    with pytest.raises(RuntimeError, match="identity differs"):
        MODULE._collect_dataset(
            tmp_path,
            policy=lambda stack: 0,
            opponent=lambda arena: 0,
            families=families,
            variants=1,
            name="development",
            student_sha="a" * 64,
            label_splits=("development",),
            arena_factory=object(),
        )

    changed = dict(identity)
    changed["max_frames"] = 8192
    path.write_text(json.dumps({"identity": changed, "manifest": {}, "report": {}}))
    with pytest.raises(RuntimeError, match="identity differs"):
        MODULE._collect_dataset(
            tmp_path,
            policy=lambda stack: 0,
            opponent=lambda arena: 0,
            families=families,
            variants=1,
            name="development",
            student_sha="a" * 64,
            label_splits=("development",),
            arena_factory=object(),
        )


def test_eligible_candidate_pool_excludes_development_and_history_first():
    development = "a" * 64
    history = "b" * 64
    shared = "d" * 64
    cases = [
        _case("search-0", "search", development),
        _case("search-1", "search", history),
        _case("search-2", "search", shared),
        _case("search-3", "search", shared),
        _case("search-4", "search", "e" * 64),
    ]
    pool, counts = MODULE.eligible_candidate_pool(
        cases,
        development_hashes={development},
        history_hashes={history},
    )
    assert [case["id"] for case in pool] == ["search-2", "search-4"]
    assert counts == {
        "collected_candidates": 5,
        "excluded_development_hashes": 1,
        "excluded_history_hashes": 1,
        "duplicate_candidates": 1,
        "eligible_unique": 2,
    }


def test_collection_stats_report_actual_attempts_and_prefix_setup():
    stats = MODULE._collection_stats(
        {
            "attempts": 70,
            "invalid_prefixes": 3,
            "duplicate_observations": 2,
            "unlabeled": 1,
            "included": 48,
            "labeled_cases": 48,
            "unlabeled_search_cases": 0,
            "outcomes": {"target_conceded": 20, "target_scored": 28},
            "trial_rows": [
                {"actual_prefix_frames": 16},
                {"actual_prefix_frames": 8},
            ],
            "protocol": {"prefix_max_steps": 4},
        }
    )
    assert stats["label_trial_attempts"] == 2
    assert stats["prefix_setup"] == {
        "max_steps": 4,
        "generation_attempts": 70,
        "invalid_prefixes": 3,
        "duplicate_observations": 2,
        "label_trial_actual_prefix_frames": 24,
    }


def test_shortfalls_allowed_and_recorded(monkeypatch, tmp_path):
    def fake_collect(out, *, policy, opponent, families, variants, name,
                     student_sha, label_splits, arena_factory):
        if name == "development":
            cases = [
                _case(f"development-{index}", "development", failure=index % 2 == 0)
                for index in range(48)
            ]
        else:
            cases = [_case(f"search-{index}", "search") for index in range(130)]
        report = {
            "families": len(families),
            "variants_per_family": variants,
            "attempts": len(cases) + 1,
            "invalid_prefixes": 1,
            "duplicate_observations": 0,
            "outcomes": {},
            "trial_rows": [{"actual_prefix_frames": 4}] if name == "development" else [],
            "protocol": {"prefix_max_steps": 4},
        }
        return MODULE.make_manifest(MODULE.TARGET_SHA, cases), report

    pools = []

    def fake_run_arm(arm, pool, *, model, k, arena_factory, policy, opponent,
                     seed, proposal_cap, max_frames, protocol_seed):
        pools.append(len(pool))
        return _arm_result(arm, k)

    monkeypatch.setattr(MODULE, "_collect_dataset", fake_collect)
    monkeypatch.setattr(MODULE, "_ensure_features",
                        lambda case, factory, max_frames: {**case, "features": [1.0]})
    monkeypatch.setattr(MODULE, "fit_and_calibrate",
                        lambda features, labels, *, epochs: (object(), {}))
    monkeypatch.setattr(MODULE, "run_arm", fake_run_arm)

    result = MODULE._run_search(
        target=lambda stack: 0,
        opponent=lambda arena: 0,
        student_sha=None,
        gate={"passed": True},
        plan=MODULE.build_plan(opponent="ball", enabled=True),
        out=tmp_path,
        arena_factory=object(),
    )
    assert result["counts"]["obtained"] == {
        "development_labels": 48,
        "candidate_cases": 130,
        "eligible_unique_candidates": 130,
    }
    assert result["counts"]["shortfalls"] == {
        "development_labels": 16,
        "candidate_collection": 126,
        "candidate_eligible": 126,
    }
    assert result["counts"]["candidate_pool"]["eligible_unique"] == 130
    assert result["counts"]["development_collection"]["label_trial_attempts"] == 1
    assert pools == [130, 130]


def test_below_minimum_development_or_candidate_is_rejected(monkeypatch, tmp_path):
    def install(development_count, candidate_count):
        def fake_collect(out, *, policy, opponent, families, variants, name,
                         student_sha, label_splits, arena_factory):
            if name == "development":
                cases = [
                    _case(f"development-{index}", "development")
                    for index in range(development_count)
                ]
            else:
                cases = [
                    _case(f"search-{index}", "search")
                    for index in range(candidate_count)
                ]
            return (
                MODULE.make_manifest(MODULE.TARGET_SHA, cases),
                {
                    "families": len(families),
                    "variants_per_family": variants,
                    "outcomes": {},
                },
            )

        monkeypatch.setattr(MODULE, "_collect_dataset", fake_collect)

    def run():
        return MODULE._run_search(
            target=lambda stack: 0,
            opponent=lambda arena: 0,
            student_sha=None,
            gate={"passed": True},
            plan=MODULE.build_plan(opponent="ball", enabled=True),
            out=tmp_path,
            arena_factory=object(),
        )

    install(47, 130)
    with pytest.raises(RuntimeError, match="development labels 47"):
        run()
    install(48, 127)
    with pytest.raises(RuntimeError, match="eligible candidates 127"):
        run()
