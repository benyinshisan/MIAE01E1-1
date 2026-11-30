"""Policy-conditioned Pong search: uniform versus top-K, gated by a passed formal run.

The previous local search compared uniform and top-K proposals against a
teacher opponent.  This tool keeps the same formal search arm implementation
but can condition the left paddle on a frozen pixel-geometry student.  The
opponent adapter reads only the arena's latest decision stack, so the student
never sees RAM, RGB, the target policy or the teacher.

Read-only until enabled: without ``--execute`` this tool prints a plan and
touches no arena, manifest or outcome file.  ``--execute`` additionally
requires a ``formal-gate.json`` whose ``passed`` field is true.  It never posts,
pushes, installs or selects a GPU.

Budget: 64 real validations per arm (uniform, top_k).  Every validation is
capped at the same ``MAX_FRAMES_PER_VALIDATION`` real emulator frames, and the
prefix replay is charged inside that cap because trial frames begin at the
executed prefix length.  Candidate families are unlabeled at collection time;
their labels are produced only by the counted validations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from miae01_dqn.pong_failure_search import (
    _ensure_features,
    atomic_write_json,
    build_confirmation_pool,
    fit_and_calibrate,
    make_manifest,
    read_manifest,
    run_arm,
    sha256_file,
)
from tools.run_pong_search_blocks import (
    EPSILON,
    INTEGRITY_FAILURES,
    SEED,
    TARGET_SHA,
    collect,
    family,
)

ARMS = ("uniform", "top_k")
DEVELOPMENT_RANGE = (71000, 71063)
CANDIDATE_RANGE = (71100, 71163)
VALIDATIONS_PER_ARM = 64
VARIANTS_PER_FAMILY = 4
MAX_FRAMES_PER_VALIDATION = 4096
CLASSIFIER_EPOCHS = 200
STUDENT_ARCHITECTURE = "pixel-geometry"


class GateError(ValueError):
    """The enabling formal-gate reference is missing or did not pass."""


def _validate_range(name: str, value: tuple[int, int]) -> range:
    low, high = (int(part) for part in value)
    if low < 71000 or high < low:
        raise ValueError(f"{name} must be an ascending range at or above 71000")
    return range(low, high + 1)


def build_plan(*, opponent: str, enabled: bool) -> dict[str, Any]:
    """Describe the frozen seed ranges, arms and exact frame budget."""

    if opponent not in ("ball", "student"):
        raise ValueError(f"unknown opponent {opponent!r}")
    development = _validate_range("development range", DEVELOPMENT_RANGE)
    candidate = _validate_range("candidate range", CANDIDATE_RANGE)
    if set(development) & set(candidate):
        raise ValueError("development and candidate seed ranges overlap")
    frame_budget = VALIDATIONS_PER_ARM * MAX_FRAMES_PER_VALIDATION
    return {
        "tool": "run_pong_policy_conditioned_search",
        "target_sha256": TARGET_SHA,
        "target_epsilon": EPSILON,
        "protocol_seed": SEED,
        "opponent": opponent,
        "student_architecture": STUDENT_ARCHITECTURE if opponent == "student" else None,
        "arms": list(ARMS),
        "development_family_seeds": [development.start, development.stop - 1],
        "candidate_family_seeds": [candidate.start, candidate.stop - 1],
        "development_label_trials": len(development),
        "candidate_families": len(candidate),
        "variants_per_candidate_family": VARIANTS_PER_FAMILY,
        "candidate_pool_target": len(candidate) * VARIANTS_PER_FAMILY,
        "validations_per_arm": VALIDATIONS_PER_ARM,
        "max_frames_per_validation": MAX_FRAMES_PER_VALIDATION,
        "frame_budget_per_arm": frame_budget,
        "total_real_frame_budget": len(development) * MAX_FRAMES_PER_VALIDATION + len(ARMS) * frame_budget,
        "prefix_replay": "included in each validation's frame cap; trial frames start at the executed prefix length",
        "metric": "unique confirmed first ordinary point target concession per arm, start-hash deduplicated and history-excluded",
        "enabled": bool(enabled),
        "enablement": {
            "requires": "a formal-gate.json reference whose passed field is true",
            "default_mode": "plan-only, no arena or outcome writes",
        },
    }


def load_formal_gate(path: str | Path) -> dict[str, Any]:
    """Read the passed formal gate and pin its digest for the protocol."""

    gate_path = Path(path)
    if gate_path.name != "formal-gate.json":
        raise GateError(f"expected a formal-gate.json reference, got {gate_path.name}")
    if not gate_path.is_file():
        raise GateError(f"formal gate does not exist: {gate_path}")
    try:
        payload = json.loads(gate_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise GateError(f"formal gate is unreadable: {gate_path}") from exc
    if not isinstance(payload, Mapping) or payload.get("passed") is not True:
        raise GateError(f"formal gate has not passed: {gate_path}")
    return {"path": str(gate_path), "sha256": sha256_file(gate_path), "passed": True}


def student_opponent(policy: Callable[[np.ndarray], int]) -> Callable[[Any], int]:
    """Adapter returning the left action from only the latest decision stack."""

    def opponent(arena: Any) -> int:
        stack = getattr(arena, "_stack_array", None)
        if not callable(stack):
            getter = getattr(arena, "observation", None)
            if not callable(getter):
                raise TypeError("arena exposes no decision-stack getter")
            stack = getter
        return int(policy(stack()))

    return opponent


def _history_hashes(out: Path) -> set[str]:
    """Start hashes excluded because an earlier report already consumed them."""

    path = Path(out) / "history.json"
    if not path.is_file():
        return set()
    payload = json.loads(path.read_text())
    if isinstance(payload, Mapping):
        values = payload.get("failure_start_sha256", payload.get("start_sha256", ()))
    else:
        values = payload
    hashes = {str(value).lower() for value in values}
    if any(len(value) != 64 for value in hashes):
        raise ValueError(f"history start hashes must be SHA-256: {path}")
    return hashes


def build_failure_pool(
    trials: Iterable[Mapping[str, Any]],
    *,
    history_hashes: set[str],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Collect unique confirmed first ordinary-point losses for one arm.

    A trial label is true only for a normal-point target concession, and a
    trial stops at that first ordinary point.  The pre-fork start hash removes
    repeated starts; hashes in ``history_hashes`` were already used elsewhere.
    """

    ordered = sorted(trials, key=lambda row: int(row.get("ordinal", 0)))
    seen = set(history_hashes)
    pool: list[dict[str, Any]] = []
    report = {
        "labeled_concessions": 0,
        "duplicate_start_hashes": 0,
        "history_start_hashes": 0,
        "missing_start_hashes": 0,
        "unique_failures": 0,
    }
    for row in ordered:
        if row.get("outcome") != "target_conceded" or row.get("label") is not True:
            continue
        report["labeled_concessions"] += 1
        start = str(row.get("actual_obs_sha256", "")).lower()
        if not start:
            report["missing_start_hashes"] += 1
            continue
        if start in history_hashes:
            report["history_start_hashes"] += 1
            continue
        if start in seen:
            report["duplicate_start_hashes"] += 1
            continue
        seen.add(start)
        pool.append(
            {
                "case_id": str(row["case_id"]),
                "seed": int(row["seed"]),
                "prefix": row.get("executed_prefix", ()),
                "start_sha256": start,
                "ordinal": int(row.get("ordinal", 0)),
                "steps": int(row.get("steps", 0)),
                "frames": int(row.get("frames", 0)),
                "score": list(row.get("score", (0, 0))),
                "continuation_seed": int(row.get("continuation_seed", 0)),
            }
        )
    report["unique_failures"] = len(pool)
    return pool, report


def equal_size_failure_pools(
    pools: Mapping[str, Sequence[Mapping[str, Any]]],
) -> tuple[dict[str, list[dict[str, Any]]], int]:
    """Trim every arm to the same deterministic prefix of its failure pool."""

    if not pools:
        raise ValueError("at least one arm pool is required")
    size = min(len(pool) for pool in pools.values())
    return {
        arm: [dict(entry) for entry in pool[:size]]
        for arm, pool in pools.items()
    }, size


def _attach_features(cases: Sequence[Mapping[str, Any]], arena_factory: Any) -> list[dict[str, Any]]:
    return [
        _ensure_features(dict(case), arena_factory, MAX_FRAMES_PER_VALIDATION)
        for case in cases
    ]


def _execute(args: argparse.Namespace, plan: Mapping[str, Any]) -> dict[str, Any]:
    gate = load_formal_gate(args.formal_gate)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    import torch

    torch.set_num_threads(1)
    from miae01_dqn.pong_arena import PongArena, ball_tracker, load_pong_policy
    from tools.pong_imitation_native import load_imitation_policy

    target = load_pong_policy(args.target, TARGET_SHA, epsilon=EPSILON, seed=SEED)
    student_sha = None
    if args.opponent == "student":
        student = load_imitation_policy(
            args.student,
            args.student_sha,
            architecture=STUDENT_ARCHITECTURE,
            device="cpu",
            epsilon=0.0,
            seed=SEED,
        )
        opponent = student_opponent(student)
        student_sha = student.sha256
    else:
        opponent = ball_tracker

    development = _validate_range("development range", DEVELOPMENT_RANGE)
    candidate = _validate_range("candidate range", CANDIDATE_RANGE)
    development_families = [family(seed, "development") for seed in development]
    candidate_families = [family(seed, "search") for seed in candidate]

    development_manifest = collect(
        out, target, development_families, 1, "development"
    )
    candidate_manifest = collect(
        out, target, candidate_families, VARIANTS_PER_FAMILY, "candidate"
    )
    development_cases = development_manifest["cases"]
    if len(development_cases) != len(development):
        raise RuntimeError(
            f"development labels {len(development_cases)}/{len(development)}"
        )
    candidate_cases = candidate_manifest["cases"]
    if len(candidate_cases) != plan["candidate_pool_target"]:
        raise RuntimeError(
            f"candidate cases {len(candidate_cases)}/{plan['candidate_pool_target']}"
        )

    pool, pool_report = build_confirmation_pool(candidate_cases)
    development_cases = _attach_features(development_cases, PongArena)
    pool = _attach_features(pool, PongArena)
    features = np.stack([np.asarray(case["features"], dtype=np.float64) for case in development_cases])
    labels = np.asarray([1 if bool(case["failure"]) else 0 for case in development_cases], dtype=np.int64)
    model, calibration = fit_and_calibrate(features, labels, epochs=CLASSIFIER_EPOCHS)

    arm_reports: dict[str, dict[str, Any]] = {}
    for index, arm in enumerate(ARMS):
        result = run_arm(
            arm,
            pool,
            model=model,
            k=VALIDATIONS_PER_ARM,
            arena_factory=PongArena,
            policy=target,
            opponent=opponent,
            seed=SEED + index,
            proposal_cap=len(pool),
            max_frames=MAX_FRAMES_PER_VALIDATION,
            protocol_seed=SEED,
        )
        summary = result.summary()
        if summary["trials"] != VALIDATIONS_PER_ARM:
            raise RuntimeError(f"{arm}: {summary['trials']} trials, expected {VALIDATIONS_PER_ARM}")
        bad = INTEGRITY_FAILURES.intersection(summary["outcomes"])
        if bad:
            raise RuntimeError(f"{arm}: simulator integrity failure {sorted(bad)}")
        if summary["cost"]["rollout_frames"] > plan["frame_budget_per_arm"]:
            raise RuntimeError(f"{arm}: frame budget exceeded")
        arm_reports[arm] = summary

    development_hashes = {case["obs_sha256"] for case in development_cases}
    history = development_hashes | _history_hashes(out)
    pools: dict[str, list[dict[str, Any]]] = {}
    deduplication: dict[str, dict[str, int]] = {}
    for arm in ARMS:
        pools[arm], deduplication[arm] = build_failure_pool(
            arm_reports[arm]["trial_rows"], history_hashes=set(history)
        )
    training_pools, pool_size = equal_size_failure_pools(pools)

    protocol = {
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "target_sha256": TARGET_SHA,
        "target_epsilon": EPSILON,
        "protocol_seed": SEED,
        "opponent": args.opponent,
        "student_sha256": student_sha,
        "student_architecture": STUDENT_ARCHITECTURE if student_sha else None,
        "formal_gate": gate,
        "plan": dict(plan),
        "classifier_epochs": CLASSIFIER_EPOCHS,
    }
    scenarios = make_manifest(TARGET_SHA, development_cases + candidate_cases)
    result = {
        "protocol": protocol,
        "classifier": calibration,
        "counts": {
            "development_cases": len(development_cases),
            "development_failures": int(labels.sum()),
            "candidate_cases": len(candidate_cases),
            "candidate_pool": pool_report,
            "validations_per_arm": VALIDATIONS_PER_ARM,
        },
        "arms": arm_reports,
        "frames": {
            arm: {
                "rollout_frames_including_prefix": arm_reports[arm]["cost"]["rollout_frames"],
                "prefix_frames": arm_reports[arm]["cost"]["actual_prefix_frames"],
                "budget_cap": plan["frame_budget_per_arm"],
            }
            for arm in ARMS
        },
        "failure_pools": {
            "deduplication": deduplication,
            "history_hashes": len(history),
            "per_arm": pools,
            "equal_size_training_pool": {
                "size": pool_size,
                "arms": training_pools,
            },
        },
    }
    atomic_write_json(out / "scenarios.json", scenarios)
    result["scenarios_sha256"] = sha256_file(out / "scenarios.json")
    atomic_write_json(out / "search.json", result)
    atomic_write_json(out / "failure-pools.json", result["failure_pools"])
    atomic_write_json(out / "plan.json", dict(plan))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--opponent", choices=("ball", "student"), default="ball")
    parser.add_argument("--student", type=Path)
    parser.add_argument("--student-sha")
    parser.add_argument("--formal-gate", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    if sha256_file(args.target) != TARGET_SHA:
        parser.error("target checkpoint does not match the frozen target SHA-256")
    if args.opponent == "student" and (args.student is None or not args.student_sha):
        parser.error("--opponent student requires --student and --student-sha")
    if args.opponent != "student" and (args.student is not None or args.student_sha is not None):
        parser.error("student options require --opponent student")
    if args.student is not None and sha256_file(args.student) != str(args.student_sha).lower():
        parser.error("student checkpoint SHA-256 mismatch")
    if args.execute and args.formal_gate is None:
        parser.error("--execute requires --formal-gate")

    plan = build_plan(opponent=args.opponent, enabled=bool(args.execute))
    if not args.execute:
        print(json.dumps(plan, indent=2), flush=True)
        return
    result = _execute(args, plan)
    print(
        json.dumps(
            {
                "search": str(args.out / "search.json"),
                "failure_pools": str(args.out / "failure-pools.json"),
                "equal_size_training_pool": result["failure_pools"]["equal_size_training_pool"]["size"],
                "validations_per_arm": VALIDATIONS_PER_ARM,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
