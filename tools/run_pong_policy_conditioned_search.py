"""Policy-conditioned Pong search: uniform versus top-K, gated by a passed formal run.

The previous local search compared uniform and top-K proposals against a
teacher opponent.  This tool keeps the same formal search arm implementation
but can condition the left paddle on a frozen pixel-geometry student.  The
opponent adapter reads only the arena's latest decision stack, so the student
never sees RAM, RGB, the target policy or the teacher.  Development labels are
collected with the *same* chosen opponent, so the classifier is conditioned on
that opponent rather than on the ball tracker.

Read-only until enabled: without ``--execute`` this tool prints a plan and
touches no arena, manifest or outcome file.  ``--execute`` additionally
requires a ``formal-gate.json`` whose ``passed`` field is true.  Saved
collection files are reused only when their identity matches the current
target SHA, student SHA, opponent and frame budget.  It never posts, pushes,
installs or selects a GPU.

Budget: 64 real validations per arm (uniform, top_k).  Every validation is
capped at the same ``MAX_FRAMES_PER_VALIDATION`` real emulator frames, and the
prefix replay is charged inside that cap because trial frames begin at the
executed prefix length.  Candidate families are unlabeled at collection time;
their labels are produced only by the counted validations.  Because trials stop
at events, actual spend differs, so estimates are also reported inside a
prespecified common 4096-frame window and inside the minimum cumulative actual
frames across arms, counting only complete trial prefixes.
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
    collect_manifest,
    fit_and_calibrate,
    make_manifest,
    run_arm,
    sha256_file,
)
from tools.run_pong_search_blocks import (
    EPSILON,
    INTEGRITY_FAILURES,
    ROM_SHA,
    SEED,
    TARGET_SHA,
    family,
)

ARMS = ("uniform", "top_k")
DEVELOPMENT_RANGE = (71000, 71063)
CANDIDATE_RANGE = (71100, 71163)
VALIDATIONS_PER_ARM = 64
VARIANTS_PER_FAMILY = 4
MAX_FRAMES_PER_VALIDATION = 4096
COMMON_FRAME_WINDOW = 4096
MIN_DEVELOPMENT_LABELS = 48
MIN_ELIGIBLE_CANDIDATES = 128
CLASSIFIER_EPOCHS = 200
STUDENT_ARCHITECTURE = "pixel-geometry"
COLLECTION_SCHEMA = 1


class GateError(ValueError):
    """The enabling formal-gate reference is missing or did not pass."""


def _validate_range(name: str, value: tuple[int, int]) -> range:
    low, high = (int(part) for part in value)
    if low < 71000 or high < low:
        raise ValueError(f"{name} must be an ascending range at or above 71000")
    return range(low, high + 1)


def build_plan(*, opponent: str, enabled: bool, target_sha: str | None = None) -> dict[str, Any]:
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
        "target_sha256": target_sha or TARGET_SHA,
        "rom_sha256": ROM_SHA,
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
        "minimum_development_labels": MIN_DEVELOPMENT_LABELS,
        "minimum_eligible_candidates": MIN_ELIGIBLE_CANDIDATES,
        "max_frames_per_validation": MAX_FRAMES_PER_VALIDATION,
        "frame_budget_per_arm": frame_budget,
        "total_real_frame_budget": len(development) * MAX_FRAMES_PER_VALIDATION + len(ARMS) * frame_budget,
        "common_spend_window": COMMON_FRAME_WINDOW,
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


def collection_identity(
    *,
    stage: str,
    opponent: str,
    student_sha: str | None,
    families: Sequence[Any],
    variants: int,
    label_splits: Sequence[str],
    max_frames: int,
    target_sha: str | None = None,
) -> dict[str, Any]:
    """Identity that must match before a saved collection can be reused."""

    if opponent == "student" and not student_sha:
        raise ValueError("student collection identity requires a student SHA-256")
    if opponent == "ball" and student_sha:
        raise ValueError("ball collection identity must not carry a student SHA-256")
    return {
        "schema": COLLECTION_SCHEMA,
        "stage": str(stage),
        "target_sha256": target_sha or TARGET_SHA,
        "rom_sha256": ROM_SHA,
        "opponent": opponent,
        "student_sha256": student_sha,
        "student_architecture": STUDENT_ARCHITECTURE if student_sha else None,
        "protocol_seed": SEED,
        "family_seeds": [int(entry.seed) for entry in families],
        "variants_per_family": int(variants),
        "label_splits": list(label_splits),
        "prefix_max_steps": 4,
        "max_attempts_per_variant": 8,
        "max_frames": int(max_frames),
    }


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


def matched_spend_window(
    trials: Iterable[Mapping[str, Any]],
    *,
    frame_window: int,
    history_hashes: set[str],
) -> dict[str, Any]:
    """Count unique failures in a complete-trial prefix within a frame window.

    Only whole trials fit; the prefix stops before the first trial whose actual
    frames would cross the common window.  This matches realized emulator spend
    rather than the nominal per-trial cap.
    """

    if frame_window < 0:
        raise ValueError("frame_window must be nonnegative")
    ordered = sorted(trials, key=lambda row: int(row.get("ordinal", 0)))
    included: list[Mapping[str, Any]] = []
    spent = 0
    for row in ordered:
        frames = int(row.get("frames", 0))
        if frames < 0:
            raise ValueError("trial frames must be nonnegative")
        if spent + frames > int(frame_window):
            break
        spent += frames
        included.append(row)
    pool, report = build_failure_pool(included, history_hashes=history_hashes)
    return {
        "frame_window": int(frame_window),
        "frames_counted": spent,
        "trials_available": len(ordered),
        "trials_included": len(included),
        "trials_excluded": len(ordered) - len(included),
        "complete_trials_only": True,
        "unique_first_failures": len(pool),
        "failure_start_sha256": [entry["start_sha256"] for entry in pool],
        "deduplication": report,
    }


def _attach_features(cases: Sequence[Mapping[str, Any]], arena_factory: Any) -> list[dict[str, Any]]:
    return [
        _ensure_features(dict(case), arena_factory, MAX_FRAMES_PER_VALIDATION)
        for case in cases
    ]


def _collection_stats(report: Mapping[str, Any]) -> dict[str, Any]:
    """Actual label attempts and prefix setup from a collection report."""

    trials = list(report.get("trial_rows", ()) or ())
    protocol = report.get("protocol") or {}
    return {
        "attempts": report.get("attempts"),
        "invalid_prefixes": report.get("invalid_prefixes"),
        "duplicate_observations": report.get("duplicate_observations"),
        "unlabeled": report.get("unlabeled"),
        "included": report.get("included"),
        "labeled_cases": report.get("labeled_cases"),
        "unlabeled_search_cases": report.get("unlabeled_search_cases"),
        "outcomes": dict(report.get("outcomes", {})),
        "label_trial_attempts": len(trials),
        "prefix_setup": {
            "max_steps": protocol.get("prefix_max_steps"),
            "generation_attempts": report.get("attempts"),
            "invalid_prefixes": report.get("invalid_prefixes"),
            "duplicate_observations": report.get("duplicate_observations"),
            "label_trial_actual_prefix_frames": sum(
                int(row.get("actual_prefix_frames", 0) or 0) for row in trials
            ),
        },
    }


def eligible_candidate_pool(
    candidate_cases: Sequence[Mapping[str, Any]],
    *,
    development_hashes: set[str],
    history_hashes: set[str],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Exclude development/history starts, deduplicate, before any ranking."""

    kept: list[dict[str, Any]] = []
    excluded_development = 0
    excluded_history = 0
    for case in candidate_cases:
        digest = str(case["obs_sha256"]).lower()
        if digest in development_hashes:
            excluded_development += 1
            continue
        if digest in history_hashes:
            excluded_history += 1
            continue
        kept.append(dict(case))
    collected = len(candidate_cases)
    pool, report = build_confirmation_pool(kept)
    return pool, {
        "collected_candidates": collected,
        "excluded_development_hashes": excluded_development,
        "excluded_history_hashes": excluded_history,
        "duplicate_candidates": len(kept) - len(pool),
        "eligible_unique": len(pool),
    }


def _collect_dataset(
    out: Path,
    *,
    policy: Callable[[np.ndarray], int],
    opponent: Callable[[Any], int],
    families: Sequence[Any],
    variants: int,
    name: str,
    student_sha: str | None,
    label_splits: Sequence[str],
    arena_factory: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Collect labels/cases with the chosen opponent, reusing only exact identity."""

    target_sha = getattr(policy, "sha256", None) or TARGET_SHA
    identity = collection_identity(
        stage=name,
        opponent="student" if student_sha else "ball",
        student_sha=student_sha,
        families=families,
        variants=variants,
        label_splits=label_splits,
        max_frames=MAX_FRAMES_PER_VALIDATION,
        target_sha=target_sha,
    )
    report_file = Path(out) / f"{name}-collection.json"
    if report_file.exists():
        saved = json.loads(report_file.read_text())
        if saved.get("identity") != identity:
            raise RuntimeError(
                f"{name}: saved collection identity differs (target/student SHA, "
                f"opponent or budget); refusing recovery: {report_file}"
            )
        if not isinstance(saved.get("manifest"), Mapping) or not isinstance(saved.get("report"), Mapping):
            raise RuntimeError(f"{name}: saved collection is incomplete; refusing recovery: {report_file}")
        manifest, report = saved["manifest"], saved["report"]
    else:
        manifest, report = collect_manifest(
            arena_factory,
            target_sha,
            policy,
            opponent,
            families=families,
            variants_per_family=variants,
            prefix_max_steps=4,
            max_attempts_per_variant=8,
            max_frames=MAX_FRAMES_PER_VALIDATION,
            seed=SEED,
            label_splits=label_splits,
            protocol_seed=SEED,
            protocol=identity,
        )
        atomic_write_json(report_file, {"identity": identity, "manifest": manifest, "report": report})
    if manifest.get("target_sha256") != target_sha:
        raise ValueError(f"{name}: saved collection target differs")
    if report.get("families") != len(families) or report.get("variants_per_family") != variants:
        raise ValueError(f"{name}: saved collection does not match its families")
    family_ids = {entry.family_id for entry in families}
    if {case["id"].split(":", 1)[0] for case in manifest["cases"]} - family_ids:
        raise ValueError(f"{name}: saved collection contains foreign families")
    if INTEGRITY_FAILURES.intersection(report.get("outcomes", {})):
        raise RuntimeError(f"{name}: simulator integrity failure, see {report_file}")
    return manifest, report


def _run_search(
    *,
    target: Callable[[np.ndarray], int],
    opponent: Callable[[Any], int],
    student_sha: str | None,
    gate: Mapping[str, Any],
    plan: Mapping[str, Any],
    out: Path,
    arena_factory: Any,
) -> dict[str, Any]:
    development = _validate_range("development range", DEVELOPMENT_RANGE)
    candidate = _validate_range("candidate range", CANDIDATE_RANGE)
    development_families = [family(seed, "development") for seed in development]
    candidate_families = [family(seed, "search") for seed in candidate]

    development_manifest, development_report = _collect_dataset(
        out,
        policy=target,
        opponent=opponent,
        families=development_families,
        variants=1,
        name="development",
        student_sha=student_sha,
        label_splits=("development",),
        arena_factory=arena_factory,
    )
    candidate_manifest, candidate_report = _collect_dataset(
        out,
        policy=target,
        opponent=opponent,
        families=candidate_families,
        variants=VARIANTS_PER_FAMILY,
        name="candidate",
        student_sha=student_sha,
        label_splits=(),
        arena_factory=arena_factory,
    )
    development_cases = development_manifest["cases"]
    if len(development_cases) < MIN_DEVELOPMENT_LABELS:
        raise RuntimeError(
            f"development labels {len(development_cases)}; need at least "
            f"{MIN_DEVELOPMENT_LABELS} (requested {len(development)})"
        )
    candidate_cases = candidate_manifest["cases"]

    extra_history = _history_hashes(out)
    development_hashes = {case["obs_sha256"] for case in development_cases}
    pool, eligibility = eligible_candidate_pool(
        candidate_cases,
        development_hashes=development_hashes,
        history_hashes=extra_history,
    )
    requested_candidates = int(plan["candidate_pool_target"])
    eligibility["requested_target"] = requested_candidates
    eligibility["collection_shortfall"] = requested_candidates - len(candidate_cases)
    eligibility["eligible_shortfall"] = requested_candidates - len(pool)
    if len(pool) < MIN_ELIGIBLE_CANDIDATES:
        raise RuntimeError(
            f"eligible candidates {len(pool)}; need at least {MIN_ELIGIBLE_CANDIDATES} "
            f"after excluding development and history hashes "
            f"(collected {len(candidate_cases)}, excluded development "
            f"{eligibility['excluded_development_hashes']}, history "
            f"{eligibility['excluded_history_hashes']})"
        )
    history = development_hashes | extra_history

    development_cases = _attach_features(development_cases, arena_factory)
    pool = _attach_features(pool, arena_factory)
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
            arena_factory=arena_factory,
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

    pools: dict[str, list[dict[str, Any]]] = {}
    deduplication: dict[str, dict[str, int]] = {}
    for arm in ARMS:
        pools[arm], deduplication[arm] = build_failure_pool(
            arm_reports[arm]["trial_rows"], history_hashes=set(history)
        )
    training_pools, pool_size = equal_size_failure_pools(pools)

    actual_totals = {
        arm: int(arm_reports[arm]["cost"]["rollout_frames"]) for arm in ARMS
    }
    minimum_actual_window = min(actual_totals.values())
    matched_spend = {
        "prespecified_common_window": {
            arm: matched_spend_window(
                arm_reports[arm]["trial_rows"],
                frame_window=COMMON_FRAME_WINDOW,
                history_hashes=set(history),
            )
            for arm in ARMS
        },
        "minimum_cumulative_actual_window": {
            "frame_window": minimum_actual_window,
            "model_independent": True,
            "analysis_role": "model-independent companion to the 64-trial study",
            "trials_scheduled_per_arm": VALIDATIONS_PER_ARM,
            "arms": {
                arm: matched_spend_window(
                    arm_reports[arm]["trial_rows"],
                    frame_window=minimum_actual_window,
                    history_hashes=set(history),
                )
                for arm in ARMS
            },
        },
    }

    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        git_commit = "unknown"

    target_sha = getattr(target, "sha256", None) or plan.get("target_sha256") or TARGET_SHA
    protocol = {
        "git_commit": git_commit,
        "target_sha256": target_sha,
        "target_epsilon": EPSILON,
        "protocol_seed": SEED,
        "opponent": plan["opponent"],
        "student_sha256": student_sha,
        "student_architecture": STUDENT_ARCHITECTURE if student_sha else None,
        "formal_gate": dict(gate),
        "plan": dict(plan),
        "classifier_epochs": CLASSIFIER_EPOCHS,
        "development_opponent": "student" if student_sha else "ball",
        "left_policy": {
            "kind": "student" if student_sha else "ball_tracker",
            "frozen": True,
            "epsilon": 0.0 if student_sha else None,
            "sha256": student_sha,
            "reseeded": False,
        },
    }
    scenarios = make_manifest(target_sha, development_cases + pool)
    result = {
        "protocol": protocol,
        "classifier": calibration,
        "counts": {
            "development_cases": len(development_cases),
            "development_failures": int(labels.sum()),
            "candidate_cases": len(candidate_cases),
            "candidate_pool": eligibility,
            "validations_per_arm": VALIDATIONS_PER_ARM,
            "requested": {
                "development_labels": len(development),
                "candidate_cases": requested_candidates,
            },
            "obtained": {
                "development_labels": len(development_cases),
                "candidate_cases": len(candidate_cases),
                "eligible_unique_candidates": len(pool),
            },
            "minimums": {
                "development_labels": MIN_DEVELOPMENT_LABELS,
                "eligible_candidates": MIN_ELIGIBLE_CANDIDATES,
            },
            "shortfalls": {
                "development_labels": len(development) - len(development_cases),
                "candidate_collection": requested_candidates - len(candidate_cases),
                "candidate_eligible": requested_candidates - len(pool),
            },
            "development_collection": _collection_stats(development_report),
            "candidate_collection": _collection_stats(candidate_report),
        },
        "arms": arm_reports,
        "frames": {
            arm: {
                "rollout_frames_including_prefix": actual_totals[arm],
                "prefix_frames": arm_reports[arm]["cost"]["actual_prefix_frames"],
                "budget_cap": plan["frame_budget_per_arm"],
                "realized_window": minimum_actual_window,
            }
            for arm in ARMS
        },
        "matched_spend": matched_spend,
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


def _execute(args: argparse.Namespace, plan: Mapping[str, Any]) -> dict[str, Any]:
    gate = load_formal_gate(args.formal_gate)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    import torch

    torch.set_num_threads(1)
    from miae01_dqn.pong_arena import PongArena, ball_tracker, load_pong_policy
    from tools.pong_imitation_native import load_imitation_policy

    target = load_pong_policy(args.target, args.target_sha, epsilon=EPSILON, seed=SEED)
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
        if float(getattr(student, "epsilon", 0.0)) != 0.0:
            raise RuntimeError("student opponent must remain frozen with epsilon 0")
        opponent = student_opponent(student)
        student_sha = student.sha256
    else:
        opponent = ball_tracker
    return _run_search(
        target=target,
        opponent=opponent,
        student_sha=student_sha,
        gate=gate,
        plan=plan,
        out=out,
        arena_factory=PongArena,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--target-sha", default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--opponent", choices=("ball", "student"), default="ball")
    parser.add_argument("--student", type=Path)
    parser.add_argument("--student-sha", default=None)
    parser.add_argument("--formal-gate", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    if args.target_sha is not None and sha256_file(args.target) != str(args.target_sha).lower():
        parser.error("target checkpoint SHA-256 mismatch")
    if args.opponent == "student" and args.student is None:
        parser.error("--opponent student requires --student")
    if args.opponent != "student" and (args.student is not None or args.student_sha is not None):
        parser.error("student options require --opponent student")
    if args.student is not None and args.student_sha is not None and sha256_file(args.student) != str(args.student_sha).lower():
        parser.error("student checkpoint SHA-256 mismatch")
    if args.execute and args.formal_gate is None:
        parser.error("--execute requires --formal-gate")

    target_sha = sha256_file(args.target)
    plan = build_plan(opponent=args.opponent, enabled=bool(args.execute), target_sha=target_sha)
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
                "prespecified_common_window": {
                    arm: matched["unique_first_failures"]
                    for arm, matched in result["matched_spend"]["prespecified_common_window"].items()
                },
                "minimum_actual_window": {
                    "frame_window": result["matched_spend"]["minimum_cumulative_actual_window"]["frame_window"],
                    "model_independent": True,
                    "unique_first_failures": {
                        arm: matched["unique_first_failures"]
                        for arm, matched in result["matched_spend"]["minimum_cumulative_actual_window"]["arms"].items()
                    },
                },
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
