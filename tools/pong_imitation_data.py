#!/usr/bin/env python3
"""Collect exact teacher-labelled Pong imitation data from supplied openings.

The collector drives the shared :class:`miae01_dqn.pong_arena.PongArena`.  The
frozen target always plays the right paddle at epsilon ``0.05``.  The left
paddle is the scripted teacher :func:`miae01_dqn.pong_arena.ball_tracker`; with
``--student`` the left paddle instead runs a student policy, but every saved
label still comes from the teacher on exactly the same arena state as the
saved observation stack.

One decision is one joint ``arena.step(right, left)`` call (four emulator
frames).  Per row this module records the *pre-step* ``(4, 84, 84)`` uint8
stack, the teacher action at that same instant, the target action, the RAM
phase code, the opening seed, the observation digest and collision evidence.

RAM phase code (uint8):

* ``0`` rally -- high nibble of RAM ``0x0c`` is nonzero (ball in motion);
* ``1`` left waiting -- no motion and owner RAM ``0x12`` is ``0``;
* ``2`` right waiting -- no motion and owner RAM ``0x12`` is anything else.

The owner byte is the last side to hit the ball (``0`` left, ``1`` right,
``0xff`` nobody).  After a point the last hitter serves, so a zero motion byte
with owner ``0`` means the left side is waiting to serve; owner nonzero means
the right side is waiting.  A fresh reset (owner ``0xff``) serves toward the
left, hence phase ``2``.

Budget allocation is deterministic and near-equal per opening family: the
``--decisions`` total is split across families, then across cases inside each
family.  Cases are scheduled round-robin across families so every supplied
family is touched before any family repeats.  A decision cap, a final state or
a timeout only stops collection; it is never reported as a win.

CLI::

    PYTHONPATH=. OMP_NUM_THREADS=1 python tools/pong_imitation_data.py \
        --openings openings.json \
        --target ../MIAE01E1-1-local-training/runs/pong-budget-5m-seed1/agent.pt \
        --out data/train.npz --decisions 20000 --seed 20261201

Optional ``--student PATH --student-sha SHA`` replaces the left behaviour with
a student policy while keeping teacher labels only.  ``--audit-steps N``
replays the first collected case for ``N`` decisions and compares every stored
row exactly.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from miae01_dqn.pong_arena import (
    FRAME_SIZE,
    FRAME_STACK,
    N_ACTIONS,
    TARGET_SHA256,
    PongArena,
    ball_tracker,
    load_pong_policy,
)
from miae01_dqn.pong_failure_search import atomic_write_json, sha256_file

SCHEMA_VERSION = 1
TARGET_EPSILON = 0.05
STUDENT_EPSILON = 0.0
PHASE_RALLY = 0
PHASE_LEFT_WAITING = 1
PHASE_RIGHT_WAITING = 2
TEACHER_REFERENCE = "miae01_dqn.pong_arena.ball_tracker"
OBS_SHAPE = (FRAME_STACK, FRAME_SIZE, FRAME_SIZE)
DEFAULT_MAX_FRAMES = 18_000
_RAM_MOTION = 0x0C
_RAM_OWNER = 0x12


# ---------------------------------------------------------------------------
# deterministic helpers
# ---------------------------------------------------------------------------
def phase_from_ram(ram: np.ndarray) -> int:
    """Return the uint8 phase code from a 128-byte Pong RAM snapshot."""
    value = np.asarray(ram)
    if value.ndim != 1 or value.size <= _RAM_OWNER:
        raise ValueError(f"expected a 128-byte RAM vector, got {value.shape}")
    if (int(value[_RAM_MOTION]) >> 4) != 0:
        return PHASE_RALLY
    return PHASE_LEFT_WAITING if int(value[_RAM_OWNER]) == 0 else PHASE_RIGHT_WAITING


def family_of(case_id: str, explicit: Any = None, seed: Any = None) -> str:
    """Deterministic opening family.

    An explicit ``family`` field wins.  Otherwise the opening's reset seed is
    the family, so a ``train-<seed>`` naming scheme does not collapse every
    opening into one family.  If no seed is available the case id is used.
    """
    if explicit is not None and str(explicit).strip():
        return str(explicit).strip()
    if seed is not None:
        return str(int(seed))
    return str(case_id)


def split_budget(total: int, parts: int) -> list[int]:
    """Split ``total`` into ``parts`` near-equal deterministic integers."""
    if parts <= 0:
        return []
    if total < 0:
        raise ValueError("total budget must be non-negative")
    base, remainder = divmod(int(total), int(parts))
    return [base + (1 if index < remainder else 0) for index in range(parts)]


def build_schedule(
    cases: Sequence[Any],
    families: Sequence[str],
    decisions: int,
) -> tuple[list[int], list[int], list[str]]:
    """Assign per-case caps and return a family-round-robin case order.

    ``cases`` are ``ManifestCase`` objects, ``families`` is parallel to them.
    Returns ``(order, caps, family_order)`` where ``order`` contains case
    indices and ``caps[i]`` is the decision cap for case ``i``.  The caps sum
    exactly to ``decisions``.
    """
    if len(cases) != len(families):
        raise ValueError("cases and families must be parallel")
    unique = sorted(set(families))
    family_caps = dict(zip(unique, split_budget(decisions, len(unique))))
    caps = [0] * len(cases)
    members: dict[str, list[int]] = {name: [] for name in unique}
    for index, family in enumerate(families):
        members[family].append(index)
    for family in unique:
        indices = members[family]
        for index, cap in zip(indices, split_budget(family_caps[family], len(indices))):
            caps[index] = cap
    order: list[int] = []
    longest = max((len(indices) for indices in members.values()), default=0)
    for position in range(longest):
        for family in unique:
            indices = members[family]
            if position < len(indices):
                order.append(indices[position])
    return order, caps, unique


def _derive_seed(seed: int, case: Any, role: str) -> int:
    """Stable 63-bit policy seed for one case and policy role."""
    payload = f"{int(seed)}|{int(case.seed)}|{case.id}|{role}".encode()
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def _obs_digest_bytes(observation: np.ndarray) -> bytes:
    array = np.ascontiguousarray(observation, dtype=np.uint8)
    return hashlib.sha256(array.tobytes()).digest()


def _ball_visible(rgb: np.ndarray) -> bool:
    """Whether the latest RGB frame contains the ball, using tracker geometry."""
    frame = np.asarray(rgb)
    if frame.ndim != 3 or frame.shape[2] < 3:
        raise ValueError(f"expected an RGB frame, got {frame.shape}")
    height = frame.shape[0]
    white = np.all(frame >= 200, axis=2)
    white[:36] = False
    white[max(36, height - 16) :] = False
    return bool(white.any())


def _atomic_savez(path: str | Path, arrays: Mapping[str, np.ndarray]) -> None:
    """Write an uncompressed ``.npz`` atomically with a fixed key order."""
    destination = Path(path)
    if destination.suffix != ".npz":
        raise ValueError(f"--out must end with .npz, got {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            # Uncompressed keeps byte output deterministic and cheap to reload;
            # the frames are already uint8 and Pong data is small per row.
            np.savez(handle, **{key: arrays[key] for key in sorted(arrays)})
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


# ---------------------------------------------------------------------------
# opening input
# ---------------------------------------------------------------------------
def _load_openings(path: str | Path) -> tuple[tuple[Any, ...], list[str], dict[int, Any]]:
    """Load a ``load_holdout_cases``-compatible file plus family metadata."""
    from miae01_dqn.pong_challenger import load_holdout_cases

    source = Path(path)
    raw = json.loads(source.read_bytes())
    raw_cases = raw.get("cases") if isinstance(raw, Mapping) else raw
    if not isinstance(raw_cases, list):
        raise ValueError("openings must be a list or {'cases': [...]}")
    by_id: dict[str, Mapping[str, Any]] = {}
    for index, entry in enumerate(raw_cases):
        if not isinstance(entry, Mapping) or "id" not in entry:
            raise ValueError(f"opening entry {index} must be an object with an id")
        case_id = str(entry["id"])
        if case_id in by_id:
            raise ValueError(f"duplicate opening id {case_id!r}")
        by_id[case_id] = entry
    cases = load_holdout_cases(source)
    families: list[str] = []
    seen_hashes: dict[str, str] = {}
    for case in cases:
        if case.id not in by_id:
            raise ValueError(f"opening case {case.id!r} is missing raw metadata")
        families.append(
            family_of(case.id, by_id[case.id].get("family"), seed=case.seed)
        )
        digest = str(case.obs_sha256).lower()
        if digest in seen_hashes:
            raise ValueError(
                f"opening observations must be disjoint: {case.id!r} and "
                f"{seen_hashes[digest]!r} both declare {digest}"
            )
        seen_hashes[digest] = case.id
    return cases, families, by_id


# ---------------------------------------------------------------------------
# collection
# ---------------------------------------------------------------------------
def collect_cases(
    cases: Sequence[Any],
    families: Sequence[str],
    decisions: int,
    *,
    seed: int,
    arena_factory: Callable[..., Any] = PongArena,
    teacher: Callable[[Any], int] = ball_tracker,
    target_policy: Callable[[np.ndarray], int],
    student_policy: Callable[[np.ndarray], int] | None = None,
    max_frames: int = DEFAULT_MAX_FRAMES,
    audit_steps: int = 0,
) -> dict[str, Any]:
    """Collect rows; return ``{"arrays": ..., "cases": ..., "audit": ...}``.

    ``target_policy`` and ``teacher`` must be callable with an observation or
    arena respectively.  The target always controls the right paddle.  The
    left paddle is the teacher unless ``student_policy`` is provided; in both
    cases ``actions`` stores teacher labels.
    """
    if decisions <= 0:
        raise ValueError("decisions must be positive")
    if len(cases) != len(families):
        raise ValueError("cases and families must be parallel")
    order, caps, family_order = build_schedule(cases, families, decisions)
    family_index = {name: index for index, name in enumerate(family_order)}
    case_family = [family_index[family] for family in families]

    observations = np.empty((decisions, *OBS_SHAPE), dtype=np.uint8)
    actions = np.empty(decisions, dtype=np.int64)
    behavior_actions = np.empty(decisions, dtype=np.int64)
    right_actions = np.empty(decisions, dtype=np.int64)
    phases = np.empty(decisions, dtype=np.uint8)
    opening_seeds = np.empty(decisions, dtype=np.int64)
    replay_seeds = np.empty(decisions, dtype=np.int64)
    target_seeds = np.empty(decisions, dtype=np.int64)
    student_seeds = np.empty(decisions, dtype=np.int64)
    case_indices = np.empty(decisions, dtype=np.int32)
    family_indices = np.empty(decisions, dtype=np.int16)
    decision_indices = np.empty(decisions, dtype=np.int32)
    observation_hashes = np.empty((decisions, 32), dtype=np.uint8)
    ram_motion = np.empty(decisions, dtype=np.uint8)
    ram_owner = np.empty(decisions, dtype=np.uint8)
    ball_visible = np.empty(decisions, dtype=np.uint8)
    collision_side = np.empty(decisions, dtype=np.uint8)
    scores = np.empty((decisions, 2), dtype=np.int16)
    frame_indices = np.empty(decisions, dtype=np.int32)

    case_records: list[dict[str, Any]] = [
        {
            "id": case.id,
            "family": families[index],
            "seed": int(case.seed),
            "prefix_steps": len(case.prefix),
            "split": case.split,
            "failure": bool(case.failure),
            "declared_obs_sha256": case.obs_sha256,
            "decision_cap": caps[index],
            "decisions": 0,
            "first_row": -1,
            "stop_reason": "no_budget" if caps[index] == 0 else "not_run",
            "opening_obs_sha256": None,
            "opening_hash_verified": False,
            "ball_visible_at_start": False,
            "start_phase": None,
            "motion_observed": False,
            "left_collisions": 0,
            "right_collisions": 0,
            "target_policy_seed": None,
            "student_policy_seed": None,
            "final_score": None,
            "final_frames": None,
        }
        for index, case in enumerate(cases)
    ]

    row = 0
    for case_position in order:
        cap = caps[case_position]
        if cap <= 0:
            continue
        case = cases[case_position]
        record = case_records[case_position]
        target_seed = _derive_seed(seed, case, "target")
        student_seed = _derive_seed(seed, case, "student")
        if hasattr(target_policy, "rng"):
            target_policy.rng = np.random.default_rng(target_seed)
        if student_policy is not None and hasattr(student_policy, "rng"):
            student_policy.rng = np.random.default_rng(student_seed)
        record["target_policy_seed"] = int(target_seed)
        record["student_policy_seed"] = int(student_seed) if student_policy is not None else None

        arena = arena_factory(max_frames=int(max_frames))
        try:
            observation = np.asarray(arena.reset(seed=int(case.seed), prefix=case.prefix_list()))
            if observation.shape != OBS_SHAPE or observation.dtype != np.uint8:
                raise ValueError(
                    f"arena.reset returned {observation.shape} {observation.dtype}; "
                    f"expected {OBS_SHAPE} uint8"
                )
            start_digest = _obs_digest_bytes(observation).hex()
            record["opening_obs_sha256"] = start_digest
            if start_digest != case.obs_sha256:
                raise ValueError(
                    f"opening {case.id!r} replay mismatch: {start_digest} != "
                    f"{case.obs_sha256}"
                )
            record["opening_hash_verified"] = True
            record["first_row"] = row
            record["ball_visible_at_start"] = _ball_visible(arena.rgb)
            record["start_phase"] = int(phase_from_ram(arena.ram))
            previous_owner = int(arena.ram[_RAM_OWNER])

            stop_reason = "decision_cap"
            for step in range(cap):
                if row >= decisions:
                    stop_reason = "global_cap"
                    break
                ram = arena.ram
                phase = int(phase_from_ram(ram))
                teacher_action = int(teacher(arena))
                if student_policy is None:
                    left_action = teacher_action
                else:
                    left_action = int(student_policy(observation))
                right_action = int(target_policy(observation))
                for name, action in (
                    ("teacher", teacher_action),
                    ("left", left_action),
                    ("right", right_action),
                ):
                    if not 0 <= action < N_ACTIONS:
                        raise ValueError(
                            f"case {case.id!r} step {step} {name} action "
                            f"{action} is outside [0, {N_ACTIONS})"
                        )

                observations[row] = observation
                actions[row] = teacher_action
                behavior_actions[row] = left_action
                right_actions[row] = right_action
                phases[row] = phase
                opening_seeds[row] = int(case.seed)
                replay_seeds[row] = int(case.seed)
                target_seeds[row] = target_seed
                student_seeds[row] = student_seed if student_policy is not None else -1
                case_indices[row] = case_position
                family_indices[row] = case_family[case_position]
                decision_indices[row] = step
                observation_hashes[row] = np.frombuffer(
                    _obs_digest_bytes(observation), dtype=np.uint8
                )
                ram_motion[row] = int(ram[_RAM_MOTION])
                ram_owner[row] = int(ram[_RAM_OWNER])
                ball_visible[row] = int(_ball_visible(arena.rgb))
                scores[row] = np.asarray(arena.score, dtype=np.int16)
                frame_indices[row] = int(arena.frames)
                if phase == PHASE_RALLY:
                    record["motion_observed"] = True

                (
                    observation,
                    _right_reward,
                    _left_reward,
                    terminated,
                    truncated,
                    _info,
                ) = arena.step(right_action, left_action)

                new_owner = int(arena.ram[_RAM_OWNER])
                collision = 0
                if new_owner == 0 and previous_owner != 0:
                    collision = PHASE_LEFT_WAITING
                    record["left_collisions"] += 1
                elif new_owner == 1 and previous_owner != 1:
                    collision = PHASE_RIGHT_WAITING
                    record["right_collisions"] += 1
                collision_side[row] = collision
                previous_owner = new_owner

                record["decisions"] += 1
                row += 1
                if terminated or truncated:
                    stop_reason = "terminated" if terminated else "truncated"
                    break
            record["stop_reason"] = stop_reason
            record["final_score"] = [int(value) for value in arena.score]
            record["final_frames"] = int(arena.frames)
        finally:
            close = getattr(arena, "close", None)
            if callable(close):
                close()

    if row == 0:
        raise RuntimeError("no decisions were collected")

    arrays = {
        "observations": observations[:row],
        "actions": actions[:row],
        "behavior_actions": behavior_actions[:row],
        "right_actions": right_actions[:row],
        "phases": phases[:row],
        "opening_seeds": opening_seeds[:row],
        "replay_seeds": replay_seeds[:row],
        "target_seeds": target_seeds[:row],
        "student_seeds": student_seeds[:row],
        "case_indices": case_indices[:row],
        "family_indices": family_indices[:row],
        "decision_indices": decision_indices[:row],
        "observation_hashes": observation_hashes[:row],
        "ram_motion": ram_motion[:row],
        "ram_owner": ram_owner[:row],
        "ball_visible": ball_visible[:row],
        "collision_side": collision_side[:row],
        "scores": scores[:row],
        "frames": frame_indices[:row],
    }
    _self_check(arrays)
    duplicate_stats = _duplicate_stats(arrays)
    audit = _replay_audit(
        cases,
        case_records,
        arrays,
        seed=seed,
        arena_factory=arena_factory,
        teacher=teacher,
        max_frames=max_frames,
        steps=audit_steps,
    )
    return {
        "arrays": arrays,
        "cases": case_records,
        "families": family_order,
        "duplicates": duplicate_stats,
        "audit": audit,
        "requested": int(decisions),
        "collected": int(row),
    }


def _self_check(arrays: Mapping[str, np.ndarray]) -> None:
    """Verify stored phase codes and observation digests after copying."""
    observations = arrays["observations"]
    count = observations.shape[0]
    if count == 0:
        raise RuntimeError("empty collection")
    expected = np.where(
        (arrays["ram_motion"].astype(np.uint16) >> 4) != 0,
        PHASE_RALLY,
        np.where(arrays["ram_owner"] == 0, PHASE_LEFT_WAITING, PHASE_RIGHT_WAITING),
    ).astype(np.uint8)
    phase_mismatches = int(np.count_nonzero(expected != arrays["phases"]))
    if phase_mismatches:
        raise RuntimeError(f"phase self-check failed on {phase_mismatches} rows")
    hash_mismatches = 0
    for index in range(count):
        digest = _obs_digest_bytes(observations[index])
        if digest != arrays["observation_hashes"][index].tobytes():
            hash_mismatches += 1
    if hash_mismatches:
        raise RuntimeError(f"observation digest self-check failed on {hash_mismatches} rows")


def _duplicate_stats(arrays: Mapping[str, np.ndarray]) -> dict[str, Any]:
    seen: dict[bytes, tuple[int, int, int]] = {}
    duplicate_rows = 0
    cross_case_duplicate_rows = 0
    conflicts: dict[bytes, int] = {}
    examples: list[dict[str, Any]] = []
    hashes = arrays["observation_hashes"]
    for index in range(hashes.shape[0]):
        key = hashes[index].tobytes()
        action = int(arrays["actions"][index])
        phase = int(arrays["phases"][index])
        case = int(arrays["case_indices"][index])
        if key in seen:
            duplicate_rows += 1
            previous_action, previous_phase, previous_case = seen[key]
            if previous_case != case:
                cross_case_duplicate_rows += 1
            if previous_action != action or previous_phase != phase:
                conflicts[key] = conflicts.get(key, 0) + 1
            if len(examples) < 10:
                examples.append(
                    {
                        "obs_sha256": key.hex(),
                        "first_row": int(seen[key][2]),
                        "duplicate_row": int(index),
                        "first_action": previous_action,
                        "duplicate_action": action,
                        "first_phase": previous_phase,
                        "duplicate_phase": phase,
                    }
                )
        else:
            seen[key] = (action, phase, index)
    return {
        "rows": int(hashes.shape[0]),
        "unique_observations": len(seen),
        "duplicate_rows": duplicate_rows,
        "cross_case_duplicate_rows": cross_case_duplicate_rows,
        "conflicting_hashes": len(conflicts),
        "conflicting_duplicate_rows": int(sum(conflicts.values())),
        "examples": examples,
    }


def _replay_audit(
    cases: Sequence[Any],
    case_records: Sequence[Mapping[str, Any]],
    arrays: Mapping[str, np.ndarray],
    *,
    seed: int,
    arena_factory: Callable[..., Any],
    teacher: Callable[[Any], int],
    max_frames: int,
    steps: int,
) -> dict[str, Any]:
    """Exact replay of the first collected case for ``steps`` decisions."""
    if steps <= 0:
        return {"performed": False, "steps": 0}
    chosen = next(
        (index for index, record in enumerate(case_records) if record["decisions"] > 0),
        None,
    )
    if chosen is None:
        raise RuntimeError("no collected case for replay audit")
    record = case_records[chosen]
    case = cases[chosen]
    first_row = int(record["first_row"])
    count = min(int(steps), int(record["decisions"]))
    arena = arena_factory(max_frames=int(max_frames))
    mismatches: list[dict[str, Any]] = []
    try:
        observation = np.asarray(
            arena.reset(seed=int(case.seed), prefix=case.prefix_list())
        )
        if _obs_digest_bytes(observation).hex() != record["opening_obs_sha256"]:
            mismatches.append({"row": first_row, "field": "opening_obs_sha256"})
        for offset in range(count):
            row = first_row + offset
            if _obs_digest_bytes(observation) != arrays["observation_hashes"][row].tobytes():
                mismatches.append({"row": row, "field": "observations"})
            ram = arena.ram
            if int(phase_from_ram(ram)) != int(arrays["phases"][row]):
                mismatches.append({"row": row, "field": "phase"})
            if int(ram[_RAM_MOTION]) != int(arrays["ram_motion"][row]):
                mismatches.append({"row": row, "field": "ram_motion"})
            if int(ram[_RAM_OWNER]) != int(arrays["ram_owner"][row]):
                mismatches.append({"row": row, "field": "ram_owner"})
            if int(teacher(arena)) != int(arrays["actions"][row]):
                mismatches.append({"row": row, "field": "teacher_action"})
            observation, _, _, _terminated, _truncated, _info = arena.step(
                int(arrays["right_actions"][row]), int(arrays["behavior_actions"][row])
            )
    finally:
        close = getattr(arena, "close", None)
        if callable(close):
            close()
    if mismatches:
        raise RuntimeError(f"replay audit mismatches: {mismatches[:5]}")
    return {
        "performed": True,
        "case_id": case.id,
        "case_index": chosen,
        "steps": count,
        "matched": True,
    }


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------
def _counts(values: np.ndarray) -> dict[str, int]:
    unique, counts = np.unique(values, return_counts=True)
    return {str(int(value)): int(count) for value, count in zip(unique, counts)}


def _family_caps(cases: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    caps: dict[str, int] = {}
    for record in cases:
        family = str(record["family"])
        caps[family] = caps.get(family, 0) + int(record["decision_cap"])
    return caps


def build_metadata(
    result: Mapping[str, Any],
    *,
    openings_path: str | Path,
    openings_sha256: str,
    target_path: str | Path,
    target_sha256: str,
    student_path: str | Path | None,
    student_sha256: str | None,
    seed: int,
    max_frames: int,
    audit_steps: int,
) -> dict[str, Any]:
    arrays = result["arrays"]
    count = int(arrays["observations"].shape[0])
    hashes = arrays["observation_hashes"]
    rows: list[list[Any]] = []
    for index in range(count):
        rows.append(
            [
                index,
                int(arrays["case_indices"][index]),
                int(arrays["decision_indices"][index]),
                int(arrays["replay_seeds"][index]),
                int(arrays["phases"][index]),
                int(arrays["actions"][index]),
                int(arrays["behavior_actions"][index]),
                int(arrays["right_actions"][index]),
                hashes[index].tobytes().hex(),
                int(arrays["ball_visible"][index]),
                int(arrays["scores"][index, 0]),
                int(arrays["scores"][index, 1]),
                int(arrays["collision_side"][index]),
                int(arrays["frames"][index]),
            ]
        )
    teacher_source = inspect.getsourcefile(ball_tracker)
    if teacher_source is None:
        raise RuntimeError("cannot locate the teacher source file")
    teacher_file = Path(teacher_source)
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "tool": "tools/pong_imitation_data.py",
        "count": count,
        "shape": [count, *OBS_SHAPE],
        "dtypes": {
            "observations": "uint8",
            "actions": "int64",
            "behavior_actions": "int64",
            "right_actions": "int64",
            "phases": "uint8",
            "opening_seeds": "int64",
            "replay_seeds": "int64",
            "target_seeds": "int64",
            "student_seeds": "int64",
            "case_indices": "int32",
            "family_indices": "int16",
            "decision_indices": "int32",
            "observation_hashes": "uint8 (N,32)",
            "ram_motion": "uint8",
            "ram_owner": "uint8",
            "ball_visible": "uint8",
            "collision_side": "uint8",
            "scores": "int16 (N,2)",
            "frames": "int32",
        },
        "target": {
            "path": str(target_path),
            "sha256": target_sha256,
            "epsilon": TARGET_EPSILON,
            "role": "right",
        },
        "student": None
        if student_path is None
        else {
            "path": str(student_path),
            "sha256": student_sha256,
            "epsilon": STUDENT_EPSILON,
            "role": "left_behavior",
        },
        "teacher": {
            "reference": TEACHER_REFERENCE,
            "source_file": str(teacher_file),
            "source_file_sha256": sha256_file(teacher_file),
            "capture": "same arena state as the saved pre-step observation",
            "label_role": "left",
        },
        "openings": {
            "path": str(openings_path),
            "sha256": openings_sha256,
            "families": list(result["families"]),
            "family_order": "ascending name; cases round-robin across families",
            "per_family_caps": _family_caps(result["cases"]),
            "per_case_caps": {record["id"]: record["decision_cap"] for record in result["cases"]},
        },
        "seed": int(seed),
        "decisions_requested": int(result["requested"]),
        "decisions_collected": int(result["collected"]),
        "decisions_shortfall": int(result["requested"]) - int(result["collected"]),
        "per_class": {
            "teacher_actions": _counts(arrays["actions"]),
            "behavior_actions": _counts(arrays["behavior_actions"]),
            "right_actions": _counts(arrays["right_actions"]),
            "phases": _counts(arrays["phases"]),
            "collision_side": _counts(arrays["collision_side"]),
            "stop_reasons": {
                reason: sum(1 for record in result["cases"] if record["stop_reason"] == reason)
                for reason in sorted({record["stop_reason"] for record in result["cases"]})
            },
        },
        "per_case": list(result["cases"]),
        "duplicates": result["duplicates"],
        "alignment": {
            "same_step_fields": [
                "observations",
                "actions",
                "phases",
                "ram_motion",
                "ram_owner",
                "ball_visible",
                "scores",
                "frames",
            ],
            "phase_mismatches": 0,
            "observation_hash_mismatches": 0,
            "note": "verified in-process after array copy",
        },
        "replay_audit": result["audit"],
        "controls": {
            "target_epsilon": TARGET_EPSILON,
            "student_epsilon": STUDENT_EPSILON,
            "left_behavior": "student" if student_path is not None else "teacher",
            "teacher_exact": TEACHER_REFERENCE,
            "jitter": False,
            "phase_code": {
                "rally": PHASE_RALLY,
                "left_waiting": PHASE_LEFT_WAITING,
                "right_waiting": PHASE_RIGHT_WAITING,
            },
            "phase_ram": {
                "motion": "0x0c high nibble",
                "owner": "0x12 (0 left last hit, 1 right last hit, 0xff none)",
            },
            "split": "holdout",
            "max_frames_per_case": int(max_frames),
            "audit_steps": int(audit_steps),
            "decision_cap_only": True,
            "partial_episode_is_not_a_win": True,
            "budget_allocation": "near-equal per family, then per case; families round-robin",
        },
        "row_fields": [
            "row",
            "case_index",
            "decision_index",
            "replay_seed",
            "phase",
            "teacher_action",
            "behavior_action",
            "right_action",
            "obs_sha256",
            "ball_visible",
            "score_right",
            "score_left",
            "collision_side",
            "frames",
        ],
        "rows": rows,
    }
    return metadata


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def _nonnegative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--openings", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--target-sha", default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--decisions", type=_positive_int, required=True)
    parser.add_argument("--seed", type=_nonnegative_int, required=True)
    parser.add_argument("--student", type=Path, default=None)
    parser.add_argument("--student-sha", default=None)
    parser.add_argument("--student-architecture", choices=("nature", "native-row", "pixel-geometry"), default="nature")
    parser.add_argument("--audit-steps", type=_nonnegative_int, default=0)
    parser.add_argument("--max-frames-per-case", type=_positive_int, default=DEFAULT_MAX_FRAMES)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.student is None and (args.student_sha is not None or args.student_architecture != "nature"):
        parser.error("student options require --student")
    if args.out.suffix != ".npz":
        parser.error("--out must end with .npz")
    for flag, value in (("--target-sha", args.target_sha), ("--student-sha", args.student_sha)):
        if value is not None:
            digest = value.lower()
            if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
                parser.error(f"{flag} must be 64 lowercase hex characters")

    cases, families, _raw = _load_openings(args.openings)
    openings_sha = sha256_file(args.openings)
    target_policy = load_pong_policy(
        args.target,
        args.target_sha,
        device="cpu",
        epsilon=TARGET_EPSILON,
        seed=0,
    )
    student_policy = None
    if args.student is not None:
        from tools.pong_imitation_native import load_imitation_policy

        student_policy = load_imitation_policy(
            args.student,
            args.student_sha,
            architecture=args.student_architecture,
            device="cpu",
            epsilon=STUDENT_EPSILON,
            seed=0,
        )
    result = collect_cases(
        cases,
        families,
        args.decisions,
        seed=args.seed,
        teacher=ball_tracker,
        target_policy=target_policy,
        student_policy=student_policy,
        max_frames=args.max_frames_per_case,
        audit_steps=args.audit_steps,
    )
    _atomic_savez(args.out, result["arrays"])
    metadata = build_metadata(
        result,
        openings_path=args.openings,
        openings_sha256=openings_sha,
        target_path=args.target,
        target_sha256=target_policy.sha256,
        student_path=args.student,
        student_sha256=student_policy.sha256 if student_policy is not None else None,
        seed=args.seed,
        max_frames=args.max_frames_per_case,
        audit_steps=args.audit_steps,
    )
    metadata["npz_sha256"] = sha256_file(args.out)
    if metadata["student"] is not None:
        metadata["student"]["architecture"] = args.student_architecture
    metadata_path = args.out.with_suffix(".json")
    atomic_write_json(metadata_path, metadata)
    summary = {
        "out": str(args.out),
        "metadata": str(metadata_path),
        "decisions": result["collected"],
        "requested": result["requested"],
        "npz_sha256": metadata["npz_sha256"],
        "teacher_actions": metadata["per_class"]["teacher_actions"],
        "phases": metadata["per_class"]["phases"],
        "duplicates": {
            "duplicate_rows": result["duplicates"]["duplicate_rows"],
            "conflicting_hashes": result["duplicates"]["conflicting_hashes"],
        },
        "replay_audit": result["audit"],
    }
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
