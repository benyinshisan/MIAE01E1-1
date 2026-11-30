"""Prepare outcome-blind Pong imitation openings and evaluate a frozen target.

This is the evaluation-side driver for the pixel-imitation pilot.  It does not
fit or train anything.

``prepare``
    Generates six disjoint, outcome-blind normal-opening files with
    :func:`miae01_dqn.pong_challenger.generate_normal_holdout`.  Starting
    observations already seen in the formal study, the previous search
    mutation rows, or the follow-up candidate/pool files are excluded.  The
    output directory also records the frozen target/ROM hashes and the SHA-256
    of every generated manifest.

``evaluate``
    Plays one opening file with the frozen target on the right and either the
    exact RGB ``pong_arena.ball_tracker`` teacher (acting on the live arena) or
    a loaded student on the left (acting only on the pixel stack, greedy
    argmax).  The frozen target uses epsilon 0.05 and the same per-case RNG
    derivation as ``pong_challenger.evaluate_cases``; the arena keeps the
    18000-frame cap and no assistance is applied to the student.

Pilot and formal opening files are sealed.  Evaluation refuses those two
filenames unless ``--allow-sealed`` is passed after the coordinator freezes
the student and opens the stage.

Typical invocation from the repository root::

    PYTHONPATH=.:/home/benyinshisan/miae01-readiness/pong-challenger-deps \\
    OMP_NUM_THREADS=1 /home/benyinshisan/miae01-readiness/env/bin/python \\
        tools/pong_imitation_eval.py prepare \\
        --out /tmp/imitation-openings \\
        --formal /home/benyinshisan/miae01-readiness/challenger-formal/study \\
        --followup /home/benyinshisan/miae01-readiness/challenger-followup
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Mapping, Sequence
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

import numpy as np

from miae01_dqn.pong_challenger import (
    ACTION_REPEAT,
    DEFAULT_MAX_FRAMES,
    OBS_SHAPE,
    _derive_seed,
    _event_counts,
    _outcome_status,
    _read_score,
    _reseed_if_possible,
    generate_normal_holdout,
    load_holdout_cases,
    stack_sha256,
)

TARGET_SHA256 = "924f554ab4a130a80496926ac95e5e8750649df1be01ab3e2c701cb962d76bf2"
PONG_ROM_SHA256 = "41623e3c26148f96cbe77d56512845d224a63c8fe5bf90e38527155e39ec96d3"
TARGET_EPSILON = 0.05
OPENINGS_SCHEMA_VERSION = 1
EVALUATION_SCHEMA_VERSION = 1

#: prefix/id name and inclusive seed range for every generated family.
OPENING_SPLITS: tuple[tuple[str, int, int], ...] = (
    ("train", 70000, 70039),
    ("validation", 70040, 70047),
    ("diagnostic", 70100, 70119),
    ("pilot", 70200, 70219),
    ("formal", 70300, 70399),
    ("dagger", 70400, 70447),
)

SEALED_OPENING_FILES = frozenset({"pilot-openings.json", "formal-openings.json"})

# Observation-hash containers used by the formal study and follow-up pools.
_OBS_HASH_LIST_KEYS = frozenset(
    {
        "observation_hashes",
        "obs_hashes",
        "distinct_failure_obs_sha256",
        "candidate_obs_sha256",
        "pool_obs_sha256",
    }
)


class ImitationEvalError(RuntimeError):
    """The preparation or evaluation violates the frozen protocol."""


# ---------------------------------------------------------------------------
# small JSON / hash helpers
# ---------------------------------------------------------------------------
def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_hash(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(value, indent=2, sort_keys=True) + "\n"
    handle = tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    )
    try:
        with handle:
            handle.write(encoded)
        os.replace(handle.name, path)
    except BaseException:
        try:
            os.unlink(handle.name)
        except FileNotFoundError:
            pass
        raise


# ---------------------------------------------------------------------------
# observation exclusion collection
# ---------------------------------------------------------------------------
def _hashes_from_value(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        if _is_hash(value):
            yield value
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            yield from _hashes_from_value(item)
    elif isinstance(value, Mapping):
        # Some evidence rows nest the digest one level deeper.
        yield from _walk_observation_hashes(value)


def _walk_observation_hashes(value: Any) -> Iterator[str]:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                yield from _walk_observation_hashes(item)
            elif key.endswith("obs_sha256") or key in _OBS_HASH_LIST_KEYS:
                yield from _hashes_from_value(item)
            else:
                yield from _walk_observation_hashes(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _walk_observation_hashes(item)


def _read_evidence_file(path: Path) -> list[Any]:
    try:
        if path.suffix == ".jsonl":
            records = []
            with path.open("rb") as handle:
                for line_number, raw in enumerate(handle, 1):
                    if not raw.strip():
                        continue
                    try:
                        records.append(json.loads(raw))
                    except json.JSONDecodeError as exc:
                        raise ImitationEvalError(
                            f"{path}:{line_number} is not valid JSON: {exc}"
                        ) from exc
            return records
        return [json.loads(path.read_bytes())]
    except OSError as exc:
        raise ImitationEvalError(f"cannot read evidence file {path}: {exc}") from exc


def collect_excluded_observations(
    roots: Mapping[str, Path],
) -> tuple[set[str], list[dict[str, Any]]]:
    """Collect every observation digest under the given evidence roots.

    Only observation-hash keys are read (``*obs_sha256``,
    ``observation_hashes`` and the follow-up pool aliases).  File-level SHA-256
    values and target hashes are deliberately ignored.
    """
    excluded: set[str] = set()
    sources: list[dict[str, Any]] = []
    for label, root in roots.items():
        root = Path(root)
        if not root.is_dir():
            raise ImitationEvalError(f"{label} directory does not exist: {root}")
        paths = sorted(root.rglob("*.json")) + sorted(root.rglob("*.jsonl"))
        for path in paths:
            if not path.is_file():
                continue
            found: set[str] = set()
            for document in _read_evidence_file(path):
                found.update(_walk_observation_hashes(document))
            if not found:
                continue
            excluded.update(found)
            sources.append(
                {
                    "root": label,
                    "path": str(path.relative_to(root)),
                    "sha256": _sha256_file(path),
                    "observations": len(found),
                }
            )
    return excluded, sources


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------
def prepare_openings(
    out_dir: str | Path,
    *,
    formal_dir: str | Path,
    followup_dir: str | Path,
) -> dict[str, Any]:
    """Generate the six disjoint opening files and their hash manifest."""
    import torch

    from miae01_dqn.pong_arena import PONG_ROM_SHA256 as arena_rom_sha

    if arena_rom_sha != PONG_ROM_SHA256:
        raise ImitationEvalError("pong_arena ROM digest constant changed")

    torch.set_num_threads(1)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    excluded, sources = collect_excluded_observations(
        {"formal": Path(formal_dir), "followup": Path(followup_dir)}
    )
    if not excluded:
        raise ImitationEvalError(
            "no prior observation digests found; refusing to claim disjointness"
        )

    seen = set(excluded)
    files: dict[str, dict[str, Any]] = {}
    split_seeds: dict[str, list[int]] = {}
    for name, first, last in OPENING_SPLITS:
        seeds = list(range(first, last + 1))
        split_seeds[name] = seeds
        opening = generate_normal_holdout(
            seeds, id_prefix=name, excluded_observations=seen
        )
        hashes = {case.obs_sha256 for case in opening.cases}
        if len(hashes) != len(opening.cases):
            raise ImitationEvalError(f"{name}: generated duplicate openings")
        overlap = hashes & seen
        if overlap:
            raise ImitationEvalError(
                f"{name}: {len(overlap)} generated openings overlap prior splits"
            )
        seen.update(hashes)
        filename = f"{name}-openings.json"
        path = out_dir / filename
        payload = {
            "cases": [
                {
                    "id": case.id,
                    "split": case.split,
                    "seed": case.seed,
                    "prefix": case.prefix_list(),
                    "failure": case.failure,
                    "obs_sha256": case.obs_sha256,
                }
                for case in opening.cases
            ]
        }
        _atomic_write_json(path, payload)
        files[filename] = {
            "sha256": _sha256_file(path),
            "cases": len(opening.cases),
            "seed_range_inclusive": [first, last],
            "unique_start_observations": opening.unique_start_observations,
            "prefix_length": opening.prefix_length,
            "candidates_tried": opening.candidates_tried,
        }

    manifest = {
        "schema_version": OPENINGS_SCHEMA_VERSION,
        "target_sha256": TARGET_SHA256,
        "rom_sha256": PONG_ROM_SHA256,
        "target_epsilon": TARGET_EPSILON,
        "max_frames": DEFAULT_MAX_FRAMES,
        "prefix_length": 12,
        "split_seeds": split_seeds,
        "excluded_observations": len(excluded),
        "sources": sources,
        "files": files,
    }
    _atomic_write_json(out_dir / "prepare-manifest.json", manifest)
    return manifest


# ---------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------
def _verify_agent_policy(policy: Any) -> None:
    """Require the loaded student to answer through the original policy API."""
    probe = np.zeros(OBS_SHAPE, dtype=np.uint8)
    values = np.asarray(policy.q_values(probe), dtype=np.float64)
    if values.shape != (6,):
        raise ImitationEvalError(f"student q_values returned shape {values.shape}")
    if not np.isfinite(values).all():
        raise ImitationEvalError("student q_values are not finite")
    action = int(policy(probe))
    if action != int(np.argmax(values)):
        raise ImitationEvalError(
            "student policy call does not match greedy argmax of q_values"
        )


def _rollout_case(
    case: Any,
    *,
    target_policy: Any,
    challenger_policy: Any,
    teacher: bool,
    ball_tracker: Any,
    arena_factory: Any,
    max_frames: int,
) -> dict[str, Any]:
    """One game, mirroring ``evaluate_cases`` while retaining raw rewards.

    The arena factory is called exactly once per case.  Teacher actions come
    from ``ball_tracker(arena)`` on the live rendered frame, never from the
    stacked observation.  Student actions come only from the pixel stack.
    """
    target_seed = _derive_seed(case.seed, "target")
    challenger_seed = _derive_seed(case.seed, "challenger")
    _reseed_if_possible(target_policy, target_seed)
    if challenger_policy is not None:
        _reseed_if_possible(challenger_policy, challenger_seed)

    arena = arena_factory(max_frames=max_frames)
    score = (0, 0)
    raw_right = 0.0
    raw_left = 0.0
    frames = 0
    decisions = 0
    terminated = truncated = False
    ordinary_points = ordinary_left = ordinary_right = 0
    serve_penalties = serve_left = serve_right = 0
    ambiguous = 0
    try:
        obs = np.asarray(arena.reset(seed=case.seed, prefix=case.prefix_list()))
        if obs.shape != OBS_SHAPE:
            raise ImitationEvalError(
                f"arena reset returned {obs.shape}, expected {OBS_SHAPE}"
            )
        start_digest = stack_sha256(obs)
        if case.obs_sha256 != "0" * 64 and start_digest != case.obs_sha256:
            raise ImitationEvalError(
                f"evaluation case {case.id!r} start observation SHA-256 mismatch"
            )
        while True:
            target_action = int(target_policy(obs))
            if teacher:
                challenger_action = int(ball_tracker(arena))
            else:
                challenger_action = int(challenger_policy(obs))
            before = score
            obs, right_reward, left_reward, terminated, truncated, info = arena.step(
                target_action, challenger_action
            )
            score = _read_score(
                info, where=f"evaluation case {case.id!r} step {decisions}"
            )
            normal, serve, bad = _event_counts(info.get("event"))
            ordinary_points += normal
            serve_penalties += serve
            ambiguous += bad
            if info.get("event") == "normal_point":
                ordinary_right += max(0, score[0] - before[0])
                ordinary_left += max(0, score[1] - before[1])
            # Serve penalties are unilateral raw -1 rewards; attribute them
            # from this same rollout without replaying the game.
            if right_reward < 0 and left_reward == 0:
                serve_right += int(round(-right_reward))
            elif left_reward < 0 and right_reward == 0:
                serve_left += int(round(-left_reward))
            raw_right += float(right_reward)
            raw_left += float(left_reward)
            frames = int(info.get("frames", frames + ACTION_REPEAT))
            decisions += 1
            if terminated or truncated:
                break
        status, won = _outcome_status(
            score, terminated=bool(terminated), truncated=bool(truncated)
        )
        return {
            "case_id": case.id,
            "split": case.split,
            "seed": case.seed,
            "prefix": case.prefix_list(),
            "start_obs_sha256": start_digest,
            "challenger_side": "left",
            "target_side": "right",
            "score": {"right": score[0], "left": score[1]},
            "challenger_score": score[1],
            "target_score": score[0],
            "raw_rewards": {"right": raw_right, "left": raw_left},
            "status": status,
            "won": won,
            "tie": status == "tie",
            "timeout": status == "timeout",
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "decisions": decisions,
            "frames": frames,
            "ordinary_points": ordinary_points,
            "ordinary_points_left": ordinary_left,
            "ordinary_points_right": ordinary_right,
            "serve_penalties": serve_penalties,
            "serve_penalties_left": serve_left,
            "serve_penalties_right": serve_right,
            "ambiguous": ambiguous,
        }
    finally:
        close = getattr(arena, "close", None)
        if callable(close):
            close()


def _summarize(games: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    def total(key: str) -> float:
        return float(sum(float(game.get(key, 0)) for game in games))

    return {
        "games": len(games),
        "wins": sum(bool(game["won"]) for game in games),
        "losses": sum(game["status"] == "loss" for game in games),
        "ties": sum(game["status"] == "tie" for game in games),
        "timeouts": sum(game["status"] == "timeout" for game in games),
        "unterminated": sum(game["status"] == "unterminated" for game in games),
        "challenger_score": int(total("challenger_score")),
        "target_score": int(total("target_score")),
        "raw_reward_right": float(
            sum(float(game["raw_rewards"]["right"]) for game in games)
        ),
        "raw_reward_left": float(
            sum(float(game["raw_rewards"]["left"]) for game in games)
        ),
        "ordinary_points": int(total("ordinary_points")),
        "ordinary_points_left": int(total("ordinary_points_left")),
        "ordinary_points_right": int(total("ordinary_points_right")),
        "serve_penalties": int(total("serve_penalties")),
        "serve_penalties_left": int(total("serve_penalties_left")),
        "serve_penalties_right": int(total("serve_penalties_right")),
        "ambiguous": int(total("ambiguous")),
    }


def evaluate_openings(
    openings_path: str | Path,
    *,
    target_path: str | Path,
    policy: str,
    agent_path: str | Path | None = None,
    agent_sha256: str | None = None,
    agent_architecture: str = "nature",
    out_path: str | Path,
    allow_sealed: bool = False,
) -> dict[str, Any]:
    """Evaluate one opening manifest with teacher or loaded student."""
    from miae01_dqn.pong_arena import PongArena, ball_tracker, load_pong_policy

    import torch

    torch.set_num_threads(1)
    openings_path = Path(openings_path)
    if openings_path.name in SEALED_OPENING_FILES and not allow_sealed:
        raise ImitationEvalError(
            f"{openings_path.name} is sealed; pass --allow-sealed only after the "
            "coordinator freezes the student and enables this stage"
        )
    if policy not in {"teacher", "agent"}:
        raise ImitationEvalError(f"unknown policy {policy!r}")
    if policy == "agent":
        if agent_path is None or agent_sha256 is None:
            raise ImitationEvalError("--agent and --agent-sha are required for policy agent")
        if not _is_hash(agent_sha256):
            raise ImitationEvalError("--agent-sha must be 64 lowercase hex digits")
        if agent_architecture == "native-row":
            from tools.pong_imitation_native import load_native_policy

            loader = load_native_policy
        elif agent_architecture == "nature":
            loader = load_pong_policy
        else:
            raise ImitationEvalError(f"unknown agent architecture {agent_architecture!r}")
        challenger = loader(
            agent_path, agent_sha256, device="cpu", epsilon=0.0, seed=0
        )
        _verify_agent_policy(challenger)
    else:
        if agent_path is not None or agent_sha256 is not None or agent_architecture != "nature":
            raise ImitationEvalError("agent options are only valid for policy agent")
        challenger = None

    target = load_pong_policy(
        target_path,
        TARGET_SHA256,
        device="cpu",
        epsilon=TARGET_EPSILON,
        seed=0,
    )
    cases = load_holdout_cases(openings_path)
    if not cases:
        raise ImitationEvalError(f"opening file {openings_path} contains no cases")

    games = [
        _rollout_case(
            case,
            target_policy=target,
            challenger_policy=challenger,
            teacher=policy == "teacher",
            ball_tracker=ball_tracker,
            arena_factory=PongArena,
            max_frames=DEFAULT_MAX_FRAMES,
        )
        for case in cases
    ]
    report = {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "policy": policy,
        "agent_sha256": agent_sha256 if policy == "agent" else None,
        "agent_architecture": agent_architecture if policy == "agent" else None,
        "target_sha256": TARGET_SHA256,
        "target_epsilon": TARGET_EPSILON,
        "max_frames": DEFAULT_MAX_FRAMES,
        "challenger_side": "left",
        "target_side": "right",
        "openings_path": str(openings_path),
        "openings_sha256": _sha256_file(openings_path),
        "win_rule": "left > right and terminated",
        "games": games,
        "summary": _summarize(games),
    }
    _atomic_write_json(Path(out_path), report)
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare", help="generate disjoint opening manifests")
    prepare.add_argument("--out", type=Path, required=True)
    prepare.add_argument("--formal", type=Path, required=True)
    prepare.add_argument("--followup", type=Path, required=True)

    evaluate = sub.add_parser("evaluate", help="evaluate one opening manifest")
    evaluate.add_argument("--openings", type=Path, required=True)
    evaluate.add_argument("--target", type=Path, required=True)
    evaluate.add_argument("--policy", choices=("teacher", "agent"), required=True)
    evaluate.add_argument("--agent", type=Path)
    evaluate.add_argument("--agent-sha")
    evaluate.add_argument("--agent-architecture", choices=("nature", "native-row"), default="nature")
    evaluate.add_argument("--out", type=Path, required=True)
    evaluate.add_argument("--allow-sealed", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            manifest = prepare_openings(
                args.out, formal_dir=args.formal, followup_dir=args.followup
            )
            print(
                f"prepared {len(manifest['files'])} opening files, "
                f"excluding {manifest['excluded_observations']} prior observations",
                flush=True,
            )
        else:
            report = evaluate_openings(
                args.openings,
                target_path=args.target,
                policy=args.policy,
                agent_path=args.agent,
                agent_sha256=args.agent_sha,
                agent_architecture=args.agent_architecture,
                out_path=args.out,
                allow_sealed=args.allow_sealed,
            )
            summary = report["summary"]
            print(
                f"{summary['games']} games: {summary['wins']} wins, "
                f"{summary['losses']} losses, {summary['ties']} ties, "
                f"{summary['timeouts']} timeouts",
                flush=True,
            )
    except ImitationEvalError as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
