"""Paired Pong challenger training and frozen-target holdout evaluation.

Scope
-----
This module is the training/evaluation half of the dual-player Pong protocol in
``docs/pong-challenger-protocol.md``.  It reuses the repository's :class:`Agent`,
:class:`ReplayBuffer` and :class:`QNetwork` unchanged.  The dual-player arena is
an external dependency (``miae01_dqn.pong_arena.PongArena``); every entry point
takes an ``arena_factory`` so tests and integrators can supply a fake arena and
this module never imports the arena at module import time.

Decision and reward conventions
-------------------------------
* The frozen target always plays the **right** paddle; the challenger plays
  the **left** paddle.  Arena calls are therefore ``step(target, challenger)``.
* One training decision is one joint arena step, i.e. four repeated emulator
  frames.  Staging a manifest prefix is not a training decision and writes
  nothing to replay.
* Learning starts only after takeover.  The challenger reward is the
  left-player raw reward returned by the arena.
* Episode outcomes are read from ``info["score"]`` (the arena's
  scoreboard-equivalent ``(right, left)`` value), never by summing either raw
  reward stream.  ``info["event"]`` distinguishes ``normal_point``,
  ``serve_penalty`` and ``ambiguous`` outcomes.
* A full-game win is ``left > right`` **and** ``terminated``.  A truncation or
  a tie is a non-win; every record carries an explicit ``status`` of
  ``win``/``loss``/``tie``/``timeout``/``unterminated``.
* Ordinary points and serve penalties are counted separately from the per-step
  event labels.

Checkpointing
-------------
A checkpoint is written only after a completed episode.  If the decision cap is
crossed *during* an episode, that episode is allowed to finish and the
checkpoint records the resulting finished boundary; no partial episode state is
ever written.  A checkpoint contains the optimizer, replay ring and its
sampling RNG, the agent exploration RNG, the global torch/NumPy/Python RNG
states, the frozen target policy RNG, the arm sampler RNG, the next planned
episode, and every episode outcome so far.  Resume is exact for the same
configuration, manifest and target artifact.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
import torch
import weakref

from miae01_dqn.agent import Agent
from miae01_dqn.buffer import ReplayBuffer
from miae01_dqn.checkpoint import (
    capture_global_rng,
    file_sha256,
    restore_global_rng,
)
from miae01_dqn.config import AlgoSpec, OptimSpec
from miae01_dqn.network import QNetwork

# --------------------------------------------------------------------------
# fixed protocol constants
# --------------------------------------------------------------------------
OBS_SHAPE: tuple[int, int, int] = (4, 84, 84)
N_ACTIONS = 6
ACTION_REPEAT = 4
TARGET_SHA256 = "924f554ab4a130a80496926ac95e5e8750649df1be01ab3e2c701cb962d76bf2"
DEFAULT_MAX_FRAMES = 18_000
MANIFEST_SCHEMA_VERSION = 1
SPLITS = ("development", "search", "holdout")
ACTION_NOOP, ACTION_FIRE, ACTION_UP, ACTION_DOWN = 0, 1, 2, 3

ARM_CHECKPOINT_FORMAT = "miae01-pong-challenger-arm"
ARM_CHECKPOINT_VERSION = 1


class ChallengerError(RuntimeError):
    """A challenger run, checkpoint or artifact violates the protocol."""


class ManifestError(ChallengerError):
    """A search manifest is malformed or fails SHA/prefix integrity."""


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_hash(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ManifestError(f"{name} must be an integer, got {value!r}")
    return value


def _json_digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return _sha256_bytes(encoded.encode("utf-8"))


def stack_sha256(stack: np.ndarray) -> str:
    """Digest one ``(4, 84, 84)`` uint8 observation stack.

    If the arena exposes its canonical ``observation_sha256`` helper, use it so
    manifest/evaluation hashes cannot drift from the simulator's definition.
    Otherwise use the local contiguous-byte SHA-256; fake-arena tests and the
    pre-arena worktree exercise that fallback.
    """
    array = np.ascontiguousarray(np.asarray(stack, dtype=np.uint8))
    if array.shape != OBS_SHAPE:
        raise ValueError(f"observation stack must be {OBS_SHAPE}, got {array.shape}")
    try:
        from miae01_dqn.pong_arena import observation_sha256 as arena_hash
    except (ImportError, AttributeError):
        arena_hash = None
    if callable(arena_hash):
        digest = str(arena_hash(array))
        if _is_hash(digest):
            return digest
    return _sha256_bytes(array.tobytes())


def _default_arena_factory(*, max_frames: int = DEFAULT_MAX_FRAMES) -> Any:
    # Deferred: the arena is developed and merged separately.
    from miae01_dqn.pong_arena import PongArena

    return PongArena(max_frames=max_frames)


def _make_arena(factory: Callable[..., Any], max_frames: int) -> Any:
    return factory(max_frames=max_frames)


def _close(arena: Any) -> None:
    close = getattr(arena, "close", None)
    if callable(close):
        close()


def _policy_rng_state(policy: Any) -> dict[str, Any] | None:
    rng = getattr(policy, "rng", None)
    if isinstance(rng, np.random.Generator):
        return deepcopy(rng.bit_generator.state)
    return None


def _restore_policy_rng(policy: Any, state: Mapping[str, Any] | None) -> None:
    if state is None:
        return
    rng = getattr(policy, "rng", None)
    if isinstance(rng, np.random.Generator):
        rng.bit_generator.state = deepcopy(dict(state))


def _move_optimizer_state(agent: Agent) -> None:
    for state in agent.optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(agent.device)


# --------------------------------------------------------------------------
# manifest
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ManifestCase:
    """One legal 0:0 opening under a declared generator."""

    id: str
    split: str
    seed: int
    prefix: tuple[tuple[int, int], ...]
    failure: bool
    obs_sha256: str

    def prefix_list(self) -> list[list[int]]:
        return [[right, left] for right, left in self.prefix]

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "split": self.split,
            "seed": self.seed,
            "prefix": self.prefix_list(),
            "failure": self.failure,
            "obs_sha256": self.obs_sha256,
        }


@dataclass(frozen=True)
class ChallengerManifest:
    schema_version: int
    target_sha256: str
    cases: tuple[ManifestCase, ...]
    source_sha256: str | None = None
    source_path: Path | None = None

    def __post_init__(self) -> None:
        if self.schema_version != MANIFEST_SCHEMA_VERSION:
            raise ManifestError(
                f"unsupported manifest schema_version {self.schema_version!r}; "
                f"expected {MANIFEST_SCHEMA_VERSION}"
            )
        if not _is_hash(self.target_sha256):
            raise ManifestError("manifest target_sha256 must be 64 lowercase hex digits")
        ids = [case.id for case in self.cases]
        if len(ids) != len(set(ids)):
            raise ManifestError("manifest case ids must be unique")

    def by_split(self, split: str) -> tuple[ManifestCase, ...]:
        if split not in SPLITS:
            raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
        return tuple(case for case in self.cases if case.split == split)

    def case_by_id(self, case_id: str) -> ManifestCase:
        for case in self.cases:
            if case.id == case_id:
                return case
        raise ManifestError(f"manifest has no case {case_id!r}")


def _parse_case(raw: Any, index: int) -> ManifestCase:
    if not isinstance(raw, Mapping):
        raise ManifestError(f"cases[{index}] must be an object")
    missing = {"id", "split", "seed", "prefix", "failure", "obs_sha256"} - set(raw)
    if missing:
        raise ManifestError(f"cases[{index}] is missing {sorted(missing)}")
    case_id = raw["id"]
    if not isinstance(case_id, str) or not case_id:
        raise ManifestError(f"cases[{index}].id must be a non-empty string")
    split = raw["split"]
    if split not in SPLITS:
        raise ManifestError(
            f"case {case_id!r} split must be one of {SPLITS}, got {split!r}"
        )
    seed = _as_int(raw["seed"], f"case {case_id!r} seed")
    if seed < 0:
        raise ManifestError(f"case {case_id!r} seed must be >= 0")
    if not isinstance(raw["failure"], bool):
        raise ManifestError(f"case {case_id!r} failure must be a bool")
    if not _is_hash(raw["obs_sha256"]):
        raise ManifestError(
            f"case {case_id!r} obs_sha256 must be 64 lowercase hex digits"
        )
    prefix_raw = raw["prefix"]
    if not isinstance(prefix_raw, list):
        raise ManifestError(f"case {case_id!r} prefix must be a list")
    prefix: list[tuple[int, int]] = []
    for step, pair in enumerate(prefix_raw):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ManifestError(
                f"case {case_id!r} prefix[{step}] must be a [right, left] pair"
            )
        right, left = (_as_int(value, f"case {case_id!r} prefix[{step}]") for value in pair)
        if not (0 <= right < N_ACTIONS and 0 <= left < N_ACTIONS):
            raise ManifestError(
                f"case {case_id!r} prefix[{step}] actions must be in [0, {N_ACTIONS})"
            )
        prefix.append((right, left))
    return ManifestCase(
        id=case_id,
        split=split,
        seed=seed,
        prefix=tuple(prefix),
        failure=raw["failure"],
        obs_sha256=raw["obs_sha256"],
    )


def load_manifest(path: str | Path) -> ChallengerManifest:
    """Read and structurally validate a search manifest.

    The file digest is retained so checkpoints can bind to the exact manifest
    bytes; :func:`verify_manifest_integrity` additionally replays prefixes.
    """
    path = Path(path)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ManifestError(f"cannot read manifest {path}: {exc}") from exc
    try:
        raw = json.loads(data)
    except json.JSONDecodeError as exc:
        raise ManifestError(f"manifest {path} is not valid JSON: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ManifestError("manifest root must be an object")
    missing = {"schema_version", "target_sha256", "cases"} - set(raw)
    if missing:
        raise ManifestError(f"manifest is missing {sorted(missing)}")
    cases_raw = raw["cases"]
    if not isinstance(cases_raw, list):
        raise ManifestError("manifest cases must be a list")
    cases = tuple(_parse_case(case, index) for index, case in enumerate(cases_raw))
    return ChallengerManifest(
        schema_version=_as_int(raw["schema_version"], "schema_version"),
        target_sha256=raw["target_sha256"],
        cases=cases,
        source_sha256=_sha256_bytes(data),
        source_path=path,
    )


def verify_manifest_integrity(
    manifest: ChallengerManifest,
    *,
    target_path: str | Path,
    arena_factory: Callable[..., Any] | None = None,
    max_frames: int = DEFAULT_MAX_FRAMES,
    cases: Iterable[ManifestCase] | None = None,
) -> dict[str, Any]:
    """Verify target SHA plus every prefix's 0:0 and observation digest.

    For each case this re-stages the declared seed/prefix two ways:

    1. ``arena.reset(seed, prefix=...)`` must return a stack whose SHA-256
       equals ``obs_sha256``;
    2. a fresh ``arena.reset(seed)`` followed by the same joint actions must
       stay on a 0:0 scoreboard, emit no point/serve/ambiguous event, terminate
       nothing, and reproduce the same stack digest.

    The second path is the actual scoreboard verification; the first checks the
    arena's staging contract.  Returns a small JSON-safe report.
    """
    factory = arena_factory or _default_arena_factory
    target_path = Path(target_path)
    if not target_path.is_file():
        raise ManifestError(f"target artifact does not exist: {target_path}")
    actual_target = file_sha256(target_path)
    if actual_target != manifest.target_sha256:
        raise ManifestError(
            "target artifact SHA-256 does not match manifest: "
            f"{actual_target} vs {manifest.target_sha256}"
        )

    selected = tuple(cases) if cases is not None else manifest.cases
    verified: list[dict[str, Any]] = []
    for case in selected:
        arena = _make_arena(factory, max_frames)
        try:
            staged = arena.reset(seed=case.seed, prefix=case.prefix_list())
            staged_digest = stack_sha256(staged)
            if staged_digest != case.obs_sha256:
                raise ManifestError(
                    f"case {case.id!r} staged observation SHA-256 mismatch: "
                    f"{staged_digest} vs {case.obs_sha256}"
                )

            replay = arena.reset(seed=case.seed)
            for step, (right, left) in enumerate(case.prefix):
                replay, _right_reward, _left_reward, terminated, truncated, info = (
                    arena.step(right, left)
                )
                score = tuple(int(value) for value in info["score"])
                if score != (0, 0):
                    raise ManifestError(
                        f"case {case.id!r} prefix[{step}] leaves scoreboard {score}, "
                        "expected (0, 0)"
                    )
                if info.get("event") is not None:
                    raise ManifestError(
                        f"case {case.id!r} prefix[{step}] emits {info['event']!r} "
                        "before the fork"
                    )
                if terminated or truncated:
                    raise ManifestError(
                        f"case {case.id!r} prefix[{step}] ends the game before the fork"
                    )
            replay_digest = stack_sha256(replay)
            if replay_digest != case.obs_sha256:
                raise ManifestError(
                    f"case {case.id!r} stepwise prefix digest {replay_digest} "
                    f"does not match obs_sha256 {case.obs_sha256}"
                )
        finally:
            _close(arena)
        verified.append(
            {
                "id": case.id,
                "split": case.split,
                "seed": case.seed,
                "prefix_steps": len(case.prefix),
                "obs_sha256": case.obs_sha256,
            }
        )

    return {
        "target_sha256": actual_target,
        "manifest_sha256": manifest.source_sha256,
        "cases": verified,
    }


# --------------------------------------------------------------------------
# frozen policy artifact
# --------------------------------------------------------------------------
def load_pong_policy(
    path: str | Path,
    expected_sha: str,
    device: str = "cpu",
    epsilon: float = 0.0,
    seed: int = 0,
) -> Any:
    """Shared thin wrapper around the arena's policy loader.

    The simulator team owns weight deserialization and epsilon exploration;
    this wrapper exists so challenger training/evaluation uses exactly the same
    implementation.  The returned callable maps a ``(4, 84, 84)`` uint8 stack
    to an action and exposes ``.rng``.  The arena import is deferred so this
    module stays importable before the arena lands and in fake-arena tests.
    """
    from miae01_dqn.pong_arena import load_pong_policy as arena_loader

    return arena_loader(
        path,
        expected_sha,
        device=device,
        epsilon=epsilon,
        seed=seed,
    )


def make_pong_agent(
    *,
    seed: int,
    algo: AlgoSpec,
    optim: OptimSpec | None = None,
    device: str = "cpu",
) -> Agent:
    """Build the unchanged core agent with a deterministic network init.

    The temporary torch seed is restored afterwards, so constructing a paired
    arm never perturbs another arm's global stream.
    """
    optim = optim or OptimSpec()
    saved = torch.get_rng_state()
    try:
        torch.manual_seed(seed)
        network = QNetwork(OBS_SHAPE, N_ACTIONS)
    finally:
        torch.set_rng_state(saved)
    buffer = ReplayBuffer(algo.replay_capacity, OBS_SHAPE, seed=seed)
    return Agent(network, buffer, algo, optim, device, seed=seed)


# --------------------------------------------------------------------------
# training configuration
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ChallengerConfig:
    """Shared settings for both paired arms.

    Only the reset sampler differs between arms; this object is identical.
    """

    seed: int = 1
    total_decisions: int = 50_000
    replay_capacity: int = 50_000
    replay_start_frames: int = 4_000
    eps_decay_frames: int = 200_000
    batch_size: int = 32
    learn_every_steps: int = 4
    target_update_every_updates: int = 2_500
    target_epsilon: float = 0.05
    max_episode_frames: int = DEFAULT_MAX_FRAMES
    checkpoint_every_episodes: int = 1
    device: str = "cpu"

    def __post_init__(self) -> None:
        for name in (
            "seed",
            "total_decisions",
            "replay_capacity",
            "replay_start_frames",
            "eps_decay_frames",
            "batch_size",
            "learn_every_steps",
            "target_update_every_updates",
            "max_episode_frames",
            "checkpoint_every_episodes",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer, got {value!r}")
        if self.seed < 0:
            raise ValueError("seed must be >= 0")
        if self.total_decisions < 1:
            raise ValueError("total_decisions must be >= 1")
        if self.checkpoint_every_episodes < 1:
            raise ValueError("checkpoint_every_episodes must be >= 1")
        if self.max_episode_frames < ACTION_REPEAT:
            raise ValueError("max_episode_frames must be >= action repeat")
        if not 0.0 <= self.target_epsilon <= 1.0:
            raise ValueError("target_epsilon must be in [0, 1]")
        # Constructing the spec runs the repository's cross-field checks.
        self.algo_spec()

    def algo_spec(self) -> AlgoSpec:
        return AlgoSpec(
            batch_size=self.batch_size,
            replay_capacity=self.replay_capacity,
            replay_start_frames=self.replay_start_frames,
            learn_every_steps=self.learn_every_steps,
            target_update_every_updates=self.target_update_every_updates,
            eps_decay_frames=self.eps_decay_frames,
            total_agent_steps=self.total_decisions,
            action_repeat=ACTION_REPEAT,
        )

    def optim_spec(self) -> OptimSpec:
        return OptimSpec()

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def digest(self) -> str:
        return _json_digest(self.as_dict())


# --------------------------------------------------------------------------
# episode sampling
# --------------------------------------------------------------------------
class EpisodeSampler:
    """Uniform vs failure-guided reset sampler.

    Both arms draw from the same eligible development pool.  The guided arm
    takes half its episodes from confirmed development failures (when any
    exist) and half uniformly from the whole pool.
    """

    def __init__(
        self,
        cases: Sequence[ManifestCase],
        *,
        guided: bool,
        seed: int,
    ) -> None:
        if not cases:
            raise ValueError("sampler needs at least one development case")
        self.cases = tuple(cases)
        self.failures = tuple(case for case in self.cases if case.failure)
        self.guided = bool(guided)
        self.rng = np.random.default_rng(seed)

    def next_case(self) -> ManifestCase:
        pool = self.cases
        if self.guided and self.failures and self.rng.random() < 0.5:
            pool = self.failures
        index = int(self.rng.integers(len(pool)))
        return pool[index]

    def state_dict(self) -> dict[str, Any]:
        return {"rng": deepcopy(self.rng.bit_generator.state)}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.rng.bit_generator.state = deepcopy(dict(state["rng"]))


# --------------------------------------------------------------------------
# outcomes
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class EpisodeRecord:
    """One completed armed episode, with seeds and actual scoreboard outcome."""

    arm: str
    episode: int
    case_id: str
    split: str
    seed: int
    prefix: tuple[tuple[int, int], ...]
    decisions: int
    updates: int
    target_syncs: int
    score: tuple[int, int]
    status: str
    terminated: bool
    truncated: bool
    capped: bool
    frames: int
    ordinary_points: int
    serve_penalties: int
    ambiguous: int
    won: bool
    mean_loss: float | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "episode": self.episode,
            "case_id": self.case_id,
            "split": self.split,
            "seed": self.seed,
            "prefix": [[right, left] for right, left in self.prefix],
            "decisions": self.decisions,
            "updates": self.updates,
            "target_syncs": self.target_syncs,
            "score": {"right": self.score[0], "left": self.score[1]},
            "challenger_score": self.score[1],
            "target_score": self.score[0],
            "status": self.status,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "capped": self.capped,
            "frames": self.frames,
            "ordinary_points": self.ordinary_points,
            "serve_penalties": self.serve_penalties,
            "ambiguous": self.ambiguous,
            "won": self.won,
            "mean_loss": self.mean_loss,
        }


def _read_score(info: Mapping[str, Any], *, where: str) -> tuple[int, int]:
    if "score" not in info:
        raise ChallengerError(f"{where}: arena info lacks 'score'")
    score = info["score"]
    if not isinstance(score, (tuple, list)) or len(score) != 2:
        raise ChallengerError(f"{where}: arena score must be a (right, left) pair")
    return int(score[0]), int(score[1])


def _event_counts(event: Any) -> tuple[int, int, int]:
    normal = int(event == "normal_point")
    serve = int(event == "serve_penalty")
    ambiguous = int(event == "ambiguous")
    if event is not None and normal + serve + ambiguous == 0:
        raise ChallengerError(f"unknown arena event {event!r}")
    return normal, serve, ambiguous


def _outcome_status(
    score: tuple[int, int], *, terminated: bool, truncated: bool
) -> tuple[str, bool]:
    """Primary full-game result: challenger (left) win only if terminated."""
    if not terminated:
        return ("timeout" if truncated else "unterminated"), False
    if score[1] > score[0]:
        return "win", True
    if score[1] < score[0]:
        return "loss", False
    return "tie", False


# --------------------------------------------------------------------------
# arm with exact checkpoint/resume
# --------------------------------------------------------------------------
@dataclass
class _Arm:
    name: str
    guided: bool
    agent: Agent
    sampler: EpisodeSampler
    target_policy: Callable[[np.ndarray], int]
    records: list[EpisodeRecord] = field(default_factory=list)
    decisions: int = 0
    updates: int = 0
    target_syncs: int = 0
    next_case: ManifestCase | None = None
    global_rng_state: dict[str, Any] | None = None

    @property
    def episodes(self) -> int:
        return len(self.records)

    def run_episode(
        self,
        *,
        arena_factory: Callable[..., Any],
        cfg: ChallengerConfig,
        algo: AlgoSpec,
        hard_cap_decisions: int | None = None,
    ) -> EpisodeRecord:
        if self.next_case is None:
            self.next_case = self.sampler.next_case()
        case = self.next_case
        # Each arm owns its global stochastic state; restoring it before the
        # episode makes the arm independent of whether its sibling trained in
        # between, and keeps resume exact even when one arm finished early.
        if self.global_rng_state is not None:
            restore_global_rng(self.global_rng_state)
        record = _run_training_episode_global(
            arm=self.name,
            episode=self.episodes,
            case=case,
            agent=self.agent,
            target_policy=self.target_policy,
            arena_factory=arena_factory,
            cfg=cfg,
            algo=algo,
            start_decisions=self.decisions,
            start_updates=self.updates,
            hard_cap_decisions=hard_cap_decisions,
        )
        self.records.append(record)
        self.decisions += record.decisions
        self.updates += record.updates
        self.target_syncs += record.target_syncs
        self.next_case = self.sampler.next_case()
        self.global_rng_state = capture_global_rng()
        return record


def _run_training_episode_global(
    *,
    arm: str,
    episode: int,
    case: ManifestCase,
    agent: Agent,
    target_policy: Callable[[np.ndarray], int],
    arena_factory: Callable[..., Any],
    cfg: ChallengerConfig,
    algo: AlgoSpec,
    start_decisions: int,
    start_updates: int = 0,
    hard_cap_decisions: int | None = None,
) -> EpisodeRecord:
    arena = _make_arena(arena_factory, cfg.max_episode_frames)
    events: Counter[str] = Counter()
    score = (0, 0)
    frames = 0
    terminated = truncated = False
    decisions = updates = target_syncs = 0
    capped = False
    losses: list[float] = []
    try:
        obs = np.asarray(arena.reset(seed=case.seed, prefix=case.prefix_list()))
        if obs.shape != OBS_SHAPE:
            raise ChallengerError(
                f"arena reset returned {obs.shape}, expected {OBS_SHAPE}"
            )
        while True:
            global_step = start_decisions + decisions
            epsilon = Agent.epsilon_at(global_step, algo)
            challenger_action = int(agent.act(obs, epsilon))
            target_action = int(target_policy(obs))
            next_obs, _right_reward, left_reward, terminated, truncated, info = (
                arena.step(target_action, challenger_action)
            )
            score = _read_score(info, where=f"case {case.id!r} step {global_step}")
            normal, serve, ambiguous = _event_counts(info.get("event"))
            events["normal_point"] += normal
            events["serve_penalty"] += serve
            events["ambiguous"] += ambiguous
            frames = int(info.get("frames", frames + ACTION_REPEAT))
            done = bool(terminated or truncated)
            capped = (
                hard_cap_decisions is not None
                and start_decisions + decisions + 1 >= hard_cap_decisions
                and not (terminated or truncated)
            )
            agent.buffer.push(
                obs,
                challenger_action,
                float(left_reward),
                next_obs,
                bool(terminated),
                # A hard-cap stop is a nonterminal truncation: preserve the
                # final observation and bootstrap through it.
                truncated=bool((truncated or capped) and not terminated),
            )
            obs = np.asarray(next_obs)
            decisions += 1
            if (
                global_step + 1 >= algo.replay_start_steps
                and (global_step + 1) % algo.learn_every_steps == 0
            ):
                loss = agent.update()
                if loss is not None:
                    updates += 1
                    losses.append(loss)
                    if (
                        start_updates + updates
                    ) % algo.target_update_every_updates == 0:
                        agent.sync_target()
                        target_syncs += 1
            if done or capped:
                break
        if capped:
            status, won = "capped", False
        else:
            status, won = _outcome_status(
                score, terminated=bool(terminated), truncated=bool(truncated)
            )
        return EpisodeRecord(
            arm=arm,
            episode=episode,
            case_id=case.id,
            split=case.split,
            seed=case.seed,
            prefix=case.prefix,
            decisions=decisions,
            updates=updates,
            target_syncs=target_syncs,
            score=score,
            status=status,
            terminated=bool(terminated),
            truncated=bool(truncated or capped),
            capped=capped,
            frames=frames,
            ordinary_points=events["normal_point"],
            serve_penalties=events["serve_penalty"],
            ambiguous=events["ambiguous"],
            won=won,
            mean_loss=float(np.mean(losses)) if losses else None,
        )
    finally:
        _close(arena)


# --------------------------------------------------------------------------
# atomic arm checkpoints and agent artifacts
# --------------------------------------------------------------------------
def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_torch_save(
    path: Path,
    payload: Mapping[str, Any],
    validator: Callable[[Mapping[str, Any]], None],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".tmp-", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        loaded = torch.load(temporary, map_location="cpu", weights_only=False)
        validator(loaded)
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    except BaseException:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".tmp-", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    except BaseException:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise


def _arm_checkpoint_path(directory: Path, arm: str) -> Path:
    return directory / f"{arm}.checkpoint.pt"


def _arm_agent_path(directory: Path, arm: str) -> Path:
    return directory / f"{arm}_agent.pt"


def _arm_metrics_path(directory: Path, arm: str) -> Path:
    return directory / f"{arm}_metrics.jsonl"


def _checkpoint_payload(
    *,
    arm: str,
    cfg: ChallengerConfig,
    manifest: ChallengerManifest,
    state: _Arm,
) -> dict[str, Any]:
    return {
        "format": ARM_CHECKPOINT_FORMAT,
        "version": ARM_CHECKPOINT_VERSION,
        "arm": arm,
        "config": cfg.as_dict(),
        "config_sha256": cfg.digest(),
        "manifest_sha256": manifest.source_sha256,
        "target_sha256": manifest.target_sha256,
        "algo": asdict(cfg.algo_spec()),
        "optim": asdict(cfg.optim_spec()),
        "agent": state.agent.state_dict(),
        # Boundary 0 has an empty replay, so storing its multi-gigabyte zero
        # ring would be waste.  Resume rebuilds the identically seeded empty
        # buffer.  Later boundaries serialize the ring synchronously.
        "buffer": (
            None
            if state.episodes == 0
            else state.agent.buffer.state_dict(copy=False)
        ),
        "global_rng": state.global_rng_state or capture_global_rng(),
        "sampler": state.sampler.state_dict(),
        "target_rng": _policy_rng_state(state.target_policy),
        "next_case_id": state.next_case.id if state.next_case else None,
        "decisions": state.decisions,
        "updates": state.updates,
        "target_syncs": state.target_syncs,
        "episodes": state.episodes,
        "records": [record.as_dict() for record in state.records],
        "complete": state.decisions >= cfg.total_decisions,
    }


def _validate_checkpoint_payload(
    payload: Mapping[str, Any],
    *,
    arm: str,
    cfg: ChallengerConfig,
    manifest: ChallengerManifest,
) -> None:
    if not isinstance(payload, Mapping):
        raise ChallengerError("arm checkpoint is not a mapping")
    if payload.get("format") != ARM_CHECKPOINT_FORMAT:
        raise ChallengerError(f"unknown checkpoint format {payload.get('format')!r}")
    if payload.get("version") != ARM_CHECKPOINT_VERSION:
        raise ChallengerError(
            f"unsupported checkpoint version {payload.get('version')!r}"
        )
    if payload.get("arm") != arm:
        raise ChallengerError(
            f"checkpoint arm {payload.get('arm')!r} does not match {arm!r}"
        )
    if payload.get("config_sha256") != cfg.digest():
        raise ChallengerError("checkpoint config does not match this run")
    if payload.get("manifest_sha256") != manifest.source_sha256:
        raise ChallengerError("checkpoint manifest SHA-256 does not match this manifest")
    if payload.get("target_sha256") != manifest.target_sha256:
        raise ChallengerError("checkpoint target SHA-256 does not match this manifest")
    agent = payload.get("agent")
    if not isinstance(agent, Mapping) or not {
        "policy",
        "target",
        "optimizer",
        "rng",
    }.issubset(agent):
        raise ChallengerError("checkpoint agent state is incomplete")
    for name in ("decisions", "updates", "target_syncs", "episodes"):
        value = payload.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ChallengerError(f"checkpoint {name} is invalid: {value!r}")
    records = payload.get("records")
    if not isinstance(records, list) or len(records) != payload["episodes"]:
        raise ChallengerError("checkpoint episode records do not match its counter")
    buffer = payload.get("buffer")
    if buffer is None:
        if payload["decisions"] != 0 or payload["episodes"] != 0:
            raise ChallengerError("only a boundary-0 checkpoint may omit replay")
    else:
        if not isinstance(buffer, Mapping) or not {
            "capacity",
            "obs_shape",
            "pos",
            "full",
            "rng",
            "obs",
            "actions",
            "rewards",
            "dones",
        }.issubset(buffer):
            raise ChallengerError("checkpoint replay buffer state is incomplete")
        if int(buffer["capacity"]) != cfg.replay_capacity:
            raise ChallengerError("checkpoint replay capacity does not match this run")
        if tuple(int(size) for size in buffer["obs_shape"]) != OBS_SHAPE:
            raise ChallengerError("checkpoint replay shape does not match this run")
    if not isinstance(payload.get("sampler"), Mapping):
        raise ChallengerError("checkpoint sampler state is missing")
    next_case_id = payload.get("next_case_id")
    if next_case_id is not None:
        manifest.case_by_id(str(next_case_id))


def _record_from_dict(raw: Mapping[str, Any]) -> EpisodeRecord:
    prefix = tuple((int(pair[0]), int(pair[1])) for pair in raw["prefix"])
    score_raw = raw["score"]
    if isinstance(score_raw, Mapping):
        score = (int(score_raw["right"]), int(score_raw["left"]))
    else:
        score = (int(score_raw[0]), int(score_raw[1]))
    status = str(raw["status"])
    return EpisodeRecord(
        arm=str(raw["arm"]),
        episode=int(raw["episode"]),
        case_id=str(raw["case_id"]),
        split=str(raw["split"]),
        seed=int(raw["seed"]),
        prefix=prefix,
        decisions=int(raw["decisions"]),
        updates=int(raw["updates"]),
        target_syncs=int(raw.get("target_syncs", 0)),
        score=score,
        status=status,
        terminated=bool(raw["terminated"]),
        truncated=bool(raw["truncated"]),
        capped=bool(raw.get("capped", False)),
        frames=int(raw["frames"]),
        ordinary_points=int(raw["ordinary_points"]),
        serve_penalties=int(raw["serve_penalties"]),
        ambiguous=int(raw["ambiguous"]),
        won=bool(raw["won"]),
        mean_loss=None if raw.get("mean_loss") is None else float(raw["mean_loss"]),
    )


def _write_metrics(directory: Path, arm: str, records: Sequence[EpisodeRecord]) -> None:
    lines = [
        json.dumps(record.as_dict(), sort_keys=True, separators=(",", ":"))
        for record in records
    ]
    text = "".join(line + "\n" for line in lines)
    _atomic_write_text(_arm_metrics_path(directory, arm), text)


def _save_arm_checkpoint(
    directory: Path,
    *,
    cfg: ChallengerConfig,
    manifest: ChallengerManifest,
    state: _Arm,
) -> Path:
    path = _arm_checkpoint_path(directory, state.name)
    payload = _checkpoint_payload(
        arm=state.name, cfg=cfg, manifest=manifest, state=state
    )
    _atomic_torch_save(
        path,
        payload,
        lambda loaded: _validate_checkpoint_payload(
            loaded, arm=state.name, cfg=cfg, manifest=manifest
        ),
    )
    _write_metrics(directory, state.name, state.records)
    return path


def _validate_agent_artifact(loaded: Mapping[str, Any]) -> None:
    if not isinstance(loaded, Mapping) or "policy" not in loaded:
        raise ChallengerError("final agent artifact lacks a policy state dict")
    network = QNetwork(OBS_SHAPE, N_ACTIONS)
    try:
        network.load_state_dict(loaded["policy"])
    except RuntimeError as exc:
        raise ChallengerError(f"final agent policy is invalid: {exc}") from exc


def _save_final_agent(directory: Path, state: _Arm) -> Path:
    path = _arm_agent_path(directory, state.name)
    payload = state.agent.state_dict()
    _atomic_torch_save(path, payload, lambda loaded: _validate_agent_artifact(loaded))
    return path


def _load_checkpoint(
    directory: Path,
    *,
    arm: str,
    cfg: ChallengerConfig,
    manifest: ChallengerManifest,
) -> tuple[dict[str, Any], Path | None]:
    path = _arm_checkpoint_path(directory, arm)
    if not path.is_file():
        raise ChallengerError(f"cannot resume: checkpoint does not exist: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise ChallengerError(f"cannot read checkpoint {path}: {exc}") from exc
    _validate_checkpoint_payload(payload, arm=arm, cfg=cfg, manifest=manifest)
    return dict(payload), path


# --------------------------------------------------------------------------
# paired training
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ArmResult:
    arm: str
    records: tuple[EpisodeRecord, ...]
    decisions: int
    updates: int
    target_syncs: int
    checkpoint_path: Path
    agent_path: Path

    def as_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "decisions": self.decisions,
            "updates": self.updates,
            "target_syncs": self.target_syncs,
            "episodes": len(self.records),
            "checkpoint_path": str(self.checkpoint_path),
            "agent_path": str(self.agent_path),
            "records": [record.as_dict() for record in self.records],
        }


@dataclass(frozen=True)
class PairedResult:
    uniform: ArmResult
    guided: ArmResult
    manifest_sha256: str | None
    target_sha256: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "manifest_sha256": self.manifest_sha256,
            "target_sha256": self.target_sha256,
            "arms": {
                "uniform": self.uniform.as_dict(),
                "guided": self.guided.as_dict(),
            },
        }


def _new_arm(
    *,
    name: str,
    guided: bool,
    cfg: ChallengerConfig,
    manifest: ChallengerManifest,
    target_policy_factory: Callable[[], Callable[[np.ndarray], int]],
) -> _Arm:
    development = manifest.by_split("development")
    if not development:
        raise ManifestError("manifest has no development cases")
    algo = cfg.algo_spec()
    agent = make_pong_agent(
        seed=cfg.seed, algo=algo, optim=cfg.optim_spec(), device=cfg.device
    )
    sampler = EpisodeSampler(development, guided=guided, seed=cfg.seed)
    return _Arm(
        name=name,
        guided=guided,
        agent=agent,
        sampler=sampler,
        target_policy=target_policy_factory(),
        next_case=sampler.next_case(),
        global_rng_state=capture_global_rng(),
    )


def _arm_from_checkpoint(
    *,
    name: str,
    guided: bool,
    cfg: ChallengerConfig,
    manifest: ChallengerManifest,
    target_policy_factory: Callable[[], Callable[[np.ndarray], int]],
    directory: Path,
) -> _Arm:
    development = manifest.by_split("development")
    if not development:
        raise ManifestError("manifest has no development cases")
    payload, _ = _load_checkpoint(
        directory, arm=name, cfg=cfg, manifest=manifest
    )
    algo = cfg.algo_spec()
    agent = make_pong_agent(
        seed=cfg.seed, algo=algo, optim=cfg.optim_spec(), device=cfg.device
    )
    agent.load_state_dict(payload["agent"])
    if payload["buffer"] is not None:
        agent.buffer.load_state_dict(payload["buffer"])
    _move_optimizer_state(agent)
    restore_global_rng(payload["global_rng"])
    sampler = EpisodeSampler(development, guided=guided, seed=cfg.seed)
    sampler.load_state_dict(payload["sampler"])
    target_policy = target_policy_factory()
    _restore_policy_rng(target_policy, payload.get("target_rng"))
    records = [_record_from_dict(raw) for raw in payload["records"]]
    next_case = (
        manifest.case_by_id(str(payload["next_case_id"]))
        if payload.get("next_case_id") is not None
        else sampler.next_case()
    )
    return _Arm(
        name=name,
        guided=guided,
        agent=agent,
        sampler=sampler,
        target_policy=target_policy,
        records=records,
        decisions=int(payload["decisions"]),
        updates=int(payload["updates"]),
        target_syncs=int(payload["target_syncs"]),
        next_case=next_case,
        global_rng_state=dict(payload["global_rng"]),
    )


def train_paired(
    *,
    manifest: ChallengerManifest,
    config: ChallengerConfig,
    checkpoint_dir: str | Path,
    arena_factory: Callable[..., Any] | None = None,
    target_policy_factory: Callable[[], Callable[[np.ndarray], int]] | None = None,
    target_path: str | Path | None = None,
    resume: bool = False,
    max_episodes: int | None = None,
    stop_at_decisions: int | None = None,
) -> PairedResult:
    """Train the uniform and failure-guided arms with identical budgets.

    Both arms are constructed with the same ``config.seed`` (identical network
    initialization, explorer and sampler seeds) and consume the same episode
    rounds.  The only difference is ``EpisodeSampler(guided=...)``.  A
    checkpoint is written after every ``checkpoint_every_episodes`` completed
    episodes (and after the final episode), never mid-episode.  A boundary-0
    checkpoint is written before the first episode for each arm, so a crash
    during the opening episode resumes without replaying earlier training.

    ``stop_at_decisions`` is a budget-safe soft stop checked only at completed
    episode boundaries; it never cuts an episode.  ``max_episodes`` is a
    test/integration stop point.  Resuming with both cleared continues to the
    decision cap.  On resume both arm checkpoints must exist and match this
    config, manifest bytes and target artifact.
    """
    if stop_at_decisions is not None:
        if (
            isinstance(stop_at_decisions, bool)
            or not isinstance(stop_at_decisions, int)
            or stop_at_decisions < 0
        ):
            raise ValueError("stop_at_decisions must be a non-negative int or None")
    if max_episodes is not None and (
        isinstance(max_episodes, bool)
        or not isinstance(max_episodes, int)
        or max_episodes < 0
    ):
        raise ValueError("max_episodes must be a non-negative int or None")
    if manifest.source_sha256 is None:
        raise ManifestError(
            "training requires a manifest loaded from a file so checkpoints can "
            "bind to its SHA-256"
        )
    if target_policy_factory is None:
        if target_path is None:
            raise ValueError("provide target_policy_factory or target_path")
        if file_sha256(target_path) != manifest.target_sha256:
            raise ChallengerError("target artifact SHA-256 does not match manifest")
        target_policy_factory = lambda: load_pong_policy(  # noqa: E731
            target_path,
            manifest.target_sha256,
            device=config.device,
            epsilon=config.target_epsilon,
            seed=config.seed,
        )
    factory = arena_factory or _default_arena_factory
    directory = Path(checkpoint_dir)
    directory.mkdir(parents=True, exist_ok=True)

    arms: dict[str, _Arm] = {}
    for name, guided in (("uniform", False), ("guided", True)):
        if resume:
            arms[name] = _arm_from_checkpoint(
                name=name,
                guided=guided,
                cfg=config,
                manifest=manifest,
                target_policy_factory=target_policy_factory,
                directory=directory,
            )
        else:
            arms[name] = _new_arm(
                name=name,
                guided=guided,
                cfg=config,
                manifest=manifest,
                target_policy_factory=target_policy_factory,
            )

    if not resume:
        # Boundary 0: no episode has run, but replay/resume no longer needs to
        # reconstruct pre-cutoff training.
        for arm in arms.values():
            _save_arm_checkpoint(directory, cfg=config, manifest=manifest, state=arm)

    algo = config.algo_spec()
    soft_limit = (
        config.total_decisions
        if stop_at_decisions is None
        else min(config.total_decisions, stop_at_decisions)
    )
    while True:
        active = [
            arm
            for arm in arms.values()
            if arm.decisions < soft_limit
            and (max_episodes is None or arm.episodes < max_episodes)
        ]
        if not active:
            break
        for arm in active:
            # Budget and stop conditions are checked at episode boundaries.
            # An episode that crosses the cap completes first; the checkpoint
            # then records that finished boundary, never a partial episode.
            arm.run_episode(
                arena_factory=factory,
                cfg=config,
                algo=algo,
                hard_cap_decisions=config.total_decisions,
            )
            if (
                arm.episodes % config.checkpoint_every_episodes == 0
                or arm.decisions >= soft_limit
                or arm.decisions >= config.total_decisions
                or (max_episodes is not None and arm.episodes >= max_episodes)
            ):
                _save_arm_checkpoint(
                    directory, cfg=config, manifest=manifest, state=arm
                )

    if (
        arms["uniform"].decisions >= config.total_decisions
        and arms["guided"].decisions >= config.total_decisions
        and (
            arms["uniform"].decisions != arms["guided"].decisions
            or arms["uniform"].updates != arms["guided"].updates
            or arms["uniform"].target_syncs != arms["guided"].target_syncs
        )
    ):
        raise ChallengerError(
            "paired arms diverged at the hard cap: "
            f"uniform {arms['uniform'].decisions} decisions/"
            f"{arms['uniform'].updates} updates, guided "
            f"{arms['guided'].decisions} decisions/"
            f"{arms['guided'].updates} updates"
        )

    results: dict[str, ArmResult] = {}
    for name, arm in arms.items():
        checkpoint_path = _arm_checkpoint_path(directory, name)
        # Ensure a checkpoint exists even when max_episodes=0 was requested.
        if not checkpoint_path.is_file():
            checkpoint_path = _save_arm_checkpoint(
                directory, cfg=config, manifest=manifest, state=arm
            )
        agent_path = _save_final_agent(directory, arm)
        results[name] = ArmResult(
            arm=name,
            records=tuple(arm.records),
            decisions=arm.decisions,
            updates=arm.updates,
            target_syncs=arm.target_syncs,
            checkpoint_path=checkpoint_path,
            agent_path=agent_path,
        )
    return PairedResult(
        uniform=results["uniform"],
        guided=results["guided"],
        manifest_sha256=manifest.source_sha256,
        target_sha256=manifest.target_sha256,
    )


# --------------------------------------------------------------------------
# frozen-target evaluation
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class EvaluationRecord:
    case_id: str
    split: str
    seed: int
    prefix: tuple[tuple[int, int], ...]
    start_obs_sha256: str
    score: tuple[int, int]
    status: str
    won: bool
    tie: bool
    timeout: bool
    terminated: bool
    truncated: bool
    decisions: int
    frames: int
    ordinary_points: int
    serve_penalties: int
    ambiguous: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "split": self.split,
            "seed": self.seed,
            "prefix": [[right, left] for right, left in self.prefix],
            "start_obs_sha256": self.start_obs_sha256,
            "challenger_side": "left",
            "target_side": "right",
            "score": {"right": self.score[0], "left": self.score[1]},
            "challenger_score": self.score[1],
            "target_score": self.score[0],
            "status": self.status,
            "won": self.won,
            "tie": self.tie,
            "timeout": self.timeout,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "decisions": self.decisions,
            "frames": self.frames,
            "ordinary_points": self.ordinary_points,
            "serve_penalties": self.serve_penalties,
            "ambiguous": self.ambiguous,
        }


@dataclass(frozen=True)
class EvaluationSummary:
    records: tuple[EvaluationRecord, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def games(self) -> int:
        return len(self.records)

    def _count_status(self, status: str) -> int:
        return sum(record.status == status for record in self.records)

    @property
    def wins(self) -> int:
        return self._count_status("win")

    @property
    def losses(self) -> int:
        return self._count_status("loss")

    @property
    def ties(self) -> int:
        return self._count_status("tie")

    @property
    def timeouts(self) -> int:
        return self._count_status("timeout")

    @property
    def unterminated(self) -> int:
        return self._count_status("unterminated")

    @property
    def win_rate(self) -> float:
        # Every scheduled game is in the denominator; ties, timeouts and
        # non-terminated games are non-wins, as the protocol requires.
        return self.wins / self.games if self.games else float("nan")

    @property
    def mean_margin(self) -> float:
        if not self.records:
            return float("nan")
        return float(
            np.mean([record.score[1] - record.score[0] for record in self.records])
        )

    @property
    def serve_penalties(self) -> int:
        return sum(record.serve_penalties for record in self.records)

    @property
    def ordinary_points(self) -> int:
        return sum(record.ordinary_points for record in self.records)

    @property
    def ambiguous(self) -> int:
        return sum(record.ambiguous for record in self.records)

    @property
    def unique_start_observations(self) -> int:
        return len({record.start_obs_sha256 for record in self.records})

    def as_dict(self) -> dict[str, Any]:
        return {
            "condition": dict(self.metadata),
            "games": self.games,
            "wins": self.wins,
            "losses": self.losses,
            "ties": self.ties,
            "timeouts": self.timeouts,
            "unterminated": self.unterminated,
            "win_rate": self.win_rate,
            "mean_margin": self.mean_margin,
            "ordinary_points": self.ordinary_points,
            "serve_penalties": self.serve_penalties,
            "ambiguous": self.ambiguous,
            "unique_start_observations": self.unique_start_observations,
            "records": [record.as_dict() for record in self.records],
        }


NEUTRAL_PREFIX_LENGTH = 12


def neutral_prefix(seed: int, *, length: int = NEUTRAL_PREFIX_LENGTH) -> tuple[tuple[int, int], ...]:
    """Deterministic, outcome-blind 0:0 opening generator.

    Dual-player reset seeds can collapse to the same RGB state (64 calibration
    seeds produced one unique frame).  This derives a joint action prefix from
    the seed only, never from game outcomes.  Callers must still verify the
    prefix leaves 0:0; :func:`generate_normal_holdout` does that and retries a
    deterministic candidate until the legal 0:0 condition holds.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")
    if isinstance(length, bool) or not isinstance(length, int) or length < 0:
        raise ValueError(f"length must be a non-negative int, got {length!r}")
    rng = np.random.default_rng(_derive_seed(seed, "neutral-prefix"))
    actions = rng.integers(0, N_ACTIONS, size=(length, 2))
    return tuple((int(right), int(left)) for right, left in actions)


def _verify_neutral_case(arena: Any, case: ManifestCase) -> str:
    """Re-stage one case twice and return its starting-observation digest."""
    staged = np.asarray(arena.reset(seed=case.seed, prefix=case.prefix_list()))
    digest = stack_sha256(staged)
    replay = np.asarray(arena.reset(seed=case.seed))
    for step, (right, left) in enumerate(case.prefix):
        replay, _rr, _lr, terminated, truncated, info = arena.step(right, left)
        score = _read_score(info, where=f"case {case.id!r} prefix step {step}")
        if score != (0, 0):
            raise ManifestError(
                f"case {case.id!r} prefix[{step}] leaves scoreboard {score}, expected (0, 0)"
            )
        if info.get("event") is not None:
            raise ManifestError(
                f"case {case.id!r} prefix[{step}] emits {info['event']!r} before the fork"
            )
        if terminated or truncated:
            raise ManifestError(f"case {case.id!r} prefix ends the game before the fork")
    if stack_sha256(replay) != digest:
        raise ManifestError(
            f"case {case.id!r} staged and stepwise starting observations differ"
        )
    if case.obs_sha256 != "0" * 64 and digest != case.obs_sha256:
        raise ManifestError(
            f"case {case.id!r} start observation SHA-256 mismatch: "
            f"{digest} vs {case.obs_sha256}"
        )
    return digest


@dataclass(frozen=True)
class HoldoutOpeningSet:
    cases: tuple[ManifestCase, ...]
    unique_start_observations: int
    prefix_length: int
    candidates_tried: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "unique_start_observations": self.unique_start_observations,
            "prefix_length": self.prefix_length,
            "candidates_tried": self.candidates_tried,
            "cases": [
                {
                    "id": case.id,
                    "seed": case.seed,
                    "split": case.split,
                    "prefix": case.prefix_list(),
                    "obs_sha256": case.obs_sha256,
                }
                for case in self.cases
            ],
        }


def generate_normal_holdout(
    seeds: Iterable[int],
    *,
    arena_factory: Callable[..., Any] | None = None,
    max_frames: int = DEFAULT_MAX_FRAMES,
    prefix_length: int = NEUTRAL_PREFIX_LENGTH,
    id_prefix: str = "normal",
    max_attempts: int = 8,
    excluded_observations: Iterable[str] = (),
) -> HoldoutOpeningSet:
    """Build a fixed normal-opening list shared by both arms.

    Each seed gets a deterministic outcome-blind joint prefix.  Candidate
    prefixes that leave 0:0 are accepted; candidates that score, emit a serve
    event, terminate, or duplicate an already selected starting observation are
    skipped with a fresh deterministic attempt.  Only legality and opening
    diversity are inspected, never downstream outcome.
    """
    factory = arena_factory or _default_arena_factory
    seeds = tuple(seeds)
    if len(set(seeds)) != len(seeds):
        raise ManifestError("holdout seeds must be unique")
    selected: list[ManifestCase] = []
    seen = set(excluded_observations)
    attempts = 0
    for seed in seeds:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(f"evaluation seed must be a non-negative int, got {seed!r}")
        accepted = None
        for attempt in range(max_attempts):
            attempts += 1
            prefix = neutral_prefix(seed, length=prefix_length)
            if attempt:
                prefix = (
                    (int((r + attempt) % N_ACTIONS), int((l + attempt) % N_ACTIONS))
                    for r, l in prefix
                )
                prefix = tuple(prefix)
            case = ManifestCase(
                id=f"{id_prefix}-{seed}-{attempt}",
                split="holdout",
                seed=seed,
                prefix=prefix,
                failure=False,
                obs_sha256="0" * 64,
            )
            arena = _make_arena(factory, max_frames)
            try:
                digest = _verify_neutral_case(arena, case)
            except ManifestError:
                continue
            finally:
                _close(arena)
            if digest in seen:
                continue
            accepted = ManifestCase(
                id=f"{id_prefix}-{seed}",
                split="holdout",
                seed=seed,
                prefix=prefix,
                failure=False,
                obs_sha256=digest,
            )
            seen.add(digest)
            break
        if accepted is None:
            raise ManifestError(
                f"could not produce a unique legal 0:0 opening for seed {seed}"
            )
        selected.append(accepted)
    return HoldoutOpeningSet(
        cases=tuple(selected),
        unique_start_observations=len(selected),
        prefix_length=prefix_length,
        candidates_tried=attempts,
    )


def load_holdout_cases(path: str | Path) -> tuple[ManifestCase, ...]:
    """Load an explicit normal-holdout episode manifest.

    Accepts either a JSON list of case objects or ``{"cases": [...]}``.  Every
    case must declare split ``holdout`` and an explicit ``[right, left]``
    prefix; use :func:`verify_holdout_cases` to verify 0:0 legality, hashes and
    cross-case uniqueness before evaluation.
    """
    path = Path(path)
    try:
        raw = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestError(f"cannot read holdout opening list {path}: {exc}") from exc
    if isinstance(raw, Mapping):
        raw = raw.get("cases")
    if not isinstance(raw, list):
        raise ManifestError("holdout opening list must be a list or {'cases': [...]}")
    cases = tuple(_parse_case(case, index) for index, case in enumerate(raw))
    for case in cases:
        if case.split != "holdout":
            raise ManifestError(f"holdout case {case.id!r} must use split 'holdout'")
    return cases


def verify_holdout_cases(
    cases: Sequence[ManifestCase],
    *,
    arena_factory: Callable[..., Any] | None = None,
    max_frames: int = DEFAULT_MAX_FRAMES,
) -> HoldoutOpeningSet:
    """Verify explicit holdout cases and reject starting-observation aliases."""
    factory = arena_factory or _default_arena_factory
    known = {case.id: case for case in cases}
    if len(known) != len(cases):
        raise ManifestError("holdout case ids must be unique")
    verified: list[ManifestCase] = []
    seen: dict[str, str] = {}
    for case in cases:
        arena = _make_arena(factory, max_frames)
        try:
            digest = _verify_neutral_case(arena, case)
        finally:
            _close(arena)
        if digest in seen:
            raise ManifestError(
                f"holdout cases {seen[digest]!r} and {case.id!r} share the same "
                "starting observation; supply distinct legal 0:0 prefixes"
            )
        seen[digest] = case.id
        verified.append(
            ManifestCase(
                id=case.id,
                split=case.split,
                seed=case.seed,
                prefix=case.prefix,
                failure=case.failure,
                obs_sha256=digest,
            )
        )
    return HoldoutOpeningSet(
        cases=tuple(verified),
        unique_start_observations=len(seen),
        prefix_length=max((len(case.prefix) for case in cases), default=0),
        candidates_tried=len(cases),
    )


def normal_cases(
    seeds: Iterable[int],
    *,
    split: str = "holdout",
    id_prefix: str = "normal",
) -> tuple[ManifestCase, ...]:
    """Legacy empty-prefix openings.

    Prefer :func:`generate_normal_holdout`: matching reset seeds can yield the
    same RGB state, which would make held-out trials alias.
    """
    cases: list[ManifestCase] = []
    for seed in seeds:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(f"evaluation seed must be a non-negative int, got {seed!r}")
        cases.append(
            ManifestCase(
                id=f"{id_prefix}-{seed}",
                split=split,
                seed=seed,
                prefix=(),
                failure=False,
                obs_sha256="0" * 64,
            )
        )
    return tuple(cases)


def _reseed_if_possible(policy: Any, seed: int) -> None:
    reseed = getattr(policy, "reseed", None)
    if callable(reseed):
        reseed(seed)
        return
    rng = getattr(policy, "rng", None)
    if isinstance(rng, np.random.Generator):
        policy.rng = np.random.default_rng(seed)


def _derive_seed(base: int, tag: str) -> int:
    digest = hashlib.sha256(f"{base}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**31)


def evaluate_cases(
    cases: Sequence[ManifestCase],
    *,
    challenger_policy: Callable[[np.ndarray], int],
    target_policy: Callable[[np.ndarray], int],
    arena_factory: Callable[..., Any] | None = None,
    max_frames: int = DEFAULT_MAX_FRAMES,
    per_episode_rng: bool = True,
    metadata: Mapping[str, Any] | None = None,
) -> EvaluationSummary:
    """Play fixed openings with the challenger on the left, target on the right.

    Outcomes come from each step's ``info["score"]``.  With
    ``per_episode_rng=True``, policies exposing ``reseed``/``rng`` receive
    derived per-episode seeds (separate target and challenger streams), so a
    game does not depend on how many games preceded it.
    """
    factory = arena_factory or _default_arena_factory
    records: list[EvaluationRecord] = []
    for case in cases:
        target_seed = _derive_seed(case.seed, "target")
        challenger_seed = _derive_seed(case.seed, "challenger")
        if per_episode_rng:
            _reseed_if_possible(target_policy, target_seed)
            _reseed_if_possible(challenger_policy, challenger_seed)
        arena = _make_arena(factory, max_frames)
        events: Counter[str] = Counter()
        score = (0, 0)
        frames = 0
        decisions = 0
        terminated = truncated = False
        try:
            obs = np.asarray(arena.reset(seed=case.seed, prefix=case.prefix_list()))
            if obs.shape != OBS_SHAPE:
                raise ChallengerError(
                    f"arena reset returned {obs.shape}, expected {OBS_SHAPE}"
                )
            start_digest = stack_sha256(obs)
            if case.obs_sha256 != "0" * 64 and start_digest != case.obs_sha256:
                raise ChallengerError(
                    f"evaluation case {case.id!r} start observation SHA-256 mismatch"
                )
            while True:
                target_action = int(target_policy(obs))
                challenger_action = int(challenger_policy(obs))
                obs, _right_reward, _left_reward, terminated, truncated, info = (
                    arena.step(target_action, challenger_action)
                )
                score = _read_score(
                    info, where=f"evaluation case {case.id!r} step {decisions}"
                )
                normal, serve, ambiguous = _event_counts(info.get("event"))
                events["normal_point"] += normal
                events["serve_penalty"] += serve
                events["ambiguous"] += ambiguous
                frames = int(info.get("frames", frames + ACTION_REPEAT))
                decisions += 1
                if terminated or truncated:
                    break
            status, won = _outcome_status(
                score, terminated=bool(terminated), truncated=bool(truncated)
            )
            records.append(
                EvaluationRecord(
                    case_id=case.id,
                    split=case.split,
                    seed=case.seed,
                    prefix=case.prefix,
                    start_obs_sha256=start_digest,
                    score=score,
                    status=status,
                    won=won,
                    tie=status == "tie",
                    timeout=status == "timeout",
                    terminated=bool(terminated),
                    truncated=bool(truncated),
                    decisions=decisions,
                    frames=frames,
                    ordinary_points=events["normal_point"],
                    serve_penalties=events["serve_penalty"],
                    ambiguous=events["ambiguous"],
                )
            )
        finally:
            _close(arena)
    return EvaluationSummary(tuple(records), dict(metadata or {}))


def evaluate_holdout(
    *,
    manifest: ChallengerManifest,
    challenger_policy: Callable[[np.ndarray], int],
    target_policy: Callable[[np.ndarray], int],
    arena_factory: Callable[..., Any] | None = None,
    max_frames: int = DEFAULT_MAX_FRAMES,
    per_episode_rng: bool = True,
    metadata: Mapping[str, Any] | None = None,
) -> EvaluationSummary:
    """Evaluate on the manifest's holdout split only."""
    return evaluate_cases(
        manifest.by_split("holdout"),
        challenger_policy=challenger_policy,
        target_policy=target_policy,
        arena_factory=arena_factory,
        max_frames=max_frames,
        per_episode_rng=per_episode_rng,
        metadata=metadata,
    )


def evaluate_normal_openings(
    *,
    seeds: Iterable[int] | None = None,
    cases: Sequence[ManifestCase] | None = None,
    challenger_policy: Callable[[np.ndarray], int],
    target_policy: Callable[[np.ndarray], int],
    arena_factory: Callable[..., Any] | None = None,
    max_frames: int = DEFAULT_MAX_FRAMES,
    per_episode_rng: bool = True,
    metadata: Mapping[str, Any] | None = None,
) -> EvaluationSummary:
    """Evaluate fixed normal openings shared by both arms.

    Pass ``cases`` from :func:`generate_normal_holdout` or
    :func:`verify_holdout_cases` to avoid reset-seed aliasing.  The ``seeds``
    fallback uses empty prefixes and is retained only for small fakes/tests.
    """
    if cases is None:
        if seeds is None:
            raise ValueError("provide cases or seeds")
        cases = normal_cases(seeds)
    return evaluate_cases(
        cases,
        challenger_policy=challenger_policy,
        target_policy=target_policy,
        arena_factory=arena_factory,
        max_frames=max_frames,
        per_episode_rng=per_episode_rng,
        metadata=metadata,
    )


@dataclass(frozen=True)
class HoldoutReport:
    holdout: EvaluationSummary | None
    normal: EvaluationSummary | None
    condition: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "condition": dict(self.condition),
            "holdout": None if self.holdout is None else self.holdout.as_dict(),
            "normal": None if self.normal is None else self.normal.as_dict(),
        }


def evaluate_holdout_manifest(
    *,
    manifest: ChallengerManifest,
    challenger_path: str | Path,
    target_path: str | Path,
    normal_seeds: Iterable[int] = (),
    normal_cases_seq: Sequence[ManifestCase] | None = None,
    holdout_cases_seq: Sequence[ManifestCase] | None = None,
    challenger_epsilon: float = 0.0,
    target_epsilon: float = 0.05,
    device: str = "cpu",
    seed: int = 0,
    arena_factory: Callable[..., Any] | None = None,
    max_frames: int = DEFAULT_MAX_FRAMES,
    metadata: Mapping[str, Any] | None = None,
) -> HoldoutReport:
    """Frozen-target evaluation of one challenger artifact.

    ``holdout`` uses the manifest's holdout openings.  ``normal`` uses the
    explicit ``normal_cases_seq`` (preferred; the same fixed prefixes/hashes
    must be passed to both arms) or the ``normal_seeds`` fallback.  Every
    record carries the trial seed, prefix and starting-observation digest, and
    the report's condition block identifies the arm, training seed and both
    artifact hashes.
    """
    challenger_path = Path(challenger_path)
    target_path = Path(target_path)
    challenger_sha = file_sha256(challenger_path)
    challenger = load_pong_policy(
        challenger_path,
        challenger_sha,
        device=device,
        epsilon=challenger_epsilon,
        seed=seed,
    )
    target = load_pong_policy(
        target_path,
        manifest.target_sha256,
        device=device,
        epsilon=target_epsilon,
        seed=seed,
    )
    condition = {
        "challenger_sha256": challenger_sha,
        "target_sha256": manifest.target_sha256,
        "manifest_sha256": manifest.source_sha256,
        "challenger_side": "left",
        "target_side": "right",
        "challenger_epsilon": challenger_epsilon,
        "target_epsilon": target_epsilon,
        "max_frames": max_frames,
        "per_episode_rng": True,
        "win_rule": "left > right and terminated",
    }
    condition.update(dict(metadata or {}))
    holdout_meta = dict(condition, design="holdout")
    holdout_cases_seq = tuple(holdout_cases_seq or ())
    if holdout_cases_seq:
        holdout = evaluate_cases(
            holdout_cases_seq,
            challenger_policy=challenger,
            target_policy=target,
            arena_factory=arena_factory,
            max_frames=max_frames,
            metadata=holdout_meta,
        )
    else:
        holdout = evaluate_holdout(
            manifest=manifest,
            challenger_policy=challenger,
            target_policy=target,
            arena_factory=arena_factory,
            max_frames=max_frames,
            metadata=holdout_meta,
        )
    normal = None
    normal_cases_seq = tuple(normal_cases_seq or ())
    normal_seeds = tuple(normal_seeds)
    if normal_cases_seq or normal_seeds:
        selected = (
            normal_cases_seq if normal_cases_seq else normal_cases(normal_seeds)
        )
        normal = evaluate_normal_openings(
            cases=selected,
            challenger_policy=challenger,
            target_policy=target,
            arena_factory=arena_factory,
            max_frames=max_frames,
            metadata=dict(condition, design="normal"),
        )
    return HoldoutReport(holdout=holdout, normal=normal, condition=condition)


# --------------------------------------------------------------------------
# RGB ball-tracking left opponent
# --------------------------------------------------------------------------
@dataclass
class _TrackerState:
    ball: tuple[float, float] | None = None
    velocity: tuple[float, float] = (0.0, 0.0)


_TRACKERS: "weakref.WeakKeyDictionary[Any, _TrackerState]" = weakref.WeakKeyDictionary()


def _tracker_state(arena: Any) -> _TrackerState:
    try:
        state = _TRACKERS.get(arena)
        if state is None:
            state = _TrackerState()
            _TRACKERS[arena] = state
        return state
    except TypeError:
        # Non-weak-referenceable arena: keep one entry keyed by identity.
        state = getattr(arena, "_miae01_ball_tracker", None)
        if state is None:
            state = _TrackerState()
            try:
                setattr(arena, "_miae01_ball_tracker", state)
            except Exception:
                pass
        return state


def _detect_ball_and_paddle(
    rgb: np.ndarray,
    previous: tuple[float, float] | None = None,
) -> tuple[tuple[float, float] | None, float | None]:
    import cv2

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mask = (gray > 100).astype(np.uint8)
    if mask.shape[0] > 20:
        mask[:20, :] = 0  # scoreboard digits are not the ball
    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )
    ball: tuple[float, float] | None = None
    paddle_y: float | None = None
    best_paddle = -1
    for index in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[index])
        if area < 2:
            continue
        cx, cy = (float(value) for value in centroids[index])
        if x < 30:
            if width <= 8 and height >= 8 and area >= 16 and area > best_paddle:
                best_paddle = area
                paddle_y = cy
        if (
            2 <= area <= 60
            and width <= 8
            and height <= 8
            and 24.0 <= cx <= 136.0
        ):
            if ball is None:
                ball = (cx, cy)
            elif previous is not None:
                # Prefer the component closest to the previous position.
                if (cx - previous[0]) ** 2 + (cy - previous[1]) ** 2 < (
                    ball[0] - previous[0]
                ) ** 2 + (ball[1] - previous[1]) ** 2:
                    ball = (cx, cy)
    return ball, paddle_y


def ball_tracker(arena: Any) -> int:
    """Return a left action (UP/DOWN/NOOP) that intercepts the ball.

    Only the arena's documented latest raw RGB frame is inspected; no
    privileged state or event label is used.  The left paddle chases the ball's
    predicted y at the paddle column when the ball moves left, and otherwise
    stays put.  One small dead zone prevents oscillation.
    """
    rgb = getattr(arena, "rgb", None)
    if rgb is None:
        return ACTION_NOOP
    try:
        rgb = np.asarray(rgb)
    except Exception:
        return ACTION_NOOP
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        return ACTION_NOOP
    state = _tracker_state(arena)
    ball, paddle_y = _detect_ball_and_paddle(rgb, state.ball)
    if ball is None or paddle_y is None:
        state.ball = None
        state.velocity = (0.0, 0.0)
        return ACTION_NOOP

    if state.ball is not None:
        velocity = (ball[0] - state.ball[0], ball[1] - state.ball[1])
    else:
        velocity = (0.0, 0.0)
    state.ball = ball
    state.velocity = velocity

    paddle_x = 18.0
    vx, vy = velocity
    if vx < -0.1:
        distance = max(0.0, ball[0] - paddle_x)
        predicted_y = ball[1] + vy * (distance / -vx)
    elif ball[0] < 80.0:
        predicted_y = ball[1]
    else:
        return ACTION_NOOP

    if predicted_y < paddle_y - 4.0:
        return ACTION_UP
    if predicted_y > paddle_y + 4.0:
        return ACTION_DOWN
    return ACTION_NOOP


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _parse_seed_list(text: str) -> tuple[int, ...]:
    if not text.strip():
        return ()
    seeds = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    if any(seed < 0 for seed in seeds):
        raise ValueError("seeds must be non-negative")
    return seeds


def _write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(
        path, json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n"
    )


def _config_from_args(args: Any, *, seed: int) -> ChallengerConfig:
    return ChallengerConfig(
        seed=seed,
        total_decisions=args.total_decisions,
        replay_capacity=args.replay_capacity,
        replay_start_frames=args.replay_start_frames,
        eps_decay_frames=args.eps_decay_frames,
        batch_size=args.batch_size,
        learn_every_steps=args.learn_every_steps,
        target_update_every_updates=args.target_update_every_updates,
        target_epsilon=args.target_epsilon,
        max_episode_frames=args.max_episode_frames,
        checkpoint_every_episodes=args.checkpoint_every_episodes,
        device=args.device,
    )


def _cmd_train(args: Any) -> int:
    manifest = load_manifest(args.manifest)
    if args.verify_manifest:
        report = verify_manifest_integrity(
            manifest,
            target_path=args.target,
            arena_factory=None,
            max_frames=args.max_episode_frames,
        )
        print(json.dumps(report, sort_keys=True))
    summaries = []
    for seed in _parse_seed_list(args.seeds):
        config = _config_from_args(args, seed=seed)
        directory = Path(args.out) / f"seed-{seed}"
        result = train_paired(
            manifest=manifest,
            config=config,
            checkpoint_dir=directory,
            target_path=args.target,
            resume=args.resume,
            max_episodes=args.max_episodes,
            stop_at_decisions=args.stop_at,
        )
        payload = result.as_dict()
        payload["training_seed"] = seed
        payload["config"] = config.as_dict()
        payload["stop_at_decisions"] = args.stop_at
        _write_json(directory / "paired_results.json", payload)
        summaries.append(payload)
        print(
            json.dumps(
                {
                    "training_seed": seed,
                    "uniform": {
                        "decisions": result.uniform.decisions,
                        "episodes": len(result.uniform.records),
                    },
                    "guided": {
                        "decisions": result.guided.decisions,
                        "episodes": len(result.guided.records),
                    },
                    "out": str(directory),
                },
                sort_keys=True,
            )
        )
    _write_json(Path(args.out) / "training_index.json", {"runs": summaries})
    return 0


def _normal_opening_set(args: Any) -> HoldoutOpeningSet | None:
    if getattr(args, "normal_holdout", None):
        cases = load_holdout_cases(args.normal_holdout)
        return verify_holdout_cases(
            cases, arena_factory=None, max_frames=args.max_frames
        )
    seeds = _parse_seed_list(getattr(args, "normal_seeds", ""))
    if not seeds:
        return None
    return generate_normal_holdout(
        seeds,
        arena_factory=None,
        max_frames=args.max_frames,
        prefix_length=args.normal_prefix_length,
    )


def _cmd_evaluate(args: Any) -> int:
    manifest = load_manifest(args.manifest)
    holdout_cases_seq = None
    if args.verify_holdout:
        verified = verify_holdout_cases(
            manifest.by_split("holdout"), arena_factory=None, max_frames=args.max_frames
        )
        holdout_cases_seq = verified.cases
    opening_set = _normal_opening_set(args)
    normal_cases_seq = opening_set.cases if opening_set is not None else None
    index: list[dict[str, Any]] = []
    for training_seed in _parse_seed_list(args.seeds):
        directory = Path(args.out) / f"seed-{training_seed}"
        for arm in (part.strip() for part in args.arms.split(",") if part.strip()):
            if arm not in ("uniform", "guided"):
                raise ValueError(f"unknown arm {arm!r}")
            challenger_path = directory / f"{arm}_agent.pt"
            trial_id = f"seed{training_seed}-{arm}"
            report = evaluate_holdout_manifest(
                manifest=manifest,
                challenger_path=challenger_path,
                target_path=args.target,
                normal_cases_seq=normal_cases_seq,
                holdout_cases_seq=holdout_cases_seq,
                challenger_epsilon=args.challenger_epsilon,
                target_epsilon=args.target_epsilon,
                device=args.device,
                seed=args.seed,
                arena_factory=None,
                max_frames=args.max_frames,
                metadata={
                    "trial_id": trial_id,
                    "arm": arm,
                    "training_seed": training_seed,
                },
            )
            payload = report.as_dict()
            payload["trial_id"] = trial_id
            if opening_set is not None:
                payload["normal_opening_set"] = opening_set.as_dict()
            path = directory / f"{arm}_evaluation.json"
            _write_json(path, payload)
            index.append(
                {
                    "trial_id": trial_id,
                    "arm": arm,
                    "training_seed": training_seed,
                    "path": str(path),
                    "challenger_sha256": payload["condition"]["challenger_sha256"],
                    "target_sha256": payload["condition"]["target_sha256"],
                    "manifest_sha256": payload["condition"]["manifest_sha256"],
                    "holdout_games": payload["holdout"]["games"],
                    "holdout_wins": payload["holdout"]["wins"],
                    "holdout_unique_start_observations": payload["holdout"][
                        "unique_start_observations"
                    ],
                    "normal_games": (
                        None
                        if payload.get("normal") is None
                        else payload["normal"]["games"]
                    ),
                    "normal_wins": (
                        None
                        if payload.get("normal") is None
                        else payload["normal"]["wins"]
                    ),
                    "normal_unique_start_observations": (
                        None
                        if payload.get("normal") is None
                        else payload["normal"]["unique_start_observations"]
                    ),
                }
            )
            print(json.dumps(index[-1], sort_keys=True))
    _write_json(Path(args.out) / "evaluation_index.json", {"trials": index})
    return 0


def _cmd_verify_manifest(args: Any) -> int:
    manifest = load_manifest(args.manifest)
    report = verify_manifest_integrity(
        manifest,
        target_path=args.target,
        arena_factory=None,
        max_frames=args.max_frames,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _add_train_arguments(parser: Any) -> None:
    parser.add_argument("--manifest", required=True, help="search manifest JSON")
    parser.add_argument("--target", required=True, help="frozen target agent.pt")
    parser.add_argument("--out", required=True, help="run output directory")
    parser.add_argument("--seeds", default="1", help="comma-separated training seeds")
    parser.add_argument(
        "--total-decisions",
        type=int,
        default=50_000,
        help="per-arm decision budget (default: pilot 50000)",
    )
    parser.add_argument(
        "--stop-at",
        type=int,
        default=None,
        help="soft budget: stop only at a completed episode boundary after N decisions",
    )
    parser.add_argument("--resume", action="store_true", help="resume both arm checkpoints")
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--replay-capacity", type=int, default=50_000)
    parser.add_argument("--replay-start-frames", type=int, default=4_000)
    parser.add_argument("--eps-decay-frames", type=int, default=200_000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learn-every-steps", type=int, default=4)
    parser.add_argument("--target-update-every-updates", type=int, default=2_500)
    parser.add_argument("--target-epsilon", type=float, default=0.05)
    parser.add_argument("--max-episode-frames", type=int, default=DEFAULT_MAX_FRAMES)
    parser.add_argument("--checkpoint-every-episodes", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--verify-manifest",
        action="store_true",
        help="verify target SHA and every prefix before training",
    )


def _add_evaluate_arguments(parser: Any) -> None:
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--out", required=True, help="training output root")
    parser.add_argument("--seeds", default="1", help="training seeds to evaluate")
    parser.add_argument("--arms", default="uniform,guided")
    parser.add_argument(
        "--normal-seeds",
        default="",
        help="comma-separated fresh normal evaluation seeds (fixed shared opening list)",
    )
    parser.add_argument(
        "--normal-holdout",
        default=None,
        help="explicit holdout case JSON with seed + legal 0:0 joint prefix",
    )
    parser.add_argument("--normal-prefix-length", type=int, default=NEUTRAL_PREFIX_LENGTH)
    parser.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES)
    parser.add_argument("--challenger-epsilon", type=float, default=0.0)
    parser.add_argument("--target-epsilon", type=float, default=0.05)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0, help="policy RNG base seed")
    parser.add_argument(
        "--verify-holdout",
        action="store_true",
        help="reverify holdout 0:0 prefixes and starting-image uniqueness before play",
    )


def build_parser() -> Any:
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m miae01_dqn.pong_challenger",
        description=(
            "Paired Pong challenger training and frozen-target holdout evaluation. "
            "Target is right (first_0); challenger is left (second_0). "
            "Win = terminated and left > right."
        ),
    )
    subcommands = parser.add_subparsers(dest="command", required=True)
    train = subcommands.add_parser(
        "train", help="train both paired arms for one or more seeds"
    )
    _add_train_arguments(train)
    train.set_defaults(func=_cmd_train)
    pilot = subcommands.add_parser(
        "pilot", help="single paired pilot command (train, default 50000 decisions/arm)"
    )
    _add_train_arguments(pilot)
    pilot.set_defaults(func=_cmd_train)
    evaluate = subcommands.add_parser(
        "evaluate", help="evaluate saved arm artifacts on holdout and normal openings"
    )
    _add_evaluate_arguments(evaluate)
    evaluate.set_defaults(func=_cmd_evaluate)
    verify = subcommands.add_parser(
        "verify-manifest", help="verify target SHA and every manifest prefix"
    )
    verify.add_argument("--manifest", required=True)
    verify.add_argument("--target", required=True)
    verify.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES)
    verify.set_defaults(func=_cmd_verify_manifest)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "ACTION_DOWN",
    "ACTION_FIRE",
    "ACTION_NOOP",
    "ACTION_REPEAT",
    "ACTION_UP",
    "ArmResult",
    "ChallengerConfig",
    "ChallengerError",
    "ChallengerManifest",
    "DEFAULT_MAX_FRAMES",
    "EpisodeRecord",
    "EpisodeSampler",
    "EvaluationRecord",
    "EvaluationSummary",
    "HoldoutOpeningSet",
    "HoldoutReport",
    "ManifestCase",
    "ManifestError",
    "NEUTRAL_PREFIX_LENGTH",
    "N_ACTIONS",
    "OBS_SHAPE",
    "PairedResult",
    "TARGET_SHA256",
    "ball_tracker",
    "evaluate_cases",
    "evaluate_holdout",
    "evaluate_holdout_manifest",
    "evaluate_normal_openings",
    "generate_normal_holdout",
    "load_holdout_cases",
    "load_manifest",
    "load_pong_policy",
    "make_pong_agent",
    "neutral_prefix",
    "normal_cases",
    "stack_sha256",
    "train_paired",
    "verify_holdout_cases",
    "verify_manifest_integrity",
]
