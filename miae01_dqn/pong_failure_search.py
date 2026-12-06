"""Failure collection and Indago-style search for the two-player Pong target.

This module is deliberately independent of the shared arena implementation: the
arena is imported lazily (or injected as a factory) so collection and search can
be tested with a fake.  The only required arena surface is documented in
``docs/pong-challenger-protocol.md``::

    PongArena(max_frames=18000)
    reset(seed: int, prefix=()) -> np.ndarray  # (4, 84, 84) uint8
    step(right: int, left: int) -> (obs, right_raw_reward, left_raw_reward,
                                    terminated, truncated, info)
    rgb -> np.ndarray                         # latest raw RGB, (210, 160, 3)
    close()

``info`` must contain ``event`` (``normal_point``, ``serve_penalty``,
``ambiguous`` or ``None``), ``score`` as ``(right, left)`` and ``frames``.  A
prefix is a JSON list of ``[right, left]`` joint decisions at four-frame
repeat and must leave the scoreboard at ``0:0``.

Design decisions that matter for the experiment:

* The primary label is a target loss of a **normal point**.  Serve penalties,
  ambiguities, truncation and invalid prefixes are recorded but are not turned
  into negative training labels.
* Cases are grouped by opening family before splitting.  A family appears in
  exactly one of ``development``, ``search`` or ``holdout``.
* Pre-fork observations are deduplicated by SHA-256 across all splits.
* Manifests are written under an advisory file lock and replaced atomically.
* Every search arm gets the same number ``K`` of real continuation trials.
  Proposal attempts, prefix steps, rollout frames and invalid trials are
  reported as cost, not hidden.
* The classifier is a deterministic NumPy logistic regression.  It reports
  fitting and calibration counts separately; no performance claim is made
  without those counts.

CLI (no arena import happens for ``--mode plan``)::

    PYTHONPATH=. python -m miae01_dqn.pong_failure_search --mode plan --budget tiny
    PYTHONPATH=. python -m miae01_dqn.pong_failure_search --mode collect \
        --budget tiny --policy ../MIAE01E1-1-local-training/runs/.../agent.pt \
        --expected-sha 924f... --target-sha 924f... --output manifest.json
    PYTHONPATH=. python -m miae01_dqn.pong_failure_search --mode search \
        --manifest manifest.json --policy ... --expected-sha 924f... --output search.json
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import copy
import errno
from dataclasses import dataclass, field
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import torch

from miae01_dqn.network import QNetwork

SCHEMA_VERSION = 1
# How long a writer waits for the sidecar manifest lock before giving up. Short
# on purpose: a stuck peer should surface as a TimeoutError instead of stalling
# a run for half a minute. Override with MIAE01_MANIFEST_LOCK_TIMEOUT_S when the
# manifests live on a slow network share.
MANIFEST_LOCK_TIMEOUT_S = float(os.environ.get("MIAE01_MANIFEST_LOCK_TIMEOUT_S", "3.0"))
SPLITS = ("development", "search", "holdout")
SPLIT_ORDER = {name: index for index, name in enumerate(SPLITS)}
N_ACTIONS = 6
FRAME_REPEAT = 4
STACK_SHAPE = (4, 84, 84)
DEFAULT_MAX_FRAMES = 18_000
PROTOCOL_SALT = "miae01-pong-challenger-v1"

# Independent calibration probes 61000..61063 are reserved and must never be
# used as collection, search or final-evaluation seeds.  Raw resets there are
# not diverse; only short post-serve action probes were distinct.
CALIBRATION_SEED_RANGE = (61_000, 61_063)

# Bounded CLI budgets.  ``trials`` is the number of real continuation trials K
# per arm; every arm receives exactly this many.  ``final_evaluation_seeds`` is
# only a count for a later coordinator-owned evaluation; this code never runs
# held-out matches.
BUDGETS: dict[str, dict[str, int]] = {
    "tiny": {
        "families": 4,
        "variants_per_family": 2,
        "prefix_max_steps": 4,
        "max_attempts_per_variant": 4,
        "trials": 2,
        "proposal_cap": 8,
        "classifier_epochs": 200,
        "final_evaluation_seeds": 0,
    },
    "pilot": {
        "families": 8,
        "variants_per_family": 1,
        "prefix_max_steps": 4,
        "max_attempts_per_variant": 4,
        "trials": 2,
        "proposal_cap": 8,
        "classifier_epochs": 200,
        "final_evaluation_seeds": 0,
    },
    "mid": {
        "families": 16,
        "variants_per_family": 4,
        "prefix_max_steps": 6,
        "max_attempts_per_variant": 4,
        "trials": 8,
        "proposal_cap": 32,
        "classifier_epochs": 400,
        "final_evaluation_seeds": 0,
    },
}


class ManifestError(ValueError):
    """A search manifest is malformed, duplicated or split across groups."""


class PrefixError(ValueError):
    """A prefix is structurally or semantically invalid."""


class ArenaIntegrityError(RuntimeError):
    """The arena returned an impossible scoreboard/event transition."""


class PolicyError(ValueError):
    """A policy checkpoint or its digest is invalid."""


# ---------------------------------------------------------------------------
# small deterministic helpers
# ---------------------------------------------------------------------------
def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(array: np.ndarray) -> str:
    """Digest of an array's canonical C-order bytes and dtype/shape."""

    value = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(repr(value.shape).encode("ascii"))
    digest.update(value.tobytes())
    return digest.hexdigest()


def obs_sha256(obs: np.ndarray) -> str:
    """Digest a pre-fork observation stack with the shared arena convention.

    The shared arena and trainer hash the uint8 bytes only (no dtype/shape
    prefix).  When ``miae01_dqn.pong_arena`` is present this delegates to its
    ``observation_sha256`` so manifests are byte-compatible with training.  The
    fallback is byte-for-byte identical and exists only for arena-free tests.
    """

    array = np.asarray(obs)
    if array.shape != STACK_SHAPE:
        raise ValueError(f"expected observation stack {STACK_SHAPE}, got {array.shape}")
    try:
        from miae01_dqn.pong_arena import observation_sha256 as shared_sha256
    except ImportError:
        shared_sha256 = None
    if shared_sha256 is not None:
        return str(shared_sha256(array))
    value = np.ascontiguousarray(array, dtype=np.uint8)
    return hashlib.sha256(value.tobytes()).hexdigest()


def continuation_seed(protocol_seed: int, env_seed: int, prefix: Any) -> int:
    """Canonical per-case continuation RNG seed.

    Keyed only by the protocol seed and the case's replay state
    ``(env_seed, prefix)``.  It is therefore identical for collection and every
    search arm, regardless of arm/order or prior target-policy draws.
    """

    payload = json.dumps(
        {
            "protocol_seed": int(protocol_seed),
            "env_seed": int(env_seed),
            "prefix": prefix_json(prefix),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    value = int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big")
    value %= 2**31 - 1
    while is_excluded_seed(value):
        value = (value + 1) % (2**31 - 1)
    return value


def _seed_policy_rng(policy: Any, seed: int) -> Any:
    """Temporarily replace a policy's RNG state; return the original state.

    Real ``PongPolicy`` objects expose ``.rng`` as a NumPy ``Generator``.  For
    policies without that surface this is a no-op.
    """

    rng = getattr(policy, "rng", None)
    bit_generator = getattr(rng, "bit_generator", None)
    if bit_generator is None or not hasattr(bit_generator, "state"):
        return None
    original = copy.deepcopy(bit_generator.state)
    rng.bit_generator.state = np.random.default_rng(int(seed)).bit_generator.state
    return original


def _restore_policy_rng(policy: Any, state: Any) -> None:
    if state is None:
        return
    rng = getattr(policy, "rng", None)
    bit_generator = getattr(rng, "bit_generator", None)
    if bit_generator is not None:
        bit_generator.state = state


def _require_sha(value: Any, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{name} must be a 64-character hex SHA-256")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ValueError(f"{name} must be hexadecimal") from exc
    return value.lower()


def _derived_int(base: int | str, salt: str, modulus: int = 2**31 - 1) -> int:
    digest = hashlib.sha256(f"{base}:{salt}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % modulus


def is_excluded_seed(seed: int) -> bool:
    """True for the reserved independent-calibration seed range."""

    low, high = CALIBRATION_SEED_RANGE
    return low <= int(seed) <= high


def _derived_replay_seed(base: int | str, salt: str) -> int:
    """Derive a replay seed that is outside the reserved calibration range."""

    value = _derived_int(base, salt)
    while is_excluded_seed(value):
        value = _derived_int(value, f"{salt}:reserved-range")
    return value


def assign_split(family_id: str, *, salt: str = PROTOCOL_SALT) -> str:
    """Assign an opening family to a split deterministically and disjointly.

    The family id, never an individual variant, is hashed.  All variants of a
    family therefore land in the same split even when generated separately.
    Proportions are 50% development, 25% search, 25% holdout.
    """

    if not isinstance(family_id, str) or not family_id:
        raise ValueError("family_id must be a non-empty string")
    bucket = _derived_int(family_id, f"split:{salt}", 4)
    return ("development", "development", "search", "holdout")[bucket]


def case_family(case_id: str) -> str:
    """Opening-family identity encoded in a case id: ``family:variant``."""

    if not isinstance(case_id, str) or not case_id:
        raise ValueError("case id must be a non-empty string")
    return case_id.split(":", 1)[0]


def validate_prefix(prefix: Any, *, max_steps: int | None = None) -> tuple[tuple[int, int], ...]:
    """Validate a JSON prefix and return immutable ``(right, left)`` pairs.

    Structural validation only.  ``replay_prefix`` additionally checks the
    arena scoreboard and staging/replay equality.
    """

    if isinstance(prefix, (str, bytes)) or prefix is None:
        raise PrefixError("prefix must be a sequence of [right, left] pairs")
    try:
        pairs = list(prefix)
    except TypeError as exc:
        raise PrefixError("prefix must be a sequence of [right, left] pairs") from exc
    if max_steps is not None and len(pairs) > int(max_steps):
        raise PrefixError(f"prefix has {len(pairs)} steps, limit is {max_steps}")
    cleaned: list[tuple[int, int]] = []
    for index, pair in enumerate(pairs):
        if isinstance(pair, (str, bytes)) or not hasattr(pair, "__len__"):
            raise PrefixError(f"prefix decision {index} is not a pair")
        if len(pair) != 2:
            raise PrefixError(f"prefix decision {index} must have two actions")
        actions: list[int] = []
        for port, action in enumerate(pair):
            if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
                raise PrefixError(f"prefix decision {index} port {port} is not an integer")
            value = int(action)
            if not 0 <= value < N_ACTIONS:
                raise PrefixError(
                    f"prefix decision {index} port {port} action {value} "
                    f"is outside [0, {N_ACTIONS - 1}]"
                )
            actions.append(value)
        cleaned.append((actions[0], actions[1]))
    return tuple(cleaned)


def prefix_json(prefix: Any) -> list[list[int]]:
    return [[right, left] for right, left in validate_prefix(prefix)]


# ---------------------------------------------------------------------------
# manifest schema, deduplication and atomic/locked persistence
# ---------------------------------------------------------------------------
def _normalise_case(case: Any) -> dict[str, Any]:
    if isinstance(case, Case):
        raw = {
            "id": case.id,
            "split": case.split,
            "seed": case.seed,
            "prefix": case.prefix,
            "failure": case.failure,
            "obs_sha256": case.obs_sha256,
            "family": case.family or case_family(case.id),
        }
    elif isinstance(case, Mapping):
        raw = dict(case)
    else:
        raise ManifestError(f"case must be a Case or mapping, got {type(case).__name__}")

    case_id = raw.get("id")
    if not isinstance(case_id, str) or not case_id:
        raise ManifestError("case id must be a non-empty string")
    split = raw.get("split")
    if split not in SPLITS:
        raise ManifestError(f"case {case_id}: split {split!r} is not one of {SPLITS}")
    seed = raw.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or int(seed) < 0:
        raise ManifestError(f"case {case_id}: seed must be a non-negative integer")
    if is_excluded_seed(int(seed)):
        raise ManifestError(
            f"case {case_id}: seed {int(seed)} is in the reserved calibration "
            f"range {CALIBRATION_SEED_RANGE}"
        )
    failure = raw.get("failure")
    if not isinstance(failure, bool):
        raise ManifestError(f"case {case_id}: failure must be a boolean normal-point label")
    digest = raw.get("obs_sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        raise ManifestError(f"case {case_id}: obs_sha256 must be a 64-character digest")
    try:
        int(digest, 16)
    except ValueError as exc:
        raise ManifestError(f"case {case_id}: obs_sha256 must be hexadecimal") from exc
    try:
        prefix = validate_prefix(raw.get("prefix", ()))
    except PrefixError as exc:
        raise ManifestError(f"case {case_id}: {exc}") from exc
    family = raw.get("family") or case_family(case_id)
    if not isinstance(family, str) or not family:
        raise ManifestError(f"case {case_id}: family must be a non-empty string")

    return {
        "id": case_id,
        "split": split,
        "seed": int(seed),
        "prefix": prefix,
        "failure": failure,
        "obs_sha256": digest.lower(),
        "family": family,
    }


def make_manifest(target_sha256: str, cases: Iterable[Any]) -> dict[str, Any]:
    """Build and validate the frozen manifest schema.

    Enforced here, not merely documented:

    * case ids are unique;
    * pre-fork observation digests are unique across every split;
    * an opening family appears in exactly one split;
    * every prefix is structurally legal.
    """

    target = _require_sha(target_sha256, "target_sha256")
    normalised = [_normalise_case(case) for case in cases]

    ids: dict[str, str] = {}
    observations: dict[str, str] = {}
    families: dict[str, str] = {}
    for case in normalised:
        if case["id"] in ids:
            raise ManifestError(f"duplicate case id: {case['id']}")
        ids[case["id"]] = case["split"]
        if case["obs_sha256"] in observations:
            raise ManifestError(
                "duplicate pre-fork observation across cases "
                f"{observations[case['obs_sha256']]} and {case['id']}"
            )
        observations[case["obs_sha256"]] = case["id"]
        previous = families.get(case["family"])
        if previous is not None and previous != case["split"]:
            raise ManifestError(
                f"opening family {case['family']!r} appears in both "
                f"{previous!r} and {case['split']!r}"
            )
        families[case["family"]] = case["split"]

    ordered = sorted(normalised, key=lambda c: (SPLIT_ORDER[c["split"]], c["id"]))
    return {
        "schema_version": SCHEMA_VERSION,
        "target_sha256": target,
        "cases": [
            {
                "id": case["id"],
                "split": case["split"],
                "seed": case["seed"],
                "prefix": prefix_json(case["prefix"]),
                "failure": case["failure"],
                "obs_sha256": case["obs_sha256"],
            }
            for case in ordered
        ],
    }


def validate_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Validate an on-disk manifest and return its canonical form."""

    if not isinstance(manifest, Mapping):
        raise ManifestError("manifest must be an object")
    if set(manifest) != {"schema_version", "target_sha256", "cases"}:
        raise ManifestError("manifest must contain exactly schema_version, target_sha256, cases")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ManifestError(f"unsupported schema_version: {manifest.get('schema_version')!r}")
    cases = manifest.get("cases")
    if not isinstance(cases, list):
        raise ManifestError("manifest cases must be a list")
    required = {"id", "split", "seed", "prefix", "failure", "obs_sha256"}
    for index, case in enumerate(cases):
        if not isinstance(case, Mapping) or set(case) != required:
            raise ManifestError(f"manifest case {index} must contain exactly {sorted(required)}")
    return make_manifest(str(manifest.get("target_sha256")), cases)


def atomic_write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    """Write JSON without exposing a partially written file to readers."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


_INPROCESS_GUARD = threading.Lock()
_INPROCESS_LOCKS: dict[str, threading.Lock] = {}


def _inprocess_lock(key: str) -> threading.Lock:
    """One Python lock per manifest path, shared by all threads of the process."""

    with _INPROCESS_GUARD:
        lock = _INPROCESS_LOCKS.get(key)
        if lock is None:
            lock = _INPROCESS_LOCKS[key] = threading.Lock()
        return lock


@contextmanager
def _manifest_lock(path: Path):
    """Advisory lock for read-modify-write manifest updates.

    ``os.replace`` alone prevents torn files but not lost updates when two
    writers append concurrently.  Two layers keep that safe:

    * a process-local ``threading.Lock`` per manifest path, so threads of one
      process never contend on the OS lock;
    * a sidecar file lock for other processes. On Windows, contention is retried
      for ``MANIFEST_LOCK_TIMEOUT_S`` seconds (3 s by default) and then reported
      as ``TimeoutError`` instead of the raw OS error.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")
    with _inprocess_lock(str(lock_path.resolve())), lock_path.open("a+b") as handle:
        acquired = False
        try:
            if os.name == "nt":  # pragma: no cover - exercised on Windows only
                import msvcrt

                handle.seek(0)
                deadline = time.monotonic() + MANIFEST_LOCK_TIMEOUT_S
                while True:
                    try:
                        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError as exc:
                        if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                            raise
                        if time.monotonic() >= deadline:
                            raise TimeoutError(
                                "manifest lock busy for more than "
                                f"{MANIFEST_LOCK_TIMEOUT_S:.0f}s: {lock_path}"
                            ) from exc
                        time.sleep(0.02)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            acquired = True
            yield
        finally:
            if acquired:
                try:
                    if os.name == "nt":  # pragma: no cover
                        handle.seek(0)
                        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass


def write_manifest(path: str | Path, manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and atomically write a complete manifest."""

    canonical = validate_manifest(manifest)
    destination = Path(path)
    with _manifest_lock(destination):
        atomic_write_json(destination, canonical)
    return canonical


def append_manifest_cases(
    path: str | Path,
    target_sha256: str,
    cases: Iterable[Any],
) -> dict[str, Any]:
    """Append cases under a lock, preserving concurrent writers' updates."""

    destination = Path(path)
    added = list(cases)
    with _manifest_lock(destination):
        if destination.exists():
            existing = json.loads(destination.read_text(encoding="utf-8"))
            current = validate_manifest(existing)
            if current["target_sha256"] != _require_sha(target_sha256, "target_sha256"):
                raise ManifestError("target_sha256 does not match the existing manifest")
            merged = current["cases"] + added
        else:
            merged = added
        manifest = make_manifest(target_sha256, merged)
        atomic_write_json(destination, manifest)
    return manifest


def read_manifest(path: str | Path) -> dict[str, Any]:
    return validate_manifest(json.loads(Path(path).read_text(encoding="utf-8")))


def fresh_evaluation_seeds(
    used_seeds: Iterable[int],
    count: int,
    *,
    start: int = 900_000_000,
) -> list[int]:
    """Fresh, normal opening seeds disjoint from every recorded replay seed."""

    if count < 0:
        raise ValueError("count must be non-negative")
    used = {int(seed) for seed in used_seeds}
    seeds: list[int] = []
    candidate = int(start)
    while len(seeds) < count:
        if candidate not in used and not is_excluded_seed(candidate):
            seeds.append(candidate)
            used.add(candidate)
        candidate += 1
    return seeds


# ---------------------------------------------------------------------------
# arena access, prefix replay and real continuation trials
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Case:
    """A search case, optionally carrying local classifier features."""

    id: str
    split: str
    seed: int
    prefix: tuple[tuple[int, int], ...] | list[list[int]]
    failure: bool
    obs_sha256: str
    family: str = ""
    features: Any = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "prefix", validate_prefix(self.prefix))
        if self.split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        if isinstance(self.seed, bool) or int(self.seed) < 0:
            raise ValueError("seed must be a non-negative integer")
        if is_excluded_seed(int(self.seed)):
            raise ValueError(
                f"seed {int(self.seed)} is reserved for independent calibration"
            )
        _require_sha(self.obs_sha256, "obs_sha256")
        if not isinstance(self.failure, bool):
            raise ValueError("failure must be boolean")
        if not self.family:
            object.__setattr__(self, "family", case_family(self.id))

    def as_case_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "split": self.split,
            "seed": int(self.seed),
            "prefix": prefix_json(self.prefix),
            "failure": self.failure,
            "obs_sha256": self.obs_sha256,
            "family": self.family,
            "features": self.features,
        }


@dataclass(frozen=True)
class OpeningFamily:
    family_id: str
    seed: int
    base_prefix: tuple[tuple[int, int], ...] | list[list[int]] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.family_id, str) or not self.family_id:
            raise ValueError("family_id must be non-empty")
        if isinstance(self.seed, bool) or int(self.seed) < 0:
            raise ValueError("seed must be non-negative")
        if is_excluded_seed(int(self.seed)):
            raise ValueError(
                f"seed {int(self.seed)} is reserved for independent calibration"
            )
        object.__setattr__(self, "base_prefix", validate_prefix(self.base_prefix))


def _open_arena(factory: Callable[..., Any], max_frames: int) -> Any:
    """Call an arena factory with ``max_frames`` when it accepts it."""

    try:
        signature = inspect.signature(factory)
        accepted = "max_frames" in signature.parameters or any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in signature.parameters.values()
        )
    except (TypeError, ValueError):
        accepted = False
    if accepted:
        return factory(max_frames=int(max_frames))
    return factory()


def default_arena_factory(max_frames: int = DEFAULT_MAX_FRAMES) -> Any:
    """Lazily import the shared arena; never imported at module load."""

    try:
        from miae01_dqn.pong_arena import PongArena
    except ImportError as exc:  # pragma: no cover - depends on integration order
        raise RuntimeError(
            "miae01_dqn.pong_arena is not available yet; pass an arena factory "
            "or install the environment worker's adapter"
        ) from exc
    return PongArena(max_frames=max_frames)


def _score(info: Mapping[str, Any] | None, *, context: str = "arena") -> tuple[int, int]:
    if not isinstance(info, Mapping):
        raise ArenaIntegrityError(f"{context} did not return an info mapping")
    score = info.get("score")
    if not isinstance(score, (tuple, list)) or len(score) != 2:
        raise ArenaIntegrityError(f"{context} info.score must be (right, left)")
    values: list[int] = []
    for value in score:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ArenaIntegrityError(f"{context} info.score must contain integers")
        values.append(int(value))
    return values[0], values[1]


def _close(arena: Any) -> None:
    close = getattr(arena, "close", None)
    if callable(close):
        close()


def _charged_frames(arena: Any, fallback: int) -> int:
    """Prefer the arena's actual frame counter; keep the nominal cost otherwise."""

    if arena is None:
        return int(fallback)
    value = getattr(arena, "frames", None)
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value)
    return int(fallback)


def _is_prefix_rejection(exc: BaseException) -> bool:
    """Distinguish a real prefix rejection from an unrelated backend failure."""

    if isinstance(exc, PrefixError):
        return True
    if not isinstance(exc, ValueError):
        return False
    message = str(exc).lower()
    return "prefix" in message and (
        "scoreboard" in message or "ended" in message or "truncated" in message or "0:0" in message
    )


def replay_prefix(
    arena_factory: Callable[..., Any],
    seed: int,
    prefix: Any,
    *,
    max_frames: int = DEFAULT_MAX_FRAMES,
    verify_reset: bool = False,
) -> str:
    """Stage a prefix through real joint steps and verify the scoreboard.

    The prefix must remain at ``0:0`` and must not emit any event.  With
    ``verify_reset`` the same prefix is also staged through ``reset(prefix=...)``
    and the resulting pre-fork stack digest must match.  A mismatch is an
    integrity error and is raised, never silently counted.
    """

    pairs = validate_prefix(prefix)
    arena = _open_arena(arena_factory, max_frames)
    try:
        obs = arena.reset(int(seed), prefix=())
        for index, (right, left) in enumerate(pairs):
            obs, _, _, terminated, truncated, info = arena.step(right, left)
            if terminated or truncated:
                raise PrefixError(f"prefix ended the episode at decision {index}")
            if info is None or info.get("event") is not None:
                raise PrefixError(f"prefix emitted event {getattr(info, 'get', lambda *_: None)('event')!r} at decision {index}")
            score = _score(info, context="prefix replay")
            if score != (0, 0):
                raise PrefixError(f"prefix left scoreboard {score} at decision {index}")
        digest = obs_sha256(np.asarray(obs))
    finally:
        _close(arena)

    if verify_reset:
        arena = _open_arena(arena_factory, max_frames)
        try:
            replayed = arena.reset(int(seed), prefix=tuple(pairs))
            replayed_digest = obs_sha256(np.asarray(replayed))
        finally:
            _close(arena)
        if replayed_digest != digest:
            raise PrefixError(
                "prefix reset replay mismatch: "
                f"stepped={digest} reset={replayed_digest}"
            )
    return digest


@dataclass
class TrialResult:
    case_id: str
    split: str
    seed: int
    outcome: str
    failure: bool
    label: bool | None
    steps: int
    prefix_steps: int
    frames: int
    score: tuple[int, int]
    actual_prefix_frames: int = 0
    continuation_seed: int = 0
    actual_obs_sha256: str = ""
    executed_prefix: tuple[tuple[int, int], ...] = ()
    stage: str = "collection"
    ordinal: int = 0
    event: str | None = None
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "split": self.split,
            "seed": self.seed,
            "outcome": self.outcome,
            "status": self.outcome,
            "failure": self.failure,
            "label": self.label,
            "steps": self.steps,
            "prefix_steps": self.prefix_steps,
            "frames": self.frames,
            "actual_frames": self.frames,
            "actual_prefix_frames": self.actual_prefix_frames,
            "score": list(self.score),
            "continuation_seed": self.continuation_seed,
            "actual_obs_sha256": self.actual_obs_sha256,
            "executed_prefix": prefix_json(self.executed_prefix),
            "stage": self.stage,
            "ordinal": self.ordinal,
            "event": self.event,
            "error": self.error,
        }


def _trial(case: Mapping[str, Any], outcome: str, label: bool | None, *, steps: int, prefix_steps: int, frames: int, score: tuple[int, int] = (0, 0), event: str | None = None, error: str | None = None) -> TrialResult:
    return TrialResult(
        case_id=str(case["id"]),
        split=str(case["split"]),
        seed=int(case["seed"]),
        outcome=outcome,
        failure=label is True,
        label=label,
        steps=int(steps),
        prefix_steps=int(prefix_steps),
        frames=int(frames),
        score=score,
        event=event,
        error=error,
    )


def _run_trial_body(
    arena_factory: Callable[..., Any],
    case: Case | Mapping[str, Any],
    policy: Callable[[np.ndarray], int],
    opponent: Callable[[Any], int] | None = None,
    *,
    max_frames: int = DEFAULT_MAX_FRAMES,
) -> TrialResult:
    """Run one real continuation trial and return a normal-point-only label.

    A failure is exactly a normal point conceded by the right (target) side,
    established from the scoreboard delta on a ``normal_point`` event.  The
    scoreboard must be monotone with a change of at most one per event.  Raw
    reward sums are never used to decide who scored.
    """

    if isinstance(case, Case):
        raw = case.as_case_dict()
    else:
        raw = dict(case)
    prefix = validate_prefix(raw.get("prefix", ()))
    opponent = opponent or ball_tracker
    prefix_steps = len(prefix)
    # The reset stages the prefix internally, so begin with its nominal cost.
    prefix_frames = prefix_steps * FRAME_REPEAT
    frames = prefix_frames
    actual_obs = [""]

    def _finish(*args: Any, **kwargs: Any) -> TrialResult:
        result = _trial(*args, **kwargs)
        result.actual_obs_sha256 = actual_obs[0]
        result.executed_prefix = tuple(prefix)
        result.actual_prefix_frames = int(prefix_frames)
        return result

    arena: Any = None
    try:
        arena = _open_arena(arena_factory, max_frames)
        obs = np.asarray(arena.reset(int(raw["seed"]), prefix=tuple(prefix)))
        prefix_frames = _charged_frames(arena, prefix_frames)
        frames = prefix_frames
        actual_obs[0] = obs_sha256(obs)
        expected = raw.get("obs_sha256")
        if isinstance(expected, str) and len(expected) == 64:
            actual = actual_obs[0]
            if actual != expected.lower():
                return _finish(
                    raw, "replay_mismatch", None,
                    steps=0, prefix_steps=prefix_steps, frames=frames,
                    error=f"expected {expected}, got {actual}",
                )

        previous = (0, 0)
        cap = max(int(max_frames) // FRAME_REPEAT + prefix_steps + 2, 1)
        steps = 0
        while steps < cap:
            right_action = int(policy(obs))
            left_action = int(opponent(arena))
            if not 0 <= right_action < N_ACTIONS or not 0 <= left_action < N_ACTIONS:
                return _finish(
                    raw, "invalid_action", None,
                    steps=steps, prefix_steps=prefix_steps, frames=frames,
                    score=previous, error=f"right={right_action}, left={left_action}",
                )
            obs, _right_reward, _left_reward, terminated, truncated, info = arena.step(
                right_action, left_action
            )
            steps += 1
            if isinstance(info, Mapping):
                frames = int(info.get("frames", frames + FRAME_REPEAT))
            else:
                frames += FRAME_REPEAT
            score = _score(info, context="continuation")
            if score[0] < previous[0] or score[1] < previous[1]:
                return _finish(
                    raw, "scoreboard_integrity", None,
                    steps=steps, prefix_steps=prefix_steps, frames=frames,
                    score=score, error=f"score decreased from {previous}",
                )
            right_delta = score[0] - previous[0]
            left_delta = score[1] - previous[1]
            if right_delta > 1 or left_delta > 1:
                return _finish(
                    raw, "scoreboard_integrity", None,
                    steps=steps, prefix_steps=prefix_steps, frames=frames,
                    score=score, error=f"score jumped by {(right_delta, left_delta)}",
                )
            event = info.get("event")
            if event is not None and event not in ("normal_point", "serve_penalty", "ambiguous"):
                return _finish(
                    raw, "unknown_event", None,
                    steps=steps, prefix_steps=prefix_steps, frames=frames,
                    score=score, event=str(event),
                )
            if event == "normal_point":
                if right_delta == 0 and left_delta == 1:
                    return _finish(
                        raw, "target_conceded", True,
                        steps=steps, prefix_steps=prefix_steps, frames=frames,
                        score=score, event=event,
                    )
                if right_delta == 1 and left_delta == 0:
                    return _finish(
                        raw, "target_scored", False,
                        steps=steps, prefix_steps=prefix_steps, frames=frames,
                        score=score, event=event,
                    )
                return _finish(
                    raw, "ambiguous_normal_point", None,
                    steps=steps, prefix_steps=prefix_steps, frames=frames,
                    score=score, event=event,
                    error=f"score delta {(right_delta, left_delta)}",
                )
            if event == "serve_penalty":
                return _finish(
                    raw, "serve_penalty", None,
                    steps=steps, prefix_steps=prefix_steps, frames=frames,
                    score=score, event=event,
                )
            if event == "ambiguous":
                return _finish(
                    raw, "ambiguous", None,
                    steps=steps, prefix_steps=prefix_steps, frames=frames,
                    score=score, event=event,
                )
            if right_delta or left_delta:
                return _finish(
                    raw, "scoreboard_integrity", None,
                    steps=steps, prefix_steps=prefix_steps, frames=frames,
                    score=score, error="score changed without a normal_point event",
                )
            if terminated:
                return _finish(
                    raw, "terminated", None,
                    steps=steps, prefix_steps=prefix_steps, frames=frames,
                    score=score,
                )
            if truncated:
                return _finish(
                    raw, "truncated", None,
                    steps=steps, prefix_steps=prefix_steps, frames=frames,
                    score=score,
                )
            previous = score
        return _finish(
            raw, "step_cap", None,
            steps=steps, prefix_steps=prefix_steps, frames=frames,
            score=previous,
        )
    except PrefixError as exc:
        prefix_frames = _charged_frames(arena, prefix_frames)
        frames = max(frames, prefix_frames)
        return _finish(
            raw, "invalid_prefix", None,
            steps=0, prefix_steps=prefix_steps, frames=frames, error=str(exc),
        )
    except ArenaIntegrityError as exc:
        prefix_frames = _charged_frames(arena, prefix_frames)
        frames = max(frames, prefix_frames)
        return _finish(
            raw, "arena_integrity", None,
            steps=0, prefix_steps=prefix_steps, frames=frames, error=str(exc),
        )
    except ValueError as exc:
        prefix_frames = _charged_frames(arena, prefix_frames)
        frames = max(frames, prefix_frames)
        if _is_prefix_rejection(exc):
            return _finish(
                raw, "invalid_prefix", None,
                steps=0, prefix_steps=prefix_steps, frames=frames,
                error=f"{type(exc).__name__}: {exc}",
            )
        return _finish(
            raw, "arena_error", None,
            steps=0, prefix_steps=prefix_steps, frames=frames,
            error=f"{type(exc).__name__}: {exc}",
        )
    except Exception as exc:  # arena failures are recorded, never counted as labels
        prefix_frames = _charged_frames(arena, prefix_frames)
        frames = max(frames, prefix_frames)
        return _finish(
            raw, "arena_error", None,
            steps=0, prefix_steps=prefix_steps, frames=frames,
            error=f"{type(exc).__name__}: {exc}",
        )
    finally:
        _close(arena)


def run_trial(
    arena_factory: Callable[..., Any],
    case: Case | Mapping[str, Any],
    policy: Callable[[np.ndarray], int],
    opponent: Callable[[Any], int] | None = None,
    *,
    max_frames: int = DEFAULT_MAX_FRAMES,
    protocol_seed: int = 0,
    continuation_seed_override: int | None = None,
    stage: str = "collection",
    ordinal: int = 0,
) -> TrialResult:
    """Run one trial with a canonical per-case target epsilon RNG.

    The shared real ``PongPolicy.rng`` is temporarily replaced with a generator
    derived from ``(protocol_seed, env_seed, prefix)`` and restored afterwards.
    Collection and search therefore match for the same selected case even when
    other trials or arms ran first.
    """

    if isinstance(case, Case):
        raw = case.as_case_dict()
    else:
        raw = dict(case)
    prefix = validate_prefix(raw.get("prefix", ()))
    seed = (
        int(continuation_seed_override)
        if continuation_seed_override is not None
        else continuation_seed(protocol_seed, int(raw["seed"]), prefix)
    )
    original = _seed_policy_rng(policy, seed)
    try:
        result = _run_trial_body(
            arena_factory,
            case,
            policy,
            opponent,
            max_frames=max_frames,
        )
    finally:
        _restore_policy_rng(policy, original)
    result.continuation_seed = int(seed)
    result.stage = str(stage)
    result.ordinal = int(ordinal)
    return result


# ---------------------------------------------------------------------------
# frozen target policy and primitive opponent
# ---------------------------------------------------------------------------
class FrozenPongPolicy:
    """Callable frozen DQN policy with its own reproducible RNG."""

    def __init__(self, model: torch.nn.Module, *, epsilon: float, seed: int) -> None:
        if not 0.0 <= float(epsilon) <= 1.0:
            raise PolicyError("epsilon must be in [0, 1]")
        self.model = model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.epsilon = float(epsilon)
        self.rng = np.random.default_rng(int(seed))
        self.device = next(self.model.parameters()).device

    @torch.inference_mode()
    def __call__(self, stack: np.ndarray) -> int:
        if self.epsilon > 0.0 and self.rng.random() < self.epsilon:
            return int(self.rng.integers(N_ACTIONS))
        array = np.asarray(stack)
        if array.shape != STACK_SHAPE:
            raise ValueError(f"expected stack {STACK_SHAPE}, got {array.shape}")
        tensor = torch.as_tensor(array, dtype=torch.float32, device=self.device).unsqueeze(0)
        return int(self.model(tensor)[0].argmax().item())


def load_pong_policy(
    path: str | Path,
    expected_sha: str,
    device: str = "cpu",
    epsilon: float = 0.0,
    seed: int = 0,
) -> FrozenPongPolicy:
    """Load and digest-verify the frozen target checkpoint.

    Accepts either a bare ``policy`` state dict or the training archive dict
    with a ``policy`` entry.  No environment is imported.
    """

    checkpoint = Path(path)
    if not checkpoint.is_file():
        raise PolicyError(f"policy checkpoint not found: {checkpoint}")
    actual = sha256_file(checkpoint)
    expected = _require_sha(expected_sha, "expected_sha")
    if actual != expected:
        raise PolicyError(
            f"policy SHA-256 mismatch: expected {expected}, actual {actual}"
        )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if isinstance(state, Mapping) and "policy" in state:
        state = state["policy"]
    if not isinstance(state, Mapping):
        raise PolicyError("checkpoint does not contain a policy state dict")
    model = QNetwork(STACK_SHAPE, N_ACTIONS)
    try:
        model.load_state_dict(state)
    except RuntimeError as exc:
        raise PolicyError(f"policy state dict is incompatible: {exc}") from exc
    model.to(torch.device(device))
    return FrozenPongPolicy(model, epsilon=epsilon, seed=seed)


BALL_RGB = (236, 236, 236)
PADDLE_RGB = (92, 186, 92)
FIELD_X = (4, 155)
FIELD_Y = (34, 193)


def ball_tracker(arena: Any) -> int:
    """Simple primitive left-paddle tracker from the latest raw RGB frame.

    Semantics were inspected against the shared environment: action 2 raises
    the left paddle, action 3 lowers it, and 0 is a no-op.  The tracker uses
    exact sprite colours inside the play field, so scoreboard text and the net
    are ignored.  Missing ball or paddle yields a no-op.
    """

    rgb = np.asarray(arena.rgb)
    if rgb.shape[0:2] != (210, 160) or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"unexpected raw RGB shape: {rgb.shape}")
    ball = np.all(rgb == np.asarray(BALL_RGB, dtype=np.uint8), axis=2)
    ball[: FIELD_Y[0], :] = False
    ball[FIELD_Y[1] + 1 :, :] = False
    ball[:, : FIELD_X[0]] = False
    ball[:, FIELD_X[1] + 1 :] = False
    ys, _ = np.nonzero(ball)
    if ys.size == 0:
        return 0
    ball_y = float(np.median(ys))

    paddle = np.all(rgb == np.asarray(PADDLE_RGB, dtype=np.uint8), axis=2)
    paddle[:, 30:] = False
    rows, _ = np.nonzero(paddle)
    if rows.size == 0:
        return 0
    paddle_y = float(np.median(rows))
    if ball_y < paddle_y - 3:
        return 2
    if ball_y > paddle_y + 3:
        return 3
    return 0


# ---------------------------------------------------------------------------
# local feature extraction and deterministic classifier
# ---------------------------------------------------------------------------
def features_from_stack(stack: np.ndarray) -> np.ndarray:
    """Pre-fork features available from the shared four-frame stack.

    Six-by-six mean-pooled last frame, mean-pooled absolute frame difference,
    the bright-pixel centroid and the left/right paddle strips.  Deterministic
    float64 vector of length 76.
    """

    array = np.asarray(stack)
    if array.shape != STACK_SHAPE:
        raise ValueError(f"expected stack {STACK_SHAPE}, got {array.shape}")
    last = array[-1].astype(np.float64) / 255.0
    previous = array[-2].astype(np.float64) / 255.0
    pooled = last.reshape(6, 14, 6, 14).mean(axis=(1, 3)).ravel()
    difference = np.abs(last - previous).reshape(6, 14, 6, 14).mean(axis=(1, 3)).ravel()
    bright = last > 0.75
    if bright.any():
        rows, columns = np.nonzero(bright)
        centroid = np.array(
            [rows.mean() / (STACK_SHAPE[1] - 1), columns.mean() / (STACK_SHAPE[2] - 1)]
        )
    else:
        centroid = np.zeros(2)
    paddles = np.array([last[:, :12].mean(), last[:, 72:].mean()])
    return np.concatenate([pooled, difference, centroid, paddles]).astype(np.float64)


@dataclass(frozen=True)
class LogisticClassifier:
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    intercept: float
    meta: dict[str, Any] = field(default_factory=dict, compare=False)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        matrix = np.asarray(features, dtype=np.float64)
        if matrix.ndim == 1:
            matrix = matrix[None, :]
        if matrix.shape[1] != self.coefficients.shape[0]:
            raise ValueError(
                f"expected {self.coefficients.shape[0]} features, got {matrix.shape[1]}"
            )
        standardised = (matrix - self.mean) / self.scale
        logits = standardised @ self.coefficients + self.intercept
        return _sigmoid(logits)

    def predict(self, features: np.ndarray, *, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(features) >= float(threshold)).astype(np.int64)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(values, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def fit_classifier(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    l2: float = 1e-3,
    epochs: int = 300,
    learning_rate: float = 0.5,
) -> LogisticClassifier:
    """Full-batch, deterministic logistic regression with L2 regularisation.

    No shuffling and no thread-dependent libraries: the same inputs and
    arguments produce the same coefficients on every run.
    """

    matrix = np.asarray(features, dtype=np.float64)
    target = np.asarray(labels, dtype=np.float64).reshape(-1)
    if matrix.ndim != 2 or matrix.shape[0] != target.shape[0] or matrix.shape[0] == 0:
        raise ValueError("features must be non-empty (n, d) and match labels")
    if not np.all((target == 0) | (target == 1)):
        raise ValueError("labels must be binary")
    count = matrix.shape[0]
    positives = int(target.sum())
    mean = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    standardised = (matrix - mean) / scale
    coefficients = np.zeros(matrix.shape[1], dtype=np.float64)
    prior = (positives + 1.0) / (count + 2.0)
    intercept = float(math.log(prior / (1.0 - prior)))
    if 0 < positives < count:
        for _ in range(max(int(epochs), 0)):
            probabilities = _sigmoid(standardised @ coefficients + intercept)
            residual = probabilities - target
            gradient = standardised.T @ residual / count + float(l2) * coefficients
            intercept_gradient = float(residual.mean())
            coefficients -= float(learning_rate) * gradient
            intercept -= float(learning_rate) * intercept_gradient
    return LogisticClassifier(
        mean=mean,
        scale=scale,
        coefficients=coefficients,
        intercept=intercept,
        meta={
            "n_train": count,
            "n_positive": positives,
            "n_negative": count - positives,
            "epochs": int(epochs),
            "l2": float(l2),
            "learning_rate": float(learning_rate),
        },
    )


def calibration_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, Any]:
    """Count-preserving Brier/log-loss/accuracy summary (no claims)."""

    target = np.asarray(labels, dtype=np.float64).reshape(-1)
    probability = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if target.shape != probability.shape or target.size == 0:
        raise ValueError("labels and probabilities must be non-empty and aligned")
    clipped = np.clip(probability, 1e-12, 1.0 - 1e-12)
    return {
        "n": int(target.size),
        "n_positive": int((target == 1).sum()),
        "brier": float(np.mean((probability - target) ** 2)),
        "log_loss": float(-np.mean(target * np.log(clipped) + (1 - target) * np.log(1 - clipped))),
        "accuracy_at_0.5": float(np.mean((probability >= 0.5) == (target == 1))),
    }


def fit_and_calibrate(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    epochs: int = 300,
    calibration_fraction: float = 0.25,
    l2: float = 1e-3,
) -> tuple[LogisticClassifier, dict[str, Any]]:
    """Fit on a deterministic train block, calibrate on the rest, refit on all.

    The split is by sorted row order, not by label, and is reported.  A
    calibration block with one class still reports its counts and Brier score.
    """

    matrix = np.asarray(features, dtype=np.float64)
    target = np.asarray(labels, dtype=np.int64).reshape(-1)
    if matrix.shape[0] != target.shape[0] or matrix.shape[0] == 0:
        raise ValueError("features and labels must be non-empty and aligned")
    count = matrix.shape[0]
    calibration_size = int(round(count * float(calibration_fraction)))
    calibration_size = max(0, min(calibration_size, count))
    if calibration_size == 0 or calibration_size == count:
        calibration_size = 0
    train_size = count - calibration_size
    model = fit_classifier(matrix[:train_size], target[:train_size], l2=l2, epochs=epochs)
    if calibration_size:
        probabilities = model.predict_proba(matrix[train_size:])
        report = calibration_metrics(target[train_size:], probabilities)
        report["train_rows"] = int(train_size)
        report["calibration_rows"] = int(calibration_size)
    else:
        probabilities = model.predict_proba(matrix)
        report = calibration_metrics(target, probabilities)
        report["train_rows"] = int(count)
        report["calibration_rows"] = 0
    final = fit_classifier(matrix, target, l2=l2, epochs=epochs)
    report["final"] = final.meta
    return final, report


# ---------------------------------------------------------------------------
# case collection
# ---------------------------------------------------------------------------
def _outcome_counts(results: Iterable[TrialResult]) -> dict[str, int]:
    counts = Counter(result.outcome for result in results)
    return {key: int(counts[key]) for key in sorted(counts)}


def collect_manifest(
    arena_factory: Callable[..., Any],
    target_sha256: str,
    policy: Callable[[np.ndarray], int],
    opponent: Callable[[Any], int] | None = None,
    *,
    families: Sequence[OpeningFamily | Mapping[str, Any]],
    variants_per_family: int = 2,
    prefix_max_steps: int = 6,
    max_attempts_per_variant: int = 4,
    max_frames: int = DEFAULT_MAX_FRAMES,
    verify_reset: bool = True,
    seed: int = 0,
    checkpoint_path: str | Path | None = None,
    resume: bool = False,
    protocol: Mapping[str, Any] | None = None,
    label_splits: Sequence[str] = SPLITS,
    protocol_seed: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate legal 0:0 prefixes, trial-label them and build a manifest.

    Only trials with a normal-point label enter the manifest.  Serve penalties,
    ambiguity, truncation and invalid prefixes are reported in the collection
    counts and excluded from classifier labels.  Observation digests are
    deduplicated across all splits.

    When ``resume`` and ``checkpoint_path`` are supplied, already recorded
    normal-point cases are loaded, their observation digests and families are
    reused, and each newly included case is appended under the manifest lock.
    A killed pilot can therefore be restarted without redoing completed work.
    """

    target = _require_sha(target_sha256, "target_sha256")
    opponent = opponent or ball_tracker
    if variants_per_family < 1:
        raise ValueError("variants_per_family must be positive")
    label_splits = tuple(label_splits)
    unknown_splits = set(label_splits) - set(SPLITS)
    if unknown_splits:
        raise ValueError(f"unknown label splits: {sorted(unknown_splits)}")
    continuation_protocol_seed = int(seed if protocol_seed is None else protocol_seed)
    normalised_families: list[OpeningFamily] = []
    for family in families:
        if isinstance(family, OpeningFamily):
            normalised_families.append(family)
        else:
            raw = dict(family)
            normalised_families.append(
                OpeningFamily(
                    family_id=str(raw["family_id"]),
                    seed=int(raw["seed"]),
                    base_prefix=raw.get("base_prefix", ()),
                )
            )

    cases: list[Case] = []
    seen_observations: dict[str, str] = {}
    used_seeds: set[int] = set()
    trials: list[TrialResult] = []
    existing_by_family: Counter[str] = Counter()
    resumed_cases = 0
    if resume and checkpoint_path is not None and Path(checkpoint_path).exists():
        existing = read_manifest(checkpoint_path)
        if existing["target_sha256"] != target:
            raise ManifestError("resume manifest target_sha256 does not match")
        for entry in existing["cases"]:
            family_id = case_family(entry["id"])
            if is_excluded_seed(int(entry["seed"])):
                raise ManifestError(
                    f"resume case {entry['id']} uses reserved calibration seed"
                )
            case = Case(
                id=entry["id"],
                split=entry["split"],
                seed=int(entry["seed"]),
                prefix=entry["prefix"],
                failure=entry["failure"],
                obs_sha256=entry["obs_sha256"],
                family=family_id,
            )
            cases.append(case)
            existing_by_family[family_id] += 1
            seen_observations[case.obs_sha256] = case.id
            used_seeds.add(case.seed)
            resumed_cases += 1
    resumed_splits: Counter[str] = Counter(case.split for case in cases)
    report: dict[str, Any] = {
        "families": len(normalised_families),
        "variants_per_family": int(variants_per_family),
        "attempts": 0,
        "invalid_prefixes": 0,
        "duplicate_observations": 0,
        "unlabeled": 0,
        "included": 0,
        "resumed_cases": resumed_cases,
        "new_cases": 0,
        "labeled_cases": 0,
        "unlabeled_search_cases": 0,
        "label_splits": list(label_splits),
        "checkpoint_resumable": bool(resume and checkpoint_path is not None),
        "splits": resumed_splits,
        "outcomes": {},
        "final_evaluation_seeds": [],
        "protocol": dict(protocol or {}),
    }
    for family in normalised_families:
        split = assign_split(family.family_id)
        used_seeds.add(family.seed)
        collected = int(existing_by_family.get(family.family_id, 0))
        attempt = collected * max(1, int(max_attempts_per_variant))
        limit = max(1, int(variants_per_family)) * max(1, int(max_attempts_per_variant))
        while collected < int(variants_per_family) and attempt < limit:
            attempt += 1
            report["attempts"] += 1
            variant_seed = _derived_replay_seed(
                family.seed, f"{family.family_id}:variant:{attempt}"
            )
            rng = np.random.default_rng(_derived_int(seed, f"{family.family_id}:{attempt}"))
            extra_length = int(rng.integers(0, int(prefix_max_steps) + 1))
            prefix = list(family.base_prefix) + [
                (int(rng.integers(N_ACTIONS)), int(rng.integers(N_ACTIONS)))
                for _ in range(extra_length)
            ]
            try:
                digest = replay_prefix(
                    arena_factory,
                    variant_seed,
                    prefix,
                    max_frames=max_frames,
                    verify_reset=verify_reset,
                )
            except PrefixError:
                report["invalid_prefixes"] += 1
                continue
            if digest in seen_observations:
                report["duplicate_observations"] += 1
                continue
            case_id = f"{family.family_id}:{collected}"
            candidate = {
                "id": case_id,
                "split": split,
                "seed": variant_seed,
                "prefix": prefix,
                "failure": False,
                "obs_sha256": digest,
                "family": family.family_id,
            }
            if split in label_splits:
                trial = run_trial(
                    arena_factory,
                    candidate,
                    policy,
                    opponent,
                    max_frames=max_frames,
                    protocol_seed=continuation_protocol_seed,
                    stage="collection",
                    ordinal=len(trials),
                )
                trials.append(trial)
                if trial.label is None:
                    report["unlabeled"] += 1
                    continue
                failure = trial.label
                report["labeled_cases"] += 1
            else:
                # Legal confirmation case without a real continuation label.
                # The schema has a boolean field; search discards it explicitly.
                failure = False
                report["unlabeled_search_cases"] += 1
            seen_observations[digest] = case_id
            case = Case(
                id=case_id,
                split=split,
                seed=variant_seed,
                prefix=tuple(prefix),
                failure=failure,
                obs_sha256=digest,
                family=family.family_id,
            )
            cases.append(case)
            if resume and checkpoint_path is not None:
                append_manifest_cases(checkpoint_path, target, [case])
            collected += 1
            report["included"] += 1
            report["new_cases"] += 1
            report["splits"][split] += 1
            used_seeds.add(variant_seed)

    report["outcomes"] = _outcome_counts(trials)
    report["trial_rows"] = [trial.as_dict() for trial in trials]
    report["splits"] = dict(sorted(report["splits"].items()))
    if resume and checkpoint_path is not None and Path(checkpoint_path).exists():
        manifest = read_manifest(checkpoint_path)
    else:
        manifest = make_manifest(target, cases)
    report["manifest_cases"] = len(manifest["cases"])
    report["manifest_failures"] = int(sum(case["failure"] for case in manifest["cases"]))
    report["final_evaluation_seeds"] = fresh_evaluation_seeds(
        used_seeds, 0
    )  # count is supplied only by the coordinator-owned evaluation step
    return manifest, report


# ---------------------------------------------------------------------------
# search arms
# ---------------------------------------------------------------------------
@dataclass
class ArmResult:
    arm: str
    trials: list[TrialResult]
    cost: dict[str, int]

    def summary(self) -> dict[str, Any]:
        labels = [trial for trial in self.trials if trial.label is not None]
        failure_trials = [trial for trial in labels if trial.label is True]
        failures = len(failure_trials)
        distinct_failures = sorted(
            {
                trial.actual_obs_sha256
                for trial in failure_trials
                if trial.actual_obs_sha256
            }
        )
        outcomes = _outcome_counts(self.trials)
        return {
            "arm": self.arm,
            "trials": len(self.trials),
            "labeled_trials": len(labels),
            "normal_point_failures": failures,
            "normal_point_non_failures": len(labels) - failures,
            "distinct_failure_observations": len(distinct_failures),
            "distinct_failure_obs_sha256": distinct_failures,
            "unlabeled_outcomes": {k: v for k, v in outcomes.items() if k not in {
                "target_conceded", "target_scored"
            }},
            "outcomes": outcomes,
            "failure_fraction": {
                "numerator": failures,
                "denominator": len(self.trials),
                "note": "all scheduled trials, including invalid and unlabeled, are in the denominator",
            },
            "trial_rows": [trial.as_dict() for trial in self.trials],
            "cost": dict(self.cost),
        }


def _case_dict(case: Case | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(case, Case):
        return case.as_case_dict()
    return dict(case)


def _ensure_features(
    case: dict[str, Any],
    arena_factory: Callable[..., Any],
    max_frames: int,
) -> dict[str, Any]:
    existing = case.get("features")
    if existing is not None:
        return case
    prefix = validate_prefix(case.get("prefix", ()))
    arena = _open_arena(arena_factory, max_frames)
    try:
        obs = arena.reset(int(case["seed"]), prefix=tuple(prefix))
    finally:
        _close(arena)
    expected = case.get("obs_sha256")
    if isinstance(expected, str) and len(expected) == 64:
        actual = obs_sha256(obs)
        if actual != expected.lower():
            raise ManifestError(
                f"case {case.get('id')}: pre-fork replay mismatch "
                f"(manifest {expected}, arena {actual})"
            )
    updated = dict(case)
    updated["features"] = features_from_stack(obs)
    return updated


def _propose_uniform(pool: list[dict[str, Any]], k: int, rng: np.random.Generator) -> list[dict[str, Any]]:
    if k > len(pool):
        raise ValueError(f"cannot draw {k} cases from a pool of {len(pool)}")
    indices = rng.choice(len(pool), size=k, replace=False)
    return [pool[int(index)] for index in indices]


def _propose_top_k(
    pool: list[dict[str, Any]],
    k: int,
    model: LogisticClassifier,
) -> list[dict[str, Any]]:
    if k > len(pool):
        raise ValueError(f"cannot select {k} cases from a pool of {len(pool)}")
    features = np.stack([np.asarray(case["features"], dtype=np.float64) for case in pool])
    probabilities = model.predict_proba(features)
    order = sorted(range(len(pool)), key=lambda index: (-float(probabilities[index]), str(pool[index]["id"])))
    return [pool[index] for index in order[:k]]


def _mutate_prefix(
    prefix: Sequence[Sequence[int]],
    rng: np.random.Generator,
    *,
    max_steps: int = 8,
) -> tuple[tuple[int, int], ...]:
    pairs = [tuple(int(value) for value in pair) for pair in prefix]
    # Keep the historic 8-step floor for short parents, but never reject a
    # valid long parent: allow one more decision than its current length.
    limit = max(int(max_steps), len(pairs) + 1)
    operations = []
    if len(pairs) < limit:
        operations.append("append")
    if pairs:
        operations.extend(["replace", "truncate"])
    if not operations:
        operations = ["append"]
    operation = operations[int(rng.integers(len(operations)))]
    if operation == "append":
        pairs.append((int(rng.integers(N_ACTIONS)), int(rng.integers(N_ACTIONS))))
    elif operation == "replace":
        index = int(rng.integers(len(pairs)))
        pairs[index] = (int(rng.integers(N_ACTIONS)), int(rng.integers(N_ACTIONS)))
    else:
        pairs.pop()
    return validate_prefix(pairs, max_steps=limit)


def _propose_mutations_with_attempts(
    pool: list[dict[str, Any]],
    k: int,
    *,
    model: LogisticClassifier,
    rng: np.random.Generator,
    proposal_cap: int,
    seed_cases: Sequence[Mapping[str, Any]] | None = None,
    max_steps: int = 8,
) -> tuple[list[dict[str, Any]], int]:
    """Failure-seeded local mutations, padded only if legal proposals run out.

    ``seed_cases`` must come from counted early search trials (or another
    explicitly declared source).  Manifest ``failure`` fields are never read
    here, so prelabels cannot leak into proposal selection.  If no seed cases
    are supplied, the highest-surrogate-risk cases seed the mutation instead.
    """
    failures = [dict(case) for case in (seed_cases or ())]
    if not failures:
        failures = _propose_top_k(pool, min(len(pool), max(1, k // 2)), model)
    proposals: list[dict[str, Any]] = []
    used_keys: set[tuple[int, tuple[tuple[int, int], ...]]] = set()
    attempts = 0
    while len(proposals) < k and attempts < int(proposal_cap):
        attempts += 1
        parent = failures[int(rng.integers(len(failures)))]
        parent_split = str(parent["split"])
        parent_family = parent.get("family") or case_family(str(parent["id"]))
        # Split is frozen on the family before any mutation.  A mutation never
        # changes seed, split or family, so search remains within its family
        # block and cannot leak into development or holdout.
        if parent_split != "search":
            raise ManifestError(
                f"failure mutation parent {parent['id']} has split {parent_split!r}, "
                "expected 'search'"
            )
        prefix = _mutate_prefix(parent["prefix"], rng, max_steps=max_steps)
        key = (int(parent["seed"]), tuple(prefix))
        if key in used_keys or (parent["seed"], tuple(parent["prefix"])) == key:
            continue
        used_keys.add(key)
        proposals.append(
            {
                "id": f"{parent['id']}~m{attempts}",
                "split": parent_split,
                "seed": int(parent["seed"]),
                "prefix": prefix,
                "failure": False,
                "obs_sha256": "",
                "family": parent_family,
                "features": None,
                "parent_id": parent["id"],
            }
        )
    if len(proposals) < k:
        # Keep the real-validation count equal even when mutation space is
        # exhausted; padding is deterministic and declared in the cost.
        for case in _propose_uniform(pool, min(len(pool), k), rng):
            attempts += 1
            key = (int(case["seed"]), tuple(validate_prefix(case["prefix"])))
            if key in used_keys:
                continue
            used_keys.add(key)
            proposals.append(dict(case))
            if len(proposals) == k:
                break
    if len(proposals) < k:
        # Last resort: scan the pool in id order for any unused case.
        for case in sorted(pool, key=lambda item: str(item["id"])):
            attempts += 1
            key = (int(case["seed"]), tuple(validate_prefix(case["prefix"])))
            if key in used_keys:
                continue
            used_keys.add(key)
            proposals.append(dict(case))
            if len(proposals) == k:
                break
    if len(proposals) != k:
        raise ValueError(f"could not construct {k} unique proposals from {len(pool)} cases")
    return proposals, attempts


def _propose_mutations(
    pool: list[dict[str, Any]],
    k: int,
    *,
    model: LogisticClassifier,
    rng: np.random.Generator,
    proposal_cap: int,
    seed_cases: Sequence[Mapping[str, Any]] | None = None,
    max_steps: int = 8,
) -> list[dict[str, Any]]:
    """Public proposal helper retained for tests and dependency injection."""

    proposals, _ = _propose_mutations_with_attempts(
        pool,
        k,
        model=model,
        rng=rng,
        proposal_cap=proposal_cap,
        seed_cases=seed_cases,
        max_steps=max_steps,
    )
    return proposals


def build_confirmation_pool(
    cases: Sequence[Case | Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build the unlabeled, deduplicated search confirmation pool.

    Search cases are separated from development labels.  Any ``failure`` value
    present in a search manifest entry is deliberately discarded: it is a
    collection placeholder, not a label available to arm selection.  Cases are
    deduplicated by pre-fork observation digest; duplicate ids are an error.
    """

    pool: list[dict[str, Any]] = []
    seen_observations: set[str] = set()
    seen_ids: set[str] = set()
    report = {"input_search_cases": 0, "duplicates": 0, "pool_cases": 0}
    for raw in cases:
        case = _case_dict(raw)
        if case.get("split") != "search":
            continue
        report["input_search_cases"] += 1
        case_id = str(case.get("id", ""))
        if not case_id or case_id in seen_ids:
            raise ManifestError(f"duplicate search case id in confirmation pool: {case_id!r}")
        validate_prefix(case.get("prefix", ()))
        digest = case.get("obs_sha256")
        if not isinstance(digest, str) or len(digest) != 64:
            raise ManifestError(f"search case {case_id}: obs_sha256 is required")
        if digest in seen_observations:
            report["duplicates"] += 1
            continue
        seen_observations.add(digest)
        seen_ids.add(case_id)
        cleaned = dict(case)
        cleaned["failure"] = False  # placeholder only; never an arm input
        cleaned["unlabeled"] = True
        pool.append(cleaned)
    report["pool_cases"] = len(pool)
    return pool, report


def run_arm(
    arm: str,
    pool: list[Case | Mapping[str, Any]],
    *,
    model: LogisticClassifier,
    k: int,
    arena_factory: Callable[..., Any],
    policy: Callable[[np.ndarray], int],
    opponent: Callable[[Any], int] | None = None,
    seed: int = 0,
    proposal_cap: int | None = None,
    max_frames: int = DEFAULT_MAX_FRAMES,
    protocol_seed: int | None = None,
) -> ArmResult:
    """Run one search arm with exactly ``k`` real continuation trials."""

    if k < 1:
        raise ValueError("k must be positive")
    normalised = [_case_dict(case) for case in pool]
    if len(normalised) < k:
        raise ValueError(f"pool has {len(normalised)} cases, need {k}")
    for index, case in enumerate(normalised):
        if "features" not in case or case["features"] is None:
            normalised[index] = _ensure_features(case, arena_factory, max_frames)
    rng = np.random.default_rng(int(seed))
    continuation_protocol_seed = int(seed if protocol_seed is None else protocol_seed)
    cap = int(proposal_cap if proposal_cap is not None else k * 4)
    screening_cases: list[dict[str, Any]] = []
    mutation_cases: list[dict[str, Any]] = []
    screening_trials: list[TrialResult] = []
    mutation_trials: list[TrialResult] = []
    if arm == "uniform":
        proposals = _propose_uniform(normalised, k, rng)
        attempts = k
        trials = [
            run_trial(
                arena_factory, case, policy, opponent,
                max_frames=max_frames, protocol_seed=continuation_protocol_seed,
                stage="selection", ordinal=ordinal,
            )
            for ordinal, case in enumerate(proposals)
        ]
    elif arm == "top_k":
        proposals = _propose_top_k(normalised, k, model)
        attempts = k
        trials = [
            run_trial(
                arena_factory, case, policy, opponent,
                max_frames=max_frames, protocol_seed=continuation_protocol_seed,
                stage="selection", ordinal=ordinal,
            )
            for ordinal, case in enumerate(proposals)
        ]
    elif arm == "failure_mutation":
        # Counted early search trials are the only source of mutation seeds.
        # Manifest failure flags are never consulted.  The screening trials are
        # part of K, so every arm still receives exactly K real trials.
        screening_k = max(1, k // 3) if k > 1 else 1
        screening_cases = _propose_uniform(normalised, screening_k, rng)
        screening_trials = [
            run_trial(
                arena_factory, case, policy, opponent,
                max_frames=max_frames, protocol_seed=continuation_protocol_seed,
                stage="screening", ordinal=ordinal,
            )
            for ordinal, case in enumerate(screening_cases)
        ]
        failed_seeds = [
            case
            for case, trial in zip(screening_cases, screening_trials)
            if trial.label is True
        ]
        remaining = k - screening_k
        if remaining > 0:
            mutation_cases, mutation_attempts = _propose_mutations_with_attempts(
                normalised,
                remaining,
                model=model,
                rng=rng,
                proposal_cap=cap,
                seed_cases=failed_seeds,
            )
            mutation_trials = [
                run_trial(
                    arena_factory, case, policy, opponent,
                    max_frames=max_frames, protocol_seed=continuation_protocol_seed,
                    stage="mutation", ordinal=screening_k + ordinal,
                )
                for ordinal, case in enumerate(mutation_cases)
            ]
        else:
            mutation_attempts = 0
        proposals = screening_cases + mutation_cases
        attempts = screening_k + mutation_attempts
        trials = screening_trials + mutation_trials
    else:
        raise ValueError(f"unknown arm: {arm}")

    all_cases = proposals
    cost = {
        "proposal_cap": cap,
        "proposal_attempts": attempts,
        "proposed": len(all_cases),
        "real_trials": len(trials),
        "selection_trials": 0 if arm == "failure_mutation" else len(trials),
        "screening_trials": len(screening_trials),
        "screening_rollout_steps": sum(trial.steps for trial in screening_trials),
        "screening_rollout_frames": sum(trial.frames for trial in screening_trials),
        "mutation_trials": len(mutation_trials),
        "mutation_rollout_steps": sum(trial.steps for trial in mutation_trials),
        "mutation_rollout_frames": sum(trial.frames for trial in mutation_trials),
        "prefix_steps": sum(len(validate_prefix(case.get("prefix", ()))) for case in all_cases),
        "prefix_frames": sum(
            len(validate_prefix(case.get("prefix", ()))) * FRAME_REPEAT for case in all_cases
        ),
        "actual_prefix_frames": sum(trial.actual_prefix_frames for trial in trials),
        "rollout_steps": sum(trial.steps for trial in trials),
        "rollout_frames": sum(trial.frames for trial in trials),
        "max_frames_per_trial": int(max_frames),
    }
    return ArmResult(arm=arm, trials=trials, cost=cost)


def run_search_comparison(
    cases: Sequence[Case | Mapping[str, Any]],
    *,
    arena_factory: Callable[..., Any],
    policy: Callable[[np.ndarray], int],
    opponent: Callable[[Any], int] | None = None,
    k: int,
    seed: int = 0,
    proposal_cap: int | None = None,
    max_frames: int = DEFAULT_MAX_FRAMES,
    classifier_epochs: int = 300,
    final_evaluation_seed_count: int = 0,
    protocol: Mapping[str, Any] | None = None,
    protocol_seed: int | None = None,
) -> dict[str, Any]:
    """Fit on development cases, then compare three equal-K search arms.

    Search manifest entries are treated as an unlabeled, deduplicated legal
    confirmation pool.  Their stored ``failure`` field is ignored.  The
    mutation arm seeds only from counted early search trials inside the arm, or
    from the surrogate ranking when those screening trials find no failure.
    Holdout outcomes are never read here.  Final evaluation seeds are returned
    separately and are disjoint from every manifest replay seed.  This function
    never launches a held-out match.
    """

    normalised = [_case_dict(case) for case in cases]
    development = [case for case in normalised if case.get("split") == "development"]
    search_pool, pool_report = build_confirmation_pool(normalised)
    if not development:
        raise ValueError("at least one development case is required")
    if len(search_pool) < k:
        raise ValueError(f"search pool has {len(search_pool)} cases, need {k}")

    development = [
        _ensure_features(case, arena_factory, max_frames) for case in development
    ]
    search_pool = [
        _ensure_features(case, arena_factory, max_frames) for case in search_pool
    ]
    features = np.stack(
        [np.asarray(case["features"], dtype=np.float64) for case in development]
    )
    labels = np.asarray([1 if bool(case["failure"]) else 0 for case in development], dtype=np.int64)
    model, calibration = fit_and_calibrate(features, labels, epochs=classifier_epochs)

    arms: dict[str, ArmResult] = {}
    for index, arm in enumerate(("uniform", "top_k", "failure_mutation")):
        arms[arm] = run_arm(
            arm,
            search_pool,
            model=model,
            k=k,
            arena_factory=arena_factory,
            policy=policy,
            opponent=opponent,
            seed=_derived_int(seed, f"arm:{arm}:{index}"),
            proposal_cap=proposal_cap,
            max_frames=max_frames,
            protocol_seed=seed if protocol_seed is None else protocol_seed,
        )

    used_seeds = [int(case["seed"]) for case in normalised]
    return {
        "counts": {
            "manifest_cases": len(normalised),
            "development_cases": len(development),
            "search_cases": len(search_pool),
            "holdout_cases": sum(1 for case in normalised if case.get("split") == "holdout"),
            "development_failures": int(labels.sum()),
            "development_non_failures": int(len(labels) - labels.sum()),
            "k_real_trials_per_arm": int(k),
            "proposal_cap": int(proposal_cap if proposal_cap is not None else k * 4),
            "confirmation_pool": pool_report,
        },
        "classifier": calibration,
        "arms": {name: result.summary() for name, result in arms.items()},
        "final_evaluation_seeds": fresh_evaluation_seeds(
            used_seeds, int(final_evaluation_seed_count)
        ),
        "protocol": dict(protocol or {}),
        "family_splits": {
            family: sorted({str(case['split']) for case in normalised if case_family(str(case['id'])) == family})
            for family in sorted({case_family(str(case["id"])) for case in normalised})
        },
        "note": (
            "Counts only. Search prelabels are discarded; failure fractions use "
            "all scheduled trials in the denominator; screening, mutation, "
            "proposal, prefix and rollout costs are reported separately; no "
            "win-rate or scientific claim is made here."
        ),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def budget_plan(name: str) -> dict[str, int]:
    try:
        return dict(BUDGETS[name])
    except KeyError as exc:
        raise ValueError(f"unknown budget {name!r}; choose from {sorted(BUDGETS)}") from exc


def _default_families(count: int, seed: int) -> list[OpeningFamily]:
    """Choose family ids that populate development and search even in tiny runs.

    Split assignment still hashes the family id (``assign_split``); this helper
    only searches the id stream until the small-run quota is met.  All variants
    of a selected family therefore remain in one split before mutation.
    """

    count = int(count)
    if count < 0:
        raise ValueError("family count must be non-negative")
    if count == 0:
        return []
    if count == 1:
        quotas = {"development": 1}
    elif count == 2:
        quotas = {"development": 1, "search": 1}
    elif count == 3:
        quotas = {"development": 2, "search": 1}
    else:
        development = count // 2
        search = max(1, count // 4)
        quotas = {
            "development": development,
            "search": search,
            "holdout": count - development - search,
        }
    remaining = {split: quota for split, quota in quotas.items() if quota > 0}
    families: list[OpeningFamily] = []
    index = 0
    while any(remaining.values()):
        family_id = f"f{index:03d}"
        split = assign_split(family_id)
        if remaining.get(split, 0) > 0:
            families.append(
                OpeningFamily(
                    family_id=family_id,
                    seed=_derived_replay_seed(seed, f"family:{family_id}"),
                )
            )
            remaining[split] -= 1
        index += 1
        if index > 100_000:  # pragma: no cover - hash distribution is stable
            raise RuntimeError("could not find family ids for the requested split quotas")
    return families


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect Pong failure cases and compare Indago-style search arms."
    )
    parser.add_argument("--mode", choices=("plan", "collect", "search"), default="plan")
    parser.add_argument("--budget", choices=sorted(BUDGETS), default="tiny")
    parser.add_argument("--manifest", type=Path, help="output manifest (collect) or input (search)")
    parser.add_argument("--output", type=Path, help="JSON output path for search results")
    parser.add_argument("--policy", type=Path, help="frozen target agent.pt")
    parser.add_argument("--expected-sha", help="expected SHA-256 of --policy")
    parser.add_argument("--target-sha", help="target SHA-256 recorded in the manifest")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epsilon", type=float, default=0.05)
    parser.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES)
    parser.add_argument("--arena-module", default="miae01_dqn.pong_arena")
    parser.add_argument(
        "--families",
        type=Path,
        help="master-generated family JSON; frozen into the collection report",
    )
    parser.add_argument(
        "--family-seed-start",
        type=int,
        help="explicit first replay seed for a frozen family block",
    )
    parser.add_argument(
        "--family-seed-end",
        type=int,
        help="explicit last replay seed for a frozen family block (inclusive)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume collection from --manifest, appending completed cases under a lock",
    )
    parser.add_argument(
        "--unlabeled-search",
        action="store_true",
        help="record legal search/confirmation cases without running their continuation trials",
    )
    return parser


def _load_shared_arena_api(module_name: str) -> tuple[Callable[..., Any], Callable[..., Any], Callable[[Any], int]]:
    """Import the arena's own factory, policy loader and tracker for the CLI.

    The CLI deliberately does not call this module's local fallback
    implementations, so model digest verification, target action selection and
    the primitive detector have one owner: ``miae01_dqn.pong_arena``.
    """

    import importlib

    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise RuntimeError(
            f"shared arena API module {module_name!r} is not available: {exc}"
        ) from exc
    missing = [
        name
        for name in ("PongArena", "load_pong_policy", "ball_tracker")
        if not hasattr(module, name)
    ]
    if missing:
        raise RuntimeError(
            f"{module_name} is missing shared arena API: {', '.join(missing)}"
        )
    return module.PongArena, module.load_pong_policy, module.ball_tracker


def _families_from_json(path: str | Path) -> list[OpeningFamily]:
    """Load master-generated families, freezing both id and replay seed."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, Mapping):
        payload = payload.get("families")
    if not isinstance(payload, list) or not payload:
        raise ValueError("families file must be a non-empty list or {'families': [...]}")
    families: list[OpeningFamily] = []
    for index, entry in enumerate(payload):
        if not isinstance(entry, Mapping):
            raise ValueError(f"family entry {index} must be an object")
        family = OpeningFamily(
            family_id=str(entry["family_id"]),
            seed=int(entry["seed"]),
            base_prefix=entry.get("base_prefix", ()),
        )
        if is_excluded_seed(family.seed):
            raise ValueError(
                f"family {family.family_id} uses reserved calibration seed {family.seed}"
            )
        families.append(family)
    return families


def _families_from_seed_range(start: int, end: int) -> list[OpeningFamily]:
    if end < start:
        raise ValueError("--family-seed-end must be >= --family-seed-start")
    families: list[OpeningFamily] = []
    for seed in range(int(start), int(end) + 1):
        if is_excluded_seed(seed):
            raise ValueError(f"seed {seed} is in the reserved calibration range")
        families.append(OpeningFamily(family_id=f"seed{seed}", seed=seed))
    return families


def _family_snapshot(families: Sequence[OpeningFamily]) -> list[dict[str, Any]]:
    return [
        {
            "family_id": family.family_id,
            "seed": int(family.seed),
            "base_prefix": prefix_json(family.base_prefix),
            "split": assign_split(family.family_id),
        }
        for family in families
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    plan = budget_plan(args.budget)
    if args.mode == "plan":
        print(json.dumps({"budget": args.budget, "plan": plan}, indent=2, sort_keys=True))
        return 0

    if args.policy is None or args.expected_sha is None:
        parser.error("--policy and --expected-sha are required for collect/search")
    if args.target_sha is None:
        parser.error("--target-sha is required for collect/search")
    if not Path(args.policy).is_file():
        parser.error(f"policy checkpoint not found: {args.policy}")
    if args.mode == "collect" and args.manifest is None:
        parser.error("--manifest is required for collect")
    if args.mode == "search" and (args.manifest is None or args.output is None):
        parser.error("--manifest and --output are required for search")

    if (args.family_seed_start is None) != (args.family_seed_end is None):
        parser.error("--family-seed-start and --family-seed-end must be supplied together")
    if args.families is not None and args.family_seed_start is not None:
        parser.error("use either --families or --family-seed-start/--family-seed-end")

    arena_class, shared_load_policy, shared_tracker = _load_shared_arena_api(
        args.arena_module
    )
    policy = shared_load_policy(
        args.policy,
        args.expected_sha,
        device=args.device,
        epsilon=args.epsilon,
        seed=args.seed,
    )
    protocol = {
        "schema_version": SCHEMA_VERSION,
        "target_sha256": args.target_sha,
        "policy_sha256": args.expected_sha,
        "epsilon": float(args.epsilon),
        "epsilon_source": "cli",
        "seed": int(args.seed),
        "budget": args.budget,
        "max_frames": int(args.max_frames),
        "arena_module": args.arena_module,
        "calibration_seed_range": list(CALIBRATION_SEED_RANGE),
        "continuation_rng": "per-case seed(protocol_seed, env_seed, canonical prefix)",
        "target_epsilon_rng_reset_per_trial": True,
    }
    if args.mode == "collect":
        if args.families is not None:
            families = _families_from_json(args.families)
            protocol["families_source"] = str(args.families)
        elif args.family_seed_start is not None:
            families = _families_from_seed_range(args.family_seed_start, args.family_seed_end)
            protocol["families_source"] = "explicit-seed-range"
        else:
            families = _default_families(plan["families"], args.seed)
            protocol["families_source"] = "deterministic-default"
        protocol["families"] = _family_snapshot(families)
        manifest, report = collect_manifest(
            arena_class,
            args.target_sha,
            policy,
            opponent=shared_tracker,
            families=families,
            variants_per_family=plan["variants_per_family"],
            prefix_max_steps=plan["prefix_max_steps"],
            max_attempts_per_variant=plan["max_attempts_per_variant"],
            max_frames=args.max_frames,
            seed=args.seed,
            checkpoint_path=args.manifest if args.resume else None,
            resume=bool(args.resume),
            protocol=protocol,
            label_splits=("development",) if args.unlabeled_search else SPLITS,
            protocol_seed=args.seed,
        )
        if not args.resume:
            write_manifest(args.manifest, manifest)
        report["manifest"] = str(args.manifest)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    manifest = read_manifest(args.manifest)
    protocol["manifest_sha256"] = sha256_file(args.manifest)
    protocol["manifest_target_sha256"] = manifest["target_sha256"]
    cases = manifest["cases"]
    results = run_search_comparison(
        cases,
        arena_factory=arena_class,
        policy=policy,
        opponent=shared_tracker,
        k=plan["trials"],
        seed=args.seed,
        proposal_cap=plan["proposal_cap"],
        max_frames=args.max_frames,
        classifier_epochs=plan["classifier_epochs"],
        final_evaluation_seed_count=plan["final_evaluation_seeds"],
        protocol=protocol,
        protocol_seed=args.seed,
    )
    atomic_write_json(args.output, results)
    print(json.dumps(results, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
