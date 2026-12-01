"""Atomic, validated full-training checkpoints (Issue #40).

A full checkpoint is one ``torch`` archive containing:

* the resolved configuration and a canonical digest;
* global Python/NumPy/PyTorch RNG states;
* agent policy/target/optimizer/exploration state;
* the replay ring, its sampling RNG and truncated-transition overrides;
* trainer counters, the current observation and a complete ALE/wrapper state;
* the evaluator seed stream;
* the exact ``metrics.jsonl`` prefix and evaluation history.

The archive is written to a temporary file in the run directory, fsynced,
re-opened and validated, and only then atomically replaced. Loading is
restricted to trusted local files because the RNG and ALE state require
``weights_only=False``.

``ReplayBuffer.state_dict`` is called with ``copy=False`` by the runner. The
archive serializer views those arrays with ``torch.from_numpy`` and streams them
to disk; it never allocates a second 200k-frame array (~5.6 GB).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile
from typing import Any, Mapping
import zipfile

import numpy as np
import torch

FORMAT = "miae01-dqn-checkpoint"
VERSION = 1
CHECKPOINT_FILENAME = "checkpoint.pt"
_REQUIRED_TOP_LEVEL = {
    "format",
    "version",
    "step",
    "config",
    "config_sha256",
    "versions",
    "device",
    "rng",
    "agent",
    "buffer",
    "trainer",
    "evaluator",
    "metrics",
    "evaluations",
    "elapsed_s",
}


class CheckpointError(RuntimeError):
    """A checkpoint is missing, corrupt, incompatible or not resumable."""


@contextmanager
def exclusive_run_directory(path: Path) -> Iterator[None]:
    """Hold a local OS lock for the lifetime of the run, including resume."""
    with (path / ".training.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise CheckpointError(f"cannot lock training run {path}: {exc}") from exc
        yield


# --------------------------------------------------------------------------
# configuration representation
# --------------------------------------------------------------------------
def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def config_to_dict(cfg: Any) -> dict[str, Any]:
    """Convert a ``RunConfig`` to the plain mapping stored in checkpoints."""
    from dataclasses import asdict

    return _jsonable(asdict(cfg))


def config_digest(config: Mapping[str, Any]) -> str:
    encoded = json.dumps(_jsonable(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def config_from_dict(data: Mapping[str, Any]) -> Any:
    """Rebuild a ``RunConfig`` from :func:`config_to_dict` output."""
    from miae01_dqn.config import AlgoSpec, EnvSpec, EvalSpec, OptimSpec, RunConfig, RunSpec

    def spec(cls: Any, values: Mapping[str, Any]) -> Any:
        return cls(**dict(values))

    run_values = dict(data["run"])
    run_values["log_dir"] = Path(run_values["log_dir"])
    return RunConfig(
        env=spec(EnvSpec, data["env"]),
        optim=spec(OptimSpec, data["optim"]),
        algo=spec(AlgoSpec, data["algo"]),
        eval=spec(EvalSpec, data["eval"]),
        run=spec(RunSpec, run_values),
    )


# --------------------------------------------------------------------------
# random streams and versions
# --------------------------------------------------------------------------
def capture_global_rng() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_global_rng(state: Mapping[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    cuda = state.get("cuda")
    if cuda is not None:
        if not torch.cuda.is_available():
            raise CheckpointError("checkpoint contains CUDA RNG state but CUDA is unavailable")
        torch.cuda.set_rng_state_all(cuda)


def runtime_versions(device: str = "cpu") -> dict[str, str]:
    import ale_py
    import cv2
    import gymnasium

    versions = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "gymnasium": gymnasium.__version__,
        "ale": ale_py.__version__,
        "opencv": cv2.__version__,
    }
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise CheckpointError("checkpoint needs CUDA, which is unavailable")
        versions.update(
            gpu=torch.cuda.get_device_name(device),
            cuda=str(torch.version.cuda),
            cudnn=str(torch.backends.cudnn.version()),
        )
    return versions


def _check_versions(stored: Mapping[str, Any], device: str) -> None:
    current = runtime_versions(device)
    keys = set(("torch", "numpy", "gymnasium", "ale")) | (stored.keys() & current.keys())
    mismatched = {
        key: (stored.get(key), current[key])
        for key in sorted(keys)
        if str(stored.get(key)) != current[key]
    }
    if mismatched:
        details = ", ".join(
            f"{key}: {old} -> {new}" for key, (old, new) in mismatched.items()
        )
        raise CheckpointError(
            "exact resume requires the recorded runtime versions "
            f"({details}); use the original environment or accept that bit-exact "
            "continuity is not guaranteed"
        )


# --------------------------------------------------------------------------
# buffer array encoding (zero-copy views in, copies out)
# --------------------------------------------------------------------------
_BUFFER_ARRAYS = ("obs", "actions", "rewards", "dones")


def encode_buffer_state(state: Mapping[str, Any]) -> dict[str, Any]:
    encoded = dict(state)
    for key in _BUFFER_ARRAYS:
        array = np.asarray(state[key])
        if not array.flags.c_contiguous:
            array = np.ascontiguousarray(array)
        encoded[key] = torch.from_numpy(array)
    encoded["truncated_next_obs"] = {
        int(slot): torch.from_numpy(np.ascontiguousarray(np.asarray(frame)))
        for slot, frame in state.get("truncated_next_obs", {}).items()
    }
    encoded["capacity"] = int(state["capacity"])
    encoded["obs_shape"] = tuple(int(size) for size in state["obs_shape"])
    encoded["pos"] = int(state["pos"])
    encoded["full"] = bool(state["full"])
    return encoded


def decode_buffer_state(state: Mapping[str, Any]) -> dict[str, Any]:
    decoded = dict(state)
    for key in _BUFFER_ARRAYS:
        value = state[key]
        if torch.is_tensor(value):
            value = value.detach().cpu().numpy()
        decoded[key] = np.array(value, copy=True)
    decoded["truncated_next_obs"] = {
        int(slot): np.array(
            frame.detach().cpu().numpy() if torch.is_tensor(frame) else frame,
            copy=True,
        )
        for slot, frame in state.get("truncated_next_obs", {}).items()
    }
    decoded["capacity"] = int(state["capacity"])
    decoded["obs_shape"] = tuple(int(size) for size in state["obs_shape"])
    decoded["pos"] = int(state["pos"])
    decoded["full"] = bool(state["full"])
    return decoded


# --------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------
def _array_meta(value: Any) -> tuple[tuple[int, ...], Any]:
    if torch.is_tensor(value):
        return tuple(value.shape), value.dtype
    array = np.asarray(value)
    return array.shape, array.dtype


def _expect_shape_dtype(
    value: Any, shape: tuple[int, ...], dtype: Any, name: str
) -> None:
    actual_shape, actual_dtype = _array_meta(value)
    if actual_shape != shape:
        raise CheckpointError(
            f"checkpoint {name} has shape {actual_shape}, expected {shape}"
        )
    expected = np.dtype(dtype)
    actual = np.dtype(str(actual_dtype).replace("torch.", "")) if torch.is_tensor(value) else np.dtype(actual_dtype)
    if actual != expected:
        raise CheckpointError(
            f"checkpoint {name} has dtype {actual}, expected {expected}"
        )


def validate_payload(
    payload: Mapping[str, Any],
    *,
    encoded: bool,
    expected_step: int | None = None,
) -> None:
    """Cheap structural validation shared by save and load."""
    if not isinstance(payload, Mapping):
        raise CheckpointError("checkpoint payload is not a mapping")
    if payload.get("format") != FORMAT:
        if {"policy", "target", "optimizer", "rng"}.issubset(payload):
            raise CheckpointError(
                "this file is the legacy weights-only agent.pt; exact resume "
                "needs a full checkpoint.pt written by this runner"
            )
        raise CheckpointError(f"unknown checkpoint format: {payload.get('format')!r}")
    if payload.get("version") != VERSION:
        raise CheckpointError(
            f"unsupported checkpoint version {payload.get('version')!r}; "
            f"this runner reads version {VERSION}"
        )
    missing = _REQUIRED_TOP_LEVEL - set(payload)
    if missing:
        raise CheckpointError(f"checkpoint is missing fields: {sorted(missing)}")

    step = payload["step"]
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise CheckpointError(f"invalid checkpoint step: {step!r}")
    if expected_step is not None and step != expected_step:
        raise CheckpointError(
            f"checkpoint step {step} does not match the requested step {expected_step}"
        )

    config = payload["config"]
    if not isinstance(config, Mapping):
        raise CheckpointError("checkpoint config must be a mapping")
    if payload["config_sha256"] != config_digest(config):
        raise CheckpointError("checkpoint config digest does not match its contents")
    if payload["device"] != config.get("run", {}).get("device"):
        raise CheckpointError("checkpoint device does not match config")
    _check_versions(payload["versions"], payload["device"])

    algo = config.get("algo", {})
    capacity = int(algo.get("replay_capacity", -1))
    env = config.get("env", {})
    obs_shape = (
        int(env.get("frame_stack", -1)),
        int(env.get("frame_size", -1)),
        int(env.get("frame_size", -1)),
    )

    buffer = payload["buffer"]
    if not isinstance(buffer, Mapping):
        raise CheckpointError("checkpoint buffer state must be a mapping")
    if int(buffer.get("capacity", -1)) != capacity:
        raise CheckpointError("checkpoint buffer capacity does not match config")
    if tuple(int(size) for size in buffer.get("obs_shape", ())) != obs_shape:
        raise CheckpointError("checkpoint buffer obs_shape does not match config")
    for key, dtype in (
        ("obs", np.uint8),
        ("actions", np.int64),
        ("rewards", np.float32),
        ("dones", bool),
    ):
        if key not in buffer:
            raise CheckpointError(f"checkpoint buffer lacks {key!r}")
        shape = (capacity, *obs_shape) if key == "obs" else (capacity,)
        _expect_shape_dtype(buffer[key], shape, dtype, f"buffer.{key}")
    pos = buffer.get("pos")
    if isinstance(pos, bool) or not isinstance(pos, int) or not 0 <= pos < capacity:
        raise CheckpointError(f"checkpoint buffer pos is invalid: {pos!r}")
    if not isinstance(buffer.get("full"), bool):
        raise CheckpointError("checkpoint buffer full flag must be a bool")
    if not isinstance(buffer.get("rng"), Mapping):
        raise CheckpointError("checkpoint buffer RNG state is missing")
    truncated = buffer.get("truncated_next_obs", {})
    if not isinstance(truncated, Mapping):
        raise CheckpointError("checkpoint truncated_next_obs must be a mapping")
    for slot, frame in truncated.items():
        if isinstance(slot, bool) or not isinstance(slot, (int, np.integer)):
            raise CheckpointError(f"checkpoint truncated slot is invalid: {slot!r}")
        if not 0 <= int(slot) < capacity:
            raise CheckpointError(f"checkpoint truncated slot is out of range: {slot}")
        _expect_shape_dtype(frame, obs_shape, np.uint8, "buffer.truncated_next_obs")

    agent = payload["agent"]
    if not isinstance(agent, Mapping) or not {"policy", "target", "optimizer", "rng"}.issubset(agent):
        raise CheckpointError("checkpoint agent state is incomplete")
    trainer = payload["trainer"]
    required_trainer = {
        "agent_steps",
        "updates",
        "episodes",
        "episode_return",
        "returns",
        "last_loss",
        "next_eval_frame",
        "observation",
        "env",
    }
    if not isinstance(trainer, Mapping) or not required_trainer.issubset(trainer):
        raise CheckpointError("checkpoint trainer state is incomplete")
    if int(trainer["agent_steps"]) != step:
        raise CheckpointError("checkpoint trainer step does not match payload step")
    if not isinstance(trainer["returns"], list):
        raise CheckpointError("checkpoint trainer returns must be a list")
    _expect_shape_dtype(trainer["observation"], obs_shape, np.uint8, "trainer.observation")
    env_state = trainer["env"]
    if not isinstance(env_state, Mapping) or not isinstance(env_state.get("chain"), list):
        raise CheckpointError("checkpoint environment state is incomplete")

    evaluator = payload["evaluator"]
    if (
        not isinstance(evaluator, Mapping)
        or "rng" not in evaluator
        or "action_repeat" not in evaluator
    ):
        raise CheckpointError("checkpoint evaluator state is incomplete")
    if int(evaluator["action_repeat"]) != int(env.get("action_repeat", -1)):
        raise CheckpointError("checkpoint evaluator action_repeat does not match config")

    metrics = payload["metrics"]
    if not isinstance(metrics, Mapping):
        raise CheckpointError("checkpoint metrics state must be a mapping")
    lines = metrics.get("lines")
    size = metrics.get("bytes")
    digest = metrics.get("sha256")
    if (
        isinstance(lines, bool)
        or not isinstance(lines, int)
        or lines < 0
        or isinstance(size, bool)
        or not isinstance(size, int)
        or size < 0
        or not isinstance(digest, str)
        or len(digest) != 64
    ):
        raise CheckpointError("checkpoint metrics prefix state is invalid")
    if not isinstance(payload["evaluations"], list):
        raise CheckpointError("checkpoint evaluations must be a list")
    if not isinstance(payload["rng"], Mapping):
        raise CheckpointError("checkpoint global RNG state must be a mapping")


# --------------------------------------------------------------------------
# atomic save / trusted load
# --------------------------------------------------------------------------
def _fsync_directory(path: Path) -> None:
    if os.name == "nt":
        return
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _validate_written_file(path: Path, expected_step: int) -> None:
    with zipfile.ZipFile(path) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise CheckpointError(f"checkpoint archive CRC failed at {bad!r}")
        names = archive.namelist()
        if not any(name == "data.pkl" or name.endswith("/data.pkl") for name in names):
            raise CheckpointError("checkpoint archive lacks data.pkl")

    # mmap keeps validation from allocating a second replay buffer on Linux.
    # Windows replacement requires the file handles to be closed; the small
    # Python-side fallback there reads fully.
    use_mmap = os.name != "nt"
    loaded = torch.load(
        path, map_location="cpu", weights_only=False, mmap=use_mmap
    )
    try:
        validate_payload(loaded, encoded=True, expected_step=expected_step)
    finally:
        del loaded
        gc.collect()


def atomic_save_checkpoint(path: str | Path, payload: Mapping[str, Any]) -> None:
    """Validate, fsync and atomically replace a full checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    validate_payload(payload, encoded=False)
    encoded = dict(payload)
    encoded["buffer"] = encode_buffer_state(payload["buffer"])

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".tmp-", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            torch.save(encoded, handle)
            handle.flush()
            os.fsync(handle.fileno())
        _validate_written_file(temporary, int(payload["step"]))
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    except BaseException:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise


def load_checkpoint(
    path: str | Path, *, decode_buffer: bool = True
) -> dict[str, Any]:
    """Load and validate a trusted local checkpoint.

    ``decode_buffer=False`` leaves the replay arrays as (mmap-backed) tensors.
    The runner uses that mode and lets ``ReplayBuffer.load_state_dict`` copy
    once into its preallocated ring, avoiding a second 5.6 GB allocation.
    """
    path = Path(path)
    if not path.is_file():
        raise CheckpointError(f"checkpoint does not exist: {path}")
    try:
        try:
            payload = torch.load(
                path, map_location="cpu", weights_only=False, mmap=os.name != "nt"
            )
        except RuntimeError:
            # Legacy non-zip archives cannot be mmap-loaded. Fall back so the
            # caller sees the specific format/legacy error below.
            payload = torch.load(
                path, map_location="cpu", weights_only=False, mmap=False
            )
    except Exception as exc:
        raise CheckpointError(f"cannot read checkpoint {path}: {exc}") from exc
    validate_payload(payload, encoded=True)
    decoded = dict(payload)
    if decode_buffer:
        decoded["buffer"] = decode_buffer_state(payload["buffer"])
    return decoded


def resolve_resume_path(value: str | Path) -> Path:
    """Resolve a run directory or checkpoint file to a checkpoint file."""
    path = Path(value)
    if path.is_dir():
        candidate = path / CHECKPOINT_FILENAME
        if not candidate.is_file():
            legacy = path / "agent.pt"
            if legacy.is_file():
                raise CheckpointError(
                    f"{path} contains only the legacy weights-only agent.pt; "
                    "exact resume requires checkpoint.pt"
                )
            raise CheckpointError(f"no {CHECKPOINT_FILENAME} in {path}")
        return candidate
    return path


def file_sha256(path: str | Path, *, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


__all__ = [
    "CHECKPOINT_FILENAME",
    "CheckpointError",
    "FORMAT",
    "VERSION",
    "atomic_save_checkpoint",
    "capture_global_rng",
    "config_digest",
    "config_from_dict",
    "config_to_dict",
    "decode_buffer_state",
    "encode_buffer_state",
    "file_sha256",
    "load_checkpoint",
    "resolve_resume_path",
    "restore_global_rng",
    "runtime_versions",
    "validate_payload",
]
