"""Behaviour-clone the frozen Pong teacher.

``--architecture nature`` (default) uses the pooled Nature Q-network and
exports a checkpoint compatible with ``load_pong_policy``.  ``--architecture
native-row`` uses the compact fixed native-row projection in
``tools/pong_imitation_native.py`` and exports a checkpoint for
``load_native_policy``.  Both architectures keep the same dataset, balanced
sampler, reward-free labels and six-action learned argmax policy.

The dataset is a fixed NPZ split produced outside evaluation.  Every row is one
teacher decision from the held-development families:

``observations``  uint8  ``(N, 4, 84, 84)`` chronological frame stack
``actions``       uint8/int64 ``(N,)`` teacher action in ``[0, 5]``
``phases``        uint8  ``(N,)`` 0 rally, 1 left waiting, 2 right waiting
``opening_seeds`` int64  ``(N,)`` opening-family seed for that row

Training only reads the supplied train and validation files.  It never runs
the simulator or evaluates anything outside the supplied validation split.
The final fixed-epoch policy is saved as a plain CPU ``state_dict`` in
``agent.pt``; reload it with :func:`miae01_dqn.pong_arena.load_pong_policy`
for ``nature`` or :func:`tools.pong_imitation_native.load_native_policy` for
``native-row``.  Every completed epoch also writes ``last.pt`` with the model,
optimizer, architecture and sampler/RNG bookkeeping so ``--resume`` can
continue exactly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from miae01_dqn.network import QNetwork
from miae01_dqn.pong_arena import observation_sha256
from tools import pong_imitation_geometry, pong_imitation_native

FRAME_STACK = 4
FRAME_SIZE = 84
N_ACTIONS = 6
OBS_SHAPE = (FRAME_STACK, FRAME_SIZE, FRAME_SIZE)
PHASE_NAMES = {0: "rally", 1: "left_waiting", 2: "right_waiting"}
LEFT_SERVE_PHASE = 1
CHECKPOINT_FORMAT = 1
DEFAULT_BATCH_SIZE = 64
DEFAULT_LEARNING_RATE = 1e-3
ARCHITECTURES = ("nature", "native-row", "pixel-geometry")
DEFAULT_ARCHITECTURE = "nature"


def architecture_spec(architecture: str) -> dict[str, Any]:
    """Describe the selected network and its inference input contract."""
    if architecture == "nature":
        return {
            "name": "nature",
            "module": "miae01_dqn.network.QNetwork",
            "input_shape": list(OBS_SHAPE),
            "actions": N_ACTIONS,
        }
    if architecture == "native-row":
        return pong_imitation_native.architecture_spec()
    if architecture == "pixel-geometry":
        return pong_imitation_geometry.architecture_spec()
    raise ValueError(f"unknown architecture: {architecture}")


def build_model(architecture: str) -> torch.nn.Module:
    """Construct the requested policy network on CPU."""
    if architecture == "nature":
        return QNetwork(OBS_SHAPE, N_ACTIONS)
    if architecture == "native-row":
        return pong_imitation_native.NativeRowNetwork(OBS_SHAPE, N_ACTIONS)
    if architecture == "pixel-geometry":
        return pong_imitation_geometry.PixelGeometryNetwork()
    raise ValueError(f"unknown architecture: {architecture}")


# ---------------------------------------------------------------------------
# dataset
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PongSplit:
    """Validated arrays from one NPZ split."""

    observations: np.ndarray
    actions: np.ndarray
    phases: np.ndarray
    opening_seeds: np.ndarray
    sha256: str

    def __len__(self) -> int:
        return int(self.actions.shape[0])


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_split(path: str | Path, *, name: str) -> PongSplit:
    """Load and strictly validate one NPZ imitation split.

    Shapes, dtypes, label ranges and row counts are checked explicitly so a
    malformed generation run fails before any optimisation starts.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{name} split does not exist: {path}")
    with np.load(path, allow_pickle=False) as archive:
        required = ("observations", "actions", "phases", "opening_seeds")
        missing = [key for key in required if key not in archive.files]
        _require(not missing, f"{name} split is missing keys: {', '.join(missing)}")
        observations = np.asarray(archive["observations"])
        actions = np.asarray(archive["actions"])
        phases = np.asarray(archive["phases"])
        opening_seeds = np.asarray(archive["opening_seeds"])

    _require(observations.dtype == np.uint8,
             f"{name} observations must be uint8, got {observations.dtype}")
    _require(observations.ndim == 4 and observations.shape[1:] == OBS_SHAPE,
             f"{name} observations must have shape (N, 4, 84, 84), "
             f"got {observations.shape}")
    count = observations.shape[0]
    _require(count > 0, f"{name} split is empty")

    _require(actions.dtype in (np.dtype(np.uint8), np.dtype(np.int64)),
             f"{name} actions must be uint8 or int64, got {actions.dtype}")
    _require(actions.shape == (count,),
             f"{name} actions must have shape ({count},), got {actions.shape}")
    actions64 = actions.astype(np.int64, copy=False)
    _require(int(actions64.min()) >= 0 and int(actions64.max()) < N_ACTIONS,
             f"{name} actions must be in [0, {N_ACTIONS - 1}], "
             f"got [{int(actions64.min())}, {int(actions64.max())}]")

    _require(phases.dtype == np.uint8,
             f"{name} phases must be uint8, got {phases.dtype}")
    _require(phases.shape == (count,),
             f"{name} phases must have shape ({count},), got {phases.shape}")
    phase_values = np.unique(phases)
    _require(bool(np.all(phase_values <= max(PHASE_NAMES))),
             f"{name} phases must be 0, 1 or 2, got {phase_values.tolist()}")

    _require(opening_seeds.dtype == np.int64,
             f"{name} opening_seeds must be int64, got {opening_seeds.dtype}")
    _require(opening_seeds.shape == (count,),
             f"{name} opening_seeds must have shape ({count},), "
             f"got {opening_seeds.shape}")

    return PongSplit(
        observations=observations,
        actions=actions64,
        phases=phases,
        opening_seeds=opening_seeds,
        sha256=file_sha256(path),
    )


def check_family_disjoint(train: PongSplit, validation: PongSplit) -> dict[str, Any]:
    """Require disjoint opening-seed families and return the observed counts."""
    train_seeds = {int(seed) for seed in np.unique(train.opening_seeds)}
    validation_seeds = {int(seed) for seed in np.unique(validation.opening_seeds)}
    overlap = train_seeds & validation_seeds
    _require(not overlap,
             "training and validation opening-seed families must be disjoint; "
             f"shared seeds: {sorted(overlap)[:10]}")
    return {
        "train_opening_seeds": sorted(train_seeds),
        "validation_opening_seeds": sorted(validation_seeds),
        "train_opening_families": len(train_seeds),
        "validation_opening_families": len(validation_seeds),
    }


def phase_counts(phases: np.ndarray) -> dict[str, int]:
    values = np.asarray(phases)
    return {
        PHASE_NAMES[phase]: int(np.count_nonzero(values == phase))
        for phase in sorted(PHASE_NAMES)
    }


# ---------------------------------------------------------------------------
# deterministic balanced sampling
# ---------------------------------------------------------------------------
def sampler_layout(phases: np.ndarray, batch_size: int) -> dict[str, int]:
    """Explicit per-batch counts: half left-serve rows, half everything else."""
    _require(batch_size >= 2, f"batch_size must be >= 2, got {batch_size}")
    values = np.asarray(phases)
    left = int(np.count_nonzero(values == LEFT_SERVE_PHASE))
    other = int(values.size - left)
    if left == 0:
        left_draw, other_draw = 0, batch_size
    elif other == 0:
        left_draw, other_draw = batch_size, 0
    else:
        left_draw = batch_size // 2
        other_draw = batch_size - left_draw
    return {
        "batch_size": batch_size,
        "left_waiting_draws": left_draw,
        "other_phase_draws": other_draw,
        "left_waiting_rows": left,
        "other_phase_rows": other,
        "batches_per_epoch": max(1, math.ceil(int(values.size) / batch_size)),
    }


def balanced_batch_indices(
    phases: np.ndarray,
    *,
    batch_size: int,
    seed: int,
    epoch: int,
) -> Iterable[np.ndarray]:
    """Yield minibatch row indices with a fixed left-serve/other split.

    The schedule depends only on ``(seed, epoch)``, so a resumed run replays
    the same batches.  Sampling is with replacement when a group is smaller
    than the number of draws, which keeps FIRE-heavy left-serve rows present.
    """
    values = np.asarray(phases)
    layout = sampler_layout(values, batch_size)
    left = np.flatnonzero(values == LEFT_SERVE_PHASE)
    other = np.flatnonzero(values != LEFT_SERVE_PHASE)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(epoch)]))

    for _ in range(layout["batches_per_epoch"]):
        parts = []
        if layout["left_waiting_draws"]:
            parts.append(rng.choice(
                left,
                size=layout["left_waiting_draws"],
                replace=layout["left_waiting_draws"] > left.size,
            ))
        if layout["other_phase_draws"]:
            parts.append(rng.choice(
                other,
                size=layout["other_phase_draws"],
                replace=layout["other_phase_draws"] > other.size,
            ))
        batch = np.concatenate(parts)
        rng.shuffle(batch)
        yield batch


# ---------------------------------------------------------------------------
# validation metrics
# ---------------------------------------------------------------------------
def unique_observation_indices(observations: np.ndarray) -> np.ndarray:
    """First occurrence of every distinct observation, in input order."""
    seen: set[str] = set()
    keep: list[int] = []
    for index in range(observations.shape[0]):
        digest = observation_sha256(observations[index])
        if digest not in seen:
            seen.add(digest)
            keep.append(index)
    return np.asarray(keep, dtype=np.int64)


def _confusion(true: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    matrix = np.zeros((N_ACTIONS, N_ACTIONS), dtype=np.int64)
    np.add.at(matrix, (true, predicted), 1)
    return matrix


def _action_summary(true: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    support = [int(np.count_nonzero(true == action)) for action in range(N_ACTIONS)]
    recall = [
        (float(np.count_nonzero((true == action) & (predicted == action))) / support[action])
        if support[action] else None
        for action in range(N_ACTIONS)
    ]
    return {
        "support": support,
        "recall": recall,
        "fire_recall": recall[1],
    }


def evaluate(
    model: torch.nn.Module,
    split: PongSplit,
    *,
    device: torch.device,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Held-development metrics, primary denominators deduplicated."""
    model.eval()
    predictions: list[np.ndarray] = []
    per_sample_loss: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(split), batch_size):
            stop = min(start + batch_size, len(split))
            observations = torch.from_numpy(
                np.ascontiguousarray(split.observations[start:stop])
            ).to(device)
            actions = torch.from_numpy(split.actions[start:stop]).to(device)
            logits = model(observations)
            losses = F.cross_entropy(logits, actions, reduction="none")
            per_sample_loss.append(losses.detach().cpu().numpy())
            predictions.append(logits.argmax(dim=1).detach().cpu().numpy())

    predicted = np.concatenate(predictions).astype(np.int64, copy=False)
    losses = np.concatenate(per_sample_loss).astype(np.float64, copy=False)
    true = split.actions
    unique = unique_observation_indices(split.observations)
    unique_true = true[unique]
    unique_predicted = predicted[unique]
    unique_losses = losses[unique]

    overall = _action_summary(unique_true, unique_predicted)
    phase_report: dict[str, Any] = {}
    for phase, name in PHASE_NAMES.items():
        mask = split.phases[unique] == phase
        phase_true = unique_true[mask]
        phase_predicted = unique_predicted[mask]
        summary = _action_summary(phase_true, phase_predicted)
        summary.update({
            "samples": int(phase_true.size),
            "accuracy": (float(np.mean(phase_true == phase_predicted))
                         if phase_true.size else None),
            "confusion": _confusion(phase_true, phase_predicted).tolist(),
        })
        phase_report[name] = summary

    phase_action_counts = {
        name: [
            int(np.count_nonzero(
                (split.phases[unique] == phase) & (unique_true == action)
            ))
            for action in range(N_ACTIONS)
        ]
        for phase, name in PHASE_NAMES.items()
    }
    phase_action_rates = {
        name: [
            (count / int(np.count_nonzero(split.phases[unique] == phase))
             if np.count_nonzero(split.phases[unique] == phase) else None)
            for count in counts
        ]
        for name, counts in phase_action_counts.items()
    }

    return {
        "loss": float(unique_losses.mean()),
        "raw_loss": float(losses.mean()),
        "samples": int(true.size),
        "unique_samples": int(unique.size),
        "duplicates_removed": int(true.size - unique.size),
        "accuracy": float(np.mean(unique_true == unique_predicted)),
        "raw_accuracy": float(np.mean(true == predicted)),
        "confusion": _confusion(unique_true, unique_predicted).tolist(),
        "confusion_orientation": "rows_true_columns_predicted",
        "action": overall,
        "fire_recall": overall["fire_recall"],
        "phase": phase_report,
        "phase_action_counts": phase_action_counts,
        "phase_action_rates": phase_action_rates,
        "predicted_action_counts": [
            int(np.count_nonzero(unique_predicted == action))
            for action in range(N_ACTIONS)
        ],
        "true_action_counts": overall["support"],
    }


# ---------------------------------------------------------------------------
# checkpointing and training
# ---------------------------------------------------------------------------
def _to_cpu(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, Mapping):
        return {key: _to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_cpu(item) for item in value)
    return value


def _atomic_torch_save(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _atomic_json_save(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _set_determinism(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _checkpoint_payload(
    *,
    epoch: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    train: PongSplit,
    validation: PongSplit,
    seed: int,
    batch_size: int,
    learning_rate: float,
    architecture: str,
    history: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "format": CHECKPOINT_FORMAT,
        "architecture": architecture,
        "epoch": int(epoch),
        "model": _to_cpu(model.state_dict()),
        "optimizer": _to_cpu(optimizer.state_dict()),
        "seed": int(seed),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "train_sha256": train.sha256,
        "validation_sha256": validation.sha256,
        "history": history,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": (torch.cuda.get_rng_state_all()
                           if torch.cuda.is_available() else None),
    }


def _load_resume(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    train: PongSplit,
    validation: PongSplit,
    seed: int,
    architecture: str,
) -> tuple[int, list[dict[str, Any]]]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, Mapping) or payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"unsupported resume checkpoint: {path}")
    if int(payload["seed"]) != int(seed):
        raise ValueError(
            f"resume seed {payload['seed']} differs from --seed {seed}"
        )
    resumed_architecture = str(payload.get("architecture", DEFAULT_ARCHITECTURE))
    if resumed_architecture != architecture:
        raise ValueError(
            f"resume architecture {resumed_architecture} differs from "
            f"--architecture {architecture}"
        )
    if payload["train_sha256"] != train.sha256:
        raise ValueError("resume checkpoint belongs to a different training split")
    if payload["validation_sha256"] != validation.sha256:
        raise ValueError("resume checkpoint belongs to a different validation split")
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    torch.set_rng_state(payload["torch_rng_state"])
    if payload.get("cuda_rng_state") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(payload["cuda_rng_state"])
    return int(payload["epoch"]), list(payload["history"])


def train(
    train_split: PongSplit,
    validation_split: PongSplit,
    *,
    out: Path,
    seed: int,
    device: torch.device,
    epochs: int,
    batch_size: int,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    architecture: str = DEFAULT_ARCHITECTURE,
    resume: bool = False,
) -> dict[str, Any]:
    family = check_family_disjoint(train_split, validation_split)
    layout = sampler_layout(train_split.phases, batch_size)
    _set_determinism(seed)

    model = build_model(architecture).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    start_epoch = 0
    history: list[dict[str, Any]] = []
    checkpoint_path = out / "last.pt"
    if resume:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"--resume requested but {checkpoint_path} is missing")
        start_epoch, history = _load_resume(
            checkpoint_path,
            model=model,
            optimizer=optimizer,
            train=train_split,
            validation=validation_split,
            seed=seed,
            architecture=architecture,
        )
        print(
            f"resumed at epoch {start_epoch} from {checkpoint_path} "
            f"architecture={architecture}",
            flush=True,
        )

    action_tensor = torch.from_numpy(train_split.actions)
    train_phase_counts = phase_counts(train_split.phases)
    print(
        f"train rows={len(train_split)} unique seeds={family['train_opening_families']} "
        f"phases={train_phase_counts}",
        flush=True,
    )
    print(
        f"validation rows={len(validation_split)} "
        f"unique seeds={family['validation_opening_families']} "
        f"phases={phase_counts(validation_split.phases)}",
        flush=True,
    )
    print(
        f"balanced layout: left_waiting={layout['left_waiting_draws']}/batch, "
        f"other={layout['other_phase_draws']}/batch, "
        f"batches/epoch={layout['batches_per_epoch']}",
        flush=True,
    )

    for epoch in range(start_epoch, epochs):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_rows = 0
        drawn = {"left_waiting": 0, "other": 0}
        for indices in balanced_batch_indices(
            train_split.phases, batch_size=batch_size, seed=seed, epoch=epoch
        ):
            observations = torch.from_numpy(
                np.ascontiguousarray(train_split.observations[indices])
            ).to(device)
            actions = action_tensor[indices].to(device)
            logits = model(observations)
            loss = F.cross_entropy(logits, actions)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            rows = int(actions.numel())
            total_loss += float(loss.item()) * rows
            total_correct += int((logits.argmax(dim=1) == actions).sum().item())
            total_rows += rows
            is_left = train_split.phases[indices] == LEFT_SERVE_PHASE
            drawn["left_waiting"] += int(np.count_nonzero(is_left))
            drawn["other"] += int(np.count_nonzero(~is_left))

        record = {
            "epoch": epoch + 1,
            "loss": total_loss / total_rows,
            "accuracy": total_correct / total_rows,
            "rows": total_rows,
            "drawn": drawn,
        }
        history.append(record)
        print(
            f"epoch {epoch + 1}/{epochs} loss={record['loss']:.5f} "
            f"accuracy={record['accuracy']:.4f} rows={total_rows} drawn={drawn}",
            flush=True,
        )
        _atomic_torch_save(
            _checkpoint_payload(
                epoch=epoch + 1,
                model=model,
                optimizer=optimizer,
                train=train_split,
                validation=validation_split,
                seed=seed,
                batch_size=batch_size,
                learning_rate=learning_rate,
                architecture=architecture,
                history=history,
            ),
            checkpoint_path,
        )

    validation = evaluate(model, validation_split, device=device)
    agent_path = out / "agent.pt"
    model.cpu()
    _atomic_torch_save(model.state_dict(), agent_path)

    report = {
        "seed": int(seed),
        "device": str(device),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "architecture": architecture_spec(architecture),
        "datasets": {
            "train_sha256": train_split.sha256,
            "validation_sha256": validation_split.sha256,
            **family,
        },
        "sampler": {"seed": int(seed), **layout},
        "train_phase_counts": train_phase_counts,
        "validation": validation,
        "history": history,
        "agent": str(agent_path),
        "agent_sha256": file_sha256(agent_path),
        "resume_checkpoint": str(checkpoint_path),
    }
    _atomic_json_save(report, out / "metrics.json")
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True,
                        help="training split NPZ")
    parser.add_argument("--validation", type=Path, required=True,
                        help="held-development validation split NPZ")
    parser.add_argument("--out", type=Path, required=True,
                        help="output directory")
    parser.add_argument("--seed", type=int, required=True,
                        help="training/init/sampler seed")
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--epochs", type=int, required=True,
                        help="fixed number of epochs")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--architecture", choices=ARCHITECTURES,
                        default=DEFAULT_ARCHITECTURE,
                        help="policy network: pooled Nature CNN or native rows")
    parser.add_argument("--resume", action="store_true",
                        help="continue from OUT/last.pt when present")
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("--epochs must be >= 1")
    if args.batch_size < 2:
        parser.error("--batch-size must be >= 2")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be > 0")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested but CUDA is not available")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    train_split = load_split(args.train, name="training")
    validation_split = load_split(args.validation, name="validation")
    report = train(
        train_split,
        validation_split,
        out=args.out,
        seed=args.seed,
        device=torch.device(args.device),
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        architecture=args.architecture,
        resume=args.resume,
    )
    validation = report["validation"]
    print(
        f"architecture={args.architecture} "
        f"validation loss={validation['loss']:.5f} "
        f"accuracy={validation['accuracy']:.4f} "
        f"raw_accuracy={validation['raw_accuracy']:.4f} "
        f"unique={validation['unique_samples']}/{validation['samples']}",
        flush=True,
    )
    for name in PHASE_NAMES.values():
        phase = validation["phase"][name]
        accuracy = "n/a" if phase["accuracy"] is None else f"{phase['accuracy']:.4f}"
        fire = "n/a" if phase["fire_recall"] is None else f"{phase['fire_recall']:.4f}"
        print(f"  phase {name}: samples={phase['samples']} accuracy={accuracy} "
              f"fire_recall={fire}", flush=True)
    fire = validation["fire_recall"]
    print(f"FIRE recall={fire:.4f}" if fire is not None else "FIRE recall=n/a",
          flush=True)
    print("confusion (rows true, columns predicted, deduplicated):", flush=True)
    for action, row in enumerate(validation["confusion"]):
        print(f"  {action}: {row}", flush=True)
    print(f"wrote {report['agent']} sha256={report['agent_sha256']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
