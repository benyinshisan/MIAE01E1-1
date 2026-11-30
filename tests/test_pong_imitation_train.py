"""Focused tests for the Pong imitation trainer CLI and its pure helpers."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from miae01_dqn.network import QNetwork

TOOL_PATH = Path(__file__).resolve().parents[1] / "tools" / "pong_imitation_train.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location("pong_imitation_train", TOOL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


MODULE = _load_tool()


def _write_split(
    path: Path,
    *,
    seeds: list[int],
    actions: list[int],
    phases: list[int],
    rng_seed: int,
    observation_dtype=np.uint8,
    action_dtype=np.uint8,
    phase_dtype=np.uint8,
) -> Path:
    rng = np.random.default_rng(rng_seed)
    observations = rng.integers(
        0, 256, size=(len(seeds), 4, 84, 84), dtype=np.uint8
    ).astype(observation_dtype)
    np.savez(
        path,
        observations=observations,
        actions=np.asarray(actions, dtype=action_dtype),
        phases=np.asarray(phases, dtype=phase_dtype),
        opening_seeds=np.asarray(seeds, dtype=np.int64),
    )
    return path


def _balanced_example(tmp_path: Path) -> tuple[Path, Path]:
    train = _write_split(
        tmp_path / "train.npz",
        seeds=[70000, 70000, 70001, 70001, 70002, 70002, 70003, 70003] * 2,
        actions=[0, 1, 2, 3, 4, 5, 1, 0] * 2,
        phases=[0, 1, 2, 1, 0, 1, 2, 1] * 2,
        rng_seed=1,
    )
    validation = _write_split(
        tmp_path / "validation.npz",
        seeds=[71000, 71000, 71001, 71001] * 4,
        actions=[0, 1, 2, 3, 4, 5, 1, 2] * 2,
        phases=[0, 1, 2, 0, 1, 2, 1, 0] * 2,
        rng_seed=2,
    )
    return train, validation


def test_balanced_batches_are_deterministic_and_half_left_waiting() -> None:
    phases = np.asarray([0, 1, 2, 1, 0, 1] * 4, dtype=np.uint8)
    first = [batch.copy() for batch in MODULE.balanced_batch_indices(
        phases, batch_size=4, seed=11, epoch=0
    )]
    again = [batch.copy() for batch in MODULE.balanced_batch_indices(
        phases, batch_size=4, seed=11, epoch=0
    )]
    assert len(first) == 6
    assert all(batch.shape == (4,) for batch in first)
    for expected, actual in zip(first, again, strict=True):
        np.testing.assert_array_equal(expected, actual)
    for batch in first:
        assert int(np.count_nonzero(phases[batch] == 1)) == 2

    different = [batch.copy() for batch in MODULE.balanced_batch_indices(
        phases, batch_size=4, seed=12, epoch=0
    )]
    assert any(
        not np.array_equal(left, right)
        for left, right in zip(first, different, strict=True)
    )

    layout = MODULE.sampler_layout(phases, 5)
    assert layout["left_waiting_draws"] == 2
    assert layout["other_phase_draws"] == 3
    assert layout["left_waiting_rows"] == 12
    assert layout["other_phase_rows"] == 12


def test_deduplication_keeps_first_distinct_observation() -> None:
    observations = np.zeros((3, 4, 84, 84), dtype=np.uint8)
    observations[1] = observations[0]
    observations[2, 0, 0, 0] = 1
    assert MODULE.unique_observation_indices(observations).tolist() == [0, 2]


def test_load_split_rejects_wrong_dtypes_and_labels(tmp_path: Path) -> None:
    seeds = [70000, 70001]
    actions = [0, 1]
    phases = [0, 1]

    bad_observations = _write_split(
        tmp_path / "bad-observations.npz",
        seeds=seeds,
        actions=actions,
        phases=phases,
        rng_seed=3,
        observation_dtype=np.float32,
    )
    with pytest.raises(ValueError, match="observations must be uint8"):
        MODULE.load_split(bad_observations, name="training")

    bad_action_dtype = _write_split(
        tmp_path / "bad-action-dtype.npz",
        seeds=seeds,
        actions=actions,
        phases=phases,
        rng_seed=4,
        action_dtype=np.int32,
    )
    with pytest.raises(ValueError, match="actions must be uint8 or int64"):
        MODULE.load_split(bad_action_dtype, name="training")

    bad_action = _write_split(
        tmp_path / "bad-action.npz",
        seeds=seeds,
        actions=[0, 6],
        phases=phases,
        rng_seed=5,
    )
    with pytest.raises(ValueError, match="actions must be in"):
        MODULE.load_split(bad_action, name="training")

    bad_phase = _write_split(
        tmp_path / "bad-phase.npz",
        seeds=seeds,
        actions=actions,
        phases=[0, 3],
        rng_seed=6,
    )
    with pytest.raises(ValueError, match="phases must be 0, 1 or 2"):
        MODULE.load_split(bad_phase, name="training")


def test_disjoint_opening_families_are_required(tmp_path: Path) -> None:
    train = _write_split(
        tmp_path / "train.npz",
        seeds=[70000, 70001],
        actions=[0, 1],
        phases=[0, 1],
        rng_seed=7,
    )
    validation = _write_split(
        tmp_path / "validation.npz",
        seeds=[70001, 70002],
        actions=[0, 1],
        phases=[0, 1],
        rng_seed=8,
    )
    train_split = MODULE.load_split(train, name="training")
    validation_split = MODULE.load_split(validation, name="validation")
    with pytest.raises(ValueError, match="must be disjoint"):
        MODULE.check_family_disjoint(train_split, validation_split)


def test_cli_trains_fixed_epochs_and_saves_loadable_cpu_policy(
    tmp_path: Path,
) -> None:
    train, validation = _balanced_example(tmp_path)
    out = tmp_path / "run"
    exit_code = MODULE.main([
        "--train", str(train),
        "--validation", str(validation),
        "--out", str(out),
        "--seed", "17",
        "--device", "cpu",
        "--epochs", "1",
        "--batch-size", "4",
    ])
    assert exit_code == 0

    state = torch.load(out / "agent.pt", map_location="cpu", weights_only=True)
    network = QNetwork(MODULE.OBS_SHAPE, MODULE.N_ACTIONS)
    network.load_state_dict(state, strict=True)
    assert all(tensor.device.type == "cpu" for tensor in state.values())

    from miae01_dqn.pong_arena import load_pong_policy

    policy = load_pong_policy(
        out / "agent.pt",
        MODULE.file_sha256(out / "agent.pt"),
        device="cpu",
        epsilon=0.0,
        seed=0,
    )
    stack = np.zeros(MODULE.OBS_SHAPE, dtype=np.uint8)
    assert policy.q_values(stack).shape == (MODULE.N_ACTIONS,)
    assert 0 <= policy(stack) < MODULE.N_ACTIONS

    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["seed"] == 17
    assert metrics["epochs"] == 1
    assert metrics["sampler"]["left_waiting_draws"] == 2
    assert metrics["datasets"]["train_opening_families"] == 4
    assert metrics["datasets"]["validation_opening_families"] == 2
    assert metrics["validation"]["samples"] == 16
    assert metrics["validation"]["unique_samples"] == 16
    assert len(metrics["validation"]["confusion"]) == 6
    assert set(metrics["validation"]["phase"]) == {
        "rally", "left_waiting", "right_waiting"
    }
    assert metrics["validation"]["phase"]["left_waiting"]["samples"] > 0
    assert "fire_recall" in metrics["validation"]
    assert metrics["train_phase_counts"] == {
        "rally": 4, "left_waiting": 8, "right_waiting": 4
    }

    checkpoint = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
    assert checkpoint["epoch"] == 1
    assert "optimizer" in checkpoint and "model" in checkpoint
