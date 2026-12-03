"""Focused tests for the native-row Pong imitation architecture."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from miae01_dqn.pong_failure_search import sha256_file

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "tools" / "pong_imitation_train.py"
NATIVE_PATH = ROOT / "tools" / "pong_imitation_native.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


NATIVE = _load("pong_imitation_native_test", NATIVE_PATH)
MODULE = _load("pong_imitation_train_test", TRAIN_PATH)


def _write_split(path: Path, *, seeds, actions, phases, rng_seed) -> Path:
    rng = np.random.default_rng(rng_seed)
    observations = rng.integers(
        0, 256, size=(len(seeds), 4, 84, 84), dtype=np.uint8
    )
    np.savez(
        path,
        observations=observations,
        actions=np.asarray(actions, dtype=np.uint8),
        phases=np.asarray(phases, dtype=np.uint8),
        opening_seeds=np.asarray(seeds, dtype=np.int64),
    )
    return path


def _splits(tmp_path: Path) -> tuple[Path, Path]:
    train = _write_split(
        tmp_path / "train.npz",
        seeds=[70000, 70000, 70001, 70001, 70002, 70002, 70003, 70003],
        actions=[0, 1, 2, 3, 4, 5, 1, 0],
        phases=[0, 1, 2, 1, 0, 1, 2, 1],
        rng_seed=1,
    )
    validation = _write_split(
        tmp_path / "validation.npz",
        seeds=[71000, 71000, 71001, 71001],
        actions=[0, 1, 2, 3],
        phases=[0, 1, 2, 0],
        rng_seed=2,
    )
    return train, validation


def _run(tmp_path: Path, *extra: str) -> Path:
    train, validation = _splits(tmp_path)
    out = tmp_path / "run"
    MODULE.main([
        "--train", str(train),
        "--validation", str(validation),
        "--out", str(out),
        "--seed", "17",
        "--device", "cpu",
        "--epochs", "1",
        "--batch-size", "4",
        *extra,
    ])
    return out


def test_row_projection_keeps_native_ball_and_paddle_rows_and_bands() -> None:
    frames = torch.zeros(1, 4, 84, 84, dtype=torch.uint8)
    frames[0, 1, 40, 50] = 255   # centre band, frame 1
    frames[0, 3, 30, 8] = 255    # left paddle band, frame 3
    features = NATIVE.row_projection_features(frames)
    # frame * 3 bands * 63 rows + band * 63 rows + (row - 14)
    assert features.shape == (1, NATIVE.FEATURE_DIM)
    centre = 1 * 3 * 63 + 1 * 63 + (40 - 14)
    left = 3 * 3 * 63 + 0 * 63 + (30 - 14)
    assert features[0, centre].item() == pytest.approx(1.0)
    assert features[0, left].item() == pytest.approx(1.0)
    assert features.sum().item() == pytest.approx(2.0)


def test_cli_native_checkpoint_loads_as_standalone_policy(tmp_path: Path) -> None:
    out = _run(tmp_path, "--architecture", "native-row")

    policy = NATIVE.load_native_policy(
        out / "agent.pt",
        sha256_file(out / "agent.pt"),
        epsilon=0.0,
        seed=0,
    )
    stack = np.zeros(NATIVE.OBS_SHAPE, dtype=np.uint8)
    values = policy.q_values(stack)
    assert values.shape == (NATIVE.N_ACTIONS,)
    assert np.isfinite(values).all()
    assert 0 <= policy(stack) < NATIVE.N_ACTIONS

    replay = NATIVE.load_native_policy(
        out / "agent.pt", epsilon=0.0, seed=0
    )
    np.testing.assert_array_equal(policy.q_values(stack), replay.q_values(stack))

    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["architecture"]["name"] == "native-row"
    assert metrics["architecture"]["feature_dim"] == NATIVE.FEATURE_DIM

    checkpoint = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
    assert checkpoint["architecture"] == "native-row"
    assert checkpoint["model"]["classifier.0.weight"].shape == (
        NATIVE.DEFAULT_HIDDEN_DIM, NATIVE.FEATURE_DIM
    )


def test_resume_rejects_architecture_change(tmp_path: Path) -> None:
    out = _run(tmp_path)  # default nature checkpoint
    train, validation = _splits(tmp_path)
    with pytest.raises(ValueError, match="architecture"):
        MODULE.main([
            "--train", str(train),
            "--validation", str(validation),
            "--out", str(out),
            "--seed", "17",
            "--device", "cpu",
            "--epochs", "2",
            "--batch-size", "4",
            "--architecture", "native-row",
            "--resume",
        ])


def test_default_architecture_remains_nature_and_loadable(tmp_path: Path) -> None:
    out = _run(tmp_path)
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["architecture"]["name"] == "nature"
    checkpoint = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
    assert checkpoint["architecture"] == "nature"
