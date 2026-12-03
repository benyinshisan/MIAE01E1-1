"""Issue #40: exact full-training checkpoint/resume regression coverage."""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from gymnasium import spaces

import miae01_dqn.runner as runner
from miae01_dqn.buffer import ReplayBuffer
from miae01_dqn.checkpoint import CheckpointError, load_checkpoint
from miae01_dqn.config import EnvSpec, RunConfig
from miae01_dqn.envs import EnvFactory, restore_env, snapshot_env
from miae01_dqn.trainer import Trainer


def _frame(value: int) -> np.ndarray:
    return np.full((1, 1, 1), value, np.uint8)


def test_buffer_state_roundtrip_preserves_ring_rng_and_truncation():
    buffer = ReplayBuffer(8, (1, 1, 1), seed=4)
    for i in range(11):
        buffer.push(
            _frame(i),
            i % 2,
            float(i),
            _frame(i + 1),
            False,
            truncated=(i == 5),
        )
    # A copy-on-write state lets callers keep a stable snapshot.
    snapshot = buffer.state_dict()
    before = [buffer.sample(3) for _ in range(6)]

    restored = ReplayBuffer(8, (1, 1, 1), seed=99)
    restored.load_state_dict(snapshot)
    after = [restored.sample(3) for _ in range(6)]
    for left, right in zip(before, after):
        np.testing.assert_array_equal(left.obs, right.obs)
        np.testing.assert_array_equal(left.actions, right.actions)
        np.testing.assert_array_equal(left.rewards, right.rewards)
        np.testing.assert_array_equal(left.dones, right.dones)
        np.testing.assert_array_equal(left.next_obs, right.next_obs)

    # A tensor view is also accepted so the runner can load without a second
    # full replay allocation.
    encoded = buffer.state_dict()
    for key in ("obs", "actions", "rewards", "dones"):
        encoded[key] = torch.from_numpy(encoded[key])
    encoded["truncated_next_obs"] = {
        key: torch.from_numpy(value)
        for key, value in encoded["truncated_next_obs"].items()
    }
    from_tensor = ReplayBuffer(8, (1, 1, 1), seed=1)
    from_tensor.load_state_dict(encoded)
    np.testing.assert_array_equal(from_tensor._obs, buffer._obs)


def test_env_snapshot_continues_exactly_after_episode_reset():
    factory = EnvFactory(EnvSpec())
    env = factory.make_train(123)
    env.reset()
    for step in range(30):
        env.step(step % 6)

    # Exercise the reset path explicitly: the wrapper RNG, ALE state, frame
    # stack and episodic-life bookkeeping must all survive.
    env.reset()
    snapshot = snapshot_env(env)
    actions = [(step * 5) % 6 for step in range(25)]
    expected = [env.step(action) for action in actions]
    env.close()

    restored = factory.make_train(999)
    restored.reset()
    restore_env(restored, snapshot)
    for action, (obs, reward, terminated, truncated, info) in zip(actions, expected):
        actual = restored.step(action)
        np.testing.assert_array_equal(actual[0], obs)
        assert actual[1:] == (reward, terminated, truncated, info)
    restored.close()


def test_trainer_restores_bounded_returns_deque_after_many_episodes():
    class EpisodicEnv:
        observation_space = spaces.Box(0, 255, (1, 1, 1), np.uint8)
        action_space = spaces.Discrete(2)

        def __init__(self):
            self.counter = 0

        def reset(self):
            return _frame(1), {}

        def step(self, action):
            self.counter += 1
            return _frame(1), 1.0, True, False, {"raw_reward": float(self.counter)}

        def close(self):
            pass

        def state_dict(self):
            return {"counter": self.counter}

        def load_state_dict(self, state):
            self.counter = int(state["counter"])

    class FlatAgent:
        def epsilon_at(self, *args):
            return 0.5

        def act(self, *args):
            return 0

        def update(self):
            return 1.0

        def sync_target(self):
            pass

        def q_values(self, *args):
            return np.zeros(2)

    class SinkBuffer:
        def push(self, *args, **kwargs):
            pass

    logger = SimpleNamespace(scalar=lambda *args: None)
    cfg = RunConfig().with_overrides(
        total_agent_steps=150,
        replay_start_frames=8,
        batch_size=2,
        learn_every_steps=2,
    )
    partial_cfg = cfg.with_overrides(total_agent_steps=120, checkpoint_every_steps=120)

    full_env = EpisodicEnv()
    full = Trainer(
        cfg,
        FlatAgent(),
        SimpleNamespace(make_train=lambda seed: full_env),
        SinkBuffer(),
        logger,
    ).run()

    first_env = EpisodicEnv()
    first_trainer = Trainer(
        partial_cfg,
        FlatAgent(),
        SimpleNamespace(make_train=lambda seed: first_env),
        SinkBuffer(),
        logger,
    )
    captured = {}

    def capture(step):
        captured["state"] = first_trainer.state_dict()

    first_trainer.run(on_checkpoint=capture, checkpoint_at_start=True)
    assert len(captured["state"]["returns"]) == 100

    resumed_env = EpisodicEnv()
    resumed = Trainer(
        cfg,
        FlatAgent(),
        SimpleNamespace(make_train=lambda seed: resumed_env),
        SinkBuffer(),
        logger,
    ).run(state=captured["state"])

    assert resumed.episodes == full.episodes == 150
    assert resumed.final_return_mean == full.final_return_mean == 100.5
    assert resumed.final_return_mean != np.mean(range(21, 151))


def _runner_config(root: Path, name: str, **overrides):
    values = {
        "total_agent_steps": 96,
        "replay_start_frames": 8,
        "batch_size": 2,
        "replay_capacity": 32,
        "episodes": 1,
        "max_episode_frames": 200,
        "every_frames": 256,
        "checkpoint_every_steps": 16,
        "device": "cpu",
        "seed": 7,
        "save_checkpoints": True,
        "log_dir": root,
        "run_name": name,
    }
    values.update(overrides)
    return runner.build_config(values)


def _non_sps(path: Path):
    return [
        row
        for row in map(json.loads, (path / "metrics.jsonl").read_text().splitlines())
        if row["tag"] != "SPS"
    ]


def _assert_equivalent(full_run: Path, resumed_run: Path):
    full = json.loads((full_run / "result.json").read_text())
    resumed = json.loads((resumed_run / "result.json").read_text())
    assert full["status"] == resumed["status"] == "complete"
    for key in ("agent_steps", "frames", "updates", "episodes", "final_return_mean"):
        assert full["train"][key] == resumed["train"][key]
    assert full["evaluations"] == resumed["evaluations"]
    assert _non_sps(full_run) == _non_sps(resumed_run)

    left = load_checkpoint(full_run / "checkpoint.pt")
    right = load_checkpoint(resumed_run / "checkpoint.pt")
    for key in ("obs", "actions", "rewards", "dones"):
        np.testing.assert_array_equal(left["buffer"][key], right["buffer"][key])
    assert left["buffer"]["rng"] == right["buffer"]["rng"]
    assert left["buffer"]["pos"] == right["buffer"]["pos"]
    assert left["buffer"]["full"] == right["buffer"]["full"]
    assert set(left["buffer"]["truncated_next_obs"]) == set(
        right["buffer"]["truncated_next_obs"]
    )
    for group in ("policy", "target"):
        for name in left["agent"][group]:
            torch.testing.assert_close(
                left["agent"][group][name],
                right["agent"][group][name],
                rtol=0,
                atol=0,
            )
    assert left["trainer"]["agent_steps"] == right["trainer"]["agent_steps"]
    assert left["trainer"]["updates"] == right["trainer"]["updates"]
    assert left["trainer"]["next_eval_frame"] == right["trainer"]["next_eval_frame"]
    assert left["evaluator"]["rng"] == right["evaluator"]["rng"]
    assert left["trainer"]["env"]["chain"][-1]["ale_state"].equals(
        right["trainer"]["env"]["chain"][-1]["ale_state"]
    )


def test_interrupted_after_atomic_save_resumes_latest_exactly(tmp_path, monkeypatch):
    full_root = tmp_path / "full"
    real_save = runner.atomic_save_checkpoint
    saved_steps = []

    def record_save(path, payload):
        saved_steps.append(payload["step"])
        real_save(path, payload)

    monkeypatch.setattr(runner, "atomic_save_checkpoint", record_save)
    full = runner.run_experiment(_runner_config(full_root, "run", total_agent_steps=256))
    assert full["status"] == "complete"
    assert saved_steps == list(range(16, 257, 16))

    interrupted_root = tmp_path / "interrupted"
    cfg = _runner_config(interrupted_root, "run", total_agent_steps=256)

    def interrupt_after_save(path, payload):
        real_save(path, payload)
        if payload["step"] == 128:
            raise KeyboardInterrupt("controlled interruption after an atomic save")

    monkeypatch.setattr(runner, "atomic_save_checkpoint", interrupt_after_save)
    with pytest.raises(KeyboardInterrupt):
        runner.run_experiment(cfg)
    monkeypatch.setattr(runner, "atomic_save_checkpoint", real_save)

    run_dir = interrupted_root / "run"
    assert not (run_dir / "result.json").exists()
    assert (run_dir / "failure.json").is_file()
    checkpoint = load_checkpoint(run_dir / "checkpoint.pt")
    assert checkpoint["step"] == 128

    # Rows written after the checkpoint must not survive resume.
    with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"tag": "FAKE", "value": 1.0, "step": 129}) + "\n")
    evaluations = json.loads((run_dir / "evaluations.json").read_text())
    evaluations.append(
        {
            "at_frame": 999,
            "scores": [0],
            "mean": 0,
            "std": 0,
            "random_score": -20.7,
            "human_score": 9.3,
            "normalized": 0,
        }
    )
    (run_dir / "evaluations.json").write_text(json.dumps(evaluations))

    # Simulate a fresh process whose PyTorch defaults differ from training.
    with monkeypatch.context() as patch:
        patch.setattr(torch.backends.cudnn, "deterministic", False)
        patch.setattr(torch.backends.cudnn, "benchmark", True)
        torch.set_num_threads(2)
        try:
            resumed = runner.run_experiment(None, resume_from=run_dir)
            assert torch.backends.cudnn.deterministic
            assert not torch.backends.cudnn.benchmark
            assert torch.get_num_threads() == 1
        finally:
            torch.set_num_threads(1)
    assert resumed["status"] == "complete"
    assert resumed["resumed_from_step"] == 128
    assert all(row["tag"] != "FAKE" for row in _non_sps(run_dir))
    assert all(item["at_frame"] != 999 for item in resumed["evaluations"])
    assert (run_dir / "failure.previous.json").is_file()
    _assert_equivalent(full_root / "run", run_dir)


def test_lost_later_checkpoint_rolls_back_to_previous_boundary(tmp_path, monkeypatch):
    full_root = tmp_path / "full"
    runner.run_experiment(
        _runner_config(full_root, "run", total_agent_steps=96, every_frames=128)
    )

    interrupted_root = tmp_path / "interrupted"
    cfg = _runner_config(
        interrupted_root, "run", total_agent_steps=96, every_frames=128
    )
    real_save = runner.atomic_save_checkpoint

    def fail_second_save(path, payload):
        if payload["step"] == 32:
            raise RuntimeError("simulated disk full before atomic replace")
        real_save(path, payload)

    monkeypatch.setattr(runner, "atomic_save_checkpoint", fail_second_save)
    with pytest.raises(RuntimeError):
        runner.run_experiment(cfg)
    monkeypatch.setattr(runner, "atomic_save_checkpoint", real_save)

    run_dir = interrupted_root / "run"
    # The newer save never replaced checkpoint.pt: the resume point is step 16.
    assert load_checkpoint(run_dir / "checkpoint.pt")["step"] == 16
    assert not (run_dir / "result.json").exists()
    assert len(_non_sps(run_dir)) > load_checkpoint(run_dir / "checkpoint.pt")["metrics"]["lines"]

    resumed = runner.run_experiment(None, resume_from=run_dir)
    assert resumed["resumed_from_step"] == 16
    _assert_equivalent(full_root / "run", run_dir)


def test_cli_resume_from_copied_directory(tmp_path, monkeypatch):
    root = tmp_path / "origin"
    cfg = _runner_config(root, "run", total_agent_steps=32)
    real_save = runner.atomic_save_checkpoint

    def interrupt_after_save(path, payload):
        real_save(path, payload)
        if payload["step"] == 16:
            raise KeyboardInterrupt

    monkeypatch.setattr(runner, "atomic_save_checkpoint", interrupt_after_save)
    with pytest.raises(KeyboardInterrupt):
        runner.run_experiment(cfg)
    monkeypatch.setattr(runner, "atomic_save_checkpoint", real_save)

    original = root / "run"
    copied = tmp_path / "copied-run"
    shutil.copytree(original, copied)
    # This is the actual argparse path. In particular, the store_true smoke
    # default (False) must not be forwarded as a RunConfig override.
    assert runner.main(["--resume", str(copied)]) == 0
    result = json.loads((copied / "result.json").read_text())
    assert result["status"] == "complete"
    assert result["resumed_from_step"] == 16
    assert result["train"]["agent_steps"] == 32
    assert (copied / "failure.previous.json").is_file()
    copied_config = json.loads((copied / "config.json").read_text())
    copied_run = copied_config["run"]
    assert Path(copied_run["log_dir"]) / copied_run["run_name"] == copied
    initial_config = json.loads((copied / "config.initial.json").read_text())
    assert initial_config["run"]["run_name"] == "run"
    # The failed original is preserved for local retest rather than moved.
    assert (original / "failure.json").is_file()
    assert (original / "checkpoint.pt").is_file()


def test_extending_budget_rewrites_resolved_config(tmp_path, monkeypatch):
    root = tmp_path / "extended"
    cfg = _runner_config(root, "run", total_agent_steps=32)
    real_save = runner.atomic_save_checkpoint

    def interrupt_after_save(path, payload):
        real_save(path, payload)
        if payload["step"] == 16:
            raise KeyboardInterrupt

    monkeypatch.setattr(runner, "atomic_save_checkpoint", interrupt_after_save)
    with pytest.raises(KeyboardInterrupt):
        runner.run_experiment(cfg)
    monkeypatch.setattr(runner, "atomic_save_checkpoint", real_save)

    run_dir = root / "run"
    resumed = runner.run_experiment(
        None, resume_from=run_dir, resume_overrides={"total_agent_steps": 48}
    )
    assert resumed["train"]["agent_steps"] == 48
    config = json.loads((run_dir / "config.json").read_text())
    assert config["algo"]["total_agent_steps"] == 48
    initial = json.loads((run_dir / "config.initial.json").read_text())
    assert initial["algo"]["total_agent_steps"] == 32


def test_save_checkpoints_alone_keeps_legacy_agent_pt_only(tmp_path):
    cfg = _runner_config(
        tmp_path / "legacy",
        "run",
        total_agent_steps=16,
        checkpoint_every_steps=0,
        save_checkpoints=True,
    )
    runner.run_experiment(cfg)
    run_dir = tmp_path / "legacy" / "run"
    assert (run_dir / "agent.pt").is_file()
    assert not (run_dir / "checkpoint.pt").exists()
    state = torch.load(run_dir / "agent.pt", map_location="cpu", weights_only=False)
    assert {"policy", "target", "optimizer", "rng"} <= set(state)


def test_run_directory_lock_rejects_a_second_writer_and_can_be_reopened(tmp_path):
    from miae01_dqn.checkpoint import CheckpointError, exclusive_run_directory

    with exclusive_run_directory(tmp_path):
        with pytest.raises(CheckpointError, match="cannot lock training run"):
            with exclusive_run_directory(tmp_path):
                pytest.fail("a second writer acquired the same directory")

    with exclusive_run_directory(tmp_path):
        assert (tmp_path / ".training.lock").is_file()


def test_resume_attempt_does_not_read_a_checkpoint_while_another_writer_has_the_lock(tmp_path, monkeypatch):
    from miae01_dqn.checkpoint import exclusive_run_directory

    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.touch()

    def reject_unlocked_read(*args, **kwargs):
        pytest.fail("resume read the checkpoint before acquiring the run lock")

    monkeypatch.setattr(runner, "load_checkpoint", reject_unlocked_read)
    with exclusive_run_directory(tmp_path):
        with pytest.raises(CheckpointError, match="cannot lock training run"):
            runner.run_experiment(resume_from=checkpoint)


def test_resume_rejects_a_different_cuda_runtime(monkeypatch):
    from miae01_dqn import checkpoint

    base = checkpoint.runtime_versions()
    stored = {**base, "gpu": "GPU A", "cuda": "12.1", "cudnn": "90100"}
    monkeypatch.setattr(checkpoint, "runtime_versions", lambda device: {**stored, "gpu": "GPU B"})
    with pytest.raises(checkpoint.CheckpointError, match="GPU A -> GPU B"):
        checkpoint._check_versions(stored, "cuda")


def test_checkpoint_validation_rejects_corruption_and_legacy_weights(tmp_path):
    cfg = _runner_config(tmp_path / "validated", "run", total_agent_steps=16)
    runner.run_experiment(cfg)
    run_dir = tmp_path / "validated" / "run"

    corrupt = tmp_path / "corrupt.pt"
    corrupt.write_bytes((run_dir / "checkpoint.pt").read_bytes()[:-64])
    with pytest.raises(CheckpointError):
        load_checkpoint(corrupt)

    agent_state = torch.load(run_dir / "agent.pt", map_location="cpu", weights_only=False)
    legacy = tmp_path / "agent.pt"
    torch.save(agent_state, legacy)
    with pytest.raises(CheckpointError, match="legacy weights-only"):
        load_checkpoint(legacy)
