"""Focused tests for paired challenger training and frozen-target evaluation.

The fake arena deliberately rewards the *left* player differently from the
right and can end by termination or truncation.  That makes a paddle swap or a
"truncation counted as a win" bug fail visibly.
"""

from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import miae01_dqn.pong_challenger as pc
from miae01_dqn.pong_challenger import (
    ChallengerConfig,
    ChallengerError,
    ManifestError,
    generate_normal_holdout,
    load_holdout_cases,
    load_manifest,
    neutral_prefix,
    stack_sha256,
    verify_holdout_cases,
    verify_manifest_integrity,
)


# --------------------------------------------------------------------------
# fake arena
# --------------------------------------------------------------------------
class FakeArena:
    """Deterministic 0:0-capable arena with asymmetric rewards.

    Score deltas are ``(right_delta, left_delta)``.  Termination and
    truncation are independent so a timeout can carry a nonzero score.
    """

    def __init__(
        self,
        max_frames: int = pc.DEFAULT_MAX_FRAMES,
        *,
        terminal_at: int | None = None,
        outcome: tuple[int, int] | None = None,
        point_plan: dict[int, tuple[int, int, str]] | None = None,
        score_on_pair: dict[tuple[int, int], tuple[int, int, str]] | None = None,
        left_reward: float = 10.0,
        right_reward: float = 1.0,
    ) -> None:
        self.max_frames = int(max_frames)
        self.terminal_at = terminal_at
        self.outcome = outcome
        self.point_plan = dict(point_plan or {})
        self.score_on_pair = dict(score_on_pair or {})
        self.left_reward = float(left_reward)
        self.right_reward = float(right_reward)
        self.calls: list[tuple[int, int]] = []
        self.frames = 0
        self.score = (0, 0)
        self.terminated = False
        self.truncated = False
        self.event = None
        self.seed = 0
        self._sig = 0

    def _obs(self) -> np.ndarray:
        seed = (
            self.seed * 1_000_003
            + self.frames * 7919
            + self.score[0] * 104_729
            + self.score[1] * 1_299_709
            + self._sig
        ) % (2**32)
        rng = np.random.default_rng(seed)
        return rng.integers(0, 256, size=pc.OBS_SHAPE, dtype=np.uint8)

    def reset(self, seed: int, prefix=()) -> np.ndarray:
        self.seed = int(seed)
        self.frames = 0
        self.score = (0, 0)
        self.terminated = False
        self.truncated = False
        self.event = None
        self.calls = []
        self._sig = int(seed)
        for right, left in prefix:
            self._advance(int(right), int(left))
        return self._obs()

    def _advance(self, right: int, left: int) -> None:
        if self.terminated or self.truncated:
            raise AssertionError("step after episode end")
        self.frames += 1
        self.calls.append((right, left))
        self._sig = (self._sig * 1_000_003 + right * 31 + left) % (2**32)
        self.event = None
        if (right, left) in self.score_on_pair:
            dr, dl, event = self.score_on_pair[(right, left)]
            self.score = (self.score[0] + dr, self.score[1] + dl)
            self.event = event
        if self.frames in self.point_plan:
            dr, dl, event = self.point_plan[self.frames]
            self.score = (self.score[0] + dr, self.score[1] + dl)
            self.event = event
        if self.terminal_at is not None and self.frames >= self.terminal_at:
            if self.outcome is not None:
                self.score = tuple(self.outcome)
            if self.event is None:
                self.event = "normal_point"
            self.terminated = True
        elif self.frames >= self.max_frames:
            self.truncated = True

    def step(self, right: int, left: int):
        self._advance(int(right), int(left))
        info = {"event": self.event, "score": self.score, "frames": self.frames}
        return (
            self._obs(),
            self.right_reward,
            self.left_reward,
            self.terminated,
            self.truncated,
            info,
        )

    def close(self) -> None:
        pass


class FakeFactory:
    def __init__(self, **arena_kwargs):
        self.arena_kwargs = arena_kwargs
        self.instances: list[FakeArena] = []

    def __call__(self, *, max_frames: int) -> FakeArena:
        frames = self.arena_kwargs.get("max_frames", max_frames)
        kwargs = {k: v for k, v in self.arena_kwargs.items() if k != "max_frames"}
        arena = FakeArena(max_frames=frames, **kwargs)
        self.instances.append(arena)
        return arena


class ConstantPolicy:
    def __init__(self, action: int, *, seed: int = 0) -> None:
        self.action = int(action)
        self.rng = np.random.default_rng(seed)
        self.calls = 0

    def __call__(self, obs) -> int:
        self.calls += 1
        return self.action

    def reseed(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _case(
    case_id: str,
    seed: int,
    *,
    prefix=(),
    split: str = "development",
    failure: bool = False,
    arena_kwargs=None,
) -> dict:
    arena = FakeArena(**(arena_kwargs or {}))
    digest = stack_sha256(arena.reset(seed, prefix))
    return {
        "id": case_id,
        "split": split,
        "seed": seed,
        "prefix": [[int(r), int(l)] for r, l in prefix],
        "failure": bool(failure),
        "obs_sha256": digest,
    }


def _write_manifest(path: Path, *, target_sha: str, cases: list[dict]) -> Path:
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "target_sha256": target_sha,
                "cases": cases,
            }
        ),
        encoding="utf-8",
    )
    return path


def _target_file(path: Path, payload: bytes = b"target") -> tuple[Path, str]:
    path.write_bytes(payload)
    return path, pc.file_sha256(path)


def _training_config(**overrides) -> ChallengerConfig:
    values = dict(
        seed=3,
        total_decisions=5,
        replay_capacity=16,
        replay_start_frames=8,
        eps_decay_frames=20,
        batch_size=2,
        learn_every_steps=1,
        target_update_every_updates=2,
        target_epsilon=0.05,
        max_episode_frames=20,
        checkpoint_every_episodes=1,
        device="cpu",
    )
    values.update(overrides)
    return ChallengerConfig(**values)


def _checkpoint(path: Path):
    return torch.load(path, map_location="cpu", weights_only=False)


# --------------------------------------------------------------------------
# manifest: SHA and prefix integrity, aliasing
# --------------------------------------------------------------------------
def test_manifest_integrity_sha_prefix_and_obs(tmp_path):
    target, sha = _target_file(tmp_path / "target.pt")
    case = _case("dev-1", 5)
    manifest_path = _write_manifest(tmp_path / "manifest.json", target_sha=sha, cases=[case])
    manifest = load_manifest(manifest_path)
    report = verify_manifest_integrity(
        manifest, target_path=target, arena_factory=FakeFactory()
    )
    assert report["cases"][0]["id"] == "dev-1"

    # Wrong target bytes.
    target.write_bytes(b"not the target")
    with pytest.raises(ManifestError, match="target artifact SHA"):
        verify_manifest_integrity(
            manifest, target_path=target, arena_factory=FakeFactory()
        )

    # A prefix that changes the scoreboard must fail 0:0 integrity.
    target, sha = _target_file(tmp_path / "target2.pt")
    scoring_kwargs = {"score_on_pair": {(5, 5): (0, 1, "normal_point")}}
    scoring_case = _case(
        "dev-score", 7, prefix=[(5, 5)], arena_kwargs=scoring_kwargs
    )
    scoring_manifest = load_manifest(
        _write_manifest(
            tmp_path / "manifest-score.json", target_sha=sha, cases=[scoring_case]
        )
    )
    with pytest.raises(ManifestError, match="prefix\\[0\\] leaves scoreboard"):
        verify_manifest_integrity(
            scoring_manifest,
            target_path=target,
            arena_factory=FakeFactory(**scoring_kwargs),
        )

    # A changed observation digest must fail.
    bad_case = dict(_case("dev-1", 5), obs_sha256="f" * 64)
    bad_manifest = load_manifest(
        _write_manifest(
            tmp_path / "manifest-bad.json", target_sha=sha, cases=[bad_case]
        )
    )
    with pytest.raises(ManifestError, match="observation SHA-256 mismatch"):
        verify_manifest_integrity(
            bad_manifest, target_path=target, arena_factory=FakeFactory()
        )


def test_holdout_alias_detection_and_prefix_generator(tmp_path):
    target, sha = _target_file(tmp_path / "target.pt")
    case = _case("hold-1", 11, split="holdout")
    holdings = tmp_path / "holdout.json"
    holdings.write_text(json.dumps([case]), encoding="utf-8")
    loaded = load_holdout_cases(holdings)
    verified = verify_holdout_cases(loaded, arena_factory=FakeFactory())
    assert verified.unique_start_observations == 1
    assert verified.cases[0].obs_sha256 == case["obs_sha256"]

    # Two identical seeds/prefixes alias the same starting image.
    alias = dict(case)
    alias["id"] = "hold-2"
    alias_path = tmp_path / "alias.json"
    alias_path.write_text(json.dumps([case, alias]), encoding="utf-8")
    with pytest.raises(ManifestError, match="share the same starting observation"):
        verify_holdout_cases(load_holdout_cases(alias_path), arena_factory=FakeFactory())

    generated = generate_normal_holdout(
        [1, 2, 3, 4], arena_factory=FakeFactory(), prefix_length=12
    )
    assert generated.unique_start_observations == 4
    assert len({case.obs_sha256 for case in generated.cases}) == 4
    assert all(len(case.prefix) == 12 for case in generated.cases)
    assert len({case.prefix for case in generated.cases}) == 4
    prior_hash = generated.cases[0].obs_sha256
    replacement = generate_normal_holdout(
        [1], arena_factory=FakeFactory(), prefix_length=12,
        excluded_observations={prior_hash},
    )
    assert replacement.unique_start_observations == 1
    assert replacement.cases[0].seed == 1
    assert replacement.cases[0].obs_sha256 != prior_hash
    assert replacement.candidates_tried == 2
    first = neutral_prefix(9, length=12)
    assert first == neutral_prefix(9, length=12)
    assert all(0 <= action < pc.N_ACTIONS for pair in first for action in pair)


# --------------------------------------------------------------------------
# shared policy loader
# --------------------------------------------------------------------------
def test_load_pong_policy_delegates_to_arena(monkeypatch):
    module = types.ModuleType("miae01_dqn.pong_arena")
    calls = {}

    class ArenaPolicy:
        def __init__(self, seed):
            self.rng = np.random.default_rng(seed)

        def __call__(self, obs):
            return 0

    def arena_loader(path, expected_sha, device="cpu", epsilon=0.0, seed=0):
        calls.update(
            path=str(path),
            expected_sha=expected_sha,
            device=device,
            epsilon=epsilon,
            seed=seed,
        )
        return ArenaPolicy(seed)

    module.load_pong_policy = arena_loader
    monkeypatch.setitem(sys.modules, "miae01_dqn.pong_arena", module)

    policy = pc.load_pong_policy(
        "artifact.pt", "a" * 64, device="cpu", epsilon=0.2, seed=7
    )
    assert calls == {
        "path": "artifact.pt",
        "expected_sha": "a" * 64,
        "device": "cpu",
        "epsilon": 0.2,
        "seed": 7,
    }
    assert isinstance(policy.rng, np.random.Generator)


# --------------------------------------------------------------------------
# training orientation, buffers, statuses, artifacts
# --------------------------------------------------------------------------
def test_training_uses_left_challenger_and_checkpoints_replay(tmp_path):
    target, sha = _target_file(tmp_path / "target.pt")
    arena_kwargs = {"terminal_at": 5, "outcome": (0, 1)}
    cases = [
        _case("dev-1", 21, arena_kwargs=arena_kwargs),
        _case("dev-fail", 22, failure=True, arena_kwargs=arena_kwargs),
    ]
    manifest = load_manifest(
        _write_manifest(tmp_path / "manifest.json", target_sha=sha, cases=cases)
    )
    factory = FakeFactory(**arena_kwargs)
    policies = []

    def target_factory():
        policy = ConstantPolicy(5, seed=3)
        policies.append(policy)
        return policy

    result = pc.train_paired(
        manifest=manifest,
        config=_training_config(),
        checkpoint_dir=tmp_path / "run",
        arena_factory=factory,
        target_policy_factory=target_factory,
    )

    for arm in (result.uniform, result.guided):
        assert arm.decisions == 5
        assert len(arm.records) == 1
        record = arm.records[0]
        # Left is the challenger: left 1 > right 0 and terminated => win.
        assert record.status == "win"
        assert record.won is True
        assert record.score == (0, 1)
        assert record.ordinary_points == 1
        assert arm.agent_path.is_file()
        assert arm.checkpoint_path.is_file()

        checkpoint = _checkpoint(arm.checkpoint_path)
        buffer = checkpoint["buffer"]
        assert checkpoint["decisions"] == 5
        np.testing.assert_array_equal(
            np.asarray(buffer["rewards"])[:5], np.full(5, 10.0, np.float32)
        )
        # The logged arena calls are (target_right, challenger_left).
        arena = factory.instances[0 if arm.arm == "uniform" else 1]
        assert len(arena.calls) == 5
        assert all(right == 5 for right, _left in arena.calls)
        np.testing.assert_array_equal(
            np.asarray(buffer["actions"])[:5],
            np.asarray([left for _right, left in arena.calls], np.int64),
        )

    # Final agent artifacts are the shared loader's expected shape.
    artifact = _checkpoint(result.uniform.agent_path)
    assert {"policy", "target", "optimizer", "rng"}.issubset(artifact)
    assert artifact["policy"]["q_head.2.bias"].shape == (pc.N_ACTIONS,)


# --------------------------------------------------------------------------
# evaluation orientation: swap and timeout cannot win
# --------------------------------------------------------------------------
def _eval_case(seed=31, prefix=(), arena_kwargs=None):
    data = _case("hold-1", seed, prefix=prefix, split="holdout", arena_kwargs=arena_kwargs)
    return pc.ManifestCase(
        id=data["id"],
        split=data["split"],
        seed=data["seed"],
        prefix=tuple(tuple(pair) for pair in data["prefix"]),
        failure=False,
        obs_sha256=data["obs_sha256"],
    )


def test_evaluation_target_right_challenger_left_and_timeout():
    challenger = ConstantPolicy(2, seed=1)
    target = ConstantPolicy(5, seed=2)
    case = _eval_case()

    factory = FakeFactory(terminal_at=4, outcome=(0, 1))
    summary = pc.evaluate_cases(
        [case],
        challenger_policy=challenger,
        target_policy=target,
        arena_factory=factory,
        per_episode_rng=False,
    )
    record = summary.records[0]
    assert record.status == "win"
    assert record.won is True
    assert record.score == (0, 1)
    assert all(call == (5, 2) for call in factory.instances[0].calls)
    assert summary.win_rate == 1.0
    assert summary.mean_margin == 1.0
    assert record.as_dict()["challenger_score"] == 1
    assert record.as_dict()["target_score"] == 0
    assert record.as_dict()["challenger_side"] == "left"

    # Nonzero score but truncation: explicit timeout, never a win.
    timeout_factory = FakeFactory(
        max_frames=3, point_plan={1: (0, 1, "normal_point")}
    )
    timeout = pc.evaluate_cases(
        [case],
        challenger_policy=ConstantPolicy(2),
        target_policy=ConstantPolicy(5),
        arena_factory=timeout_factory,
        per_episode_rng=False,
    )
    timeout_record = timeout.records[0]
    assert timeout_record.score == (0, 1)
    assert timeout_record.terminated is False
    assert timeout_record.truncated is True
    assert timeout_record.status == "timeout"
    assert timeout_record.won is False
    assert timeout.win_rate == 0.0
    assert timeout.ordinary_points == 1
    assert timeout.serve_penalties == 0

    # Opposite score with termination is a loss.
    loss = pc.evaluate_cases(
        [case],
        challenger_policy=ConstantPolicy(2),
        target_policy=ConstantPolicy(5),
        arena_factory=FakeFactory(terminal_at=4, outcome=(1, 0)),
        per_episode_rng=False,
    )
    assert loss.records[0].status == "loss"
    assert loss.wins == 0


def test_evaluation_report_identifies_trial_and_opening_set(tmp_path, monkeypatch):
    module = types.ModuleType("miae01_dqn.pong_arena")
    target_path = tmp_path / "target.pt"
    target_path.write_bytes(b"target")
    target_sha = pc.file_sha256(target_path)
    challenger_path = tmp_path / "challenger.pt"
    challenger_path.write_bytes(b"challenger")

    def loader(path, expected_sha, device="cpu", epsilon=0.0, seed=0):
        action = 5 if Path(path) == target_path else 2
        return ConstantPolicy(action, seed=seed)

    module.load_pong_policy = loader
    monkeypatch.setitem(sys.modules, "miae01_dqn.pong_arena", module)

    case = _case("hold-1", 41, split="holdout")
    manifest = load_manifest(
        _write_manifest(tmp_path / "manifest.json", target_sha=target_sha, cases=[case])
    )
    normal = generate_normal_holdout([101, 102], arena_factory=FakeFactory())
    report = pc.evaluate_holdout_manifest(
        manifest=manifest,
        challenger_path=challenger_path,
        target_path=target_path,
        normal_cases_seq=normal.cases,
        arena_factory=FakeFactory(terminal_at=20, outcome=(0, 1)),
        metadata={"trial_id": "seed3-uniform", "arm": "uniform", "training_seed": 3},
    )
    payload = report.as_dict()
    assert payload["condition"]["trial_id"] == "seed3-uniform"
    assert payload["condition"]["arm"] == "uniform"
    assert payload["condition"]["challenger_sha256"] == pc.file_sha256(challenger_path)
    assert payload["condition"]["target_sha256"] == target_sha
    assert payload["condition"]["challenger_side"] == "left"
    assert payload["condition"]["target_side"] == "right"
    assert payload["holdout"]["unique_start_observations"] == 1
    assert payload["normal"]["unique_start_observations"] == 2
    assert payload["normal"]["games"] == 2
    for record in payload["normal"]["records"]:
        assert record["seed"] in (101, 102)
        assert record["prefix"]
        assert len(record["start_obs_sha256"]) == 64


# --------------------------------------------------------------------------
# exact episode-boundary resume
# --------------------------------------------------------------------------
def test_exact_resume_after_completed_episode_boundary(tmp_path):
    target, sha = _target_file(tmp_path / "target.pt")
    arena_kwargs = {"terminal_at": 5, "outcome": (0, 1)}
    cases = [
        _case("dev-1", 51, arena_kwargs=arena_kwargs),
        _case("dev-fail", 52, failure=True, arena_kwargs=arena_kwargs),
    ]
    manifest = load_manifest(
        _write_manifest(tmp_path / "manifest.json", target_sha=sha, cases=cases)
    )
    config = _training_config(total_decisions=10)

    def factory():
        return FakeFactory(**arena_kwargs)

    def target_factory():
        return ConstantPolicy(5, seed=config.seed)

    full = pc.train_paired(
        manifest=manifest,
        config=config,
        checkpoint_dir=tmp_path / "full",
        arena_factory=factory(),
        target_policy_factory=target_factory,
    )
    assert full.uniform.decisions == 10
    assert len(full.uniform.records) == 2

    partial = pc.train_paired(
        manifest=manifest,
        config=config,
        checkpoint_dir=tmp_path / "partial",
        arena_factory=factory(),
        target_policy_factory=target_factory,
        stop_at_decisions=5,  # boundary-safe interruption
    )
    assert partial.uniform.decisions == 5
    resumed = pc.train_paired(
        manifest=manifest,
        config=config,
        checkpoint_dir=tmp_path / "partial",
        arena_factory=factory(),
        target_policy_factory=target_factory,
        resume=True,
    )

    for name in ("uniform", "guided"):
        expected = getattr(full, name)
        actual = getattr(resumed, name)
        assert actual.decisions == expected.decisions == 10
        assert [record.as_dict() for record in actual.records] == [
            record.as_dict() for record in expected.records
        ]
        left = _checkpoint(expected.checkpoint_path)
        right = _checkpoint(actual.checkpoint_path)
        assert left["decisions"] == right["decisions"]
        assert left["updates"] == right["updates"]
        assert left["sampler"] == right["sampler"]
        assert left["next_case_id"] == right["next_case_id"]
        for key in ("obs", "actions", "rewards", "dones"):
            np.testing.assert_array_equal(left["buffer"][key], right["buffer"][key])
        assert left["buffer"]["pos"] == right["buffer"]["pos"]
        for key, value in left["agent"]["policy"].items():
            assert torch.equal(value, right["agent"]["policy"][key])
        for key, value in left["agent"]["optimizer"]["state"].items():
            for field_name, field_value in value.items():
                if torch.is_tensor(field_value):
                    assert torch.equal(field_value, right["agent"]["optimizer"]["state"][key][field_name])


def test_resume_rejects_tampered_checkpoint_and_missing_files(tmp_path):
    target, sha = _target_file(tmp_path / "target.pt")
    case = _case("dev-1", 61)
    manifest = load_manifest(
        _write_manifest(tmp_path / "manifest.json", target_sha=sha, cases=[case])
    )
    config = _training_config()

    def target_factory():
        return ConstantPolicy(5, seed=config.seed)

    def factory():
        return FakeFactory(terminal_at=5, outcome=(0, 1))

    pc.train_paired(
        manifest=manifest,
        config=config,
        checkpoint_dir=tmp_path / "run",
        arena_factory=factory(),
        target_policy_factory=target_factory,
        stop_at_decisions=0,
    )
    checkpoint = tmp_path / "run" / "guided.checkpoint.pt"
    payload = _checkpoint(checkpoint)
    payload["config_sha256"] = "0" * 64
    torch.save(payload, checkpoint)
    with pytest.raises(ChallengerError, match="config does not match"):
        pc.train_paired(
            manifest=manifest,
            config=config,
            checkpoint_dir=tmp_path / "run",
            arena_factory=factory(),
            target_policy_factory=target_factory,
            resume=True,
        )

    (tmp_path / "run" / "uniform.checkpoint.pt").unlink()
    with pytest.raises(ChallengerError, match="checkpoint does not exist"):
        pc.train_paired(
            manifest=manifest,
            config=config,
            checkpoint_dir=tmp_path / "run",
            arena_factory=factory(),
            target_policy_factory=target_factory,
            resume=True,
        )


# --------------------------------------------------------------------------
# RGB ball tracker
# --------------------------------------------------------------------------
def _pong_rgb(ball_xy, paddle_y=70):
    frame = np.zeros((210, 160, 3), np.uint8)
    x, y = ball_xy
    frame[max(0, y - 2) : y + 2, max(0, x - 2) : x + 2] = 255
    frame[paddle_y - 8 : paddle_y + 8, 16:20] = 255
    return frame


def test_ball_tracker_chases_toward_left_paddle():
    arena = SimpleNamespace(rgb=_pong_rgb((50, 40)))
    assert pc.ball_tracker(arena) == pc.ACTION_UP
    arena.rgb = _pong_rgb((50, 100))
    assert pc.ball_tracker(arena) == pc.ACTION_DOWN
    arena.rgb = _pong_rgb((50, 70))
    assert pc.ball_tracker(arena) == pc.ACTION_NOOP
    # Moving away on the right half: stay put.
    arena.rgb = _pong_rgb((120, 70))
    pc.ball_tracker(arena)
    arena.rgb = _pong_rgb((130, 40))
    assert pc.ball_tracker(arena) == pc.ACTION_NOOP
    assert pc.ball_tracker(SimpleNamespace(rgb=None)) == pc.ACTION_NOOP


def test_hard_cap_equalizes_partial_final_episode_and_updates(tmp_path):
    target, sha = _target_file(tmp_path / "target.pt")
    arena_kwargs = {"terminal_at": 5, "outcome": (0, 1)}
    cases = [
        _case("dev-1", 71, arena_kwargs=arena_kwargs),
        _case("dev-fail", 72, failure=True, arena_kwargs=arena_kwargs),
    ]
    manifest = load_manifest(
        _write_manifest(tmp_path / "manifest.json", target_sha=sha, cases=cases)
    )
    config = _training_config(total_decisions=7)

    result = pc.train_paired(
        manifest=manifest,
        config=config,
        checkpoint_dir=tmp_path / "run",
        arena_factory=FakeFactory(**arena_kwargs),
        target_policy_factory=lambda: ConstantPolicy(5, seed=config.seed),
    )

    # Hard cap, not a natural finish: both arms get exactly 7 decisions and the
    # same schedule-derived update count, while the last episode is truncated.
    assert result.uniform.decisions == result.guided.decisions == 7
    assert result.uniform.updates == result.guided.updates
    for arm in (result.uniform, result.guided):
        assert len(arm.records) == 2
        first, last = arm.records
        assert first.decisions == 5 and first.status == "win"
        assert last.decisions == 2
        assert last.capped is True
        assert last.truncated is True
        assert last.terminated is False
        assert last.status == "capped"
        assert last.won is False
        checkpoint = _checkpoint(arm.checkpoint_path)
        buffer = checkpoint["buffer"]
        assert checkpoint["decisions"] == 7
        dones = np.asarray(buffer["dones"])
        assert np.count_nonzero(dones) == 1  # the first episode's true terminal
        assert not dones[5] and not dones[6]  # capped episode is nonterminal
        # Nonterminal bootstrap data survives for the final transition.
        assert len(buffer["truncated_next_obs"]) == 1


def test_target_sync_cadence_spans_episodes_and_resumes_exactly(tmp_path):
    target, sha = _target_file(tmp_path / "target.pt")
    arena_kwargs = {"terminal_at": 6, "outcome": (0, 1)}
    cases = [
        _case("dev-1", 81, arena_kwargs=arena_kwargs),
        _case("dev-fail", 82, failure=True, arena_kwargs=arena_kwargs),
    ]
    manifest = load_manifest(
        _write_manifest(tmp_path / "manifest.json", target_sha=sha, cases=cases)
    )
    config = _training_config(
        total_decisions=12, target_update_every_updates=3
    )

    def run(directory, **kwargs):
        return pc.train_paired(
            manifest=manifest,
            config=config,
            checkpoint_dir=directory,
            arena_factory=FakeFactory(**arena_kwargs),
            target_policy_factory=lambda: ConstantPolicy(5, seed=config.seed),
            **kwargs,
        )

    full = run(tmp_path / "full")
    # Learning starts at decision 2, so two 6-decision episodes yield 11
    # updates; the cumulative cadence fires at updates 3, 6 and 9, i.e. once in
    # episode 1 and twice in episode 2.
    assert full.uniform.updates == full.guided.updates == 11
    assert full.uniform.target_syncs == full.guided.target_syncs == 3
    assert [record.target_syncs for record in full.uniform.records] == [1, 2]

    partial = run(tmp_path / "partial", stop_at_decisions=6)
    assert partial.uniform.target_syncs == 1
    resumed = run(tmp_path / "partial", resume=True)
    assert resumed.uniform.target_syncs == 3
    assert [record.as_dict() for record in resumed.uniform.records] == [
        record.as_dict() for record in full.uniform.records
    ]
    for name in ("uniform", "guided"):
        expected = _checkpoint(getattr(full, name).checkpoint_path)
        actual = _checkpoint(getattr(resumed, name).checkpoint_path)
        assert expected["target_syncs"] == actual["target_syncs"] == 3
        for key, value in expected["agent"]["target"].items():
            assert torch.equal(
                value, actual["agent"]["target"][key]
            ), f"{name} target parameter {key} diverged after resume"


def test_stack_sha256_uses_arena_canonical_helper(monkeypatch):
    module = types.ModuleType("miae01_dqn.pong_arena")
    module.observation_sha256 = lambda stack: "b" * 64
    monkeypatch.setitem(sys.modules, "miae01_dqn.pong_arena", module)
    assert pc.stack_sha256(np.zeros(pc.OBS_SHAPE, np.uint8)) == "b" * 64

    module.observation_sha256 = lambda stack: "not-a-hash"
    # A malformed helper falls back rather than poisoning every manifest hash.
    assert pc.stack_sha256(np.zeros(pc.OBS_SHAPE, np.uint8)) == hashlib.sha256(
        np.zeros(pc.OBS_SHAPE, np.uint8).tobytes()
    ).hexdigest()
