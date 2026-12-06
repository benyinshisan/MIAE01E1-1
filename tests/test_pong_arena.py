"""Arena-specific tests for the dual-player Pong challenger interface.

Run from the repository root with the isolated PettingZoo dependencies:
``PYTHONPATH=.:/home/benyinshisan/miae01-readiness/pong-challenger-deps``.
The tests use the real ALE backend, the real frozen target when present, and
the real rendered scoreboard.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from miae01_dqn.pong_arena import (
    EXPECTED_ACTION_MAPPING,
    FRAME_SIZE,
    FRAME_STACK,
    TARGET_SHA256,
    PongArena,
    ball_tracker,
    build_search_manifest,
    load_pong_policy,
    make_manifest_case,
    observation_sha256,
    process_block,
    read_scoreboard,
    verify_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def require_real_backend_for_simulator_tests(request):
    if request.node.originalname == "test_process_block_is_last_two_max_then_area_resize_then_gray":
        return
    reason = "install requirements-pong-challenger.txt on Linux/WSL for the arena backend"
    pytest.importorskip("pettingzoo", reason=reason)
    pytest.importorskip("multi_agent_ale_py", reason=reason)
    pytest.importorskip("pygame", reason=reason)


DEFAULT_TARGET = (
    REPO_ROOT.parent
    / "MIAE01E1-1-local-training"
    / "runs"
    / "pong-budget-5m-seed1"
    / "agent.pt"
)


def _target_path() -> Path:
    configured = os.environ.get("MIAE01_TARGET_AGENT")
    path = Path(configured) if configured else DEFAULT_TARGET
    if not path.is_file():
        pytest.skip(f"frozen target is not available at {path}")
    return path


def test_backend_action_mapping_and_one_parallel_step_is_one_frame() -> None:
    with PongArena(max_frames=100) as arena:
        observation = arena.reset(seed=12345)
        assert arena.action_mapping == EXPECTED_ACTION_MAPPING
        assert observation.shape == (FRAME_STACK, FRAME_SIZE, FRAME_SIZE)
        assert observation.dtype == np.uint8
        for frame in observation[1:]:
            assert np.array_equal(frame, observation[0])

        start_frames = arena.frames
        start_emulator = arena.emulator_frames
        observation, right, left, terminated, truncated, info = arena.step(0, 0)
        assert (right, left) == (0.0, 0.0)
        assert not terminated and not truncated
        assert info["frames"] == start_frames + 4
        assert arena.emulator_frames - start_emulator == 4
        assert info["score"] == (0, 0)
        assert info["event"] is None

        # Chronological stack: the newest observation keeps the three
        # previous processed frames in order.
        old = observation
        new, *_ = arena.step(0, 0)
        assert np.array_equal(new[0], old[1])
        assert np.array_equal(new[1], old[2])
        assert np.array_equal(new[2], old[3])


def test_frame_cap_stops_the_repeat_and_truncates() -> None:
    with PongArena(max_frames=3) as arena:
        arena.reset(seed=1)
        _, _, _, terminated, truncated, info = arena.step(0, 0)
        assert not terminated and truncated
        assert info["frames"] == arena.frames == 3
        # A capped episode is finished; it must not advance or reward further.
        _, right, left, terminated_again, truncated_again, info_again = arena.step(1, 1)
        assert terminated_again and truncated_again
        assert (right, left) == (0.0, 0.0)
        assert info_again["frames"] == 3

    with pytest.raises(ValueError):
        PongArena(max_frames=0)
    with pytest.raises(TypeError):
        PongArena(max_frames=True)


def test_process_block_is_last_two_max_then_area_resize_then_gray() -> None:
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 256, (210, 160, 3), dtype=np.uint8) for _ in range(4)]
    expected_raw = np.maximum(frames[-2], frames[-1])
    expected = cv2.cvtColor(
        cv2.resize(expected_raw, (FRAME_SIZE, FRAME_SIZE), interpolation=cv2.INTER_AREA),
        cv2.COLOR_RGB2GRAY,
    )
    actual = process_block(frames)
    assert actual.dtype == np.uint8
    assert np.array_equal(actual, expected)
    # Only the last two actual frames participate in the max.
    assert np.array_equal(actual, process_block(frames[-2:]))
    # A one-frame block (e.g. termination before four repeats) uses that frame.
    assert np.array_equal(
        process_block([frames[0]]),
        cv2.cvtColor(
            cv2.resize(frames[0], (FRAME_SIZE, FRAME_SIZE), interpolation=cv2.INTER_AREA),
            cv2.COLOR_RGB2GRAY,
        ),
    )


def test_prefix_replay_is_deterministic_and_must_stay_0_0() -> None:
    prefix = [[0, 0], [1, 0], [2, 0], [0, 0], [3, 0]]
    with PongArena(max_frames=500) as first, PongArena(max_frames=500) as second:
        obs_first = first.reset(seed=777, prefix=prefix)
        obs_second = second.reset(seed=777, prefix=prefix)
        assert first.score == second.score == (0, 0)
        assert observation_sha256(obs_first) == observation_sha256(obs_second)

        decisions = [[1, 0], [2, 3], [0, 1], [4, 5]] * 5
        for right, left in decisions:
            out_first = first.step(right, left)
            out_second = second.step(right, left)
            assert observation_sha256(out_first[0]) == observation_sha256(out_second[0])
            assert out_first[1:5] == out_second[1:5]
            assert out_first[5]["score"] == out_second[5]["score"]
            assert out_first[5]["event"] == out_second[5]["event"]
            assert out_first[5]["events"] == out_second[5]["events"]

    with PongArena(max_frames=500) as arena:
        with pytest.raises(ValueError, match="nonzero scoreboard"):
            arena.reset(seed=12345, prefix=[[0, 0]] * 40)
        with pytest.raises(ValueError, match="right action"):
            arena.reset(seed=12345, prefix=[[6, 0]])
        with pytest.raises(ValueError, match=r"\[right, left\]"):
            arena.reset(seed=12345, prefix=[[0, 0, 0]])


def test_normal_points_and_serve_penalties_are_classified_from_raw_scoring() -> None:
    with PongArena(max_frames=2000) as arena:
        arena.reset(seed=12345)
        first_point = None
        for _ in range(120):
            before = arena.score
            _, rr, rl, terminated, truncated, info = arena.step(0, 0)
            if info["event"] == "normal_point":
                first_point = info
                assert (rr, rl) == (1.0, -1.0)
                assert info["score"] == (before[0] + 1, before[1])
                assert arena.ram[14] == info["score"][0]
                assert arena.ram[13] == info["score"][1]
                break
            assert not (terminated or truncated)
        assert first_point is not None, "Pong did not produce its natural first point"

        settled_score = arena.score
        penalty = None
        for _ in range(120):
            before = arena.score
            _, rr, rl, terminated, truncated, info = arena.step(0, 0)
            if info["event"] == "serve_penalty":
                penalty = info
                # One side loses one point; the other is untouched and the
                # scoreboard does not move.
                assert (rr, rl) in ((-1.0, 0.0), (0.0, -1.0))
                assert info["score"] == before == settled_score
                break
            assert not (terminated or truncated)
        assert penalty is not None, "serve timeout was not observed"

    with PongArena(max_frames=1000) as arena:
        arena.reset(seed=12345)
        point = None
        for _ in range(40):
            before = arena.score
            _, rr, rl, _, _, info = arena.step(1, 0)
            if info["event"] == "normal_point":
                point = info
                assert (rr, rl) == (1.0, -1.0)
                assert info["score"] == (before[0] + 1, before[1])
                break
        assert point is not None


def test_rendered_scoreboard_matches_ram_for_both_players() -> None:
    # Right player scores through 21, crossing 0-9 and both tens digits.
    with PongArena(max_frames=20000) as arena:
        arena.reset(seed=12345)
        assert arena.score == arena.read_scoreboard() == (0, 0)
        verified: set[tuple[int, int]] = set()
        for _ in range(900):
            _, rr, rl, terminated, truncated, info = arena.step(1, 0)
            if info["event"] == "normal_point":
                assert (rr, rl) == (1.0, -1.0)
            board = arena.read_scoreboard()
            assert info["score"] == arena.score
            assert arena.ram[14] == arena.score[0]
            assert arena.ram[13] == arena.score[1]
            if board == arena.score:
                verified.add(board)
            if terminated or truncated:
                break
        # The render lags the final scoring transition, so 21 itself may not
        # have been visible; every earlier value must agree.
        assert set(range(21)) <= {score[0] for score in verified if score[1] == 0}

    # Left player scores via the primitive tracker against a passive right.
    with PongArena(max_frames=6000) as arena:
        arena.reset(seed=42)
        verified = set()
        for _ in range(1200):
            _, rr, rl, terminated, truncated, info = arena.step(0, ball_tracker(arena))
            if info["event"] == "normal_point":
                assert (rr, rl) == (-1.0, 1.0)
            if arena.read_scoreboard() == arena.score:
                verified.add(arena.score)
            if terminated or truncated:
                break
        assert set(range(21)) <= {score[1] for score in verified if score[0] == 0}


def test_frozen_target_loads_with_expected_hash_and_replays_deterministically() -> None:
    path = _target_path()
    policy = load_pong_policy(path, TARGET_SHA256, epsilon=0.05, seed=13)
    replay = load_pong_policy(path, TARGET_SHA256, epsilon=0.05, seed=13)
    assert policy.sha256 == TARGET_SHA256
    with PongArena(max_frames=500) as arena:
        observation = arena.reset(seed=9)
        values = policy.q_values(observation)
        assert values.shape == (6,)
        assert np.isfinite(values).all()
        other = replay.q_values(observation)
        assert np.array_equal(values, other)

        for _ in range(20):
            action = policy(observation)
            action_replay = replay(observation)
            assert action == action_replay
            assert 0 <= action < 6
            observation, *_ = arena.step(action, 0)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_pong_policy(path, "0" * 64)


@pytest.mark.parametrize("opponent", ["random", "tracker"])
def test_real_target_completes_games_with_finite_q_values(opponent: str) -> None:
    path = _target_path()
    policy = load_pong_policy(
        path, TARGET_SHA256, epsilon=0.05 if opponent == "random" else 0.0, seed=21
    )
    random_left = np.random.default_rng(22)
    with PongArena(max_frames=6000) as arena:
        observation = arena.reset(seed=12345 if opponent == "random" else 42)
        done = False
        decisions = 0
        events: list[str | None] = []
        while not done:
            values = policy.q_values(observation)
            assert values.shape == (6,)
            assert np.isfinite(values).all()
            right = policy(observation)
            left = int(random_left.integers(6)) if opponent == "random" else ball_tracker(arena)
            before = arena.score
            observation, rr, rl, terminated, truncated, info = arena.step(right, left)
            decisions += 1
            assert info["score"] == arena.score
            assert info["frames"] == arena.frames
            assert info["event"] in (None, "normal_point", "serve_penalty", "ambiguous")
            if info["event"] == "normal_point":
                assert abs(rr) == abs(rl) == 1.0
                assert rr == -rl
                assert info["score"] != before
                # The scoreboard counts goals: the conceding player's raw
                # reward is -1 but its displayed score never decrements.
                expected = (
                    before[0] + 1 if rr > 0 else before[0],
                    before[1] + 1 if rl > 0 else before[1],
                )
                assert info["score"] == expected
            elif info["event"] == "serve_penalty":
                assert (rr, rl) in ((-1.0, 0.0), (0.0, -1.0))
                assert info["score"] == before
            done = terminated or truncated
            events.append(info["event"])
            assert decisions < 2000
        assert done
        assert arena.frames <= 6000
        assert arena.score == (int(arena.ram[14]), int(arena.ram[13]))
        assert len(events) == decisions


def test_search_manifest_roundtrip_and_replay_verification(tmp_path: Path) -> None:
    with PongArena(max_frames=500) as arena:
        cases = [
            make_manifest_case(
                arena,
                case_id="dev-001",
                split="development",
                seed=7,
                prefix=[[0, 0], [1, 0]],
                failure=False,
            ),
            make_manifest_case(
                arena,
                case_id="search-001",
                split="search",
                seed=8,
                prefix=[[2, 3]],
                failure=True,
            ),
        ]
        manifest = build_search_manifest(TARGET_SHA256, cases)
        assert manifest["schema_version"] == 1
        assert manifest["target_sha256"] == TARGET_SHA256
        assert [case["id"] for case in manifest["cases"]] == ["dev-001", "search-001"]

        path = tmp_path / "manifest.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        loaded = json.loads(path.read_text(encoding="utf-8"))
        assert verify_manifest(loaded, arena) == ["dev-001", "search-001"]

        tampered = copy.deepcopy(loaded)
        tampered["cases"][0]["obs_sha256"] = "0" * 64
        with pytest.raises(ValueError, match="replay mismatch"):
            verify_manifest(tampered, arena)

        with pytest.raises(ValueError, match="split"):
            build_search_manifest(
                TARGET_SHA256,
                [{**cases[0], "id": "final-001", "split": "final"}],
            )
        with pytest.raises(ValueError, match="unique"):
            build_search_manifest(TARGET_SHA256, [cases[0], cases[0]])
