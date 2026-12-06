"""Research validity checks: complete state restoration and matched-action controls."""
import numpy as np
import pytest

from miae01_dqn.pong_intervention import Macro, capture, restore
from miae01_dqn.pong_arena import PongArena


def test_alternating_control_preserves_counts_and_length():
    for duration in (4, 8, 16):
        for period in (1, 2):
            alternating = Macro('alternating', duration, period)
            blocked = Macro('blocked', duration, period)
            a = [alternating.action(i, 1) for i in range(duration)]
            b = [blocked.action(i, 1) for i in range(duration)]
            assert sorted(a) == sorted(b)
            assert alternating.action(duration, 1) == blocked.action(duration, 1) == 1


def test_rejects_out_of_space_interventions():
    with pytest.raises(ValueError):
        Macro('alternating', duration=10000)


def test_complete_state_and_rng_replay_after_diverging_actions():
    pytest.importorskip('pettingzoo', reason='real paired replay requires Linux/WSL')
    pytest.importorskip('multi_agent_ale_py', reason='Multi-Agent ALE backend required')
    class Policy:
        def __init__(self, seed):
            self.rng = np.random.default_rng(seed)

    right, left = Policy(19), Policy(41)
    with PongArena(max_frames=400) as arena:
        arena.reset(seed=99123)
        for _ in range(24):
            arena.step(1, 1)
        saved = capture(arena, right, left)

        def sequence():
            result = []
            for _ in range(40):
                obs, rr, lr, term, trunc, info = arena.step(int(right.rng.integers(6)), int(left.rng.integers(6)))
                result.append((obs.tobytes(), rr, lr, term, trunc, info))
            return result

        first = sequence()
        for _ in range(8):
            arena.step(2, 3)
        restore(arena, saved, right, left)
        second = sequence()
        assert first == second
