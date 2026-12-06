"""Paired legal-action interventions with complete Pong/RNG restoration.

This research adapter leaves the training arena and archived evaluation unchanged.
Author: 陈博文 2260031814.
"""
from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json

import numpy as np

from .pong_arena import PongArena


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def visible_geometry(stack):
    """Return pixel-only ball/paddle geometry; absent ball is explicitly masked."""
    result = []
    for frame in np.asarray(stack)[-2:]:
        crop = frame[14:77]
        y, x = np.nonzero(crop > 190)
        present = bool(len(x))
        left = np.maximum(crop[:, 9].astype(float) - 87, 0)
        right = np.maximum(crop[:, 74].astype(float) - 87, 0)
        rows = np.arange(63)
        result.append([float(x.mean()/84) if present else 0.,
                       float(y.mean()/63) if present else 0.,
                       float((left*rows).sum()/max(1., left.sum())/63),
                       float((right*rows).sum()/max(1., right.sum())/63), float(present)])
    previous, current = result
    velocity = [current[i]-previous[i] if current[4] and previous[4] else 0. for i in (0, 1)]
    return np.asarray(current + velocity, dtype=np.float32)


def outgoing_trigger(stack):
    x, _, _, _, present, vx, _ = visible_geometry(stack)
    return bool(present and 0.14 <= x <= 0.45 and vx > 0)


@dataclass
class Snapshot:
    ale: np.ndarray
    frame: int
    agents: list
    terminations: dict
    backend_rng: dict
    stack: list
    rgb: np.ndarray
    ram: np.ndarray
    frames: int
    done: bool
    policy_rngs: list

    def fingerprint(self):
        h = hashlib.sha256()
        for array in (self.ale, *self.stack, self.rgb, self.ram):
            value = np.ascontiguousarray(array)
            h.update(str((value.dtype.str, value.shape)).encode())
            h.update(value.tobytes())
        h.update(json.dumps({'frame': self.frame, 'frames': self.frames, 'agents': self.agents,
                             'terminations': self.terminations, 'backend_rng': self.backend_rng,
                             'done': self.done, 'policy_rngs': self.policy_rngs}, sort_keys=True).encode())
        return h.hexdigest()


def capture(arena, *policies):
    backend = arena._env.unwrapped
    return Snapshot(np.asarray(backend.clone_full_state()).copy(), backend.frame,
                    list(backend.agents), deepcopy(backend.terminations),
                    deepcopy(backend.np_random.bit_generator.state),
                    [x.copy() for x in arena._stack], arena.rgb.copy(), arena.ram,
                    arena.frames, arena._done,
                    [deepcopy(policy.rng.bit_generator.state) for policy in policies])


def restore(arena, snapshot, *policies):
    if len(policies) != len(snapshot.policy_rngs):
        raise ValueError('All policy RNG states must be restored')
    backend = arena._env.unwrapped
    backend.restore_full_state(snapshot.ale.copy())
    backend.frame = snapshot.frame
    backend.agents = list(snapshot.agents)
    backend.terminations = deepcopy(snapshot.terminations)
    backend.np_random.bit_generator.state = deepcopy(snapshot.backend_rng)
    arena._stack = deque([x.copy() for x in snapshot.stack], maxlen=4)
    arena._rgb, arena._ram = snapshot.rgb.copy(), snapshot.ram.copy()
    arena._frames, arena._done = snapshot.frames, snapshot.done
    for policy, state in zip(policies, snapshot.policy_rngs, strict=True):
        policy.rng.bit_generator.state = deepcopy(state)
    # Multi-Agent ALE 0.1.12 restores its emulator but refreshes getRAM/getScreen
    # caches only on the next act(). Restore our own observation caches here;
    # do not advance an extra frame to refresh ALE's cache. Exact future replay
    # and the complete serialized emulator state are verified independently.
    if capture(arena, *policies).fingerprint() != snapshot.fingerprint():
        raise RuntimeError('Full restoration fingerprint mismatch')
    return arena._stack_array()


@dataclass(frozen=True)
class Macro:
    """A bounded directional sequence; alternating and blocked share action counts."""
    kind: str
    duration: int = 8
    period: int = 1
    direction: int = 2

    def __post_init__(self):
        if self.kind not in ('base', 'hold', 'constant', 'alternating', 'blocked'):
            raise ValueError('Unknown macro')
        if self.duration not in (4, 8, 16) or self.period not in (1, 2, 4) or self.direction not in (2, 3):
            raise ValueError('Illegal macro parameters')

    def action(self, index, base_action):
        if index >= self.duration or self.kind == 'base':
            return base_action
        if self.kind == 'hold':
            return 0
        if self.kind == 'constant':
            return self.direction
        phase = index // self.period if self.kind == 'alternating' else int(index >= self.duration//2)
        return self.direction if phase % 2 == 0 else 5-self.direction


def branch_rollout(arena, snapshot, target, challenger, macro, *, horizon=600, trace=False):
    obs = restore(arena, snapshot, target, challenger)
    initial = arena.score
    rows = []
    penalties = [0, 0]
    status = 'horizon'
    point = None
    for index in range(horizon):
        right = target(obs)
        base_left = challenger(obs)
        left = macro.action(index, base_left)
        if trace:
            rows.append({'step': index, 'frame': arena.frames, 'right_action': right,
                         'left_action': left, 'base_left_action': base_left,
                         'geometry': visible_geometry(obs).tolist(),
                         'q': target.q_values(obs).tolist()})
        obs, rr, lr, terminated, truncated, info = arena.step(right, left)
        if rr < 0 and lr == 0:
            penalties[0] += int(-rr)
        if lr < 0 and rr == 0:
            penalties[1] += int(-lr)
        if arena.score != initial:
            point = 'left' if arena.score[1] > initial[1] else 'right'
            status = 'normal_point'
            break
        if terminated or truncated:
            status = 'terminated' if terminated else 'truncated'
            break
    return {'status': status, 'next_point': point, 'frames': arena.frames-snapshot.frames,
            'score': list(arena.score), 'penalties_right_left': penalties, 'trace': rows,
            'end_obs_sha256': hashlib.sha256(obs.tobytes()).hexdigest()}
