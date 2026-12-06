"""Learn a bounded rally option selector above the frozen pixel challenger.

This is contextual action-value regression, not a replacement Nature DQN.
Each option is executed once per rally and credited with the next ordinary
point. Final games use only observed pixels, past rewards and the learned
selector; they never clone states or query a counterfactual.
Author: 陈博文 2260031814.
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .pong_arena import PongArena
from .pong_challenger import _derive_seed, neutral_prefix
from .pong_intervention import Macro, outgoing_trigger, visible_geometry


class OptionValues(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(7, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, count))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad():
            self.net[-1].bias[0] = .25

    def forward(self, x):
        return self.net(x)


def option_space():
    from indago_lite.pong_behaviour import candidates
    return [{'kind': 'base', 'duration': 8, 'period': 1, 'direction': 2}] + candidates()


class OptionPolicy:
    def __init__(self, base, network, *, seed, epsilon=0.):
        self.base = base
        self.network = network
        self.options = option_space()
        self.rng = np.random.default_rng(seed)
        self.epsilon = epsilon
        self.reset()

    def reset(self):
        self.seen_point = False
        self.pending = None
        self.index = 0

    def __call__(self, obs):
        base_action = self.base(obs)
        if self.seen_point and self.pending is None and outgoing_trigger(obs):
            context = visible_geometry(obs)
            if self.rng.random() < self.epsilon:
                choice = int(self.rng.integers(len(self.options)))
            else:
                with torch.no_grad():
                    choice = int(self.network(torch.tensor(context)).argmax())
            self.pending = (context, choice)
            self.index = 0
        if self.pending is None:
            return base_action
        action = Macro(**self.options[self.pending[1]]).action(self.index, base_action)
        self.index += 1
        return action

    def observe(self, right_reward, left_reward):
        if left_reward != 0:
            self.seen_point = True
        # Opposite nonzero rewards identify a normal point using public game
        # reward streams; no RAM or future trajectory is an actor feature.
        if right_reward*left_reward < 0:
            sample = self.pending
            self.pending = None
            if sample is not None:
                return sample[0], sample[1], float(np.sign(left_reward))
        return None


def replay_samples(rows):
    space = option_space()
    samples = []
    for row in rows:
        if not row['eligible']:
            continue
        samples.append((row['context'], 0, 1. if row['base']['next_point']=='left' else -1.))
        samples.append((row['context'], space.index(row['macro']), 1. if row['intervention']['next_point']=='left' else -1.))
    return samples


def train_selector(target, base, *, seed, decisions, opening_seed_start, auxiliary=(), checkpoint_steps=(),
                   frame_targets=None, excluded_observations=(), out=None):
    """Same update rule across arms; actual frames/updates/censoring are returned."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    options = option_space()
    network = OptionValues(len(options))
    optimizer = torch.optim.Adam(network.parameters(), lr=.001)
    rng = np.random.default_rng(_derive_seed(seed, 'option-replay'))
    actor = OptionPolicy(base, network, seed=_derive_seed(seed, 'option-actor'), epsilon=.3)
    memory = [(np.asarray(x, dtype=np.float32), int(a), float(r)) for x,a,r in auxiliary]
    auxiliary_size = len(memory)
    steps = frames = updates = episode = unresolved = 0
    history = []
    frame_targets = dict(frame_targets or {})
    frame_checkpoints = {}
    excluded = set(excluded_observations)
    rejected_openings = []
    def unfinished():
        return steps < decisions or len(frame_checkpoints) < len(frame_targets)
    with PongArena() as arena:
        while unfinished():
            game_seed = opening_seed_start+episode
            target.rng = np.random.default_rng(_derive_seed(game_seed, 'target'))
            base.rng = np.random.default_rng(_derive_seed(game_seed, 'challenger'))
            obs = arena.reset(game_seed, neutral_prefix(game_seed))
            frames += arena.frames
            import hashlib
            if hashlib.sha256(obs.tobytes()).hexdigest() in excluded:
                rejected_openings.append(game_seed)
                episode += 1
                continue
            actor.reset()
            before_frames = arena.frames
            while unfinished():
                actor.epsilon = .3-.25*min(steps/250000, 1.)
                left = actor(obs)
                obs, rr, lr, terminated, truncated, info = arena.step(target(obs), left)
                frames += arena.frames-before_frames
                before_frames = arena.frames
                steps += 1
                sample = actor.observe(rr, lr)
                if sample is not None:
                    memory.append(sample)
                    if len(memory) > 20000:
                        memory.pop(0)
                if steps >= 1024 and steps % 64 == 0 and memory:
                    batch = [memory[i] for i in rng.integers(len(memory), size=64)]
                    x = torch.tensor(np.stack([b[0] for b in batch]))
                    actions = torch.tensor([b[1] for b in batch])
                    y = torch.tensor([b[2] for b in batch])
                    prediction = network(x).gather(1, actions[:, None]).squeeze(1)
                    loss = nn.functional.smooth_l1_loss(prediction, y)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    updates += 1
                if out is not None and steps in checkpoint_steps:
                    path = Path(out)/f'selector-{steps}.pt'
                    torch.save({'network': network.state_dict(), 'options': options, 'steps': steps}, path)
                    history.append({'steps': steps, 'frames': frames, 'updates': updates, 'samples': len(memory)})
                for label, frame_budget in frame_targets.items():
                    if steps >= decisions and frames >= frame_budget and label not in frame_checkpoints:
                        if out is not None:
                            torch.save({'network':network.state_dict(), 'options':options, 'steps':steps},
                                       Path(out)/f'selector-cost-{label}.pt')
                        frame_checkpoints[label] = {'steps':steps, 'frames':frames, 'target_frames':frame_budget,
                                                    'overshoot_frames':frames-frame_budget, 'updates':updates}
                if terminated or truncated:
                    break
            unresolved += int(actor.pending is not None)
            episode += 1
            if episode % 10 == 0:
                history.append({'steps': steps, 'frames': frames, 'updates': updates, 'samples': len(memory),
                                'episode': episode, 'last_score_right_left': list(arena.score)})
    assert all(torch.isfinite(p).all() for p in network.parameters())
    return network, {'decisions': steps, 'frames': frames, 'updates': updates, 'episodes': episode,
                     'auxiliary_rows': auxiliary_size, 'unresolved_options': unresolved, 'history': history,
                     'frame_checkpoints':frame_checkpoints, 'rejected_opening_seeds':rejected_openings}
