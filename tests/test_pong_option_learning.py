"""Check that the live selector receives no future or counterfactual outcomes."""
import numpy as np
import torch
import pytest
from miae01_dqn.pong_option_learning import OptionPolicy, OptionValues, option_space


def test_one_option_per_rally_and_reward_driven_reset():
    pytest.importorskip('indago_lite.pong_behaviour', reason='joint research test requires Mondayindago on PYTHONPATH')
    network = OptionValues(len(option_space()))
    # Always prefer the first legal non-base action (hold), for an observable test.
    with torch.no_grad():
        network.net[-1].bias[1] = 10
    actor = OptionPolicy(lambda obs: 1, network, seed=1)
    obs = np.full((4,84,84), 87, np.uint8)
    obs[-2,35,18] = 235
    obs[-1,35,20] = 235
    assert actor(obs) == 1
    assert actor.pending is None
    actor.observe(-1, 1)
    assert actor(obs) == 0
    first = actor.pending
    for _ in range(18):
        actor(obs)
    assert actor.pending is first
    assert actor(obs) == 1
    # A unilateral serving penalty does not become a winning-point label.
    assert actor.observe(0, -1) is None
    assert actor.pending is first
    sample = actor.observe(1, -1)
    assert sample[1:] == (1, -1.)
    assert actor.pending is None


def test_cost_matched_checkpoint_counts_prefix_and_continuation_frames(monkeypatch, tmp_path):
    pytest.importorskip('indago_lite.pong_behaviour')
    import miae01_dqn.pong_option_learning as learning
    class ToyArena:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def reset(self, seed, prefix):
            self.frames = 4*len(prefix)
            self.steps = 0
            self.score = (0,0)
            return np.zeros((4,84,84),np.uint8)
        def step(self, right, left):
            self.frames += 4
            self.steps += 1
            return np.zeros((4,84,84),np.uint8),0.,0.,self.steps==8,False,{}
    class Policy:
        def __call__(self, obs): return 0
    monkeypatch.setattr(learning,'PongArena',ToyArena)
    _, result=learning.train_selector(Policy(),Policy(),seed=9,decisions=32,opening_seed_start=91,
                                     checkpoint_steps=(32,),frame_targets={'random':500},out=tmp_path)
    assert result['decisions']>32
    checkpoint=result['frame_checkpoints']['random']
    assert 500<=checkpoint['frames']<=551
    assert result['frames']==checkpoint['frames']
    saved=torch.load(tmp_path/'selector-cost-random.pt',weights_only=True)
    assert saved['steps']==checkpoint['steps']
