"""Issue #9 (X-01): independent, non-author verification of config and network.

Author: 2260032112 黄俊皓. I implemented neither ``config.py`` (Issue #1,
沈坤龙) nor ``network.py`` (Issue #2, 陈博文), so this file satisfies the
"written by a non-implementer" rule for X-01. No production code is changed by
this branch; findings go to ``docs/cross-tests-config-network.md``.

Why another file: the existing ``test_config_network_runner.py`` was written by
the network author and its own header says it is "not a substitute for
non-author review". It checks six defaults and one forward shape. Here the
defaults are checked field by field against the documentation table, the
override surface is exercised through its documented and undocumented paths,
and the network is checked for parameter counts across several action spaces
plus *where* the /255 normalisation happens.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import torch

from miae01_dqn.config import (
    AlgoSpec,
    EnvSpec,
    EvalSpec,
    OptimSpec,
    RunConfig,
    RunSpec,
)
from miae01_dqn.network import QNetwork

ROOT = Path(__file__).resolve().parents[1]
ARCHITECTURE = ROOT / "docs" / "architecture.md"

# Defaults are the paper's values; sources are named per field so a reviewer can
# check them against docs/architecture.md section 7 (EDT1 = Extended Data
# Table 1, "Methods" = the paper's Methods section).
PAPER_DEFAULTS = {
    # EnvSpec: Methods, "84 x 84 x 4 input, frameskip 1 with action repeat 4".
    "env.env_id": "ALE/Pong-v5",
    "env.frame_size": 84,
    "env.frame_stack": 4,
    "env.action_repeat": 4,
    "env.noop_max": 30,
    "env.frameskip": 1,
    "env.repeat_action_probability": 0.0,
    "env.episodic_life": True,
    "env.clip_reward": True,
    "env.grayscale": True,
    "env.max_and_skip": True,
    # OptimSpec: Methods (RMSProp) + EDT1.
    "optim.kind": "rmsprop",
    "optim.lr": 2.5e-4,
    "optim.momentum": 0.95,
    "optim.alpha": 0.95,
    "optim.eps": 0.01,
    "optim.td_error_clip": 1.0,
    "optim.grad_clip_norm": None,
    # AlgoSpec: EDT1, plus the two declared deviations.
    "algo.gamma": 0.99,
    "algo.batch_size": 32,
    "algo.replay_capacity": 200_000,  # deviation: paper 1e6
    "algo.replay_start_frames": 50_000,
    "algo.learn_every_steps": 4,
    "algo.target_update_every_updates": 10_000,
    "algo.eps_start": 1.0,
    "algo.eps_end": 0.1,
    "algo.eps_decay_frames": 1_000_000,
    "algo.total_agent_steps": 2_500_000,  # deviation: paper 50M frames
    "algo.action_repeat": 4,
    # EvalSpec: Methods (30 episodes, epsilon 0.05).
    "eval.every_frames": 1_000_000,
    "eval.episodes": 30,
    "eval.epsilon": 0.05,
    "eval.max_episode_frames": 18_000,
    # RunSpec: engineering defaults, not paper values.
    "run.seed": 1,
    "run.device": "cpu",
    "run.run_name": "",
    "run.save_checkpoints": False,
}

# Fixed part of the Nature DQN network, derived from the paper's layer list:
# conv 32@8x8/s4 (8*8*4*32 + 32) + conv 64@4x4/s2 (4*4*32*64 + 64)
# + conv 64@3x3/s1 (3*3*64*64 + 64) + FC 512 (64*7*7*512 + 512).
CONV_AND_FC_PARAMS = 8_192 + 32 + 32_768 + 64 + 36_864 + 64 + 1_606_144  # 1_684_128

# Section 7 spells the specs as class names; the tests use the lowercase keys
# that ``RunConfig.with_overrides`` accepts.
_SPEC_ALIASES = {
    "EnvSpec": "env",
    "OptimSpec": "optim",
    "AlgoSpec": "algo",
    "EvalSpec": "eval",
    "RunSpec": "run",
}


def _documented_default_fields(doc: str) -> set[str]:
    """Field names listed in the defaults table of ``docs/architecture.md``."""
    names: set[str] = set()
    for line in doc.splitlines():
        if not line.startswith("| `"):
            continue
        cell = line.split("|")[1]
        spec = None
        for token in cell.split("/"):
            token = token.strip().strip("`").strip()
            if not token:
                continue
            if "." in token:
                spec_class, _, field_name = token.partition(".")
                alias = _SPEC_ALIASES.get(spec_class)
                if alias is None:
                    continue
                spec = alias
                names.add(f"{alias}.{field_name}")
            elif spec is not None:
                names.add(f"{spec}.{token}")
    return names


def _flatten(cfg: RunConfig) -> dict[str, object]:
    flat: dict[str, object] = {}
    for spec_name in ("env", "optim", "algo", "eval", "run"):
        spec = getattr(cfg, spec_name)
        for f in dataclasses.fields(spec):
            flat[f"{spec_name}.{f.name}"] = getattr(spec, f.name)
    return flat


def test_defaults_match_documented_paper_values():
    """Issue #9 item 1: every default field equals the documented value."""
    cfg = RunConfig()
    actual = _flatten(cfg)
    for key, expected in PAPER_DEFAULTS.items():
        assert actual[key] == expected, f"{key}: expected {expected!r}, got {actual[key]!r}"

    # Documented derived quantities must agree with the frame/step convention.
    assert cfg.env.obs_shape == (4, 84, 84)
    assert cfg.algo.total_frames == 10_000_000
    assert cfg.algo.replay_start_steps == 12_500  # 50,000 frames / action repeat 4
    assert cfg.run.log_dir == Path("runs") and cfg.run.run_dir == Path("runs")


def test_architecture_doc_lists_every_documented_default_field():
    """No section-7 row may escape the value assertions above.

    Section 7 tables the paper values; three fields are documented elsewhere on
    purpose (``AlgoSpec.action_repeat`` in section 3, ``EvalSpec.every_frames``
    in section 8 as a declared assumption, ``EvalSpec.max_episode_frames`` via
    the five-minute cap in ``deviations.md`` D12), so completeness against the
    table is checked in the doc -> tests direction, not the reverse.
    """
    doc = ARCHITECTURE.read_text(encoding="utf-8")
    documented = _documented_default_fields(doc)
    assert len(documented) >= 18, f"suspiciously few parsed rows: {sorted(documented)}"

    unpinned = documented - set(PAPER_DEFAULTS)
    assert not unpinned, f"section 7 lists fields these tests do not pin: {sorted(unpinned)}"

    # The three off-table defaults are still documented, just not in section 7.
    assert "EvalSpec.every_frames" in doc  # section 8: declared assumption
    assert "action_repeat" in doc  # section 3: frame/step conventions


def test_override_forms_are_equivalent_and_errors_are_loud():
    """Issue #9 item 2: both spellings work; typos and ambiguity fail loudly."""
    cfg = RunConfig()
    assert cfg.with_overrides(gamma=0.9) == cfg.with_overrides(**{"algo.gamma": 0.9})
    assert cfg.with_overrides(**{"optim.lr": 1e-4}).optim.lr == 1e-4

    for bad in ({"bogus": 1}, {"algo.bogus": 1}, {"nosuch.gamma": 0.9}):
        with pytest.raises(ValueError):
            cfg.with_overrides(**bad)

    # ``action_repeat`` exists in both EnvSpec and AlgoSpec: a bare override must
    # be rejected as ambiguous instead of silently picking one.
    with pytest.raises(ValueError, match="ambiguous"):
        cfg.with_overrides(action_repeat=2)

    # The cross-field invariant is an assert (AssertionError), not a ValueError.
    with pytest.raises(AssertionError):
        cfg.with_overrides(**{"env.action_repeat": 2})
    with pytest.raises(AssertionError):
        cfg.with_overrides(**{"algo.action_repeat": 2})


def test_override_type_coercion_and_immutability():
    """CLI strings are coerced; specs stay frozen and overrides are pure."""
    cfg = RunConfig()
    coerced = cfg.with_overrides(
        batch_size="64",
        **{"optim.lr": "1e-3", "run.save_checkpoints": "true", "optim.grad_clip_norm": "null"},
    )
    assert coerced.algo.batch_size == 64 and isinstance(coerced.algo.batch_size, int)
    assert coerced.optim.lr == pytest.approx(1e-3)
    assert coerced.run.save_checkpoints is True
    assert coerced.optim.grad_clip_norm is None
    assert cfg.with_overrides(**{"run.save_checkpoints": "0"}).run.save_checkpoints is False

    # Truncating a float or treating bools as ints is refused.
    for bad in ({"batch_size": 1.5}, {"batch_size": True}, {"seed": 2.5}):
        with pytest.raises(ValueError):
            cfg.with_overrides(**bad)

    # Frozen dataclasses: no in-place mutation, and the original is untouched.
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.algo.gamma = 0.5  # type: ignore[misc]
    changed = cfg.with_overrides(gamma=0.5)
    assert changed.algo.gamma == 0.5
    assert cfg.algo.gamma == 0.99 and changed is not cfg


def test_network_shapes_and_parameter_count():
    """Issue #9 items 3 and 5: (2, 4, 84, 84) -> (2, n) and ~1.7M parameters."""
    torch.manual_seed(0)
    x = torch.zeros(2, 4, 84, 84, dtype=torch.uint8)
    for n_actions in (2, 4, 6, 18):
        net = QNetwork((4, 84, 84), n_actions)
        out = net(x)
        assert out.shape == (2, n_actions), (n_actions, out.shape)
        expected = CONV_AND_FC_PARAMS + 513 * n_actions
        assert sum(p.numel() for p in net.parameters()) == expected, n_actions

    standard = QNetwork((4, 84, 84), 6)
    params = sum(p.numel() for p in standard.parameters())
    assert params == 1_687_206
    assert abs(params - 1_700_000) / 1_700_000 <= 0.05


def test_network_normalises_once_and_backpropagates():
    """Issue #9 item 4: /255 happens inside forward exactly once."""
    torch.manual_seed(7)
    net = QNetwork((4, 84, 84), 6)
    x = torch.randint(0, 256, (2, 4, 84, 84), dtype=torch.uint8)

    # uint8 and the equivalent float tensor must agree exactly: no dtype drift.
    torch.testing.assert_close(net(x), net(x.float()), rtol=0, atol=0)

    # If the caller also scales (i.e. the division moved out of forward), the
    # inputs would be normalised twice and the outputs would differ.
    double_scaled = net(x.float() / 255.0)
    assert (net(x) - double_scaled).abs().max().item() > 1e-3

    # The gradient path stays differentiable through the uint8 cast.
    net(x).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    assert next(net.parameters()).device.type == "cpu"
