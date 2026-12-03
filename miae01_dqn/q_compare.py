"""Issue #44: deterministic same-state Pong Q comparison for up vs down.

The experiment is deliberately narrow.  It loads one frozen checkpoint, replays
identical opening states from a fixed seed and action prefix, and changes only
the first action of a branch (up or down).  Both branches then continue with the
same greedy policy until the next score, concession, or a frozen timeout.

The sampling rules live in a JSON protocol that is written before the run.  The
runner verifies the checkpoint SHA-256, replays every fork observation, and
writes raw records, Q traces, plots, and a scope-limited verdict.

Usage:
    PYTHONPATH=. python -m miae01_dqn.q_compare \
        --protocol docs/evidence/issue-44/protocol.json \
        --output docs/evidence/issue-44
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import torch

from miae01_dqn.agent import Agent
from miae01_dqn.buffer import ReplayBuffer
from miae01_dqn.config import AlgoSpec, EnvSpec, OptimSpec
from miae01_dqn.envs import EnvFactory
from miae01_dqn.network import QNetwork

RIGHT_PADDLE_RGB = (92, 186, 92)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def obs_sha256(obs: np.ndarray) -> str:
    array = np.ascontiguousarray(obs)
    return hashlib.sha256(array.tobytes()).hexdigest()


def _components(rgb: np.ndarray, color: Sequence[int]) -> list[tuple[int, int, int, int, int]]:
    mask = np.all(rgb == np.asarray(color, dtype=np.uint8), axis=2).astype("uint8")
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    return [
        (int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3]), int(stats[i, 4]))
        for i in range(1, count)
    ]


def ball_position(rgb: np.ndarray, sampling: Mapping[str, Any]) -> tuple[int, int] | None:
    """Return the unique small white ball component, or ``None`` if ambiguous."""
    field_x = sampling["field_x"]
    field_y = sampling["field_y"]
    area = int(sampling["ball_area"])
    width = int(sampling["ball_width"])
    height = int(sampling["ball_height"])
    matches = [
        (x, y)
        for x, y, w, h, a in _components(rgb, sampling["ball_rgb"])
        if field_x[0] <= x <= field_x[1]
        and field_y[0] <= y <= field_y[1]
        and a == area
        and w == width
        and h == height
    ]
    return matches[0] if len(matches) == 1 else None


def right_paddle_top(rgb: np.ndarray) -> int | None:
    """Top row of the agent's right paddle, ignoring the centre net."""
    matches = [
        (y, w, h, a)
        for x, y, w, h, a in _components(rgb, RIGHT_PADDLE_RGB)
        if x >= 138 and w == 4
    ]
    if not matches:
        return None
    y, _, _, _ = max(matches, key=lambda item: item[3])
    return int(y)


def verify_action_semantics(factory: EnvFactory, protocol: Mapping[str, Any]) -> dict[str, int]:
    """Confirm that the frozen ALE action ids really raise/lower the right paddle."""
    sampling = protocol["sampling"]
    pair = protocol["fork"]["action_pair"]
    probe_seed = int(protocol["fork"]["semantics_probe_seed"])

    def probe(action: int) -> int:
        env = factory.make_eval(probe_seed)
        try:
            env.reset()
            for _ in range(int(protocol["fork"]["semantics_probe_noops"])):
                env.step(0)
            for _ in range(int(protocol["fork"]["semantics_probe_actions"])):
                env.step(action)
            top = right_paddle_top(env.unwrapped.ale.getScreenRGB())
            if top is None:
                raise RuntimeError("right paddle not found during action-semantics probe")
            return top
        finally:
            env.close()

    up_y = probe(int(pair["up"]))
    down_y = probe(int(pair["down"]))
    if not up_y < down_y:
        raise RuntimeError(
            f"frozen action ids do not raise/lower the paddle: "
            f"up={pair['up']} y={up_y}, down={pair['down']} y={down_y}"
        )
    return {"up": up_y, "down": down_y}


def load_agent(
    protocol: Mapping[str, Any],
    device: str,
    *,
    checkpoint_override: Path | None = None,
    config_override: Path | None = None,
) -> tuple[Agent, EnvFactory, dict[str, Any]]:
    checkpoint = protocol["checkpoint"]
    path = checkpoint_override or Path(checkpoint["path"])
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    actual = sha256_file(path)
    if actual != checkpoint["sha256"]:
        raise ValueError(
            f"checkpoint SHA-256 mismatch: protocol={checkpoint['sha256']} actual={actual}"
        )
    config_path = config_override or Path(checkpoint["config_path"])
    if sha256_file(config_path) != checkpoint["config_sha256"]:
        raise ValueError("run config SHA-256 does not match the frozen protocol")
    run_config = json.loads(config_path.read_text(encoding="utf-8"))
    if run_config["run"]["seed"] != checkpoint["run_seed"]:
        raise ValueError("checkpoint run seed does not match the frozen protocol")
    if run_config["algo"]["replay_capacity"] != checkpoint["replay_capacity"]:
        raise ValueError("checkpoint replay capacity does not match the frozen protocol")

    spec = EnvSpec(**run_config["env"])
    factory = EnvFactory(spec)
    n_actions = factory.n_actions()
    obs_shape = factory.obs_shape()
    if n_actions != 6 or obs_shape != (4, 84, 84):
        raise ValueError(f"unexpected Pong interface: n_actions={n_actions}, obs_shape={obs_shape}")

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    agent = Agent(
        QNetwork(obs_shape, n_actions),
        ReplayBuffer(32, obs_shape, seed=0),
        AlgoSpec(replay_capacity=32),
        OptimSpec(),
        device,
        seed=0,
    )
    state = torch.load(path, map_location=device, weights_only=True)
    agent.load_state_dict(state)
    agent.policy.eval()
    agent.target.eval()
    for parameter in agent.policy.parameters():
        parameter.requires_grad_(False)
    return agent, factory, run_config


def q_values(agent: Agent, obs: np.ndarray) -> list[float]:
    with torch.inference_mode():
        return [float(v) for v in agent.q_values(obs)]


def _sample(
    seed: int,
    decision_index: int,
    prefix: Sequence[int],
    ball_xy: tuple[int, int],
    paddle_y: int | None,
    q: Sequence[float],
    obs: np.ndarray,
) -> dict[str, Any]:
    return {
        "candidate_id": f"seed{seed}_t{decision_index}",
        "opening_seed": seed,
        "decision_index": decision_index,
        "prefix_actions": list(prefix),
        "fork_ball": {"x": int(ball_xy[0]), "y": int(ball_xy[1])},
        "fork_right_paddle_top": paddle_y,
        "fork_obs_sha256": obs_sha256(obs),
        "fork_q": [round(float(v), 6) for v in q],
    }


def scan_opening(
    agent: Agent,
    factory: EnvFactory,
    seed: int,
    protocol: Mapping[str, Any],
    seen_forks: set[str],
) -> tuple[list[dict[str, Any]], int, int, int, float, str | None]:
    """Scan one opening and freeze unique candidate forks.

    A seed-specific short random action prefix runs only while the cumulative
    reward is still zero.  The rest of the driver is greedy.  Candidate fork
    observations are deduplicated by full-observation SHA-256 across openings.
    """
    sampling = protocol["sampling"]
    threshold = float(sampling["fork_ball_x_threshold"])
    spacing = int(sampling["candidate_spacing_decisions"])
    max_candidates = int(sampling["max_candidates_per_opening"])
    max_decisions = int(sampling["max_scan_decisions"])
    prefix_length = int(sampling["random_prefix_actions"])

    env = factory.make_eval(seed)
    candidates: list[dict[str, Any]] = []
    actions: list[int] = []
    previous_ball_x: int | None = None
    last_candidate_t = -10**9
    episode_return = 0.0
    decisions = 0
    duplicate_skips = 0
    failure: str | None = None
    try:
        obs, _ = env.reset()
        n_actions = int(env.action_space.n)
        prefix_rng = random.Random(seed)
        prefix = [int(prefix_rng.randrange(n_actions)) for _ in range(prefix_length)]
        for action in prefix:
            if episode_return != 0 or decisions >= max_decisions:
                break
            actions.append(action)
            obs, reward, terminated, truncated, _ = env.step(action)
            decisions += 1
            episode_return += float(reward)
            if terminated or truncated:
                failure = "prefix_terminal"
                break
        if failure is None:
            previous_ball_x = None
            for t in range(decisions, max_decisions):
                rgb = env.unwrapped.ale.getScreenRGB()
                ball = ball_position(rgb, sampling)
                x = ball[0] if ball is not None else None
                q = q_values(agent, obs)
                if (
                    len(candidates) < max_candidates
                    and x is not None
                    and previous_ball_x is not None
                    and previous_ball_x < threshold <= x
                    and t - last_candidate_t >= spacing
                ):
                    sha = obs_sha256(obs)
                    if sha in seen_forks:
                        duplicate_skips += 1
                    else:
                        seen_forks.add(sha)
                        candidates.append(
                            _sample(
                                seed,
                                t,
                                actions.copy(),
                                (x, ball[1]),
                                right_paddle_top(rgb),
                                q,
                                obs,
                            )
                        )
                        last_candidate_t = t
                actions.append(int(np.argmax(q)))
                obs, reward, terminated, truncated, _ = env.step(actions[-1])
                episode_return += float(reward)
                decisions = t + 1
                previous_ball_x = x
                if terminated or truncated:
                    break
    finally:
        env.close()
    return candidates, decisions, len(candidates), duplicate_skips, episode_return, failure


def _prefix_replay(
    env: Any,
    prefix: Sequence[int],
) -> tuple[np.ndarray | None, list[float], str | None]:
    obs, _ = env.reset()
    rewards: list[float] = []
    for action in prefix:
        obs, reward, terminated, truncated, _ = env.step(int(action))
        if reward:
            rewards.append(float(reward))
        if terminated or truncated:
            return None, rewards, "prefix_terminal"
    return obs, rewards, None


def rollout(
    agent: Agent,
    factory: EnvFactory,
    sample: Mapping[str, Any],
    branch: str,
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    """Replay the common prefix, apply one branch action, then continue greedily."""
    first_action = int(protocol["fork"]["action_pair"][branch])
    timeout = int(protocol["fork"]["timeout_decisions"])
    trace_limit = int(protocol["fork"]["q_trace_steps"])

    env = factory.make_eval(int(sample["opening_seed"]))
    try:
        obs, prefix_rewards, prefix_failure = _prefix_replay(env, sample["prefix_actions"])
        if prefix_failure is not None or obs is None:
            return {
                "branch": branch,
                "first_action": first_action,
                "status": prefix_failure or "prefix_failed",
                "prefix_rewards": prefix_rewards,
                "steps": 0,
                "actions": [],
                "q_trace": [],
                "outcome": "prefix_failure",
                "score_step": None,
                "terminal": None,
                "fork_obs_sha256": None,
                "fork_q": None,
            }

        fork_sha = obs_sha256(obs)
        fork_q = q_values(agent, obs)
        q_trace: list[list[float]] = []
        actions: list[int] = []
        outcome = "timeout"
        score_step: int | None = None
        terminal: bool | None = None
        steps = 0
        while steps < timeout:
            q = fork_q if steps == 0 else q_values(agent, obs)
            if len(q_trace) < trace_limit:
                q_trace.append([round(float(v), 6) for v in q])
            action = first_action if steps == 0 else int(np.argmax(q))
            actions.append(action)
            obs, reward, terminated, truncated, _ = env.step(action)
            steps += 1
            terminal = bool(terminated or truncated)
            if reward:
                outcome = "win" if float(reward) > 0 else "loss"
                score_step = steps - 1
                break
            if terminal:
                outcome = "episode_end"
                break
        return {
            "branch": branch,
            "first_action": first_action,
            "status": "complete",
            "prefix_rewards": prefix_rewards,
            "steps": steps,
            "actions": actions,
            "q_trace": q_trace,
            "q_trace_steps": len(q_trace),
            "outcome": outcome,
            "score_step": score_step,
            "terminal": terminal,
            "fork_obs_sha256": fork_sha,
            "fork_q": [round(float(v), 6) for v in fork_q],
        }
    finally:
        env.close()


def _q_equal(left: Sequence[float], right: Sequence[float], tolerance: float) -> bool:
    return len(left) == len(right) and all(
        abs(float(a) - float(b)) <= tolerance for a, b in zip(left, right)
    )


def classify_pair(
    sample: Mapping[str, Any],
    up: Mapping[str, Any],
    down: Mapping[str, Any],
    protocol: Mapping[str, Any],
) -> dict[str, Any]:
    """Attach replay checks and the frozen pair status to one sample."""
    tolerance = float(protocol["statistics"]["q_tie_abs_tol"])
    pair = protocol["fork"]["action_pair"]
    up_action, down_action = int(pair["up"]), int(pair["down"])

    replay_ok = (
        up["status"] == "complete"
        and down["status"] == "complete"
        and up["fork_obs_sha256"] == sample["fork_obs_sha256"]
        and down["fork_obs_sha256"] == sample["fork_obs_sha256"]
        and _q_equal(up["fork_q"], sample["fork_q"], tolerance)
        and _q_equal(down["fork_q"], sample["fork_q"], tolerance)
    )
    fork_q = sample["fork_q"]
    q_up, q_down = float(fork_q[up_action]), float(fork_q[down_action])
    q_diff = q_up - q_down
    q_tie = abs(q_diff) <= tolerance

    if not replay_ok:
        status = "replay_mismatch"
    elif up["outcome"] == "prefix_failure" or down["outcome"] == "prefix_failure":
        status = "prefix_failure"
    elif "timeout" in (up["outcome"], down["outcome"]):
        status = "timeout"
    elif "episode_end" in (up["outcome"], down["outcome"]):
        status = "episode_end"
    elif up["outcome"] == down["outcome"]:
        status = "same_outcome"
    elif {up["outcome"], down["outcome"]} == {"win", "loss"}:
        status = "valid"
    else:
        status = "other"

    winner = None
    winner_q = None
    loser_q = None
    if status == "valid":
        if up["outcome"] == "win":
            winner, winning_outcome = "up", up
            losing_outcome = down
        else:
            winner, winning_outcome = "down", down
            losing_outcome = up
        winner_q = float(fork_q[int(pair[winner])])
        loser_q = float(fork_q[int(pair["down" if winner == "up" else "up"])])
        q_advantage = "higher" if winner_q - loser_q > tolerance else (
            "tie" if abs(winner_q - loser_q) <= tolerance else "lower"
        )
    else:
        winning_outcome = losing_outcome = None
        q_advantage = None

    return {
        **sample,
        "q_up": round(q_up, 6),
        "q_down": round(q_down, 6),
        "q_diff": round(q_diff, 6),
        "q_tie": bool(q_tie),
        "pair_status": status,
        "replay_verified": bool(replay_ok),
        "branches": {"up": up, "down": down},
        "winner": winner,
        "winner_q": None if winner_q is None else round(winner_q, 6),
        "loser_q": None if loser_q is None else round(loser_q, 6),
        "q_advantage": q_advantage,
        "winning_branch_steps": None if winning_outcome is None else winning_outcome["steps"],
        "losing_branch_steps": None if losing_outcome is None else losing_outcome["steps"],
    }


def wilson_interval(successes: int, total: int, confidence: float) -> tuple[float, float]:
    """Two-sided Wilson score interval without an external stats dependency."""
    if total <= 0:
        return 0.0, 1.0
    z = {0.90: 1.6448536269514722, 0.95: 1.959963984540054, 0.99: 2.5758293035489004}.get(
        round(confidence, 2)
    )
    if z is None:
        raise ValueError(f"unsupported confidence level: {confidence}")
    p = successes / total
    denominator = 1.0 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def cluster_bootstrap_openings(
    records: Sequence[Mapping[str, Any]],
    confidence: float,
    *,
    replicates: int = 10_000,
    seed: int = 20261129,
) -> dict[str, Any] | None:
    """Post-hoc cluster bootstrap over openings that produced valid pairs.

    Pairs from one opening share a trajectory and are not independent.  This
    resamples whole openings with replacement and reports the percentile
    interval of the pooled proportion.  It is a sensitivity analysis only and
    does not change the frozen verdict rule.
    """
    valid = [record for record in records if record["pair_status"] == "valid"]
    clusters: dict[int, list[Mapping[str, Any]]] = {}
    for record in valid:
        clusters.setdefault(int(record["opening_seed"]), []).append(record)
    openings = sorted(clusters)
    if len(openings) < 2:
        return None
    rng = np.random.default_rng(seed)
    proportions = np.empty(replicates, dtype=float)
    for index in range(replicates):
        chosen = rng.integers(0, len(openings), size=len(openings))
        pooled = [item for i in chosen for item in clusters[openings[int(i)]]]
        proportions[index] = sum(
            1 for item in pooled if item["q_advantage"] == "higher"
        ) / len(pooled)
    alpha = (1.0 - confidence) / 2.0
    return {
        "method": "cluster bootstrap over contributing openings, resampled with replacement",
        "replicates": replicates,
        "seed": seed,
        "confidence": confidence,
        "interval": [
            float(np.quantile(proportions, alpha)),
            float(np.quantile(proportions, 1.0 - alpha)),
        ],
        "contributing_openings": len(openings),
        "note": "Post-hoc sensitivity; not used for the frozen verdict.",
    }


def build_summary(records: Sequence[Mapping[str, Any]], protocol: Mapping[str, Any]) -> dict[str, Any]:
    min_valid = int(protocol["outcome"]["minimum_valid_pairs"])
    confidence = float(protocol["statistics"]["confidence"])
    tolerance = float(protocol["statistics"]["q_tie_abs_tol"])

    status_counts: dict[str, int] = {}
    outcome_counts: dict[str, int] = {}
    for record in records:
        status_counts[record["pair_status"]] = status_counts.get(record["pair_status"], 0) + 1
        for branch in ("up", "down"):
            outcome = record["branches"][branch]["outcome"]
            outcome_counts[outcome] = outcome_counts.get(outcome, 0) + 1

    valid = [record for record in records if record["pair_status"] == "valid"]
    higher = [record for record in valid if record["q_advantage"] == "higher"]
    ties = [record for record in valid if record["q_advantage"] == "tie"]
    lower = [record for record in valid if record["q_advantage"] == "lower"]
    all_ties = [record for record in records if record["q_tie"]]
    total = len(valid)
    low, high = wilson_interval(len(higher), total, confidence)

    if total < min_valid:
        verdict = "inconclusive"
        reason = f"valid pairs {total} < frozen minimum {min_valid}"
    elif low > 0.5:
        verdict = "supported"
        reason = "Wilson lower bound exceeds 0.5"
    elif high < 0.5:
        verdict = "contradicted"
        reason = "Wilson upper bound is below 0.5"
    else:
        verdict = "inconclusive"
        reason = "confidence interval straddles 0.5"

    valid_by_opening: dict[str, int] = {}
    for record in valid:
        key = str(record["opening_seed"])
        valid_by_opening[key] = valid_by_opening.get(key, 0) + 1
    pairs_per_opening: dict[str, int] = {}
    for count in valid_by_opening.values():
        pairs_per_opening[str(count)] = pairs_per_opening.get(str(count), 0) + 1
    report_category = {
        "supported": "Supported on tested checkpoint",
        "contradicted": "Not supported on tested checkpoint",
        "inconclusive": "Inconclusive on tested checkpoint",
    }[verdict]
    cluster = cluster_bootstrap_openings(records, confidence)
    return {
        "checkpoint_scope": protocol["checkpoint"],
        "frozen_protocol_sha256": hashlib.sha256(
            json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "sample_total": len(records),
        "pair_status_counts": status_counts,
        "branch_outcome_counts": outcome_counts,
        "valid_pairs": total,
        "q_higher_for_winning_action": len(higher),
        "q_tie_for_winning_action": len(ties),
        "q_lower_for_winning_action": len(lower),
        "proportion_higher": None if total == 0 else len(higher) / total,
        "wilson_confidence": confidence,
        "wilson_interval": [low, high],
        "q_ties_at_all_forks": len(all_ties),
        "q_tie_tolerance": tolerance,
        "minimum_valid_pairs": min_valid,
        "verdict": verdict,
        "report_category": report_category,
        "verdict_reason": reason,
        "distinct_openings_with_valid_pairs": len(valid_by_opening),
        "valid_pairs_per_opening": valid_by_opening,
        "pairs_per_opening_histogram": pairs_per_opening,
        "max_valid_pairs_in_one_opening": max(valid_by_opening.values(), default=0),
        "cluster_bootstrap": cluster,
        "independence_note": "Wilson interval treats valid pairs as independent and is descriptive. Pairs from one opening share a trajectory; use the cluster bootstrap as the dependence-aware sensitivity.",
        "scope_note": "No inference beyond the frozen checkpoint or about the original paper's reported phenomenon.",
        "counterexamples": [
            {
                "candidate_id": record["candidate_id"],
                "opening_seed": record["opening_seed"],
                "decision_index": record["decision_index"],
                "fork_ball": record["fork_ball"],
                "q_up": record["q_up"],
                "q_down": record["q_down"],
                "winner": record["winner"],
                "winner_q": record["winner_q"],
                "loser_q": record["loser_q"],
                "q_advantage": record["q_advantage"],
            }
            for record in valid
            if record["q_advantage"] != "higher"
        ],
    }


def _plot_fork_actions(records: Sequence[Mapping[str, Any]], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    if not records:
        return
    x = np.arange(len(records))
    q = np.asarray([record["fork_q"] for record in records], dtype=float)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), constrained_layout=True, sharex=False)
    labels = ["NOOP", "FIRE", "UP (2)", "DOWN (3)", "RIGHTFIRE", "LEFTFIRE"]
    colors = ["0.7", "0.7", "tab:blue", "tab:orange", "0.85", "0.85"]
    for action in range(q.shape[1]):
        axes[0].plot(x, q[:, action], label=labels[action], color=colors[action],
                     linewidth=2.0 if action in (2, 3) else 0.8,
                     alpha=1.0 if action in (2, 3) else 0.7)
    axes[0].set(title="Q values at every frozen fork state", xlabel="sample index",
                ylabel="Q value")
    axes[0].legend(ncol=3, fontsize=8)
    axes[0].grid(alpha=0.25)

    statuses = [record["pair_status"] for record in records]
    styles = {
        "valid": ("tab:green", "o", 30),
        "same_outcome": ("0.6", ".", 12),
        "timeout": ("tab:purple", "x", 18),
        "replay_mismatch": ("tab:red", "X", 40),
    }
    for status in sorted(set(statuses)):
        points = [i for i, value in enumerate(statuses) if value == status]
        color, marker, size = styles.get(status, ("0.4", "s", 10))
        axes[1].scatter(x[points], q[points, 2], color=color, marker=marker,
                        s=size, label=f"up / {status}")
        axes[1].scatter(x[points], q[points, 3], color=color, marker=marker,
                        s=size, facecolors="none" if status == "valid" else color)
    axes[1].set(title="Up vs down Q at the same states", xlabel="sample index",
                ylabel="Q value")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8, ncol=2)
    fig.suptitle(title)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_valid_pairs(records: Sequence[Mapping[str, Any]], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    valid = [record for record in records if record["pair_status"] == "valid"]
    if not valid:
        return
    x = np.arange(len(valid))
    up = np.asarray([record["q_up"] for record in valid], dtype=float)
    down = np.asarray([record["q_down"] for record in valid], dtype=float)
    fig, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
    for i, record in enumerate(valid):
        colour = "tab:green" if record["q_advantage"] == "higher" else "tab:red"
        axis.plot([i, i], [down[i], up[i]], color=colour, alpha=0.5, linewidth=1)
    axis.scatter(x, up, label="up Q", color="tab:blue", zorder=3)
    axis.scatter(x, down, label="down Q", color="tab:orange", zorder=3)
    for i, record in enumerate(valid):
        if record["q_advantage"] != "higher":
            axis.annotate(record["candidate_id"], (i, min(up[i], down[i])),
                          rotation=90, fontsize=6, color="tab:red")
    axis.axhline(0, color="0.7", linewidth=0.7)
    axis.set(title="Valid win/loss pairs: winning action in green segment",
             xlabel="valid pair index", ylabel="Q value at fork")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.suptitle(title)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_branch_traces(records: Sequence[Mapping[str, Any]], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    valid = [record for record in records if record["pair_status"] == "valid"]
    scored = [
        record for record in valid
        if all(len(record["branches"][name]["q_trace"]) > 0 for name in ("up", "down"))
        and any(
            record["branches"][name]["score_step"] is not None
            and record["branches"][name]["score_step"] < record["branches"][name]["q_trace_steps"]
            for name in ("up", "down")
        )
    ]
    selected = (scored or valid)[:4]
    if not selected:
        return
    fig, axes = plt.subplots(len(selected), 2, figsize=(12, 3.2 * len(selected)),
                             constrained_layout=True, squeeze=False)
    colours = ["0.7", "0.7", "tab:blue", "tab:orange", "0.85", "0.85"]
    labels = ["NOOP", "FIRE", "UP (2)", "DOWN (3)", "RIGHTFIRE", "LEFTFIRE"]
    for row, record in enumerate(selected):
        for column, branch in enumerate(("up", "down")):
            axis = axes[row, column]
            data = record["branches"][branch]
            q = np.asarray(data["q_trace"], dtype=float)
            for action in range(q.shape[1]):
                axis.plot(np.arange(q.shape[0]), q[:, action], color=colours[action],
                          linewidth=1.8 if action in (2, 3) else 0.7,
                          label=labels[action] if row == 0 and column == 0 else None)
            axis.axvline(0, color="black", linestyle="--", linewidth=1)
            if data["score_step"] is not None and data["score_step"] < q.shape[0]:
                axis.axvline(data["score_step"], color="tab:green", linestyle=":", linewidth=1.5)
                axis.annotate(data["outcome"], (data["score_step"], axis.get_ylim()[1]),
                              color="tab:green", fontsize=8, va="top", ha="right")
            axis.set(title=f"{record['candidate_id']} branch={branch} "
                           f"({data['outcome']}, steps={data['steps']})",
                     xlabel="decision from fork", ylabel="Q value")
            axis.grid(alpha=0.25)
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", bbox_to_anchor=(0.5, 1.0),
               ncol=6, fontsize=8, frameon=False)
    fig.suptitle(title, y=1.04)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _fmt_float(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def write_summary_markdown(
    summary: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    protocol: Mapping[str, Any],
    path: Path,
) -> None:
    checkpoint = summary["checkpoint_scope"]
    valid = [record for record in records if record["pair_status"] == "valid"]
    status = summary["pair_status_counts"]
    lines = [
        "# Issue #44 — same-state Pong up-vs-down Q comparison",
        "",
        f"Report category on this checkpoint: **{summary.get('report_category', summary['verdict'])}** "
        f"(frozen code verdict: `{summary['verdict']}` — {summary['verdict_reason']}).",
        "",
        "## Scope",
        "",
        "| Field | Frozen value |",
        "|---|---|",
        f"| Checkpoint | `{checkpoint['path']}` |",
        f"| Checkpoint SHA-256 | `{checkpoint['sha256']}` |",
        f"| Run config SHA-256 | `{checkpoint['config_sha256']}` |",
        f"| Result SHA-256 | `{checkpoint['result_sha256']}` |",
        f"| Training seed / capacity / budget | seed {checkpoint['run_seed']}, "
        f"replay {checkpoint['replay_capacity']}, {checkpoint['total_agent_steps']} agent steps "
        f"({checkpoint['total_frames']} nominal frames) |",
        f"| Final 30-game mean | {checkpoint['eval_mean']:.4f} (raw) |",
        f"| Device | CPU, `torch.set_num_threads(1)`, deterministic algorithms |",
        "",
        "This verdict applies only to the frozen checkpoint above. It is not a "
        "cross-seed or cross-checkpoint claim, and it makes no inference about the "
        "original paper beyond this checkpoint.",
        "",
        "## Pilot (excluded from all denominators)",
        "",
    ]
    pilot = protocol.get("pilot")
    if pilot:
        lines += [
            f"Seeds {pilot['opening_seeds'][0]}–{pilot['opening_seeds'][-1]} "
            f"({len(pilot['opening_seeds'])} openings), "
            f"{pilot['max_candidates_per_opening']} candidate(s) per opening, "
            f"timeout {pilot['timeout_decisions']} decisions. {pilot['note']} "
            "Its output lives under `pilot/` and is never pooled with the frozen run.",
            "",
        ]
    else:
        lines += ["No pilot was run for this protocol.", ""]
    preflight = protocol.get("preflight")
    if preflight:
        lines += [
            "A separate preflight protocol "
            f"(`{preflight['protocol']}`) used greedy-only openings "
            f"{preflight['opening_seeds'][0]}–{preflight['opening_seeds'][-1]}. "
            f"{preflight['note']} It is not pooled with this run.",
            "",
        ]
    lines += [
        "## Frozen sampling and decision rules",
        "",
        f"- Opening seeds: {protocol['sampling']['opening_seeds'][0]}–"
        f"{protocol['sampling']['opening_seeds'][-1]} "
        f"({len(protocol['sampling']['opening_seeds'])} seeds).",
        f"- Opening driver: a seed-specific random prefix of up to "
        f"{protocol['sampling']['random_prefix_actions']} actions, stopped as soon as the "
        "cumulative reward leaves 0; then greedy argmax of the checkpoint, lowest action "
        "index on ties.",
        f"- Candidate: first decision where the ball crosses `x >= {protocol['sampling']['fork_ball_x_threshold']}` "
        "moving toward the agent's right paddle, with the small white ball component uniquely located.",
        "- Fork observations are deduplicated by full SHA-256 across all openings; a repeated "
        "state is skipped and counted, never pooled.",
        f"- Action pair: up = action {protocol['fork']['action_pair']['up']}, down = action "
        f"{protocol['fork']['action_pair']['down']} (ALE labels are RIGHT/LEFT; the "
        "semantics are checked on the actual paddle before the run).",
        f"- Continuation: same checkpoint, greedy argmax, no exploration.",
        f"- Timeout: {protocol['fork']['timeout_decisions']} decisions after the fork.",
        f"- Replay check: SHA-256 of the 4×84×84 uint8 observation at the fork must match "
        "the scan and both branches; fork Q vectors must also match within "
        f"{protocol['statistics']['q_tie_abs_tol']}.",
        f"- Q tie tolerance: {protocol['statistics']['q_tie_abs_tol']}.",
        f"- Minimum valid pairs for a non-inconclusive verdict: {summary['minimum_valid_pairs']}.",
        "",
        "## Counts and denominators",
        "",
        "| Quantity | Value |",
        "|---|---:|",
        f"| Opening seeds scanned | {len(protocol['sampling']['opening_seeds'])} |",
        f"| Scan decisions | {summary.get('total_scan_decisions', 0)} |",
        f"| Opening prefix failures | {summary.get('opening_prefix_failures', 0)} |",
        f"| Candidate samples (sample total) | {summary['sample_total']} |",
        f"| Replay-verified samples | {sum(1 for r in records if r['replay_verified'])} |",
        f"| Duplicate fork states skipped | {summary.get('duplicate_fork_skips', 0)} |",
        f"| Valid one-win/one-loss pairs (primary denominator) | **{summary['valid_pairs']}** |",
        f"| Distinct openings producing valid pairs | {summary.get('distinct_openings_with_valid_pairs', 0)} |",
        f"| Max valid pairs from one opening | {summary.get('max_valid_pairs_in_one_opening', 0)} |",
        f"| Same-outcome candidates | {status.get('same_outcome', 0)} |",
        f"| Timeout candidates | {status.get('timeout', 0)} |",
        f"| Replay mismatches | {status.get('replay_mismatch', 0)} |",
        f"| Q ties at all forks | {summary['q_ties_at_all_forks']} |",
        f"| Valid pairs where winning-action Q is higher | {summary['q_higher_for_winning_action']} |",
        f"| Valid pairs where winning-action Q ties | {summary['q_tie_for_winning_action']} |",
        f"| Valid pairs where winning-action Q is lower | {summary['q_lower_for_winning_action']} |",
        "",
        f"Proportion with higher Q for the winning action: "
        f"**{_fmt_float(summary['proportion_higher'])}** "
        f"({summary['q_higher_for_winning_action']}/{summary['valid_pairs']}); "
        f"Wilson {int(summary['wilson_confidence'] * 100)}% interval "
        f"[{_fmt_float(summary['wilson_interval'][0])}, "
        f"{_fmt_float(summary['wilson_interval'][1])}].",
        "",
        "### Within-opening dependence (post-hoc)",
        "",
        summary.get("independence_note", ""),
        "",
    ]
    cluster = summary.get("cluster_bootstrap")
    if cluster:
        lines += [
            f"Cluster bootstrap over {cluster['contributing_openings']} contributing openings "
            f"({cluster['replicates']} replicates, seed {cluster['seed']}): "
            f"{int(cluster['confidence'] * 100)}% interval "
            f"[{_fmt_float(cluster['interval'][0])}, "
            f"{_fmt_float(cluster['interval'][1])}]. {cluster['note']}",
            "",
        ]
    histogram = summary.get("pairs_per_opening_histogram", {})
    if histogram:
        parts = [f"{count} pair(s): {openings} opening(s)" for count, openings in sorted(histogram.items())]
        lines += ["Valid pairs per opening — " + "; ".join(parts) + ".", ""]
    lines += [
        "## Counterexamples",
        "",
    ]
    if summary["counterexamples"]:
        lines += [
            "| Candidate | Seed | t | ball | Q up | Q down | winner | winner Q | loser Q |",
            "|---|---:|---:|---|---:|---:|---|---:|---:|",
        ]
        for item in summary["counterexamples"]:
            lines.append(
                f"| {item['candidate_id']} | {item['opening_seed']} | {item['decision_index']} | "
                f"({item['fork_ball']['x']}, {item['fork_ball']['y']}) | "
                f"{item['q_up']:.6f} | {item['q_down']:.6f} | {item['winner']} | "
                f"{_fmt_float(item['winner_q'], 6)} | {_fmt_float(item['loser_q'], 6)} |"
            )
    else:
        lines.append("None: every valid pair had higher Q for the winning first action.")
    lines += [
        "",
        "## Reproduce",
        "",
        "From the repository root, using the original environment and this worktree on `PYTHONPATH`:",
        "",
        "```bash",
        "PYTHONPATH=. ../MIAE01E1-1/.venv/bin/python -m miae01_dqn.q_compare \\",
        "  --protocol docs/evidence/issue-44/protocol.json \\",
        "  --output docs/evidence/issue-44",
        "```",
        "",
        "If the checkpoint lives elsewhere, add `--checkpoint PATH --config PATH`; the frozen "
        "SHA-256 values are still enforced.",
        "",
        "## Artifacts",
        "",
        "- `protocol.json` — rules frozen before the run (checkpoint hashes included); "
        "source copy in `protocols/protocol_v2_diverse.json`.",
        "- `pilot/` and `preflight/` — excluded smoke and aliasing-audit logs.",
        "- `records.jsonl` — one line per candidate: frozen prefix, fork observation hash, "
        "per-action Q at the fork, branch outcomes, branch actions.",
        "- `traces.jsonl` — per-decision Q traces for both branches (first frozen trace window).",
        "- `summary.json` — machine-readable counts, interval, counterexamples and verdict.",
        "- `q_fork_actions.png` — all six Q values at every fork state.",
        "- `valid_pairs_q.png` — up/down Q at the fork for valid pairs; green segment marks "
        "the winning action.",
        "- `branch_trace.png` — branch Q traces with fork (dashed) and score point (dotted).",
        "- `run.log` — command output.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def run(
    protocol_path: Path,
    output: Path,
    device: str = "cpu",
    *,
    checkpoint_override: Path | None = None,
    config_override: Path | None = None,
) -> dict[str, Any]:
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    (output / "protocol.json").write_text(
        json.dumps(protocol, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    agent, factory, run_config = load_agent(
        protocol,
        device,
        checkpoint_override=checkpoint_override,
        config_override=config_override,
    )
    semantics = verify_action_semantics(factory, protocol)
    print(f"action semantics probe (right paddle top row): {semantics}", flush=True)

    seeds = [int(seed) for seed in protocol["sampling"]["opening_seeds"]]
    records: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    seen_forks: set[str] = set()
    total_decisions = 0
    duplicate_skips = 0
    prefix_failures = 0
    for index, seed in enumerate(seeds, start=1):
        candidates, decisions, _, skips, episode_return, failure = scan_opening(
            agent, factory, seed, protocol, seen_forks
        )
        total_decisions += decisions
        duplicate_skips += skips
        prefix_failures += int(failure is not None)
        print(
            f"[{index}/{len(seeds)}] seed={seed} decisions={decisions} "
            f"candidates={len(candidates)} duplicate_skips={skips} "
            f"return={episode_return:.1f}"
            + (f" failure={failure}" if failure else ""),
            flush=True,
        )
        for sample in candidates:
            up = rollout(agent, factory, sample, "up", protocol)
            down = rollout(agent, factory, sample, "down", protocol)
            record = classify_pair(sample, up, down, protocol)
            records.append(record)
            for branch_name in ("up", "down"):
                branch = record["branches"][branch_name]
                traces.append(
                    {
                        "candidate_id": record["candidate_id"],
                        "branch": branch_name,
                        "first_action": branch["first_action"],
                        "outcome": branch["outcome"],
                        "score_step": branch["score_step"],
                        "steps": branch["steps"],
                        "q_trace": branch["q_trace"],
                    }
                )
            print(
                f"  {record['candidate_id']}: status={record['pair_status']} "
                f"up={up['outcome']}/{up['steps']} down={down['outcome']}/{down['steps']} "
                f"q_up={record['q_up']:.6f} q_down={record['q_down']:.6f}",
                flush=True,
            )

    with (output / "records.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
    with (output / "traces.jsonl").open("w", encoding="utf-8") as handle:
        for trace in traces:
            handle.write(json.dumps(trace, separators=(",", ":"), allow_nan=False) + "\n")

    summary = build_summary(records, protocol)
    summary["total_scan_decisions"] = total_decisions
    summary["duplicate_fork_skips"] = duplicate_skips
    summary["opening_prefix_failures"] = prefix_failures
    summary["opening_seeds"] = seeds
    summary["action_semantics_probe"] = semantics
    summary["runtime"] = {
        "python": __import__("sys").version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "device": device,
        "threads": torch.get_num_threads(),
    }
    summary["checkpoint_run_config"] = run_config
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    write_summary_markdown(summary, records, protocol, output / "summary.md")

    title = (
        f"Issue #44 same-state up/down Q — {Path(protocol['checkpoint']['path']).parent.name} "
        f"sha256 {protocol['checkpoint']['sha256'][:12]}…"
    )
    _plot_fork_actions(records, output / "q_fork_actions.png", title)
    _plot_valid_pairs(records, output / "valid_pairs_q.png", title)
    _plot_branch_traces(records, output / "branch_trace.png", title)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Issue #44 deterministic same-state Q probe")
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="override the protocol checkpoint path; SHA-256 is still enforced")
    parser.add_argument("--config", type=Path, default=None,
                        help="override the protocol run-config path; SHA-256 is still enforced")
    args = parser.parse_args(argv)
    summary = run(
        args.protocol,
        args.output,
        args.device,
        checkpoint_override=args.checkpoint,
        config_override=args.config,
    )
    print(json.dumps({
        "verdict": summary["verdict"],
        "valid_pairs": summary["valid_pairs"],
        "sample_total": summary["sample_total"],
        "proportion_higher": summary["proportion_higher"],
        "wilson_interval": summary["wilson_interval"],
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
