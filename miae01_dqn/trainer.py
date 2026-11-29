"""Step-driven training loop. Implementation: issue I-06.

One environment, one agent, one replay buffer. The loop is the one specified in
``docs/architecture.md`` section 4, with the counting units of section 3: the
loop counts *agent steps*, one buffer push per step, one update every
``learn_every_steps`` steps, one target sync every ``target_update_every_updates``
updates.

Invariants enforced here:

* every env step produces exactly one ``buffer.push`` - warm-up steps included,
  no transition is dropped;
* ``done`` is ``terminated`` only. A time-limit truncation is *not* a terminal
  state, so the TD target keeps bootstrapping from the last observation;
* the successor stored for a truncated step is ``info["final_observation"]``
  when the environment provides it (auto-reset environments return the first
  observation of the next episode as ``next_obs``), otherwise ``next_obs``,
  which is what a plain single env returns;
* episode returns are logged raw and un-normalised.

Logging goes through ``runner.Logger.scalar(tag, value, step)``; the tags are
exactly the ones promised in the README: ``episodic_return``, ``epsilon``,
``td_loss``, ``q_values`` and ``SPS``.

Resume contract
---------------
``state_dict`` captures the counters *and* the training environment at a step
boundary. ``run(state=...)`` restores that state and continues at the saved
step without calling ``reset``. The checkpoint callback is invoked only after
the environment, buffer, counters, logs and evaluation schedule are mutually
consistent, so an interrupted save can always be resumed exactly.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from miae01_dqn.agent import Agent
from miae01_dqn.buffer import ReplayBuffer
from miae01_dqn.config import RunConfig
from miae01_dqn.envs import EnvFactory, restore_env, snapshot_env

if TYPE_CHECKING:
    from miae01_dqn.runner import Logger


class TrainResult(NamedTuple):
    agent_steps: int  # steps actually executed (equals total_agent_steps)
    frames: int  # agent steps x action repeat
    updates: int  # gradient updates performed
    episodes: int  # episodes that ended inside the budget
    wall_clock_s: float
    final_return_mean: float  # mean of the last 100 episode returns


class Trainer:
    """Runs the training loop and returns a :class:`TrainResult`.

    ``log_every_steps`` (agent steps) controls the periodic scalars. The optional
    ``on_eval`` hook fires after the first agent step that reaches each
    ``cfg.eval.every_frames`` threshold, at most once per step. The callback
    must leave the training environment, agent state and buffer untouched.

    ``on_checkpoint(step)`` fires at the configured checkpoint interval and at
    step zero when ``checkpoint_at_start`` is true. ``on_interrupt(step)`` fires
    only when an exception interrupts a *consistent* step boundary, before the
    environment is closed, giving the runner one last chance to persist state.
    """

    def __init__(
        self,
        cfg: RunConfig,
        agent: Agent,
        env_factory: EnvFactory,
        buffer: ReplayBuffer,
        logger: "Logger",
        *,
        log_every_steps: int = 1000,
        on_eval: Callable[[int], None] | None = None,
    ) -> None:
        if log_every_steps < 1:
            raise ValueError(f"log_every_steps must be >= 1, got {log_every_steps}")
        self._cfg = cfg
        self._agent = agent
        self._env_factory = env_factory
        self._buffer = buffer
        self._logger = logger
        self._log_every_steps = int(log_every_steps)
        self._on_eval = on_eval
        self._env = None
        self._final_state: dict[str, Any] | None = None
        self._pending_state: Mapping[str, Any] | None = None
        self._consistent = False
        self._in_checkpoint = False
        self._steps = 0
        self._updates = 0
        self._episodes = 0
        self._episode_return = 0.0
        self._returns: deque[float] = deque(maxlen=100)
        self._last_loss: float | None = None
        self._next_eval_frame = 0
        self._last_step = 0
        self._started = 0.0

    # -- checkpoint state --------------------------------------------------
    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Stage a trainer state for the next :meth:`run`.

        Applying is deferred until the environment exists; the runner constructs
        a fresh wrapper chain and this state restores it without resetting.
        """
        self._pending_state = state

    def state_dict(self) -> dict[str, Any]:
        """Capture counters, current observation and the complete env state.

        While ``run`` is active this snapshots the live environment. After a
        completed or interrupted run it returns the last consistent boundary
        snapshot, which remains valid after ``env.close()``.
        """
        if self._env is not None:
            return self._capture_state()
        if self._final_state is not None:
            return self._final_state
        raise RuntimeError("trainer has no environment or checkpoint state")

    def _capture_state(self) -> dict[str, Any]:
        if self._env is None:
            raise RuntimeError("cannot capture trainer state without an environment")
        return {
            "agent_steps": self._steps,
            "updates": self._updates,
            "episodes": self._episodes,
            "episode_return": float(self._episode_return),
            "returns": list(self._returns),
            "last_loss": self._last_loss,
            "next_eval_frame": int(self._next_eval_frame),
            "last_step": int(self._last_step),
            "elapsed_s": time.perf_counter() - self._started,
            "observation": np.array(self._observation, copy=True),
            "env": snapshot_env(self._env),
        }

    def _apply_state(self, state: Mapping[str, Any]) -> None:
        if self._env is None:
            raise RuntimeError("cannot restore trainer state without an environment")
        if "env" not in state or "observation" not in state:
            raise ValueError(
                "trainer checkpoint lacks the environment/observation snapshot; "
                "a weights-only agent.pt cannot resume exact training"
            )
        restore_env(self._env, state["env"])
        observation = np.array(state["observation"], copy=True)
        expected = tuple(self._env.observation_space.shape)
        if observation.shape != expected:
            raise ValueError(
                f"checkpoint observation has shape {observation.shape}, "
                f"environment produces {expected}"
            )
        self._observation = observation
        self._steps = int(state["agent_steps"])
        self._updates = int(state["updates"])
        self._episodes = int(state["episodes"])
        self._episode_return = float(state["episode_return"])
        returns = list(state["returns"])
        if len(returns) > 100:
            raise ValueError(f"checkpoint has {len(returns)} recent returns, max is 100")
        # maxlen is part of the training contract: final_return_mean covers the
        # last 100 episodes, not every episode seen since step zero.
        self._returns = deque((float(value) for value in returns), maxlen=100)
        last_loss = state.get("last_loss")
        self._last_loss = None if last_loss is None else float(last_loss)
        self._next_eval_frame = int(state["next_eval_frame"])
        self._last_step = int(state.get("last_step", self._steps))

    # -- loop --------------------------------------------------------------
    def run(
        self,
        *,
        start_step: int | None = None,
        state: Mapping[str, Any] | None = None,
        on_checkpoint: Callable[[int], None] | None = None,
        on_interrupt: Callable[[int], None] | None = None,
        checkpoint_at_start: bool = False,
        capture_final_state: bool | None = None,
    ) -> TrainResult:
        """Run from ``start_step`` to the configured total and report the summary.

        ``state`` must come from :meth:`state_dict` at the same step. Passing
        state without ``start_step`` derives the step from the checkpoint.
        ``capture_final_state`` defaults to whether full checkpoints are enabled,
        so weights-only runs never pay for an ALE state clone.
        """
        cfg, algo = self._cfg, self._cfg.algo
        agent, buffer, logger = self._agent, self._buffer, self._logger
        on_eval = self._on_eval
        eval_every_frames = cfg.eval.every_frames
        checkpoint_interval = cfg.run.checkpoint_every_steps
        if capture_final_state is None:
            capture_final_state = checkpoint_interval > 0
        if state is None:
            state = self._pending_state
        if state is not None and start_step is None:
            start_step = int(state["agent_steps"])
        if start_step is None:
            start_step = 0
        if isinstance(start_step, bool) or not isinstance(start_step, int):
            raise TypeError(f"start_step must be an integer, got {start_step!r}")
        if not 0 <= start_step <= algo.total_agent_steps:
            raise ValueError(
                f"start_step must be in [0, {algo.total_agent_steps}], got {start_step}"
            )

        env = self._env_factory.make_train(cfg.run.seed)
        self._env = env
        self._final_state = None
        self._consistent = False
        self._in_checkpoint = False
        started = time.perf_counter()
        self._started = started
        last_time = started
        last_step = 0
        steps = 0
        updates = 0
        episodes = 0
        episode_return = 0.0
        returns: deque[float] = deque(maxlen=100)
        last_loss: float | None = None
        next_eval_frame = eval_every_frames

        try:
            if state is not None:
                self._apply_state(state)
                if self._steps != start_step:
                    raise ValueError(
                        "trainer checkpoint step does not match start_step: "
                        f"{self._steps} vs {start_step}"
                    )
                steps = self._steps
                updates = self._updates
                episodes = self._episodes
                episode_return = self._episode_return
                returns = self._returns
                last_loss = self._last_loss
                next_eval_frame = self._next_eval_frame
                last_step = self._last_step
                observation = self._observation
            else:
                observation, _ = env.reset()
                self._steps = 0
                self._updates = 0
                self._episodes = 0
                self._episode_return = 0.0
                self._returns = returns
                self._last_loss = None
                self._next_eval_frame = eval_every_frames
                self._last_step = 0
                self._observation = np.array(observation, copy=True)

            self._consistent = True
            if checkpoint_at_start and on_checkpoint is not None:
                self._in_checkpoint = True
                on_checkpoint(steps)
                self._in_checkpoint = False

            for step in range(start_step, algo.total_agent_steps):
                self._consistent = False
                epsilon = agent.epsilon_at(step, algo)
                action = agent.act(observation, epsilon)
                next_obs, reward, terminated, truncated, info = env.step(action)

                episode_ended = terminated or truncated
                final_obs = info.get("final_observation") if episode_ended else None
                done = bool(terminated)
                buffer.push(
                    observation,
                    action,
                    float(reward),
                    next_obs if final_obs is None else final_obs,
                    done,
                    truncated=truncated,
                )
                episode_return += float(info.get("raw_reward", reward))
                steps = step + 1

                if (
                    step >= algo.replay_start_steps
                    and step % algo.learn_every_steps == 0
                ):
                    loss = agent.update()
                    if loss is not None:
                        updates += 1
                        last_loss = float(loss)
                        if updates % algo.target_update_every_updates == 0:
                            agent.sync_target()

                observation = next_obs
                if episode_ended:
                    episodes += 1
                    returns.append(episode_return)
                    logger.scalar("episodic_return", episode_return, steps)
                    # Same-step autoreset already returned a new observation.
                    if final_obs is None:
                        observation, _ = env.reset()
                    episode_return = 0.0

                if steps % self._log_every_steps == 0:
                    now = time.perf_counter()
                    elapsed = now - last_time
                    logger.scalar("epsilon", float(epsilon), steps)
                    logger.scalar(
                        "q_values", float(np.max(agent.q_values(observation))), steps
                    )
                    logger.scalar(
                        "SPS", (steps - last_step) / elapsed if elapsed > 0 else 0.0, steps
                    )
                    if last_loss is not None:
                        logger.scalar("td_loss", last_loss, steps)
                    last_step, last_time = steps, now

                if on_eval is not None:
                    frames = steps * algo.action_repeat
                    if frames >= next_eval_frame:
                        on_eval(steps)
                        next_eval_frame = (frames // eval_every_frames + 1) * eval_every_frames

                # Persist only at a fully consistent boundary, after logging and
                # evaluation, and never while an earlier checkpoint is still being
                # written (an exception from that callback is not retried here).
                self._steps = steps
                self._updates = updates
                self._episodes = episodes
                self._episode_return = episode_return
                self._returns = returns
                self._last_loss = last_loss
                self._next_eval_frame = next_eval_frame
                self._last_step = last_step
                self._observation = observation
                self._consistent = True
                if (
                    on_checkpoint is not None
                    and checkpoint_interval > 0
                    and steps % checkpoint_interval == 0
                ):
                    self._in_checkpoint = True
                    on_checkpoint(steps)
                    self._in_checkpoint = False
        except BaseException:
            if on_interrupt is not None and self._consistent and not self._in_checkpoint:
                try:
                    on_interrupt(self._steps)
                except BaseException:
                    # Preserve the original failure; the previous atomic
                    # checkpoint is still the valid resume point.
                    pass
            raise
        finally:
            if capture_final_state and self._consistent:
                try:
                    self._final_state = self._capture_state()
                except Exception:
                    self._final_state = None
            self._env = None
            env.close()

        return TrainResult(
            agent_steps=steps,
            frames=steps * algo.action_repeat,
            updates=updates,
            episodes=episodes,
            wall_clock_s=time.perf_counter() - started,
            final_return_mean=float(np.mean(returns)) if returns else 0.0,
        )
