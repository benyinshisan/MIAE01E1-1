"""Dual-player Pong simulator and frozen-target interface.

The simulator is the two-player PettingZoo Atari environment
``pong_v3.parallel_env(num_players=2, obs_type="rgb_image")``. It is kept in an
isolated dependency directory because the main project's ``ale-py`` 0.10.1 ROM
must be used instead of a newer wheel. Typical invocation from the repository
root::

    PYTHONPATH=<path-to-pong-challenger-deps> \\
        python -m pytest \\
        tests/test_pong_arena.py

Facts established against the real backend (see the tests for executable
proof):

* ``action_mapping == (0, 1, 3, 4, 11, 12)``.  Indices 2 and 3 are UP and DOWN,
  0/1 are NOOP/FIRE, and 4/5 are the FIRE combinations.
* ``first_0`` controls the right paddle and ``second_0`` the left paddle.
  Observations are identical for both agents; the shared stack is oriented for
  the right player.
* One parallel step advances exactly one emulator frame. A decision repeats the
  same joint action for at most four emulator frames. The observation uses the
  last two actual RGB frames of the block, pixel-wise maximum, area-resize to
  84 x 84, RGB-to-luma, then a four-frame chronological stack. At reset the
  initial processed frame is repeated four times.
* Rewards are raw and unclipped. A normal point changes both reward streams by
  opposite amounts. The authoritative Multi-Agent ALE ``Pong.cpp`` stores the
  left score in RAM[13] and the right score in RAM[14]. For a normal point the
  right reward is ``delta(right) - delta(left)`` and the left reward is its
  negation. A serve timeout instead gives one player ``-1`` while the other
  gets ``0`` and neither RAM score changes (observed every 120 emulator frames
  when the serving side never fires). Anything else is ``ambiguous``.
* ``info["score"]`` is the scoreboard-equivalent ``(right, left)`` pair read
  from RAM[14], RAM[13]. The rendered scoreboard is parsed independently from
  RGB: the orange left-player glyph has its ones cell at x=36 and tens at x=20,
  the green right-player glyph has ones at x=116 and tens at x=100; each glyph
  is a 3x5 bitmap with 4-pixel cells. The render lags one emulator frame after
  a scoring transition, so compare it after the next step. ``read_scoreboard``
  and the tests prove RAM and render agree for scores 0..21.
"""

from __future__ import annotations

import hashlib
import importlib.resources
from collections import deque
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np

FRAME_SIZE = 84
FRAME_STACK = 4
ACTION_REPEAT = 4
N_ACTIONS = 6

EXPECTED_ACTION_MAPPING = (0, 1, 3, 4, 11, 12)
PONG_ROM_SHA256 = "41623e3c26148f96cbe77d56512845d224a63c8fe5bf90e38527155e39ec96d3"
EXPECTED_ALE_VERSION = "0.10.1"
TARGET_SHA256 = (
    "924f554ab4a130a80496926ac95e5e8750649df1be01ab3e2c701cb962d76bf2"
)
SEARCH_SPLITS = ("development", "search", "holdout")
MANIFEST_SCHEMA_VERSION = 1

#: 3x5 scoreboard font, row-major. Each bit is one 4x4 screen cell.
_DIGIT_PATTERNS: tuple[tuple[int, ...], ...] = (
    (1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1),  # 0
    (0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0),  # 1
    (1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1),  # 2
    (1, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 1, 1),  # 3
    (1, 0, 1, 1, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 1),  # 4
    (1, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1),  # 5
    (1, 0, 0, 1, 0, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1),  # 6
    (1, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1),  # 7
    (1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1),  # 8
    (1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 1),  # 9
)

# Scoreboard geometry measured from the real RGB frame.
_LEFT_ONES_X = 36
_LEFT_TENS_X = 20
_RIGHT_ONES_X = 116
_RIGHT_TENS_X = 100


# ---------------------------------------------------------------------------
# preprocessing
# ---------------------------------------------------------------------------
def process_block(frames: Sequence[np.ndarray]) -> np.ndarray:
    """Apply MaxAndSkip's last-two max, area resize, RGB-to-gray once.

    ``frames`` are the actual emulator RGB frames of one decision, in
    chronological order. A one-frame block uses that frame directly; longer
    blocks use the pixel-wise maximum of the last two frames. The return value
    is a contiguous ``(84, 84)`` uint8 luma frame.
    """
    if len(frames) == 0:
        raise ValueError("process_block requires at least one frame")
    last = np.asarray(frames[-1])
    if len(frames) >= 2:
        last = np.maximum(np.asarray(frames[-2]), last)
    resized = cv2.resize(last, (FRAME_SIZE, FRAME_SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    return np.ascontiguousarray(gray, dtype=np.uint8)


# ---------------------------------------------------------------------------
# scoreboard rendering verification
# ---------------------------------------------------------------------------
def _glyph(rgb: np.ndarray, x0: int, channel: int, threshold: int) -> tuple[int, ...]:
    height = rgb.shape[0]
    top = 1
    if top + 5 * 4 > height:
        raise ValueError(f"RGB frame is too small: {rgb.shape}")
    return tuple(
        int(rgb[top + 4 * row + 2, x0 + 4 * col + 2, channel] > threshold)
        for row in range(5)
        for col in range(3)
    )


def _read_digit(rgb: np.ndarray, x0: int, channel: int, threshold: int) -> int:
    glyph = _glyph(rgb, x0, channel, threshold)
    if sum(glyph) == 0:
        return 0  # blank tens cell
    try:
        return _DIGIT_PATTERNS.index(glyph)
    except ValueError as exc:
        raise ValueError(f"unrecognised Pong scoreboard glyph {glyph}") from exc


def read_scoreboard(rgb: np.ndarray) -> tuple[int, int]:
    """Read ``(right, left)`` from a raw 210x160 Pong RGB frame.

    The left player's score is orange (red channel above 180); the right
    player's score is green (green channel above 150). This is an independent
    verification of the RAM-derived :attr:`PongArena.score`. The rendered
    scoreboard updates one emulator frame after the RAM score transition.
    """
    frame = np.asarray(rgb)
    if frame.ndim != 3 or frame.shape[2] < 3:
        raise ValueError(f"expected an RGB frame, got {frame.shape}")
    left = 10 * _read_digit(frame, _LEFT_TENS_X, 0, 180) + _read_digit(
        frame, _LEFT_ONES_X, 0, 180
    )
    right = 10 * _read_digit(frame, _RIGHT_TENS_X, 1, 150) + _read_digit(
        frame, _RIGHT_ONES_X, 1, 150
    )
    return right, left


# ---------------------------------------------------------------------------
# environment construction
# ---------------------------------------------------------------------------
def _rom_directory() -> Path:
    return Path(str(importlib.resources.files("ale_py").joinpath("roms")))


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _make_backend() -> Any:
    rom_dir = _rom_directory()
    rom = rom_dir / "pong.bin"
    if not rom.is_file():
        raise RuntimeError(f"Pong ROM not found at {rom}")
    digest = _sha256_file(rom)
    if digest != PONG_ROM_SHA256:
        raise RuntimeError(
            f"unexpected pong.bin SHA-256 {digest}; expected {PONG_ROM_SHA256}"
        )
    import ale_py

    if ale_py.__version__ != EXPECTED_ALE_VERSION:
        raise RuntimeError(
            f"expected ale-py {EXPECTED_ALE_VERSION}, got {ale_py.__version__}"
        )
    from pettingzoo.atari import pong_v3  # isolated dependency

    env = pong_v3.parallel_env(
        num_players=2,
        obs_type="rgb_image",
        auto_rom_install_path=str(rom_dir),
    )
    mapping = tuple(int(value) for value in env.unwrapped.action_mapping)
    if mapping != EXPECTED_ACTION_MAPPING:
        env.close()
        raise RuntimeError(
            f"unexpected Pong action mapping {mapping}; expected "
            f"{EXPECTED_ACTION_MAPPING}"
        )
    return env


# ---------------------------------------------------------------------------
# arena
# ---------------------------------------------------------------------------
class PongArena:
    """Deterministic dual-player Pong with a right-oriented shared stack.

    ``reset(seed)`` returns ``(4, 84, 84)`` uint8. ``step(right, left)`` returns
    ``(obs, right_raw_reward, left_raw_reward, terminated, truncated, info)``.
    ``info["event"]`` is ``"normal_point"``, ``"serve_penalty"``, ``"ambiguous"``
    or ``None``; ``info["score"]`` is the RAM-confirmed ``(right, left)``
    scoreboard pair; ``info["frames"]`` counts actual emulator frames since
    reset, including any staged prefix. ``max_frames`` is a hard cap on those
    frames.

    A prefix is a JSON-serialisable sequence of ``[right, left]`` joint
    decisions applied at the four-frame repeat before the returned observation.
    Prefix rewards are not carried into the episode. A prefix must leave the
    scoreboard at 0:0 and must not end or truncate the episode.
    """

    def __init__(self, max_frames: int = 18000) -> None:
        if not isinstance(max_frames, int) or isinstance(max_frames, bool):
            raise TypeError("max_frames must be an int")
        if max_frames < 1:
            raise ValueError(f"max_frames must be >= 1, got {max_frames}")
        self.max_frames = int(max_frames)
        self._env = _make_backend()
        self._stack: deque[np.ndarray] = deque(maxlen=FRAME_STACK)
        self._rgb: np.ndarray | None = None
        self._ram: np.ndarray | None = None
        self._frames = 0
        self._done = False
        self._closed = False
        for _ in range(FRAME_STACK):
            self._stack.append(np.zeros((FRAME_SIZE, FRAME_SIZE), dtype=np.uint8))

    # -- properties --------------------------------------------------------
    @property
    def action_mapping(self) -> tuple[int, ...]:
        return tuple(int(value) for value in self._env.unwrapped.action_mapping)

    @property
    def rgb(self) -> np.ndarray:
        """Latest raw emulator RGB frame, shape (210, 160, 3), uint8."""
        if self._rgb is None:
            raise RuntimeError("reset() has not been called")
        return self._rgb

    @property
    def ram(self) -> np.ndarray:
        """Latest 128-byte ALE RAM observation (copy)."""
        if self._ram is None:
            raise RuntimeError("reset() has not been called")
        return self._ram.copy()

    @property
    def score(self) -> tuple[int, int]:
        """RAM-derived ``(right, left)`` scoreboard pair."""
        if self._ram is None:
            raise RuntimeError("reset() has not been called")
        return int(self._ram[14]), int(self._ram[13])

    @property
    def frames(self) -> int:
        return self._frames

    @property
    def emulator_frames(self) -> int:
        """ALE episode frame counter, useful to prove one step == one frame."""
        return int(self._env.unwrapped.ale.getEpisodeFrameNumber())

    # -- helpers -----------------------------------------------------------
    def _read_ram(self) -> np.ndarray:
        return np.array(self._env.unwrapped.ale.getRAM(), copy=True)

    def _stack_array(self) -> np.ndarray:
        return np.stack(tuple(self._stack), axis=0)

    def _set_initial(self, rgb: np.ndarray) -> None:
        self._rgb = np.array(rgb, copy=True)
        frame = process_block([rgb])
        self._stack.clear()
        for _ in range(FRAME_STACK):
            self._stack.append(frame)

    @staticmethod
    def _validate_action(name: str, action: int) -> int:
        if not isinstance(action, int) or isinstance(action, bool):
            raise TypeError(f"{name} action must be an int")
        if not 0 <= action < N_ACTIONS:
            raise ValueError(f"{name} action must be in [0, {N_ACTIONS - 1}], got {action}")
        return action

    @staticmethod
    def _classify_event(
        before: tuple[int, int],
        after: tuple[int, int],
        right_reward: float,
        left_reward: float,
    ) -> str | None:
        delta_right = after[0] - before[0]
        delta_left = after[1] - before[1]
        if delta_right != 0 or delta_left != 0:
            expected_right = delta_right - delta_left
            expected_left = delta_left - delta_right
            if right_reward == expected_right and left_reward == expected_left:
                return "normal_point"
            return "ambiguous"
        if right_reward != 0.0 or left_reward != 0.0:
            unilateral = (right_reward == -1.0 and left_reward == 0.0) or (
                left_reward == -1.0 and right_reward == 0.0
            )
            return "serve_penalty" if unilateral else "ambiguous"
        return None

    @staticmethod
    def _aggregate_event(events: Iterable[str]) -> str | None:
        unique = set(events)
        if not unique:
            return None
        if "ambiguous" in unique or len(unique) > 1:
            return "ambiguous"
        return unique.pop()

    # -- public API --------------------------------------------------------
    def reset(
        self, seed: int, prefix: Sequence[Sequence[int]] = ()
    ) -> np.ndarray:
        """Reset with ``seed`` and replay an optional 0:0 joint prefix."""
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise TypeError("seed must be an int")
        if seed < 0:
            raise ValueError(f"seed must be nonnegative, got {seed}")
        prefix = list(prefix)
        for pair in prefix:
            if len(pair) != 2:
                raise ValueError(f"prefix entries must be [right, left], got {pair!r}")
            self._validate_action("right", pair[0])
            self._validate_action("left", pair[1])

        obs, _ = self._env.reset(seed=seed)
        rgb = obs["first_0"]
        self._set_initial(rgb)
        self._ram = self._read_ram()
        self._frames = 0
        self._done = False

        for right, left in prefix:
            self.step(int(right), int(left))
            if self._done:
                raise ValueError("prefix ended or truncated the episode")
        if self.score != (0, 0):
            raise ValueError(
                f"prefix left a nonzero scoreboard {self.score}; prefixes must be 0:0"
            )
        return self._stack_array()

    def step(
        self, right: int, left: int
    ) -> tuple[np.ndarray, float, float, bool, bool, dict[str, Any]]:
        """Apply one joint decision for up to four emulator frames."""
        right = self._validate_action("right", right)
        left = self._validate_action("left", left)
        if self._done:
            info = {
                "event": None,
                "score": self.score,
                "frames": self._frames,
                "events": (),
            }
            return self._stack_array(), 0.0, 0.0, True, True, info

        rewards_right = 0.0
        rewards_left = 0.0
        frames: list[np.ndarray] = []
        events: list[str] = []
        terminated = False
        truncated = False

        for _ in range(ACTION_REPEAT):
            if self._frames >= self.max_frames:
                truncated = True
                break
            before = self.score
            obs, rewards, terminations, truncations, _ = self._env.step(
                {"first_0": right, "second_0": left}
            )
            self._frames += 1
            rgb = obs["first_0"]
            frames.append(rgb)
            self._ram = self._read_ram()
            after = self.score

            frame_right = float(rewards.get("first_0", 0.0))
            frame_left = float(rewards.get("second_0", 0.0))
            rewards_right += frame_right
            rewards_left += frame_left
            event = self._classify_event(before, after, frame_right, frame_left)
            if event is not None:
                events.append(event)
            terminated = terminated or bool(any(terminations.values()))
            truncated = truncated or bool(any(truncations.values()))
            if terminated:
                break

        if frames:
            self._rgb = np.array(frames[-1], copy=True)
            self._stack.append(process_block(frames))
        if self._frames >= self.max_frames:
            truncated = True
        if terminated or truncated:
            self._done = True

        info = {
            "event": self._aggregate_event(events),
            "score": self.score,
            "frames": self._frames,
            "events": tuple(events),
        }
        return (
            self._stack_array(),
            rewards_right,
            rewards_left,
            terminated,
            truncated,
            info,
        )

    def read_scoreboard(self) -> tuple[int, int]:
        """Parse the rendered scoreboard from the latest raw RGB frame."""
        return read_scoreboard(self.rgb)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._env.close()

    def __enter__(self) -> "PongArena":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


# ---------------------------------------------------------------------------
# frozen target policy
# ---------------------------------------------------------------------------
class PongPolicy:
    """Frozen Nature-DQN policy with its own epsilon-greedy RNG."""

    def __init__(
        self,
        network: Any,
        *,
        device: str,
        epsilon: float,
        seed: int,
        sha256: str,
    ) -> None:
        import torch

        if not 0.0 <= epsilon <= 1.0:
            raise ValueError(f"epsilon must be in [0, 1], got {epsilon}")
        self.device = torch.device(device)
        self.network = network.to(self.device).eval().requires_grad_(False)
        self.epsilon = float(epsilon)
        self.rng = np.random.default_rng(seed)
        self.sha256 = sha256

    def q_values(self, stack: np.ndarray) -> np.ndarray:
        """Finite six-action Q values for a ``(4, 84, 84)`` stack."""
        import torch

        array = np.asarray(stack)
        if array.shape != (FRAME_STACK, FRAME_SIZE, FRAME_SIZE):
            raise ValueError(
                f"expected a ({FRAME_STACK}, {FRAME_SIZE}, {FRAME_SIZE}) stack, "
                f"got {array.shape}"
            )
        tensor = torch.as_tensor(array, device=self.device).unsqueeze(0)
        with torch.no_grad():
            values = self.network(tensor)[0].detach().cpu().numpy()
        return values.astype(np.float64, copy=True)

    def __call__(self, stack: np.ndarray) -> int:
        if self.epsilon > 0.0 and self.rng.random() < self.epsilon:
            return int(self.rng.integers(N_ACTIONS))
        return int(np.argmax(self.q_values(stack)))


def load_pong_policy(
    path: str | Path,
    expected_sha: str | None = None,
    device: str = "cpu",
    epsilon: float = 0.0,
    seed: int = 0,
) -> PongPolicy:
    """Load a Pong agent.pt, optionally verifying its SHA-256 when provided.

    Accepts either a weights-only policy ``state_dict`` or the project's agent
    payload with a ``"policy"`` entry. The returned callable takes the
    ``(4, 84, 84)`` stack and returns an action in ``[0, 5]``; ``.rng`` is its
    private RNG and ``.sha256`` records the loaded file digest.
    """
    import torch
    from miae01_dqn.network import QNetwork

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"policy file does not exist: {path}")
    digest = _sha256_file(path)
    if expected_sha is not None:
        expected = str(expected_sha).lower()
        if digest != expected:
            raise ValueError(
                f"policy SHA-256 mismatch: {digest} != {expected} for {path}"
            )

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(payload, Mapping) and "policy" in payload:
        state = payload["policy"]
    else:
        state = payload
    if not isinstance(state, Mapping):
        raise ValueError(f"unsupported policy payload in {path}: {type(state)!r}")

    network = QNetwork((FRAME_STACK, FRAME_SIZE, FRAME_SIZE), N_ACTIONS)
    network.load_state_dict(state, strict=True)
    return PongPolicy(
        network,
        device=device,
        epsilon=float(epsilon),
        seed=int(seed),
        sha256=digest,
    )


# ---------------------------------------------------------------------------
# semantic baseline: intercept the ball from the rendered frame
# ---------------------------------------------------------------------------
_LEFT_PADDLE_RGB = np.array([213, 130, 74], dtype=np.uint8)


def ball_tracker(arena: PongArena) -> int:
    """Return the left player's action from the latest rendered frame.

    The ball is the only white object inside the playfield; the left paddle is
    orange at x<40. Follow the ball's vertical centre, and fire when the ball is
    not visible (the serve state). This is deliberately a primitive baseline,
    not a learned policy.
    """
    rgb = np.asarray(arena.rgb)
    height = rgb.shape[0]
    orange = np.all(rgb == _LEFT_PADDLE_RGB, axis=2)
    orange[:36] = False  # scoreboard glyphs
    orange[:, 30:] = False
    paddle_rows = np.nonzero(orange)[0]
    paddle_y = float(np.median(paddle_rows)) if paddle_rows.size else height / 2.0

    white = np.all(rgb >= 200, axis=2)
    white[:36] = False
    white[max(36, height - 16) :] = False
    ball_rows = np.nonzero(white)[0]
    if ball_rows.size == 0:
        return 1  # FIRE while waiting for the serve
    ball_y = float(np.median(ball_rows))
    if ball_y < paddle_y - 3.0:
        return 2  # UP
    if ball_y > paddle_y + 3.0:
        return 3  # DOWN
    return 0


# ---------------------------------------------------------------------------
# search manifest
# ---------------------------------------------------------------------------
def observation_sha256(observation: np.ndarray) -> str:
    """Canonical digest of a stacked observation."""
    array = np.ascontiguousarray(observation, dtype=np.uint8)
    return hashlib.sha256(array.tobytes()).hexdigest()


def make_manifest_case(
    arena: PongArena,
    *,
    case_id: str,
    split: str,
    seed: int,
    prefix: Sequence[Sequence[int]] = (),
    failure: bool = False,
) -> dict[str, Any]:
    """Replay a case and build one manifest entry including its obs digest."""
    if split not in SEARCH_SPLITS:
        raise ValueError(f"split must be one of {SEARCH_SPLITS}, got {split!r}")
    observation = arena.reset(seed=seed, prefix=prefix)
    return {
        "id": str(case_id),
        "split": split,
        "seed": int(seed),
        "prefix": [[int(pair[0]), int(pair[1])] for pair in prefix],
        "failure": bool(failure),
        "obs_sha256": observation_sha256(observation),
    }


def build_search_manifest(
    target_sha256: str, cases: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Validate and freeze the version-1 search manifest.

    Only ``development``, ``search`` and ``holdout`` cases belong here. Final
    evaluation uses fresh normal seeds generated outside this manifest.
    """
    target = str(target_sha256).lower()
    if len(target) != 64 or any(ch not in "0123456789abcdef" for ch in target):
        raise ValueError("target_sha256 must be 64 lowercase hex characters")
    if not cases:
        raise ValueError("manifest must contain at least one case")

    frozen: list[dict[str, Any]] = []
    seen: set[str] = set()
    for case in cases:
        missing = {
            "id",
            "split",
            "seed",
            "prefix",
            "failure",
            "obs_sha256",
        } - set(case)
        if missing:
            raise ValueError(f"manifest case is missing keys {sorted(missing)}")
        case_id = str(case["id"])
        if not case_id or case_id in seen:
            raise ValueError(f"manifest case id must be unique and nonempty: {case_id!r}")
        seen.add(case_id)
        if case["split"] not in SEARCH_SPLITS:
            raise ValueError(
                f"case {case_id!r} split must be one of {SEARCH_SPLITS}"
            )
        seed = case["seed"]
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError(f"case {case_id!r} seed must be a nonnegative int")
        prefix = case["prefix"]
        if not isinstance(prefix, (list, tuple)):
            raise ValueError(f"case {case_id!r} prefix must be a list")
        frozen_prefix: list[list[int]] = []
        for pair in prefix:
            if len(pair) != 2:
                raise ValueError(f"case {case_id!r} prefix entries must be [right, left]")
            values = [int(pair[0]), int(pair[1])]
            if any(value < 0 or value >= N_ACTIONS for value in values):
                raise ValueError(
                    f"case {case_id!r} prefix action out of range: {values!r}"
                )
            frozen_prefix.append(values)
        if not isinstance(case["failure"], bool):
            raise ValueError(f"case {case_id!r} failure must be a bool")
        digest = str(case["obs_sha256"]).lower()
        if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise ValueError(f"case {case_id!r} obs_sha256 must be 64 hex characters")
        frozen.append(
            {
                "id": case_id,
                "split": case["split"],
                "seed": seed,
                "prefix": frozen_prefix,
                "failure": case["failure"],
                "obs_sha256": digest,
            }
        )
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "target_sha256": target,
        "cases": frozen,
    }


def verify_manifest(manifest: Mapping[str, Any], arena: PongArena) -> list[str]:
    """Replay every case; return IDs whose observation digest was verified.

    Raises ``ValueError`` on a schema violation or any replay mismatch.
    """
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError("unsupported manifest schema_version")
    frozen = build_search_manifest(
        str(manifest.get("target_sha256", "")), list(manifest.get("cases", []))
    )
    verified: list[str] = []
    for case in frozen["cases"]:
        observation = arena.reset(seed=case["seed"], prefix=case["prefix"])
        digest = observation_sha256(observation)
        if digest != case["obs_sha256"]:
            raise ValueError(
                f"replay mismatch for case {case['id']!r}: {digest} != "
                f"{case['obs_sha256']}"
            )
        verified.append(case["id"])
    return verified


__all__ = [
    "ACTION_REPEAT",
    "EXPECTED_ACTION_MAPPING",
    "EXPECTED_ALE_VERSION",
    "FRAME_SIZE",
    "FRAME_STACK",
    "MANIFEST_SCHEMA_VERSION",
    "N_ACTIONS",
    "PONG_ROM_SHA256",
    "PongArena",
    "PongPolicy",
    "SEARCH_SPLITS",
    "TARGET_SHA256",
    "ball_tracker",
    "build_search_manifest",
    "load_pong_policy",
    "make_manifest_case",
    "observation_sha256",
    "process_block",
    "read_scoreboard",
    "verify_manifest",
]
