"""Native-resolution row-projection classifier for Pong behaviour cloning.

The default Nature Q-network pools an 84x84 frame with stride 4/2, which erases
the tiny ball and paddle positions that separate a left waiting serve from a
rally.  This module keeps that spatial information with a fixed, non-learned
``max`` projection of the native gray frame down each column band:

* left paddle      columns ``7:11``
* playfield centre columns ``11:73``
* right paddle     columns ``73:76``

Only rows ``14:77`` are kept (scoreboard and border excluded).  For every
frame in the 4-frame stack the band is reduced with a column-wise max (an
intensity-normalised pixel value in ``[0, 1]``) to one value per row, giving
``4 * 3 * 63 = 756`` features.  A compact MLP maps those features to six
logits; action selection is always the learned argmax (or the caller's
epsilon exploration).  No thresholds, phase flags, RAM, RGB or teacher access
is used at inference.

``agent.pt`` for this architecture is a plain CPU ``state_dict`` exactly like
the default checkpoint; load it with :func:`load_native_policy`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import torch
import torch.nn as nn

from miae01_dqn.pong_arena import PongPolicy, load_pong_policy
from miae01_dqn.pong_failure_search import sha256_file
from tools.pong_imitation_geometry import PixelGeometryNetwork

ARCHITECTURE = "native-row"
FRAME_STACK = 4
FRAME_SIZE = 84
N_ACTIONS = 6
ROW_SLICE = (14, 77)
COLUMN_BANDS = ((7, 11), (11, 73), (73, 76))
ROWS = ROW_SLICE[1] - ROW_SLICE[0]
FEATURE_DIM = FRAME_STACK * len(COLUMN_BANDS) * ROWS
OBS_SHAPE = (FRAME_STACK, FRAME_SIZE, FRAME_SIZE)
DEFAULT_HIDDEN_DIM = 128


def architecture_spec() -> dict[str, object]:
    """Describe the fixed feature transform and learned head."""
    return {
        "name": ARCHITECTURE,
        "module": "tools.pong_imitation_native.NativeRowNetwork",
        "input_shape": list(OBS_SHAPE),
        "actions": N_ACTIONS,
        "row_slice": list(ROW_SLICE),
        "column_bands": [list(band) for band in COLUMN_BANDS],
        "projection": "max_brightness_over_band_columns_divided_by_255",
        "feature_dim": FEATURE_DIM,
        "head": f"mlp {FEATURE_DIM}->{DEFAULT_HIDDEN_DIM}->{N_ACTIONS}",
    }


def row_projection_features(frames: torch.Tensor) -> torch.Tensor:
    """Map ``(N, 4, 84, 84)`` uint8/int frames to ``(N, FEATURE_DIM)``.

    The transform is fixed and differentiable only through the values; the
    bands and rows never change.
    """
    if frames.ndim != 4 or tuple(frames.shape[1:]) != OBS_SHAPE:
        raise ValueError(
            f"expected frames of shape (N, {FRAME_STACK}, {FRAME_SIZE}, "
            f"{FRAME_SIZE}), got {tuple(frames.shape)}"
        )
    intensity = frames.to(dtype=torch.float32) / 255.0
    cropped = intensity[:, :, ROW_SLICE[0]:ROW_SLICE[1], :]
    parts = [
        cropped[:, :, :, start:stop].amax(dim=3)
        for start, stop in COLUMN_BANDS
    ]
    return torch.cat(parts, dim=2).reshape(frames.shape[0], FEATURE_DIM)


class NativeRowNetwork(nn.Module):
    """Fixed native row projection followed by a compact learned classifier."""

    def __init__(
        self,
        obs_shape: tuple[int, int, int] = OBS_SHAPE,
        n_actions: int = N_ACTIONS,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
    ) -> None:
        super().__init__()
        if tuple(obs_shape) != OBS_SHAPE:
            raise ValueError(
                f"native-row architecture requires input {OBS_SHAPE}, "
                f"got {tuple(obs_shape)}"
            )
        if int(n_actions) != N_ACTIONS:
            raise ValueError(
                f"native-row architecture requires {N_ACTIONS} actions, "
                f"got {n_actions}"
            )
        self.obs_shape = tuple(obs_shape)
        self.n_actions = int(n_actions)
        self.hidden_dim = int(hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(FEATURE_DIM, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.n_actions),
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.classifier(row_projection_features(frames))


def load_native_policy(
    path: str | Path,
    expected_sha: str | None = None,
    device: str = "cpu",
    epsilon: float = 0.0,
    seed: int = 0,
) -> PongPolicy:
    """Load a standalone native-row ``agent.pt`` as a callable policy.

    The checkpoint is a plain CPU ``state_dict``.  When ``expected_sha`` is
    given the file digest is verified first; the same digest is exposed on the
    returned :class:`miae01_dqn.pong_arena.PongPolicy`'s ``sha256`` attribute.
    """
    return load_imitation_policy(path, expected_sha, device=device, epsilon=epsilon, seed=seed,
                                 architecture="native-row")


def load_imitation_policy(path, expected_sha=None, *, architecture, device="cpu", epsilon=0.0, seed=0):
    if architecture == "nature":
        return load_pong_policy(path, expected_sha, device=device, epsilon=epsilon, seed=seed)
    networks = {"native-row": NativeRowNetwork, "pixel-geometry": PixelGeometryNetwork}
    if architecture not in networks:
        raise ValueError(f"unknown imitation architecture {architecture!r}")
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"policy file does not exist: {path}")
    digest = sha256_file(path)
    if expected_sha is not None and digest != str(expected_sha).lower():
        raise ValueError(
            f"policy SHA-256 mismatch: {digest} != {expected_sha} for {path}"
        )

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(payload, Mapping) and "policy" in payload:
        state = payload["policy"]
    else:
        state = payload
    if not isinstance(state, Mapping):
        raise ValueError(f"unsupported policy payload in {path}: {type(state)!r}")

    network = networks[architecture]()
    network.load_state_dict(state, strict=True)
    return PongPolicy(
        network,
        device=device,
        epsilon=epsilon,
        seed=seed,
        sha256=digest,
    )
