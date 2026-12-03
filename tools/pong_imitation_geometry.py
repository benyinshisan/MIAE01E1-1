"""A learned Pong classifier over geometry extracted from native grayscale pixels."""

import torch
from torch import nn

from miae01_dqn.pong_arena import FRAME_SIZE, FRAME_STACK, N_ACTIONS

ARCHITECTURE = "pixel-geometry"
FIRST_ROW = 14
LAST_ROW = 77
FEATURES_PER_FRAME = 6
HIDDEN_UNITS = 64


def geometry_features(frames: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Measure paddle and ball contrast and vertical separation in each frame."""
    pixels = frames[:, :, FIRST_ROW:LAST_ROW].float()
    paddle = (pixels[..., 9] - 87).clamp(min=0, max=61)
    # The exposed court includes the area behind the paddles. A second signal
    # captures white pixels brighter than either paddle when the ball overlaps.
    court = torch.cat((pixels[..., :8], pixels[..., 11:73], pixels[..., 76:]), dim=-1)
    exposed_ball = (court.amax(dim=-1) - 87).clamp_min(0)
    overlap_ball = (pixels.amax(dim=-1) - 163).clamp_min(0)
    ball = torch.maximum(exposed_ball, overlap_ball)
    ball_strength = ball.amax(dim=-1)
    ball_mass = ball.sum(dim=-1)
    paddle_center = (paddle * rows).sum(dim=-1) / paddle.sum(dim=-1).clamp_min(1)
    ball_center = (ball * rows).sum(dim=-1) / ball_mass.clamp_min(1)
    relative_y = (ball_center - paddle_center) / 8
    features = torch.stack((
        ball_strength / 148,
        ball_mass / 444,
        paddle_center / 32,
        ball_center / 32,
        relative_y.clamp(-4, 4),
        (ball_strength / 148) * relative_y.clamp(-4, 4),
    ), dim=-1)
    return features.flatten(1)


class PixelGeometryNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("rows", torch.arange(LAST_ROW - FIRST_ROW, dtype=torch.float32), persistent=False)
        self.classifier = nn.Sequential(
            nn.Linear(FRAME_STACK * FEATURES_PER_FRAME, HIDDEN_UNITS),
            nn.ReLU(),
            nn.Linear(HIDDEN_UNITS, HIDDEN_UNITS),
            nn.ReLU(),
            nn.Linear(HIDDEN_UNITS, N_ACTIONS),
        )

    def forward(self, frames):
        return self.classifier(geometry_features(frames, self.rows))


def architecture_spec():
    return {
        "name": ARCHITECTURE,
        "module": "tools.pong_imitation_geometry.PixelGeometryNetwork",
        "input_shape": [FRAME_STACK, FRAME_SIZE, FRAME_SIZE],
        "actions": N_ACTIONS,
        "features_per_frame": FEATURES_PER_FRAME,
        "hidden_units": HIDDEN_UNITS,
    }
