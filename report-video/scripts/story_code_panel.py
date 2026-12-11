"""Shared code excerpts and indentation for the bilingual story deck."""
from __future__ import annotations

from html import escape

import numpy as np
from manim import DOWN, PI, RIGHT, UL, UR, AnimationGroup, Line, MarkupText, Rectangle, Text, Triangle, VGroup, smooth

from vscode_highlight import VSCODE_ARROW, VSCODE_LINE_BORDER, VSCODE_LINE_HL, tokenize_python_line


PANEL_COLORS = {"#565F89": "#94A0BD"}

ACTION_LINES = (
    "def act(self, obs, epsilon):",
    "    u = self.rng.random()",
    "    if u < epsilon:",
    "        return int(self.rng.integers(self.n_actions))",
    "    else:",
    "        return self.act_greedy(obs)",
    "",
    "def act_greedy(self, obs):",
    "    return int(self.q_values(obs).argmax())",
)

REPLAY_LINES = (
    "def push(self, obs, action, reward, next_obs, done):",
    "    pos = self._pos",
    "    self._obs[pos] = self._as_frame(obs, 'obs')",
    "    self._pos = (pos + 1) % self._capacity",
    "",
    "def sample(self, batch_size):",
    "    idx = self._rng.integers(self._pos, size=batch_size)",
    "    return self._obs[idx]  # observation field only",
    "",
    "# network.py: QNetwork.forward()",
    "def forward(self, x):",
    "    x = x.float() / 255.0",
    "    return self.q_head(self.features(x))",
)

UPDATE_LINES = (
    "def update(self):  # one nonterminal transition",
    "    q_next = self.target(next_obs).max()",
    "    y = reward + gamma * q_next",
    "    q_pred = self.policy(obs)[action]",
    "    delta = q_pred - y",
    "    loss = torch.nn.HuberLoss()(q_pred, y)",
    "    self.optimizer.zero_grad()",
    "    loss.backward()",
    "    self.optimizer.step()",
    "",
    "# trainer.py: Trainer.run(), after Agent.update()",
    "if updates % target_period == 0:",
    "    agent.sync_target()",
)


class CodePanel:
    def __init__(self, heading: str, lines: tuple[str, ...], step_rows: tuple[int, ...]):
        self.step_rows = step_rows
        self.bg = Rectangle(
            width=5.05, height=3.25, fill_color="#141620", fill_opacity=0.96,
            stroke_color="#3B4261", stroke_width=1,
        )
        self.hdr = Text(heading, font="Consolas", font_size=10.8, color="#A2AAC3")
        self.hdr.align_to(self.bg, UL).shift(RIGHT * 0.18 + DOWN * 0.1)
        self.rule = Line(
            self.bg.get_corner(UL) + DOWN * 0.31, self.bg.get_corner(UR) + DOWN * 0.31,
            color="#3B4261", stroke_width=0.9,
        )

        font = "Consolas"
        size = 11
        line_step = min(0.345, 2.58 / (len(lines) - 1))
        char_width = Text("MM", font=font, font_size=size).width - Text("M", font=font, font_size=size).width
        rows = {}
        for index, line in enumerate(lines):
            source = line.lstrip(" ")
            if not source:
                continue
            indent = len(line) - len(source)
            markup = "".join(
                f'<span foreground="{PANEL_COLORS.get(color, color)}">{escape(token)}</span>'
                for token, color in tokenize_python_line(source)
            )
            row = MarkupText(markup, font=font, font_size=size, disable_ligatures=True).set_z_index(1)
            rows[index] = (indent, row)

        # Manim trims space from each text object's bounding box. Apply the
        # leading columns geometrically after fitting all rows at one scale.
        max_width = max(indent * char_width + row.width for indent, row in rows.values())
        max_height = max(row.height for _, row in rows.values())
        scale = min(1, (self.bg.width - 0.55) / max_width, line_step * 0.77 / max_height)
        left = self.bg.get_left()[0] + 0.24
        top = self.bg.get_top()[1] - 0.48
        self.code_mobs = []
        self.rows = {}
        for index, (indent, row) in rows.items():
            row.scale(scale)
            row.move_to([left + indent * char_width * scale + row.width / 2, top - index * line_step, 0])
            self.rows[index] = row
            self.code_mobs.append(row)

        first_y = self.rows[0].get_y()
        self.hl_bar = Rectangle(
            width=self.bg.width - 0.04, height=line_step * 0.94, fill_color=VSCODE_LINE_HL,
            fill_opacity=0.40, stroke_color=VSCODE_LINE_BORDER, stroke_width=0.9,
        ).set_y(first_y)
        self.arrow = Triangle(fill_color=VSCODE_ARROW, fill_opacity=1, stroke_width=0)
        self.arrow.scale(0.05).rotate(-PI / 2).move_to([self.bg.get_left()[0] + 0.11, first_y, 0])
        self.group = VGroup(self.bg, self.hdr, self.rule, self.hl_bar, *self.code_mobs, self.arrow)

    def value_origin(self, step: int) -> np.ndarray:
        row = self.rows[self.step_rows[step]]
        x = min(row.get_right()[0] + 0.42, self.bg.get_right()[0] - 0.32)
        return np.array([x, row.get_y(), 0])

    def step_to(self, step: int) -> AnimationGroup:
        y = self.rows[self.step_rows[step]].get_y()
        return AnimationGroup(self.hl_bar.animate.set_y(y), self.arrow.animate.set_y(y), rate_func=smooth)
