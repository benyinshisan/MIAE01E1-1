"""3Blue1Brown Master Style — Parallel Pong & Causal Fork Flow (TokyoNight 1080p60).

Follows manim-3b1b-codeflow + HANDOFF Section 4 Redlines:
- 1-to-1 variable binding: state0, env[k], macro[k], act[k], shifts, reversals
- Zero exaggerated wording (no 'Fooling/hijacking'): shows 64 same-state causal forks
- 61–64 / 64 action shifts + 14 / 5 / 45 net point reversals across legal macros
"""
from __future__ import annotations

import html
import sys
from pathlib import Path

from manim import *
from manim_themes.manim_theme import apply_theme

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from vscode_highlight import (
    VSCODE_ARROW,
    VSCODE_LINE_BORDER,
    VSCODE_LINE_HL,
    tokenize_python_line,
)

BG_COLOR = "#1A1B26"
PANEL_BG = "#141620"
PANEL_BD = "#3B4261"

TEAL_0 = "#243559"
TEAL_1 = "#2E4C80"
TEAL_2 = "#2F6C94"
TEAL_3 = "#2A858C"
TEAL_HI = "#256E5E"
TEAL_ACC = "#7DCFFF"
TEAL_DIM = "#202436"

C_WHITE = "#C0CAF5"
C_MUTED = "#7882A4"
C_GREEN = "#9ECE6A"
C_YELLOW = "#FFD447"
C_RED = "#F7768E"
C_PURPLE = "#BB9AF7"

SERIF = "DejaVu Serif"
MONO = "Liberation Mono"

PSEUDO_LINES = [
    "s0 = save_emulator_state()",
    "for k in range(64):  # parallel",
    "    env[k].restore(s0)",
    "    env[k].left_step(macro[k])",
    "    act[k] = dqn.act(env[k].obs)",
    "shifts = sum(act != base_act)",
    "reversals = net_points(macro)",
]


def make_pseudo_line(code: str, font_size: float = 11.0) -> MarkupText:
    parts = []
    for chunk, hex_col in tokenize_python_line(code):
        if not chunk:
            continue
        parts.append(f'<span foreground="{hex_col}">{html.escape(chunk)}</span>')
    return MarkupText("".join(parts), font=MONO, font_size=font_size, disable_ligatures=True)


class FlatPseudocodeBlock:
    def __init__(self, filename: str, lines: list[str], width: float = 5.05, height: float = 3.25):
        self.bg = Rectangle(
            width=width, height=height,
            fill_color=PANEL_BG, fill_opacity=0.96,
            stroke_color=PANEL_BD, stroke_width=1.0,
        )
        self.hdr = Text(filename, font=MONO, font_size=10.8, color=C_MUTED)
        self.hdr.align_to(self.bg, UL).shift(RIGHT * 0.18 + DOWN * 0.10)
        self.rule = Line(
            self.bg.get_corner(UL) + DOWN * 0.31,
            self.bg.get_corner(UR) + DOWN * 0.31,
            color=PANEL_BD, stroke_width=0.9,
        )

        self.code_mobs: list[MarkupText] = []
        self.row_ys: list[float] = []
        line_step = 0.38
        top_y = self.bg.get_top()[1] - 0.56
        left_x = self.bg.get_left()[0] + 0.24

        for i, src in enumerate(lines):
            y = top_y - i * line_step
            self.row_ys.append(y)
            m = make_pseudo_line(src, font_size=10.8)
            max_w = width - 0.36
            if m.width > max_w:
                m.scale(max_w / m.width)
            m.move_to([left_x + m.width / 2.0, y, 0])
            self.code_mobs.append(m)

        self.hl_bar = Rectangle(
            width=width - 0.04, height=line_step * 0.88,
            fill_color=VSCODE_LINE_HL, fill_opacity=0.40,
            stroke_color=VSCODE_LINE_BORDER, stroke_width=0.9,
        )
        self.arrow = (
            Triangle(fill_color=VSCODE_ARROW, fill_opacity=1.0, stroke_width=0)
            .scale(0.056)
            .rotate(-PI / 2)
        )
        self.hl_bar.move_to([self.bg.get_center()[0], self.row_ys[0], 0])
        self.arrow.move_to([self.bg.get_left()[0] + 0.11, self.row_ys[0], 0])
        self.group = VGroup(self.bg, self.hdr, self.rule, self.hl_bar, *self.code_mobs, self.arrow)

    def step_to(self, idx: int) -> AnimationGroup:
        y = self.code_mobs[idx].get_center()[1]
        return AnimationGroup(
            self.hl_bar.animate.set_y(y),
            self.arrow.animate.set_y(y),
            rate_func=smooth,
        )


class ThreeB1BParallelPongFlow(Scene):
    def setup(self):
        apply_theme(
            manim_scene=self,
            theme_name="TokyoNight",
            themes_dir="/tmp/manim_themes_cache",
            skip_default_constructor_adjustment=True,
        )

    def construct(self):
        self.camera.background_color = BG_COLOR

        # ── Top-Left Title ───────────────────────────────────────────────
        title = MarkupText(
            "Parallel Pong:  64 Same-State Causal Forks",
            font=SERIF, font_size=26.5, color=C_WHITE,
        ).move_to([-2.70, 3.36, 0])

        # ── Top-Right Code Block ─────────────────────────────────────────
        code = FlatPseudocodeBlock("parallel_pong.py", PSEUDO_LINES, width=5.05, height=3.25)
        code.group.move_to([4.18, 2.02, 0])

        # ── Bottom-Right Zoomed Single Fork Comparison ───────────────────
        pong_w, pong_h = 5.05, 2.15
        pong_c = np.array([4.18, -2.02, 0.0])
        pong_box = Rectangle(
            width=pong_w, height=pong_h,
            fill_color=PANEL_BG, fill_opacity=0.95,
            stroke_color=PANEL_BD, stroke_width=1.0,
        ).move_to(pong_c)
        net = DashedLine(
            pong_c + UP * (pong_h / 2 - 0.12),
            pong_c + DOWN * (pong_h / 2 - 0.12),
            dash_length=0.11, color=PANEL_BD, stroke_width=1.1,
        )
        # Left paddle: Ghost base vs Active macro[k]
        opp_base = Rectangle(
            width=0.10, height=0.46,
            fill_color="#565F89", fill_opacity=0.45,
            stroke_color=C_MUTED, stroke_width=0.9,
        ).move_to(pong_c + LEFT * 2.10 + UP * 0.15)
        opp_macro = Rectangle(
            width=0.10, height=0.46,
            fill_color=C_GREEN, fill_opacity=0.95,
            stroke_width=0,
        ).move_to(pong_c + LEFT * 2.10 + UP * 0.15)

        ai_pad = Rectangle(
            width=0.11, height=0.46,
            fill_color=TEAL_ACC, fill_opacity=1.0, stroke_width=0,
        ).move_to(pong_c + RIGHT * 2.10)
        ball = Dot(pong_c + np.array([0.40, 0.05, 0.0]), radius=0.068, color=C_WHITE)
        pong_cap = MarkupText(
            "Identical ball · Left <i>macro</i>[<i>k</i>] flips Right <i>act</i>[<i>k</i>]",
            font=SERIF, font_size=12.6, color=C_MUTED,
        ).next_to(pong_box, DOWN, buff=0.14)
        pong_group = VGroup(pong_box, net, opp_base, opp_macro, ai_pad, ball, pong_cap)

        # ── Left Stage Top: Root State s0 -> 8x8 = 64 Parallel Mini Envs ──
        s0_box = VGroup(
            Rectangle(width=1.85, height=1.22, fill_color=TEAL_0, fill_opacity=0.92, stroke_color=TEAL_ACC, stroke_width=1.8),
            MarkupText("<i>s</i><sub>0</sub>", font=SERIF, font_size=22.0, color=TEAL_ACC),
            Text("Saved RAM State", font=MONO, font_size=9.2, color=C_MUTED).shift(DOWN * 0.36),
        )
        s0_box[1].shift(UP * 0.14)
        s0_box.move_to([-5.65, 0.90, 0])

        # 8x8 = 64 mini Pong tiles representing env[0..63]
        grid_c = np.array([-1.55, 0.90, 0.0])
        tiles: list[Rectangle] = []
        # 62 shifted (yellow/red), 2 unshifted (muted) -> matches 61-64 / 64 range
        unshifted_ids = {19, 44}
        for r in range(8):
            for c in range(8):
                idx = r * 8 + c
                tx = grid_c[0] + (c - 3.5) * 0.56
                ty = grid_c[1] + (3.5 - r) * 0.38
                tile = Rectangle(
                    width=0.48, height=0.31,
                    fill_color=PANEL_BG, fill_opacity=0.92,
                    stroke_color=PANEL_BD, stroke_width=0.8,
                ).move_to([tx, ty, 0])
                tiles.append(tile)
        grid_grp = VGroup(*tiles)
        grid_lbl = MarkupText(
            "64 Parallel Forks (<i>k</i> = 0 … 63)", font=SERIF, font_size=13.5, color=C_WHITE,
        ).move_to([grid_c[0], 2.66, 0])

        # ── Bottom-Left Outcome Bar: 14 / 5 / 45 Net Reversals ───────────
        rev_title = MarkupText(
            "Action Shifts: <span foreground=\"#FFD447\"><b>62 / 64</b></span> (range 61–64)   ·   8-Step Net Point Reversals:",
            font=SERIF, font_size=13.0, color=C_WHITE,
        ).move_to([-2.70, -1.35, 0])

        bar_total_w = 7.40
        bar_y = -2.02
        bar_x0 = -6.40
        # 14 / 64 (+Left), 5 / 64 (Tie), 45 / 64 (-Right)
        w_win = bar_total_w * (14.0 / 64.0)
        w_tie = bar_total_w * (5.0 / 64.0)
        w_loss = bar_total_w * (45.0 / 64.0)

        seg_win = Rectangle(width=w_win, height=0.52, fill_color=C_GREEN, fill_opacity=0.88, stroke_color=C_WHITE, stroke_width=1.0).move_to(
            [bar_x0 + w_win / 2, bar_y, 0]
        )
        seg_tie = Rectangle(width=w_tie, height=0.52, fill_color=C_MUTED, fill_opacity=0.75, stroke_color=C_WHITE, stroke_width=1.0).move_to(
            [bar_x0 + w_win + w_tie / 2, bar_y, 0]
        )
        seg_loss = Rectangle(width=w_loss, height=0.52, fill_color=C_RED, fill_opacity=0.85, stroke_color=C_WHITE, stroke_width=1.0).move_to(
            [bar_x0 + w_win + w_tie + w_loss / 2, bar_y, 0]
        )
        lbl_win = Text("14 Left", font=MONO, font_size=11.0, color="#141620", weight=BOLD).move_to(seg_win)
        lbl_tie = Text("5", font=MONO, font_size=10.5, color="#141620", weight=BOLD).move_to(seg_tie)
        lbl_loss = Text("45 Right (DQN)", font=MONO, font_size=11.5, color="#141620", weight=BOLD).move_to(seg_loss)

        causal_note = MarkupText(
            "Causal Isolation: <i>P</i>(<i>act</i> | <i>s</i><sub>0</sub>, <i>macro</i>) shifts before ball paths diverge",
            font=SERIF, font_size=13.0, color=TEAL_ACC,
        ).move_to([-2.70, -2.76, 0])

        # ==================================================================
        # ACT 0: Progressive Disclosure Entrance
        # ==================================================================
        self.play(
            Write(title, run_time=0.75, rate_func=smooth),
            FadeIn(code.bg, code.hdr, code.hl_bar, code.arrow),
            Create(code.rule),
            LaggedStart(*[FadeIn(cm, shift=RIGHT * 0.10) for cm in code.code_mobs], lag_ratio=0.04, run_time=0.65),
            FadeIn(pong_group),
        )

        # ==================================================================
        # STEP 1: Line 0 -> Save s0
        # ==================================================================
        self.play(
            code.step_to(0),
            FadeIn(s0_box, scale=0.94),
            run_time=0.55,
            rate_func=smooth,
        )
        self.play(Flash(s0_box.get_center(), color=TEAL_ACC, line_length=0.16, flash_radius=0.22, run_time=0.30))

        # ==================================================================
        # STEP 2 & 3: Line 1 & 2 -> Parallel Restore s0 into 64 Envs
        # ==================================================================
        self.play(
            code.step_to(1),
            FadeIn(grid_lbl),
            run_time=0.35,
            rate_func=smooth,
        )
        self.play(
            code.step_to(2),
            LaggedStart(
                *[TransformFromCopy(s0_box[0], tile, path_arc=-0.18) for tile in tiles],
                lag_ratio=0.012,
                run_time=1.05,
                rate_func=smooth,
            ),
        )

        # ==================================================================
        # STEP 4: Line 3 -> Left Paddle executes 8-step legal macro[k]
        # ==================================================================
        self.play(
            code.step_to(3),
            opp_macro.animate.shift(DOWN * 0.56),
            *[tile.animate.set_stroke(TEAL_ACC, width=1.1).set_fill(TEAL_1, opacity=0.85) for tile in tiles],
            run_time=0.72,
            rate_func=smooth,
        )

        # ==================================================================
        # STEP 5 & 6: Line 4 & 5 -> dqn.act() -> 61-64 / 64 Action Shifts
        # ==================================================================
        self.play(code.step_to(4), run_time=0.35, rate_func=smooth)
        shift_anims = []
        for idx, tile in enumerate(tiles):
            if idx not in unshifted_ids:
                shift_anims.append(tile.animate.set_fill(C_YELLOW, opacity=0.82).set_stroke(C_WHITE, width=1.2))
            else:
                shift_anims.append(tile.animate.set_fill(TEAL_DIM, opacity=0.55).set_stroke(C_MUTED, width=0.8))

        self.play(
            code.step_to(5),
            LaggedStart(*shift_anims, lag_ratio=0.008, run_time=0.85, rate_func=smooth),
            ai_pad.animate.shift(DOWN * 0.42).set_fill(C_YELLOW),
            run_time=0.85,
            rate_func=smooth,
        )

        # ==================================================================
        # STEP 7: Line 6 -> 14 / 5 / 45 Net Reversals
        # ==================================================================
        self.play(
            code.step_to(6),
            FadeIn(rev_title),
            GrowFromEdge(seg_win, LEFT, rate_func=rush_from),
            GrowFromEdge(seg_tie, LEFT, rate_func=rush_from),
            GrowFromEdge(seg_loss, LEFT, rate_func=rush_from),
            FadeIn(lbl_win, lbl_tie, lbl_loss, causal_note),
            run_time=0.95,
            rate_func=smooth,
        )
        self.wait(0.95)
