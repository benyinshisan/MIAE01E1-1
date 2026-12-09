"""Authentic 3Blue1Brown Flat Style: Epsilon-Greedy Action Selection.

Visual language modeled directly on Grant Sanderson's flat probability-strip aesthetic:
- Pure #000000 black canvas, zero dashboard cards or rounded UI chrome.
- Crisp [0.0, 1.0] NumberLine with classic serif ticks & labels.
- Two-tier flat hairline-bordered probability strips in a harmonious deep-blue -> teal -> mint
  gradient, dimming non-selected intervals and lighting up the chosen interval with a curly brace.
- Minimal flat VS Code Dark+ pseudocode in the top-right corner (syntax-highlighted, no heavy chrome).
- Minimal flat-line Pong schematic in the bottom-right corner on pure black.
"""
from __future__ import annotations

import html
import sys
from pathlib import Path

from manim import *

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from vscode_highlight import (
    VSCODE_ARROW,
    VSCODE_LINE_BORDER,
    VSCODE_LINE_HL,
    tokenize_python_line,
)

# Authentic 3b1b flat palette (from reference screenshot)
BG_BLACK = "#000000"
TEAL_0 = "#0B4F6C"   # deep ocean blue
TEAL_1 = "#117292"   # mid blue-teal
TEAL_2 = "#1895A3"   # balanced teal
TEAL_3 = "#20B49B"   # bright sea-mint
TEAL_HI = "#2ED6A8"  # luminous active mint
TEAL_DIM = "#0E2D36" # dimmed inactive context

C_WHITE = "#F5F5F5"
C_MUTED = "#8E99A8"
C_GOLD = "#F4D03F"

SERIF = "DejaVu Serif"

PSEUDO_LINES = [
    "eps = decay(step)       # 1.0 -> 0.05",
    "u = random(0, 1)",
    "if u < eps:             # explore",
    "    return random_action()",
    "else:                   # exploit",
    "    return argmax Q(s, a)",
]


def make_pseudo_line(code: str, font_size: float = 12.6) -> MarkupText:
    parts = []
    for chunk, hex_col in tokenize_python_line(code):
        if not chunk:
            continue
        parts.append(f'<span foreground="{hex_col}">{html.escape(chunk)}</span>')
    return MarkupText(
        "".join(parts),
        font="Liberation Mono",
        font_size=font_size,
        disable_ligatures=True,
    )


def make_curly_brace(x0: float, x1: float, y: float, depth: float = 0.22, color: str = C_WHITE) -> VGroup:
    """Crisp flat vector downward-pointing curly brace (zero LaTeX dependency)."""
    xm = (x0 + x1) / 2.0
    w = abs(x1 - x0)
    r = min(0.18, w * 0.14)
    y_mid = y - depth * 0.48
    y_tip = y - depth

    # Left half: (x0, y) -> shoulder -> (xm, y_tip)
    c1 = CubicBezier(
        [x0, y, 0],
        [x0, y_mid, 0],
        [x0 + r, y_mid, 0],
        [x0 + 2 * r, y_mid, 0],
        color=color, stroke_width=1.8,
    )
    l_line = Line([x0 + 2 * r, y_mid, 0], [xm - r, y_mid, 0], color=color, stroke_width=1.8)
    c2 = CubicBezier(
        [xm - r, y_mid, 0],
        [xm - r * 0.2, y_mid, 0],
        [xm, y_mid, 0],
        [xm, y_tip, 0],
        color=color, stroke_width=1.8,
    )
    # Right half: mirror
    c3 = CubicBezier(
        [xm, y_tip, 0],
        [xm, y_mid, 0],
        [xm + r * 0.2, y_mid, 0],
        [xm + r, y_mid, 0],
        color=color, stroke_width=1.8,
    )
    r_line = Line([xm + r, y_mid, 0], [x1 - 2 * r, y_mid, 0], color=color, stroke_width=1.8)
    c4 = CubicBezier(
        [x1 - 2 * r, y_mid, 0],
        [x1 - r, y_mid, 0],
        [x1, y_mid, 0],
        [x1, y, 0],
        color=color, stroke_width=1.8,
    )
    if (xm - r) > (x0 + 2 * r):
        return VGroup(c1, l_line, c2, c3, r_line, c4)
    # Compact brace when span is narrow
    left_b = CubicBezier(
        [x0, y, 0], [x0, y_tip * 0.4 + y * 0.6, 0], [xm, y_mid, 0], [xm, y_tip, 0],
        color=color, stroke_width=1.8,
    )
    right_b = CubicBezier(
        [xm, y_tip, 0], [xm, y_mid, 0], [x1, y_tip * 0.4 + y * 0.6, 0], [x1, y, 0],
        color=color, stroke_width=1.8,
    )
    return VGroup(left_b, right_b)


class FlatPseudocodeBlock:
    """Minimal flat VS Code Dark+ pseudocode block (no rounded card/window chrome)."""

    def __init__(self, filename: str, lines: list[str], width: float = 4.65, height: float = 2.75):
        self.bg = Rectangle(
            width=width,
            height=height,
            fill_color="#0D1014",
            fill_opacity=0.95,
            stroke_color="#2A323D",
            stroke_width=1.0,
        )
        hdr = Text(filename, font="Liberation Mono", font_size=11.0, color=C_MUTED)
        hdr.align_to(self.bg, UL).shift(RIGHT * 0.18 + DOWN * 0.12)
        rule = Line(
            self.bg.get_corner(UL) + DOWN * 0.34,
            self.bg.get_corner(UR) + DOWN * 0.34,
            color="#222933",
            stroke_width=0.9,
        )

        self.code_mobs: list[MarkupText] = []
        self.row_ys: list[float] = []
        line_step = 0.38
        top_y = self.bg.get_top()[1] - 0.58
        left_x = self.bg.get_left()[0] + 0.26

        for i, src in enumerate(lines):
            y = top_y - i * line_step
            self.row_ys.append(y)
            m = make_pseudo_line(src, font_size=12.2)
            max_w = width - 0.38
            if m.width > max_w:
                m.scale(max_w / m.width)
            m.move_to([left_x + m.width / 2.0, y, 0])
            self.code_mobs.append(m)

        self.hl_bar = Rectangle(
            width=width - 0.04,
            height=line_step * 0.86,
            fill_color=VSCODE_LINE_HL,
            fill_opacity=0.40,
            stroke_color=VSCODE_LINE_BORDER,
            stroke_width=0.9,
        )
        self.arrow = (
            Triangle(fill_color=VSCODE_ARROW, fill_opacity=1.0, stroke_width=0)
            .scale(0.062)
            .rotate(-PI / 2)
        )
        self.hl_bar.move_to([self.bg.get_center()[0], self.row_ys[0], 0])
        self.arrow.move_to([self.bg.get_left()[0] + 0.12, self.row_ys[0], 0])

        self.group = VGroup(self.bg, hdr, rule, self.hl_bar, *self.code_mobs, self.arrow)

    def step_to(self, idx: int) -> AnimationGroup:
        y = self.code_mobs[idx].get_center()[1]
        return AnimationGroup(
            self.hl_bar.animate.set_y(y),
            self.arrow.animate.set_y(y),
            run_time=0.45,
        )


def ease_out_cubic(t: float) -> float:
    return 1.0 - (1.0 - t) ** 3


class Flat3b1bSelectAction(Scene):
    def construct(self):
        self.camera.background_color = BG_BLACK

        # ── Top Serif Math Title (pure 3b1b look on #000000) ──────────────
        title = MarkupText(
            '<i>P</i>(<i>a</i> | <i>s</i>)  via  <i>ε</i>-Greedy',
            font=SERIF,
            font_size=28,
            color=C_WHITE,
        ).to_edge(UP, buff=0.38).shift(LEFT * 2.55)

        # ── Top-Right Minimal Flat Pseudocode ─────────────────────────────
        code_block = FlatPseudocodeBlock("select_action.py", PSEUDO_LINES)
        code_block.group.to_edge(UP, buff=0.32).to_edge(RIGHT, buff=0.38)

        # ── Bottom-Right Minimal Flat-Line Pong Schematic ─────────────────
        pong_w, pong_h = 4.65, 2.20
        pong_c = np.array([code_block.group.get_center()[0], -2.02, 0.0])
        pong_border = Rectangle(
            width=pong_w, height=pong_h,
            fill_opacity=0.0, stroke_color="#2A323D", stroke_width=1.0,
        ).move_to(pong_c)
        pong_net = DashedLine(
            pong_c + UP * (pong_h / 2 - 0.12),
            pong_c + DOWN * (pong_h / 2 - 0.12),
            color="#2D3744", stroke_width=1.1, dash_length=0.10,
        )
        opp_pad = Rectangle(
            width=0.09, height=0.46,
            fill_color="#4A5568", fill_opacity=0.85, stroke_width=0,
        ).move_to(pong_c + np.array([-1.95, 0.16, 0]))

        ai_pad_base = pong_c + np.array([1.95, -0.06, 0])
        ai_pad = Rectangle(
            width=0.10, height=0.46,
            fill_color=TEAL_3, fill_opacity=1.0, stroke_color=C_WHITE, stroke_width=0.9,
        ).move_to(ai_pad_base)

        ball_start = pong_c + np.array([-0.55, 0.14, 0])
        ball = Dot(ball_start, radius=0.065, color=C_WHITE)
        pong_caption = Text(
            "Pong environment response", font=SERIF, font_size=13.5, color=C_MUTED,
        ).next_to(pong_border, DOWN, buff=0.16)
        pong_group = VGroup(pong_border, pong_net, opp_pad, ai_pad, ball, pong_caption)

        # ── Left Area (~62% width): Pure Flat NumberLine + Stacked Strips ─
        strip_w = 8.10
        strip_cx = -2.55
        strip_left = strip_cx - strip_w / 2
        strip_right = strip_cx + strip_w / 2

        nline_y = 1.62
        axis_line = Line(
            [strip_left - 0.18, nline_y, 0],
            [strip_right + 0.18, nline_y, 0],
            color="#D0D7E2", stroke_width=1.3,
        )
        nline_group = VGroup(axis_line)
        for k in range(11):
            val = k / 10.0
            tx = strip_left + val * strip_w
            is_major = (k % 5 == 0)
            th = 0.11 if is_major else 0.075
            tick = Line([tx, nline_y - th, 0], [tx, nline_y + th, 0], color="#D0D7E2", stroke_width=1.2)
            lbl = Text(
                f"{val:.1f}", font=SERIF, font_size=12.5, color="#D8DEE9",
            ).move_to([tx, nline_y + 0.28, 0])
            nline_group.add(tick, lbl)

        # Trackers for smooth flat animation
        eps_val = ValueTracker(0.80)
        dart_u = ValueTracker(0.45)
        active_mode = ValueTracker(0.0)  # 0=neutral, 1=explore DOWN, 2=exploit UP

        row1_y = 0.72
        row2_y = 0.02
        row_h = 0.54

        sub_names = ["NOOP", "FIRE", "UP", "DOWN"]
        sub_cols = [TEAL_0, TEAL_1, TEAL_2, TEAL_3]

        def build_flat_strips():
            eps = float(np.clip(eps_val.get_value(), 0.05, 0.95))
            mode = int(round(active_mode.get_value()))
            exp_w = strip_w * eps
            gre_w = strip_w * (1.0 - eps)
            g = VGroup()

            # Row 1: Explore [0, eps] vs Exploit [eps, 1]
            exp_fill = TEAL_2 if mode == 1 else (TEAL_DIM if mode == 2 else TEAL_1)
            gre_fill = TEAL_HI if mode == 2 else (TEAL_DIM if mode == 1 else TEAL_2)

            r1_exp = Rectangle(
                width=exp_w, height=row_h,
                fill_color=exp_fill, fill_opacity=0.94,
                stroke_color=C_WHITE, stroke_width=1.1,
            ).move_to([strip_left + exp_w / 2, row1_y, 0])

            r1_gre = Rectangle(
                width=gre_w, height=row_h,
                fill_color=gre_fill, fill_opacity=0.94,
                stroke_color=C_WHITE, stroke_width=1.1,
            ).move_to([strip_left + exp_w + gre_w / 2, row1_y, 0])
            g.add(r1_exp, r1_gre)

            if exp_w > 1.55:
                t1 = Text(
                    "Explore  (u < ε)", font=SERIF, font_size=14.5,
                    color=C_WHITE if mode != 2 else C_MUTED,
                ).move_to(r1_exp)
                g.add(t1)
            if gre_w > 1.65:
                t2 = Text(
                    "Exploit  (u ≥ ε)", font=SERIF, font_size=14.5,
                    color=C_WHITE if mode != 1 else C_MUTED,
                ).move_to(r1_gre)
                g.add(t2)
            elif gre_w > 0.85:
                t2 = Text(
                    "Exploit", font=SERIF, font_size=12.5,
                    color=C_WHITE if mode != 1 else C_MUTED,
                ).move_to(r1_gre)
                g.add(t2)

            # Row 2: Action Sub-intervals aligned strictly under Row 1
            slot_w = exp_w / 4.0
            for i, (sname, scol) in enumerate(zip(sub_names, sub_cols)):
                sx = strip_left + (i + 0.5) * slot_w
                is_chosen_down = (mode == 1 and sname == "DOWN")
                if is_chosen_down:
                    fill_c = TEAL_HI
                    sw = 2.0
                    txt_c = C_WHITE
                elif mode in (1, 2):
                    fill_c = TEAL_DIM
                    sw = 0.85
                    txt_c = "#6B7B8C"
                else:
                    fill_c = scol
                    sw = 1.0
                    txt_c = C_WHITE

                cell = Rectangle(
                    width=slot_w, height=row_h,
                    fill_color=fill_c, fill_opacity=0.95,
                    stroke_color=C_WHITE, stroke_width=sw,
                ).move_to([sx, row2_y, 0])
                g.add(cell)
                if slot_w > 0.72:
                    tl = Text(
                        sname, font=SERIF,
                        font_size=13.5 if slot_w > 1.0 else 11.0,
                        weight=BOLD if is_chosen_down else NORMAL,
                        color=txt_c,
                    ).move_to(cell)
                    g.add(tl)

            is_chosen_up = (mode == 2)
            gre_cell = Rectangle(
                width=gre_w, height=row_h,
                fill_color=TEAL_HI if is_chosen_up else (TEAL_DIM if mode == 1 else TEAL_3),
                fill_opacity=0.95,
                stroke_color=C_WHITE, stroke_width=2.0 if is_chosen_up else 1.0,
            ).move_to([strip_left + exp_w + gre_w / 2, row2_y, 0])
            g.add(gre_cell)
            if gre_w > 1.85:
                tl_g = Text(
                    "argmax Q  →  UP", font=SERIF, font_size=14.5,
                    weight=BOLD if is_chosen_up else NORMAL,
                    color=C_WHITE if mode != 1 else "#6B7B8C",
                ).move_to(gre_cell)
                g.add(tl_g)
            elif gre_w > 0.85:
                tl_g = Text(
                    "UP", font=SERIF, font_size=13.5,
                    color=C_WHITE if mode != 1 else "#6B7B8C",
                ).move_to(gre_cell)
                g.add(tl_g)

            # Vertical hairline guide at x = eps
            div_x = strip_left + exp_w
            eps_guide = DashedLine(
                [div_x, nline_y - 0.10, 0],
                [div_x, row2_y - row_h / 2 - 0.14, 0],
                color=C_WHITE, stroke_width=1.4, dash_length=0.08,
            )
            g.add(eps_guide)
            return g

        flat_strips = always_redraw(build_flat_strips)

        def build_u_pointer():
            u = float(np.clip(dart_u.get_value(), 0.01, 0.99))
            ux = strip_left + u * strip_w
            tri = (
                Triangle(fill_color=C_WHITE, fill_opacity=1.0, stroke_width=0)
                .scale(0.095)
                .rotate(PI)
                .move_to([ux, row1_y + row_h / 2 + 0.14, 0])
            )
            stem = Line(
                [ux, row1_y + row_h / 2 + 0.04, 0],
                [ux, row2_y - row_h / 2, 0],
                color=C_WHITE, stroke_width=1.5, stroke_opacity=0.88,
            )
            lbl = MarkupText(
                f"<i>u</i> = {u:.2f}", font=SERIF, font_size=13.5, color=C_WHITE,
            ).move_to([np.clip(ux, strip_left + 0.55, strip_right - 0.55), row1_y + row_h / 2 + 0.35, 0])
            return VGroup(stem, tri, lbl)

        u_pointer = always_redraw(build_u_pointer)
        u_pointer.set_z_index(10)

        # ── Minimal Flat ε-Decay Line at Bottom-Left (floating on #000000!) ──
        ax_origin = np.array([strip_left + 0.45, -2.92, 0.0])
        ax_w, ax_h = 3.60, 1.02
        x_ax = Line(ax_origin, ax_origin + RIGHT * ax_w, color="#6B7B8C", stroke_width=1.2)
        y_ax = Line(ax_origin, ax_origin + UP * ax_h, color="#6B7B8C", stroke_width=1.2)
        lbl_y1 = Text("1.0", font=SERIF, font_size=11.5, color=C_MUTED).next_to(ax_origin + UP * ax_h, LEFT, buff=0.08)
        lbl_y0 = Text("0.0", font=SERIF, font_size=11.5, color=C_MUTED).next_to(ax_origin, LEFT, buff=0.08)
        lbl_x = Text("Training step", font=SERIF, font_size=12.5, color=C_MUTED).next_to(x_ax, DOWN, buff=0.10)
        lbl_decay = MarkupText("<i>ε</i>(<i>t</i>) decay", font=SERIF, font_size=14, color=TEAL_3).next_to(
            ax_origin + UP * ax_h, UP, buff=0.12
        ).shift(RIGHT * 0.48)

        p0 = ax_origin + UP * ax_h
        p1 = ax_origin + np.array([ax_w * 0.72, ax_h * 0.05, 0])
        p2 = ax_origin + np.array([ax_w, ax_h * 0.05, 0])
        decay_path = VMobject(color=TEAL_3, stroke_width=2.2).set_points_as_corners([p0, p1, p2])

        def build_decay_marker():
            eps = float(np.clip(eps_val.get_value(), 0.05, 1.0))
            frac = np.clip((1.0 - eps) / 0.95, 0.0, 1.0)
            px = ax_origin[0] + frac * ax_w * 0.72
            py = ax_origin[1] + eps * ax_h
            return Dot([px, py, 0], radius=0.075, color=C_WHITE, stroke_color=TEAL_HI, stroke_width=2.0)

        decay_dot = always_redraw(build_decay_marker)
        decay_group = VGroup(x_ax, y_ax, lbl_y1, lbl_y0, lbl_x, lbl_decay, decay_path)

        # Minimal Flat Policy Q-bars floating on #000000
        q_origin_x = strip_left + 5.20
        q_base_y = -2.92
        q_base = Line([q_origin_x - 0.30, q_base_y, 0], [q_origin_x + 2.65, q_base_y, 0], color="#6B7B8C", stroke_width=1.2)
        q_title = MarkupText("<i>Q</i>(<i>s</i>, <i>a</i>)", font=SERIF, font_size=14, color=TEAL_3).move_to(
            [q_origin_x + 1.18, q_base_y + 1.24, 0]
        )
        q_vals = [("N", 0.36), ("F", 0.24), ("UP", 0.94), ("DN", 0.44)]
        q_bars_grp = VGroup()
        q_up_rect = None
        for i, (qn, qh) in enumerate(q_vals):
            bx = q_origin_x + i * 0.76
            is_best = qn == "UP"
            r = Rectangle(
                width=0.42, height=qh,
                fill_color=TEAL_3 if is_best else TEAL_0,
                fill_opacity=0.92 if is_best else 0.72,
                stroke_color=C_WHITE, stroke_width=1.2 if is_best else 0.75,
            ).move_to([bx, q_base_y + qh / 2, 0])
            tl = Text(qn, font=SERIF, font_size=11.5, color=C_WHITE if is_best else C_MUTED).move_to([bx, q_base_y - 0.18, 0])
            q_bars_grp.add(r, tl)
            if is_best:
                q_up_rect = r
        q_group = VGroup(q_base, q_title, q_bars_grp)

        # ==================================================================
        # ACT 0: Crisp Flat Entrance
        # ==================================================================
        self.play(
            FadeIn(title, shift=DOWN * 0.10),
            FadeIn(nline_group),
            FadeIn(code_block.group),
            FadeIn(pong_group),
            run_time=0.85,
        )
        self.play(
            FadeIn(flat_strips),
            FadeIn(u_pointer),
            FadeIn(decay_group),
            FadeIn(decay_dot),
            FadeIn(q_group),
            run_time=0.85,
        )
        self.wait(0.55)

        # ==================================================================
        # ACT 1: Early Training (eps = 0.80 -> Explore -> random DOWN)
        # ==================================================================
        self.play(code_block.step_to(0), run_time=0.48)

        self.play(code_block.step_to(1), run_time=0.42)
        self.play(dart_u.animate.set_value(0.18), run_time=0.32, rate_func=smooth)
        self.play(dart_u.animate.set_value(0.70), run_time=1.05, rate_func=ease_out_cubic)

        self.play(code_block.step_to(2), run_time=0.40)
        self.play(code_block.step_to(3), active_mode.animate.set_value(1.0), run_time=0.48)

        # Classic 3b1b curly brace under selected DOWN sub-interval [0.60, 0.80]
        down_left = strip_left + 0.60 * strip_w
        down_right = strip_left + 0.80 * strip_w
        brace_down = make_curly_brace(down_left, down_right, row2_y - row_h / 2 - 0.08, depth=0.22, color=C_WHITE)
        brace_down_lbl = MarkupText(
            '<i>P</i>(“DOWN”) = <i>ε</i> / 4', font=SERIF, font_size=16, color=TEAL_HI,
        ).next_to(brace_down, DOWN, buff=0.10)

        new_pong_cap_1 = Text(
            "Explore → random DOWN (miss)", font=SERIF, font_size=13.5, color=C_GOLD,
        ).move_to(pong_caption)

        self.play(
            Create(brace_down),
            FadeIn(brace_down_lbl, shift=DOWN * 0.06),
            Transform(pong_caption, new_pong_cap_1),
            ai_pad.animate.shift(DOWN * 0.36).set_fill(C_GOLD),
            ball.animate.move_to(pong_c + np.array([2.15, 0.42, 0])),
            run_time=0.85,
        )
        self.wait(1.1)

        # Reset before decay
        self.play(
            FadeOut(brace_down),
            FadeOut(brace_down_lbl),
            active_mode.animate.set_value(0.0),
            ai_pad.animate.move_to(ai_pad_base).set_fill(TEAL_3),
            ball.animate.move_to(ball_start),
            run_time=0.52,
        )

        # ==================================================================
        # ACT 2: Epsilon Decays (0.80 -> 0.05) -> Late Training (Exploit)
        # ==================================================================
        self.play(
            code_block.step_to(0),
            eps_val.animate.set_value(0.05),
            run_time=1.55,
            rate_func=smooth,
        )
        self.wait(0.32)

        self.play(code_block.step_to(1), run_time=0.42)
        self.play(dart_u.animate.set_value(0.16), run_time=0.30, rate_func=smooth)
        self.play(dart_u.animate.set_value(0.58), run_time=1.05, rate_func=ease_out_cubic)

        self.play(code_block.step_to(4), run_time=0.40)
        self.play(
            code_block.step_to(5),
            active_mode.animate.set_value(2.0),
            q_up_rect.animate.set_fill(TEAL_HI).set_stroke(C_WHITE, width=2.2),
            run_time=0.48,
        )

        gre_left = strip_left + 0.05 * strip_w
        gre_right = strip_right
        brace_up = make_curly_brace(gre_left, gre_right, row2_y - row_h / 2 - 0.08, depth=0.22, color=C_WHITE)
        brace_up_lbl = MarkupText(
            '<i>P</i>(argmax <i>Q</i> = “UP”) = 1 − <i>ε</i> = 0.95', font=SERIF, font_size=16, color=TEAL_HI,
        ).next_to(brace_up, DOWN, buff=0.10)

        new_pong_cap_2 = Text(
            "Exploit → argmax UP (clean return)", font=SERIF, font_size=13.5, color=TEAL_HI,
        ).move_to(pong_caption)

        hit_pt = pong_c + np.array([1.82, 0.34, 0])
        self.play(
            Create(brace_up),
            FadeIn(brace_up_lbl, shift=DOWN * 0.06),
            Transform(pong_caption, new_pong_cap_2),
            ai_pad.animate.move_to(pong_c + np.array([1.95, 0.34, 0])).set_fill(TEAL_HI),
            ball.animate.move_to(hit_pt),
            run_time=0.65,
            rate_func=linear,
        )
        self.play(
            ball.animate.move_to(pong_c + np.array([-0.25, -0.05, 0])),
            run_time=0.55,
            rate_func=linear,
        )
        self.wait(1.8)
