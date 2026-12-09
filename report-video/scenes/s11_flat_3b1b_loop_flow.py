"""Authentic 3Blue1Brown Flat Style: Interactive Loop & Value-Passing Flow.

Shows live value generation, curved token passing, and simultaneous assignment animation
across 3 iterations of the epsilon-greedy training loop:
  - `eps = decay(step)` spawns eps value -> arcs to number-line divider & morphs strips
  - `u = random(0, 1)` rolls random numbers inline -> locks & arcs to number line -> drops pointer
  - `if u < eps:` evaluates inline (`✓` / `✗`)
  - `act = ...` lights up chosen strip cell + curly brace while passing action token to Pong paddle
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

BG_BLACK = "#000000"
TEAL_0 = "#0B4F6C"
TEAL_1 = "#117292"
TEAL_2 = "#1895A3"
TEAL_3 = "#20B49B"
TEAL_HI = "#2ED6A8"
TEAL_DIM = "#0E2D36"

C_WHITE = "#F5F5F5"
C_MUTED = "#8E99A8"
C_GOLD = "#F4D03F"
C_RED = "#E06C75"

SERIF = "DejaVu Serif"
MONO = "Liberation Mono"

PSEUDO_LINES = [
    "for step in loop:",
    "    eps = decay(step)",
    "    u = random(0, 1)",
    "    if u < eps:",
    "        act = random_action()",
    "    else:",
    "        act = argmax Q(s, a)",
]


def make_pseudo_line(code: str, font_size: float = 12.4) -> MarkupText:
    parts = []
    for chunk, hex_col in tokenize_python_line(code):
        if not chunk:
            continue
        parts.append(f'<span foreground="{hex_col}">{html.escape(chunk)}</span>')
    return MarkupText(
        "".join(parts),
        font=MONO,
        font_size=font_size,
        disable_ligatures=True,
    )


def make_value_token(text: str, border_color: str = TEAL_HI, text_color: str = C_WHITE) -> VGroup:
    """Minimal flat value pill that spawns on code lines and flies to visual targets."""
    lbl = Text(text, font=MONO, font_size=12.5, weight=BOLD, color=text_color)
    box = Rectangle(
        width=max(0.68, lbl.width + 0.22),
        height=0.30,
        fill_color="#091C22",
        fill_opacity=0.96,
        stroke_color=border_color,
        stroke_width=1.4,
    )
    lbl.move_to(box)
    return VGroup(box, lbl)


def make_curly_brace(x0: float, x1: float, y: float, depth: float = 0.20, color: str = C_WHITE) -> VGroup:
    xm = (x0 + x1) / 2.0
    w = abs(x1 - x0)
    r = min(0.16, w * 0.14)
    y_mid = y - depth * 0.48
    y_tip = y - depth

    if (xm - r) > (x0 + 2 * r):
        c1 = CubicBezier([x0, y, 0], [x0, y_mid, 0], [x0 + r, y_mid, 0], [x0 + 2 * r, y_mid, 0], color=color, stroke_width=1.7)
        l_line = Line([x0 + 2 * r, y_mid, 0], [xm - r, y_mid, 0], color=color, stroke_width=1.7)
        c2 = CubicBezier([xm - r, y_mid, 0], [xm - r * 0.2, y_mid, 0], [xm, y_mid, 0], [xm, y_tip, 0], color=color, stroke_width=1.7)
        c3 = CubicBezier([xm, y_tip, 0], [xm, y_mid, 0], [xm + r * 0.2, y_mid, 0], [xm + r, y_mid, 0], color=color, stroke_width=1.7)
        r_line = Line([xm + r, y_mid, 0], [x1 - 2 * r, y_mid, 0], color=color, stroke_width=1.7)
        c4 = CubicBezier([x1 - 2 * r, y_mid, 0], [x1 - r, y_mid, 0], [x1, y_mid, 0], [x1, y, 0], color=color, stroke_width=1.7)
        return VGroup(c1, l_line, c2, c3, r_line, c4)

    lb = CubicBezier([x0, y, 0], [x0, y_tip * 0.4 + y * 0.6, 0], [xm, y_mid, 0], [xm, y_tip, 0], color=color, stroke_width=1.7)
    rb = CubicBezier([xm, y_tip, 0], [xm, y_mid, 0], [x1, y_tip * 0.4 + y * 0.6, 0], [x1, y, 0], color=color, stroke_width=1.7)
    return VGroup(lb, rb)


class FlatPseudocodeLoopBlock:
    """Minimal flat VS Code Dark+ pseudocode block with right-side inline value spawn slots."""

    def __init__(self, filename: str, lines: list[str], width: float = 4.95, height: float = 3.05):
        self.bg = Rectangle(
            width=width,
            height=height,
            fill_color="#0D1014",
            fill_opacity=0.96,
            stroke_color="#2A323D",
            stroke_width=1.0,
        )
        hdr = Text(filename, font=MONO, font_size=11.0, color=C_MUTED)
        hdr.align_to(self.bg, UL).shift(RIGHT * 0.18 + DOWN * 0.11)
        rule = Line(
            self.bg.get_corner(UL) + DOWN * 0.33,
            self.bg.get_corner(UR) + DOWN * 0.33,
            color="#222933",
            stroke_width=0.9,
        )

        self.code_mobs: list[MarkupText] = []
        self.row_ys: list[float] = []
        line_step = 0.37
        top_y = self.bg.get_top()[1] - 0.56
        left_x = self.bg.get_left()[0] + 0.25

        for i, src in enumerate(lines):
            y = top_y - i * line_step
            self.row_ys.append(y)
            m = make_pseudo_line(src, font_size=12.0)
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
            .scale(0.060)
            .rotate(-PI / 2)
        )
        self.hl_bar.move_to([self.bg.get_center()[0], self.row_ys[0], 0])
        self.arrow.move_to([self.bg.get_left()[0] + 0.12, self.row_ys[0], 0])

        self.group = VGroup(self.bg, hdr, rule, self.hl_bar, *self.code_mobs, self.arrow)

    def spawn_point(self, idx: int) -> np.ndarray:
        """Right-side inline slot on line `idx` where generated values pop out."""
        return np.array([self.bg.get_right()[0] - 0.62, self.code_mobs[idx].get_center()[1], 0.0])

    def step_to(self, idx: int, rt: float = 0.32) -> AnimationGroup:
        y = self.code_mobs[idx].get_center()[1]
        return AnimationGroup(
            self.hl_bar.animate.set_y(y),
            self.arrow.animate.set_y(y),
            run_time=rt,
        )


class Flat3b1bLoopFlow(Scene):
    def construct(self):
        self.camera.background_color = BG_BLACK

        # ── Top Serif Math Title ──────────────────────────────────────────
        title = MarkupText(
            '<i>P</i>(<i>a</i> | <i>s</i>)  —  Live Loop Execution',
            font=SERIF,
            font_size=26,
            color=C_WHITE,
        ).to_edge(UP, buff=0.34).shift(LEFT * 2.55)

        # ── Top-Right Minimal Flat Pseudocode ─────────────────────────────
        code = FlatPseudocodeLoopBlock("select_action.py", PSEUDO_LINES)
        code.group.to_edge(UP, buff=0.28).to_edge(RIGHT, buff=0.32)

        # ── Bottom-Right Minimal Flat-Line Pong Schematic ─────────────────
        pong_w, pong_h = 4.95, 2.15
        pong_c = np.array([code.group.get_center()[0], -2.10, 0.0])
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
            width=0.09, height=0.44,
            fill_color="#4A5568", fill_opacity=0.85, stroke_width=0,
        ).move_to(pong_c + np.array([-2.05, 0.14, 0]))

        ai_pad_base = pong_c + np.array([2.05, -0.05, 0])
        ai_pad = Rectangle(
            width=0.10, height=0.44,
            fill_color=TEAL_3, fill_opacity=1.0, stroke_color=C_WHITE, stroke_width=0.9,
        ).move_to(ai_pad_base)

        ball_start = pong_c + np.array([-0.55, 0.14, 0])
        ball = Dot(ball_start, radius=0.065, color=C_WHITE)
        pong_caption = Text(
            "Pong environment response", font=SERIF, font_size=13.0, color=C_MUTED,
        ).next_to(pong_border, DOWN, buff=0.14)
        pong_group = VGroup(pong_border, pong_net, opp_pad, ai_pad, ball, pong_caption)

        # ── Left Area (~60% width): Flat NumberLine + Two-Tier Strips ─────
        strip_w = 7.95
        strip_cx = -2.62
        strip_left = strip_cx - strip_w / 2
        strip_right = strip_cx + strip_w / 2

        nline_y = 1.62
        axis_line = Line(
            [strip_left - 0.16, nline_y, 0],
            [strip_right + 0.16, nline_y, 0],
            color="#D0D7E2", stroke_width=1.3,
        )
        nline_group = VGroup(axis_line)
        for k in range(11):
            val = k / 10.0
            tx = strip_left + val * strip_w
            th = 0.10 if (k % 5 == 0) else 0.07
            tick = Line([tx, nline_y - th, 0], [tx, nline_y + th, 0], color="#D0D7E2", stroke_width=1.2)
            lbl = Text(f"{val:.1f}", font=SERIF, font_size=12.0, color="#D8DEE9").move_to([tx, nline_y + 0.27, 0])
            nline_group.add(tick, lbl)

        # Trackers
        eps_val = ValueTracker(0.80)
        dart_u = ValueTracker(0.50)
        dart_alpha = ValueTracker(0.0)   # 0 = hidden, 1 = visible
        # highlight_slot: -1 = neutral, 0..3 = explore sub-slot (N,F,U,D), 4 = exploit UP
        hl_slot = ValueTracker(-1.0)

        row1_y = 0.72
        row2_y = 0.02
        row_h = 0.54
        sub_names = ["NOOP", "FIRE", "UP", "DOWN"]
        sub_cols = [TEAL_0, TEAL_1, TEAL_2, TEAL_3]

        def build_flat_strips():
            eps = float(np.clip(eps_val.get_value(), 0.05, 0.95))
            slot = int(round(hl_slot.get_value()))
            exp_w = strip_w * eps
            gre_w = strip_w * (1.0 - eps)
            g = VGroup()

            is_exp_active = (0 <= slot <= 3)
            is_gre_active = (slot == 4)

            exp_fill = TEAL_2 if is_exp_active else (TEAL_DIM if is_gre_active else TEAL_1)
            gre_fill = TEAL_HI if is_gre_active else (TEAL_DIM if is_exp_active else TEAL_2)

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

            if exp_w > 1.50:
                g.add(Text(
                    "Explore  (u < ε)", font=SERIF, font_size=14.0,
                    color=C_WHITE if not is_gre_active else C_MUTED,
                ).move_to(r1_exp))
            if gre_w > 1.60:
                g.add(Text(
                    "Exploit  (u ≥ ε)", font=SERIF, font_size=14.0,
                    color=C_WHITE if not is_exp_active else C_MUTED,
                ).move_to(r1_gre))
            elif gre_w > 0.82:
                g.add(Text(
                    "Exploit", font=SERIF, font_size=12.5,
                    color=C_WHITE if not is_exp_active else C_MUTED,
                ).move_to(r1_gre))

            slot_w = exp_w / 4.0
            for i, (sname, scol) in enumerate(zip(sub_names, sub_cols)):
                sx = strip_left + (i + 0.5) * slot_w
                chosen = (slot == i)
                if chosen:
                    fc, sw, tc = TEAL_HI, 2.0, C_WHITE
                elif slot >= 0:
                    fc, sw, tc = TEAL_DIM, 0.85, "#6B7B8C"
                else:
                    fc, sw, tc = scol, 1.0, C_WHITE

                cell = Rectangle(
                    width=slot_w, height=row_h,
                    fill_color=fc, fill_opacity=0.95,
                    stroke_color=C_WHITE, stroke_width=sw,
                ).move_to([sx, row2_y, 0])
                g.add(cell)
                if slot_w > 0.68:
                    g.add(Text(
                        sname, font=SERIF,
                        font_size=13.0 if slot_w > 0.95 else 10.5,
                        weight=BOLD if chosen else NORMAL,
                        color=tc,
                    ).move_to(cell))

            gre_cell = Rectangle(
                width=gre_w, height=row_h,
                fill_color=TEAL_HI if is_gre_active else (TEAL_DIM if is_exp_active else TEAL_3),
                fill_opacity=0.95,
                stroke_color=C_WHITE, stroke_width=2.0 if is_gre_active else 1.0,
            ).move_to([strip_left + exp_w + gre_w / 2, row2_y, 0])
            g.add(gre_cell)
            if gre_w > 1.80:
                g.add(Text(
                    "argmax Q  →  UP", font=SERIF, font_size=14.0,
                    weight=BOLD if is_gre_active else NORMAL,
                    color=C_WHITE if not is_exp_active else "#6B7B8C",
                ).move_to(gre_cell))
            elif gre_w > 0.80:
                g.add(Text(
                    "UP", font=SERIF, font_size=13.0,
                    color=C_WHITE if not is_exp_active else "#6B7B8C",
                ).move_to(gre_cell))

            # Vertical hairline at x = eps
            div_x = strip_left + exp_w
            eps_guide = DashedLine(
                [div_x, nline_y - 0.10, 0],
                [div_x, row2_y - row_h / 2 - 0.12, 0],
                color=C_WHITE, stroke_width=1.4, dash_length=0.08,
            )
            g.add(eps_guide)
            return g

        flat_strips = always_redraw(build_flat_strips)

        def build_u_pointer():
            a = float(np.clip(dart_alpha.get_value(), 0.0, 1.0))
            if a <= 0.01:
                return VGroup()
            u = float(np.clip(dart_u.get_value(), 0.01, 0.99))
            ux = strip_left + u * strip_w
            tri = (
                Triangle(fill_color=C_WHITE, fill_opacity=a, stroke_width=0)
                .scale(0.095)
                .rotate(PI)
                .move_to([ux, row1_y + row_h / 2 + 0.14, 0])
            )
            stem = Line(
                [ux, row1_y + row_h / 2 + 0.04, 0],
                [ux, row2_y - row_h / 2, 0],
                color=C_WHITE, stroke_width=1.5, stroke_opacity=0.88 * a,
            )
            lbl = MarkupText(
                f"<i>u</i> = {u:.2f}", font=SERIF, font_size=13.5, color=C_WHITE,
            ).set_opacity(a).move_to([np.clip(ux, strip_left + 0.55, strip_right - 0.55), row1_y + row_h / 2 + 0.35, 0])
            return VGroup(stem, tri, lbl)

        u_pointer = always_redraw(build_u_pointer)
        u_pointer.set_z_index(10)

        # ── Minimal Flat ε-Decay & Q-Bars at Bottom-Left ──────────────────
        ax_origin = np.array([strip_left + 0.42, -2.92, 0.0])
        ax_w, ax_h = 3.50, 1.00
        x_ax = Line(ax_origin, ax_origin + RIGHT * ax_w, color="#6B7B8C", stroke_width=1.2)
        y_ax = Line(ax_origin, ax_origin + UP * ax_h, color="#6B7B8C", stroke_width=1.2)
        lbl_y1 = Text("1.0", font=SERIF, font_size=11.0, color=C_MUTED).next_to(ax_origin + UP * ax_h, LEFT, buff=0.07)
        lbl_y0 = Text("0.0", font=SERIF, font_size=11.0, color=C_MUTED).next_to(ax_origin, LEFT, buff=0.07)
        lbl_x = Text("Training step", font=SERIF, font_size=12.0, color=C_MUTED).next_to(x_ax, DOWN, buff=0.09)
        lbl_decay = MarkupText("<i>ε</i>(<i>t</i>) decay", font=SERIF, font_size=13.5, color=TEAL_3).next_to(
            ax_origin + UP * ax_h, UP, buff=0.10
        ).shift(RIGHT * 0.45)

        p0 = ax_origin + UP * ax_h
        p1 = ax_origin + np.array([ax_w * 0.72, ax_h * 0.05, 0])
        p2 = ax_origin + np.array([ax_w, ax_h * 0.05, 0])
        decay_path = VMobject(color=TEAL_3, stroke_width=2.1).set_points_as_corners([p0, p1, p2])

        def build_decay_marker():
            eps = float(np.clip(eps_val.get_value(), 0.05, 1.0))
            frac = np.clip((1.0 - eps) / 0.95, 0.0, 1.0)
            px = ax_origin[0] + frac * ax_w * 0.72
            py = ax_origin[1] + eps * ax_h
            return Dot([px, py, 0], radius=0.072, color=C_WHITE, stroke_color=TEAL_HI, stroke_width=2.0)

        decay_dot = always_redraw(build_decay_marker)
        decay_group = VGroup(x_ax, y_ax, lbl_y1, lbl_y0, lbl_x, lbl_decay, decay_path)

        q_origin_x = strip_left + 5.05
        q_base_y = -2.92
        q_base = Line([q_origin_x - 0.28, q_base_y, 0], [q_origin_x + 2.58, q_base_y, 0], color="#6B7B8C", stroke_width=1.2)
        q_title = MarkupText("<i>Q</i>(<i>s</i>, <i>a</i>)", font=SERIF, font_size=13.5, color=TEAL_3).move_to(
            [q_origin_x + 1.15, q_base_y + 1.20, 0]
        )
        q_vals = [("N", 0.35), ("F", 0.23), ("UP", 0.92), ("DN", 0.43)]
        q_bars_grp = VGroup()
        q_up_rect = None
        for i, (qn, qh) in enumerate(q_vals):
            bx = q_origin_x + i * 0.74
            is_best = qn == "UP"
            r = Rectangle(
                width=0.40, height=qh,
                fill_color=TEAL_3 if is_best else TEAL_0,
                fill_opacity=0.92 if is_best else 0.72,
                stroke_color=C_WHITE, stroke_width=1.2 if is_best else 0.75,
            ).move_to([bx, q_base_y + qh / 2, 0])
            tl = Text(qn, font=SERIF, font_size=11.0, color=C_WHITE if is_best else C_MUTED).move_to([bx, q_base_y - 0.17, 0])
            q_bars_grp.add(r, tl)
            if is_best:
                q_up_rect = r
        q_group = VGroup(q_base, q_title, q_bars_grp)

        # ==================================================================
        # Entrance
        # ==================================================================
        self.play(
            FadeIn(title, shift=DOWN * 0.08),
            FadeIn(nline_group),
            FadeIn(code.group),
            FadeIn(pong_group),
            FadeIn(flat_strips),
            FadeIn(u_pointer),
            FadeIn(decay_group),
            FadeIn(decay_dot),
            FadeIn(q_group),
            run_time=0.9,
        )

        # Helper to run one full loop iteration with value generation -> flight -> assignment!
        def run_iteration(
            step_label: str,
            target_eps: float,
            rng_rolls: list[float],
            final_u: float,
            chosen_slot: int,        # 0..3 explore, 4 exploit
            action_name: str,
            brace_markup: str,
            pong_outcome: str,       # "miss_down" | "lucky_up" | "exploit_up"
        ):
            # 1) Loop header: show step badge inline
            step_badge = make_value_token(step_label, border_color=C_MUTED, text_color=C_WHITE)
            step_badge.move_to(code.spawn_point(0))
            self.play(code.step_to(0, rt=0.28), FadeIn(step_badge, scale=0.85), run_time=0.35)

            # 2) eps = decay(step): spawn eps token -> fly along arc to divider & morph bar simultaneously!
            eps_tok = make_value_token(f"ε={target_eps:.2f}", border_color=TEAL_3, text_color=TEAL_HI)
            eps_tok.move_to(code.spawn_point(1))
            self.play(code.step_to(1, rt=0.26), FadeIn(eps_tok, scale=0.85), run_time=0.32)

            div_target = np.array([strip_left + target_eps * strip_w, row1_y + row_h / 2 + 0.05, 0.0])
            arc_eps = ArcBetweenPoints(eps_tok.get_center(), div_target, angle=0.35)
            self.play(
                MoveAlongPath(eps_tok, arc_eps),
                eps_val.animate.set_value(target_eps),
                run_time=0.85,
                rate_func=smooth,
            )
            self.play(FadeOut(eps_tok, scale=0.6), run_time=0.18)

            # 3) u = random(0, 1): rapid inline RNG roll -> lock -> fly along arc to number line & drop pointer!
            self.play(code.step_to(2, rt=0.25), run_time=0.26)
            roll_pos = code.spawn_point(2)
            roll_tok = make_value_token(f"{rng_rolls[0]:.2f}", border_color=C_GOLD, text_color=C_GOLD).move_to(roll_pos)
            self.add(roll_tok)
            for rv in rng_rolls[1:]:
                self.wait(0.08)
                nxt = make_value_token(f"{rv:.2f}", border_color=C_GOLD, text_color=C_GOLD).move_to(roll_pos)
                self.remove(roll_tok)
                roll_tok = nxt
                self.add(roll_tok)
            self.wait(0.08)
            final_u_tok = make_value_token(f"u={final_u:.2f}", border_color=C_WHITE, text_color=C_WHITE).move_to(roll_pos)
            self.remove(roll_tok)
            self.add(final_u_tok)
            self.wait(0.18)

            # Fly u token to exact position on number line + drop pointer!
            u_land = np.array([strip_left + final_u * strip_w, row1_y + row_h / 2 + 0.25, 0.0])
            arc_u = ArcBetweenPoints(final_u_tok.get_center(), u_land, angle=0.32)
            dart_u.set_value(final_u)
            self.play(MoveAlongPath(final_u_tok, arc_u), run_time=0.72, rate_func=smooth)
            self.play(
                FadeOut(final_u_tok, scale=0.5),
                dart_alpha.animate.set_value(1.0),
                run_time=0.25,
            )

            # 4) Branch check: if u < eps:
            is_explore = final_u < target_eps
            cmp_sym = "✓" if is_explore else "✗"
            cmp_col = TEAL_HI if is_explore else C_RED
            cmp_tok = make_value_token(cmp_sym, border_color=cmp_col, text_color=cmp_col).move_to(code.spawn_point(3))
            self.play(code.step_to(3, rt=0.26), FadeIn(cmp_tok, scale=0.8), run_time=0.34)

            # 5) Assignment line + highlight strip + curly brace + fly action token to Pong paddle simultaneously!
            if is_explore:
                self.play(code.step_to(4, rt=0.26), hl_slot.animate.set_value(float(chosen_slot)), run_time=0.36)
                slot_w = (strip_w * target_eps) / 4.0
                x0 = strip_left + chosen_slot * slot_w
                x1 = x0 + slot_w
            else:
                self.play(code.step_to(5, rt=0.22), run_time=0.24)
                self.play(
                    code.step_to(6, rt=0.26),
                    hl_slot.animate.set_value(4.0),
                    q_up_rect.animate.set_fill(TEAL_HI).set_stroke(C_WHITE, width=2.2),
                    run_time=0.38,
                )
                x0 = strip_left + target_eps * strip_w
                x1 = strip_right

            brace = make_curly_brace(x0, x1, row2_y - row_h / 2 - 0.08, depth=0.20, color=C_WHITE)
            brace_lbl = MarkupText(brace_markup, font=SERIF, font_size=15.0, color=TEAL_HI).next_to(brace, DOWN, buff=0.08)

            # Action token flies from the highlighted strip cell straight into the Pong paddle!
            cell_center = np.array([(x0 + x1) / 2.0, row2_y, 0.0])
            act_col = C_GOLD if pong_outcome == "miss_down" else TEAL_HI
            act_tok = make_value_token(f"act={action_name}", border_color=act_col, text_color=act_col).move_to(cell_center)
            arc_act = ArcBetweenPoints(cell_center, ai_pad.get_center() + LEFT * 0.35, angle=0.25)

            if pong_outcome == "miss_down":
                new_cap = Text("Explore → DOWN (misses ball)", font=SERIF, font_size=13.0, color=C_GOLD).move_to(pong_caption)
                self.play(
                    Create(brace),
                    FadeIn(brace_lbl, shift=DOWN * 0.05),
                    FadeIn(act_tok, scale=0.8),
                    run_time=0.38,
                )
                self.play(
                    MoveAlongPath(act_tok, arc_act),
                    Transform(pong_caption, new_cap),
                    ai_pad.animate.shift(DOWN * 0.36).set_fill(C_GOLD),
                    ball.animate.move_to(pong_c + np.array([2.20, 0.42, 0])),
                    run_time=0.78,
                )
                self.play(FadeOut(act_tok, scale=0.5), run_time=0.18)
            else:
                cap_str = (
                    "Explore → UP (lucky return)"
                    if pong_outcome == "lucky_up"
                    else "Exploit → argmax UP (clean return)"
                )
                new_cap = Text(cap_str, font=SERIF, font_size=13.0, color=TEAL_HI).move_to(pong_caption)
                hit_pt = pong_c + np.array([1.92, 0.32, 0])
                self.play(
                    Create(brace),
                    FadeIn(brace_lbl, shift=DOWN * 0.05),
                    FadeIn(act_tok, scale=0.8),
                    run_time=0.38,
                )
                self.play(
                    MoveAlongPath(act_tok, arc_act),
                    Transform(pong_caption, new_cap),
                    ai_pad.animate.move_to(pong_c + np.array([2.05, 0.32, 0])).set_fill(TEAL_HI),
                    ball.animate.move_to(hit_pt),
                    run_time=0.68,
                    rate_func=linear,
                )
                self.play(
                    FadeOut(act_tok, scale=0.5),
                    ball.animate.move_to(pong_c + np.array([-0.25, -0.04, 0])),
                    run_time=0.52,
                    rate_func=linear,
                )

            self.wait(0.75)

            # Clean reset for next loop iteration (except keep final state on last iteration)
            return step_badge, cmp_tok, brace, brace_lbl

        # ── Iteration 1: Early Training (eps = 0.80, u = 0.70 -> Explore DOWN) ──
        b1, c1, br1, brl1 = run_iteration(
            step_label="50k",
            target_eps=0.80,
            rng_rolls=[0.21, 0.93, 0.44, 0.68],
            final_u=0.70,
            chosen_slot=3,
            action_name="DOWN",
            brace_markup='<i>P</i>(“DOWN”) = <i>ε</i> / 4',
            pong_outcome="miss_down",
        )
        self.play(
            FadeOut(b1), FadeOut(c1), FadeOut(br1), FadeOut(brl1),
            dart_alpha.animate.set_value(0.0),
            hl_slot.animate.set_value(-1.0),
            ai_pad.animate.move_to(ai_pad_base).set_fill(TEAL_3),
            ball.animate.move_to(ball_start),
            run_time=0.45,
        )

        # ── Iteration 2: Mid Training (eps = 0.40, u = 0.25 -> Explore UP) ──
        b2, c2, br2, brl2 = run_iteration(
            step_label="500k",
            target_eps=0.40,
            rng_rolls=[0.84, 0.12, 0.59, 0.31],
            final_u=0.25,
            chosen_slot=2,
            action_name="UP",
            brace_markup='<i>P</i>(“UP”) = <i>ε</i> / 4',
            pong_outcome="lucky_up",
        )
        self.play(
            FadeOut(b2), FadeOut(c2), FadeOut(br2), FadeOut(brl2),
            dart_alpha.animate.set_value(0.0),
            hl_slot.animate.set_value(-1.0),
            ai_pad.animate.move_to(ai_pad_base).set_fill(TEAL_3),
            ball.animate.move_to(ball_start),
            run_time=0.45,
        )

        # ── Iteration 3: Late Training (eps = 0.05, u = 0.58 -> Exploit UP) ──
        run_iteration(
            step_label="1.5M",
            target_eps=0.05,
            rng_rolls=[0.09, 0.77, 0.36, 0.62],
            final_u=0.58,
            chosen_slot=4,
            action_name="UP",
            brace_markup='<i>P</i>(argmax <i>Q</i> = “UP”) = 1 − <i>ε</i> = 0.95',
            pong_outcome="exploit_up",
        )
        self.wait(1.0)
