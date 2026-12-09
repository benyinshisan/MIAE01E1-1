"""Authentic 3Blue1Brown Flat Style: 1-to-1 Variable-Bound Floating Value Flow.

Design:
- Pure #000000 black canvas, flat hairline-bordered teal-to-mint strips, classic serif math type.
- 1-to-1 variable binding between the 8-line VS Code Dark+ pseudocode (top-right) and every visual
  element on the left:
    1. `actions = [NOOP, FIRE, UP, DOWN]` -> 4 action slots
    2. `greedy  = argmax Q(s, actions)`   -> dedicated `greedy` Q-value display -> feeds Exploit bar
    3. `eps     = decay(step)`            -> bare number floats out -> morphs vertical white divider
    4. `u       = random(0, 1)`           -> bare number rolls & floats to number line -> drops pointer
    5. `if u < eps: act = choice(actions)` / `else: act = greedy` -> bare action floats to Pong paddle
- Zero boxed badges/pills: generated numbers simply fade in, drift smoothly, and dissolve cleanly.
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

from manim_themes.manim_theme import apply_theme

# Palette anchored to manim-themes "TokyoNight" + adithya-s-k/manim_skill color shading
BG_BLACK = "#1A1B26"
TEAL_0 = "#243559"     # Deep TokyoNight indigo-blue
TEAL_1 = "#2E4C80"     # TokyoNight mid indigo
TEAL_2 = "#2F6C94"     # Interpolated Blue -> Cyan (high text contrast)
TEAL_3 = "#2A858C"     # Rich TokyoNight Teal (crisp white text contrast)
TEAL_HI = "#256E5E"    # TokyoNight Emerald-Teal highlight (crisp white text)
TEAL_ACC = "#7DCFFF"   # Bright TokyoNight Cyan for accents/labels
TEAL_DIM = "#202436"   # Muted slate-navy for inactive intervals

C_WHITE = "#C0CAF5"    # TokyoNight Foreground
C_MUTED = "#7882A4"    # TokyoNight Comment-muted
C_GOLD = "#FABA4A"     # TokyoNight Gold/Amber
FLOAT_YELLOW = "#FFD447"  # High-visibility bright yellow for floating values
PANEL_BG = "#141620"   # Deep TokyoNight storm card surface
PANEL_BD = "#3B4261"   # TokyoNight subtle border

SERIF = "DejaVu Serif"
MONO = "Liberation Mono"

PSEUDO_LINES = [
    "actions = [NOOP, FIRE, UP, DOWN]",
    "greedy  = argmax Q(s, actions)",
    "eps     = decay(step)",
    "u       = random(0, 1)",
    "if u < eps:",
    "    act = choice(actions)",
    "else:",
    "    act = greedy",
]


def make_pseudo_line(code: str, font_size: float = 11.8) -> MarkupText:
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


class FlatPseudocodeBlock:
    """Minimal flat VS Code Dark+ pseudocode block (zero window chrome, zero badges)."""

    def __init__(self, filename: str, lines: list[str], width: float = 5.05, height: float = 3.25):
        self.bg = Rectangle(
            width=width,
            height=height,
            fill_color=PANEL_BG,
            fill_opacity=0.96,
            stroke_color=PANEL_BD,
            stroke_width=1.0,
        )
        hdr = Text(filename, font=MONO, font_size=10.8, color=C_MUTED)
        hdr.align_to(self.bg, UL).shift(RIGHT * 0.18 + DOWN * 0.10)
        rule = Line(
            self.bg.get_corner(UL) + DOWN * 0.31,
            self.bg.get_corner(UR) + DOWN * 0.31,
            color=PANEL_BD,
            stroke_width=0.9,
        )

        self.code_mobs: list[MarkupText] = []
        self.row_ys: list[float] = []
        line_step = 0.345
        top_y = self.bg.get_top()[1] - 0.52
        left_x = self.bg.get_left()[0] + 0.24

        for i, src in enumerate(lines):
            y = top_y - i * line_step
            self.row_ys.append(y)
            m = make_pseudo_line(src, font_size=11.4)
            max_w = width - 0.36
            if m.width > max_w:
                m.scale(max_w / m.width)
            m.move_to([left_x + m.width / 2.0, y, 0])
            self.code_mobs.append(m)

        self.hl_bar = Rectangle(
            width=width - 0.04,
            height=line_step * 0.88,
            fill_color=VSCODE_LINE_HL,
            fill_opacity=0.40,
            stroke_color=VSCODE_LINE_BORDER,
            stroke_width=0.9,
        )
        self.arrow = (
            Triangle(fill_color=VSCODE_ARROW, fill_opacity=1.0, stroke_width=0)
            .scale(0.056)
            .rotate(-PI / 2)
        )
        self.hl_bar.move_to([self.bg.get_center()[0], self.row_ys[0], 0])
        self.arrow.move_to([self.bg.get_left()[0] + 0.11, self.row_ys[0], 0])

        self.group = VGroup(self.bg, hdr, rule, self.hl_bar, *self.code_mobs, self.arrow)

    def value_origin(self, idx: int) -> np.ndarray:
        """Clean bare-number spawn point right beside the expression on line `idx`."""
        m = self.code_mobs[idx]
        x = min(m.get_right()[0] + 0.48, self.bg.get_right()[0] - 0.38)
        return np.array([x, m.get_center()[1], 0.0])

    def step_to(self, idx: int, rt: float = 0.30) -> AnimationGroup:
        y = self.code_mobs[idx].get_center()[1]
        return AnimationGroup(
            self.hl_bar.animate.set_y(y),
            self.arrow.animate.set_y(y),
            run_time=rt,
        )


class TokyoNightCleanFlow(Scene):
    def setup(self):
        apply_theme(
            manim_scene=self,
            theme_name="TokyoNight",
            themes_dir="/tmp/manim_themes_cache",
            skip_default_constructor_adjustment=True,
        )
    def construct(self):
        self.camera.background_color = BG_BLACK

        # ── Top Serif Math Title ──────────────────────────────────────────
        title = MarkupText(
            '<i>P</i>(<i>act</i> | <i>s</i>)  via  <i>ε</i>-Greedy',
            font=SERIF,
            font_size=26,
            color=C_WHITE,
        ).to_edge(UP, buff=0.32).shift(LEFT * 2.65)

        # ── Top-Right Minimal Flat Pseudocode (8 explicit variable lines) ─
        code = FlatPseudocodeBlock("select_action.py", PSEUDO_LINES)
        code.group.to_edge(UP, buff=0.26).to_edge(RIGHT, buff=0.30)

        # ── Bottom-Right Minimal Flat-Line Pong Schematic ─────────────────
        pong_w, pong_h = 5.05, 2.08
        pong_c = np.array([code.group.get_center()[0], -2.18, 0.0])
        pong_border = Rectangle(
            width=pong_w, height=pong_h,
            fill_opacity=0.0, stroke_color=PANEL_BD, stroke_width=1.0,
        ).move_to(pong_c)
        pong_net = DashedLine(
            pong_c + UP * (pong_h / 2 - 0.12),
            pong_c + DOWN * (pong_h / 2 - 0.12),
            color="#2D3744", stroke_width=1.1, dash_length=0.10,
        )
        opp_pad = Rectangle(
            width=0.09, height=0.44,
            fill_color="#4A5568", fill_opacity=0.85, stroke_width=0,
        ).move_to(pong_c + np.array([-2.10, 0.14, 0]))

        ai_pad_base = pong_c + np.array([2.10, -0.06, 0])
        ai_pad = Rectangle(
            width=0.10, height=0.44,
            fill_color=TEAL_ACC, fill_opacity=1.0, stroke_color=C_WHITE, stroke_width=0.9,
        ).move_to(ai_pad_base)

        ball_start = pong_c + np.array([-0.55, 0.14, 0])
        ball = Dot(ball_start, radius=0.065, color=C_WHITE)
        pong_caption = MarkupText(
            "<i>act</i> → Pong paddle", font=SERIF, font_size=13.0, color=C_MUTED,
        ).next_to(pong_border, DOWN, buff=0.14)
        pong_group = VGroup(pong_border, pong_net, opp_pad, ai_pad, ball, pong_caption)

        # ── Left Area: Flat NumberLine + Two-Tier Strips + Crisp Divider ──
        strip_w = 7.85
        strip_cx = -2.68
        strip_left = strip_cx - strip_w / 2
        strip_right = strip_cx + strip_w / 2

        nline_y = 1.65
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

        eps_val = ValueTracker(0.80)
        dart_u = ValueTracker(0.50)
        dart_alpha = ValueTracker(0.0)
        hl_slot = ValueTracker(-1.0)  # -1=neutral, 0..3=explore sub-slot, 4=exploit greedy
        hl_alpha = ValueTracker(0.0)

        row1_y = 0.74
        row2_y = 0.06
        row_h = 0.54
        sub_names = ["NOOP", "FIRE", "UP", "DOWN"]
        sub_cols = [TEAL_0, TEAL_1, TEAL_2, TEAL_3]

        def build_flat_strips():
            eps = float(np.clip(eps_val.get_value(), 0.05, 0.95))
            slot = int(round(hl_slot.get_value()))
            exp_w = strip_w * eps
            gre_w = strip_w * (1.0 - eps)
            g = VGroup()

            ha = float(np.clip(hl_alpha.get_value(), 0.0, 1.0))
            is_exp_active = (0 <= slot <= 3) and ha > 0.01
            is_gre_active = (slot == 4) and ha > 0.01

            exp_fill = (
                interpolate_color(ManimColor(TEAL_1), ManimColor(TEAL_2), ha) if is_exp_active
                else (interpolate_color(ManimColor(TEAL_1), ManimColor(TEAL_DIM), ha) if is_gre_active else TEAL_1)
            )
            gre_fill = (
                interpolate_color(ManimColor(TEAL_2), ManimColor(TEAL_HI), ha) if is_gre_active
                else (interpolate_color(ManimColor(TEAL_2), ManimColor(TEAL_DIM), ha) if is_exp_active else TEAL_2)
            )

            # Row 1: Explore [0, eps] vs Exploit [eps, 1]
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

            # Row 2: actions sub-slots under Explore, greedy under Exploit
            slot_w = exp_w / 4.0
            for i, (sname, scol) in enumerate(zip(sub_names, sub_cols)):
                sx = strip_left + (i + 0.5) * slot_w
                chosen = (slot == i) and ha > 0.01
                if chosen:
                    fc = interpolate_color(ManimColor(scol), ManimColor(TEAL_HI), ha)
                    sw = 1.0 + 1.0 * ha
                    tc = C_WHITE
                elif slot >= 0 and ha > 0.01:
                    fc = interpolate_color(ManimColor(scol), ManimColor(TEAL_DIM), ha)
                    sw = 1.0 - 0.15 * ha
                    tc = interpolate_color(ManimColor(C_WHITE), ManimColor("#565F89"), ha)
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
                fill_color=interpolate_color(ManimColor(TEAL_3), ManimColor(TEAL_HI), ha) if is_gre_active else (interpolate_color(ManimColor(TEAL_3), ManimColor(TEAL_DIM), ha) if is_exp_active else TEAL_3),
                fill_opacity=0.95,
                stroke_color=C_WHITE, stroke_width=2.0 if is_gre_active else 1.0,
            ).move_to([strip_left + exp_w + gre_w / 2, row2_y, 0])
            g.add(gre_cell)
            if gre_w > 1.85:
                g.add(Text(
                    "greedy  =  UP", font=SERIF, font_size=14.0,
                    weight=BOLD if is_gre_active else NORMAL,
                    color="#FFFFFF" if is_gre_active else (C_WHITE if not is_exp_active else "#565F89"),
                ).move_to(gre_cell))
            elif gre_w > 0.80:
                g.add(Text(
                    "greedy", font=SERIF, font_size=12.5,
                    color=C_WHITE if not is_exp_active else "#565F89",
                ).move_to(gre_cell))

            # Crisp SOLID white vertical divider line cutting cleanly through the bar + bare ε label!
            div_x = strip_left + exp_w
            solid_div = Line(
                [div_x, row1_y + row_h / 2 + 0.16, 0],
                [div_x, row2_y - row_h / 2 - 0.18, 0],
                color=C_WHITE, stroke_width=2.8,
            )
            eps_lbl = MarkupText(
                f"<i>ε</i> = {eps:.2f}", font=SERIF, font_size=13.0, color=C_WHITE,
            ).move_to([np.clip(div_x, strip_left + 0.45, strip_right - 0.45), row2_y - row_h / 2 - 0.36, 0])
            g.add(solid_div, eps_lbl)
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
                color=C_WHITE, stroke_width=1.2, stroke_opacity=0.55 * a,
            )
            lbl = MarkupText(
                f"<i>u</i> = {u:.2f}", font=SERIF, font_size=13.5, color=C_WHITE,
            ).set_opacity(a).move_to([np.clip(ux, strip_left + 0.55, strip_right - 0.55), row1_y + row_h / 2 + 0.35, 0])
            return VGroup(stem, tri, lbl)

        u_pointer = always_redraw(build_u_pointer)
        u_pointer.set_z_index(10)

        # ── Lower Left: eps = decay(step) Curve + Dedicated `greedy` Value Area ──
        ax_origin = np.array([strip_left + 0.38, -2.98, 0.0])
        ax_w, ax_h = 3.15, 0.98
        x_ax = Line(ax_origin, ax_origin + RIGHT * ax_w, color="#565F89", stroke_width=1.2)
        y_ax = Line(ax_origin, ax_origin + UP * ax_h, color="#565F89", stroke_width=1.2)
        lbl_y1 = Text("1.0", font=SERIF, font_size=10.5, color=C_MUTED).next_to(ax_origin + UP * ax_h, LEFT, buff=0.07)
        lbl_y0 = Text("0.0", font=SERIF, font_size=10.5, color=C_MUTED).next_to(ax_origin, LEFT, buff=0.07)
        lbl_x = Text("step", font=SERIF, font_size=12.0, color=C_MUTED).next_to(x_ax, DOWN, buff=0.08)
        lbl_decay = MarkupText("<i>eps</i> = decay(<i>step</i>)", font=SERIF, font_size=13.0, color=TEAL_ACC).move_to(
            [ax_origin[0] + ax_w / 2, ax_origin[1] + ax_h + 0.24, 0]
        )

        p0 = ax_origin + UP * ax_h
        p1 = ax_origin + np.array([ax_w * 0.72, ax_h * 0.05, 0])
        p2 = ax_origin + np.array([ax_w, ax_h * 0.05, 0])
        decay_path = VMobject(color=TEAL_ACC, stroke_width=2.0).set_points_as_corners([p0, p1, p2])

        def build_decay_marker():
            eps = float(np.clip(eps_val.get_value(), 0.05, 1.0))
            frac = np.clip((1.0 - eps) / 0.95, 0.0, 1.0)
            px = ax_origin[0] + frac * ax_w * 0.72
            py = ax_origin[1] + eps * ax_h
            return Dot([px, py, 0], radius=0.07, color=C_WHITE, stroke_color="#9ECE6A", stroke_width=2.0)

        decay_dot = always_redraw(build_decay_marker)
        decay_group = VGroup(x_ax, y_ax, lbl_y1, lbl_y0, lbl_x, lbl_decay, decay_path)

        # Dedicated `greedy = argmax Q(s, actions)` display area (with crisp Q heights & greedy readout!)
        q_origin_x = strip_left + 4.45
        q_base_y = -2.98
        q_base = Line([q_origin_x - 0.30, q_base_y, 0], [q_origin_x + 3.05, q_base_y, 0], color="#565F89", stroke_width=1.2)
        q_title = MarkupText(
            '<i>greedy</i> = argmax <i>Q</i>(<i>s</i>, <i>actions</i>)  →  <span foreground="#9ECE6A"><b>UP</b></span>',
            font=SERIF, font_size=13.0, color=C_WHITE,
        ).move_to([q_origin_x + 1.38, q_base_y + 1.24, 0])

        q_vals = [("NOOP", 0.36, "0.2"), ("FIRE", 0.24, "0.1"), ("UP", 0.96, "0.9"), ("DOWN", 0.44, "0.4")]
        q_bars_grp = VGroup()
        q_up_rect = None
        for i, (qn, qh, qv) in enumerate(q_vals):
            bx = q_origin_x + i * 0.88
            is_best = qn == "UP"
            r = Rectangle(
                width=0.46, height=qh,
                fill_color=TEAL_ACC if is_best else TEAL_0,
                fill_opacity=0.92 if is_best else 0.72,
                stroke_color=C_WHITE, stroke_width=1.4 if is_best else 0.75,
            ).move_to([bx, q_base_y + qh / 2, 0])
            tl = Text(qn, font=SERIF, font_size=10.0, color=C_WHITE if is_best else C_MUTED).move_to([bx, q_base_y - 0.17, 0])
            tv = Text(qv, font=SERIF, font_size=10.0, color="#9ECE6A" if is_best else C_MUTED).move_to([bx, q_base_y + qh + 0.12, 0])
            q_bars_grp.add(r, tl, tv)
            if is_best:
                q_up_rect = r
        q_group = VGroup(q_base, q_title, q_bars_grp)

        # ==================================================================
        # ACT 0: Entrance (Line 0: actions, Line 1: greedy)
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

        # Highlight Line 1 (`greedy = argmax Q(s, actions)`) -> bare "UP" floats from Q-bar to Exploit strip!
        self.play(code.step_to(1, rt=0.35), Indicate(q_up_rect, color="#9ECE6A", scale_factor=1.06), run_time=0.55)
        float_greedy = Text("UP", font=SERIF, font_size=22, weight=BOLD, color=FLOAT_YELLOW).set_z_index(20).move_to(q_up_rect.get_top() + UP * 0.24)
        exploit_center_init = np.array([strip_left + 0.90 * strip_w, row2_y, 0.0])
        arc_g = ArcBetweenPoints(float_greedy.get_center(), exploit_center_init, angle=-0.28)
        self.play(FadeIn(float_greedy, scale=1.3), run_time=0.22)
        self.play(MoveAlongPath(float_greedy, arc_g), run_time=0.68, rate_func=smooth)
        self.play(FadeOut(float_greedy, scale=0.6), run_time=0.20)

        # ==================================================================
        # Helper for one clean bare-number floating cycle
        # ==================================================================
        def run_cycle(
            target_eps: float,
            rng_rolls: list[float],
            final_u: float,
            chosen_slot: int,
            action_name: str,
            brace_markup: str,
            is_miss: bool,
        ):
            # Line 2: eps = decay(step) -> bare number fades in, floats to divider & morphs bar, dissolves!
            eps_num = Text(f"{target_eps:.2f}", font=MONO, font_size=21.5, weight=BOLD, color=FLOAT_YELLOW).set_z_index(20)
            eps_num.move_to(code.value_origin(2))
            self.play(code.step_to(2, rt=0.28), FadeIn(eps_num, scale=1.3), run_time=0.35)

            div_dst = np.array([strip_left + target_eps * strip_w, row1_y + row_h / 2 + 0.30, 0.0])
            arc_eps = ArcBetweenPoints(eps_num.get_center(), div_dst, angle=0.32)
            self.play(
                MoveAlongPath(eps_num, arc_eps),
                eps_val.animate.set_value(target_eps),
                run_time=0.95,
                rate_func=smooth,
            )
            self.play(FadeOut(eps_num, scale=0.5), run_time=0.20)

            # Line 3: u = random(0, 1) -> bare rolling number -> locks -> floats to number line -> dissolves!
            self.play(code.step_to(3, rt=0.26), run_time=0.28)
            u_origin = code.value_origin(3)
            roll_txt = Text(f"{rng_rolls[0]:.2f}", font=MONO, font_size=20.0, weight=BOLD, color=FLOAT_YELLOW).set_z_index(20).move_to(u_origin)
            self.add(roll_txt)
            for rv in rng_rolls[1:]:
                self.wait(0.08)
                nxt = Text(f"{rv:.2f}", font=MONO, font_size=20.0, weight=BOLD, color=FLOAT_YELLOW).set_z_index(20).move_to(u_origin)
                self.remove(roll_txt)
                roll_txt = nxt
                self.add(roll_txt)
            self.wait(0.08)
            final_u_txt = Text(f"{final_u:.2f}", font=MONO, font_size=22.0, weight=BOLD, color=FLOAT_YELLOW).set_z_index(20).move_to(u_origin)
            self.remove(roll_txt)
            self.add(final_u_txt)
            self.wait(0.18)

            u_dst = np.array([strip_left + final_u * strip_w, row1_y + row_h / 2 + 0.28, 0.0])
            arc_u = ArcBetweenPoints(final_u_txt.get_center(), u_dst, angle=0.30)
            dart_u.set_value(final_u)
            self.play(MoveAlongPath(final_u_txt, arc_u), run_time=0.75, rate_func=smooth)
            self.play(
                FadeOut(final_u_txt, scale=0.5),
                dart_alpha.animate.set_value(1.0),
                run_time=0.25,
            )

            # Line 4: if u < eps:
            is_explore = final_u < target_eps
            self.play(code.step_to(4, rt=0.28), run_time=0.32)

            if is_explore:
                hl_slot.set_value(float(chosen_slot))
                self.play(code.step_to(5, rt=0.28), hl_alpha.animate.set_value(1.0), run_time=0.38)
                slot_w = (strip_w * target_eps) / 4.0
                x0 = strip_left + chosen_slot * slot_w
                x1 = x0 + slot_w
            else:
                self.play(code.step_to(6, rt=0.24), run_time=0.26)
                hl_slot.set_value(4.0)
                self.play(
                    code.step_to(7, rt=0.28),
                    hl_alpha.animate.set_value(1.0),
                    q_up_rect.animate.set_fill("#256E5E").set_stroke(C_WHITE, width=2.2),
                    run_time=0.40,
                )
                x0 = strip_left + target_eps * strip_w
                x1 = strip_right

            # Curly brace below chosen interval (pushed slightly below ε label so zero overlap!)
            brace = make_curly_brace(x0, x1, row2_y - row_h / 2 - 0.56, depth=0.18, color=C_WHITE)
            brace_lbl = MarkupText(brace_markup, font=SERIF, font_size=14.5, color="#9ECE6A").next_to(brace, DOWN, buff=0.07)

            # Bare floating action word emerges next to the executed code line, drifts to Pong paddle, and dissolves!
            act_origin = code.value_origin(5 if is_explore else 7)
            act_txt = Text(action_name, font=MONO, font_size=22.0, weight=BOLD, color=FLOAT_YELLOW).set_z_index(20).move_to(act_origin)
            arc_act = ArcBetweenPoints(act_origin, ai_pad.get_center() + LEFT * 0.28, angle=-0.22)

            self.play(
                Create(brace),
                FadeIn(brace_lbl, shift=DOWN * 0.04),
                FadeIn(act_txt, scale=1.3),
                run_time=0.36,
            )

            if is_miss:
                new_cap = MarkupText("<i>act</i> = DOWN  (explore miss)", font=SERIF, font_size=13.0, color=C_GOLD).move_to(pong_caption)
                self.play(
                    MoveAlongPath(act_txt, arc_act),
                    Transform(pong_caption, new_cap),
                    ai_pad.animate.shift(DOWN * 0.36).set_fill(C_GOLD),
                    ball.animate.move_to(pong_c + np.array([2.25, 0.42, 0])),
                    run_time=0.78,
                )
                self.play(FadeOut(act_txt, scale=0.5), run_time=0.18)
            else:
                new_cap = MarkupText("<i>act</i> = <i>greedy</i> (UP · clean return)", font=SERIF, font_size=13.0, color="#9ECE6A").move_to(pong_caption)
                hit_pt = pong_c + np.array([1.97, 0.32, 0])
                self.play(
                    MoveAlongPath(act_txt, arc_act),
                    Transform(pong_caption, new_cap),
                    ai_pad.animate.move_to(pong_c + np.array([2.10, 0.32, 0])).set_fill(TEAL_HI),
                    ball.animate.move_to(hit_pt),
                    run_time=0.68,
                    rate_func=linear,
                )
                self.play(
                    FadeOut(act_txt, scale=0.5),
                    ball.animate.move_to(pong_c + np.array([-0.25, -0.04, 0])),
                    run_time=0.52,
                    rate_func=linear,
                )

            self.wait(0.85)
            return brace, brace_lbl

        # ── Cycle 1: Early Training (eps = 0.80, u = 0.70 -> Explore DOWN) ──
        br1, brl1 = run_cycle(
            target_eps=0.80,
            rng_rolls=[0.21, 0.89, 0.43, 0.67],
            final_u=0.70,
            chosen_slot=3,
            action_name="DOWN",
            brace_markup='<i>P</i>(“DOWN”) = <i>ε</i> / 4',
            is_miss=True,
        )

        # Clean reset before Cycle 2
        reset_cap = MarkupText("<i>act</i> → Pong paddle", font=SERIF, font_size=13.0, color=C_MUTED).move_to(pong_caption)
        self.play(
            FadeOut(br1), FadeOut(brl1),
            dart_alpha.animate.set_value(0.0),
            hl_alpha.animate.set_value(0.0),
            Transform(pong_caption, reset_cap),
            ai_pad.animate.move_to(ai_pad_base).set_fill(TEAL_3),
            ball.animate.move_to(ball_start),
            run_time=0.45,
        )

        # ── Cycle 2: Late Training (eps = 0.05, u = 0.58 -> Exploit greedy UP) ──
        run_cycle(
            target_eps=0.05,
            rng_rolls=[0.11, 0.83, 0.37, 0.62],
            final_u=0.58,
            chosen_slot=4,
            action_name="UP",
            brace_markup='<i>P</i>(<i>greedy</i> = “UP”) = 1 − <i>ε</i> = 0.95',
            is_miss=False,
        )
        self.wait(1.0)
