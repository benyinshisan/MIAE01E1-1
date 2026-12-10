"""3Blue1Brown Master Style (manim_skill + manim-themes TokyoNight).

Applies authentic 3b1b animation grammar from adithya-s-k/manim_skill:
- Progressive Disclosure: Write(title), Create(axis), LaggedStart(ticks), GrowFromEdge(strips)
- Transform, Don't Replace: TransformFromCopy & ReplacementTransform with single smooth S-curve
- Focus & Revelation: Circumscribe(argmax bar), Flash(u landing & paddle hit), smooth/rush_from easing
- Color as Meaning (TokyoNight): Deep Navy BG, Indigo->Teal->Emerald strips, Bright Yellow focus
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

# Theme 2 · NeurIPS / Keynote Light Academic Palette (matches theme2_light)
BG_COLOR = "#FAFAFB"
TEAL_0 = "#E2E8F0"
TEAL_1 = "#DBEAFE"
TEAL_2 = "#BFDBFE"
TEAL_3 = "#93C5FD"     # Soft academic sky-blue for 4th Explore strip
EXPLOIT_FILL = "#1D4ED8"  # Rich academic cobalt for Exploit strip
TEAL_HI = "#0F766E"    # Deep forest teal for active selected strip
TEAL_ACC = "#1D4ED8"   # Academic cobalt blue
TEAL_DIM = "#F1F5F9"   # Quiet light slate for inactive strips

C_WHITE = "#0F172A"    # Deep ink for text, axes, ticks on light paper
C_MUTED = "#475569"    # Cool slate for secondary labels
C_GREEN = "#0F766E"    # Deep forest teal
C_YELLOW = "#D97706"   # Warm amber for cursor u & focal highlights
PANEL_BG = "#FFFFFF"   # Crisp white elevated card
PANEL_BD = "#CBD5E1"   # Subtle hairline border
LIGHT_HL_BG = "#DBEAFE"
LIGHT_HL_BD = "#93C5FD"
LIGHT_ARROW = "#1D4ED8"

# Map VS Code Dark+ token colors to crisp GitHub/VS Code Light+ colors
DARK_TO_LIGHT = {
    "#C586C0": "#AF00DB",  # keywords (if/else/return)
    "#569CD6": "#1D4ED8",  # builtins/def
    "#DCDCAA": "#1D4ED8",  # function calls
    "#9CDCFE": "#0F172A",  # variables
    "#4EC9B0": "#0F766E",  # types/classes
    "#B5CEA8": "#0F766E",  # numbers
    "#CE9178": "#B45309",  # strings
    "#6A9955": "#64748B",  # comments
    "#D4D4D4": "#334155",  # punctuation/operators
}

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


def make_pseudo_line(code: str, font_size: float = 11.4) -> MarkupText:
    parts = []
    for chunk, hex_col in tokenize_python_line(code):
        if not chunk:
            continue
        lcol = DARK_TO_LIGHT.get(hex_col.upper(), "#0F172A")
        parts.append(f'<span foreground="{lcol}">{html.escape(chunk)}</span>')
    return MarkupText(
        "".join(parts),
        font=MONO,
        font_size=font_size,
        disable_ligatures=True,
    )


def make_curly_brace(x0: float, x1: float, y: float, depth: float = 0.18, color: str = C_WHITE) -> VGroup:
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
    def __init__(self, filename: str, lines: list[str], width: float = 5.05, height: float = 3.25):
        self.bg = Rectangle(
            width=width,
            height=height,
            fill_color=PANEL_BG,
            fill_opacity=0.96,
            stroke_color=PANEL_BD,
            stroke_width=1.0,
        )
        self.hdr = Text(filename, font=MONO, font_size=10.8, color=C_MUTED)
        self.hdr.align_to(self.bg, UL).shift(RIGHT * 0.18 + DOWN * 0.10)
        self.rule = Line(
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

        self.bg.set_z_index(0)
        self.hdr.set_z_index(2)
        self.rule.set_z_index(2)
        for m in self.code_mobs:
            m.set_z_index(3)

        self.hl_bar = Rectangle(
            width=width - 0.04,
            height=line_step * 0.88,
            fill_color=LIGHT_HL_BG,
            fill_opacity=0.35,
            stroke_color=LIGHT_HL_BD,
            stroke_width=0.8,
        ).set_z_index(1)
        self.arrow = (
            Triangle(fill_color=LIGHT_ARROW, fill_opacity=1.0, stroke_width=0)
            .scale(0.056)
            .rotate(-PI / 2)
            .set_z_index(3)
        )
        self.hl_bar.move_to([self.bg.get_center()[0], self.row_ys[0], 0])
        self.arrow.move_to([self.bg.get_left()[0] + 0.11, self.row_ys[0], 0])

        self.group = VGroup(self.bg, self.hl_bar, self.hdr, self.rule, *self.code_mobs, self.arrow)

    def value_origin(self, idx: int) -> np.ndarray:
        m = self.code_mobs[idx]
        x = min(m.get_right()[0] + 0.50, self.bg.get_right()[0] - 0.42)
        return np.array([x, m.get_center()[1], 0.0])

    def step_to(self, idx: int) -> AnimationGroup:
        y = self.code_mobs[idx].get_center()[1]
        return AnimationGroup(
            self.hl_bar.animate.set_y(y),
            self.arrow.animate.set_y(y),
            rate_func=smooth,
        )


class LightAcademicMasterFlow(Scene):
    def setup(self):
        pass

    def construct(self):
        self.camera.background_color = BG_COLOR

        # ── Top-Left Title (Write style) ─────────────────────────────────
        title = MarkupText(
            "<i>P</i>(<i>act</i> | <i>s</i>)  via  <i>ε</i>-Greedy",
            font=SERIF, font_size=26.5, color=C_WHITE,
        ).move_to([-2.70, 3.36, 0])

        # ── Top-Right Code Block ─────────────────────────────────────────
        code = FlatPseudocodeBlock("select_action.py", PSEUDO_LINES, width=5.05, height=3.25)
        code.group.move_to([4.18, 2.02, 0])

        # ── Bottom-Right Mini Pong ───────────────────────────────────────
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
        opp_pad = Rectangle(
            width=0.10, height=0.46, fill_color="#94A3B8", fill_opacity=0.9, stroke_width=0
        ).move_to(pong_c + LEFT * 2.10 + UP * 0.12)
        ai_pad_base = pong_c + np.array([2.10, -0.18, 0.0])
        ai_pad = Rectangle(
            width=0.11, height=0.46, fill_color=TEAL_ACC, fill_opacity=1.0, stroke_width=0
        ).move_to(ai_pad_base)
        ball_start = pong_c + np.array([-0.55, 0.10, 0.0])
        ball = Dot(ball_start, radius=0.072, color=C_YELLOW)
        pong_caption = MarkupText(
            "<i>act</i> → Pong paddle", font=SERIF, font_size=13.0, color=C_MUTED,
        ).next_to(pong_box, DOWN, buff=0.14)
        pong_group = VGroup(pong_box, net, opp_pad, ai_pad, ball, pong_caption)

        # ── Left Canvas: Number Line [0.0, 1.0] ──────────────────────────
        strip_left = -6.58
        strip_right = 1.32
        strip_w = strip_right - strip_left
        axis_y = 1.54

        nline = Line([strip_left - 0.14, axis_y, 0], [strip_right + 0.14, axis_y, 0], color=C_WHITE, stroke_width=1.2)
        tick_marks = VGroup()
        tick_labels = VGroup()
        for k in range(11):
            val = k / 10.0
            tx = strip_left + val * strip_w
            th = 0.11 if k in (0, 5, 10) else 0.065
            tick_marks.add(Line([tx, axis_y - th, 0], [tx, axis_y + th, 0], color=C_WHITE, stroke_width=1.0))
            tick_labels.add(Text(f"{val:.1f}", font=SERIF, font_size=12.0, color=C_WHITE).move_to([tx, axis_y + 0.25, 0]))

        # ── Trackers ─────────────────────────────────────────────────────
        eps_val = ValueTracker(0.80)
        dart_u = ValueTracker(0.70)
        dart_alpha = ValueTracker(0.0)
        hl_slot = ValueTracker(-1.0)
        hl_alpha = ValueTracker(0.0)

        row1_y = 0.74
        row2_y = 0.06
        row_h = 0.54
        sub_names = ["NOOP", "FIRE", "UP", "DOWN"]
        sub_cols = [TEAL_0, TEAL_1, TEAL_2, TEAL_3]

        def build_flat_strips():
            eps = float(np.clip(eps_val.get_value(), 0.05, 0.95))
            slot = int(round(hl_slot.get_value()))
            ha = float(np.clip(hl_alpha.get_value(), 0.0, 1.0))
            exp_w = strip_w * eps
            gre_w = strip_w * (1.0 - eps)
            g = VGroup()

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

            r1_exp = Rectangle(
                width=exp_w, height=row_h,
                fill_color=exp_fill, fill_opacity=0.94,
                stroke_color="#CBD5E1", stroke_width=1.1,
            ).move_to([strip_left + exp_w / 2, row1_y, 0])
            r1_gre = Rectangle(
                width=gre_w, height=row_h,
                fill_color=gre_fill, fill_opacity=0.94,
                stroke_color="#CBD5E1", stroke_width=1.1,
            ).move_to([strip_left + exp_w + gre_w / 2, row1_y, 0])
            g.add(r1_exp, r1_gre)

            if exp_w > 1.50:
                g.add(Text(
                    "Explore  (u < ε)", font=SERIF, font_size=14.0,
                    color=C_WHITE if not is_gre_active else C_MUTED,
                ).move_to(r1_exp))
            r1_gre_tc = (
                interpolate_color(ManimColor(C_WHITE), ManimColor("#FFFFFF"), ha) if is_gre_active
                else (interpolate_color(ManimColor(C_WHITE), ManimColor("#64748B"), ha) if is_exp_active else C_WHITE)
            )
            if gre_w > 1.60:
                g.add(Text(
                    "Exploit  (u ≥ ε)", font=SERIF, font_size=14.0,
                    color=r1_gre_tc,
                ).move_to(r1_gre))
            elif gre_w > 0.82:
                g.add(Text(
                    "Exploit", font=SERIF, font_size=12.5,
                    color=r1_gre_tc,
                ).move_to(r1_gre))

            slot_w = exp_w / 4.0
            for i, (sname, scol) in enumerate(zip(sub_names, sub_cols)):
                sx = strip_left + (i + 0.5) * slot_w
                chosen = (slot == i) and ha > 0.01
                if chosen:
                    fc = interpolate_color(ManimColor(scol), ManimColor(TEAL_HI), ha)
                    sw = 1.0 + 1.0 * ha
                    tc = interpolate_color(ManimColor("#0F172A"), ManimColor("#FFFFFF"), ha)
                elif slot >= 0 and ha > 0.01:
                    fc = interpolate_color(ManimColor(scol), ManimColor(TEAL_DIM), ha)
                    sw = 1.0 - 0.15 * ha
                    tc = interpolate_color(ManimColor("#0F172A"), ManimColor("#94A3B8"), ha)
                else:
                    fc, sw, tc = scol, 1.0, "#0F172A"

                cell = Rectangle(
                    width=slot_w, height=row_h,
                    fill_color=fc, fill_opacity=0.95,
                    stroke_color="#0F766E" if chosen else "#CBD5E1", stroke_width=sw,
                ).move_to([sx, row2_y, 0])
                g.add(cell)
                if slot_w > 0.68:
                    g.add(Text(
                        sname, font=SERIF,
                        font_size=13.0 if slot_w > 0.95 else 10.5,
                        weight=BOLD if chosen else NORMAL,
                        color=tc,
                    ).move_to(cell))

            gre_tc = (
                "#FFFFFF" if is_gre_active
                else (interpolate_color(ManimColor("#FFFFFF"), ManimColor("#94A3B8"), ha) if is_exp_active else "#FFFFFF")
            )
            gre_cell = Rectangle(
                width=gre_w, height=row_h,
                fill_color=interpolate_color(ManimColor(EXPLOIT_FILL), ManimColor(TEAL_HI), ha) if is_gre_active
                else (interpolate_color(ManimColor(EXPLOIT_FILL), ManimColor(TEAL_DIM), ha) if is_exp_active else EXPLOIT_FILL),
                fill_opacity=0.95,
                stroke_color="#0F766E" if is_gre_active else "#CBD5E1", stroke_width=2.0 if is_gre_active else 1.0,
            ).move_to([strip_left + exp_w + gre_w / 2, row2_y, 0])
            g.add(gre_cell)
            if gre_w > 1.85:
                g.add(Text(
                    "greedy  =  UP", font=SERIF, font_size=14.0,
                    weight=BOLD if is_gre_active else NORMAL,
                    color=gre_tc,
                ).move_to(gre_cell))
            elif gre_w > 0.80:
                g.add(Text(
                    "greedy", font=SERIF, font_size=12.5,
                    color=gre_tc,
                ).move_to(gre_cell))

            div_x = strip_left + exp_w
            solid_div = Line(
                [div_x, row1_y + row_h / 2 + 0.16, 0],
                [div_x, row2_y - row_h / 2 - 0.18, 0],
                color=C_WHITE, stroke_width=2.8,
            )
            eps_lbl = MarkupText(
                f"<i>ε</i> = {eps:.2f}", font=SERIF, font_size=13.5, color=C_WHITE,
            ).move_to([np.clip(div_x, strip_left + 0.48, strip_right - 0.48), row2_y - row_h / 2 - 0.36, 0])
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
                Triangle(fill_color=C_YELLOW, fill_opacity=a, stroke_width=0)
                .scale(0.095)
                .rotate(PI)
                .move_to([ux, row1_y + row_h / 2 + 0.14, 0])
            )
            stem = Line(
                [ux, row1_y + row_h / 2 + 0.04, 0],
                [ux, row2_y - row_h / 2, 0],
                color=C_YELLOW, stroke_width=1.4, stroke_opacity=0.65 * a,
            )
            lbl = MarkupText(
                f"<i>u</i> = {u:.2f}", font=SERIF, font_size=14.0, color=C_YELLOW,
            ).set_opacity(a).move_to([np.clip(ux, strip_left + 0.55, strip_right - 0.55), row1_y + row_h / 2 + 0.36, 0])
            return VGroup(stem, tri, lbl)

        u_pointer = always_redraw(build_u_pointer)
        u_pointer.set_z_index(10)

        # ── Lower Left: eps = decay(step) + greedy = argmax Q(s, actions) ──
        ax_origin = np.array([strip_left + 0.38, -2.98, 0.0])
        ax_w, ax_h = 3.15, 0.98
        x_ax = Line(ax_origin, ax_origin + RIGHT * ax_w, color="#94A3B8", stroke_width=1.2)
        y_ax = Line(ax_origin, ax_origin + UP * ax_h, color="#94A3B8", stroke_width=1.2)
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
            return Dot([px, py, 0], radius=0.075, color="#FFFFFF", stroke_color=C_GREEN, stroke_width=2.2)

        decay_dot = always_redraw(build_decay_marker)

        q_origin_x = strip_left + 4.45
        q_base_y = -2.98
        q_base = Line([q_origin_x - 0.30, q_base_y, 0], [q_origin_x + 3.05, q_base_y, 0], color="#94A3B8", stroke_width=1.2)
        q_title = MarkupText(
            '<i>greedy</i> = argmax <i>Q</i>(<i>s</i>, <i>actions</i>)  →  <span foreground="#0F766E"><b>UP</b></span>',
            font=SERIF, font_size=13.0, color=C_WHITE,
        ).move_to([q_origin_x + 1.38, q_base_y + 1.24, 0])

        q_vals = [("NOOP", 0.36, "0.2"), ("FIRE", 0.24, "0.1"), ("UP", 0.96, "0.9"), ("DOWN", 0.44, "0.4")]
        q_bars_grp = VGroup()
        q_up_rect = None
        q_up_label = None
        for i, (qn, qh, qv) in enumerate(q_vals):
            bx = q_origin_x + i * 0.88
            is_best = qn == "UP"
            r = Rectangle(
                width=0.46, height=qh,
                fill_color=TEAL_ACC if is_best else TEAL_0,
                fill_opacity=0.92 if is_best else 0.72,
                stroke_color=TEAL_ACC if is_best else PANEL_BD, stroke_width=1.4 if is_best else 0.9,
            ).move_to([bx, q_base_y + qh / 2, 0])
            tl = Text(qn, font=SERIF, font_size=10.0, color=C_WHITE if is_best else C_MUTED).move_to([bx, q_base_y - 0.17, 0])
            tv = Text(qv, font=SERIF, font_size=10.0, color=C_GREEN if is_best else C_MUTED).move_to([bx, q_base_y + qh + 0.12, 0])
            q_bars_grp.add(r, tl, tv)
            if is_best:
                q_up_rect = r
                q_up_label = tl
        q_group = VGroup(q_base, q_title, q_bars_grp)

        # ==================================================================
        # ACT 0: Progressive 3b1b Entrance (smooth, zero abrupt stops)
        # ==================================================================
        self.play(
            Write(title, run_time=0.80, rate_func=smooth),
            Create(nline, run_time=0.65, rate_func=smooth),
            LaggedStart(*[FadeIn(m, shift=UP * 0.05) for m in [*tick_marks, *tick_labels]], lag_ratio=0.03, run_time=0.72),
        )
        self.play(
            GrowFromEdge(flat_strips, LEFT, run_time=0.70, rate_func=rush_from),
            FadeIn(code.bg), FadeIn(code.hdr), Create(code.rule),
            LaggedStart(*[FadeIn(cm, shift=RIGHT * 0.10) for cm in code.code_mobs], lag_ratio=0.04, run_time=0.68),
            FadeIn(code.hl_bar), FadeIn(code.arrow),
            FadeIn(pong_group),
            Create(decay_path, run_time=0.65, rate_func=smooth),
            FadeIn(x_ax, y_ax, lbl_y1, lbl_y0, lbl_x, lbl_decay, decay_dot),
            FadeIn(q_group),
        )
        self.add(u_pointer)

        # Line 1 (`greedy = argmax Q(s, actions)`) -> Circumscribe -> single fluid TransformFromCopy into Exploit strip
        self.play(
            code.step_to(1),
            Circumscribe(q_up_rect, color=C_YELLOW, buff=0.06, run_time=0.62),
        )
        greedy_dst = Text("UP", font=SERIF, font_size=14, weight=BOLD, color="#FFFFFF").move_to([strip_left + 0.94 * strip_w, row2_y, 0])
        self.play(
            TransformFromCopy(q_up_label, greedy_dst, path_arc=-0.42),
            run_time=0.72,
            rate_func=smooth,
        )
        self.play(FadeOut(greedy_dst, scale=0.85), run_time=0.18, rate_func=smooth)

        # ==================================================================
        # 3b1b Morphing Cycle (Single smooth S-curves, zero midpoint stalls)
        # ==================================================================
        def run_cycle(
            target_eps: float,
            start_u: float,
            final_u: float,
            chosen_slot: int,
            action_name: str,
            brace_markup: str,
            is_miss: bool,
        ):
            # Line 2: eps = decay(step) -> FadeIn smoothly -> single-arc morph into divider
            eps_num = Text(f"{target_eps:.2f}", font=MONO, font_size=18.0, weight=BOLD, color=C_YELLOW).set_z_index(20)
            eps_num.move_to(code.value_origin(2))
            self.play(code.step_to(2), FadeIn(eps_num, scale=1.08, run_time=0.25), run_time=0.28, rate_func=smooth)

            div_x = strip_left + target_eps * strip_w
            eps_dst = Text(f"{target_eps:.2f}", font=SERIF, font_size=13.5, color=C_WHITE).move_to(
                [np.clip(div_x, strip_left + 0.48, strip_right - 0.48), row2_y - row_h / 2 - 0.36, 0]
            )
            self.play(
                ReplacementTransform(eps_num, eps_dst, path_arc=0.35),
                eps_val.animate.set_value(target_eps),
                run_time=0.80,
                rate_func=smooth,
            )
            self.remove(eps_dst)

            # Line 3: u = random(0, 1) -> smooth continuous ValueTracker roll -> direct morph into u_pointer
            u_origin = code.value_origin(3)
            u_roll_tracker = ValueTracker(start_u)
            u_roll_mob = always_redraw(
                lambda: Text(
                    f"{u_roll_tracker.get_value():.2f}",
                    font=MONO, font_size=18.5, weight=BOLD, color=C_YELLOW,
                ).set_z_index(20).move_to(u_origin)
            )
            self.add(u_roll_mob)
            self.play(
                code.step_to(3),
                u_roll_tracker.animate.set_value(final_u),
                run_time=0.45,
                rate_func=smooth,
            )
            self.remove(u_roll_mob)
            final_u_txt = Text(f"{final_u:.2f}", font=MONO, font_size=18.5, weight=BOLD, color=C_YELLOW).set_z_index(20).move_to(u_origin)
            self.add(final_u_txt)

            ux = strip_left + final_u * strip_w
            u_lbl_dst = MarkupText(f"<i>u</i> = {final_u:.2f}", font=SERIF, font_size=14.0, color=C_YELLOW).move_to(
                [np.clip(ux, strip_left + 0.55, strip_right - 0.55), row1_y + row_h / 2 + 0.36, 0]
            )
            dart_u.set_value(final_u)
            self.play(
                ReplacementTransform(final_u_txt, u_lbl_dst, path_arc=0.32),
                dart_alpha.animate.set_value(1.0),
                run_time=0.72,
                rate_func=smooth,
            )
            self.remove(u_lbl_dst)
            self.play(
                Flash([ux, row1_y + row_h / 2 + 0.12, 0], color=C_YELLOW, line_length=0.16, flash_radius=0.20, run_time=0.32),
            )

            # Line 4: if u < eps:
            is_explore = final_u < target_eps
            self.play(code.step_to(4), run_time=0.28, rate_func=smooth)

            if is_explore:
                hl_slot.set_value(float(chosen_slot))
                self.play(code.step_to(5), hl_alpha.animate.set_value(1.0), run_time=0.38, rate_func=smooth)
                slot_w = (strip_w * target_eps) / 4.0
                x0 = strip_left + chosen_slot * slot_w
                x1 = x0 + slot_w
            else:
                self.play(code.step_to(6), run_time=0.24, rate_func=smooth)
                hl_slot.set_value(4.0)
                self.play(
                    code.step_to(7),
                    hl_alpha.animate.set_value(1.0),
                    q_up_rect.animate.set_fill(TEAL_HI).set_stroke(TEAL_HI, width=2.2),
                    run_time=0.40,
                    rate_func=smooth,
                )
                x0 = strip_left + target_eps * strip_w
                x1 = strip_right

            # 3b1b Brace + smooth equation reveal + direct action morph to Pong paddle
            brace = make_curly_brace(x0, x1, row2_y - row_h / 2 - 0.56, depth=0.18, color=C_WHITE)
            brace_lbl = MarkupText(brace_markup, font=SERIF, font_size=14.5, color=C_GREEN).next_to(brace, DOWN, buff=0.07)

            cell_center = np.array([(x0 + x1) / 2.0, row2_y, 0.0])
            act_src = Text(action_name, font=SERIF, font_size=15.0, weight=BOLD, color=C_YELLOW).set_z_index(20).move_to(cell_center)
            pad_lbl_dst = Text(action_name, font=SERIF, font_size=14.0, weight=BOLD, color=C_YELLOW if is_miss else C_GREEN).move_to(
                ai_pad.get_center() + LEFT * 0.36
            )

            self.play(
                Create(brace, run_time=0.42, rate_func=smooth),
                FadeIn(brace_lbl, shift=DOWN * 0.06, run_time=0.42, rate_func=smooth),
            )
            self.add(act_src)

            if is_miss:
                new_cap = MarkupText("<i>act</i> = DOWN  (explore miss)", font=SERIF, font_size=13.0, color=C_YELLOW).move_to(pong_caption)
                self.play(
                    ReplacementTransform(act_src, pad_lbl_dst, path_arc=-0.28),
                    Transform(pong_caption, new_cap),
                    ai_pad.animate.shift(DOWN * 0.36).set_fill(C_YELLOW),
                    ball.animate.move_to(pong_c + np.array([2.25, 0.42, 0])),
                    run_time=0.78,
                    rate_func=smooth,
                )
                self.play(FadeOut(pad_lbl_dst), run_time=0.20, rate_func=smooth)
            else:
                new_cap = MarkupText("<i>act</i> = <i>greedy</i> (UP · clean return)", font=SERIF, font_size=13.0, color=C_GREEN).move_to(pong_caption)
                hit_pt = pong_c + np.array([1.97, 0.32, 0])
                self.play(
                    ReplacementTransform(act_src, pad_lbl_dst, path_arc=-0.25),
                    Transform(pong_caption, new_cap),
                    ai_pad.animate.move_to(pong_c + np.array([2.10, 0.32, 0])).set_fill(C_GREEN),
                    ball.animate.move_to(hit_pt),
                    run_time=0.74,
                    rate_func=smooth,
                )
                self.play(
                    Flash(hit_pt, color=C_GREEN, line_length=0.16, flash_radius=0.20, run_time=0.30),
                    FadeOut(pad_lbl_dst),
                    ball.animate.move_to(pong_c + np.array([-0.25, -0.04, 0])),
                    run_time=0.55,
                    rate_func=linear,
                )

            self.wait(0.65)
            return brace, brace_lbl

        # ── Cycle 1: Early Training (eps = 0.80, u = 0.70 -> Explore DOWN) ──
        br1, brl1 = run_cycle(
            target_eps=0.80,
            start_u=0.18,
            final_u=0.70,
            chosen_slot=3,
            action_name="DOWN",
            brace_markup='<i>P</i>(“DOWN”) = <i>ε</i> / 4',
            is_miss=True,
        )

        reset_cap = MarkupText("<i>act</i> → Pong paddle", font=SERIF, font_size=13.0, color=C_MUTED).move_to(pong_caption)
        self.play(
            FadeOut(br1), FadeOut(brl1),
            dart_alpha.animate.set_value(0.0),
            hl_alpha.animate.set_value(0.0),
            Transform(pong_caption, reset_cap),
            ai_pad.animate.move_to(ai_pad_base).set_fill(TEAL_ACC),
            ball.animate.move_to(ball_start),
            run_time=0.45,
            rate_func=smooth,
        )

        # ── Cycle 2: Late Training (eps = 0.05, u = 0.58 -> Exploit greedy UP) ──
        run_cycle(
            target_eps=0.05,
            start_u=0.92,
            final_u=0.58,
            chosen_slot=4,
            action_name="UP",
            brace_markup='<i>P</i>(<i>greedy</i> = “UP”) = 1 − <i>ε</i> = 0.95',
            is_miss=False,
        )
        self.wait(0.85)
