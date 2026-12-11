"""3Blue1Brown Master Style — Q-Update & Bellman TD Flow (TokyoNight 1080p60).

Follows manim-3b1b-codeflow:
- 1-to-1 variable binding: q_next, y, q_pred, delta, loss, target_Q
- Progressive Disclosure + TransformFromCopy with single smooth S-curve (no double_smooth)
- Huber clip jaws + physical bar pull + wave-sync into Target network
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

# Unified TokyoNight Palette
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

SERIF = "Georgia"
MONO = "Consolas"

PSEUDO_LINES = [
    "q_next = max_a target_Q(s', a)",
    "y      = r + gamma * q_next",
    "q_pred = policy_Q(s, act)",
    "delta  = y - q_pred",
    "loss   = huber_loss(delta, 1.0)",
    "theta -= learning_rate * grad(loss)",
    "if updates % 10000 == 0: sync()",
]


def make_pseudo_line(code: str, font_size: float = 11.2) -> MarkupText:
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
            m = make_pseudo_line(src, font_size=11.0)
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

    def value_origin(self, idx: int) -> np.ndarray:
        m = self.code_mobs[idx]
        x = min(m.get_right()[0] + 0.42, self.bg.get_right()[0] - 0.38)
        return np.array([x, m.get_center()[1], 0.0])

    def step_to(self, idx: int) -> AnimationGroup:
        y = self.code_mobs[idx].get_center()[1]
        return AnimationGroup(
            self.hl_bar.animate.set_y(y),
            self.arrow.animate.set_y(y),
            rate_func=smooth,
        )


class ThreeB1BQUpdateFlow(Scene):
    def construct(self):
        self.camera.background_color = BG_COLOR

        # ── Top-Left Title ───────────────────────────────────────────────
        title = MarkupText(
            "Bellman TD Update:  <i>y</i> − <i>Q</i>(<i>s</i>, <i>a</i>; <i>θ</i>)",
            font=SERIF, font_size=26.5, color=C_WHITE,
        ).move_to([-2.70, 3.36, 0])
        self.add(Text(
            "Nonterminal example · Four of six actions shown",
            font="Segoe UI", font_size=10.5, color=C_MUTED,
        ).move_to([-2.60, 3.04, 0]))

        # ── Top-Right Code Block ─────────────────────────────────────────
        code = FlatPseudocodeBlock("q_update.py", PSEUDO_LINES, width=5.05, height=3.25)
        code.group.move_to([4.18, 2.02, 0])

        # ── Bottom-Right Mini Pong (s -> s', r = +1) ──────────────────────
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
        opp_pad = Rectangle(width=0.10, height=0.46, fill_color="#565F89", fill_opacity=0.9, stroke_width=0).move_to(
            pong_c + LEFT * 2.10 + UP * 0.25
        )
        ai_pad = Rectangle(width=0.11, height=0.46, fill_color=TEAL_ACC, fill_opacity=1.0, stroke_width=0).move_to(
            pong_c + np.array([2.10, 0.18, 0.0])
        )
        ball = Dot(pong_c + np.array([0.85, 0.14, 0.0]), radius=0.068, color=C_WHITE)
        pong_cap = MarkupText(
            "Transition: <i>s</i>  —(UP)->  <i>s</i>′   (<span foreground=\"#9ECE6A\"><i>r</i> = +1.0</span>)",
            font=SERIF, font_size=12.8, color=C_MUTED,
        ).next_to(pong_box, DOWN, buff=0.14)
        pong_group = VGroup(pong_box, net, opp_pad, ai_pad, ball, pong_cap)

        # ── Left Stage: Dual Q-Value Bars (Policy θ vs Target θ⁻) ────────
        stage_left = -6.50
        stage_right = 1.25
        base_y = -0.95
        max_bar_h = 3.10  # corresponds to Q = 2.0

        def q_to_h(q: float) -> float:
            return max(0.08, (q / 2.0) * max_bar_h)

        # Axis & reference grid
        x_axis = Line([stage_left, base_y, 0], [stage_right, base_y, 0], color=C_WHITE, stroke_width=1.3)
        y_axis = Line([stage_left, base_y, 0], [stage_left, base_y + max_bar_h + 0.35, 0], color=C_WHITE, stroke_width=1.3)
        y_ticks = VGroup()
        for qv in (0.0, 0.5, 1.0, 1.5, 2.0):
            yy = base_y + q_to_h(qv) if qv > 0 else base_y
            y_ticks.add(Line([stage_left - 0.08, yy, 0], [stage_left + 0.04, yy, 0], color=C_MUTED, stroke_width=1.0))
            y_ticks.add(Text(f"{qv:.1f}", font=MONO, font_size=10.0, color=C_MUTED).next_to([stage_left - 0.10, yy, 0], LEFT, buff=0.06))
            if qv > 0:
                y_ticks.add(DashedLine([stage_left, yy, 0], [stage_right, yy, 0], dash_length=0.10, color="#292E42", stroke_width=0.9))

        legend_pol = VGroup(
            Square(side_length=0.16, fill_color=TEAL_ACC, fill_opacity=0.9, stroke_width=0),
            MarkupText("<i>policy_Q</i>(<i>s</i>, <i>a</i>; <i>θ</i>)", font=SERIF, font_size=12.5, color=TEAL_ACC),
        ).arrange(RIGHT, buff=0.08)
        legend_tgt = VGroup(
            Square(side_length=0.16, fill_color=C_PURPLE, fill_opacity=0.85, stroke_width=0),
            MarkupText('<i>target_Q</i>(<i>s</i>′, <i>a</i>; <i>θ</i><span size="68%" rise="4200">−</span>)', font=SERIF, font_size=12.5, color=C_PURPLE),
        ).arrange(RIGHT, buff=0.08)
        legends = VGroup(legend_pol, legend_tgt).arrange(RIGHT, buff=0.45).move_to([-2.62, 2.68, 0])

        actions = ["NOOP", "FIRE", "UP", "DOWN"]
        policy_init = [0.55, 0.42, 0.62, 0.48]
        target_init = [0.40, 0.35, 0.85, 0.30]

        q_pred_up = ValueTracker(0.62)
        target_up = ValueTracker(0.85)
        sync_alpha = ValueTracker(0.0)

        bar_w = 0.50
        group_xs = [stage_left + 1.15 + i * 1.82 for i in range(4)]

        # Static bars for non-UP actions
        other_bars = VGroup()
        act_labels = VGroup()
        for i, act_name in enumerate(actions):
            gx = group_xs[i]
            act_labels.add(Text(act_name, font=SERIF, font_size=13.5, color=C_WHITE if act_name == "UP" else C_MUTED).move_to([gx, base_y - 0.24, 0]))
            if act_name != "UP":
                ph = q_to_h(policy_init[i])
                th = q_to_h(target_init[i])
                pb = Rectangle(
                    width=bar_w, height=ph,
                    fill_color=TEAL_1, fill_opacity=0.82,
                    stroke_color=TEAL_ACC, stroke_width=1.1,
                ).move_to([gx - bar_w * 0.56, base_y + ph / 2.0, 0])
                tb = Rectangle(
                    width=bar_w, height=th,
                    fill_color="#2E2A4A", fill_opacity=0.82,
                    stroke_color=C_PURPLE, stroke_width=1.1,
                ).move_to([gx + bar_w * 0.56, base_y + th / 2.0, 0])
                other_bars.add(pb, tb)

        up_gx = group_xs[2]

        def build_up_pair():
            qp = float(q_pred_up.get_value())
            qt = float(target_up.get_value())
            sa = float(sync_alpha.get_value())
            ph = q_to_h(qp)
            th = q_to_h(qt)

            p_rect = Rectangle(
                width=bar_w, height=ph,
                fill_color=TEAL_ACC, fill_opacity=0.90,
                stroke_color=C_WHITE, stroke_width=1.5,
            ).move_to([up_gx - bar_w * 0.56, base_y + ph / 2.0, 0])

            t_fill = interpolate_color(ManimColor(C_PURPLE), ManimColor(TEAL_ACC), sa)
            t_rect = Rectangle(
                width=bar_w, height=th,
                fill_color=t_fill, fill_opacity=0.86,
                stroke_color=C_WHITE if sa > 0.3 else C_PURPLE, stroke_width=1.4,
            ).move_to([up_gx + bar_w * 0.56, base_y + th / 2.0, 0])

            p_lbl = Text(f"{qp:.2f}", font=MONO, font_size=11.5, color=TEAL_ACC, weight=BOLD).next_to(p_rect, UP, buff=0.06)
            t_lbl = Text(f"{qt:.2f}", font=MONO, font_size=11.5, color=t_fill, weight=BOLD).next_to(t_rect, UP, buff=0.06)
            return VGroup(p_rect, t_rect, p_lbl, t_lbl)

        up_pair = always_redraw(build_up_pair)

        # Lower-left math formula panel
        math_box = Rectangle(
            width=7.75, height=1.78,
            fill_color=PANEL_BG, fill_opacity=0.94,
            stroke_color=PANEL_BD, stroke_width=1.0,
        ).move_to([-2.62, -2.42, 0])
        math_eq = MarkupText(
            '<i>y</i> = <i>r</i> + <i>γ</i> · max<sub><i>a</i></sub> <i>Q</i>(<i>s</i>′, <i>a</i>; <i>θ</i><span size="68%" rise="4200">−</span>)   =   1.0 + 0.99 × 0.85   =   <span foreground="#FFD447"><b>1.84</b></span>',
            font=SERIF, font_size=14.2, color=C_WHITE,
        ).move_to([-2.62, -1.96, 0])
        huber_eq = MarkupText(
            '<i>δ</i> = <i>y</i> − <i>q</i><sub>pred</sub> = <span foreground="#F7768E">1.22</span>   ·   <i>L</i><sub>Huber</sub>(<i>δ</i>) = |<i>δ</i>| − 0.5   ·   |d<i>L</i>/d<i>δ</i>| ≤ 1',
            font=SERIF, font_size=13.5, color=C_MUTED,
        ).move_to([-2.62, -2.52, 0])
        sync_note = MarkupText(
            'Target Sync: <i>θ</i><span size="68%" rise="4200">−</span> &lt;- <i>θ</i> every 10,000 gradient updates',
            font=SERIF, font_size=12.5, color=TEAL_ACC,
        ).move_to([-2.62, -2.98, 0])

        # ==================================================================
        # ACT 0: Progressive Disclosure Entrance
        # ==================================================================
        self.play(
            Write(title, run_time=0.75, rate_func=smooth),
            Create(x_axis, run_time=0.60, rate_func=smooth),
            Create(y_axis, run_time=0.60, rate_func=smooth),
            FadeIn(y_ticks, legends),
        )
        self.play(
            LaggedStart(*[GrowFromEdge(b, DOWN, rate_func=rush_from) for b in other_bars], lag_ratio=0.06, run_time=0.65),
            FadeIn(up_pair, act_labels),
            FadeIn(code.bg, code.hdr, code.hl_bar, code.arrow),
            Create(code.rule),
            LaggedStart(*[FadeIn(cm, shift=RIGHT * 0.10) for cm in code.code_mobs], lag_ratio=0.04, run_time=0.65),
            FadeIn(pong_group, math_box),
        )

        # ==================================================================
        # STEP 1: Line 0 -> q_next = max_a target_Q(s', a) = 0.85
        # ==================================================================
        tgt_up_box = Rectangle(width=bar_w + 0.08, height=q_to_h(0.85) + 0.08, stroke_color=C_YELLOW, stroke_width=0).move_to(
            [up_gx + bar_w * 0.56, base_y + q_to_h(0.85) / 2.0, 0]
        )
        self.play(
            code.step_to(0),
            Circumscribe(tgt_up_box, color=C_YELLOW, buff=0.04, run_time=0.62),
        )
        qnext_src = Text("0.85", font=MONO, font_size=14.0, weight=BOLD, color=C_YELLOW).move_to(
            [up_gx + bar_w * 0.56, base_y + q_to_h(0.85) + 0.24, 0]
        )
        qnext_dst = Text("0.85", font=MONO, font_size=14.0, weight=BOLD, color=C_YELLOW).move_to(code.value_origin(0))
        self.play(TransformFromCopy(qnext_src, qnext_dst, path_arc=-0.35), run_time=0.62, rate_func=smooth)
        self.play(FadeOut(qnext_dst, scale=0.85), run_time=0.18, rate_func=smooth)

        # ==================================================================
        # STEP 2: Line 1 -> y = r + gamma * q_next = 1.84 -> Glowing Target Line
        # ==================================================================
        y_val = 1.84
        y_line_y = base_y + q_to_h(y_val)
        y_line = DashedLine([stage_left, y_line_y, 0], [stage_right, y_line_y, 0], dash_length=0.16, color=C_YELLOW, stroke_width=2.4)
        y_badge = MarkupText("<i>y</i> = 1.84", font=SERIF, font_size=14.5, color=C_YELLOW).move_to([stage_right - 0.65, y_line_y + 0.22, 0])

        y_num_src = Text("1.84", font=MONO, font_size=16.5, weight=BOLD, color=C_YELLOW).move_to(code.value_origin(1))
        self.play(code.step_to(1), FadeIn(y_num_src, scale=1.08), run_time=0.35, rate_func=smooth)
        self.play(
            ReplacementTransform(y_num_src, y_badge, path_arc=0.32),
            Create(y_line, run_time=0.65),
            FadeIn(math_eq, shift=UP * 0.08),
            run_time=0.72,
            rate_func=smooth,
        )
        self.play(Flash(y_badge.get_left() + LEFT * 0.15, color=C_YELLOW, line_length=0.14, flash_radius=0.18, run_time=0.30))

        # ==================================================================
        # STEP 3 & 4: Line 2 & 3 -> q_pred = 0.62, delta = y - q_pred = 1.22
        # ==================================================================
        pol_up_x = up_gx - bar_w * 0.56
        pol_top_y = base_y + q_to_h(0.62)
        self.play(code.step_to(2), run_time=0.32, rate_func=smooth)

        delta_arrow = DoubleArrow(
            [pol_up_x, pol_top_y + 0.04, 0],
            [pol_up_x, y_line_y - 0.04, 0],
            color=C_RED, stroke_width=2.6, tip_length=0.16, buff=0,
        )
        delta_lbl = MarkupText("<i>δ</i> = +1.22", font=SERIF, font_size=13.5, color=C_RED).next_to(delta_arrow, LEFT, buff=0.10)
        self.play(
            code.step_to(3),
            GrowArrow(delta_arrow, rate_func=smooth),
            FadeIn(delta_lbl, shift=LEFT * 0.08),
            run_time=0.62,
            rate_func=smooth,
        )

        # ==================================================================
        # STEP 5: Line 4 -> Huber Clip Jaws (clamp |delta| > 1.0)
        # ==================================================================
        clamp_top_y = base_y + q_to_h(0.62 + 1.0)
        jaw_top = Line([pol_up_x - 0.34, clamp_top_y, 0], [pol_up_x + 0.34, clamp_top_y, 0], color=C_GREEN, stroke_width=3.2)
        jaw_bot = Line([pol_up_x - 0.34, pol_top_y, 0], [pol_up_x + 0.34, pol_top_y, 0], color=C_GREEN, stroke_width=3.2)
        huber_badge = Text("|dL/dδ| ≤ 1", font=MONO, font_size=11.0, color=C_GREEN, weight=BOLD).next_to(jaw_top, LEFT, buff=0.10)

        self.play(
            code.step_to(4),
            Create(jaw_top), Create(jaw_bot),
            FadeIn(huber_badge, math_eq),
            FadeIn(huber_eq, shift=UP * 0.08),
            run_time=0.65,
            rate_func=smooth,
        )

        # ==================================================================
        # STEP 6: Line 5 -> Smooth Bar Pull Update (q_pred 0.62 -> 1.18)
        # ==================================================================
        self.play(
            code.step_to(5),
            q_pred_up.animate.set_value(1.18),
            FadeOut(delta_arrow), FadeOut(delta_lbl), FadeOut(jaw_top), FadeOut(jaw_bot), FadeOut(huber_badge),
            run_time=0.95,
            rate_func=smooth,
        )
        self.play(
            Flash([pol_up_x, base_y + q_to_h(1.18), 0], color=TEAL_ACC, line_length=0.15, flash_radius=0.18, run_time=0.32),
        )

        # ==================================================================
        # STEP 7: Line 6 -> Target Network Sync (theta^- <- theta)
        # ==================================================================
        sync_arc = CurvedArrow(
            [pol_up_x, base_y + q_to_h(1.18) + 0.36, 0],
            [up_gx + bar_w * 0.56, base_y + q_to_h(1.18) + 0.36, 0],
            angle=-0.65, color=C_GREEN, stroke_width=2.4, tip_length=0.15,
        )
        self.play(
            code.step_to(6),
            FadeIn(sync_note, shift=UP * 0.06),
            Create(sync_arc),
            target_up.animate.set_value(1.18),
            sync_alpha.animate.set_value(1.0),
            run_time=0.95,
            rate_func=smooth,
        )
        self.play(
            Flash([up_gx + bar_w * 0.56, base_y + q_to_h(1.18), 0], color=C_GREEN, line_length=0.16, flash_radius=0.20, run_time=0.35),
            FadeOut(sync_arc),
        )
        self.wait(0.85)
