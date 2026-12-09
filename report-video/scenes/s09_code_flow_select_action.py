"""Visual-First Pseudocode-to-Graphics Animation: Epsilon-Greedy Action Selection.

Layout (matches CodeFlowVisualQUpdate):
- Top-Right (~34%): Compact VS Code Dark+ pseudocode card (`select_action.py`).
- Bottom-Right (~34%): Live mini Pong court reacting to each sampled action.
- Large Left Stage (~62%):
  * Option #1: Stacked Probability Bar + Random Dart (`u ~ U(0, 1)`) morphing smoothly
    as epsilon decays from Early Training (eps=0.80) to Late Training (eps=0.05).
  * Bottom-Left sub-card: Visual epsilon-decay curve with moving step marker.
  * Bottom-Right sub-card: 4-action Q-value mini bars highlighting `argmax Q = UP`.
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
    VSCODE_BG,
    VSCODE_BORDER,
    VSCODE_HEADER,
    VSCODE_LINE_BORDER,
    VSCODE_LINE_HL,
    VSCODE_TEXT,
    tokenize_python_line,
)

BG_CANVAS = "#16181D"
STAGE_BG = "#1B1F27"
SUBCARD_BG = "#13171F"
STAGE_BORDER = "#333A48"

C_BLUE = "#58C4DD"
C_PURPLE = "#C77DFF"
C_GREEN = "#83C167"
C_GOLD = "#F4D03F"
C_RED = "#FC6255"
C_TEAL = "#5CD0B3"
C_MUTED = "#9AA4B6"
C_WHITE = "#F0F0F0"

PSEUDO_LINES = [
    "eps = decay(step)       # 1.0 -> 0.01",
    "u = random(0, 1)",
    "if u < eps:             # explore",
    "    return random_action()",
    "else:                   # exploit",
    "    return argmax Q(s, a)",
]


def make_pseudo_line(code: str, font_size: float = 13.0) -> MarkupText:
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


class CompactPseudocodeCard:
    def __init__(self, title: str, lines: list[str], width: float = 4.95, height: float = 3.15):
        self.bg = RoundedRectangle(
            corner_radius=0.12, width=width, height=height,
            fill_color=VSCODE_BG, fill_opacity=1.0,
            stroke_color=VSCODE_BORDER, stroke_width=1.6,
        )
        title_h = 0.38
        self.titlebar = Rectangle(
            width=width - 0.02, height=title_h,
            fill_color=VSCODE_HEADER, fill_opacity=1.0, stroke_width=0,
        ).align_to(self.bg, UP).shift(DOWN * 0.01)
        ty = self.titlebar.get_center()[1]

        dots = VGroup(
            Dot(radius=0.05, color="#FF5F56"),
            Dot(radius=0.05, color="#FFBD2E"),
            Dot(radius=0.05, color="#27C93F"),
        ).arrange(RIGHT, buff=0.08).align_to(self.titlebar, LEFT).shift(RIGHT * 0.16).set_y(ty)

        tab = Text(title, font="Liberation Mono", font_size=12.0, color=VSCODE_TEXT)
        tab.next_to(dots, RIGHT, buff=0.18).set_y(ty)

        self.code_mobs: list[MarkupText] = []
        self.row_ys: list[float] = []
        line_step = 0.43
        top_y = self.bg.get_top()[1] - title_h - 0.34
        left_x = self.bg.get_left()[0] + 0.30

        for i, src in enumerate(lines):
            y = top_y - i * line_step
            self.row_ys.append(y)
            m = make_pseudo_line(src, font_size=12.8)
            max_w = width - 0.44
            if m.width > max_w:
                m.scale(max_w / m.width)
            m.move_to([left_x + m.width / 2.0, y, 0])
            self.code_mobs.append(m)

        self.hl_bar = Rectangle(
            width=width - 0.08, height=line_step * 0.88,
            fill_color=VSCODE_LINE_HL, fill_opacity=0.45,
            stroke_color=VSCODE_LINE_BORDER, stroke_width=1.2,
        )
        self.arrow = Triangle(fill_color=VSCODE_ARROW, fill_opacity=1.0, stroke_width=0).scale(0.07).rotate(-PI / 2)
        self.hl_bar.move_to([self.bg.get_center()[0], self.row_ys[0], 0])
        self.arrow.move_to([self.bg.get_left()[0] + 0.15, self.row_ys[0], 0])

        self.group = VGroup(self.bg, self.titlebar, dots, tab, self.hl_bar, *self.code_mobs, self.arrow)

    def step_to(self, idx: int) -> AnimationGroup:
        y = self.code_mobs[idx].get_center()[1]
        return AnimationGroup(
            self.hl_bar.animate.set_y(y),
            self.arrow.animate.set_y(y),
            run_time=0.48,
        )


def ease_out_cubic(t: float) -> float:
    return 1.0 - (1.0 - t) ** 3


class CodeFlowVisualSelectAction(Scene):
    def construct(self):
        self.camera.background_color = BG_CANVAS

        # ── Header ────────────────────────────────────────────────────────
        title = Text(
            "How DQN Chooses Actions: ε-Greedy Exploration & Decay",
            font="Liberation Sans",
            font_size=24,
            weight=BOLD,
            color=C_WHITE,
        ).to_edge(UP, buff=0.22).to_edge(LEFT, buff=0.40)

        # ── Right Column: Compact Pseudocode (Top) + Mini Pong (Bottom) ──
        code_card = CompactPseudocodeCard(
            "select_action.py (pseudocode)", PSEUDO_LINES, width=4.95, height=3.15
        )
        code_card.group.move_to([4.22, 1.05, 0])

        pong_box = RoundedRectangle(
            corner_radius=0.12, width=4.95, height=2.25,
            fill_color="#11151C", fill_opacity=1.0,
            stroke_color=STAGE_BORDER, stroke_width=1.6,
        ).move_to([4.22, -1.92, 0])
        pong_hdr = Text(
            "Game Context: Live Pong Response",
            font="Liberation Sans", font_size=13, color=C_TEAL, weight=BOLD,
        ).align_to(pong_box, UL).shift(RIGHT * 0.16 + DOWN * 0.10)

        court_c = pong_box.get_center() + DOWN * 0.14
        net = DashedLine(
            court_c + UP * 0.72, court_c + DOWN * 0.72,
            color="#2E3646", stroke_width=1.5, dash_length=0.11,
        )
        opp_pad = RoundedRectangle(
            width=0.10, height=0.46, corner_radius=0.03,
            fill_color=C_MUTED, fill_opacity=0.65, stroke_width=0,
        ).move_to(court_c + np.array([-2.05, 0.15, 0]))

        ai_pad_base = court_c + np.array([2.05, -0.08, 0])
        ai_pad = RoundedRectangle(
            width=0.12, height=0.46, corner_radius=0.03,
            fill_color=C_BLUE, fill_opacity=1.0, stroke_color=C_WHITE, stroke_width=1.0,
        ).move_to(ai_pad_base)

        ball_start = court_c + np.array([-0.55, 0.12, 0])
        ball = Dot(ball_start, radius=0.07, color=C_WHITE)
        pong_tag = Text(
            "Waiting for action...",
            font="Liberation Sans", font_size=12, color=C_MUTED,
        ).move_to(pong_box.get_bottom() + UP * 0.20)
        pong_group = VGroup(pong_box, pong_hdr, net, opp_pad, ai_pad, ball, pong_tag)

        # ── Left Large Visual Stage (~62% width) ──────────────────────────
        stage = RoundedRectangle(
            corner_radius=0.14, width=8.25, height=5.55,
            fill_color=STAGE_BG, fill_opacity=1.0,
            stroke_color=STAGE_BORDER, stroke_width=1.6,
        ).move_to([-2.72, -0.44, 0])

        stage_hdr = Text(
            "Stacked Probability Bar  +  Random Dart",
            font="Liberation Sans", font_size=16, weight=BOLD, color=C_TEAL,
        ).align_to(stage, UL).shift(RIGHT * 0.26 + DOWN * 0.20)

        phase_pill_bg = RoundedRectangle(
            corner_radius=0.14, width=2.85, height=0.36,
            fill_color="#2A2418", fill_opacity=1.0,
            stroke_color=C_GOLD, stroke_width=1.3,
        ).align_to(stage, UR).shift(LEFT * 0.26 + DOWN * 0.16)
        phase_pill_txt = Text(
            "Early Training  (High ε)",
            font="Liberation Sans", font_size=12.5, weight=BOLD, color=C_GOLD,
        ).move_to(phase_pill_bg)

        # ── Stacked Probability Bar (always_redraw driven by eps_val) ─────
        bar_c = np.array([-2.72, 0.72, 0.0])
        bar_w = 7.30
        bar_h = 0.78
        bar_left = bar_c[0] - bar_w / 2
        bar_right = bar_c[0] + bar_w / 2

        eps_val = ValueTracker(0.80)
        dart_u = ValueTracker(0.50)

        explore_sub_colors = [C_PURPLE, C_RED, C_TEAL, C_GOLD]
        explore_sub_names = ["NOOP", "FIRE", "UP", "DOWN"]

        def build_stacked_bar():
            eps = float(np.clip(eps_val.get_value(), 0.04, 0.96))
            exp_w = bar_w * eps
            gre_w = bar_w * (1.0 - eps)
            g = VGroup()

            # Explore zone: 4 equal random-action slots
            slot_w = exp_w / 4.0
            for i, (sname, scol) in enumerate(zip(explore_sub_names, explore_sub_colors)):
                sx = bar_left + (i + 0.5) * slot_w
                rect = Rectangle(
                    width=slot_w, height=bar_h,
                    fill_color=scol, fill_opacity=0.68,
                    stroke_color=BG_CANVAS, stroke_width=1.4,
                ).move_to([sx, bar_c[1], 0])
                g.add(rect)
                if slot_w > 0.75:
                    t = Text(sname, font="Liberation Sans", font_size=12, weight=BOLD, color=BG_CANVAS).move_to(rect)
                    g.add(t)

            # Gold outline around Explore zone
            exp_box = Rectangle(
                width=exp_w, height=bar_h,
                fill_opacity=0.0, stroke_color=C_GOLD, stroke_width=2.4,
            ).move_to([bar_left + exp_w / 2, bar_c[1], 0])
            g.add(exp_box)

            # Exploit zone: greedy argmax Q (UP)
            gre_rect = Rectangle(
                width=gre_w, height=bar_h,
                fill_color=C_BLUE, fill_opacity=0.88,
                stroke_color=C_BLUE, stroke_width=2.0,
            ).move_to([bar_left + exp_w + gre_w / 2, bar_c[1], 0])
            g.add(gre_rect)
            if gre_w > 2.0:
                t_g = Text(
                    "Exploit: argmax Q  (UP)",
                    font="Liberation Sans", font_size=14, weight=BOLD, color=BG_CANVAS,
                ).move_to(gre_rect)
                g.add(t_g)
            elif gre_w > 0.95:
                t_g = Text(
                    "argmax UP",
                    font="Liberation Sans", font_size=12, weight=BOLD, color=BG_CANVAS,
                ).move_to(gre_rect)
                g.add(t_g)

            # Vertical epsilon threshold divider
            div_x = bar_left + exp_w
            div_line = Line(
                [div_x, bar_c[1] + bar_h / 2 + 0.16, 0],
                [div_x, bar_c[1] - bar_h / 2 - 0.22, 0],
                color=C_WHITE, stroke_width=2.8,
            )
            eps_badge_bg = RoundedRectangle(
                corner_radius=0.08, width=0.92, height=0.28,
                fill_color="#232938", fill_opacity=1.0,
                stroke_color=C_WHITE, stroke_width=1.2,
            ).move_to([np.clip(div_x, bar_left + 0.50, bar_right - 0.50), bar_c[1] - bar_h / 2 - 0.38, 0])
            eps_badge_txt = Text(
                f"ε = {eps:.2f}", font="Liberation Mono", font_size=11.5, weight=BOLD, color=C_WHITE,
            ).move_to(eps_badge_bg)
            g.add(div_line, eps_badge_bg, eps_badge_txt)

            # Zone captions below the bar (only show if enough width)
            if exp_w > 1.8:
                l_exp = Text(
                    "u < ε  →  Explore (Random)",
                    font="Liberation Sans", font_size=12.5, color=C_GOLD,
                ).move_to([bar_left + exp_w / 2, bar_c[1] - bar_h / 2 - 0.72, 0])
                g.add(l_exp)
            if gre_w > 2.2:
                l_gre = Text(
                    "u ≥ ε  →  Exploit (Greedy Q)",
                    font="Liberation Sans", font_size=12.5, color=C_BLUE,
                ).move_to([bar_left + exp_w + gre_w / 2, bar_c[1] - bar_h / 2 - 0.72, 0])
                g.add(l_gre)

            return g

        stacked_bar = always_redraw(build_stacked_bar)

        def build_dart():
            u = float(np.clip(dart_u.get_value(), 0.02, 0.98))
            dx = bar_left + u * bar_w
            is_explore = u < eps_val.get_value()
            col = C_GOLD if is_explore else C_BLUE
            tri = Triangle(
                fill_color=C_WHITE, fill_opacity=1.0,
                stroke_color=col, stroke_width=2.0,
            ).scale(0.15).rotate(PI).move_to([dx, bar_c[1] + bar_h / 2 + 0.22, 0])
            lbl = Text(
                "u ~ U(0, 1)", font="Liberation Mono", font_size=12.5, weight=BOLD, color=col,
            ).move_to([np.clip(dx, bar_left + 0.75, bar_right - 0.75), bar_c[1] + bar_h / 2 + 0.52, 0])
            return VGroup(tri, lbl)

        dart = always_redraw(build_dart)

        # ── Lower Row Inside Left Stage: Decay Curve + Q-Argmax Mini Bars ─
        sub_y = -1.92
        sub_w, sub_h = 3.55, 2.02

        # Left Sub-Card: Epsilon Decay Curve
        decay_card = RoundedRectangle(
            corner_radius=0.10, width=sub_w, height=sub_h,
            fill_color=SUBCARD_BG, fill_opacity=1.0,
            stroke_color=STAGE_BORDER, stroke_width=1.2,
        ).move_to([-4.62, sub_y, 0])
        decay_hdr = Text(
            "ε-Decay Over Training", font="Liberation Sans", font_size=12.5, weight=BOLD, color=C_GOLD,
        ).align_to(decay_card, UL).shift(RIGHT * 0.16 + DOWN * 0.12)

        ax_origin = decay_card.get_corner(DL) + np.array([0.42, 0.36, 0])
        ax_w, ax_h = 2.75, 1.12
        x_axis = Line(ax_origin, ax_origin + RIGHT * ax_w, color=C_MUTED, stroke_width=1.5)
        y_axis = Line(ax_origin, ax_origin + UP * ax_h, color=C_MUTED, stroke_width=1.5)
        lbl_1 = Text("1.0", font="Liberation Mono", font_size=10, color=C_MUTED).next_to(ax_origin + UP * ax_h, LEFT, buff=0.06)
        lbl_0 = Text("0.0", font="Liberation Mono", font_size=10, color=C_MUTED).next_to(ax_origin, LEFT, buff=0.06)
        lbl_step = Text("Training Steps →", font="Liberation Sans", font_size=10, color=C_MUTED).next_to(x_axis, DOWN, buff=0.08)

        # Piecewise linear decay curve (matching Nature DQN)
        p_start = ax_origin + UP * ax_h
        p_knee = ax_origin + np.array([ax_w * 0.72, ax_h * 0.06, 0])
        p_end = ax_origin + np.array([ax_w, ax_h * 0.06, 0])
        decay_curve = VMobject(color=C_GOLD, stroke_width=2.8).set_points_as_corners([p_start, p_knee, p_end])

        # Moving dot tied to eps_val
        def build_decay_dot():
            eps = float(np.clip(eps_val.get_value(), 0.05, 1.0))
            frac = np.clip((1.0 - eps) / 0.95, 0.0, 1.0)
            px = ax_origin[0] + frac * ax_w * 0.72
            py = ax_origin[1] + eps * ax_h
            return VGroup(
                Dot([px, py, 0], radius=0.09, color=C_WHITE, stroke_color=C_GOLD, stroke_width=2.4),
            )

        decay_dot = always_redraw(build_decay_dot)
        decay_group = VGroup(decay_card, decay_hdr, x_axis, y_axis, lbl_1, lbl_0, lbl_step, decay_curve)

        # Right Sub-Card: Policy Q(s, a) Mini-Bars (argmax = UP)
        q_card = RoundedRectangle(
            corner_radius=0.10, width=sub_w, height=sub_h,
            fill_color=SUBCARD_BG, fill_opacity=1.0,
            stroke_color=STAGE_BORDER, stroke_width=1.2,
        ).move_to([-0.82, sub_y, 0])
        q_hdr = Text(
            "Policy Net: argmax Q(s, a)", font="Liberation Sans", font_size=12.5, weight=BOLD, color=C_BLUE,
        ).align_to(q_card, UL).shift(RIGHT * 0.16 + DOWN * 0.12)

        q_base_y = q_card.get_bottom()[1] + 0.42
        q_heights = [0.42, 0.28, 1.08, 0.52]
        q_names = ["NOOP", "FIRE", "UP", "DOWN"]
        q_bars = VGroup()
        q_up_bar = None
        for i, (qn, qh) in enumerate(zip(q_names, q_heights)):
            bx = q_card.get_center()[0] + (i - 1.5) * 0.76
            is_best = qn == "UP"
            b = Rectangle(
                width=0.44, height=qh,
                fill_color=C_BLUE if is_best else "#3C465A",
                fill_opacity=0.92 if is_best else 0.70,
                stroke_color=C_WHITE if is_best else STAGE_BORDER,
                stroke_width=1.6 if is_best else 1.0,
            ).move_to([bx, q_base_y + qh / 2, 0])
            tl = Text(
                qn, font="Liberation Sans", font_size=10.5,
                weight=BOLD if is_best else NORMAL,
                color=C_BLUE if is_best else C_MUTED,
            ).move_to([bx, q_base_y - 0.18, 0])
            q_bars.add(b, tl)
            if is_best:
                q_up_bar = b

        q_baseline = Line(
            [q_card.get_left()[0] + 0.25, q_base_y, 0],
            [q_card.get_right()[0] - 0.25, q_base_y, 0],
            color=STAGE_BORDER, stroke_width=1.2,
        )
        q_group = VGroup(q_card, q_hdr, q_baseline, q_bars)

        # Bottom summary strip
        bottom_note = Text(
            "Early: wide explore zone → random trials   |   Late: wide exploit zone → argmax Q",
            font="Liberation Sans", font_size=13.5, color=C_MUTED,
        ).to_edge(DOWN, buff=0.16)

        # ==================================================================
        # ACT 0: Entrance
        # ==================================================================
        self.play(
            FadeIn(title, shift=DOWN * 0.12),
            FadeIn(stage),
            FadeIn(stage_hdr),
            FadeIn(phase_pill_bg),
            FadeIn(phase_pill_txt),
            FadeIn(code_card.group),
            FadeIn(pong_group),
            run_time=0.85,
        )
        self.play(
            FadeIn(stacked_bar),
            FadeIn(dart),
            FadeIn(decay_group),
            FadeIn(decay_dot),
            FadeIn(q_group),
            FadeIn(bottom_note),
            run_time=0.85,
        )
        self.wait(0.6)

        # ==================================================================
        # ACT 1: Early Training (eps = 0.80 -> Explore -> random DOWN)
        # ==================================================================
        # Line 0: eps = decay(step)
        self.play(
            code_card.step_to(0),
            Indicate(decay_card, color=C_GOLD, scale_factor=1.02),
            run_time=0.65,
        )

        # Line 1: u = random(0, 1) -> dart sweeps and lands at 0.70 (inside DOWN slot of Explore!)
        self.play(code_card.step_to(1), run_time=0.45)
        self.play(dart_u.animate.set_value(0.15), run_time=0.35, rate_func=smooth)
        self.play(dart_u.animate.set_value(0.70), run_time=1.05, rate_func=ease_out_cubic)

        # Line 2 & 3: if u < eps: return random_action()
        self.play(code_card.step_to(2), run_time=0.45)
        self.play(code_card.step_to(3), run_time=0.45)

        # Highlight DOWN slot inside Explore zone + Pong paddle moves DOWN (misses high ball)
        down_slot_w = (bar_w * 0.80) / 4.0
        down_slot_x = bar_left + 3.5 * down_slot_w
        explore_hl = Rectangle(
            width=down_slot_w + 0.04, height=bar_h + 0.10,
            fill_opacity=0.0, stroke_color=C_WHITE, stroke_width=3.2,
        ).move_to([down_slot_x, bar_c[1], 0])

        new_pong_tag_1 = Text(
            "Explore → random DOWN (misses ball)",
            font="Liberation Sans", font_size=12, weight=BOLD, color=C_GOLD,
        ).move_to(pong_tag)

        self.play(
            Create(explore_hl),
            Transform(pong_tag, new_pong_tag_1),
            ai_pad.animate.shift(DOWN * 0.36).set_fill(C_GOLD),
            ball.animate.move_to(court_c + np.array([2.25, 0.42, 0])),
            run_time=0.85,
        )
        self.wait(1.1)

        # Reset Pong + fade highlight before decay
        self.play(
            FadeOut(explore_hl),
            ai_pad.animate.move_to(ai_pad_base).set_fill(C_BLUE),
            ball.animate.move_to(ball_start),
            run_time=0.50,
        )

        # ==================================================================
        # ACT 2: Epsilon Decays (0.80 -> 0.05) -> Late Training (Exploit)
        # ==================================================================
        new_pill_txt = Text(
            "Late Training  (Low ε)",
            font="Liberation Sans", font_size=12.5, weight=BOLD, color=C_BLUE,
        ).move_to(phase_pill_bg)

        self.play(
            code_card.step_to(0),
            phase_pill_bg.animate.set_fill("#162533").set_stroke(C_BLUE),
            Transform(phase_pill_txt, new_pill_txt),
            eps_val.animate.set_value(0.05),
            run_time=1.55,
            rate_func=smooth,
        )
        self.wait(0.35)

        # Line 1: u = random(0, 1) -> dart sweeps and lands inside huge Exploit zone (u = 0.58)
        self.play(code_card.step_to(1), run_time=0.45)
        self.play(dart_u.animate.set_value(0.18), run_time=0.30, rate_func=smooth)
        self.play(dart_u.animate.set_value(0.58), run_time=1.05, rate_func=ease_out_cubic)

        # Line 4 & 5: else: return argmax Q(s, a)
        self.play(code_card.step_to(4), run_time=0.45)
        self.play(code_card.step_to(5), run_time=0.45)

        # Highlight Exploit zone + Q-argmax UP bar + Pong paddle intercepts and bounces ball!
        gre_w_late = bar_w * 0.95
        exploit_hl = Rectangle(
            width=gre_w_late + 0.04, height=bar_h + 0.10,
            fill_opacity=0.0, stroke_color=C_WHITE, stroke_width=3.2,
        ).move_to([bar_left + bar_w * 0.05 + gre_w_late / 2, bar_c[1], 0])
        q_up_hl = SurroundingRectangle(q_up_bar, color=C_WHITE, buff=0.04, stroke_width=2.6)

        new_pong_tag_2 = Text(
            "Exploit → argmax UP  (clean return ✓)",
            font="Liberation Sans", font_size=12, weight=BOLD, color=C_GREEN,
        ).move_to(pong_tag)

        # Step 1 of bounce: paddle rises & ball reaches paddle
        hit_pt = court_c + np.array([1.92, 0.34, 0])
        self.play(
            Create(exploit_hl),
            Create(q_up_hl),
            q_card.animate.set_stroke(C_BLUE, width=2.0),
            Transform(pong_tag, new_pong_tag_2),
            ai_pad.animate.move_to(court_c + np.array([2.05, 0.34, 0])).set_fill(C_GREEN),
            ball.animate.move_to(hit_pt),
            run_time=0.65,
            rate_func=linear,
        )
        # Step 2 of bounce: ball rebounds cleanly to the left!
        self.play(
            ball.animate.move_to(court_c + np.array([-0.20, -0.05, 0])),
            run_time=0.55,
            rate_func=linear,
        )
        self.wait(1.8)
