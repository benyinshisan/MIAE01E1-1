"""Act 1B · Deep Q-Network Formula Morphing & Live Update (4 click-pauses, borderless 3b1b).

Pairs the Living Pong stage with token-by-token 3Blue1Brown formula morphing,
color-coded term highlighting, and live Q-bar residual updates — zero colored text boxes:
  Beat 1: Neural approximator Q_θ(s, a) — pixels pass through CNN layers to predict Q-values
  Beat 2: Bellman equation — smooth token-level formula morph from infinite sum to target y
  Beat 3: TD Loss L(θ) = (y - Q_θ(s, a))² — live bar slides toward target as TD error shrinks
  Beat 4: Why Replay Buffer & Target Network θ⁻ stabilize learning + bridge to Act 2
"""
from __future__ import annotations

import numpy as np
from manim import *
from manim_slides import Slide

BG_COLOR = "#0F1115"
COURT_BG = "#141821"
BORDER_COL = "#2A3040"
TEXT_MAIN = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
CYAN = "#58C4DD"
GOLD = "#E5B567"
GREEN = "#83C167"
RED = "#E06C75"
SLATE = "#64748B"

FONT_SERIF = "Liberation Serif"
FONT_SANS = "Liberation Sans"
FONT_MONO = "Liberation Mono"


def mtex(markup: str, size: float = 28, color: str = TEXT_MAIN) -> MarkupText:
    return MarkupText(markup, font=FONT_SERIF, font_size=size, color=color)


class Act1bDQNFormulaFlow(Slide):
    def construct(self) -> None:
        self.camera.background_color = ManimColor(BG_COLOR)

        # ---- Borderless 3b1b Header ----
        title = MarkupText(
            f"Act 1 · How <span foreground='{GOLD}'>DQN</span> Learns from Experience",
            font=FONT_SERIF,
            font_size=34,
            color=TEXT_MAIN,
        ).to_edge(UP, buff=0.32)
        h_rule = Line(LEFT * 5.8, RIGHT * 5.8, stroke_width=1.2, color=BORDER_COL).next_to(title, DOWN, buff=0.14)
        accent_rule = Line(LEFT * 1.1, RIGHT * 1.1, stroke_width=2.6, color=GOLD).move_to(h_rule.get_center())

        # ---- BEAT 1: Borderless CNN Q_θ(s, a) Pipeline ----
        mini_court = Rectangle(
            width=2.1, height=1.45,
            fill_color=COURT_BG, fill_opacity=1.0,
            stroke_color=CYAN, stroke_width=1.6,
        ).move_to(LEFT * 5.05 + UP * 0.45)
        mini_pad_l = Rectangle(width=0.06, height=0.34, fill_color=TEXT_MUTED, fill_opacity=0.85, stroke_width=0).move_to(mini_court.get_center() + LEFT * 0.85)
        mini_pad_r = Rectangle(width=0.06, height=0.34, fill_color=CYAN, fill_opacity=0.95, stroke_width=0).move_to(mini_court.get_center() + RIGHT * 0.85 + UP * 0.15)
        mini_ball = Dot(mini_court.get_center() + RIGHT * 0.18 + UP * 0.12, radius=0.05, color=GOLD)
        in_lbl = mtex("<i>s</i><sub>t</sub>  (4×84×84)", 18, CYAN).next_to(mini_court, DOWN, buff=0.22)
        input_grp = VGroup(mini_court, mini_pad_l, mini_pad_r, mini_ball, in_lbl)

        def make_stack(n: int, w: float, h: float, col: str, pos: np.ndarray) -> VGroup:
            layers = VGroup()
            for i in range(n):
                r = Rectangle(
                    width=w, height=h,
                    fill_color=col, fill_opacity=0.16,
                    stroke_color=col, stroke_width=1.4,
                ).move_to(pos + RIGHT * i * 0.11 + DOWN * i * 0.08)
                layers.add(r)
            return layers

        conv1 = make_stack(3, 1.05, 1.25, CYAN, LEFT * 2.55 + UP * 0.52)
        conv2 = make_stack(4, 0.82, 0.98, CYAN, LEFT * 0.65 + UP * 0.55)
        fc512 = Rectangle(width=0.34, height=1.55, fill_color=GOLD, fill_opacity=0.18, stroke_color=GOLD, stroke_width=1.6).move_to(RIGHT * 1.15 + UP * 0.45)

        c1_lbl = Text("Conv 1–3", font=FONT_MONO, font_size=13, color=TEXT_MUTED).move_to(LEFT * 1.55 + DOWN * 0.65)
        fc_lbl = Text("FC 512", font=FONT_MONO, font_size=13, color=GOLD).next_to(fc512, DOWN, buff=0.22)

        a1 = Arrow(mini_court.get_right(), conv1.get_left(), buff=0.15, color=TEXT_MUTED, stroke_width=1.8, max_tip_length_to_length_ratio=0.18)
        a2 = Arrow(conv1.get_right(), conv2.get_left(), buff=0.15, color=TEXT_MUTED, stroke_width=1.8, max_tip_length_to_length_ratio=0.18)
        a3 = Arrow(conv2.get_right(), fc512.get_left(), buff=0.15, color=TEXT_MUTED, stroke_width=1.8, max_tip_length_to_length_ratio=0.18)

        q_out_x = RIGHT * 3.85
        out_acts = [("UP", 1.84, GREEN), ("STAY", 0.72, SLATE), ("DOWN", 0.40, SLATE)]
        q_out_grp = VGroup()
        for idx, (nm, val, col) in enumerate(out_acts):
            yy = 0.95 - idx * 0.50
            lb = Text(nm, font=FONT_MONO, font_size=14, color=TEXT_MAIN if idx == 0 else TEXT_MUTED).move_to(q_out_x + LEFT * 1.35 + UP * yy)
            bg = Rectangle(width=1.85, height=0.22, fill_color=COURT_BG, fill_opacity=1.0, stroke_color=BORDER_COL, stroke_width=0.8)
            bg.align_to(q_out_x + LEFT * 0.85, LEFT).set_y(yy)
            fg = Rectangle(width=1.85 * (val / 2.2), height=0.22, fill_color=col, fill_opacity=0.92, stroke_width=0)
            fg.align_to(bg, LEFT).set_y(yy)
            vl = Text(f"+{val:.2f}", font=FONT_MONO, font_size=13, color=col if idx == 0 else TEXT_MUTED).next_to(bg, RIGHT, buff=0.14)
            q_out_grp.add(VGroup(lb, bg, fg, vl))
        out_lbl = mtex("<i>Q</i><sub>θ</sub>(<i>s</i><sub>t</sub>, <i>a</i>)", 22, GOLD).next_to(q_out_grp, DOWN, buff=0.24)
        a4 = Arrow(fc512.get_right(), q_out_grp.get_left(), buff=0.16, color=GOLD, stroke_width=1.8, max_tip_length_to_length_ratio=0.18)

        cnn_all = VGroup(input_grp, a1, conv1, a2, conv2, a3, fc512, c1_lbl, fc_lbl, a4, q_out_grp, out_lbl)

        b1_formula = mtex(
            f"Too many pixel states for a table  ⟹  "
            f"<span foreground='{GOLD}'><i>Q</i><sub>θ</sub>(<i>s</i>, <i>a</i>)</span>"
            f"  with 1.69M weights θ",
            size=22,
        ).to_edge(DOWN, buff=0.55)

        self.play(
            Write(title),
            Create(h_rule),
            Create(accent_rule),
            FadeIn(input_grp),
            run_time=0.8,
            rate_func=smooth,
        )
        self.play(
            LaggedStart(
                GrowArrow(a1), FadeIn(conv1),
                GrowArrow(a2), FadeIn(conv2),
                GrowArrow(a3), FadeIn(fc512),
                FadeIn(c1_lbl), FadeIn(fc_lbl),
                GrowArrow(a4), FadeIn(q_out_grp), FadeIn(out_lbl),
                lag_ratio=0.09,
            ),
            run_time=1.35,
            rate_func=smooth,
        )
        self.play(
            Write(b1_formula),
            Indicate(out_lbl, color=GOLD, scale_factor=1.12),
            run_time=0.8,
            rate_func=smooth,
        )
        self.next_slide()

        # ---- BEAT 2: Bellman Equation — Token-by-Token Smooth Morph ----
        step2_sub = Text("How do we know the right Q-value without knowing the future?", font=FONT_SERIF, slant=ITALIC, font_size=21, color=TEXT_MUTED)
        step2_sub.move_to(UP * 2.15)

        # Build equation 1 as individual tokens so shared tokens (r, +, γ) physically slide into eq 2!
        s1_lhs = mtex("<i>Q</i>(<i>s</i>, <i>a</i>)", 34, CYAN)
        s1_eq = mtex("=", 34, TEXT_MAIN)
        s1_r = mtex("<i>r</i>", 34, GREEN)
        s1_plus = mtex("+", 34, TEXT_MAIN)
        s1_gam = mtex("γ", 34, GOLD)
        s1_tail = mtex("( <i>r</i>′ + γ<i>r</i>″ + γ<sup>2</sup><i>r</i>‴ + … )", 32, TEXT_MUTED)
        eq_sum = VGroup(s1_lhs, s1_eq, s1_r, s1_plus, s1_gam, s1_tail).arrange(RIGHT, buff=0.22).move_to(UP * 0.55)

        # Target equation 2 tokens in final layout
        s2_lhs = mtex("<i>y</i>", 38, GOLD)
        s2_eq = mtex("=", 38, TEXT_MAIN)
        s2_r = mtex("<i>r</i>", 38, GREEN)
        s2_plus = mtex("+", 38, TEXT_MAIN)
        s2_gam = mtex("γ", 38, GOLD)
        s2_tail = mtex("max<sub><i>a</i>′</sub> <i>Q</i><sub>θ⁻</sub>(<i>s</i>′, <i>a</i>′)", 36, CYAN)
        eq_bellman = VGroup(s2_lhs, s2_eq, s2_r, s2_plus, s2_gam, s2_tail).arrange(RIGHT, buff=0.22).move_to(UP * 0.55)

        ann_r = VGroup(
            Line(UP * 0.14, DOWN * 0.16, color=GREEN, stroke_width=1.8),
            Text("immediate score", font=FONT_SANS, font_size=15, color=GREEN),
        ).arrange(DOWN, buff=0.08).next_to(s2_r, DOWN, buff=0.22)

        ann_q = VGroup(
            Line(UP * 0.14, DOWN * 0.16, color=CYAN, stroke_width=1.8),
            Text("best next-frame estimate", font=FONT_SANS, font_size=15, color=CYAN),
        ).arrange(DOWN, buff=0.08).next_to(s2_tail, DOWN, buff=0.22)

        bellman_note = Text("Bootstrapping: use one step of real Pong + our best guess of what comes next.", font=FONT_SANS, font_size=17, color=TEXT_MUTED)
        bellman_note.to_edge(DOWN, buff=0.55)

        self.play(
            FadeOut(cnn_all),
            FadeOut(b1_formula),
            FadeIn(step2_sub),
            Write(eq_sum),
            run_time=0.95,
            rate_func=smooth,
        )
        self.play(
            Indicate(s1_tail, color=CYAN, scale_factor=1.06),
            run_time=0.55,
            rate_func=smooth,
        )
        # True 3b1b token-by-token morph!
        self.play(
            ReplacementTransform(s1_lhs, s2_lhs),
            ReplacementTransform(s1_eq, s2_eq),
            ReplacementTransform(s1_r, s2_r),
            ReplacementTransform(s1_plus, s2_plus),
            ReplacementTransform(s1_gam, s2_gam),
            ReplacementTransform(s1_tail, s2_tail),
            run_time=1.05,
            rate_func=smooth,
        )
        self.play(
            FadeIn(ann_r, shift=UP * 0.08),
            FadeIn(ann_q, shift=UP * 0.08),
            FadeIn(bellman_note, shift=UP * 0.08),
            run_time=0.75,
            rate_func=smooth,
        )
        self.next_slide()

        # ---- BEAT 3: TD Loss & Live Prediction Gauge Update ----
        loss_eq = mtex(
            f"<span foreground='{RED}'>ℒ(θ)</span>  =  "
            f"( <span foreground='{GOLD}'><i>y</i></span>  −  "
            f"<span foreground='{CYAN}'><i>Q</i><sub>θ</sub>(<i>s</i>, <i>a</i>)</span> )<sup>2</sup>",
            size=36,
        ).move_to(UP * 0.55)

        grad_eq = mtex(
            "θ  ←  θ  −  α ∇<sub>θ</sub> ℒ(θ)",
            size=25,
            color=TEXT_MUTED,
        ).next_to(loss_eq, DOWN, buff=0.32)

        gauge_y = DOWN * 1.45
        gauge_track = Line(LEFT * 3.6, RIGHT * 3.6, color=BORDER_COL, stroke_width=6).move_to(gauge_y)
        target_x = 2.15
        q_tracker = ValueTracker(-1.45)

        target_tick = Line(UP * 0.28, DOWN * 0.28, color=GOLD, stroke_width=3.2).move_to(RIGHT * target_x + gauge_y)
        target_lbl = mtex("<i>y</i> = +1.85", 21, GOLD).next_to(target_tick, UP, buff=0.14)

        pred_dot = always_redraw(lambda: Dot(RIGHT * q_tracker.get_value() + gauge_y, radius=0.11, color=CYAN))
        pred_lbl = always_redraw(lambda: Text(
            f"Q_θ = +{1.0 + q_tracker.get_value()*0.39:.2f}",
            font=FONT_MONO,
            font_size=17,
            color=CYAN,
        ).next_to(Dot(RIGHT * q_tracker.get_value() + gauge_y), DOWN, buff=0.22))

        err_brace = always_redraw(lambda: Line(
            RIGHT * q_tracker.get_value() + gauge_y,
            RIGHT * target_x + gauge_y,
            color=RED,
            stroke_width=5.5,
            stroke_opacity=0.85,
        ))
        err_lbl = Text("TD error shrinks", font=FONT_MONO, font_size=14, color=RED).move_to(RIGHT * 0.35 + gauge_y + UP * 0.45)

        self.play(
            FadeOut(VGroup(step2_sub, ann_r, ann_q, bellman_note)),
            eq_bellman.animate.scale(0.70).move_to(UP * 1.92),
            Write(loss_eq),
            run_time=0.85,
            rate_func=smooth,
        )
        self.play(
            FadeIn(grad_eq),
            Create(gauge_track),
            Create(target_tick),
            FadeIn(target_lbl),
            FadeIn(err_brace),
            FadeIn(pred_dot),
            FadeIn(pred_lbl),
            FadeIn(err_lbl),
            run_time=0.75,
            rate_func=smooth,
        )
        self.play(
            q_tracker.animate.set_value(1.98),
            Indicate(grad_eq, color=GREEN, scale_factor=1.08),
            run_time=1.35,
            rate_func=smooth,
        )
        self.next_slide()

        # ---- BEAT 4: Two Stabilizers (Replay Buffer + Target Network θ⁻) ----
        stab_left_x = LEFT * 3.15
        stab_right_x = RIGHT * 3.15
        mid_y = DOWN * 0.65

        ring = Circle(radius=0.82, stroke_color=CYAN, stroke_width=2.0, fill_opacity=0.04, fill_color=CYAN).move_to(stab_left_x + mid_y)
        ring_dots = VGroup()
        picked = {1, 5, 8, 12}
        for k in range(14):
            ang = 2 * np.pi * k / 14.0
            pt = ring.get_center() + 0.82 * np.array([np.cos(ang), np.sin(ang), 0.0])
            is_p = k in picked
            ring_dots.add(Dot(pt, radius=0.075 if is_p else 0.045, color=GOLD if is_p else SLATE))
        rb_title = Text("1. Experience Replay", font=FONT_SERIF, font_size=22, color=CYAN).next_to(ring, UP, buff=0.22)
        rb_sub = Text("Sample random past frames\nso batches aren't correlated", font=FONT_SANS, font_size=14, color=TEXT_MUTED, line_spacing=1.2).next_to(ring, DOWN, buff=0.2)

        th_online = mtex("θ", 40, CYAN).move_to(stab_right_x + LEFT * 1.15 + mid_y)
        th_target = mtex("θ<sup>−</sup>", 40, GOLD).move_to(stab_right_x + RIGHT * 1.15 + mid_y)
        copy_arr = Arrow(th_online.get_right(), th_target.get_left(), buff=0.22, color=GOLD, stroke_width=2.4)
        copy_lbl = Text("sync every 10k", font=FONT_MONO, font_size=12.5, color=GOLD).next_to(copy_arr, UP, buff=0.1)
        tn_title = Text("2. Frozen Target Network", font=FONT_SERIF, font_size=22, color=GOLD).move_to(stab_right_x + UP * 0.42)
        tn_sub = Text("Keep target y steady\ninstead of chasing a moving goalpost", font=FONT_SANS, font_size=14, color=TEXT_MUTED, line_spacing=1.2).move_to(stab_right_x + DOWN * 1.92)

        bridge = Text(
            "Algorithm ready. Now let's watch it actually learn Pong →",
            font=FONT_SERIF, slant=ITALIC, font_size=21, color=GOLD,
        ).to_edge(DOWN, buff=0.35)

        self.play(
            FadeOut(VGroup(grad_eq, gauge_track, target_tick, target_lbl, err_brace, pred_dot, pred_lbl, err_lbl)),
            loss_eq.animate.scale(0.75).move_to(UP * 1.25),
            FadeIn(VGroup(ring, ring_dots, rb_title, rb_sub), shift=UP * 0.1),
            FadeIn(VGroup(th_online, th_target, copy_arr, copy_lbl, tn_title, tn_sub), shift=UP * 0.1),
            run_time=0.95,
            rate_func=smooth,
        )
        self.play(
            Indicate(copy_arr, color=GOLD, scale_factor=1.12),
            FadeIn(bridge, shift=UP * 0.08),
            run_time=0.8,
            rate_func=smooth,
        )
        self.wait(0.25)
