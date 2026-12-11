"""Act 2 · Living Pong Evolution (0M -> 2.5M -> 5.0M) with 4 manim-slides click pauses (ZH).

Theme 1 Borderless 3b1b Blackboard (#0F1115):
  Click 1: 0M Random Policy (-20.7) — erratic paddle misses 2 serves in a row (0-2)
  Click 2: 2.5M Primary Archive (-6.72) — active movement, returns multi-hit slow rally, misses fast corner shot
  Click 3: 5.0M Matched Extension (+15.36) — crisp tracking & two winning returns past opponent
  Click 4: One-glance engineering check (3/3 seeds beat Human, weights frozen -> bridge to Challenger)
"""
from __future__ import annotations

import numpy as np
from manim import *
from manim_slides import Slide

BG_COLOR = "#0F1115"
COURT_BG = "#141821"
COURT_BD = "#2B3140"
C_TEXT = "#F1F5F9"
C_MUTED = "#94A3B8"
C_DIM = "#475569"
C_CYAN = "#58C4DD"
C_GOLD = "#E5B567"
C_GREEN = "#83C167"
C_CORAL = "#E06C75"

SERIF = "Noto Serif CJK SC"
SANS = "Noto Sans CJK SC"
MONO = "Noto Sans Mono CJK SC"


class Act2LivingPongEvolution(Slide):
    def construct(self):
        self.camera.background_color = ManimColor(BG_COLOR)

        # ── Title ────────────────────────────────────────────────────────
        title = MarkupText(
            "第二幕 · 见证 DQN 学会打 <span foreground='#83C167'>Pong</span>",
            font=SERIF, font_size=28.0, color=C_TEXT,
        ).move_to([0.0, 3.45, 0.0])
        rule_bg = Line([-5.8, 3.06, 0], [5.8, 3.06, 0], color=COURT_BD, stroke_width=1.0)
        rule_hi = Line([-1.3, 3.06, 0], [1.3, 3.06, 0], color=C_GREEN, stroke_width=2.2)

        # ── Left: Persistent Living Pong Court ───────────────────────────
        cc = np.array([-3.25, -0.15, 0.0])
        cw, ch = 6.2, 3.6
        court_box = Rectangle(
            width=cw, height=ch, fill_color=COURT_BG, fill_opacity=0.96,
            stroke_color=COURT_BD, stroke_width=1.4,
        ).move_to(cc)
        net = DashedLine(
            cc + UP * (ch / 2 - 0.14), cc + DOWN * (ch / 2 - 0.14),
            dash_length=0.12, color=COURT_BD, stroke_width=1.2,
        )
        l_pad = Rectangle(width=0.12, height=0.62, fill_color=C_MUTED, fill_opacity=0.9, stroke_width=0).move_to(
            cc + np.array([-cw / 2 + 0.34, 0.10, 0.0])
        )
        r_pad = Rectangle(width=0.12, height=0.62, fill_color=C_CYAN, fill_opacity=0.98, stroke_width=0).move_to(
            cc + np.array([cw / 2 - 0.34, -0.30, 0.0])
        )
        ball = Dot(cc + np.array([-2.2, 0.25, 0.0]), radius=0.09, color=C_GOLD)

        def make_score(l_val: int, r_val: int, r_col: str = C_CYAN) -> VGroup:
            sl = Text(str(l_val), font=MONO, font_size=20.0, weight=BOLD, color=C_MUTED)
            sep = Text(":", font=MONO, font_size=18.0, color=C_DIM)
            sr = Text(str(r_val), font=MONO, font_size=20.0, weight=BOLD, color=r_col)
            grp = VGroup(sl, sep, sr).arrange(RIGHT, buff=0.18)
            grp.move_to(cc + UP * (ch / 2 - 0.34))
            return grp

        score_hud = make_score(0, 0, C_CORAL)

        lbl_ai = Text("Nature DQN（右侧）", font=MONO, font_size=11.5, weight=BOLD, color=C_CYAN).next_to(
            court_box, UP, buff=0.12
        ).align_to(court_box, RIGHT)
        lbl_stage = Text("阶段 1：0M 步（初期失败）", font=MONO, font_size=12.0, weight=BOLD, color=C_CORAL).next_to(
            court_box, UP, buff=0.12
        ).align_to(court_box, LEFT)

        # ── Right: Real Learning Curve Axes (0M -> 5.0M, -21 -> +21) ─────
        ax_x0, ax_y0 = 0.95, -1.65
        ax_w, ax_h = 5.45, 3.55

        def pt(step_m: float, score: float) -> np.ndarray:
            x = ax_x0 + (step_m / 5.0) * ax_w
            y = ax_y0 + ((score + 21.0) / 42.0) * ax_h
            return np.array([x, y, 0.0])

        x_axis = Line([ax_x0, ax_y0, 0], [ax_x0 + ax_w, ax_y0, 0], color=COURT_BD, stroke_width=1.4)
        y_axis = Line([ax_x0, ax_y0, 0], [ax_x0, ax_y0 + ax_h, 0], color=COURT_BD, stroke_width=1.4)
        zero_line = DashedLine(pt(0, 0), pt(5.0, 0), dash_length=0.10, color=C_DIM, stroke_width=1.0)
        human_line = DashedLine(pt(0, 9.3), pt(5.0, 9.3), dash_length=0.12, color=C_GOLD, stroke_width=1.5)
        human_lbl = Text("人类基准 +9.3", font=MONO, font_size=11.0, weight=BOLD, color=C_GOLD).next_to(
            pt(5.0, 9.3), UP, buff=0.06
        ).align_to(pt(5.0, 9.3), RIGHT)

        y_ticks = VGroup(
            Text("+21", font=MONO, font_size=10.5, color=C_MUTED).next_to(pt(0, 21), LEFT, buff=0.10),
            Text("  0", font=MONO, font_size=10.5, color=C_MUTED).next_to(pt(0, 0), LEFT, buff=0.10),
            Text("-21", font=MONO, font_size=10.5, color=C_MUTED).next_to(pt(0, -21), LEFT, buff=0.10),
        )
        x_ticks = VGroup(
            Text("0M", font=MONO, font_size=10.5, color=C_MUTED).next_to(pt(0, -21), DOWN, buff=0.12),
            Text("2.5M", font=MONO, font_size=10.5, color=C_MUTED).next_to(pt(2.5, -21), DOWN, buff=0.12),
            Text("5.0M", font=MONO, font_size=10.5, color=C_MUTED).next_to(pt(5.0, -21), DOWN, buff=0.12),
        )
        curve_hdr = Text("Pong 评估得分（30 局均值）", font=SERIF, font_size=14.5, color=C_TEXT).move_to(
            [ax_x0 + ax_w / 2.0, ax_y0 + ax_h + 0.36, 0.0]
        )

        dot_0 = Dot(pt(0.0, -20.7), radius=0.085, color=C_CORAL)
        score_readout = Text("−20.7", font=MONO, font_size=26.0, weight=BOLD, color=C_CORAL).move_to([ax_x0 + 1.15, ax_y0 + 0.65, 0.0])

        # ==================================================================
        # CLICK 1: Stage 1 (0M) — Early Failure (2 consecutive misses)
        # ==================================================================
        self.play(
            Write(title, run_time=0.65, rate_func=smooth),
            Create(rule_bg, run_time=0.45), Create(rule_hi, run_time=0.45),
            FadeIn(court_box, net, l_pad, r_pad, ball, score_hud, lbl_ai, lbl_stage, run_time=0.50),
            Create(x_axis), Create(y_axis),
            FadeIn(zero_line, human_line, human_lbl, y_ticks, x_ticks, curve_hdr, dot_0, score_readout, run_time=0.50),
        )
        trail = TracedPath(ball.get_center, dissipating_time=0.30, stroke_color=C_GOLD, stroke_width=2.0, stroke_opacity=[0, 0.65])
        self.add(trail)

        status_txt = Text("初期失败：球拍随机乱抖、完全跟不上球路 → 连续失分", font=SANS, font_size=12.0, color=C_CORAL).next_to(
            court_box, DOWN, buff=0.18
        )
        self.play(FadeIn(status_txt, shift=UP * 0.05, run_time=0.25))

        # Rally 1: ball flies to top-right while paddle twitches down
        self.play(
            ball.animate.move_to(cc + np.array([0.4, 1.45, 0.0])),
            r_pad.animate.move_to(cc + np.array([cw / 2 - 0.34, -0.85, 0.0])).set_fill(C_CORAL),
            run_time=0.55, rate_func=linear,
        )
        self.play(
            ball.animate.move_to(cc + np.array([cw / 2 + 0.14, 0.85, 0.0])),
            r_pad.animate.move_to(cc + np.array([cw / 2 - 0.34, -1.25, 0.0])),
            run_time=0.55, rate_func=linear,
        )
        self.play(Transform(score_hud, make_score(1, 0, C_CORAL)), run_time=0.20)

        # Rally 2: ball flies to bottom-right while paddle jerks upward
        self.remove(trail)
        ball.move_to(cc + np.array([-2.2, -0.35, 0.0]))
        trail = TracedPath(ball.get_center, dissipating_time=0.30, stroke_color=C_GOLD, stroke_width=2.0, stroke_opacity=[0, 0.65])
        self.add(trail)
        self.play(
            ball.animate.move_to(cc + np.array([0.6, -1.45, 0.0])),
            r_pad.animate.move_to(cc + np.array([cw / 2 - 0.34, 0.55, 0.0])),
            run_time=0.55, rate_func=linear,
        )
        self.play(
            ball.animate.move_to(cc + np.array([cw / 2 + 0.14, -0.95, 0.0])),
            r_pad.animate.move_to(cc + np.array([cw / 2 - 0.34, 1.10, 0.0])),
            run_time=0.55, rate_func=linear,
        )
        self.play(Transform(score_hud, make_score(2, 0, C_CORAL)), run_time=0.20)
        self.remove(trail)
        self.next_slide()

        # ==================================================================
        # CLICK 2: Stage 2 (2.5M) — More Active Movement, Multi-Hit Rally then Miss
        # ==================================================================
        seg1_pts = [pt(0.0, -20.7), pt(0.8, -19.5), pt(1.5, -15.2), pt(2.0, -11.0), pt(2.5, -6.72)]
        curve_1 = VMobject(color=C_GOLD, stroke_width=3.0).set_points_smoothly(seg1_pts)
        dot_25 = Dot(pt(2.5, -6.72), radius=0.095, color=C_GOLD)
        lbl_stage_2 = Text("阶段 2：2.5M 步（中期动作增多）", font=MONO, font_size=12.0, weight=BOLD, color=C_GOLD).move_to(lbl_stage).align_to(court_box, LEFT)
        score_2 = Text("−6.72", font=MONO, font_size=26.0, weight=BOLD, color=C_GOLD).move_to(pt(2.5, -6.72) + UP * 0.42)
        status_2 = Text("中期进化：动作明显增多、能接住多拍慢球，但高速大角度球仍漏接", font=SANS, font_size=11.5, color=C_GOLD).move_to(status_txt)

        ball.move_to(cc + np.array([-2.3, -0.35, 0.0]))
        trail = TracedPath(ball.get_center, dissipating_time=0.30, stroke_color=C_GOLD, stroke_width=2.0, stroke_opacity=[0, 0.65])
        self.add(trail)
        hit_m1 = cc + np.array([cw / 2 - 0.44, 0.28, 0.0])
        self.play(
            Create(curve_1, run_time=0.85, rate_func=smooth),
            FadeIn(dot_25, run_time=0.30),
            ReplacementTransform(score_readout, score_2, run_time=0.55, rate_func=smooth),
            Transform(lbl_stage, lbl_stage_2, run_time=0.40),
            Transform(status_txt, status_2, run_time=0.40),
            Transform(score_hud, make_score(1, 1, C_GOLD), run_time=0.30),
            r_pad.animate.move_to(cc + np.array([cw / 2 - 0.34, 0.28, 0.0])).set_fill(C_GOLD),
            ball.animate.move_to(hit_m1),
            run_time=0.90, rate_func=smooth,
        )
        # Active return 1
        self.play(
            Flash(hit_m1, color=C_GOLD, line_length=0.14, flash_radius=0.18, run_time=0.22),
            ball.animate.move_to(cc + np.array([-cw / 2 + 0.44, 0.72, 0.0])),
            l_pad.animate.move_to(cc + np.array([-cw / 2 + 0.34, 0.72, 0.0])),
            r_pad.animate.move_to(cc + np.array([cw / 2 - 0.34, 0.05, 0.0])),
            run_time=0.60, rate_func=linear,
        )
        # Active return 2 (tracks down cleanly!)
        hit_m2 = cc + np.array([cw / 2 - 0.44, -0.45, 0.0])
        self.play(
            ball.animate.move_to(hit_m2),
            r_pad.animate.move_to(cc + np.array([cw / 2 - 0.34, -0.45, 0.0])),
            run_time=0.58, rate_func=linear,
        )
        self.play(
            Flash(hit_m2, color=C_GOLD, line_length=0.14, flash_radius=0.18, run_time=0.22),
            ball.animate.move_to(cc + np.array([-cw / 2 + 0.44, -0.82, 0.0])),
            l_pad.animate.move_to(cc + np.array([-cw / 2 + 0.34, -0.82, 0.0])),
            run_time=0.58, rate_func=linear,
        )
        # Opponent sends fast steep top-corner shot -> DQN moves up but arrives late!
        self.play(
            ball.animate.move_to(cc + np.array([0.8, -1.55, 0.0])),
            r_pad.animate.move_to(cc + np.array([cw / 2 - 0.34, -0.10, 0.0])),
            run_time=0.40, rate_func=linear,
        )
        self.play(
            ball.animate.move_to(cc + np.array([cw / 2 + 0.14, 1.15, 0.0])),
            r_pad.animate.move_to(cc + np.array([cw / 2 - 0.34, 0.45, 0.0])),
            run_time=0.48, rate_func=linear,
        )
        self.play(Transform(score_hud, make_score(2, 1, C_GOLD)), run_time=0.20)
        self.remove(trail)
        self.next_slide()

        # ==================================================================
        # CLICK 3: Stage 3 (5.0M) — Late Success (crisp defense + 2 winners!)
        # ==================================================================
        seg2_pts = [pt(2.5, -6.72), pt(3.1, 1.5), pt(3.8, 9.6), pt(4.4, 13.8), pt(5.0, 15.36)]
        curve_2 = VMobject(color=C_GREEN, stroke_width=3.2).set_points_smoothly(seg2_pts)
        dot_50 = Dot(pt(5.0, 15.36), radius=0.105, color=C_GREEN)
        lbl_stage_3 = Text("阶段 3：5.0M 步（后期成功）", font=MONO, font_size=12.0, weight=BOLD, color=C_GREEN).move_to(lbl_stage).align_to(court_box, LEFT)
        score_3 = Text("+15.36 ± 4.61", font=MONO, font_size=22.0, weight=BOLD, color=C_GREEN).move_to(pt(4.15, 18.8))
        status_3 = Text("后期成功：精准预判拦截、稳定反击得分 → 超越人类 (+9.3)", font=SANS, font_size=12.0, weight=BOLD, color=C_GREEN).move_to(status_txt)

        ball.move_to(cc + np.array([-2.3, 0.95, 0.0]))
        trail = TracedPath(ball.get_center, dissipating_time=0.30, stroke_color=C_GREEN, stroke_width=2.2, stroke_opacity=[0, 0.72])
        self.add(trail)
        hit_l1 = cc + np.array([cw / 2 - 0.44, -0.82, 0.0])
        self.play(
            Create(curve_2, run_time=0.95, rate_func=smooth),
            FadeIn(dot_50, run_time=0.30),
            ReplacementTransform(score_2, score_3, run_time=0.55, rate_func=smooth),
            Transform(lbl_stage, lbl_stage_3, run_time=0.40),
            Transform(status_txt, status_3, run_time=0.40),
            Transform(score_hud, make_score(0, 0, C_GREEN), run_time=0.30),
            ball.animate.move_to(hit_l1),
            r_pad.animate.move_to(cc + np.array([cw / 2 - 0.34, -0.82, 0.0])).set_fill(C_GREEN),
            run_time=0.95, rate_func=smooth,
        )
        # Winner 1: crisp angled return past left opponent
        self.play(
            Flash(hit_l1, color=C_GREEN, line_length=0.18, flash_radius=0.24, run_time=0.25),
            Flash(pt(5.0, 15.36), color=C_GREEN, line_length=0.14, flash_radius=0.20, run_time=0.25),
            ball.animate.move_to(cc + np.array([0.0, 1.50, 0.0])),
            l_pad.animate.move_to(cc + np.array([-cw / 2 + 0.34, -0.20, 0.0])),
            run_time=0.45, rate_func=linear,
        )
        self.play(
            ball.animate.move_to(cc + np.array([-cw / 2 - 0.14, 1.05, 0.0])),
            l_pad.animate.move_to(cc + np.array([-cw / 2 + 0.34, 0.35, 0.0])),
            run_time=0.45, rate_func=linear,
        )
        self.play(Transform(score_hud, make_score(0, 1, C_GREEN)), run_time=0.20)

        # Winner 2: fast low serve intercepted and fired straight past opponent
        self.remove(trail)
        ball.move_to(cc + np.array([-2.2, -0.60, 0.0]))
        trail = TracedPath(ball.get_center, dissipating_time=0.30, stroke_color=C_GREEN, stroke_width=2.2, stroke_opacity=[0, 0.72])
        self.add(trail)
        hit_l2 = cc + np.array([cw / 2 - 0.44, 0.65, 0.0])
        self.play(
            ball.animate.move_to(hit_l2),
            r_pad.animate.move_to(cc + np.array([cw / 2 - 0.34, 0.65, 0.0])),
            run_time=0.62, rate_func=linear,
        )
        self.play(
            Flash(hit_l2, color=C_GREEN, line_length=0.18, flash_radius=0.24, run_time=0.24),
            ball.animate.move_to(cc + np.array([-cw / 2 - 0.14, -1.05, 0.0])),
            l_pad.animate.move_to(cc + np.array([-cw / 2 + 0.34, 0.10, 0.0])),
            run_time=0.65, rate_func=linear,
        )
        self.play(Transform(score_hud, make_score(0, 2, C_GREEN)), run_time=0.20)
        self.remove(trail)
        self.next_slide()

        # ==================================================================
        # CLICK 4: One-Glance Engineering Check -> Bridge to Challenger Story
        # ==================================================================
        eng_rule = Line([0.85, -2.35, 0], [6.45, -2.35, 0], color=COURT_BD, stroke_width=1.1)
        eng_line = MarkupText(
            "<span foreground='#83C167'><b>3 / 3 种子</b></span>超越人类（+9.3）  ·  "
            "<span foreground='#58C4DD'><b>权重已冻结</b></span>待压力测试",
            font=SANS, font_size=13.0, color=C_MUTED,
        ).move_to([3.65, -2.72, 0.0])
        hook_next = Text(
            "冠军已训成。为什么不继续刷分，而是转向「挑战者」？ →",
            font=SERIF, font_size=15.0, color=C_GOLD,
        ).move_to([0.0, -3.38, 0.0])

        self.play(
            Create(eng_rule, run_time=0.35),
            FadeIn(eng_line, shift=UP * 0.06, run_time=0.45),
            FadeIn(hook_next, shift=RIGHT * 0.12, run_time=0.50),
        )
        self.wait(0.60)
