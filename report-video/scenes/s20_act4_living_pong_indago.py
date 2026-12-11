"""Act 4 · Living Pong Challenger & Indago 31-Macro Search (4 manim-slides click pauses).

Theme 1 Borderless 3b1b Blackboard (#0F1115):
  Click 1: Trained legal challenger already beats frozen 5M DQN (88.0% baseline)
  Click 2: Random search sweeps 25–28 / 31 legal opening macros across the court
  Click 3: Indago surrogate + HC collapses onto 1–5 lethal macros (574/576 identical)
  Click 4: 90.7%, 88.7%, and 97.7% win rates — bridge to Act 5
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
C_DIM = "#334155"
C_CYAN = "#58C4DD"
C_GOLD = "#E5B567"
C_GREEN = "#83C167"
C_CORAL = "#E06C75"

SERIF = "Cambria"
SANS = "Segoe UI"
MONO = "Consolas"


class Act4LivingPongIndago(Slide):
    def construct(self):
        self.camera.background_color = ManimColor(BG_COLOR)

        title = MarkupText(
            "Act 4 · Hunting Weak Spots with <span foreground='#E5B567'>Indago</span>",
            font=SERIF, font_size=29.0, color=C_TEXT,
        ).move_to([0.0, 3.45, 0.0])
        rule_bg = Line([-5.8, 3.06, 0], [5.8, 3.06, 0], color=COURT_BD, stroke_width=1.0)
        rule_hi = Line([-1.3, 3.06, 0], [1.3, 3.06, 0], color=C_GOLD, stroke_width=2.2)
        boundary = Text(
            "Pong adaptation · Seven features feed an online option selector · No rewinds in formal matches",
            font=SANS, font_size=14.0, color=C_MUTED,
        ).move_to([0, 2.80, 0])
        self.add(boundary)

        # ── Left: Persistent Living Pong Court (Challenger Left vs Frozen 5M DQN Right)
        cc = np.array([-3.25, -0.10, 0.0])
        cw, ch = 6.2, 3.6
        court_box = Rectangle(
            width=cw, height=ch, fill_color=COURT_BG, fill_opacity=0.96,
            stroke_color=COURT_BD, stroke_width=1.4,
        ).move_to(cc)
        net = DashedLine(
            cc + UP * (ch / 2 - 0.14), cc + DOWN * (ch / 2 - 0.14),
            dash_length=0.12, color=COURT_BD, stroke_width=1.2,
        )
        l_pad = Rectangle(width=0.12, height=0.62, fill_color=C_GOLD, fill_opacity=0.98, stroke_width=0).move_to(
            cc + np.array([-cw / 2 + 0.34, 0.0, 0.0])
        )
        r_pad = Rectangle(width=0.12, height=0.62, fill_color=C_CYAN, fill_opacity=0.95, stroke_width=0).move_to(
            cc + np.array([cw / 2 - 0.34, 0.0, 0.0])
        )
        ball = Dot(cc + np.array([-1.6, 0.0, 0.0]), radius=0.09, color=C_GOLD)
        lbl_l = Text("Legal Challenger (Left)", font=MONO, font_size=12.0, weight=BOLD, color=C_GOLD).next_to(
            court_box, UP, buff=0.12
        ).align_to(court_box, LEFT)
        lbl_r = Text("5M DQN [FROZEN]", font=MONO, font_size=12.0, weight=BOLD, color=C_CYAN).next_to(
            court_box, UP, buff=0.12
        ).align_to(court_box, RIGHT)
        court_cap = Text(
            "Left paddle plays a legal UP / STAY / DOWN opening",
            font=SANS, font_size=12.5, color=C_MUTED,
        ).next_to(court_box, DOWN, buff=0.14)

        # ── Right: 31 Legal Macros Space Strip ───────────────────────────
        bar_x0, bar_y0 = 0.85, -0.20
        bar_w_tot = 5.65
        n_macros = 31
        step_x = bar_w_tot / n_macros

        macro_hdr = Text("31 Legal Opening Macros (Search Space)", font=SERIF, font_size=14.5, color=C_TEXT).move_to(
            [bar_x0 + bar_w_tot / 2.0, 1.55, 0.0]
        )
        macro_base = Line([bar_x0 - 0.10, bar_y0, 0], [bar_x0 + bar_w_tot + 0.10, bar_y0, 0], color=COURT_BD, stroke_width=1.3)
        macro_bars = VGroup()
        for k in range(n_macros):
            b = Rectangle(
                width=step_x * 0.66, height=0.22,
                fill_color=C_DIM, fill_opacity=0.85, stroke_width=0,
            ).move_to([bar_x0 + (k + 0.5) * step_x, bar_y0 + 0.11, 0.0])
            macro_bars.add(b)

        stat_big = Text("88.0%", font=MONO, font_size=40.0, weight=BOLD, color=C_CYAN).move_to([3.68, -1.25, 0.0])
        stat_sub = Text("Unchanged student challenger win rate", font=SANS, font_size=14.0, color=C_MUTED).move_to([3.68, -1.88, 0.0])

        # ==================================================================
        # CLICK 1: Ordinary Trained Challenger Already Wins 88.0%
        # ==================================================================
        self.play(
            Write(title, run_time=0.75, rate_func=smooth),
            Create(rule_bg, run_time=0.50), Create(rule_hi, run_time=0.50),
            FadeIn(court_box, net, l_pad, r_pad, ball, lbl_l, lbl_r, court_cap, run_time=0.55),
            FadeIn(macro_hdr, macro_base, macro_bars, run_time=0.55),
        )
        # Challenger fires an angled opening shot; frozen DQN misses
        self.play(
            l_pad.animate.move_to(cc + np.array([-cw / 2 + 0.34, 0.72, 0.0])),
            ball.animate.move_to(cc + np.array([cw / 2 + 0.14, 0.95, 0.0])),
            r_pad.animate.move_to(cc + np.array([cw / 2 - 0.34, -0.78, 0.0])).set_fill(C_CORAL),
            FadeIn(stat_big, stat_sub, shift=UP * 0.08),
            run_time=1.05, rate_func=smooth,
        )
        self.next_slide()

        # ==================================================================
        # CLICK 2: Random Search Sweeps 25–28 / 31 Macros Across the Court
        # ==================================================================
        r_pad.set_fill(C_CYAN)
        # Clear left-paddle ghost positions + clean fanned opening trajectories (no X pinch!)
        rand_trails = VGroup()
        ghost_ys = [-1.18, -0.58, 0.0, 0.58, 1.18]
        land_ys  = [-1.25, -0.32, 0.15, 0.72, 1.22]
        for gy, ly in zip(ghost_ys, land_ys):
            g_pad = Rectangle(
                width=0.11, height=0.56,
                fill_color=C_CYAN, fill_opacity=0.28,
                stroke_color=C_CYAN, stroke_width=1.1, stroke_opacity=0.65,
            ).move_to(cc + np.array([-cw / 2 + 0.34, gy, 0.0]))
            tr = DashedLine(
                cc + np.array([-cw / 2 + 0.48, gy, 0.0]),
                cc + np.array([cw / 2 - 0.45, ly, 0.0]),
                dash_length=0.14, color=C_CYAN, stroke_width=1.7, stroke_opacity=0.68,
            )
            tip = Triangle(fill_color=C_CYAN, fill_opacity=0.75, stroke_width=0).scale(0.075).rotate(-PI / 2).move_to(
                cc + np.array([cw / 2 - 0.45, ly, 0.0])
            )
            rand_trails.add(g_pad, tr, tip)
        court_cap_2 = Text(
            "Random search tests 25–28 of 31 legal left-paddle openings",
            font=SANS, font_size=12.5, color=C_CYAN,
        ).next_to(court_box, DOWN, buff=0.14)

        rng = np.random.default_rng(7)
        rand_active_idx = sorted(rng.choice(n_macros, size=27, replace=False).tolist())
        bar_anims = []
        for k in range(n_macros):
            if k in rand_active_idx:
                h_new = float(rng.uniform(0.65, 1.20))
                bar_anims.append(
                    macro_bars[k].animate.stretch_to_fit_height(h_new)
                    .move_to([bar_x0 + (k + 0.5) * step_x, bar_y0 + h_new / 2.0, 0.0])
                    .set_fill(C_CYAN, opacity=0.88)
                )
        stat_big_2 = Text("25–28 / 31", font=MONO, font_size=38.0, weight=BOLD, color=C_CYAN).move_to(stat_big)
        stat_sub_2 = Text("Random search covers almost all 31 macros", font=SANS, font_size=14.0, color=C_MUTED).move_to(stat_sub)

        self.play(
            LaggedStart(*[Create(t) for t in rand_trails], lag_ratio=0.05, run_time=0.95),
            LaggedStart(*bar_anims, lag_ratio=0.02, run_time=0.95),
            l_pad.animate.move_to(cc + np.array([-cw / 2 + 0.34, -0.85, 0.0])),
            ReplacementTransform(stat_big, stat_big_2, run_time=0.55, rate_func=smooth),
            Transform(stat_sub, stat_sub_2, run_time=0.55),
            Transform(court_cap, court_cap_2, run_time=0.45),
        )
        self.next_slide()

        # ==================================================================
        # CLICK 3: Indago Surrogate + HC Collapses to 1–5 Macros (574/576)
        # ==================================================================
        hot_idx = {6, 14, 21}  # 3 dominant macros representing 1–5 macro collapse
        collapse_anims = []
        for k in range(n_macros):
            if k in hot_idx:
                h_new = 1.48 if k == 14 else 1.28
                collapse_anims.append(
                    macro_bars[k].animate.stretch_to_fit_height(h_new)
                    .move_to([bar_x0 + (k + 0.5) * step_x, bar_y0 + h_new / 2.0, 0.0])
                    .set_fill(C_CORAL, opacity=0.98)
                )
            else:
                collapse_anims.append(
                    macro_bars[k].animate.stretch_to_fit_height(0.16)
                    .move_to([bar_x0 + (k + 0.5) * step_x, bar_y0 + 0.08, 0.0])
                    .set_fill(C_DIM, opacity=0.45)
                )

        # Court locks left paddle onto 1–2 repeating lethal openings (coral halo + sharp arrows)
        lock_halo = Rectangle(
            width=0.26, height=0.78,
            fill_color=C_CORAL, fill_opacity=0.18,
            stroke_color=C_CORAL, stroke_width=1.8,
        ).move_to(cc + np.array([-cw / 2 + 0.34, 0.75, 0.0]))
        lethal_trails = VGroup(
            lock_halo,
            Arrow(cc + np.array([-cw / 2 + 0.48, 0.78, 0]), cc + np.array([cw / 2 - 0.20, -0.92, 0]), buff=0, color=C_CORAL, stroke_width=3.2, max_tip_length_to_length_ratio=0.06),
            Arrow(cc + np.array([-cw / 2 + 0.48, 0.62, 0]), cc + np.array([cw / 2 - 0.20, -0.65, 0]), buff=0, color=C_GOLD, stroke_width=2.4, max_tip_length_to_length_ratio=0.06),
        )
        court_cap_3 = Text(
            "Indago locks left paddle onto just 1–5 repeating openings",
            font=SANS, font_size=12.5, color=C_CORAL,
        ).next_to(court_box, DOWN, buff=0.14)
        stat_big_3 = Text("1–5 / 31", font=MONO, font_size=40.0, weight=BOLD, color=C_CORAL).move_to(stat_big_2)
        stat_sub_3 = Text("Guided search collapses  ·  574/576 identical picks", font=SANS, font_size=14.0, color=C_CORAL).move_to(stat_sub)

        self.play(
            FadeOut(rand_trails, run_time=0.45),
            *collapse_anims,
            Create(lethal_trails, run_time=0.75),
            l_pad.animate.move_to(cc + np.array([-cw / 2 + 0.34, 0.75, 0.0])),
            ball.animate.move_to(cc + np.array([cw / 2 + 0.10, -0.92, 0.0])),
            r_pad.animate.move_to(cc + np.array([cw / 2 - 0.34, 0.65, 0.0])).set_fill(C_CORAL),
            ReplacementTransform(stat_big_2, stat_big_3, run_time=0.60, rate_func=smooth),
            Transform(stat_sub, stat_sub_3, run_time=0.55),
            Transform(court_cap, court_cap_3, run_time=0.45),
            run_time=1.05, rate_func=smooth,
        )
        self.next_slide()

        # ==================================================================
        # CLICK 4: Raw Win Rate Surge + Bridge to Act 5 Equal-Frame Twist
        # ==================================================================
        win_badge = MarkupText(
            "Indago-Assisted Win Rates:  <span foreground='#83C167'><b>90.7% / 88.7% / 97.7%</b></span>  (T1 / T2 / T3 · 300 matches per target)",
            font=SANS, font_size=16.0, color=C_TEXT,
        ).move_to([0.0, -2.75, 0.0])
        twist_q = Text(
            "Faster weak-spot discovery — or just more emulator frames? ->",
            font=SERIF, font_size=16.0, slant=ITALIC, color=C_GOLD,
        ).move_to([0.0, -3.32, 0.0])

        self.play(
            FadeIn(win_badge, shift=UP * 0.08, run_time=0.45),
            FadeIn(twist_q, shift=RIGHT * 0.12, run_time=0.55),
        )
        self.wait(0.60)
