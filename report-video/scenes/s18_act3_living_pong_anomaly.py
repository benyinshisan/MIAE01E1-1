"""Act 3 · Living Pong Anomaly Prototype (3Blue1Brown Borderless Dark Academic).

Shows a persistent, live Pong court reacting in real time to a strictly legal
left-paddle perturbation against a FROZEN 5M Nature DQN champion:
  Beat 1: Single 5M DQN champion cleanly returns the ball (argmax = UP)
  Beat 2: Same-state fork into Top (Baseline) & Bottom (Legal 8-step move) with identical ball (Δball = 0)
  Beat 3: Live Q-value crossover on the Bottom fork -> frozen DQN glitches DOWN & misses!
  Beat 4: Causal scale-up counter -> 61–64 / 64 same-state forks flip before ball paths differ
"""
from __future__ import annotations

import numpy as np
from manim import *
from manim_slides import Slide

# Theme 1 · 3b1b Borderless Blackboard Palette
BG_COLOR = "#0F1115"
COURT_BG = "#141821"
COURT_BD = "#2B3140"
C_TEXT = "#F1F5F9"
C_MUTED = "#94A3B8"
C_DIM = "#475569"
C_SLATE = "#334155"
C_CYAN = "#58C4DD"     # Frozen 5M DQN
C_GOLD = "#E5B567"     # Ball & legal challenger perturbation
C_GREEN = "#83C167"    # Baseline clean UP return
C_CORAL = "#E06C75"    # Action flip / anomaly / miss

SERIF = "Cambria"
SANS = "Segoe UI"
MONO = "Consolas"


def make_pong_court(
    center: np.ndarray,
    w: float = 6.2,
    h: float = 2.55,
    left_y_off: float = 0.0,
    right_y_off: float = 0.0,
    ball_rel: tuple[float, float] = (-0.8, 0.15),
    left_color: str = C_MUTED,
    right_color: str = C_CYAN,
) -> dict:
    box = Rectangle(
        width=w, height=h,
        fill_color=COURT_BG, fill_opacity=0.96,
        stroke_color=COURT_BD, stroke_width=1.4,
    ).move_to(center)
    net = DashedLine(
        center + UP * (h / 2 - 0.12),
        center + DOWN * (h / 2 - 0.12),
        dash_length=0.12, color=COURT_BD, stroke_width=1.2,
    )
    l_pad = Rectangle(
        width=0.12, height=0.56,
        fill_color=left_color, fill_opacity=0.95, stroke_width=0,
    ).move_to(center + np.array([-w / 2 + 0.34, left_y_off, 0.0]))
    r_pad = Rectangle(
        width=0.12, height=0.56,
        fill_color=right_color, fill_opacity=0.98, stroke_width=0,
    ).move_to(center + np.array([w / 2 - 0.34, right_y_off, 0.0]))
    ball = Dot(
        center + np.array([ball_rel[0], ball_rel[1], 0.0]),
        radius=0.085, color=C_GOLD,
    )
    grp = VGroup(box, net, l_pad, r_pad, ball)
    return {
        "group": grp, "box": box, "net": net,
        "l_pad": l_pad, "r_pad": r_pad, "ball": ball,
        "center": center, "w": w, "h": h,
    }


def make_q_bars(origin: np.ndarray, q_up_tracker: ValueTracker, q_dn_tracker: ValueTracker, tag: str, accent_hi: str) -> VGroup:
    """Reactive 3b1b borderless Q(s, UP) vs Q(s, DOWN) mini-chart."""
    def _build():
        qu = float(np.clip(q_up_tracker.get_value(), 0.05, 1.0))
        qd = float(np.clip(q_dn_tracker.get_value(), 0.05, 1.0))
        up_wins = qu >= qd
        max_h = 1.28
        bar_w = 0.54

        base = Line(origin + LEFT * 1.15, origin + RIGHT * 1.15, color=COURT_BD, stroke_width=1.3)
        hdr = Text(tag, font=SERIF, font_size=13.5, color=C_MUTED).move_to(origin + UP * (max_h + 0.42))
        illustrative = Text(
            "(illustrative Q-values)", font=SANS, font_size=8.5, color=C_DIM,
        ).move_to(origin + UP * (max_h + 0.19))

        h_u = qu * max_h
        h_d = qd * max_h
        col_u = accent_hi if up_wins else C_SLATE
        col_d = C_CORAL if not up_wins else C_SLATE

        bu = Rectangle(width=bar_w, height=h_u, fill_color=col_u, fill_opacity=0.92, stroke_width=0).move_to(
            origin + np.array([-0.48, h_u / 2.0, 0.0])
        )
        bd = Rectangle(width=bar_w, height=h_d, fill_color=col_d, fill_opacity=0.92, stroke_width=0).move_to(
            origin + np.array([0.48, h_d / 2.0, 0.0])
        )
        lu = Text("UP", font=MONO, font_size=11.0, weight=BOLD if up_wins else NORMAL, color=C_TEXT if up_wins else C_MUTED).move_to(
            origin + np.array([-0.48, -0.20, 0.0])
        )
        ld = Text("DOWN", font=MONO, font_size=11.0, weight=BOLD if not up_wins else NORMAL, color=C_CORAL if not up_wins else C_MUTED).move_to(
            origin + np.array([0.48, -0.20, 0.0])
        )
        vu = Text(f"{qu:.2f}", font=MONO, font_size=11.0, color=col_u if up_wins else C_MUTED).move_to(
            origin + np.array([-0.48, h_u + 0.16, 0.0])
        )
        vd = Text(f"{qd:.2f}", font=MONO, font_size=11.0, color=col_d if not up_wins else C_MUTED).move_to(
            origin + np.array([0.48, h_d + 0.16, 0.0])
        )
        verdict = Text(
            "argmax -> UP" if up_wins else "FLIP -> DOWN !",
            font=MONO, font_size=12.0, weight=BOLD,
            color=accent_hi if up_wins else C_CORAL,
        ).move_to(origin + DOWN * 0.50)
        return VGroup(base, hdr, illustrative, bu, bd, lu, ld, vu, vd, verdict)

    return always_redraw(_build)


class Act3LivingPongAnomaly(Slide):
    def construct(self):
        self.camera.background_color = ManimColor(BG_COLOR)

        # ── Top Title (pure 3b1b serif, zero boxes) ─────────────────────
        title = MarkupText(
            "Act 3 · Same Ball.  Legal Move.  <span foreground='#E06C75'>Sudden Flip.</span>",
            font=SERIF, font_size=29.0, color=C_TEXT,
        ).move_to([0.0, 3.45, 0.0])
        rule_bg = Line([-5.8, 3.06, 0], [5.8, 3.06, 0], color=COURT_BD, stroke_width=1.0)
        rule_hi = Line([-1.3, 3.06, 0], [1.3, 3.06, 0], color=C_CYAN, stroke_width=2.2)
        schematic = Text(
            "Illustrative ball paths and Q-values",
            font=SANS, font_size=14, color=C_MUTED,
        ).move_to([0, 2.80, 0])

        self.play(
            Write(title, run_time=0.85, rate_func=smooth),
            Create(rule_bg, run_time=0.55),
            Create(rule_hi, run_time=0.55),
        )

        # ==================================================================
        # BEAT 1: Single Living Pong Court — Frozen 5M Champion Returns Cleanly
        # ==================================================================
        c_mid = np.array([-2.35, -0.15, 0.0])
        court_main = make_pong_court(c_mid, w=6.8, h=3.2, left_y_off=0.0, right_y_off=-0.25, ball_rel=(-1.8, -0.35))
        lbl_frozen = Text("5M DQN  [FROZEN]", font=MONO, font_size=12.5, weight=BOLD, color=C_CYAN).next_to(
            court_main["box"], UP, buff=0.14
        ).align_to(court_main["box"], RIGHT)
        lbl_opp = Text("Left Opponent", font=MONO, font_size=12.0, color=C_MUTED).next_to(
            court_main["box"], UP, buff=0.14
        ).align_to(court_main["box"], LEFT)

        q1_up = ValueTracker(0.84)
        q1_dn = ValueTracker(0.31)
        q_main = make_q_bars(np.array([3.85, -0.45, 0.0]), q1_up, q1_dn, "Frozen DQN  Q(s, a)", C_GREEN)

        self.play(
            FadeIn(court_main["group"], shift=UP * 0.12, run_time=0.60),
            FadeIn(lbl_frozen, lbl_opp, run_time=0.50),
            FadeIn(q_main, shift=LEFT * 0.12, run_time=0.60),
            FadeIn(schematic, run_time=0.55),
        )

        # Ball approaches -> Frozen DQN moves UP cleanly and returns it
        hit_pt = c_mid + np.array([3.00, 0.52, 0.0])
        self.play(
            court_main["ball"].animate.move_to(hit_pt),
            court_main["r_pad"].animate.move_to(c_mid + np.array([3.06, 0.52, 0.0])),
            run_time=0.95, rate_func=smooth,
        )
        self.play(
            Flash(hit_pt, color=C_GREEN, line_length=0.18, flash_radius=0.24, run_time=0.32),
            court_main["ball"].animate.move_to(c_mid + np.array([-0.6, 0.15, 0.0])),
            run_time=0.65, rate_func=smooth,
        )
        self.next_slide()

        # ==================================================================
        # BEAT 2: Same-State Fork — Top (Baseline) vs Bottom (Legal 8-Step Move)
        # ==================================================================
        c_top = np.array([-2.35, 1.32, 0.0])
        c_bot = np.array([-2.35, -1.82, 0.0])
        ball_t0 = (-1.65, -0.20)

        top_court = make_pong_court(c_top, w=6.5, h=2.35, left_y_off=-0.10, right_y_off=-0.15, ball_rel=ball_t0, left_color=C_MUTED, right_color=C_CYAN)
        bot_court = make_pong_court(c_bot, w=6.5, h=2.35, left_y_off=-0.10, right_y_off=-0.15, ball_rel=ball_t0, left_color=C_GOLD, right_color=C_CYAN)

        top_tag = MarkupText("<b>Fork A · Baseline</b>   <span foreground='#94A3B8'>(left = NOOP)</span>", font=SANS, font_size=13.5, color=C_TEXT).next_to(
            top_court["box"], UP, buff=0.10
        ).align_to(top_court["box"], LEFT)
        bot_tag = MarkupText("<b>Fork B · Legal Move</b>   <span foreground='#E5B567'>(left = 8-step UP)</span>", font=SANS, font_size=13.5, color=C_GOLD).next_to(
            bot_court["box"], UP, buff=0.10
        ).align_to(bot_court["box"], LEFT)

        q_top_up, q_top_dn = ValueTracker(0.84), ValueTracker(0.31)
        q_bot_up, q_bot_dn = ValueTracker(0.84), ValueTracker(0.31)
        q_top_mob = make_q_bars(np.array([3.65, 0.95, 0.0]), q_top_up, q_top_dn, "Fork A · Q(s, a)", C_GREEN)
        q_bot_mob = make_q_bars(np.array([3.65, -2.15, 0.0]), q_bot_up, q_bot_dn, "Fork B · Q(s, a)", C_GREEN)

        self.play(
            FadeOut(lbl_frozen, lbl_opp, q_main, run_time=0.35),
            ReplacementTransform(court_main["group"], top_court["group"], run_time=0.75, rate_func=smooth),
            TransformFromCopy(court_main["group"], bot_court["group"], run_time=0.75, rate_func=smooth),
        )
        self.play(
            FadeIn(top_tag, bot_tag, run_time=0.40),
            FadeIn(q_top_mob, q_bot_mob, run_time=0.45),
        )

        # Live vertical sync line proving ball x-coordinate & trajectory are 100% IDENTICAL!
        sync_line = always_redraw(
            lambda: DashedLine(
                top_court["ball"].get_center(),
                bot_court["ball"].get_center(),
                dash_length=0.11, color=C_GOLD, stroke_width=1.4, stroke_opacity=0.75,
            )
        )
        sync_lbl = always_redraw(
            lambda: Text("Δball = 0.0 px", font=MONO, font_size=11.5, weight=BOLD, color=C_GOLD).move_to(
                [(top_court["ball"].get_center()[0] + bot_court["ball"].get_center()[0]) / 2.0 + 0.92, -0.25, 0.0]
            )
        )
        self.add(sync_line, sync_lbl)
        self.next_slide()

        # ==================================================================
        # BEAT 3: Legal Left Move -> Frozen DQN Q-Values Cross Over & Glitch!
        # ==================================================================
        # Mid-flight: Both balls travel identically to (+0.75, +0.32),
        # while ONLY Fork B's left paddle moves legally UP (+0.72)!
        mid_rel = np.array([0.75, 0.32, 0.0])
        left_trail = Line(
            bot_court["l_pad"].get_center(),
            c_bot + np.array([-6.5 / 2 + 0.34, 0.68, 0.0]),
            color=C_GOLD, stroke_width=4.0, stroke_opacity=0.45,
        )
        self.play(
            top_court["ball"].animate.move_to(c_top + mid_rel),
            bot_court["ball"].animate.move_to(c_bot + mid_rel),
            bot_court["l_pad"].animate.move_to(c_bot + np.array([-6.5 / 2 + 0.34, 0.68, 0.0])),
            Create(left_trail),
            # Frozen DQN on Fork B flips Q-values in real time!
            q_bot_up.animate.set_value(0.26),
            q_bot_dn.animate.set_value(0.81),
            run_time=1.35, rate_func=smooth,
        )

        # Flash on Fork B's Q-chart + Fork B's right paddle to highlight the flip!
        self.play(
            Flash(np.array([4.13, -1.15, 0.0]), color=C_CORAL, line_length=0.18, flash_radius=0.28, run_time=0.35),
            bot_court["r_pad"].animate.set_fill(C_CORAL),
            top_court["r_pad"].animate.set_fill(C_GREEN),
            run_time=0.35,
        )

        # Final flight:
        # Fork A: right paddle tracks UP cleanly & returns ball!
        # Fork B: frozen DQN glitches DOWN away from the exact same ball & MISSES!
        hit_top = c_top + np.array([2.85, 0.56, 0.0])
        miss_bot = c_bot + np.array([3.05, 0.56, 0.0])
        self.play(
            top_court["ball"].animate.move_to(hit_top),
            top_court["r_pad"].animate.move_to(c_top + np.array([2.91, 0.56, 0.0])),
            bot_court["ball"].animate.move_to(miss_bot),
            bot_court["r_pad"].animate.move_to(c_bot + np.array([2.91, -0.74, 0.0])),
            run_time=1.05, rate_func=smooth,
        )
        self.remove(sync_line, sync_lbl)

        lbl_ret = Text("CLEAN RETURN", font=MONO, font_size=12.0, weight=BOLD, color=C_GREEN).move_to(
            c_top + np.array([1.75, -0.72, 0.0])
        )
        lbl_miss = Text("GLITCH & MISS !", font=MONO, font_size=12.5, weight=BOLD, color=C_CORAL).move_to(
            c_bot + np.array([1.75, 0.72, 0.0])
        )
        self.play(
            Flash(hit_top, color=C_GREEN, line_length=0.16, flash_radius=0.22, run_time=0.32),
            top_court["ball"].animate.move_to(c_top + np.array([1.2, 0.25, 0.0])),
            bot_court["ball"].animate.move_to(c_bot + np.array([3.32, 0.62, 0.0])).set_opacity(0.35),
            FadeIn(lbl_ret, lbl_miss, shift=UP * 0.06),
            run_time=0.65, rate_func=smooth,
        )
        self.next_slide()

        # ==================================================================
        # BEAT 4: Scale-Up Causal Verdict (61–64 / 64 Same-State Forks)
        # ==================================================================
        self.play(FadeOut(q_top_mob, q_bot_mob, run_time=0.40))

        panel = RoundedRectangle(width=5.15, height=5.46, corner_radius=0.14,
                                 stroke_color=COURT_BD, stroke_width=1.1,
                                 fill_color="#141821", fill_opacity=1)
        panel.move_to([4.02, -0.17, 0])
        left = panel.get_left()[0] + 0.28

        def place_left(label, y):
            if label.width > 4.59:
                label.scale_to_fit_width(4.59)
            return label.move_to([left + label.width / 2, y, 0])

        final_num = place_left(Text("61–64 / 64", font=MONO, font_size=39, weight=BOLD, color=C_CORAL), 1.86)
        title = place_left(Text('Opening families with a changed action', font=SERIF, font_size=17, weight=BOLD, color=C_TEXT), 1.27)
        finding = place_left(Text('Legal left-paddle moves change DQN\nactions before the ball paths diverge.', font=SANS, font_size=13.5, color=C_MUTED, line_spacing=1.20), 0.72)
        divider = Line([left, 0.26, 0], [panel.get_right()[0] - 0.28, 0.26, 0], color=COURT_BD, stroke_width=1.1)
        point_heading = place_left(Text('Constant UP · Next ordinary point', font=SANS, font_size=14.0, weight=BOLD, color=C_TEXT), -0.06)

        outcomes = VGroup()
        for slot, (value, label, color) in enumerate(zip(("14", "5", "45"), ('Loss → win', 'Win → loss', 'Unchanged'), (C_GREEN, C_CORAL, C_TEXT))):
            count = Text(value, font=MONO, font_size=25, weight=BOLD, color=color)
            caption = Text(label, font=SANS, font_size=11.2, color=C_MUTED)
            outcomes.add(VGroup(count, caption).arrange(DOWN, buff=0.10).move_to([left + 0.67 + 1.48 * slot, -0.83, 0]))

        comparison = place_left(Text('Alternating vs. blocked moves\n95% CI includes zero', font=SANS, font_size=12.0, color=C_MUTED, line_spacing=1.22), -1.75)
        bridge = place_left(Text('→ Act 4 · Indago search', font=SERIF, font_size=14, color=C_GOLD), -2.42)
        self.play(FadeIn(panel, final_num, title, finding), Create(divider), run_time=0.60)
        self.play(FadeIn(point_heading, outcomes, comparison), run_time=0.55)
        self.play(FadeIn(bridge), run_time=0.35)
        self.wait(1.10)
