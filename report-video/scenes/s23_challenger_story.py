"""Challenger Story Bridge: four English manim-slides pages (P22-P25).

Click 3 deliberately preserves the exact 4:3 viewport geometry used by the
coordinator's real-match overlay composer.
"""
from __future__ import annotations

import numpy as np
from manim import *
from manim_slides import Slide

BG_COLOR = "#0F1115"
COURT_BG = "#141821"
COURT_BD = "#2B3140"
C_TEXT = "#F1F5F9"
C_SOFT = "#DCE3EE"
C_MUTED = "#94A3B8"
C_CYAN = "#58C4DD"
C_GOLD = "#E5B567"
C_GREEN = "#83C167"
C_CORAL = "#E06C75"
C_PURPLE = "#B084EB"

SERIF = "Cambria"
SANS = "Segoe UI"
MONO = "Consolas"


def _make_header(title_markup: str, accent: str) -> tuple[VGroup, Line, Line]:
    t = MarkupText(title_markup, font=SERIF, font_size=28.0, color=C_TEXT)
    if t.width > 12.5:
        t.scale_to_fit_width(12.5)
    t.move_to([0.0, 3.45, 0.0])
    r_bg = Line([-5.8, 3.04, 0], [5.8, 3.04, 0], color=COURT_BD, stroke_width=1.0)
    r_hi = Line([-1.5, 3.04, 0], [1.5, 3.04, 0], color=accent, stroke_width=2.4)
    return t, r_bg, r_hi


class ChallengerStoryBridge(Slide):
    def construct(self):
        self.camera.background_color = ManimColor(BG_COLOR)

        # CLICK 1 (P22): freeze the champion and introduce a legal challenger.
        title, r_bg, r_hi = _make_header(
            "Pivot 1 · After Beating the Built-in AI, Why Train a <span foreground='#58C4DD'>Challenger</span>?",
            C_CYAN,
        )
        cc = np.array([-3.35, 0.05, 0.0])
        cw, ch = 5.8, 3.55
        court_box = Rectangle(
            width=cw, height=ch, fill_color=COURT_BG, fill_opacity=0.96,
            stroke_color=COURT_BD, stroke_width=1.4,
        ).move_to(cc)
        net = DashedLine(
            cc + UP * (ch / 2 - 0.14), cc + DOWN * (ch / 2 - 0.14),
            dash_length=0.12, color=COURT_BD, stroke_width=1.2,
        )
        l_pad = Rectangle(width=0.13, height=0.64, fill_color=C_MUTED, fill_opacity=0.90, stroke_width=0).move_to(
            cc + np.array([-cw / 2 + 0.34, 0.25, 0.0])
        )
        r_pad = Rectangle(width=0.13, height=0.64, fill_color=C_GREEN, fill_opacity=0.98, stroke_width=0).move_to(
            cc + np.array([cw / 2 - 0.34, -0.25, 0.0])
        )
        ball = Dot(cc + np.array([1.8, -0.25, 0.0]), radius=0.09, color=C_GOLD)
        lbl_left = Text("Left: Built-in AI", font=SANS, font_size=12.5, weight=BOLD, color=C_MUTED).next_to(
            court_box, UP, buff=0.14
        ).align_to(court_box, LEFT)
        lbl_right = Text("Right: 5M DQN (+15.36)", font=SANS, font_size=12.5, weight=BOLD, color=C_GREEN).next_to(
            court_box, UP, buff=0.14
        ).align_to(court_box, RIGHT)
        court_cap = Text(
            "The frozen champion reliably beats the default opponent",
            font=SANS, font_size=12.5, color=C_MUTED,
        ).next_to(court_box, DOWN, buff=0.18)

        p1_head = Text(
            "A new question: from high scores to legal opposition",
            font=SERIF, font_size=18.0, weight=BOLD, color=C_GOLD,
        ).move_to([3.25, 1.85, 0.0])
        if p1_head.width > 6.1:
            p1_head.scale_to_fit_width(6.1)
        b1 = MarkupText(
            "• The 5M DQN already beats built-in Pong (+15.36)\n"
            "• More single-player steps yield diminishing scientific returns\n"
            "• <span foreground='#58C4DD'><b>Freeze the right DQN completely</b></span> and train a legal left challenger",
            font=SANS, font_size=14.0, color=C_SOFT, line_spacing=1.35,
        ).next_to(p1_head, DOWN, buff=0.32).align_to(p1_head, LEFT)
        if b1.width > 6.1:
            b1.scale_to_fit_width(6.1)
        b1.align_to(p1_head, LEFT)

        metric1_title = Text(
            "Stage 1 Metric · Beat the Frozen DQN",
            font=SERIF, font_size=16.0, weight=BOLD, color=C_CYAN,
        )
        metric1_eq = MarkupText(
            "<span foreground='#58C4DD'><b>Score(Challenger)</b></span>  &gt;  <span foreground='#83C167'><b>Score(Frozen DQN)</b></span>",
            font=MONO, font_size=16.5, color=C_TEXT,
        )
        metric1_sub = Text(
            "Natural two-player finishes · 0 timeouts · 0 serve penalties",
            font=SANS, font_size=12.5, color=C_MUTED,
        )
        m1_inner = VGroup(metric1_title, metric1_eq, metric1_sub).arrange(DOWN, buff=0.14)
        if m1_inner.width > 5.9:
            m1_inner.scale_to_fit_width(5.9)
        m1_box = SurroundingRectangle(
            m1_inner, color=C_CYAN, buff=0.22, stroke_width=1.6,
            fill_color=COURT_BG, fill_opacity=0.80, corner_radius=0.10,
        )
        m1_card = VGroup(m1_box, m1_inner).move_to([3.25, -1.05, 0.0])

        self.play(
            Write(title, run_time=0.65), Create(r_bg, run_time=0.45), Create(r_hi, run_time=0.45),
            FadeIn(court_box, net, l_pad, r_pad, ball, lbl_left, lbl_right, court_cap, run_time=0.50),
        )
        self.play(
            ball.animate.move_to(cc + np.array([-cw / 2 - 0.12, -0.75, 0.0])),
            l_pad.animate.move_to(cc + np.array([-cw / 2 + 0.34, 0.55, 0.0])),
            run_time=0.70, rate_func=linear,
        )
        freeze_box = SurroundingRectangle(r_pad, color=C_CYAN, buff=0.10, stroke_width=2.0, corner_radius=0.04)
        freeze_tag = Text("FROZEN", font=SANS, font_size=11.0, weight=BOLD, color=C_CYAN).next_to(freeze_box, LEFT, buff=0.10)
        lbl_left_new = Text("Left: Legal Challenger", font=SANS, font_size=12.5, weight=BOLD, color=C_CYAN).move_to(
            lbl_left
        ).align_to(court_box, LEFT)
        court_cap_new = Text(
            "Freeze the right 5M DQN; train the left pixel-only challenger",
            font=SANS, font_size=12.5, color=C_CYAN,
        ).move_to(court_cap)
        self.play(
            Create(freeze_box, run_time=0.45),
            FadeIn(freeze_tag, shift=LEFT * 0.08, run_time=0.40),
            l_pad.animate.set_fill(C_CYAN).move_to(cc + np.array([-cw / 2 + 0.34, 0.0, 0.0])),
            Transform(lbl_left, lbl_left_new),
            Transform(court_cap, court_cap_new),
            run_time=0.65,
        )
        self.play(FadeIn(p1_head, shift=UP * 0.10, run_time=0.45), FadeIn(b1, shift=UP * 0.08, run_time=0.55))
        self.play(FadeIn(m1_card, shift=UP * 0.12, run_time=0.55))
        self.play(Circumscribe(metric1_eq, color=C_GOLD, buff=0.06, run_time=0.75))
        self.next_slide()

        # CLICK 2 (P23): behavior cloning from pixel geometry, never RAM reads.
        s1_stage = VGroup(
            court_box, net, l_pad, r_pad, ball, lbl_left, lbl_right, court_cap,
            freeze_box, freeze_tag, p1_head, b1, m1_card,
        )
        t2, r_bg2, r_hi2 = _make_header(
            "Pivot 2 · How We Trained It: <span foreground='#58C4DD'>Behavior Cloning</span> + <span foreground='#E5B567'>Pixel Geometry</span>",
            C_GOLD,
        )

        def _pipe_card(step_tag: str, head: str, body: str, col: str, w: float = 2.75, h: float = 2.65) -> VGroup:
            box = RoundedRectangle(
                corner_radius=0.10, width=w, height=h,
                stroke_color=col, stroke_width=1.8, fill_color=COURT_BG, fill_opacity=0.88,
            )
            st = Text(step_tag, font=MONO, font_size=11.5, weight=BOLD, color=col)
            hd = Text(head, font=SERIF, font_size=16.5, weight=BOLD, color=C_TEXT)
            bd = Text(body, font=SANS, font_size=12.2, color=C_SOFT, line_spacing=1.28)
            inner = VGroup(st, hd, bd).arrange(DOWN, buff=0.16)
            if inner.width > w - 0.28:
                inner.scale_to_fit_width(w - 0.28)
            inner.move_to(box.get_center())
            return VGroup(box, inner)

        c1 = _pipe_card(
            "STEP 1 · DEMONSTRATIONS", "RGB Tracker Teacher",
            "ball_tracker locates ball\nand left paddle online\n79,484 decisions\n71,455 unique stacks",
            C_GOLD,
        )
        c2 = _pipe_card(
            "STEP 2 · PIXEL FEATURES", "24-Dim Geometry",
            "From 4×84×84 grayscale\nextract ball/paddle geometry\n24 visual features only\nzero RAM cheats",
            C_CYAN,
        )
        c3 = _pipe_card(
            "STEP 3 · BEHAVIOR CLONING", "Lightweight MLP",
            "24->64->64->6 classifier\ncross-entropy · 12 epochs\nbatch 128 with balanced\nserve / rally phases",
            C_PURPLE,
        )
        c4 = _pipe_card(
            "STEP 4 · INDEPENDENT PLAY", "Pixel Challenger",
            "98.09% validation accuracy\nDevelopment pixel phase probe:\n100% waiting-to-serve recall\nPixel-only policy · 3 seeds",
            C_GREEN,
        )
        pipe_cards = VGroup(c1, c2, c3, c4).arrange(RIGHT, buff=0.52)
        if pipe_cards.width > 12.6:
            pipe_cards.scale_to_fit_width(12.6)
        pipe_cards.move_to(UP * 0.42)
        pipe_arrows = VGroup(*[
            Arrow(
                pipe_cards[i].get_right(), pipe_cards[i + 1].get_left(),
                buff=0.06, color=C_MUTED, stroke_width=2.4, tip_length=0.18,
            )
            for i in range(3)
        ])
        p2_note = MarkupText(
            "Why clone first? Two-player RL from scratch can stall on serving and sparse rewards; "
            "<span foreground='#58C4DD'><b>pixel-geometry behavior cloning</b></span> supplies a stable legal starting policy.",
            font=SANS, font_size=14.0, color=C_SOFT,
        ).move_to(DOWN * 1.95)
        if p2_note.width > 12.4:
            p2_note.scale_to_fit_width(12.4)
        p2_pill_txt = MarkupText(
            "Stage 1 metric: <span foreground='#83C167'><b>Score(Challenger) &gt; Score(Frozen DQN)</b></span>   ·   "
            "3 independent seeds × 100 unseen openings = 300 blind matches",
            font=SANS, font_size=13.5, color=C_TEXT,
        ).move_to(DOWN * 2.82)
        if p2_pill_txt.width > 12.0:
            p2_pill_txt.scale_to_fit_width(12.0)
        p2_pill_bg = SurroundingRectangle(
            p2_pill_txt, color=C_GREEN, buff=0.16, stroke_width=1.2,
            fill_color=COURT_BG, fill_opacity=0.75, corner_radius=0.08,
        )
        p2_pill = VGroup(p2_pill_bg, p2_pill_txt)
        self.play(
            FadeOut(s1_stage, shift=DOWN * 0.18),
            ReplacementTransform(title, t2), ReplacementTransform(r_bg, r_bg2), ReplacementTransform(r_hi, r_hi2),
            run_time=0.70,
        )
        title, r_bg, r_hi = t2, r_bg2, r_hi2
        self.play(
            LaggedStart(*[FadeIn(c, shift=RIGHT * 0.18) for c in pipe_cards], lag_ratio=0.16, run_time=1.05),
            LaggedStart(*[Create(a) for a in pipe_arrows], lag_ratio=0.18, run_time=0.95),
        )
        flashes = VGroup(*[a.copy().set_stroke(color=C_GOLD, width=5.0) for a in pipe_arrows])
        self.play(LaggedStart(*[ShowPassingFlash(f, time_width=0.55) for f in flashes], lag_ratio=0.22, run_time=0.95))
        self.play(FadeIn(p2_note, shift=UP * 0.08), FadeIn(p2_pill, shift=UP * 0.10), run_time=0.60)
        self.next_slide()

        # CLICK 3 (P24): victory, then the replay anomaly.
        s2_stage = VGroup(pipe_cards, pipe_arrows, p2_note, p2_pill)
        t3, r_bg3, r_hi3 = _make_header(
            "Pivot 3 · Beating Frozen DQN — <span foreground='#E5B567'>Did Legal Moves Cause the Flips?</span>",
            C_CORAL,
        )
        win_big = Text("258 / 300 Wins", font=MONO, font_size=34.0, weight=BOLD, color=C_GREEN)
        win_sub = Text("86.0% win rate · 95% CI 77.7% – 93.0%", font=SANS, font_size=13.5, color=C_SOFT)
        seed_rows = VGroup(
            Text("Seed 29102: 90 / 100 wins  (mean +7.83)", font=MONO, font_size=12.5, color=C_CYAN),
            Text("Seed 29103: 89 / 100 wins  (mean +7.73)", font=MONO, font_size=12.5, color=C_CYAN),
            Text("Seed 29104: 79 / 100 wins  (mean +5.54)", font=MONO, font_size=12.5, color=C_CYAN),
        ).arrange(DOWN, buff=0.10, aligned_edge=LEFT)
        margin_badge = MarkupText(
            "Widest win: <span foreground='#E5B567'><b>21 : 2</b></span> · all 23 points ordinary · 0 penalties",
            font=SANS, font_size=13.0, color=C_TEXT,
        )
        left_grp = VGroup(win_big, win_sub, seed_rows, margin_badge).arrange(DOWN, buff=0.22)
        if left_grp.width > 5.5:
            left_grp.scale_to_fit_width(5.5)
        left_box = SurroundingRectangle(
            left_grp, color=C_GREEN, buff=0.26, stroke_width=1.6,
            fill_color=COURT_BG, fill_opacity=0.80, corner_radius=0.12,
        )
        left_panel = VGroup(left_box, left_grp).move_to([-3.35, 0.20, 0.0])

        # Exact overlay geometry: do not move, resize, or restyle this viewport.
        mc = np.array([3.20, 0.20, 0.0]); mcw, mch = 768.0 / 135.0, 576.0 / 135.0
        m_box = Rectangle(
            width=mcw, height=mch, fill_color="#0D1119", fill_opacity=1.0,
            stroke_color=C_CORAL, stroke_width=2.2,
        ).move_to(mc)
        m_hdr = Text(
            "Real Match Replay · 17 Straight Points in the 21:2 Win",
            font=SERIF, font_size=14.0, weight=BOLD, color=C_CORAL,
        )
        if m_hdr.width > mcw + 0.10:
            m_hdr.scale_to_fit_width(mcw + 0.10)
        m_hdr.next_to(m_box, UP, buff=0.14).align_to(m_box, LEFT)
        m_alert = MarkupText(
            "Can legal left-paddle moves change the frozen DQN’s choice?",
            font=SANS, font_size=12.6, color=C_SOFT,
        )
        if m_alert.width > mcw + 0.20:
            m_alert.scale_to_fit_width(mcw + 0.20)
        m_alert.next_to(m_box, DOWN, buff=0.14)
        p3_bottom = MarkupText(
            "Next: test whether legal moves causally alter the frozen DQN, then learn to <span foreground='#E5B567'><b>minimize its score</b></span>.",
            font=SERIF, font_size=15.2, color=C_TEXT,
        ).move_to(DOWN * 3.05)
        if p3_bottom.width > 12.6:
            p3_bottom.scale_to_fit_width(12.6)
        self.play(
            FadeOut(s2_stage, shift=DOWN * 0.18),
            ReplacementTransform(title, t3), ReplacementTransform(r_bg, r_bg3), ReplacementTransform(r_hi, r_hi3),
            run_time=0.70,
        )
        title, r_bg, r_hi = t3, r_bg3, r_hi3
        self.play(FadeIn(left_panel, shift=RIGHT * 0.15, run_time=0.60))
        self.play(Circumscribe(margin_badge, color=C_GOLD, buff=0.05, run_time=0.60))
        self.play(FadeIn(m_hdr, shift=UP * 0.06, run_time=0.45), Create(m_box, run_time=0.50))
        self.play(FadeIn(m_alert, shift=UP * 0.08), FadeIn(p3_bottom, shift=UP * 0.10), run_time=0.55)
        self.wait(0.20)
        self.next_slide()

        # CLICK 4 (P25): upgrade the objective and bridge to Acts 3-5.
        s3_stage = VGroup(left_panel, m_hdr, m_box, m_alert, p3_bottom)
        t4, r_bg4, r_hi4 = _make_header(
            "Pivot 4 · Metric Upgrade: <span foreground='#E06C75'>Minimize Frozen DQN Score</span>",
            C_GOLD,
        )
        g1_tag = Text("STAGE 1 · WINNING (COMPLETE)", font=MONO, font_size=13.0, weight=BOLD, color=C_GREEN)
        g1_eq = MarkupText(
            "<span foreground='#83C167'><b>Score(Challenger) &gt; Score(Frozen DQN)</b></span>",
            font=MONO, font_size=16.0, color=C_TEXT,
        )
        g1_desc = Text(
            "• Goal: prove a legal pixel challenger can win reliably\n"
            "• Method: tracker demonstrations + pixel-geometry cloning\n"
            "• Result: 258 / 300 wins (86.0%); widest win 21 : 2",
            font=SANS, font_size=13.2, color=C_SOFT, line_spacing=1.35,
        )
        g1_inner = VGroup(g1_tag, g1_eq, g1_desc).arrange(DOWN, buff=0.20, aligned_edge=LEFT)
        g1_box = SurroundingRectangle(
            g1_inner, color=C_GREEN, buff=0.26, stroke_width=1.6,
            fill_color=COURT_BG, fill_opacity=0.82, corner_radius=0.12,
        )
        g1_card = VGroup(g1_box, g1_inner)
        g2_tag = Text("STAGE 2 · TARGETED SCORE SUPPRESSION", font=MONO, font_size=13.0, weight=BOLD, color=C_CORAL)
        g2_eq = MarkupText(
            "<span foreground='#E06C75'><b>min  Score(Frozen DQN)</b></span>",
            font=MONO, font_size=18.5, color=C_TEXT,
        )
        g2_desc = Text(
            "• Goal: expose failures and minimize the frozen DQN's score\n"
            "• Act 3: causal forks test legal-perturbation action flips\n"
            "• Acts 4–5: Indago finds weak openings; equal-frame audit",
            font=SANS, font_size=13.2, color=C_SOFT, line_spacing=1.35,
        )
        g2_inner = VGroup(g2_tag, g2_eq, g2_desc).arrange(DOWN, buff=0.20, aligned_edge=LEFT)
        g2_box = SurroundingRectangle(
            g2_inner, color=C_CORAL, buff=0.26, stroke_width=2.0,
            fill_color=COURT_BG, fill_opacity=0.88, corner_radius=0.12,
        )
        g2_card = VGroup(g2_box, g2_inner)
        th = max(g1_box.height, g2_box.height)
        g1_box.stretch_to_fit_height(th)
        g2_box.stretch_to_fit_height(th)
        g1_inner.move_to(g1_box.get_center())
        g2_inner.move_to(g2_box.get_center())
        mid_arrow = Arrow(LEFT * 0.45, RIGHT * 0.45, color=C_GOLD, stroke_width=3.2, tip_length=0.22)
        upgrade_lbl = Text("METRIC UPGRADE", font=SANS, font_size=12.0, weight=BOLD, color=C_GOLD).next_to(mid_arrow, UP, buff=0.08)
        arrow_grp = VGroup(mid_arrow, upgrade_lbl)
        dual_row = VGroup(g1_card, arrow_grp, g2_card).arrange(RIGHT, buff=0.35)
        if dual_row.width > 12.8:
            dual_row.scale_to_fit_width(12.8)
        dual_row.move_to(UP * 0.35)
        road_rule = Line([-5.8, -1.85, 0], [5.8, -1.85, 0], color=COURT_BD, stroke_width=1.1)
        road_txt = MarkupText(
            "<span foreground='#E06C75'><b>Act 3</b></span> Verify causal flips    ->    "
            "<span foreground='#58C4DD'><b>Act 4</b></span> Hunt weak openings with Indago    ->    "
            "<span foreground='#E5B567'><b>Act 5</b></span> Audit equal emulator frames",
            font=SANS, font_size=14.5, color=C_SOFT,
        ).move_to(DOWN * 2.45)
        if road_txt.width > 12.6:
            road_txt.scale_to_fit_width(12.6)
        hook_end = Text(
            "Next: same-state causal forks with the frozen DQN and legal challenger ->",
            font=SERIF, font_size=15.5, color=C_GOLD,
        ).move_to(DOWN * 3.20)
        self.play(
            FadeOut(s3_stage, shift=DOWN * 0.18),
            ReplacementTransform(title, t4), ReplacementTransform(r_bg, r_bg4), ReplacementTransform(r_hi, r_hi4),
            run_time=0.70,
        )
        self.play(FadeIn(g1_card, shift=RIGHT * 0.15, run_time=0.55))
        self.play(Create(mid_arrow, run_time=0.40), FadeIn(upgrade_lbl, shift=UP * 0.06, run_time=0.35))
        self.play(FadeIn(g2_card, shift=RIGHT * 0.18, run_time=0.60))
        self.play(Circumscribe(g2_eq, color=C_GOLD, buff=0.07, run_time=0.80))
        self.play(
            Create(road_rule, run_time=0.35), FadeIn(road_txt, shift=UP * 0.08, run_time=0.50),
            FadeIn(hook_end, shift=RIGHT * 0.12, run_time=0.50),
        )
        self.wait(0.55)
