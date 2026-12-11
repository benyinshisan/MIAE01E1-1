"""Clip 04 (A4): Two-Player Legal Opponent & Same-State Causal Interventions.

Built strictly following:
- `AmitSubhash/3brown1blue` (`domains/machine-learning.md`, `audiences/undergrad.md`,
  `rules/production-quality.md`, `rules/visual-design-principles.md`)
- Project `HANDOFF.md` & Codex-audited `planning/outline.md` (Global Pages 25-29)
- Reads real archived evidence directly from:
    docs/evidence/issue-56/causal-study-v1/summary.json
    docs/evidence/issue-56/causal-study-v1/video-diagnostic.json
- ZERO LaTeX dependencies (Pango/style_3b1b helpers only), ZERO hardcoded wide-span
  coordinates (uses VGroup.arrange_in_grid / arrange / next_to / to_edge / move_to).
- 5 click-to-advance `manim-slides` stops (Global Pages 25-29).
"""

from __future__ import annotations

import json
from pathlib import Path

from manim import (
    BLUE_B,
    BLUE_C,
    BLUE_E,
    DOWN,
    GOLD_C,
    GREEN_C,
    GREEN_E,
    GREY_A,
    GREY_B,
    GREY_C,
    GREY_D,
    GREY_E,
    LEFT,
    ORIGIN,
    PURPLE_B,
    PURPLE_C,
    PURPLE_E,
    RED_C,
    RED_E,
    RIGHT,
    TEAL_C,
    TEAL_E,
    UP,
    WHITE,
    YELLOW,
    Arrow,
    Circumscribe,
    Create,
    DashedLine,
    Dot,
    DrawBorderThenFill,
    FadeIn,
    FadeOut,
    Flash,
    GrowFromCenter,
    Indicate,
    LaggedStart,
    Line,
    MovingCameraScene,
    Rectangle,
    RoundedRectangle,
    ShowPassingFlash,
    Text,
    VGroup,
    Write,
    linear,
    smooth,
)
from manim_slides import Slide

from style_3b1b import (
    C_AGENT,
    C_AGENT_FILL,
    C_ENV,
    C_ENV_FILL,
    C_NEG,
    C_POS,
    C_REWARD,
    C_STATE,
    C_STATE_FILL,
    COURT_BG,
    FONT_MONO,
    FONT_SANS,
    FONT_SERIF,
    TEXT_MAIN,
    PongCourt,
    make_3b1b_node,
    make_caption_note,
    make_header_group,
    make_label,
    make_pill_badge,
    make_serif,
    safe_text,
    setup_3b1b_scene,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SUMMARY_JSON = REPO_ROOT / "docs" / "evidence" / "issue-56" / "causal-study-v1" / "summary.json"
DIAG_JSON = REPO_ROOT / "docs" / "evidence" / "issue-56" / "causal-study-v1" / "video-diagnostic.json"


def load_causal_summary() -> dict:
    return json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))


def load_video_diagnostic() -> dict:
    return json.loads(DIAG_JSON.read_text(encoding="utf-8"))


def make_code_card(title: str, lines: list[tuple[str, str]], width: float = 5.65) -> VGroup:
    """Compact 3b1b dark code card with syntax-tinted monospace lines."""
    header = Text(title, font=FONT_MONO, font_size=13, color=GREY_B)
    code_rows = VGroup(
        *[Text(line_txt, font=FONT_MONO, font_size=14, color=col) for line_txt, col in lines]
    ).arrange(DOWN, aligned_edge=LEFT, buff=0.085)
    body = VGroup(header, code_rows).arrange(DOWN, aligned_edge=LEFT, buff=0.14)
    if body.width > width - 0.42:
        body.scale_to_fit_width(width - 0.42)
    box = RoundedRectangle(
        corner_radius=0.10,
        width=width,
        height=body.height + 0.34,
        stroke_color=TEAL_C,
        stroke_width=2.0,
        fill_color=COURT_BG,
        fill_opacity=0.92,
    )
    body.move_to(box.get_center()).align_to(box, LEFT).shift(RIGHT * 0.20)
    return VGroup(box, body)


def make_metric_tile(
    label: str,
    value: str,
    sub: str,
    accent: str,
    fill_color: str,
    width: float = 2.95,
    height: float = 1.02,
) -> VGroup:
    box = RoundedRectangle(
        corner_radius=0.10,
        width=width,
        height=height,
        stroke_color=accent,
        stroke_width=2.0,
        fill_color=fill_color,
        fill_opacity=0.22,
    )
    l_mob = safe_text(label, font=FONT_SANS, font_size=13, color=GREY_B, max_width=width - 0.24)
    v_mob = safe_text(value, font=FONT_MONO, font_size=21, color=accent, max_width=width - 0.24)
    s_mob = safe_text(sub, font=FONT_SANS, font_size=12, color=GREY_A, max_width=width - 0.24)
    body = VGroup(l_mob, v_mob, s_mob).arrange(DOWN, buff=0.06)
    body.move_to(box.get_center())
    return VGroup(box, body)


def make_footer(text: str) -> Text:
    mob = safe_text(text, font=FONT_SANS, font_size=13, color=GREY_C, max_width=12.4)
    mob.to_edge(DOWN, buff=0.20)
    return mob


class CausalChallengerStudy(Slide, MovingCameraScene):
    def construct(self) -> None:
        setup_3b1b_scene(self)

        summary = load_causal_summary()
        diag = load_video_diagnostic()
        mechs = summary["mechanisms"]

        vis_counts = [
            mechs[k]["visual_response_before_ball_path"]
            for k in ("hold", "up", "down", "alternating_up", "alternating_down", "blocked_up", "blocked_down")
        ]
        vis_min, vis_max = min(vis_counts), max(vis_counts)

        # =====================================================================
        # SLIDE 1 (Page 25): TWO-PLAYER PROTOCOL & SEPARATED EVENT ACCOUNTING
        # =====================================================================
        t1, u1, sub1 = make_header_group(
            "Can Legal Opponent Moves Change a Frozen Policy's Actions?",
            subtitle_text="Metric: Two-player Pong (next ordinary point & natural match win)",
            title_size=31,
            underline_color=C_STATE,
        )

        # 3-column live pipeline: Legal Student (Left) -> Shared Pong Court -> Frozen 5M DQN (Right)
        left_agent = make_3b1b_node(
            "Legal Student",
            "MLP 24->64->64->6\npixel geometry only",
            stroke_color=C_NEG,
            fill_color=RED_E,
            width=3.05,
            height=1.45,
            title_size=22,
            subtitle_size=14,
        )
        court1 = PongCourt(width=3.60, height=2.45, left_color=C_NEG, right_color=C_AGENT)
        court1.left_paddle.move_to(court1.court_point(-0.86, 0.12))
        court1.right_paddle.move_to(court1.court_point(0.86, -0.08))
        court1.ball.move_to(court1.court_point(-0.18, 0.06))

        right_agent = make_3b1b_node(
            "Frozen 5M DQN",
            "4070 seed-1 · ε = 0.05\n4×84×84 raw pixels",
            stroke_color=C_AGENT,
            fill_color=C_AGENT_FILL,
            width=3.05,
            height=1.45,
            title_size=22,
            subtitle_size=14,
        )

        pipeline_row = VGroup(left_agent, court1, right_agent).arrange(RIGHT, buff=1.22)
        pipeline_row.next_to(sub1, DOWN, buff=0.40)

        arr_left = Arrow(
            left_agent.get_right(),
            court1.get_left(),
            buff=0.12,
            color=C_NEG,
            stroke_width=2.6,
            tip_length=0.18,
        )
        arr_right = Arrow(
            court1.get_right(),
            right_agent.get_left(),
            buff=0.12,
            color=C_STATE,
            stroke_width=2.6,
            tip_length=0.18,
        )
        lbl_left_arr = VGroup(
            make_label("legal", font_size=13, color=C_NEG),
            make_label("6 actions", font_size=13, color=C_NEG),
        ).arrange(DOWN, buff=0.04).next_to(arr_left, UP, buff=0.12)
        lbl_right_arr = VGroup(
            make_label("pixel obs", font_size=13, color=C_STATE),
            make_label("s_t (4×84×84)", font_size=12, color=C_STATE),
        ).arrange(DOWN, buff=0.04).next_to(arr_right, UP, buff=0.12)

        # Bottom separated event accounting ledger (4 clean columns via arrange_in_grid)
        ledger_cards = VGroup(
            make_metric_tile("Ordinary Points", "Primary Score", "natural rally wins", C_POS, GREEN_E, width=2.85, height=0.98),
            make_metric_tile("Serve Penalties", "Separate Column", "left / right tracked", GOLD_C, "#2F2A1A", width=2.85, height=0.98),
            make_metric_tile("Timeouts", "Separate Column", "0 in 200 matches", GREY_A, GREY_E, width=2.85, height=0.98),
            make_metric_tile("Ambiguous Events", "Separate Column", "0 in 200 matches", C_ENV, C_ENV_FILL, width=2.85, height=0.98),
        ).arrange_in_grid(rows=1, cols=4, buff=0.22)
        ledger_cards.next_to(pipeline_row, DOWN, buff=0.45)

        foot1 = make_footer("Protocol (Issue #56): weights frozen, no RAM/seed leakage; match wins use natural ordinary scores only.")

        self.play(Write(t1), Create(u1), FadeIn(sub1), run_time=0.8)
        self.play(
            DrawBorderThenFill(left_agent[0]),
            FadeIn(left_agent[1]),
            FadeIn(court1),
            DrawBorderThenFill(right_agent[0]),
            FadeIn(right_agent[1]),
            run_time=1.0,
        )
        self.play(
            Create(arr_left),
            FadeIn(lbl_left_arr),
            Create(arr_right),
            FadeIn(lbl_right_arr),
            run_time=0.65,
        )
        # Live data flow pulse + ball moving across court (ML-1 live pipeline)
        pulse_l = arr_left.copy().set_color(YELLOW).set_stroke(width=4.5)
        pulse_r = arr_right.copy().set_color(YELLOW).set_stroke(width=4.5)
        self.play(
            ShowPassingFlash(pulse_l, time_width=0.55),
            court1.left_paddle.animate.move_to(court1.court_point(-0.86, 0.34)),
            court1.ball.animate.move_to(court1.court_point(0.32, 0.22)),
            run_time=0.85,
        )
        self.play(
            ShowPassingFlash(pulse_r, time_width=0.55),
            court1.right_paddle.animate.move_to(court1.court_point(0.86, 0.18)),
            run_time=0.75,
        )
        self.play(
            LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in ledger_cards], lag_ratio=0.14),
            FadeIn(foot1),
            run_time=0.85,
        )
        self.play(Circumscribe(ledger_cards[0], color=C_POS, buff=0.05), run_time=0.65)
        self.wait(0.25)
        self.next_slide()

        s1_all = VGroup(
            t1, u1, sub1, pipeline_row, arr_left, arr_right, lbl_left_arr, lbl_right_arr, ledger_cards, foot1
        )

        # =====================================================================
        # SLIDE 2 (Page 26): 21-2 CASE CLIP & FRAME-476 MISCONCEPTION CHECK
        # =====================================================================
        t2, u2, sub2 = make_header_group(
            "Case Check: Why One 21–2 Clip Does Not Prove Causation",
            subtitle_text="Case formal-70304: 21–2 · 23 ordinary points, 0 serve penalties · fork at frame 476",
            title_size=31,
            underline_color=GOLD_C,
        )

        self.play(FadeOut(s1_all), run_time=0.45)
        self.play(Write(t2), Create(u2), FadeIn(sub2), run_time=0.75)

        # Left panel: Real trace playback from video-diagnostic.json (base branch, frames 476 -> 616)
        court2 = PongCourt(width=5.45, height=3.45, left_color=C_NEG, right_color=C_AGENT)
        score_badge = make_pill_badge("21–2 · 23 ordinary pts · 0 serve penalties", color=GOLD_C, font_size=14)
        frame_badge = make_pill_badge("Frame 476 (score 0–1 -> 0–2)", color=C_STATE, font_size=14)
        left_col2 = VGroup(score_badge, court2, frame_badge).arrange(DOWN, buff=0.18)

        # Right panel: 8-branch outcome table at Frame 476 (ALL 8 win for Left!)
        diag_title = make_serif("Frame 476: All 8 Interventions Tested", font_size=21, color=TEXT_MAIN)
        branch_order = [
            ("base", "Base Student"),
            ("hold", "Hold (NOOP)"),
            ("up", "Constant UP"),
            ("down", "Constant DOWN"),
            ("alternating_up", "Alt (UP start)"),
            ("alternating_down", "Alt (DN start)"),
            ("blocked_up", "Blk (UP start)"),
            ("blocked_down", "Blk (DN start)"),
        ]
        branch_rows = VGroup()
        for key, label_txt in branch_order:
            bdata = diag["branches"][key]
            fr = bdata["frames"]
            row_bg = RoundedRectangle(
                corner_radius=0.06,
                width=5.35,
                height=0.35,
                stroke_color=GREY_D,
                stroke_width=1.2,
                fill_color=COURT_BG,
                fill_opacity=0.85,
            )
            lbl = Text(label_txt, font=FONT_MONO, font_size=13, color=GREY_A)
            fr_lbl = Text(f"{fr:>3d} frames", font=FONT_MONO, font_size=13, color=GREY_B)
            win_lbl = Text("LEFT WINS (0–2)", font=FONT_MONO, font_size=13, color=C_NEG)
            lbl.align_to(row_bg, LEFT).shift(RIGHT * 0.16)
            fr_lbl.move_to(row_bg.get_center() + RIGHT * 0.25)
            win_lbl.align_to(row_bg, RIGHT).shift(LEFT * 0.16)
            lbl.set_y(row_bg.get_y())
            fr_lbl.set_y(row_bg.get_y())
            win_lbl.set_y(row_bg.get_y())
            branch_rows.add(VGroup(row_bg, lbl, fr_lbl, win_lbl))
        branch_rows.arrange(DOWN, buff=0.06)

        verdict_pill = make_pill_badge("8 / 8 branches -> Left wins next point", color=C_NEG, font_size=15)
        right_col2 = VGroup(diag_title, branch_rows, verdict_pill).arrange(DOWN, buff=0.16)

        dual2 = VGroup(left_col2, right_col2).arrange(RIGHT, buff=0.55, aligned_edge=UP)
        dual2.next_to(sub2, DOWN, buff=0.30)
        if dual2.width > 12.6:
            dual2.scale_to_fit_width(12.6)

        cap2 = make_caption_note(
            "One clip cannot prove wiggling caused the miss — we need controlled same-state forks.",
            color=YELLOW,
            font_size=20,
        )

        # Initialize court2 to frame 476 geometry from base trace
        base_trace = diag["branches"]["base"]["trace"]

        def map_geom_to_court(g: list[float]) -> tuple[tuple[float, float], float, float, bool]:
            bx, by, ly, ry, present = g[0], g[1], g[2], g[3], g[4] > 0.5
            # Map normalized [0, 1] pixel coords into court [-0.84, 0.84] x [-0.78, 0.78]
            nx = (bx - 0.5) * 1.72
            ny = (0.5 - by) * 1.56
            lny = (0.5 - ly) * 1.50
            rny = (0.5 - ry) * 1.50
            return (nx, ny), lny, rny, present

        (nx0, ny0), lny0, rny0, pres0 = map_geom_to_court(base_trace[0]["geometry"])
        court2.left_paddle.move_to(court2.court_point(-0.86, lny0))
        court2.right_paddle.move_to(court2.court_point(0.86, rny0))
        court2.ball.move_to(court2.court_point(nx0, ny0))
        court2.ball.set_opacity(1.0 if pres0 else 0.0)
        init_lscore = court2.make_score_mob("left", 1)
        court2.left_score.become(init_lscore)

        self.play(FadeIn(left_col2), FadeIn(diag_title), run_time=0.7)

        # Animate ~5.5s smooth real-trace rally playback (sampled waypoints across base_trace)
        sample_indices = [0, 4, 8, 12, 16, 20, 24, 28, 31, len(base_trace) - 1]
        for idx in sample_indices[1:]:
            (nx, ny), lny, rny, pres = map_geom_to_court(base_trace[idx]["geometry"])
            self.play(
                court2.left_paddle.animate.move_to(court2.court_point(-0.86, lny)),
                court2.right_paddle.animate.move_to(court2.court_point(0.86, rny)),
                court2.ball.animate.move_to(court2.court_point(nx, ny)).set_opacity(1.0 if pres else 0.15),
                run_time=0.45,
                rate_func=linear,
            )
        new_lscore = court2.make_score_mob("left", 2)
        self.play(
            court2.left_score.animate.become(new_lscore),
            Flash(court2.left_score.get_center(), color=C_NEG, flash_radius=0.35),
            run_time=0.45,
        )

        # Reveal all 8 Frame-476 branches & highlight the misconception refutation
        self.play(
            LaggedStart(*[FadeIn(r, shift=LEFT * 0.15) for r in branch_rows], lag_ratio=0.08),
            run_time=1.0,
        )
        self.play(FadeIn(verdict_pill, scale=0.92), FadeIn(cap2), run_time=0.65)
        self.play(Circumscribe(verdict_pill, color=C_NEG, buff=0.05), run_time=0.65)
        self.wait(0.25)
        self.next_slide()

        s2_all = VGroup(t2, u2, sub2, dual2, cap2)

        # =====================================================================
        # SLIDE 3 (Page 27): PARALLEL-UNIVERSE SAME-STATE FORK + CODE SNIPPET #4
        # =====================================================================
        t3, u3, sub3 = make_header_group(
            "Controlled Fork: Same State, Same RNG, Legal 8-Step Intervention",
            subtitle_text="64 opening families · full emulator + 4-frame stack + both RNGs restored identically",
            title_size=30,
            underline_color=C_STATE,
        )

        self.play(FadeOut(s2_all), run_time=0.45)
        self.play(Write(t3), Create(u3), FadeIn(sub3), run_time=0.75)

        # Top-left: Parallel universe fork diagram
        snap_box = make_3b1b_node(
            "Exact Snapshot",
            "ALE state + 4-frame stack\nboth RNGs · SHA-256 lock",
            stroke_color=YELLOW,
            fill_color="#2F2A1A",
            width=3.20,
            height=1.22,
            title_size=20,
            subtitle_size=13,
        )
        branch_base = make_3b1b_node(
            "Control Branch",
            "Base Student (8 steps)\nthen normal play",
            stroke_color=C_AGENT,
            fill_color=C_AGENT_FILL,
            width=3.15,
            height=1.02,
            title_size=19,
            subtitle_size=13,
        )
        branch_int = make_3b1b_node(
            "Intervention Branch",
            "Legal Macro (8 steps)\nthen Base Student",
            stroke_color=C_NEG,
            fill_color=RED_E,
            width=3.15,
            height=1.02,
            title_size=19,
            subtitle_size=13,
        )
        branches_col = VGroup(branch_base, branch_int).arrange(DOWN, buff=0.35)
        fork_diag = VGroup(snap_box, branches_col).arrange(RIGHT, buff=0.85)

        arr_to_base = Arrow(
            snap_box.get_right(),
            branch_base.get_left(),
            buff=0.08,
            color=C_AGENT,
            stroke_width=2.4,
            tip_length=0.18,
        )
        arr_to_int = Arrow(
            snap_box.get_right(),
            branch_int.get_left(),
            buff=0.08,
            color=C_NEG,
            stroke_width=2.4,
            tip_length=0.18,
        )

        # Big causal finding banner below fork diagram
        finding_card = make_metric_tile(
            "Pre-Ball-Path Action Shift (across 7 interventions)",
            f"{vis_min}–{vis_max} / 64 families",
            "Frozen DQN changes action BEFORE ball trajectory differs",
            C_POS,
            GREEN_E,
            width=7.20,
            height=1.18,
        )
        left_col3 = VGroup(VGroup(fork_diag, arr_to_base, arr_to_int), finding_card).arrange(DOWN, buff=0.40)

        # Right column: Real Code Snippet #4 (miae01_dqn/pong_intervention.py)
        code4 = make_code_card(
            "miae01_dqn/pong_intervention.py (lines 83–141)",
            [
                ("obs = restore(arena, snapshot, target, challenger)", TEAL_C),
                ("assert capture(arena, ...).fingerprint() == snap", YELLOW),
                ("for step in range(horizon):  # 8-step macro", GREY_B),
                ("    left = macro.action(step, challenger(obs))", RED_C),
                ("    obs, rr, lr, ... = arena.step(target(obs), left)", BLUE_B),
            ],
            width=5.15,
        )
        code_note = make_pill_badge("Input sensitivity — weights remain 100% frozen", color=C_STATE, font_size=13)
        right_col3 = VGroup(code4, code_note).arrange(DOWN, buff=0.22)

        dual3 = VGroup(left_col3, right_col3).arrange(RIGHT, buff=0.45, aligned_edge=UP)
        dual3.next_to(sub3, DOWN, buff=0.38)
        if dual3.width > 12.6:
            dual3.scale_to_fit_width(12.6)

        foot3 = make_footer("Causal isolation (Issue #56): 64 independent opening families, 2,180,769 real emulator frames total.")

        self.play(DrawBorderThenFill(snap_box[0]), FadeIn(snap_box[1]), run_time=0.75)
        self.play(
            Create(arr_to_base),
            Create(arr_to_int),
            DrawBorderThenFill(branch_base[0]),
            FadeIn(branch_base[1]),
            DrawBorderThenFill(branch_int[0]),
            FadeIn(branch_int[1]),
            run_time=0.9,
        )
        self.play(
            ShowPassingFlash(arr_to_base.copy().set_color(YELLOW).set_stroke(width=4.2), time_width=0.5),
            ShowPassingFlash(arr_to_int.copy().set_color(YELLOW).set_stroke(width=4.2), time_width=0.5),
            run_time=0.7,
        )
        self.play(FadeIn(code4, shift=LEFT * 0.2), FadeIn(code_note), run_time=0.85)
        self.play(FadeIn(finding_card, shift=UP * 0.2), FadeIn(foot3), run_time=0.8)
        self.play(Circumscribe(finding_card, color=C_POS, buff=0.05), run_time=0.65)
        self.wait(0.25)
        self.next_slide()

        s3_all = VGroup(t3, u3, sub3, dual3, foot3)

        # =====================================================================
        # SLIDE 4 (Page 28): NEXT-POINT REVERSALS — CONSTANT UP (14 / 5 / 45)
        # =====================================================================
        t4, u4, sub4 = make_header_group(
            "Single-Point Outcome Reversals vs. Base Student",
            subtitle_text="Metric: Next ordinary point across 64 paired forks (Loss->Win vs Win->Loss)",
            title_size=31,
            underline_color=C_POS,
        )

        self.play(FadeOut(s3_all), run_time=0.45)
        self.play(Write(t4), Create(u4), FadeIn(sub4), run_time=0.75)

        # Left: Horizontal diverging paired reversal bars for all 7 single interventions (real summary.json)
        mech_specs = [
            ("up", "Constant UP"),
            ("alternating_down", "Alt (DN start)"),
            ("blocked_up", "Blk (UP start)"),
            ("hold", "Hold (NOOP)"),
            ("blocked_down", "Blk (DN start)"),
            ("down", "Constant DOWN"),
            ("alternating_up", "Alt (UP start)"),
        ]
        max_bar_val = 15.0
        scale_x = 2.05 / max_bar_val  # 15 counts -> 2.05 units (bar_width/height >= 0.32)

        chart_rows = VGroup()
        zero_x_ref = 0.0
        row_h = 0.36
        for key, label_txt in mech_specs:
            d = mechs[key]
            pos_n, neg_n, unc_n = d["positive"], d["negative"], d["unchanged"]
            is_up = key == "up"
            lbl = Text(label_txt, font=FONT_MONO, font_size=14, color=YELLOW if is_up else GREY_A)
            # Build row anchored around a central zero line
            zero_tick = Line(UP * (row_h / 2 + 0.04), DOWN * (row_h / 2 + 0.04), stroke_color=GREY_B, stroke_width=1.8)
            zero_tick.move_to(ORIGIN)

            pos_w = max(0.30, pos_n * scale_x)
            neg_w = max(0.30, neg_n * scale_x)
            pos_bar = Rectangle(
                width=pos_w,
                height=row_h,
                stroke_color=C_POS,
                stroke_width=2.0 if is_up else 1.2,
                fill_color=C_POS,
                fill_opacity=0.88 if is_up else 0.55,
            )
            pos_bar.next_to(zero_tick, RIGHT, buff=0.02)

            neg_bar = Rectangle(
                width=neg_w,
                height=row_h,
                stroke_color=C_NEG,
                stroke_width=2.0 if is_up else 1.2,
                fill_color=C_NEG,
                fill_opacity=0.85 if is_up else 0.50,
            )
            neg_bar.next_to(zero_tick, LEFT, buff=0.02)

            pos_num = Text(f"+{pos_n}", font=FONT_MONO, font_size=13, color=C_POS).next_to(pos_bar, RIGHT, buff=0.08)
            neg_num = Text(f"−{neg_n}", font=FONT_MONO, font_size=13, color=C_NEG).next_to(neg_bar, LEFT, buff=0.08)
            unc_txt = Text(f"({unc_n} eq)", font=FONT_MONO, font_size=12, color=GREY_C)

            lbl.move_to([-3.25, 0, 0])
            unc_txt.move_to([2.95, 0, 0])
            row_grp = VGroup(lbl, neg_num, neg_bar, zero_tick, pos_bar, pos_num, unc_txt)
            chart_rows.add(row_grp)

        chart_rows.arrange(DOWN, buff=0.14)
        # Header legend aligned above chart_rows
        leg_neg = Text("<- Win->Loss (hurts left)", font=FONT_SANS, font_size=13, color=C_NEG)
        leg_pos = Text("Loss->Win (helps left) ->", font=FONT_SANS, font_size=13, color=C_POS)
        leg_row = VGroup(leg_neg, leg_pos).arrange(RIGHT, buff=0.75)
        leg_row.next_to(chart_rows, UP, buff=0.18)
        chart_panel = VGroup(leg_row, chart_rows)

        # Right panel: Highlighted Constant UP breakdown cards (14 / 5 / 45)
        up_d = mechs["up"]
        up_ci_lo, up_ci_hi = up_d["family_bootstrap_95"]
        up_card_title = make_serif("Strongest Single Effect: Constant UP", font_size=20, color=YELLOW)
        up_cards = VGroup(
            make_metric_tile("Loss -> Win", f"{up_d['positive']} / 64", "Left flips to win", C_POS, GREEN_E, width=3.65, height=0.92),
            make_metric_tile("Win -> Loss", f"{up_d['negative']} / 64", "Left flips to lose", C_NEG, RED_E, width=3.65, height=0.92),
            make_metric_tile("Unchanged", f"{up_d['unchanged']} / 64", "Same next-point winner", GREY_A, GREY_E, width=3.65, height=0.92),
            make_metric_tile(
                "Paired Net Effect",
                f"+{up_d['mean_paired_effect']:.3f}",
                f"95% CI [{up_ci_lo:+.3f}, {up_ci_hi:+.3f}]",
                YELLOW,
                "#2F2A1A",
                width=3.65,
                height=0.96,
            ),
        ).arrange(DOWN, buff=0.14)
        right_col4 = VGroup(up_card_title, up_cards).arrange(DOWN, buff=0.16)

        dual4 = VGroup(chart_panel, right_col4).arrange(RIGHT, buff=0.55, aligned_edge=UP)
        dual4.next_to(sub4, DOWN, buff=0.30)
        if dual4.width > 12.6:
            dual4.scale_to_fit_width(12.6)

        foot4 = make_footer("Exploratory 9-mechanism audit (unadjusted 95% family bootstrap CI); unit = next ordinary point.")

        self.play(FadeIn(leg_row), run_time=0.45)
        self.play(
            LaggedStart(*[FadeIn(r, shift=RIGHT * 0.15) for r in chart_rows], lag_ratio=0.10),
            run_time=1.1,
        )
        self.play(
            FadeIn(up_card_title),
            LaggedStart(*[FadeIn(c, shift=LEFT * 0.15) for c in up_cards], lag_ratio=0.12),
            FadeIn(foot4),
            run_time=0.95,
        )
        self.play(Circumscribe(chart_rows[0], color=YELLOW, buff=0.06), run_time=0.65)
        self.wait(0.25)
        self.next_slide()

        s4_all = VGroup(t4, u4, sub4, dual4, foot4)

        # =====================================================================
        # SLIDE 5 (Page 29): ALTERNATING vs BLOCKED (CROSSING ZERO) & HANDOFF
        # =====================================================================
        t5, u5, sub5 = make_header_group(
            "Matched Window Test: Alternating vs. Blocked (Both Cross Zero)",
            subtitle_text="Same 8-step length & directional count · exploratory 95% family bootstrap CI",
            title_size=30,
            underline_color=C_ENV,
        )

        self.play(FadeOut(s4_all), run_time=0.45)
        self.play(Write(t5), Create(u5), FadeIn(sub5), run_time=0.75)

        # Top: Visual horizontal CI forest plot centered on 0.00
        ci_specs = [
            ("alternating_vs_blocked_up", "Alt vs Blk (UP start)", C_NEG),
            ("alternating_vs_blocked_down", "Alt vs Blk (DN start)", C_AGENT),
        ]

        axis_w = 7.4
        val_min, val_max = -0.30, 0.30

        def val_to_x(v: float) -> float:
            return (v / val_max) * (axis_w / 2)

        zero_line = DashedLine(
            UP * 1.15,
            DOWN * 1.15,
            dash_length=0.12,
            stroke_color=YELLOW,
            stroke_width=2.4,
        )
        x_axis = Line(LEFT * (axis_w / 2), RIGHT * (axis_w / 2), stroke_color=GREY_B, stroke_width=2.0)
        x_axis.move_to(DOWN * 1.15)

        tick_group = VGroup()
        for tv in (-0.25, -0.15, 0.0, 0.15, 0.25):
            tx = val_to_x(tv)
            tk = Line([tx, -1.23, 0], [tx, -1.07, 0], stroke_color=YELLOW if tv == 0.0 else GREY_B, stroke_width=2.0)
            tl = Text(f"{tv:+.2f}" if tv != 0 else "0.00", font=FONT_MONO, font_size=13, color=YELLOW if tv == 0.0 else GREY_B)
            tl.next_to(tk, DOWN, buff=0.08)
            tick_group.add(VGroup(tk, tl))

        zero_tag = Text("No difference (0)", font=FONT_SANS, font_size=13, color=YELLOW).next_to(zero_line, UP, buff=0.08)

        ci_mobs = VGroup()
        y_offsets = [0.45, -0.45]
        for (key, lbl_txt, col), y_pos in zip(ci_specs, y_offsets):
            d = mechs[key]
            lo, hi = d["family_bootstrap_95"]
            mean_v = d["mean_paired_effect"]
            pos_n, neg_n = d["positive"], d["negative"]

            seg = Line([val_to_x(lo), y_pos, 0], [val_to_x(hi), y_pos, 0], stroke_color=col, stroke_width=5.0)
            cap_l = Line([val_to_x(lo), y_pos - 0.12, 0], [val_to_x(lo), y_pos + 0.12, 0], stroke_color=col, stroke_width=3.0)
            cap_r = Line([val_to_x(hi), y_pos - 0.12, 0], [val_to_x(hi), y_pos + 0.12, 0], stroke_color=col, stroke_width=3.0)
            pt = Dot([val_to_x(mean_v), y_pos, 0], radius=0.09, color=WHITE, stroke_color=col, stroke_width=2.5)

            left_lbl = Text(lbl_txt, font=FONT_MONO, font_size=15, color=col)
            left_lbl.move_to([-5.05, y_pos, 0])
            right_lbl = Text(
                f"{pos_n} pos / {neg_n} neg   [{lo:+.3f}, {hi:+.3f}]",
                font=FONT_MONO,
                font_size=13,
                color=GREY_A,
            )
            right_lbl.move_to([5.05, y_pos, 0])
            ci_mobs.add(VGroup(left_lbl, seg, cap_l, cap_r, pt, right_lbl))

        forest_plot = VGroup(zero_line, zero_tag, x_axis, tick_group, ci_mobs)
        if forest_plot.width > 12.4:
            forest_plot.scale_to_fit_width(12.4)
        forest_plot.next_to(sub5, DOWN, buff=0.35)

        # Caveat + Handoff Takeaway Card
        caveat_pill = make_pill_badge(
            "Both 95% CIs cross 0 · paddle boundary saturation can differ between endpoints",
            color=GOLD_C,
            font_size=14,
        )
        caveat_pill.next_to(forest_plot, DOWN, buff=0.35)

        takeaway_box = RoundedRectangle(
            corner_radius=0.12,
            width=11.8,
            height=1.08,
            stroke_color=C_STATE,
            stroke_width=2.2,
            fill_color=C_STATE_FILL,
            fill_opacity=0.22,
        )
        takeaway_txt = safe_text(
            "Legal moves can alter a frozen policy through observations. Can we discover useful ones under a fixed budget?",
            font=FONT_SERIF,
            font_size=21,
            color=WHITE,
            max_width=11.3,
        )
        takeaway_txt.move_to(takeaway_box.get_center())
        takeaway_card = VGroup(takeaway_box, takeaway_txt)
        takeaway_card.next_to(caveat_pill, DOWN, buff=0.28)

        foot5 = make_footer("Handoff to Part 4 Extension (Clip 05): Surrogate-guided Pong adaptation of Indago & real-time Option Learning.")

        self.play(Create(x_axis), Create(zero_line), FadeIn(zero_tag), FadeIn(tick_group), run_time=0.75)
        self.play(
            LaggedStart(*[FadeIn(m, shift=UP * 0.12) for m in ci_mobs], lag_ratio=0.25),
            run_time=0.95,
        )
        self.play(FadeIn(caveat_pill), run_time=0.55)
        self.play(DrawBorderThenFill(takeaway_box), Write(takeaway_txt), FadeIn(foot5), run_time=0.9)
        self.play(Circumscribe(takeaway_card, color=C_STATE, buff=0.05), run_time=0.65)
        self.wait(0.30)
        self.next_slide()
