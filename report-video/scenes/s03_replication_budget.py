"""Clip 03: Primary 2.5M Replication & Matched 5M Budget Extension (Real CSV Data).

Built strictly following `adithya-s-k/manim_skill`, Codex audit M1, and grid-based layout:
- Reads real archived values directly from:
    docs/evidence/issue-28/learning_curve_per_seed.csv
    docs/evidence/issue-41/training_budget_comparison.csv
- NEVER splices mixed-hardware issue-28 seed-1 onto issue-41 4070 5M endpoints.
- ZERO hardcoded wide-span coordinates: uses VGroup.arrange_in_grid(), VGroup.arrange(),
  .next_to(), .to_edge(), and .move_to(ORIGIN).
- 4 click-to-advance `manim-slides` stops (Global Pages 19-22) with B1-B2 English notes.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from manim import (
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
    Axes,
    Circumscribe,
    Create,
    DashedLine,
    DashedVMobject,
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
    ReplacementTransform,
    RoundedRectangle,
    SurroundingRectangle,
    Text,
    VMobject,
    VGroup,
    Write,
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
    TEXT_MAIN,
    make_label,
    make_math,
    make_serif,
    make_title,
    make_underline,
    setup_3b1b_scene,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CSV_ISSUE28 = REPO_ROOT / "docs" / "evidence" / "issue-28" / "learning_curve_per_seed.csv"
CSV_ISSUE41 = REPO_ROOT / "docs" / "evidence" / "issue-41" / "training_budget_comparison.csv"

RANDOM_SCORE = -20.7
HUMAN_SCORE = 9.3
PAPER_DQN_SCORE = 18.9
PAPER_DQN_SD = 1.3


def load_issue28_curves() -> dict[int, list[tuple[float, float]]]:
    """Load real 2.5M per-seed trajectories: (decisions_in_millions, mean_score)."""
    by_seed: dict[int, list[tuple[float, float]]] = defaultdict(list)
    with CSV_ISSUE28.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            seed = int(row["seed"])
            # Project contract: 4 nominal raw frames per agent decision (10M frames = 2.5M decisions)
            decisions_m = float(row["frame"]) / 4_000_000.0
            mean_val = float(row["mean"])
            by_seed[seed].append((decisions_m, mean_val))
    for s in by_seed:
        by_seed[s].sort(key=lambda p: p[0])
    return dict(by_seed)


def load_issue41_pairs() -> list[dict[str, float | int]]:
    """Load real 4070 Ti SUPER matched 2.5M -> 5.0M trajectories."""
    rows: list[dict[str, float | int]] = []
    with CSV_ISSUE41.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(
                {
                    "seed": int(row["seed"]),
                    "first": float(row["first_mean"]),
                    "second": float(row["second_mean"]),
                    "diff": float(row["paired_difference"]),
                }
            )
    rows.sort(key=lambda r: int(r["seed"]))
    return rows


def make_stat_card(
    heading: str,
    big_value: str,
    footnote: str,
    accent: str,
    fill_color: str,
    width: float = 3.55,
    height: float = 1.28,
) -> VGroup:
    box = RoundedRectangle(
        corner_radius=0.11,
        width=width,
        height=height,
        stroke_color=accent,
        stroke_width=2.1,
        fill_color=fill_color,
        fill_opacity=0.22,
    )
    h_mob = make_label(heading, font_size=14, color=GREY_B)
    v_mob = Text(big_value, font=FONT_MONO, font_size=24, color=accent)
    f_mob = make_label(footnote, font_size=13, color=GREY_A)
    body = VGroup(h_mob, v_mob, f_mob).arrange(DOWN, buff=0.08)
    body.move_to(box.get_center())
    return VGroup(box, body)


def make_metric_banner(text: str, anchor: VMobject) -> Text:
    mob = make_label(text, font_size=15, color=GREY_B)
    mob.next_to(anchor, DOWN, buff=0.11)
    return mob


def make_source_footer(text: str) -> Text:
    mob = make_label(text, font_size=13, color=GREY_C)
    mob.to_edge(DOWN, buff=0.22)
    return mob


class ReplicationBudgetCurves(Slide, MovingCameraScene):
    def construct(self) -> None:
        setup_3b1b_scene(self)

        curves_28 = load_issue28_curves()
        pairs_41 = load_issue41_pairs()

        finals_28 = np.array([curves_28[s][-1][1] for s in sorted(curves_28)], dtype=float)
        mean_28 = float(finals_28.mean())
        sd_28 = float(finals_28.std(ddof=1))
        hns_28 = 100.0 * (mean_28 - RANDOM_SCORE) / (HUMAN_SCORE - RANDOM_SCORE)

        firsts_41 = np.array([float(r["first"]) for r in pairs_41], dtype=float)
        seconds_41 = np.array([float(r["second"]) for r in pairs_41], dtype=float)
        diffs_41 = np.array([float(r["diff"]) for r in pairs_41], dtype=float)
        m_first_41, sd_first_41 = float(firsts_41.mean()), float(firsts_41.std(ddof=1))
        m_sec_41, sd_sec_41 = float(seconds_41.mean()), float(seconds_41.std(ddof=1))
        m_diff_41, sd_diff_41 = float(diffs_41.mean()), float(diffs_41.std(ddof=1))

        # =====================================================================
        # SLIDE 1 (Page 19): VISUAL-FIRST HNS RULER & PUBLISHED BASELINES
        # =====================================================================
        title = make_title("Benchmark Scale: Human-Normalized Score", font_size=34, color=TEXT_MAIN)
        title.to_edge(UP, buff=0.28)
        underline = make_underline(title, color=YELLOW, buff=0.07)
        metric_tag = make_metric_banner("Metric: Single-player Pong raw score (30-game eval)", underline)

        # Left column: Vertical Pong score ruler (-21 to +21)
        ruler_h = 4.2
        bar_bg = RoundedRectangle(
            corner_radius=0.08,
            width=0.42,
            height=ruler_h,
            stroke_color=GREY_B,
            stroke_width=2.0,
            fill_color=COURT_BG,
            fill_opacity=0.90,
        )

        def score_y(val: float) -> float:
            frac = (val - (-21.0)) / 42.0
            return bar_bg.get_bottom()[1] + frac * ruler_h

        # Colored reference ticks & labels attached strictly relative to bar_bg
        ref_specs = [
            (RANDOM_SCORE, "Random  −20.7", "0% HNS", GREY_B),
            (HUMAN_SCORE, "Human  +9.3", "100% HNS", YELLOW),
            (PAPER_DQN_SCORE, "Paper DQN  +18.9 ± 1.3", "132% HNS", PURPLE_B),
        ]
        ref_mobs = VGroup()
        human_fill = RoundedRectangle(
            corner_radius=0.05,
            width=0.32,
            height=score_y(HUMAN_SCORE) - score_y(RANDOM_SCORE),
            stroke_width=0,
            fill_color=C_AGENT,
            fill_opacity=0.35,
        )
        human_fill.move_to([bar_bg.get_center()[0], (score_y(HUMAN_SCORE) + score_y(RANDOM_SCORE)) / 2, 0])

        for score_val, left_txt, right_txt, col in ref_specs:
            y = score_y(score_val)
            tick = Line(
                [bar_bg.get_left()[0] - 0.14, y, 0],
                [bar_bg.get_right()[0] + 0.14, y, 0],
                stroke_color=col,
                stroke_width=3.0,
            )
            l_mob = Text(left_txt, font=FONT_MONO, font_size=16, color=col)
            l_mob.next_to(tick, LEFT, buff=0.18)
            r_mob = Text(right_txt, font=FONT_MONO, font_size=16, color=col)
            r_mob.next_to(tick, RIGHT, buff=0.18)
            ref_mobs.add(VGroup(tick, l_mob, r_mob))

        top_cap = Text("+21", font=FONT_MONO, font_size=13, color=GREY_C).next_to(bar_bg, UP, buff=0.10)
        bot_cap = Text("−21", font=FONT_MONO, font_size=13, color=GREY_C).next_to(bar_bg, DOWN, buff=0.10)
        ruler_col = VGroup(bar_bg, human_fill, top_cap, bot_cap, ref_mobs)

        # Right column: Formula & interpretation card (Visual First, Symbol Second!)
        hns_head = make_serif("Human-Normalized Score (HNS)", font_size=24, color=YELLOW)
        hns_eq = make_math(
            "HNS  =  100 × (<i>score</i> − <i>random</i>) / (<i>human</i> − <i>random</i>)",
            font_size=20,
            color=TEXT_MAIN,
        )
        hns_b1 = make_label("•  0% = Random policy (−20.7)", font_size=16, color=GREY_A)
        hns_b2 = make_label("•  100% = Published human tester (+9.3)", font_size=16, color=YELLOW)
        hns_b3 = make_label("•  Normalized score (not match win rate)", font_size=16, color=GREY_B)
        hns_b4 = make_label("•  Paper 18.9 ± 1.3: SD across eval games", font_size=15, color=PURPLE_B)
        hns_inner = VGroup(hns_head, hns_eq, hns_b1, hns_b2, hns_b3, hns_b4).arrange(
            DOWN, buff=0.18, aligned_edge=LEFT
        )
        hns_box = SurroundingRectangle(
            hns_inner,
            color=GREY_D,
            buff=0.30,
            stroke_width=1.8,
            fill_color=COURT_BG,
            fill_opacity=0.65,
            corner_radius=0.14,
        )
        formula_col = VGroup(hns_box, hns_inner)

        slide1_grid = VGroup(ruler_col, formula_col).arrange_in_grid(rows=1, cols=2, buff=0.70)
        if slide1_grid.width > 12.8:
            slide1_grid.scale_to_fit_width(12.8)
        slide1_grid.move_to(DOWN * 0.22)

        foot1 = make_source_footer("Baselines: Mnih et al., Nature 2015, Extended Data Table 2 (Pong, 50M frames)")

        self.play(Write(title, run_time=0.80), Create(underline, run_time=0.65), FadeIn(metric_tag), FadeIn(foot1))
        self.play(
            DrawBorderThenFill(bar_bg),
            FadeIn(top_cap),
            FadeIn(bot_cap),
            run_time=0.65,
        )
        self.play(
            LaggedStart(*[FadeIn(rm, shift=RIGHT * 0.12) for rm in ref_mobs], lag_ratio=0.22, run_time=1.05),
            FadeIn(human_fill, run_time=0.75),
        )
        self.play(
            DrawBorderThenFill(hns_box),
            FadeIn(hns_inner, shift=UP * 0.10),
            run_time=0.85,
        )
        self.play(Circumscribe(ref_mobs[1], color=YELLOW, buff=0.06, run_time=0.80))
        self.wait(0.20)

        # =====================================================================
        # SLIDE 2 (Page 20): PRIMARY ARCHIVE — 2.5M DECISIONS (issue-28 CSV)
        # =====================================================================
        self.next_slide(
            notes=(
                "[Page 20 — Primary Archive: 2.5M Decisions (issue-28)]\n"
                "Now look at our primary 2.5M-decision archive across three seeds. "
                "All three seeds learn above random, but stay below the 9.3 human line. "
                "The mean across seeds is minus 6.72 with sample SD 13.17—46.6 percent HNS. "
                "Note that seed 1 ran on a 3080 Laptop and seeds 2 and 3 on a 4070 Ti SUPER. "
                "So at 2.5M decisions, the above-human claim is not supported."
            ),
        )

        t_25m = make_title("Primary Archive: 2.5M Decisions (3 Seeds)", font_size=34, color=TEXT_MAIN)
        t_25m.to_edge(UP, buff=0.28)
        u_25m = make_underline(t_25m, color=C_AGENT, buff=0.07)

        ax1 = Axes(
            x_range=[0.0, 2.6, 0.5],
            y_range=[-22.0, 22.0, 10.0],
            x_length=7.4,
            y_length=4.5,
            tips=False,
            axis_config={"color": GREY_B, "stroke_width": 1.8, "include_numbers": False},
        )
        # Crisp manual ticks in Consolas
        x_ticks_1 = VGroup()
        for xv in (0.5, 1.0, 1.5, 2.0, 2.5):
            lbl = Text(f"{xv:.1f}M", font=FONT_MONO, font_size=13, color=GREY_B)
            lbl.next_to(ax1.c2p(xv, -22.0), DOWN, buff=0.12)
            x_ticks_1.add(lbl)
        y_ticks_1 = VGroup()
        for yv in (-20, -10, 0, 10, 20):
            lbl = Text(f"{yv:+d}" if yv != 0 else "0", font=FONT_MONO, font_size=13, color=GREY_B)
            lbl.next_to(ax1.c2p(0.0, float(yv)), LEFT, buff=0.12)
            y_ticks_1.add(lbl)
        x_ax_lbl_1 = make_label("Agent decisions (2.5M = 10M nominal frames)", font_size=14, color=GREY_A)
        x_ax_lbl_1.next_to(x_ticks_1, DOWN, buff=0.14)
        y_ax_lbl_1 = make_label("Eval score", font_size=14, color=GREY_A).rotate(np.pi / 2)
        y_ax_lbl_1.next_to(y_ticks_1, LEFT, buff=0.14)

        # Reference lines on ax1
        ref_human_1 = DashedLine(ax1.c2p(0, HUMAN_SCORE), ax1.c2p(2.55, HUMAN_SCORE), color=YELLOW, stroke_width=2.0)
        ref_human_lbl_1 = Text("Human 9.3", font=FONT_MONO, font_size=13, color=YELLOW).next_to(
            ax1.c2p(2.05, HUMAN_SCORE), UP, buff=0.06
        )

        ref_paper_1 = DashedLine(ax1.c2p(0, PAPER_DQN_SCORE), ax1.c2p(2.55, PAPER_DQN_SCORE), color=PURPLE_B, stroke_width=1.8)
        ref_paper_lbl_1 = Text("Paper 18.9", font=FONT_MONO, font_size=13, color=PURPLE_B).next_to(
            ax1.c2p(2.05, PAPER_DQN_SCORE), UP, buff=0.05
        )

        ref_rand_1 = DashedLine(ax1.c2p(0, RANDOM_SCORE), ax1.c2p(2.55, RANDOM_SCORE), color=GREY_C, stroke_width=1.5)

        # Build real CSV curves with distinct color + line style (accessibility per Codex m2!)
        seed_styles = {
            1: (C_AGENT, "Seed 1 (3080 Laptop): +8.47", "solid"),
            2: (C_STATE, "Seed 2 (4070): −13.77", "dashed"),
            3: (C_NEG, "Seed 3 (4070): −14.87", "solid"),
        }
        curve_mobs = VGroup()
        end_dots = VGroup()
        end_tags = VGroup()
        for seed in (1, 2, 3):
            col, _, style = seed_styles[seed]
            pts = [ax1.c2p(x, y) for x, y in curves_28[seed]]
            path = VMobject(stroke_color=col, stroke_width=3.0)
            path.set_points_as_corners(pts)
            if style == "dashed":
                path = DashedVMobject(path, num_dashes=26, dashed_ratio=0.68)
                path.set_stroke(color=col, width=3.0)
            curve_mobs.add(path)
            dot = Dot(pts[-1], radius=0.075, color=col)
            end_dots.add(dot)
            val = curves_28[seed][-1][1]
            tag = Text(f"S{seed}: {val:+.1f}", font=FONT_MONO, font_size=13, color=col)
            if seed == 2:
                tag.next_to(dot, UP + RIGHT, buff=0.08)
            elif seed == 3:
                tag.next_to(dot, DOWN + RIGHT, buff=0.08)
            else:
                tag.next_to(dot, RIGHT, buff=0.10)
            end_tags.add(tag)

        # Compact legend top-left inside plot
        leg_rows = VGroup()
        for seed in (1, 2, 3):
            col, label_str, style = seed_styles[seed]
            swatch = Line(ORIGIN, RIGHT * 0.32, stroke_color=col, stroke_width=3.0)
            if style == "dashed":
                swatch = DashedLine(ORIGIN, RIGHT * 0.32, stroke_color=col, stroke_width=3.0, dash_length=0.10)
            t = make_label(label_str, font_size=13, color=col)
            leg_rows.add(VGroup(swatch, t).arrange(RIGHT, buff=0.10))
        leg_rows.arrange_in_grid(rows=3, cols=1, buff=0.08, cell_alignment=LEFT)
        leg_rows.move_to(ax1.c2p(0.95, 13.8))

        chart1_group = VGroup(
            ax1, x_ticks_1, y_ticks_1, x_ax_lbl_1, y_ax_lbl_1,
            ref_rand_1, ref_human_1, ref_human_lbl_1, ref_paper_1, ref_paper_lbl_1,
            curve_mobs, end_dots, end_tags, leg_rows,
        )

        # Right summary stats grid (3x1)
        c1_mean = make_stat_card("3-Seed Mean (2.5M)", f"{mean_28:.2f} ± {sd_28:.2f}", "Sample SD across 3 seeds", C_AGENT, C_AGENT_FILL)
        c1_hns = make_stat_card("Aggregate HNS", f"{hns_28:.1f}%", "Above random, below human", YELLOW, GREY_E)
        c1_verdict = make_stat_card("2.5M Operational Verdict", "Below Human", "All 3 seeds < 9.3 reference", C_NEG, RED_E)
        stats1_grid = VGroup(c1_mean, c1_hns, c1_verdict).arrange_in_grid(rows=3, cols=1, buff=0.26)

        slide2_grid = VGroup(chart1_group, stats1_grid).arrange_in_grid(rows=1, cols=2, buff=0.52)
        if slide2_grid.width > 13.0:
            slide2_grid.scale_to_fit_width(13.0)
        slide2_grid.move_to(DOWN * 0.24)

        foot2 = make_source_footer("Source: docs/evidence/issue-28/learning_curve_per_seed.csv · Mixed GPUs (3080 Laptop S1; 4070 Ti SUPER S2–S3)")

        self.play(
            FadeOut(slide1_grid, shift=LEFT * 0.35),
            ReplacementTransform(title, t_25m),
            ReplacementTransform(underline, u_25m),
            ReplacementTransform(foot1, foot2),
            run_time=0.75,
        )
        title, underline, foot1 = t_25m, u_25m, foot2

        self.play(
            Create(ax1),
            FadeIn(x_ticks_1),
            FadeIn(y_ticks_1),
            FadeIn(x_ax_lbl_1),
            FadeIn(y_ax_lbl_1),
            Create(ref_rand_1),
            Create(ref_human_1),
            FadeIn(ref_human_lbl_1),
            Create(ref_paper_1),
            FadeIn(ref_paper_lbl_1),
            run_time=0.80,
        )
        self.play(
            LaggedStart(*[Create(c) for c in curve_mobs], lag_ratio=0.22, run_time=1.40),
            FadeIn(leg_rows, shift=DOWN * 0.08),
        )
        self.play(
            FadeIn(end_dots),
            FadeIn(end_tags),
            LaggedStart(*[FadeIn(card, shift=LEFT * 0.15) for card in stats1_grid], lag_ratio=0.16, run_time=0.85),
        )
        self.play(Circumscribe(c1_verdict[0], color=C_NEG, buff=0.05, run_time=0.75))
        self.wait(0.20)

        # =====================================================================
        # SLIDE 3 (Page 21): MATCHED 2.5M -> 5M EXTENSION (4070 ONLY, issue-41)
        # =====================================================================
        self.next_slide(
            notes=(
                "[Page 21 — Matched Extension: 2.5M to 5M on Identical 4070 Hardware (issue-41)]\n"
                "Was 2.5 million decisions simply too short? To test budget cleanly without mixing GPUs, "
                "we compare paired 2.5M midpoints and 5M endpoints inside three 4070 Ti SUPER runs. "
                "Every single trajectory climbs sharply across the 9.3 human line: "
                "from minus 14.50 up to plus 15.36—a paired gain of plus 29.86 points."
            ),
        )

        t_5m = make_title("Matched Extension: 2.5M -> 5.0M (Same 4070 GPU)", font_size=33, color=TEXT_MAIN)
        t_5m.to_edge(UP, buff=0.28)
        u_5m = make_underline(t_5m, color=C_POS, buff=0.07)

        # Dedicated paired slope axes (NEVER spliced to old 3080 seed 1!)
        ax2 = Axes(
            x_range=[0.0, 1.85, 1.0],
            y_range=[-22.0, 22.0, 10.0],
            x_length=6.4,
            y_length=4.4,
            tips=False,
            axis_config={"color": GREY_B, "stroke_width": 1.8, "include_numbers": False},
            x_axis_config={"include_ticks": False, "stroke_opacity": 0.45},
        )
        x_left, x_right = 0.35, 1.30
        x_lbl_25 = Text("2.5M Midpoint\n(10M nominal)", font=FONT_MONO, font_size=13, color=GREY_A).next_to(
            ax2.c2p(x_left, -22.0), DOWN, buff=0.14
        )
        x_lbl_50 = Text("5.0M Final\n(20M nominal)", font=FONT_MONO, font_size=13, color=C_POS).next_to(
            ax2.c2p(x_right, -22.0), DOWN, buff=0.14
        )
        y_ticks_2 = VGroup()
        for yv in (-20, -10, 0, 10, 20):
            lbl = Text(f"{yv:+d}" if yv != 0 else "0", font=FONT_MONO, font_size=13, color=GREY_B)
            lbl.next_to(ax2.c2p(0.0, float(yv)), LEFT, buff=0.12)
            y_ticks_2.add(lbl)
        y_ax_lbl_2 = make_label("Eval score", font_size=14, color=GREY_A).rotate(np.pi / 2)
        y_ax_lbl_2.next_to(y_ticks_2, LEFT, buff=0.14)

        vguide_l = DashedLine(ax2.c2p(x_left, -22), ax2.c2p(x_left, 22), color=GREY_D, stroke_width=1.4)
        vguide_r = DashedLine(ax2.c2p(x_right, -22), ax2.c2p(x_right, 22), color=GREY_D, stroke_width=1.4)

        # End horizontal reference lines at x_right + 0.04 so they never cut through right-side labels
        ref_human_2 = DashedLine(ax2.c2p(0.0, HUMAN_SCORE), ax2.c2p(x_right + 0.04, HUMAN_SCORE), color=YELLOW, stroke_width=2.2)
        ref_human_lbl_2 = Text("Human 9.3", font=FONT_MONO, font_size=13, color=YELLOW).next_to(
            ax2.c2p(x_left + 0.30, HUMAN_SCORE), UP, buff=0.06
        )
        ref_paper_2 = DashedLine(ax2.c2p(0.0, PAPER_DQN_SCORE), ax2.c2p(x_right + 0.04, PAPER_DQN_SCORE), color=PURPLE_B, stroke_width=1.8)
        ref_paper_lbl_2 = Text("Paper 18.9", font=FONT_MONO, font_size=13, color=PURPLE_B).next_to(
            ax2.c2p(x_left + 0.30, PAPER_DQN_SCORE), UP, buff=0.05
        )

        pair_colors = {1: C_AGENT, 2: C_STATE, 3: GOLD_C}
        start_dots_2 = VGroup()
        end_dots_2 = VGroup()
        slope_arrows = VGroup()
        pair_tags = VGroup()

        for row in pairs_41:
            s = int(row["seed"])
            y1 = float(row["first"])
            y2 = float(row["second"])
            df = float(row["diff"])
            col = pair_colors[s]
            p1 = ax2.c2p(x_left, y1)
            p2 = ax2.c2p(x_right, y2)
            d1 = Dot(p1, radius=0.085, color=col)
            d2 = Dot(p2, radius=0.095, color=col)
            ar = Arrow(p1, p2, buff=0.10, color=col, stroke_width=3.2, tip_length=0.20)
            start_dots_2.add(d1)
            end_dots_2.add(d2)
            slope_arrows.add(ar)

            # Non-overlapping endpoint labels cleanly to the right of x_right
            tag_r = Text(f"S{s}: {y2:+.1f} (+{df:.1f})", font=FONT_MONO, font_size=13, color=col)
            if s == 2:
                tag_r.next_to(d2, UP + RIGHT, buff=0.08)
            elif s == 1:
                tag_r.next_to(d2, DOWN + RIGHT, buff=0.08)
            else:
                tag_r.next_to(d2, RIGHT, buff=0.12).shift(UP * 0.04)
            pair_tags.add(tag_r)

        # Place midpoint callout in the completely open lower-right area below the ascending arrows
        mid_tag = Text("All 3 midpoints:\n−13.8 to −14.9", font=FONT_MONO, font_size=13, color=GREY_A)
        mid_tag.next_to(start_dots_2, RIGHT, buff=0.26).shift(DOWN * 0.20)

        chart2_group = VGroup(
            ax2, x_lbl_25, x_lbl_50, y_ticks_2, y_ax_lbl_2,
            vguide_l, vguide_r, ref_human_2, ref_human_lbl_2, ref_paper_2, ref_paper_lbl_2,
            start_dots_2, slope_arrows, end_dots_2, pair_tags, mid_tag,
        )

        # Right paired stats grid (3x1)
        c2_mid = make_stat_card("Paired 2.5M Midpoint", f"{m_first_41:.2f} ± {sd_first_41:.2f}", "4070 Ti SUPER · 3 runs", GREY_A, GREY_E)
        c2_end = make_stat_card("Matched 5.0M Final", f"{m_sec_41:+.2f} ± {sd_sec_41:.2f}", "All 3 seeds > 9.3 human", C_POS, GREEN_E)
        c2_gain = make_stat_card("Paired Within-Run Gain", f"{m_diff_41:+.2f} ± {sd_diff_41:.2f}", "Sample SD across 3 runs", YELLOW, GREY_E)
        stats2_grid = VGroup(c2_mid, c2_end, c2_gain).arrange_in_grid(rows=3, cols=1, buff=0.26)

        slide3_grid = VGroup(chart2_group, stats2_grid).arrange_in_grid(rows=1, cols=2, buff=0.52)
        if slide3_grid.width > 13.0:
            slide3_grid.scale_to_fit_width(13.0)
        slide3_grid.move_to(DOWN * 0.24)

        foot3 = make_source_footer("Source: docs/evidence/issue-41/training_budget_comparison.csv · Same 4070 GPU, 200k buffer & schedule")

        self.play(
            FadeOut(slide2_grid, shift=LEFT * 0.35),
            ReplacementTransform(title, t_5m),
            ReplacementTransform(underline, u_5m),
            ReplacementTransform(foot1, foot3),
            run_time=0.75,
        )
        title, underline, foot1 = t_5m, u_5m, foot3

        self.play(
            Create(ax2),
            FadeIn(x_lbl_25),
            FadeIn(x_lbl_50),
            FadeIn(y_ticks_2),
            FadeIn(y_ax_lbl_2),
            Create(vguide_l),
            Create(vguide_r),
            Create(ref_human_2),
            FadeIn(ref_human_lbl_2),
            Create(ref_paper_2),
            FadeIn(ref_paper_lbl_2),
            run_time=0.75,
        )
        self.play(
            LaggedStart(*[GrowFromCenter(d) for d in start_dots_2], lag_ratio=0.14),
            FadeIn(mid_tag),
            FadeIn(c2_mid, shift=LEFT * 0.15),
            run_time=0.70,
        )
        # Dramatic paired climb across the 9.3 human threshold!
        self.play(
            LaggedStart(*[Create(ar) for ar in slope_arrows], lag_ratio=0.20, run_time=1.10),
            LaggedStart(*[GrowFromCenter(d) for d in end_dots_2], lag_ratio=0.20, run_time=1.10),
        )
        self.play(
            *[Flash(d.get_center(), color=C_POS, line_length=0.14, flash_radius=0.09) for d in end_dots_2],
            FadeIn(pair_tags),
            FadeIn(c2_end, shift=LEFT * 0.15),
            FadeIn(c2_gain, shift=LEFT * 0.15),
            run_time=0.80,
        )
        self.play(Circumscribe(c2_gain[0], color=YELLOW, buff=0.05, run_time=0.80))
        self.wait(0.20)

        # =====================================================================
        # SLIDE 4 (Page 22): CAREFUL VERDICT & SCOPE BOUNDARY (1x3 GRID)
        # =====================================================================
        self.next_slide(
            notes=(
                "[Page 22 — Careful Verdict & Comparison]\n"
                "Here is the exact takeaway across all three settings. "
                "At 2.5M decisions, we fall below the published human score. "
                "Extending to 5M on the same 4070 hardware pushes all three trajectories above 9.3, "
                "though our mean of 15.36 remains below paper DQN's 18.9. "
                "Longer training helped under our fixed schedule—next, what did we learn about engineering and reproducibility?"
            ),
        )

        t_verdict = make_title("Does Pong DQN Exceed the Published Human Score?", font_size=33, color=TEXT_MAIN)
        t_verdict.to_edge(UP, buff=0.28)
        u_verdict = make_underline(t_verdict, color=C_AGENT, buff=0.07)

        def make_summary_col(
            badge: str,
            score_big: str,
            sd_note: str,
            bullets: list[str],
            accent: str,
            fill_col: str,
        ) -> VGroup:
            h = make_serif(badge, font_size=22, color=accent)
            s = Text(score_big, font=FONT_MONO, font_size=28, color=TEXT_MAIN)
            sd_m = make_label(sd_note, font_size=14, color=GREY_B)
            b_group = VGroup(*[make_label(b, font_size=15, color=GREY_A) for b in bullets]).arrange(
                DOWN, buff=0.12, aligned_edge=LEFT
            )
            inner = VGroup(h, s, sd_m, b_group).arrange(DOWN, buff=0.18)
            box = RoundedRectangle(
                corner_radius=0.14,
                width=3.85,
                height=3.65,
                stroke_color=accent,
                stroke_width=2.2,
                fill_color=fill_col,
                fill_opacity=0.20,
            )
            inner.move_to(box.get_center())
            return VGroup(box, inner)

        col_25 = make_summary_col(
            "Primary 2.5M (issue-28)",
            f"{mean_28:.2f} ± {sd_28:.2f}",
            "SD across 3 seed means",
            ["• HNS: 46.6% (> random)", "• All 3 seeds < 9.3 human", "• Mixed GPUs (3080 + 4070)"],
            C_NEG,
            RED_E,
        )
        col_50 = make_summary_col(
            "Matched 5.0M (issue-41)",
            f"+{m_sec_41:.2f} ± {sd_sec_41:.2f}",
            "SD across 3 matched runs",
            ["• Paired gain: +29.86 ± 4.32", "• All 3 seeds > 9.3 human", "• Fixed 4070, 200k buffer"],
            C_POS,
            GREEN_E,
        )
        col_paper = make_summary_col(
            "Nature Paper (2015)",
            f"+{PAPER_DQN_SCORE:.1f} ± {PAPER_DQN_SD:.1f}",
            "SD across eval games",
            ["• 50M frames, 1M replay", "• Still above our 5M mean", "• Separate DQN per game (49)"],
            PURPLE_B,
            PURPLE_E,
        )

        verdict_grid = VGroup(col_25, col_50, col_paper).arrange_in_grid(rows=1, cols=3, buff=0.42)
        if verdict_grid.width > 12.8:
            verdict_grid.scale_to_fit_width(12.8)
        verdict_grid.move_to(DOWN * 0.08)

        takeaway_line = VGroup(
            make_serif("Longer training helped under our fixed schedule.", font_size=23, color=TEXT_MAIN),
            make_serif("->", font_size=24, color=GREY_B),
            make_serif("Engineering & Reproducibility", font_size=23, color=YELLOW),
        ).arrange(RIGHT, buff=0.20)
        takeaway_line.to_edge(DOWN, buff=0.62)

        foot4 = make_source_footer("Sources: docs/evidence/issue-28 & issue-41 · Nature 2015 Extended Data Table 2")

        self.play(
            FadeOut(slide3_grid, shift=LEFT * 0.35),
            ReplacementTransform(title, t_verdict),
            ReplacementTransform(underline, u_verdict),
            ReplacementTransform(foot1, foot4),
            run_time=0.75,
        )
        self.play(
            LaggedStart(
                *[FadeIn(col, shift=UP * 0.18) for col in verdict_grid],
                lag_ratio=0.16,
                run_time=0.95,
            )
        )
        self.play(FadeIn(takeaway_line, shift=UP * 0.12), run_time=0.70)
        self.play(Circumscribe(col_50[0], color=C_POS, buff=0.05, run_time=0.80))
        self.wait(0.25)
