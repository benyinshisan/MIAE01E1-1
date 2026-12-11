"""Clip 05 (A5 · Global Pages 30-34): Indago Pong Adaptation & Real-Time Option Learning.

5-slide manim-slides deck strictly following:
- HANDOFF.md Step 2 & Section 3 redlines (Pong adaptation of Indago, legacy Issue #25
  zero-negative-score negative result without claiming surrogate cannot fit, Visual-First
  Surrogate explanation on Slide 2 with zero fabricated wall-clock timings, 7 real-time
  pixel geometry features + family split + 31 legal macros, offline rollback confirmation
  reading real Issue #57 search.csv counts, and real-time OptionSelector 7->64->64->32
  with zero rollback at full-match deployment).
- 3brown1blue skill rules (ML-1 live pipeline flow, concrete values, Visual-First pedagogy,
  arrange / arrange_in_grid layout, zero LaTeX, top-right clear for global page numbers).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from manim import (
    BLUE_C,
    BLUE_D,
    BLUE_E,
    DOWN,
    GOLD_C,
    GREEN_C,
    GREEN_D,
    GREEN_E,
    GREY_A,
    GREY_B,
    GREY_C,
    GREY_D,
    GREY_E,
    LEFT,
    ORANGE,
    PURPLE_C,
    RED_C,
    RED_D,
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
    GrowArrow,
    Indicate,
    LaggedStart,
    Line,
    MovingCameraScene,
    Rectangle,
    RoundedRectangle,
    ShowPassingFlash,
    Text,
    Transform,
    VGroup,
    Write,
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
    make_3b1b_node,
    make_header_group,
    make_label,
    make_pill_badge,
    make_serif,
    safe_text,
    setup_3b1b_scene,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ISSUE25_JSON = REPO_ROOT / "docs" / "evidence" / "issue-25" / "single-player-v1" / "summary.json"
SEARCH_CSV = REPO_ROOT / "docs" / "evidence" / "issue-57" / "formal" / "analysis" / "search.csv"


def load_issue25_summary() -> dict:
    return json.loads(ISSUE25_JSON.read_text(encoding="utf-8"))


def load_formal_search_totals() -> dict[int, dict[str, tuple[int, int]]]:
    """Aggregate beneficial (improved) and harmful (degraded) counts per target & method."""
    totals: dict[int, dict[str, list[int]]] = {}
    with SEARCH_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            t = int(row["target"])
            m = row["method"]
            totals.setdefault(t, {}).setdefault(m, [0, 0])
            totals[t][m][0] += int(row["improved"])
            totals[t][m][1] += int(row["degraded"])
    return {
        t: {m: (vals[0], vals[1]) for m, vals in methods.items()}
        for t, methods in totals.items()
    }


def make_footer(text: str) -> Text:
    mob = safe_text(text, font=FONT_SANS, font_size=13, color=GREY_C, max_width=12.4)
    mob.to_edge(DOWN, buff=0.20)
    return mob


def make_panel_box(
    title: str,
    accent: str,
    fill_color: str,
    width: float,
    height: float,
    subtitle: str = "",
) -> tuple[RoundedRectangle, VGroup]:
    box = RoundedRectangle(
        corner_radius=0.12,
        width=width,
        height=height,
        stroke_color=accent,
        stroke_width=2.2,
        fill_color=fill_color,
        fill_opacity=0.20,
    )
    t_mob = safe_text(title, font=FONT_SERIF, font_size=21, color=accent, max_width=width - 0.32)
    if subtitle:
        s_mob = safe_text(subtitle, font=FONT_SANS, font_size=13, color=GREY_B, max_width=width - 0.32)
        hdr = VGroup(t_mob, s_mob).arrange(DOWN, buff=0.05)
    else:
        hdr = VGroup(t_mob)
    hdr.next_to(box.get_top(), DOWN, buff=0.18)
    return box, hdr


def make_compact_tile(
    label: str,
    value: str,
    sub: str,
    accent: str,
    fill_color: str,
    width: float = 3.55,
    height: float = 0.96,
) -> VGroup:
    box = RoundedRectangle(
        corner_radius=0.10,
        width=width,
        height=height,
        stroke_color=accent,
        stroke_width=2.0,
        fill_color=fill_color,
        fill_opacity=0.24,
    )
    l_mob = safe_text(label, font=FONT_SANS, font_size=13, color=GREY_B, max_width=width - 0.24)
    v_mob = safe_text(value, font=FONT_MONO, font_size=18, color=accent, max_width=width - 0.24)
    s_mob = safe_text(sub, font=FONT_SANS, font_size=12, color=GREY_A, max_width=width - 0.24)
    body = VGroup(l_mob, v_mob, s_mob).arrange(DOWN, buff=0.04)
    body.move_to(box.get_center())
    return VGroup(box, body)


class IndagoOptionSearch(Slide, MovingCameraScene):
    def construct(self) -> None:
        setup_3b1b_scene(self)

        i25 = load_issue25_summary()
        search_totals = load_formal_search_totals()

        dev_games = i25["development_games"]
        dev_fail = i25["development_failures"]
        hold_rand = i25["holdout_failures"]["random"]
        hold_samp = i25["holdout_failures"]["sampling"]
        i25_frames = i25["physical_frames"]

        # =====================================================================
        # SLIDE 1 (Page 30): LEGACY SINGLE-PLAYER NEGATIVE RESULT -> TWO-PLAYER
        # =====================================================================
        t1, u1, sub1 = make_header_group(
            "From Legacy Single-Player (0 Failures) to Two-Player Pong",
            subtitle_text="Scope: Pong adaptation of Indago (separate from original Parking replication)",
            title_size=30,
            underline_color=C_STATE,
        )

        left_box, left_hdr = make_panel_box(
            "Legacy Single-Player (Issue #25)",
            GOLD_C,
            "#2F2A1A",
            width=5.45,
            height=3.75,
            subtitle="Laptop 2.5M seed-1 (ε = 0) · 200-opening holdout pool",
        )
        right_box, right_hdr = make_panel_box(
            "Two-Player Pong Adaptation (Issue #57)",
            C_STATE,
            C_STATE_FILL,
            width=5.45,
            height=3.75,
            subtitle="Frozen 5M DQN vs. Legal Student · mixed Win/Loss points",
        )

        # Left content rows
        l_rows = VGroup(
            make_compact_tile(
                f"{dev_games} Development Openings",
                f"{dev_fail} Negative Scores (+2 to +21)",
                "one-class labels -> failure ranking untested",
                GOLD_C,
                "#2F2A1A",
                width=4.95,
                height=0.84,
            ),
            make_compact_tile(
                "Pre-Selected Holdout (from 200-pool)",
                f"Random 64: {hold_rand} neg  |  Surrogate 64: {hold_samp} neg",
                f"{i25_frames:,} real frames · archived as negative result",
                GREY_A,
                GREY_E,
                width=4.95,
                height=0.84,
            ),
            make_pill_badge(
                "Archived intact — not replaced by 2P labels",
                color=GOLD_C,
                font_size=12,
                fill_color="#2F2A1A",
                fill_opacity=0.28,
            ),
        ).arrange(DOWN, buff=0.18)

        # Right content rows
        r_rows = VGroup(
            make_compact_tile(
                "Two-Player Rally Outcomes",
                "Mixed Win / Loss Next-Point Labels",
                "enables paired improvement & ranking tests",
                C_POS,
                GREEN_E,
                width=4.95,
                height=0.84,
            ),
            make_compact_tile(
                "Core Budget Question",
                "Screen 31 Legal Macros First?",
                "guide scarce real-emulator rollouts before training",
                C_AGENT,
                C_AGENT_FILL,
                width=4.95,
                height=0.84,
            ),
            make_pill_badge(
                "Same frozen 5M DQN · legal 6-action moves only",
                color=C_STATE,
                font_size=12,
                fill_color=C_STATE_FILL,
                fill_opacity=0.28,
            ),
        ).arrange(DOWN, buff=0.18)

        left_panel = VGroup(left_box, left_hdr)
        right_panel = VGroup(right_box, right_hdr)
        panels_row = VGroup(left_panel, right_panel).arrange(RIGHT, buff=1.15)
        panels_row.next_to(sub1, DOWN, buff=0.38)

        l_rows.next_to(left_hdr, DOWN, buff=0.22).set_x(left_box.get_x())
        r_rows.next_to(right_hdr, DOWN, buff=0.22).set_x(right_box.get_x())

        pivot_arrow = Arrow(
            left_box.get_right(),
            right_box.get_left(),
            buff=0.10,
            color=YELLOW,
            stroke_width=3.2,
            tip_length=0.20,
        )
        pivot_lbl = make_label("pivot", font_size=14, color=YELLOW).next_to(pivot_arrow, UP, buff=0.08)

        foot1 = make_footer("Issue #25 (single-player) and Issue #57 (two-player Pong adaptation) are tracked on separate budget lines.")

        self.play(Write(t1), Create(u1), FadeIn(sub1), run_time=0.8)
        self.play(
            DrawBorderThenFill(left_box),
            FadeIn(left_hdr),
            LaggedStart(*[FadeIn(r, shift=UP * 0.12) for r in l_rows], lag_ratio=0.18),
            run_time=1.1,
        )
        self.play(GrowArrow(pivot_arrow), FadeIn(pivot_lbl), run_time=0.55)
        self.play(
            DrawBorderThenFill(right_box),
            FadeIn(right_hdr),
            LaggedStart(*[FadeIn(r, shift=UP * 0.12) for r in r_rows], lag_ratio=0.18),
            FadeIn(foot1),
            run_time=1.1,
        )
        self.wait(0.25)
        self.next_slide()

        s1_all = VGroup(t1, u1, sub1, left_panel, right_panel, l_rows, r_rows, pivot_arrow, pivot_lbl, foot1)

        # =====================================================================
        # SLIDE 2 (Page 31): VISUAL-FIRST INTUITION — WHAT IS A SURROGATE?
        # =====================================================================
        t2, u2, sub2 = make_header_group(
            "Visual Intuition: Screen Cheaply Before Simulating",
            subtitle_text="Why we rank candidates with a fast proxy before spending real emulator frames",
            title_size=31,
            underline_color=C_REWARD,
        )

        # Top track: Exhaustive Real Emulator (slow, expensive)
        top_tag = make_pill_badge("Without Proxy", color=C_NEG, font_size=13, fill_color=RED_E, fill_opacity=0.25)
        cands_top = VGroup(*[
            RoundedRectangle(
                corner_radius=0.05, width=0.24, height=0.24,
                stroke_color=GREY_B, stroke_width=1.4, fill_color=GREY_E, fill_opacity=0.85,
            )
            for _ in range(12)
        ]).arrange_in_grid(rows=2, cols=6, buff=0.08)
        cands_top_lbl = make_label("31 candidate macros", font_size=13, color=GREY_A).next_to(cands_top, DOWN, buff=0.10)
        cands_top_grp = VGroup(cands_top, cands_top_lbl)

        emu_slow = make_3b1b_node(
            "Real Atari Emulator",
            "Run full rollout × 31\nhigh real-frame cost",
            stroke_color=C_NEG,
            fill_color=RED_E,
            width=3.20,
            height=1.22,
            title_size=20,
            subtitle_size=13,
        )
        cost_slow = make_compact_tile(
            "Simulator Spend",
            "All 31 Rollouts",
            "slow real-frame budget",
            C_NEG,
            RED_E,
            width=2.75,
            height=1.05,
        )
        top_row = VGroup(cands_top_grp, emu_slow, cost_slow).arrange(RIGHT, buff=0.95)
        top_row.next_to(sub2, DOWN, buff=0.52)
        top_tag.next_to(cands_top_grp, UP, buff=0.12).align_to(cands_top_grp, LEFT)

        arr_t1 = Arrow(cands_top.get_right(), emu_slow.get_left(), buff=0.12, color=C_NEG, stroke_width=2.6, tip_length=0.18)
        arr_t2 = Arrow(emu_slow.get_right(), cost_slow.get_left(), buff=0.12, color=C_NEG, stroke_width=2.6, tip_length=0.18)

        # Bottom track: Visual-First Fast Proxy -> reveals name "Surrogate Model"
        bot_tag = make_pill_badge("With Fast Proxy", color=C_STATE, font_size=13, fill_color=C_STATE_FILL, fill_opacity=0.25)
        cands_bot = VGroup(*[
            RoundedRectangle(
                corner_radius=0.05, width=0.24, height=0.24,
                stroke_color=C_STATE if i == 4 else GREY_B,
                stroke_width=2.2 if i == 4 else 1.4,
                fill_color=C_STATE_FILL if i == 4 else GREY_E,
                fill_opacity=0.90,
            )
            for i in range(12)
        ]).arrange_in_grid(rows=2, cols=6, buff=0.08)
        cands_bot_lbl = make_label("31 candidate macros", font_size=13, color=GREY_A).next_to(cands_bot, DOWN, buff=0.10)
        cands_bot_grp = VGroup(cands_bot, cands_bot_lbl)

        proxy_box_init = make_3b1b_node(
            "Fast Proxy Scorer",
            "Predicts paired gain\nfor all 31 in one pass",
            stroke_color=C_STATE,
            fill_color=C_STATE_FILL,
            width=3.20,
            height=1.22,
            title_size=20,
            subtitle_size=13,
        )
        surrogate_box = make_3b1b_node(
            "Surrogate Model",
            "Learned proxy ranks all 31\n(zero extra emulator frames)",
            stroke_color=C_REWARD,
            fill_color="#2F2A1A",
            width=3.20,
            height=1.22,
            title_size=21,
            subtitle_size=13,
        )
        emu_confirm = make_compact_tile(
            "Real Confirmation",
            "Top Pick -> 1 Rollout",
            "focused real-frame spend",
            C_POS,
            GREEN_E,
            width=2.75,
            height=1.05,
        )
        bot_row = VGroup(cands_bot_grp, proxy_box_init, emu_confirm).arrange(RIGHT, buff=0.95)
        bot_row.next_to(top_row, DOWN, buff=0.72)
        surrogate_box.move_to(proxy_box_init.get_center())
        bot_tag.next_to(cands_bot_grp, UP, buff=0.12).align_to(cands_bot_grp, LEFT)

        arr_b1 = Arrow(cands_bot.get_right(), proxy_box_init.get_left(), buff=0.12, color=C_STATE, stroke_width=2.6, tip_length=0.18)
        arr_b2 = Arrow(proxy_box_init.get_right(), emu_confirm.get_left(), buff=0.12, color=C_POS, stroke_width=2.6, tip_length=0.18)
        top1_lbl = make_label("top #1", font_size=12, color=C_POS).next_to(arr_b2, UP, buff=0.10)

        # Symbol reveal banner (appears AFTER visual intuition)
        reveal_pill = make_pill_badge(
            "Definition: A Surrogate is a fast learned model that predicts real simulator outcomes to prioritize search",
            color=C_REWARD,
            font_size=14,
            fill_color="#2F2A1A",
        )
        reveal_pill.next_to(bot_row, DOWN, buff=0.45)

        foot2 = make_footer("Visual first, symbol second: Surrogate pre-screens candidates; real emulator still confirms outcomes.")

        self.play(FadeOut(s1_all), run_time=0.45)
        self.play(Write(t2), Create(u2), FadeIn(sub2), run_time=0.75)
        self.play(
            FadeIn(top_tag),
            FadeIn(cands_top_grp),
            Create(arr_t1),
            DrawBorderThenFill(emu_slow[0]),
            FadeIn(emu_slow[1]),
            Create(arr_t2),
            FadeIn(cost_slow),
            run_time=1.0,
        )
        self.play(
            ShowPassingFlash(arr_t1.copy().set_color(RED_C).set_stroke(width=4.5), time_width=0.6),
            ShowPassingFlash(arr_t2.copy().set_color(RED_C).set_stroke(width=4.5), time_width=0.6),
            run_time=0.7,
        )
        self.play(
            FadeIn(bot_tag),
            FadeIn(cands_bot_grp),
            Create(arr_b1),
            DrawBorderThenFill(proxy_box_init[0]),
            FadeIn(proxy_box_init[1]),
            Create(arr_b2),
            FadeIn(top1_lbl),
            FadeIn(emu_confirm),
            run_time=1.0,
        )
        self.play(
            ShowPassingFlash(arr_b1.copy().set_color(YELLOW).set_stroke(width=4.5), time_width=0.5),
            ShowPassingFlash(arr_b2.copy().set_color(GREEN_C).set_stroke(width=4.5), time_width=0.5),
            run_time=0.65,
        )
        # Visual-First reveal: transform "Fast Proxy Scorer" into "Surrogate Model"
        self.play(
            Transform(proxy_box_init, surrogate_box),
            FadeIn(reveal_pill, shift=UP * 0.12),
            FadeIn(foot2),
            run_time=0.85,
        )
        self.play(Circumscribe(proxy_box_init, color=C_REWARD, buff=0.06, time_width=0.6), run_time=0.7)
        self.wait(0.25)
        self.next_slide()

        s2_all = VGroup(
            t2, u2, sub2, top_tag, cands_top_grp, emu_slow, cost_slow, arr_t1, arr_t2,
            bot_tag, cands_bot_grp, proxy_box_init, emu_confirm, arr_b1, arr_b2, top1_lbl,
            reveal_pill, foot2,
        )

        # =====================================================================
        # SLIDE 3 (Page 32): 7 PIXEL FEATURES, FAMILY SPLIT & 31 LEGAL MACROS
        # =====================================================================
        t3, u3, sub3 = make_header_group(
            "Leak-Free Design: 7 Pixel Features, Family Split & 31 Macros",
            subtitle_text="Strict information boundary: current & previous pixels only (zero RAM, seed, future, or target Q)",
            title_size=29,
            underline_color=C_AGENT,
        )

        # 3 balanced columns via arrange_in_grid(1, 3)
        c1_box, c1_hdr = make_panel_box(
            "1. Seven Pixel Features",
            C_STATE,
            C_STATE_FILL,
            width=3.85,
            height=4.35,
            subtitle="visible_geometry(obs)",
        )
        c2_box, c2_hdr = make_panel_box(
            "2. Family-Grouped Split",
            C_AGENT,
            C_AGENT_FILL,
            width=3.85,
            height=4.35,
            subtitle="64 cold opening families",
        )
        c3_box, c3_hdr = make_panel_box(
            "3. 31 Legal Action Macros",
            C_POS,
            GREEN_E,
            width=3.85,
            height=4.35,
            subtitle="standard 6 Pong actions only",
        )

        cols3 = VGroup(
            VGroup(c1_box, c1_hdr),
            VGroup(c2_box, c2_hdr),
            VGroup(c3_box, c3_hdr),
        ).arrange_in_grid(rows=1, cols=3, buff=0.32)
        cols3.next_to(sub3, DOWN, buff=0.35)

        # Column 1 items: exact 7 features from visible_geometry()
        feat_names = [
            "1. ball_x  (normalized)",
            "2. ball_y  (normalized)",
            "3. left_paddle_y",
            "4. right_paddle_y",
            "5. ball_present (mask)",
            "6. vel_x  (Δball_x)",
            "7. vel_y  (Δball_y)",
        ]
        feat_list = VGroup(*[
            Text(fn, font=FONT_MONO, font_size=13, color=TEXT_MAIN) for fn in feat_names
        ]).arrange(DOWN, aligned_edge=LEFT, buff=0.11)
        excl_pill = make_pill_badge(
            "NO RAM · NO seeds · NO Q",
            color=C_NEG,
            font_size=12,
            fill_color=RED_E,
            fill_opacity=0.25,
        )
        c1_body = VGroup(feat_list, excl_pill).arrange(DOWN, buff=0.26)
        c1_body.next_to(c1_hdr, DOWN, buff=0.22).set_x(c1_box.get_x())

        # Column 2 items: Opening family split visual
        fam_train = make_compact_tile(
            "Cold-Start Train Families",
            "Disjoint Opening IDs",
            "4 macros per family -> fit surrogate",
            C_AGENT,
            C_AGENT_FILL,
            width=3.35,
            height=0.95,
        )
        fam_val = make_compact_tile(
            "Holdout Validation Families",
            "Unseen Opening IDs",
            "Brier calibration check before search",
            C_ENV,
            C_ENV_FILL,
            width=3.35,
            height=0.95,
        )
        fam_note = make_pill_badge(
            "Zero same-opening leakage",
            color=C_AGENT,
            font_size=12,
            fill_color=C_AGENT_FILL,
            fill_opacity=0.25,
        )
        c2_body = VGroup(fam_train, fam_val, fam_note).arrange(DOWN, buff=0.24)
        c2_body.next_to(c2_hdr, DOWN, buff=0.25).set_x(c2_box.get_x())

        # Column 3 items: 31 legal macros
        macro_dims = VGroup(
            make_compact_tile(
                "Bounded Short Windows",
                "Hold / Constant / Alt / Blk",
                "duration, period & direction grid",
                C_POS,
                GREEN_E,
                width=3.35,
                height=0.95,
            ),
            make_compact_tile(
                "Trigger Condition",
                "Outgoing Ball (Once/Rally)",
                "reverts to Base Student afterward",
                C_REWARD,
                "#2F2A1A",
                width=3.35,
                height=0.95,
            ),
            make_pill_badge(
                "31 macros + Base = 32 options",
                color=C_POS,
                font_size=12,
                fill_color=GREEN_E,
                fill_opacity=0.25,
            ),
        ).arrange(DOWN, buff=0.24)
        macro_dims.next_to(c3_hdr, DOWN, buff=0.25).set_x(c3_box.get_x())

        foot3 = make_footer("Issue #57 protocol: 64 cold families × 4 candidates = 256 cold pairs; strict family split & legal 6-action interface.")

        self.play(FadeOut(s2_all), run_time=0.45)
        self.play(Write(t3), Create(u3), FadeIn(sub3), run_time=0.75)
        self.play(
            LaggedStart(
                FadeIn(VGroup(c1_box, c1_hdr, c1_body), shift=UP * 0.15),
                FadeIn(VGroup(c2_box, c2_hdr, c2_body), shift=UP * 0.15),
                FadeIn(VGroup(c3_box, c3_hdr, macro_dims), shift=UP * 0.15),
                lag_ratio=0.22,
            ),
            FadeIn(foot3),
            run_time=1.35,
        )
        self.wait(0.25)
        self.next_slide()

        s3_all = VGroup(t3, u3, sub3, cols3, c1_body, c2_body, macro_dims, foot3)

        # =====================================================================
        # SLIDE 4 (Page 33): PAIRED IMPROVEMENT & OFFLINE ROLLBACK CONFIRMATION
        # =====================================================================
        t4, u4, sub4 = make_header_group(
            "Surrogate Ranking & Offline Rollback Confirmation",
            subtitle_text="Metric: Next ordinary point (paired improvement over frozen base student)",
            title_size=30,
            underline_color=C_POS,
        )

        # Left vertical 3-step pipeline
        st1 = make_3b1b_node(
            "1. Surrogate Predicts Paired Gain",
            "Scores all 31 legal macros for state x_t",
            stroke_color=C_REWARD,
            fill_color="#2F2A1A",
            width=4.85,
            height=1.02,
            title_size=18,
            subtitle_size=13,
        )
        st2 = make_3b1b_node(
            "2. Select Candidate (Sampling / HC)",
            "Sampling checks all 31 · HC refines via grad",
            stroke_color=C_STATE,
            fill_color=C_STATE_FILL,
            width=4.85,
            height=1.02,
            title_size=18,
            subtitle_size=13,
        )
        st3 = make_3b1b_node(
            "3. Real-Emulator Rollback Fork",
            "Same state vs. Base -> Loss->Win or Win->Loss",
            stroke_color=C_POS,
            fill_color=GREEN_E,
            width=4.85,
            height=1.02,
            title_size=18,
            subtitle_size=13,
        )
        left_flow = VGroup(st1, st2, st3).arrange(DOWN, buff=0.52)

        # Right panel: Real formal confirmation table from search.csv (192 pairs/target)
        tbl_box, tbl_hdr = make_panel_box(
            "Formal Confirmation Counts (192 / Target)",
            C_AGENT,
            C_AGENT_FILL,
            width=6.35,
            height=3.60,
            subtitle="3 method seeds × 64 families · beneficial / harmful flips",
        )

        # Build clean aligned table rows inside tbl_box
        col_x = [-2.15, -0.55, 1.00, 2.35]
        hdr_row = VGroup(
            Text("Target", font=FONT_SANS, font_size=14, color=GREY_B).move_to([col_x[0], 0, 0]),
            Text("Random", font=FONT_SANS, font_size=14, color=GREY_A).move_to([col_x[1], 0, 0]),
            Text("Sampling", font=FONT_SANS, font_size=14, color=C_STATE).move_to([col_x[2], 0, 0]),
            Text("HC", font=FONT_SANS, font_size=14, color=C_REWARD).move_to([col_x[3], 0, 0]),
        )
        sep_line = Line([-2.95, 0, 0], [2.95, 0, 0], color=GREY_D, stroke_width=1.4)

        data_rows = VGroup()
        for t_id in (1, 2, 3):
            r_imp, r_deg = search_totals[t_id]["random"]
            s_imp, s_deg = search_totals[t_id]["sampling"]
            h_imp, h_deg = search_totals[t_id]["hc"]
            row_bg = RoundedRectangle(
                corner_radius=0.06, width=5.85, height=0.46,
                stroke_color=GREY_E, stroke_width=1.0, fill_color=COURT_BG, fill_opacity=0.80,
            )
            r_grp = VGroup(
                row_bg,
                Text(f"Target {t_id}", font=FONT_MONO, font_size=14, color=TEXT_MAIN).move_to([col_x[0], 0, 0]),
                Text(f"{r_imp} / {r_deg}", font=FONT_MONO, font_size=14, color=GREY_A).move_to([col_x[1], 0, 0]),
                Text(f"{s_imp} / {s_deg}", font=FONT_MONO, font_size=14, color=C_POS if t_id == 1 else TEXT_MAIN).move_to([col_x[2], 0, 0]),
                Text(f"{h_imp} / {h_deg}", font=FONT_MONO, font_size=14, color=C_POS if t_id == 1 else TEXT_MAIN).move_to([col_x[3], 0, 0]),
            )
            data_rows.add(r_grp)
        data_rows.arrange(DOWN, buff=0.14)

        table_content = VGroup(hdr_row, sep_line, data_rows).arrange(DOWN, buff=0.14)
        rollback_pill = make_pill_badge(
            "Rollback is ONLY used for offline paired evidence collection",
            color=GOLD_C,
            font_size=13,
            fill_color="#2F2A1A",
        )
        right_col = VGroup(VGroup(tbl_box, tbl_hdr), rollback_pill).arrange(DOWN, buff=0.22)

        slide4_body = VGroup(left_flow, right_col).arrange(RIGHT, buff=0.65)
        slide4_body.next_to(sub4, DOWN, buff=0.40)

        # Position table content cleanly inside tbl_box AFTER layout
        table_content.next_to(tbl_hdr, DOWN, buff=0.24).set_x(tbl_box.get_x())

        fa1 = Arrow(st1.get_bottom(), st2.get_top(), buff=0.06, color=C_REWARD, stroke_width=2.6, tip_length=0.17)
        fa2 = Arrow(st2.get_bottom(), st3.get_top(), buff=0.06, color=C_STATE, stroke_width=2.6, tip_length=0.17)
        fa_out = Arrow(st3.get_right(), [tbl_box.get_left()[0], st3.get_y(), 0], buff=0.12, color=C_POS, stroke_width=2.6, tip_length=0.18)

        foot4 = make_footer("Issue #57 search.csv: Sampling & HC agree on 574/576 decisions; beneficial/harmful are local next-point flips.")

        self.play(FadeOut(s3_all), run_time=0.45)
        self.play(Write(t4), Create(u4), FadeIn(sub4), run_time=0.75)
        self.play(
            LaggedStart(
                FadeIn(st1, shift=RIGHT * 0.15),
                GrowArrow(fa1),
                FadeIn(st2, shift=RIGHT * 0.15),
                GrowArrow(fa2),
                FadeIn(st3, shift=RIGHT * 0.15),
                lag_ratio=0.18,
            ),
            run_time=1.35,
        )
        self.play(
            GrowArrow(fa_out),
            DrawBorderThenFill(tbl_box),
            FadeIn(tbl_hdr),
            FadeIn(hdr_row),
            Create(sep_line),
            LaggedStart(*[FadeIn(r, shift=LEFT * 0.12) for r in data_rows], lag_ratio=0.15),
            FadeIn(rollback_pill, shift=UP * 0.10),
            FadeIn(foot4),
            run_time=1.25,
        )
        self.play(
            ShowPassingFlash(fa1.copy().set_color(YELLOW).set_stroke(width=4.5), time_width=0.6),
            ShowPassingFlash(fa2.copy().set_color(YELLOW).set_stroke(width=4.5), time_width=0.6),
            ShowPassingFlash(fa_out.copy().set_color(GREEN_C).set_stroke(width=4.5), time_width=0.6),
            run_time=0.75,
        )
        self.wait(0.25)
        self.next_slide()

        s4_all = VGroup(
            t4, u4, sub4, left_flow, fa1, fa2, fa_out,
            tbl_box, tbl_hdr, table_content, rollback_pill, foot4,
        )

        # =====================================================================
        # SLIDE 5 (Page 34): REAL-TIME OPTION SELECTOR & ZERO-ROLLBACK DEPLOYMENT
        # =====================================================================
        t5, u5, sub5 = make_header_group(
            "Online Option Selector: Zero Rollback at Match Time",
            subtitle_text="Contextual action-value MLP (7->64->64->32) · 250k adaptation decisions",
            title_size=30,
            underline_color=C_POS,
        )

        # Top row: Live MLP pipeline (ML-1 live data flow)
        n_in = make_3b1b_node(
            "7-D Pixel Context",
            "live visible_geometry\n(no RAM / no future)",
            stroke_color=C_STATE,
            fill_color=C_STATE_FILL,
            width=2.65,
            height=1.25,
            title_size=18,
            subtitle_size=12,
        )
        n_mlp = make_3b1b_node(
            "OptionValues MLP",
            "7 -> 64 -> 64 -> 32\nReLU · Adam lr=1e-3",
            stroke_color=C_AGENT,
            fill_color=C_AGENT_FILL,
            width=2.85,
            height=1.25,
            title_size=18,
            subtitle_size=12,
        )
        n_out = make_3b1b_node(
            "32 Option Values",
            "Base Student + 31 Macros\nargmax at evaluation",
            stroke_color=C_POS,
            fill_color=GREEN_E,
            width=2.95,
            height=1.25,
            title_size=18,
            subtitle_size=12,
        )
        n_play = make_3b1b_node(
            "Real-Time Match",
            "once per outgoing rally\nnext ordinary point ±1",
            stroke_color=C_REWARD,
            fill_color="#2F2A1A",
            width=2.65,
            height=1.25,
            title_size=18,
            subtitle_size=12,
        )

        mlp_row = VGroup(n_in, n_mlp, n_out, n_play).arrange(RIGHT, buff=0.52)
        mlp_row.next_to(sub5, DOWN, buff=0.45)

        ma1 = Arrow(n_in.get_right(), n_mlp.get_left(), buff=0.06, color=C_STATE, stroke_width=2.5, tip_length=0.16)
        ma2 = Arrow(n_mlp.get_right(), n_out.get_left(), buff=0.06, color=C_AGENT, stroke_width=2.5, tip_length=0.16)
        ma3 = Arrow(n_out.get_right(), n_play.get_left(), buff=0.06, color=C_POS, stroke_width=2.5, tip_length=0.16)

        # Middle warm-start & online adaptation strip
        warm_strip = make_pill_badge(
            "Warm-started with confirmed pairs -> 250k online decisions (ε: 0.30 -> 0.05, 20k replay, smooth L1)",
            color=C_AGENT,
            font_size=13,
            fill_color=C_AGENT_FILL,
            fill_opacity=0.25,
        )
        warm_strip.next_to(mlp_row, DOWN, buff=0.42)

        # Bottom 3-column deployment guarantee cards
        guarantees = VGroup(
            make_compact_tile(
                "Deployment Rule #1",
                "Zero State Rollbacks",
                "no emulator cloning in full matches",
                C_POS,
                GREEN_E,
                width=3.85,
                height=1.18,
            ),
            make_compact_tile(
                "Deployment Rule #2",
                "Zero Future Information",
                "observed pixels & past reward only",
                C_STATE,
                C_STATE_FILL,
                width=3.85,
                height=1.18,
            ),
            make_compact_tile(
                "Deployment Rule #3",
                "100% Real-Time Execution",
                "tested across 4,500 full matches next",
                C_REWARD,
                "#2F2A1A",
                width=3.85,
                height=1.18,
            ),
        ).arrange_in_grid(rows=1, cols=3, buff=0.30)
        guarantees.next_to(warm_strip, DOWN, buff=0.42)

        foot5 = make_footer("Handoff to P4.1–P4.2 (Pages 35–36): 4,500 complete matches & equal emulator-frame cost comparison.")

        self.play(FadeOut(s4_all), run_time=0.45)
        self.play(Write(t5), Create(u5), FadeIn(sub5), run_time=0.75)
        self.play(
            LaggedStart(
                FadeIn(n_in, shift=UP * 0.12),
                GrowArrow(ma1),
                FadeIn(n_mlp, shift=UP * 0.12),
                GrowArrow(ma2),
                FadeIn(n_out, shift=UP * 0.12),
                GrowArrow(ma3),
                FadeIn(n_play, shift=UP * 0.12),
                lag_ratio=0.12,
            ),
            run_time=1.35,
        )
        self.play(
            ShowPassingFlash(ma1.copy().set_color(YELLOW).set_stroke(width=4.5), time_width=0.55),
            ShowPassingFlash(ma2.copy().set_color(YELLOW).set_stroke(width=4.5), time_width=0.55),
            ShowPassingFlash(ma3.copy().set_color(GREEN_C).set_stroke(width=4.5), time_width=0.55),
            FadeIn(warm_strip, shift=UP * 0.10),
            run_time=0.85,
        )
        self.play(
            LaggedStart(*[FadeIn(g, shift=UP * 0.14) for g in guarantees], lag_ratio=0.18),
            FadeIn(foot5),
            run_time=1.05,
        )
        self.play(Circumscribe(guarantees, color=C_POS, buff=0.08, time_width=0.65), run_time=0.75)
        self.wait(0.30)
        self.next_slide()
