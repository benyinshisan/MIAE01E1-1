"""Clip 02: Deep Q-Network (DQN) Mechanism — Interactive Manim Slides Edition.

Built strictly following `adithya-s-k/manim_skill` (3b1b aesthetic) and grid-based layout:
- ZERO hardcoded wide-span world coordinates; all compositions use VGroup.arrange_in_grid(),
  VGroup.arrange(), .next_to(), .to_edge(), and .move_to(ORIGIN).
- 6 click-to-advance `manim-slides` stops with English speaker notes:
  - Slide 1: Single frozen frame ambiguity puzzle (loop=True gentle pulse)
  - Slide 2: 4-Frame Stack (1x4 grid) reveals ball velocity
  - Slide 3: Nature CNN Architecture (1x6 grid) -> 6 Q-value bars (1,687,206 params)
  - Slide 4: Engineering Trick 1 — Experience Replay (3x6 buffer grid -> 1x4 mini-batch)
  - Slide 5: Engineering Trick 2 — Frozen Target Network (1x2 side-by-side comparison)
  - Slide 6: Complete DQN Learning Loop (2x2 system grid) -> bridge to 2.5M results
"""

from __future__ import annotations

from manim import (
    BLUE_A,
    BLUE_B,
    BLUE_C,
    BLUE_D,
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
    PI,
    PURPLE_B,
    PURPLE_C,
    PURPLE_E,
    RED_C,
    RED_E,
    RIGHT,
    TEAL_A,
    TEAL_B,
    TEAL_C,
    TEAL_E,
    UP,
    WHITE,
    YELLOW,
    Arrow,
    Circle,
    Circumscribe,
    Create,
    CurvedArrow,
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
    ReplacementTransform,
    RoundedRectangle,
    ShowPassingFlash,
    Square,
    SurroundingRectangle,
    Text,
    TracedPath,
    TransformFromCopy,
    VGroup,
    Write,
    interpolate_color,
    linear,
    smooth,
    there_and_back,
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
    TEXT_MAIN,
    PongCourt,
    make_3b1b_node,
    make_label,
    make_math,
    make_serif,
    make_title,
    make_underline,
    setup_3b1b_scene,
)


def make_mini_pong_frame(
    ball_nx: float,
    ball_ny: float,
    caption: str,
    width: float = 2.50,
    height: float = 1.75,
    border_color: str = C_STATE,
    show_scores: bool = False,
) -> VGroup:
    """Create a compact single-frame Pong snapshot with a caption below."""
    frame = RoundedRectangle(
        corner_radius=0.07,
        width=width,
        height=height,
        stroke_color=border_color,
        stroke_width=2.0,
        fill_color=COURT_BG,
        fill_opacity=0.96,
    )
    net = DashedLine(
        frame.get_top() + DOWN * 0.10,
        frame.get_bottom() + UP * 0.10,
        dash_length=0.10,
        dashed_ratio=0.45,
        stroke_color=GREY_D,
        stroke_width=1.4,
    )
    pw = width * 0.032
    ph = height * 0.24
    lp = RoundedRectangle(
        corner_radius=0.02,
        width=pw,
        height=ph,
        fill_color=C_NEG,
        fill_opacity=0.90,
        stroke_width=0,
    ).move_to(frame.get_center() + LEFT * (width * 0.42) + DOWN * (height * 0.08))
    rp = RoundedRectangle(
        corner_radius=0.02,
        width=pw,
        height=ph,
        fill_color=C_AGENT,
        fill_opacity=0.90,
        stroke_width=0,
    ).move_to(frame.get_center() + RIGHT * (width * 0.42) + UP * (height * 0.06))
    ball = Dot(radius=height * 0.036, color=WHITE).move_to(
        frame.get_center() + RIGHT * (ball_nx * width * 0.5) + UP * (ball_ny * height * 0.5)
    )
    screen = VGroup(frame, net, lp, rp, ball)
    if show_scores:
        s_l = Text("0", font=FONT_MONO, font_size=18, color=GREY_C).move_to(
            frame.get_center() + LEFT * (width * 0.14) + UP * (height * 0.34)
        )
        s_r = Text("0", font=FONT_MONO, font_size=18, color=C_AGENT).move_to(
            frame.get_center() + RIGHT * (width * 0.14) + UP * (height * 0.34)
        )
        screen.add(s_l, s_r)

    lbl = make_serif(caption, font_size=20, color=GREY_A)
    lbl.next_to(screen, DOWN, buff=0.16)
    return VGroup(screen, lbl)


def make_layer_stack(
    n_sheets: int,
    width: float,
    height: float,
    stroke_color: str,
    fill_color: str,
    title: str,
    detail: str,
) -> VGroup:
    """Create a 3b1b layered CNN/tensor block with stacked sheets and two-line label below."""
    sheets = VGroup()
    offset = 0.075
    for i in range(n_sheets):
        sheet = RoundedRectangle(
            corner_radius=0.06,
            width=width,
            height=height,
            stroke_color=stroke_color,
            stroke_width=2.0,
            fill_color=fill_color,
            fill_opacity=0.28 + 0.08 * (i / max(1, n_sheets - 1)),
        )
        sheet.shift(RIGHT * (i * offset) + UP * (i * offset))
        sheets.add(sheet)
    sheets.move_to(ORIGIN)

    t_mob = make_serif(title, font_size=19, color=stroke_color)
    d_mob = make_label(detail, font_size=14, color=GREY_B)
    cap = VGroup(t_mob, d_mob).arrange(DOWN, buff=0.05)
    cap.next_to(sheets, DOWN, buff=0.18)
    return VGroup(sheets, cap)


def make_q_bars_stage() -> tuple[VGroup, VGroup]:
    """Build the 6 Pong Q-value output bars using VGroup.arrange_in_grid(6, 1)."""
    actions = [
        ("NOOP", 0.36, GREY_B),
        ("FIRE", 0.42, GREY_B),
        ("UP", 0.92, C_POS),
        ("DOWN", 0.24, GREY_B),
        ("UP+F", 0.68, C_AGENT),
        ("DN+F", 0.20, GREY_B),
    ]
    rows = VGroup()
    max_bar_w = 1.65
    up_row = None

    for name, val, col in actions:
        lbl = Text(name, font=FONT_MONO, font_size=13, color=col if col == C_POS else GREY_A)
        lbl_box = RoundedRectangle(width=0.62, height=0.22, stroke_opacity=0, fill_opacity=0)
        lbl.move_to(lbl_box.get_right() + LEFT * (lbl.width / 2))
        lbl_cell = VGroup(lbl_box, lbl)

        bar_bg = RoundedRectangle(
            corner_radius=0.04,
            width=max_bar_w,
            height=0.22,
            stroke_color=GREY_D,
            stroke_width=1.0,
            fill_color=GREY_E,
            fill_opacity=0.25,
        )
        bar_fill = RoundedRectangle(
            corner_radius=0.04,
            width=max_bar_w * val,
            height=0.22,
            stroke_color=col,
            stroke_width=1.6,
            fill_color=col,
            fill_opacity=0.65 if col == C_POS else 0.35,
        )
        bar_fill.align_to(bar_bg, LEFT)

        q_num = Text(f"{val * 2.0:+.2f}", font=FONT_MONO, font_size=12, color=col if col == C_POS else GREY_B)
        row = VGroup(lbl_cell, VGroup(bar_bg, bar_fill), q_num).arrange(RIGHT, buff=0.10)
        rows.add(row)
        if name == "UP":
            up_row = row

    rows.arrange(DOWN, buff=0.22, aligned_edge=LEFT)
    panel = SurroundingRectangle(
        rows,
        color=C_AGENT,
        buff=0.20,
        stroke_width=1.8,
        fill_color=COURT_BG,
        fill_opacity=0.55,
        corner_radius=0.10,
    )
    visual = VGroup(panel, rows)

    t_mob = make_serif("6 Q-Values", font_size=19, color=C_POS)
    d_mob = make_label("argmax Q(s, a)", font_size=14, color=GREY_B)
    cap = VGroup(t_mob, d_mob).arrange(DOWN, buff=0.05)
    cap.next_to(visual, DOWN, buff=0.18)
    return VGroup(visual, cap), up_row


def make_bullseye(color: str, radius: float = 0.24) -> VGroup:
    outer = Circle(radius=radius, stroke_color=color, stroke_width=2.2, fill_color=color, fill_opacity=0.14)
    mid = Circle(radius=radius * 0.56, stroke_color=color, stroke_width=1.8, fill_opacity=0.0)
    core = Dot(radius=radius * 0.20, color=color)
    return VGroup(outer, mid, core)


class DQNMechanism(Slide, MovingCameraScene):
    def construct(self) -> None:
        setup_3b1b_scene(self)

        # =====================================================================
        # SLIDE 1a: OPENING PUZZLE — ONE FROZEN FRAME IS AMBIGUOUS
        # =====================================================================
        title = make_title("Inside DQN: From Pixels to Actions", font_size=40, color=TEXT_MAIN)
        title.to_edge(UP, buff=0.38)
        underline = make_underline(title, color=GREY_B, buff=0.08)

        single_frame = make_mini_pong_frame(
            ball_nx=0.0,
            ball_ny=0.04,
            caption="Single Snapshot (Frame t)",
            width=5.4,
            height=3.4,
            border_color=GREY_B,
            show_scores=True,
        )
        single_frame.move_to(ORIGIN)

        ball_center = single_frame[0][4].get_center()
        dir_arrows = VGroup(
            Arrow(ball_center, ball_center + RIGHT * 0.72 + UP * 0.35, buff=0.16, color=YELLOW, stroke_width=3.0),
            Arrow(ball_center, ball_center + LEFT * 0.72 + UP * 0.35, buff=0.16, color=YELLOW, stroke_width=3.0),
            Arrow(ball_center, ball_center + RIGHT * 0.72 + DOWN * 0.35, buff=0.16, color=YELLOW, stroke_width=3.0),
            Arrow(ball_center, ball_center + LEFT * 0.72 + DOWN * 0.35, buff=0.16, color=YELLOW, stroke_width=3.0),
        )
        q_mark = make_serif("?", font_size=40, color=YELLOW)
        q_mark.next_to(dir_arrows, UP, buff=0.10)

        puzzle_prompt = make_serif(
            "Pop quiz: From one frozen frame, which way is the ball moving?",
            font_size=24,
            color=GREY_A,
        )
        puzzle_prompt.to_edge(DOWN, buff=0.44)

        self.play(Write(title, run_time=0.85), Create(underline, run_time=0.65))
        self.play(
            DrawBorderThenFill(single_frame[0][0], run_time=0.65),
            FadeIn(single_frame[0][1:], run_time=0.65),
            FadeIn(single_frame[1], shift=UP * 0.10, run_time=0.55),
            FadeIn(puzzle_prompt, shift=UP * 0.12, run_time=0.65),
        )
        self.play(
            LaggedStart(*[Create(a) for a in dir_arrows], lag_ratio=0.12, run_time=0.70),
            GrowFromCenter(q_mark, run_time=0.45),
        )

        # =====================================================================
        # SLIDE 1b (loop=True): GENTLE QUESTION PULSE WHILE SPEAKER ASKS AUDIENCE
        # =====================================================================
        self.next_slide(
            loop=True,
            notes=(
                "[Slide 1 — Single-Frame Ambiguity]\n"
                "Before any neural network, here is a quick question: looking at this single snapshot, "
                "can you tell whether the ball is flying left or right? You cannot — one still image hides velocity.\n"
                "(Click to stack 4 frames.)"
            ),
        )
        self.play(
            dir_arrows.animate.scale(1.10),
            q_mark.animate.scale(1.16),
            run_time=1.30,
            rate_func=there_and_back,
        )

        # =====================================================================
        # SLIDE 2: STACK 4 CONSECUTIVE FRAMES — VGroup.arrange_in_grid(1, 4)
        # =====================================================================
        self.next_slide(
            notes=(
                "[Slide 2 — 4-Frame Stack]\n"
                "DQN solves this simply: stack the last 4 grayscale frames together. "
                "Now the network receives a 4 × 84 × 84 tensor — a mini video clip where ball direction and speed are clear."
            ),
        )

        t_step1 = make_title("Step 1: Stack 4 Consecutive Frames", font_size=36, color=TEXT_MAIN)
        t_step1.to_edge(UP, buff=0.38)
        u_step1 = make_underline(t_step1, color=C_STATE, buff=0.08)

        ball_positions = [
            (-0.46, -0.34, "Frame t−3"),
            (-0.16, -0.10, "Frame t−2"),
            (0.14, 0.14, "Frame t−1"),
            (0.44, 0.38, "Frame t"),
        ]
        four_frames = VGroup(
            *[make_mini_pong_frame(bx, by, cap, width=2.65, height=1.88, border_color=C_STATE) for bx, by, cap in ball_positions]
        )
        four_frames.arrange_in_grid(rows=1, cols=4, buff=0.35)
        if four_frames.width > 12.6:
            four_frames.scale_to_fit_width(12.6)
        four_frames.move_to(ORIGIN)

        # Motion arrow inside the 4th frame showing inferred velocity
        f4_screen = four_frames[3][0]
        f4_ball = f4_screen[4].get_center()
        vel_start = f4_screen[0].get_center() + LEFT * (f4_screen[0].width * 0.22) + DOWN * (f4_screen[0].height * 0.16)
        vel_arrow = Arrow(vel_start, f4_ball, buff=0.10, color=YELLOW, stroke_width=3.2)

        stack_caption = VGroup(
            make_serif("Input tensor:", font_size=24, color=GREY_A),
            make_math("4 × 84 × 84", font_size=26, color=C_STATE),
            make_serif("grayscale pixels  ->  velocity is visible!", font_size=24, color=GREY_A),
        ).arrange(RIGHT, buff=0.18)
        stack_caption.to_edge(DOWN, buff=0.46)

        self.play(
            FadeOut(dir_arrows),
            FadeOut(q_mark),
            FadeOut(puzzle_prompt, shift=DOWN * 0.12),
            ReplacementTransform(title, t_step1),
            ReplacementTransform(underline, u_step1),
            ReplacementTransform(single_frame, four_frames[3]),
            run_time=0.90,
            rate_func=smooth,
        )
        title, underline = t_step1, u_step1

        self.play(
            LaggedStart(
                FadeIn(four_frames[0], shift=RIGHT * 0.25),
                FadeIn(four_frames[1], shift=RIGHT * 0.25),
                FadeIn(four_frames[2], shift=RIGHT * 0.25),
                lag_ratio=0.18,
                run_time=0.95,
            )
        )
        self.play(
            Create(vel_arrow),
            FadeIn(stack_caption, shift=UP * 0.14),
            run_time=0.75,
        )
        self.play(Circumscribe(stack_caption[1], color=YELLOW, run_time=0.80))
        self.wait(0.20)

        # =====================================================================
        # SLIDE 3: NATURE CNN ARCHITECTURE — VGroup.arrange_in_grid(1, 6)
        # =====================================================================
        self.next_slide(
            notes=(
                "[Slide 3 — Nature DQN Architecture]\n"
                "That 4 × 84 × 84 stack feeds into three convolutional layers (32, 64, and 64 filters) "
                "and a 512-unit fully connected layer — 1,687,206 parameters in total. "
                "It outputs one Q-value for each of the 6 legal Pong actions. Highest Q wins."
            ),
        )

        t_step2 = make_title("Step 2: Nature DQN Architecture", font_size=36, color=TEXT_MAIN)
        t_step2.to_edge(UP, buff=0.38)
        u_step2 = make_underline(t_step2, color=C_AGENT, buff=0.08)

        stage_in = make_layer_stack(4, 1.05, 1.30, C_STATE, C_STATE_FILL, "Input", "4×84×84")
        stage_c1 = make_layer_stack(4, 0.86, 1.18, BLUE_B, BLUE_E, "Conv 1", "32 @ 8×8, s4")
        stage_c2 = make_layer_stack(5, 0.72, 1.00, C_AGENT, BLUE_E, "Conv 2", "64 @ 4×4, s2")
        stage_c3 = make_layer_stack(5, 0.62, 0.86, BLUE_D, BLUE_E, "Conv 3", "64 @ 3×3, s1")
        stage_fc = make_layer_stack(1, 0.42, 1.75, C_ENV, C_ENV_FILL, "FC 512", "ReLU")
        stage_q, up_row = make_q_bars_stage()

        pipeline = VGroup(stage_in, stage_c1, stage_c2, stage_c3, stage_fc, stage_q)
        pipeline.arrange_in_grid(rows=1, cols=6, buff=0.48)
        if pipeline.width > 12.8:
            pipeline.scale_to_fit_width(12.8)
        pipeline.move_to(UP * 0.72)

        # Level all 6 visual blocks along a single horizontal axis so every arrow is dead-horizontal
        mid_y = stage_q[0].get_center()[1]
        for stage in pipeline:
            stage[0].shift(UP * (mid_y - stage[0].get_center()[1]))

        # Align the bottom captions cleanly along one baseline below the tallest visual block
        base_cap_y = min(stage[0].get_bottom()[1] for stage in pipeline) - 0.22
        for stage in pipeline:
            stage[1].move_to([stage[0].get_center()[0], base_cap_y - stage[1].height / 2, 0])

        # Dynamic edge-to-edge arrows between consecutive visual blocks
        pipe_arrows = VGroup(
            *[
                Arrow(
                    pipeline[i][0].get_right(),
                    pipeline[i + 1][0].get_left(),
                    buff=0.07,
                    color=GREY_B,
                    stroke_width=2.4,
                    tip_length=0.18,
                )
                for i in range(len(pipeline) - 1)
            ]
        )

        arch_note = VGroup(
            make_math("1,687,206", font_size=24, color=C_AGENT),
            make_serif("parameters  ·  predicts expected future reward", font_size=23, color=GREY_A),
            make_math("<i>Q</i>(<i>s</i>, <i>a</i>)", font_size=25, color=C_POS),
        ).arrange(RIGHT, buff=0.16)
        arch_note.move_to(DOWN * 2.08)

        # First-appearance Q(s, a) symbol explanation strip
        q_sep = Line([-5.8, -2.48, 0], [5.8, -2.48, 0], color=GREY_D, stroke_width=1.1)

        def _sym_item(sym: str, en: str, desc: str, col: str) -> VGroup:
            s_tok = Text(f"{sym} ({en})", font=FONT_SANS, font_size=16, color=col)
            d_tok = Text(f": {desc}", font=FONT_SANS, font_size=15, color=GREY_A)
            return VGroup(s_tok, d_tok).arrange(RIGHT, buff=0.03)

        q_items = VGroup(
            _sym_item("Q", "Quality", "expected future return", C_POS),
            _sym_item("s", "State", "current 4-frame pixels", C_STATE),
            _sym_item("a", "Action", "one of 6 choices", C_AGENT),
        ).arrange(RIGHT, buff=0.42)
        if q_items.width > 12.6:
            q_items.scale_to_fit_width(12.6)
        q_items.move_to(DOWN * 2.94)
        q_legend_box = SurroundingRectangle(
            q_items,
            color=GREY_D,
            buff=0.16,
            stroke_width=1.0,
            fill_color=COURT_BG,
            fill_opacity=0.65,
            corner_radius=0.10,
        )
        q_legend_group = VGroup(q_sep, q_legend_box, q_items)

        self.play(
            FadeOut(vel_arrow),
            FadeOut(stack_caption, shift=DOWN * 0.12),
            ReplacementTransform(title, t_step2),
            ReplacementTransform(underline, u_step2),
            ReplacementTransform(four_frames, stage_in),
            run_time=0.95,
            rate_func=smooth,
        )
        title, underline = t_step2, u_step2

        self.play(
            LaggedStart(
                *[FadeIn(st, shift=RIGHT * 0.18) for st in pipeline[1:]],
                lag_ratio=0.14,
                run_time=1.05,
            ),
            LaggedStart(*[Create(ar) for ar in pipe_arrows], lag_ratio=0.14, run_time=1.05),
        )

        # Forward-pass energy sweep lighting up the winning action UP
        flash_arrows = VGroup(*[a.copy().set_stroke(color=YELLOW, width=5.5) for a in pipe_arrows])
        self.play(
            LaggedStart(*[ShowPassingFlash(fa, time_width=0.6) for fa in flash_arrows], lag_ratio=0.22, run_time=1.15),
        )
        self.play(
            Indicate(up_row, color=C_POS, scale_factor=1.08),
            Circumscribe(up_row, color=YELLOW, buff=0.05, run_time=0.85),
            FadeIn(arch_note, shift=UP * 0.12),
        )
        self.play(FadeIn(q_legend_group, shift=UP * 0.10), run_time=0.65)

        # =====================================================================
        # SLIDE 4: ENGINEERING TRICK 1 — EXPERIENCE REPLAY (arrange_in_grid)
        # =====================================================================
        self.next_slide(
            notes=(
                "[Slide 4 — Engineering Decision 1: Experience Replay]\n"
                "Why isn't a raw CNN enough? Training on consecutive frames fails because adjacent screens "
                "are strongly correlated. Our 200,000-slot uint8 Replay Buffer stores past transitions "
                "and samples random mini-batches (B = 32) to break correlation."
            ),
        )

        t_replay = make_title("Key Trick 1: Experience Replay", font_size=36, color=TEXT_MAIN)
        t_replay.to_edge(UP, buff=0.38)
        u_replay = make_underline(t_replay, color=C_REWARD, buff=0.08)

        # Left Panel: Correlated sequential transitions (4x1 grid)
        seq_header = make_serif("Naive Online Updates", font_size=24, color=C_NEG)
        seq_strips = VGroup()
        for idx in range(4):
            strip_box = RoundedRectangle(
                corner_radius=0.07,
                width=4.3,
                height=0.52,
                stroke_color=C_NEG,
                stroke_width=1.8,
                fill_color=RED_E,
                fill_opacity=0.26,
            )
            txt = Text(
                f"t+{idx}:  (s{idx+1}, a{idx+1}, r{idx+1}, s{idx+2})",
                font=FONT_MONO,
                font_size=16,
                color=GREY_A,
            ).move_to(strip_box.get_center())
            seq_strips.add(VGroup(strip_box, txt))
        seq_strips.arrange_in_grid(rows=4, cols=1, buff=0.14)
        seq_warn = make_label("Consecutive frames look alike -> overfitting!", font_size=16, color=C_NEG)
        left_content = VGroup(seq_header, seq_strips, seq_warn).arrange(DOWN, buff=0.24)
        left_panel_bg = SurroundingRectangle(
            left_content,
            color=RED_E,
            buff=0.26,
            stroke_width=2.0,
            fill_color=COURT_BG,
            fill_opacity=0.55,
            corner_radius=0.14,
        )
        left_panel = VGroup(left_panel_bg, left_content)

        # Right Panel: 3x6 Replay Buffer grid -> random 1x4 Mini-Batch grid
        buf_header = make_serif("Replay Buffer (200,000 uint8)", font_size=24, color=C_STATE)
        slot_palette = [C_STATE, C_AGENT, C_ENV, C_POS, GOLD_C, C_NEG]
        buf_slots = VGroup()
        for i in range(18):
            col = slot_palette[(i * 5 + 1) % len(slot_palette)]
            tile = RoundedRectangle(
                corner_radius=0.06,
                width=0.66,
                height=0.46,
                stroke_color=col,
                stroke_width=1.6,
                fill_color=col,
                fill_opacity=0.28,
            )
            tag = Text(f"#{i*11+3:02d}", font=FONT_MONO, font_size=11, color=GREY_A).move_to(tile.get_center())
            buf_slots.add(VGroup(tile, tag))
        buf_slots.arrange_in_grid(rows=3, cols=6, buff=0.10)

        sample_indices = [1, 7, 11, 16]
        batch_slots = VGroup(*[buf_slots[i].copy() for i in sample_indices])
        batch_slots.arrange_in_grid(rows=1, cols=4, buff=0.18)
        batch_lbl = make_label("Shuffled Mini-Batch (B = 32)", font_size=16, color=YELLOW)
        batch_group = VGroup(batch_slots, batch_lbl).arrange(DOWN, buff=0.12)

        sample_arrow = Arrow(
            buf_slots.get_bottom(),
            buf_slots.get_bottom() + DOWN * 0.45,
            buff=0.06,
            color=YELLOW,
            stroke_width=2.6,
        )
        right_content = VGroup(buf_header, buf_slots, sample_arrow, batch_group).arrange(DOWN, buff=0.20)
        right_panel_bg = SurroundingRectangle(
            right_content,
            color=C_STATE,
            buff=0.26,
            stroke_width=2.0,
            fill_color=COURT_BG,
            fill_opacity=0.55,
            corner_radius=0.14,
        )
        right_panel = VGroup(right_panel_bg, right_content)

        # Match panel heights cleanly and arrange side-by-side via arrange_in_grid(1, 2)
        target_h = max(left_panel_bg.height, right_panel_bg.height)
        left_panel_bg.stretch_to_fit_height(target_h)
        right_panel_bg.stretch_to_fit_height(target_h)
        left_content.move_to(left_panel_bg.get_center())
        right_content.move_to(right_panel_bg.get_center())

        replay_grid = VGroup(left_panel, right_panel).arrange_in_grid(rows=1, cols=2, buff=0.70)
        if replay_grid.width > 12.8:
            replay_grid.scale_to_fit_width(12.8)
        replay_grid.move_to(ORIGIN)

        replay_footer = make_serif(
            "Random sampling breaks temporal correlation and reuses past experience.",
            font_size=23,
            color=GREY_A,
        )
        replay_footer.to_edge(DOWN, buff=0.42)

        self.play(
            FadeOut(pipeline),
            FadeOut(pipe_arrows),
            FadeOut(arch_note),
            FadeOut(q_legend_group),
            ReplacementTransform(title, t_replay),
            ReplacementTransform(underline, u_replay),
            run_time=0.75,
        )
        title, underline = t_replay, u_replay

        self.play(
            DrawBorderThenFill(left_panel_bg),
            FadeIn(seq_header),
            LaggedStart(*[FadeIn(s, shift=RIGHT * 0.15) for s in seq_strips], lag_ratio=0.12),
            FadeIn(seq_warn),
            run_time=0.90,
        )
        self.play(
            DrawBorderThenFill(right_panel_bg),
            FadeIn(buf_header),
            LaggedStart(*[FadeIn(slot, scale=0.85) for slot in buf_slots], lag_ratio=0.025),
            run_time=0.95,
        )
        # Highlight 4 random non-adjacent slots and morph copies into the mini-batch!
        hl_rings = VGroup(
            *[SurroundingRectangle(buf_slots[i], color=YELLOW, buff=0.03, stroke_width=2.4) for i in sample_indices]
        )
        self.play(Create(hl_rings), Create(sample_arrow), run_time=0.55)
        self.play(
            LaggedStart(
                *[
                    TransformFromCopy(buf_slots[src_i], batch_slots[dst_i], path_arc=0.15)
                    for dst_i, src_i in enumerate(sample_indices)
                ],
                lag_ratio=0.15,
                run_time=0.95,
            ),
            FadeIn(batch_lbl, shift=UP * 0.08),
            FadeIn(replay_footer, shift=UP * 0.10),
        )
        self.play(FadeOut(hl_rings), run_time=0.30)

        # =====================================================================
        # SLIDE 5: ENGINEERING TRICK 2 — FROZEN TARGET NETWORK (arrange_in_grid)
        # =====================================================================
        self.next_slide(
            notes=(
                "[Slide 5 — Engineering Decision 2: Frozen Target Network]\n"
                "Second key trick: if the same network computes both the prediction and the target, "
                "every weight update shifts the goalposts — like chasing a moving bullseye. "
                "Keeping a frozen Target Network Q(theta^-) holds the target still; we sync weights every 10,000 updates."
            ),
        )

        t_target = make_title("Key Trick 2: Frozen Target Network", font_size=36, color=TEXT_MAIN)
        t_target.to_edge(UP, buff=0.38)
        u_target = make_underline(t_target, color=C_ENV, buff=0.08)

        # Left Arena: Moving Target (unstable)
        arena_w, arena_h = 5.4, 3.25
        u_header = make_serif("Without Target Net (Moving Target)", font_size=22, color=C_NEG)
        u_box = RoundedRectangle(
            corner_radius=0.12,
            width=arena_w,
            height=arena_h,
            stroke_color=C_NEG,
            stroke_width=2.0,
            fill_color=COURT_BG,
            fill_opacity=0.80,
        )
        u_sub = make_label("Target shifts every gradient step -> unstable", font_size=15, color=C_NEG)
        unstable_panel = VGroup(u_header, u_box, u_sub).arrange(DOWN, buff=0.16)

        # Right Arena: Frozen Target (stable)
        s_header = make_serif("With Frozen Target Q(θ−)", font_size=22, color=C_ENV)
        s_box = RoundedRectangle(
            corner_radius=0.12,
            width=arena_w,
            height=arena_h,
            stroke_color=C_ENV,
            stroke_width=2.0,
            fill_color=COURT_BG,
            fill_opacity=0.80,
        )
        s_sub = make_label("Sync θ -> θ− every 10,000 updates -> stable", font_size=15, color=C_POS)
        stable_panel = VGroup(s_header, s_box, s_sub).arrange(DOWN, buff=0.16)

        target_grid = VGroup(unstable_panel, stable_panel).arrange_in_grid(rows=1, cols=2, buff=0.75)
        if target_grid.width > 12.8:
            target_grid.scale_to_fit_width(12.8)
        target_grid.move_to(UP * 0.08)

        # Helper for local arena coordinates (proportional to box size — zero world magic numbers!)
        def arena_pt(box: RoundedRectangle, nx: float, ny: float):
            return box.get_center() + RIGHT * (nx * box.width * 0.5) + UP * (ny * box.height * 0.5)

        # Moving target elements (left arena)
        u_online = Dot(radius=0.11, color=C_AGENT).move_to(arena_pt(u_box, -0.62, -0.42))
        u_online_lbl = make_label("Q(θ)", font_size=15, color=C_AGENT).next_to(u_online, DOWN, buff=0.08)
        u_bull = make_bullseye(C_NEG, radius=0.22).move_to(arena_pt(u_box, 0.25, 0.40))
        u_bull_lbl = make_label("Target", font_size=14, color=C_NEG).next_to(u_bull, UP, buff=0.06)

        # Frozen target elements (right arena)
        s_online = Dot(radius=0.11, color=C_AGENT).move_to(arena_pt(s_box, -0.62, -0.42))
        s_online_lbl = make_label("Q(θ)", font_size=15, color=C_AGENT).next_to(s_online, DOWN, buff=0.08)
        s_bull = make_bullseye(C_ENV, radius=0.24).move_to(arena_pt(s_box, 0.42, 0.26))
        s_bull_lbl = make_label("Frozen Q(θ−)", font_size=14, color=C_ENV).next_to(s_bull, UP, buff=0.08)

        # Bottom TD Target equation
        td_prefix = make_serif("TD Target:", font_size=24, color=GREY_A)
        td_eq1 = make_math("<i>y</i>  =  <i>r</i>  +  <i>γ</i>  max", font_size=26, color=TEXT_MAIN)
        td_q = make_math("<i>Q</i>(<i>s</i>′, <i>a</i>′;", font_size=26, color=C_AGENT)
        td_theta = make_math('<i>θ</i><span size="68%" rise="4200">−</span>', font_size=26, color=C_ENV)
        td_close = make_math(")", font_size=26, color=C_AGENT)
        td_row = VGroup(td_prefix, td_eq1, td_q, td_theta, td_close).arrange(RIGHT, buff=0.14)
        td_close.next_to(td_theta, RIGHT, buff=0.04).match_y(td_q)
        td_row.to_edge(DOWN, buff=0.40)

        self.play(
            FadeOut(replay_grid),
            FadeOut(replay_footer),
            ReplacementTransform(title, t_target),
            ReplacementTransform(underline, u_target),
            run_time=0.75,
        )
        title, underline = t_target, u_target

        self.play(
            DrawBorderThenFill(u_box),
            FadeIn(u_header),
            FadeIn(u_sub),
            DrawBorderThenFill(s_box),
            FadeIn(s_header),
            FadeIn(s_sub),
            FadeIn(u_online),
            FadeIn(u_online_lbl),
            FadeIn(u_bull),
            FadeIn(u_bull_lbl),
            FadeIn(s_online),
            FadeIn(s_online_lbl),
            FadeIn(s_bull),
            FadeIn(s_bull_lbl),
            run_time=0.85,
        )

        u_trace = TracedPath(u_online.get_center, stroke_color=C_AGENT, stroke_width=2.2, stroke_opacity=0.65)
        s_trace = TracedPath(s_online.get_center, stroke_color=C_POS, stroke_width=2.6, stroke_opacity=0.80)
        self.add(u_trace, s_trace)

        # Left dot chases a jumping bullseye; right dot glides smoothly to the frozen bullseye!
        self.play(
            FadeOut(u_online_lbl),
            FadeOut(u_bull_lbl),
            FadeOut(s_online_lbl),
            u_online.animate.move_to(arena_pt(u_box, -0.05, 0.18)),
            u_bull.animate.move_to(arena_pt(u_box, 0.52, -0.38)),
            s_online.animate.move_to(arena_pt(s_box, -0.10, -0.08)),
            run_time=0.75,
            rate_func=smooth,
        )
        self.play(
            u_online.animate.move_to(arena_pt(u_box, 0.36, -0.22)),
            u_bull.animate.move_to(arena_pt(u_box, -0.35, 0.45)),
            s_online.animate.move_to(arena_pt(s_box, 0.42, 0.26)),
            run_time=0.75,
            rate_func=smooth,
        )
        self.play(
            u_online.animate.move_to(arena_pt(u_box, -0.15, 0.30)),
            u_bull.animate.move_to(arena_pt(u_box, 0.48, 0.32)),
            Flash(s_bull.get_center(), color=C_POS, line_length=0.20, flash_radius=0.14),
            FadeIn(td_row, shift=UP * 0.12),
            run_time=0.80,
            rate_func=smooth,
        )
        self.play(
            Circumscribe(td_theta, color=YELLOW, buff=0.06, run_time=0.85),
            Indicate(s_bull, color=YELLOW, scale_factor=1.18, run_time=0.70),
        )
        self.wait(0.20)

        # =====================================================================
        # SLIDE 6: COMPLETE DQN LEARNING LOOP (2x2 GRID) -> BRIDGE TO CLIP 03
        # =====================================================================
        self.next_slide(
            notes=(
                "[Slide 6 — Complete DQN Loop & Bridge to Replication]\n"
                "Putting everything together: Environment feeds 4×84×84 frames to Online Q(θ), "
                "transitions enter the 200k Replay Buffer, and random mini-batches train Online Q against "
                "the frozen Target Network — all implemented cleanly in 8 Python modules. "
                "Next: does our 2.5M-decision replication beat the human baseline?"
            ),
        )

        t_loop = make_title("The Complete DQN Learning Loop", font_size=36, color=TEXT_MAIN)
        t_loop.to_edge(UP, buff=0.38)
        u_loop = make_underline(t_loop, color=C_AGENT, buff=0.08)

        n_env = make_3b1b_node("Environment", "Atari Pong · 4×84×84", C_ENV, C_ENV_FILL, width=3.2, height=1.08, title_size=24, subtitle_size=14)
        n_online = make_3b1b_node("Online Q(θ)", "ε-greedy · 1.68M params", C_AGENT, C_AGENT_FILL, width=3.2, height=1.08, title_size=24, subtitle_size=14)
        n_replay = make_3b1b_node("Replay Buffer", "200,000 uint8 ring", C_STATE, C_STATE_FILL, width=3.2, height=1.08, title_size=24, subtitle_size=14)
        n_target = make_3b1b_node("Target Q(θ−)", "Synced every 10k updates", PURPLE_B, C_ENV_FILL, width=3.2, height=1.08, title_size=24, subtitle_size=14)

        system_grid = VGroup(n_env, n_online, n_replay, n_target).arrange_in_grid(
            rows=2, cols=2, buff=(2.7, 1.35)
        )
        system_grid.move_to(UP * 0.08)

        # Uniform sleek 3b1b arrowheads derived strictly from the 2x2 grid boxes
        a_state = Arrow(
            n_env[0].get_right() + UP * 0.18,
            n_online[0].get_left() + UP * 0.18,
            buff=0.08,
            color=C_STATE,
            stroke_width=2.6,
            tip_length=0.20,
        )
        l_state = make_label("State s (4 frames)", font_size=14, color=C_STATE).next_to(a_state, UP, buff=0.09)

        a_act = Arrow(
            n_online[0].get_left() + DOWN * 0.18,
            n_env[0].get_right() + DOWN * 0.18,
            buff=0.08,
            color=C_AGENT,
            stroke_width=2.6,
            tip_length=0.20,
        )
        l_act = make_label("Action a (ε-greedy)", font_size=14, color=C_AGENT).next_to(a_act, DOWN, buff=0.09).shift(LEFT * 0.25)

        a_store = Arrow(n_env[0].get_bottom(), n_replay[0].get_top(), buff=0.08, color=GREY_A, stroke_width=2.4, tip_length=0.20)
        l_store = make_label("Store (s,a,r,s′)", font_size=14, color=GREY_B).next_to(a_store, LEFT, buff=0.14)

        a_batch = Arrow(
            n_replay[0].get_corner(UP + RIGHT) + RIGHT * 0.04,
            n_online[0].get_corner(DOWN + LEFT) + DOWN * 0.04,
            buff=0.14,
            color=YELLOW,
            stroke_width=2.6,
            tip_length=0.20,
        )
        l_batch = make_label("Random batch", font_size=14, color=YELLOW).next_to(a_batch.get_center(), DOWN + RIGHT, buff=0.10)

        a_td = Arrow(
            n_target[0].get_top() + LEFT * 0.30,
            n_online[0].get_bottom() + LEFT * 0.30,
            buff=0.08,
            color=C_POS,
            stroke_width=2.6,
            tip_length=0.20,
        )
        l_td = make_label("TD target y", font_size=14, color=C_POS).next_to(a_td, LEFT, buff=0.12)

        a_sync = Arrow(
            n_online[0].get_bottom() + RIGHT * 0.30,
            n_target[0].get_top() + RIGHT * 0.30,
            buff=0.08,
            color=GOLD_C,
            stroke_width=2.6,
            tip_length=0.20,
        )
        l_sync = make_label("Copy θ->θ−", font_size=14, color=GOLD_C).next_to(a_sync, RIGHT, buff=0.12)

        all_arrows = VGroup(a_state, a_act, a_store, a_batch, a_td, a_sync)
        all_labels = VGroup(l_state, l_act, l_store, l_batch, l_td, l_sync)

        bridge_line = VGroup(
            make_serif("8 modular components ready.  Does 2.5M steps beat a human?", font_size=23, color=GREY_A),
            make_serif("->", font_size=25, color=GREY_B),
            make_serif("2.5M Results", font_size=26, color=C_REWARD),
        ).arrange(RIGHT, buff=0.22)
        bridge_line.to_edge(DOWN, buff=0.40)

        self.remove(u_trace, s_trace)
        self.play(
            FadeOut(target_grid),
            FadeOut(u_online),
            FadeOut(u_bull),
            FadeOut(s_online),
            FadeOut(s_bull),
            FadeOut(s_bull_lbl),
            FadeOut(td_row),
            ReplacementTransform(title, t_loop),
            ReplacementTransform(underline, u_loop),
            run_time=0.75,
        )
        title, underline = t_loop, u_loop

        self.play(
            LaggedStart(*[DrawBorderThenFill(node[0]) for node in system_grid], lag_ratio=0.14),
            LaggedStart(*[FadeIn(node[1]) for node in system_grid], lag_ratio=0.14),
            run_time=0.95,
        )
        self.play(
            LaggedStart(*[Create(a) for a in all_arrows], lag_ratio=0.10),
            LaggedStart(*[FadeIn(lb) for lb in all_labels], lag_ratio=0.10),
            run_time=0.95,
        )
        loop_flashes = VGroup(*[a.copy().set_stroke(color=YELLOW, width=5.5) for a in [a_state, a_act, a_store, a_batch, a_td, a_sync]])
        self.play(
            LaggedStart(*[ShowPassingFlash(f, time_width=0.55) for f in loop_flashes], lag_ratio=0.18, run_time=1.30),
            FadeIn(bridge_line, shift=UP * 0.14),
        )
        self.play(Circumscribe(bridge_line[-1], color=YELLOW, run_time=0.85))
        self.wait(0.4)
