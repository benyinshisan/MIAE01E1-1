"""Clip 01: Reinforcement Learning Basics through Pong — Manim-Skill Refactored Edition.

Redesigned following the `manim` skill guidelines (16 Visual Design Principles,
Visual Design Pattern Catalog, Production Quality Checklist, and Scene Planning)
while preserving exact alignment with the 38-page MIAE01 presentation contract
(Global Pages 3–10, 8 `manim-slides` stops, B1–B2 narration, Codex M6 accuracy):

  - Slide 1 (Page 3): FULL_CENTER + Question Frame — Sparse inviting Pong build
  - Slide 2 (Page 4): Seamless loop=True Pong rally with TracedPath physics
  - Slide 3 (Page 5): MovingCameraScene Zoom + Opacity Layering + ON-object controls
  - Slide 4 (Page 6): DUAL_PANEL Continuous Morphing (Agent & Environment cards)
  - Slide 5 (Page 7): Split-Channel Semantic Loop (State s_t / Action a_t / Reward r_t)
  - Slide 6 (Page 8): Live Pipeline Data Flow + Concrete Values -> Return G
  - Slide 7 (Page 9): Linked Dual Panel + ValueTracker(gamma) + Interactive Slider
  - Slide 8 (Page 10): Persistent Context + 7x7 Heatmap Crop of 84x84 Frame -> DQN
"""

from __future__ import annotations

import numpy as np
from manim import (
    BLUE_A,
    BLUE_B,
    BLUE_C,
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
    RIGHT,
    TEAL_A,
    TEAL_C,
    TEAL_E,
    UP,
    WHITE,
    YELLOW,
    Arrow,
    Axes,
    Brace,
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
    ManimColor,
    MovingCameraScene,
    Rectangle,
    ReplacementTransform,
    Restore,
    RoundedRectangle,
    ShowPassingFlash,
    Square,
    SurroundingRectangle,
    Text,
    TracedPath,
    Transform,
    TransformFromCopy,
    Triangle,
    VGroup,
    ValueTracker,
    Write,
    always_redraw,
    interpolate_color,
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
    CAPTION_BUFF,
    COURT_BG,
    DIM_OPACITY,
    FONT_MONO,
    FONT_SANS,
    FONT_SERIF,
    GRID_OPACITY,
    SAFE_WIDTH,
    TEXT_MAIN,
    PongCourt,
    make_3b1b_node,
    make_caption_note,
    make_header_group,
    make_label,
    make_math,
    make_pill_badge,
    make_serif,
    make_term_with_var,
    safe_text,
    setup_3b1b_scene,
)


def travel_time(p1: np.ndarray, p2: np.ndarray, speed: float = 4.5) -> float:
    """Compute exact run_time so the Pong ball moves at constant physical speed."""
    return max(0.25, float(np.linalg.norm(p2 - p1)) / speed)


def make_heatmap_crop(rows: int = 7, cols: int = 7, cell_size: float = 0.40) -> VGroup:
    """Catalog Pattern #25: High-contrast heatmap grid with uint8 pixel intensities."""
    intensities = [
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 185, 0],
        [0, 236, 236, 0, 0, 210, 0],
        [0, 236, 236, 0, 0, 210, 0],
        [0, 0, 0, 0, 0, 210, 0],
        [0, 0, 0, 0, 0, 185, 0],
        [0, 0, 0, 0, 0, 0, 0],
    ]
    dark_bg = ManimColor("#141620")
    cells = VGroup()
    for r in range(rows):
        for c in range(cols):
            val = intensities[r][c]
            alpha = val / 255.0
            if val == 0:
                fill = dark_bg
                fill_op = 0.92
            elif c < 4:
                # Ball pixels: crisp bright white heat
                fill = interpolate_color(dark_bg, WHITE, alpha)
                fill_op = 0.92
            else:
                # Agent paddle pixels: semantic cyan/blue tint matching Agent color
                fill = interpolate_color(TEAL_E, BLUE_B, alpha)
                fill_op = 0.88
            sq = Square(
                side_length=cell_size,
                stroke_color=GREY_D,
                stroke_width=1.0,
                fill_color=fill,
                fill_opacity=fill_op,
            )
            num_color = "#141620" if alpha > 0.62 else GREY_C
            num = Text(str(val), font=FONT_MONO, font_size=11, color=num_color)
            num.move_to(sq.get_center())
            cells.add(VGroup(sq, num))
    cells.arrange_in_grid(rows=rows, cols=cols, buff=0.025)
    return cells


def make_intensity_legend(width: float = 2.8) -> VGroup:
    """Compact uint8 [0..255] grayscale legend bar for the heatmap crop."""
    n_steps = 16
    seg_w = width / n_steps
    dark_bg = ManimColor("#141620")
    bar = VGroup()
    for i in range(n_steps):
        frac = i / (n_steps - 1)
        col = interpolate_color(dark_bg, WHITE, frac)
        bar.add(
            Rectangle(
                width=seg_w,
                height=0.14,
                stroke_width=0,
                fill_color=col,
                fill_opacity=0.95,
            )
        )
    bar.arrange(RIGHT, buff=0.0)
    border = SurroundingRectangle(bar, color=GREY_C, buff=0.0, stroke_width=1.0)
    lbl_l = Text("0", font=FONT_MONO, font_size=12, color=GREY_B).next_to(border, LEFT, buff=0.10)
    lbl_r = Text("255", font=FONT_MONO, font_size=12, color=WHITE).next_to(border, RIGHT, buff=0.10)
    lbl_mid = make_label("uint8 intensity", font_size=12, color=GREY_B).next_to(border, DOWN, buff=0.06)
    return VGroup(bar, border, lbl_l, lbl_r, lbl_mid)


class RLBasicsPong(Slide, MovingCameraScene):
    def construct(self) -> None:
        setup_3b1b_scene(self)
        self.camera.frame.save_state()

        # =====================================================================
        # SLIDE 1 (Page 3): FULL_CENTER + QUESTION FRAME — SPARSE OPENING BUILD
        # =====================================================================
        title, underline, subtitle = make_header_group(
            "What is Reinforcement Learning?",
            subtitle_text="Setting: Single-player Atari Pong · Processed Pixels -> Actions",
            title_size=38,
            underline_color=GREY_B,
            subtitle_color=GREY_B,
        )

        court = PongCourt(width=6.6, height=4.0)
        court.move_to(ORIGIN + DOWN * 0.14)

        # Seamless closed-loop rally waypoints (exact specular reflection at bottom wall)
        p_lstart = court.court_point(-0.79, -0.05)
        p_bounce = court.court_point(0.06, -0.95)
        p_rhit = court.court_point(0.81, -0.15)

        court.left_paddle.move_to(court.court_point(-0.86, -0.05))
        court.right_paddle.move_to(court.court_point(0.86, -0.35))
        court.ball.move_to(p_lstart)

        rules_line = Text(
            "Pong Rules: Move UP / STAY / DOWN  ·  Hit ball past opponent = 1 pt  ·  First to 21 wins",
            font=FONT_MONO,
            font_size=13.5,
            color=GREY_B,
        ).next_to(court.frame, DOWN, buff=0.16)
        hook_q = make_caption_note(
            "How does a machine learn to play from scratch — with zero rules given?",
            color=YELLOW,
            font_size=23,
        )

        self.play(
            Write(title, run_time=0.85),
            Create(underline, run_time=0.65),
            FadeIn(subtitle, shift=DOWN * 0.08, run_time=0.60),
        )
        self.play(
            DrawBorderThenFill(court.frame, run_time=0.65),
            LaggedStart(
                Create(court.net),
                FadeIn(court.left_score),
                FadeIn(court.right_score),
                DrawBorderThenFill(court.left_paddle),
                DrawBorderThenFill(court.right_paddle),
                GrowFromCenter(court.ball),
                lag_ratio=0.09,
                run_time=0.75,
            ),
            FadeIn(rules_line, shift=UP * 0.08, run_time=0.60),
            FadeIn(hook_q, shift=UP * 0.14, run_time=0.70),
        )

        # =====================================================================
        # SLIDE 2 (Page 4, loop=True): SEAMLESS LOOPING PONG RALLY
        # =====================================================================
        self.next_slide(
            loop=True,
            notes=(
                "[Pages 3–4 — Opening Hook (Loop)]\n"
                "Let's review Reinforcement Learning with Atari Pong. "
                "Imagine teaching a computer to play from scratch, with no rules given. "
                "How does it learn? (Click when ready to zoom into the Agent.)"
            ),
        )

        ball_trail = TracedPath(
            court.ball.get_center,
            dissipating_time=0.34,
            stroke_color=YELLOW,
            stroke_width=3.0,
            stroke_opacity=[0, 0.78],
        )
        self.add(ball_trail)

        # Exact closed-loop rally; ends cleanly at identical ball & paddle positions
        self.play(
            Flash(p_lstart, color=C_NEG, line_length=0.14, flash_radius=0.08, run_time=0.22),
            court.ball.animate.move_to(p_bounce),
            court.right_paddle.animate.move_to(court.court_point(0.86, -0.28)),
            run_time=travel_time(p_lstart, p_bounce, speed=4.5),
            rate_func=linear,
        )
        self.play(
            Flash(p_bounce, color=GREY_B, line_length=0.11, flash_radius=0.07, run_time=0.20),
            court.ball.animate.move_to(p_rhit),
            court.right_paddle.animate.move_to(court.court_point(0.86, -0.15)),
            run_time=travel_time(p_bounce, p_rhit, speed=4.5),
            rate_func=linear,
        )
        # Trigger flash separately at start of leg 3 so it finishes cleanly well before frame end
        self.play(
            Flash(p_rhit, color=C_AGENT, line_length=0.15, flash_radius=0.08, run_time=0.20),
            court.ball.animate.move_to(p_lstart),
            court.right_paddle.animate.move_to(court.court_point(0.86, -0.35)),
            run_time=travel_time(p_rhit, p_lstart, speed=4.8),
            rate_func=linear,
        )
        self.remove(ball_trail)

        # =====================================================================
        # SLIDE 3 (Page 5): CAMERA ZOOM DETAIL + OPACITY LAYERING — MEET AGENT
        # =====================================================================
        self.next_slide(
            notes=(
                "[Page 5 — Meet the Agent]\n"
                "First, our learner is the Agent. "
                "It only controls this blue paddle on the right."
            ),
        )

        # Position ball cleanly on left half-court, zoom into right half with full context
        p_mid = court.court_point(-0.26, 0.08)
        p_agent_y = court.court_point(0.86, -0.02)
        zoom_center = court.court_point(0.42, -0.02)

        self.play(
            FadeOut(hook_q, shift=DOWN * 0.14),
            FadeOut(rules_line, shift=DOWN * 0.10),
            court.ball.animate.move_to(p_mid),
            court.right_paddle.animate.move_to(p_agent_y),
            # Opacity Layering (Principle #2): dim non-agent elements while zooming in
            court.left_paddle.animate.set_opacity(0.22),
            court.left_score.animate.set_opacity(0.22),
            court.net.animate.set_opacity(0.22),
            self.camera.frame.animate.scale(0.58).move_to(zoom_center),
            run_time=1.10,
            rate_func=smooth,
        )

        paddle_box = SurroundingRectangle(
            court.right_paddle,
            color=C_AGENT,
            buff=0.11,
            stroke_width=2.6,
            corner_radius=0.06,
        ).set_z_index(10)

        # Annotations ON objects (Principle #8): compact callout strictly inside right half-court
        zoom_agent_txt = make_serif("Agent", font_size=28, color=C_AGENT).set_z_index(12)
        zoom_sub_txt = make_label("Controls only\nthis paddle", font_size=14, color=GREY_A).set_z_index(12)
        zoom_caption = VGroup(zoom_agent_txt, zoom_sub_txt).arrange(DOWN, buff=0.08, aligned_edge=RIGHT)
        zoom_caption.next_to(paddle_box, LEFT, buff=0.28)

        # Direct control degree-of-freedom indicators attached to the paddle
        ctrl_up = Arrow(
            paddle_box.get_top() + UP * 0.04,
            paddle_box.get_top() + UP * 0.46,
            buff=0,
            color=C_POS,
            stroke_width=2.8,
            tip_length=0.15,
        ).set_z_index(11)
        ctrl_up_lbl = Text("UP", font=FONT_MONO, font_size=11, color=C_POS).next_to(ctrl_up, UP, buff=0.05)

        ctrl_down = Arrow(
            paddle_box.get_bottom() + DOWN * 0.04,
            paddle_box.get_bottom() + DOWN * 0.46,
            buff=0,
            color=BLUE_A,
            stroke_width=2.8,
            tip_length=0.15,
        ).set_z_index(11)
        ctrl_down_lbl = Text("DOWN", font=FONT_MONO, font_size=11, color=BLUE_A).next_to(ctrl_down, DOWN, buff=0.05)
        ctrl_indicators = VGroup(ctrl_up, ctrl_up_lbl, ctrl_down, ctrl_down_lbl)

        self.play(
            Create(paddle_box),
            Write(zoom_agent_txt),
            FadeIn(zoom_sub_txt, shift=UP * 0.06),
            LaggedStart(
                FadeIn(ctrl_up, shift=UP * 0.08),
                FadeIn(ctrl_up_lbl),
                FadeIn(ctrl_down, shift=DOWN * 0.08),
                FadeIn(ctrl_down_lbl),
                lag_ratio=0.12,
            ),
            run_time=0.85,
        )
        self.play(Indicate(court.right_paddle, color=BLUE_A, scale_factor=1.10), run_time=0.50)

        # =====================================================================
        # SLIDE 4 (Page 6): DUAL_PANEL CONTINUOUS MORPHING (AGENT & ENVIRONMENT)
        # =====================================================================
        self.next_slide(
            notes=(
                "[Page 6 — Agent & Environment]\n"
                "Pulling back, the right paddle is the Agent. "
                "Everything else—the court, ball, opponent, and physics—is the Environment."
            ),
        )

        self.play(
            FadeOut(zoom_sub_txt, shift=DOWN * 0.06),
            FadeOut(ctrl_indicators),
            court.left_paddle.animate.set_opacity(0.92),
            court.left_score.animate.set_opacity(1.0),
            court.net.animate.set_opacity(1.0),
            run_time=0.40,
        )

        t_loop, u_loop, sub_loop = make_header_group(
            "The Reinforcement Learning Loop",
            subtitle_text="Setting: Single-player Atari Pong · Agent–Environment Interface",
            title_size=36,
            underline_color=GREY_B,
            subtitle_color=GREY_B,
        )

        # Structured 2-column DUAL_PANEL grid (zero hardcoded wide-span coordinates!)
        left_slot = Rectangle(width=4.65, height=3.60, stroke_opacity=0, fill_opacity=0)
        right_slot = Rectangle(width=7.10, height=3.60, stroke_opacity=0, fill_opacity=0)
        dual_slots = VGroup(left_slot, right_slot).arrange_in_grid(rows=1, cols=2, buff=0.55)
        if dual_slots.width > SAFE_WIDTH:
            dual_slots.scale_to_fit_width(SAFE_WIDTH)
        dual_slots.move_to(ORIGIN + DOWN * 0.08)

        # Compute exact scale factor so court fits inside left_slot cleanly
        court_target_scale = left_slot.width / court.frame.width
        court_with_tag = VGroup(court, paddle_box, zoom_agent_txt)

        # Anchor court + restore camera (opacities already restored cleanly above)
        self.play(
            Restore(self.camera.frame),
            ReplacementTransform(title, t_loop),
            ReplacementTransform(underline, u_loop),
            ReplacementTransform(subtitle, sub_loop),
            court_with_tag.animate.scale(court_target_scale).move_to(left_slot.get_center()),
            run_time=1.05,
            rate_func=smooth,
        )
        title, underline, subtitle = t_loop, u_loop, sub_loop

        # Build Agent & Environment nodes inside right_slot using relative positioning
        loop_center = right_slot.get_center() + RIGHT * 0.10
        agent_node = make_3b1b_node(
            "Agent",
            "Chooses actions",
            stroke_color=C_AGENT,
            fill_color=C_AGENT_FILL,
            width=2.80,
            height=1.00,
            title_size=26,
            subtitle_size=14,
        ).move_to(loop_center + UP * 1.28)
        agent_node[0].set_z_index(10)
        agent_node[1].set_z_index(12)

        env_node = make_3b1b_node(
            "Environment",
            "Game physics & scoring",
            stroke_color=C_ENV,
            fill_color=C_ENV_FILL,
            width=2.80,
            height=1.00,
            title_size=25,
            subtitle_size=14,
        ).move_to(loop_center + DOWN * 1.22)
        env_node[0].set_z_index(10)
        env_node[1].set_z_index(12)

        # Continuous Morphing (Principle #6): paddle box & label arc into Agent card
        self.play(
            ReplacementTransform(paddle_box, agent_node[0], path_arc=-PI / 6),
            ReplacementTransform(zoom_agent_txt, agent_node[1][0], path_arc=-PI / 6),
            run_time=0.95,
            rate_func=smooth,
        )
        self.play(FadeIn(agent_node[1][1], shift=UP * 0.08), run_time=0.35)

        # Peel purple court outline into Environment card
        env_hl = SurroundingRectangle(
            court.frame,
            color=C_ENV,
            buff=0.05,
            stroke_width=2.5,
            corner_radius=0.09,
        ).set_z_index(10)
        self.play(Create(env_hl), run_time=0.45)
        self.play(
            ReplacementTransform(env_hl, env_node[0], path_arc=PI / 7),
            run_time=0.85,
            rate_func=smooth,
        )
        self.play(FadeIn(env_node[1], shift=UP * 0.08), run_time=0.35)

        cap_s4 = make_caption_note(
            "Two halves of RL: the Agent selects actions; the Environment runs the game.",
            color=GREY_A,
            font_size=21,
        )
        self.play(FadeIn(cap_s4, shift=UP * 0.10), run_time=0.50)

        # =====================================================================
        # SLIDE 5 (Page 7): SPLIT-CHANNEL SEMANTIC LOOP (STATE / ACTION / REWARD)
        # =====================================================================
        self.next_slide(
            notes=(
                "[Page 7 — The 5-Element Feedback Loop]\n"
                "They interact in a loop. The Environment gives a State, s_t—a processed screen. "
                "The Agent picks an Action, a_t, such as UP, STAY, or DOWN. "
                "Scoring gives +1, conceding gives −1, and other steps give 0."
            ),
        )

        cap_s5 = make_caption_note(
            "Closed feedback loop: Processed screen -> Action -> Reward & next screen.",
            color=GREY_A,
            font_size=21,
        )
        self.play(ReplacementTransform(cap_s4, cap_s5), run_time=0.45)

        # Channel 1: State s_t (Outer left TEAL arc — dedicated visual channel!)
        state_arc = CurvedArrow(
            start_point=env_node[0].get_left() + LEFT * 0.08,
            end_point=agent_node[0].get_left() + LEFT * 0.08,
            angle=-PI / 3.2,
            color=C_STATE,
            stroke_width=3.0,
            tip_length=0.19,
        )
        state_title = make_term_with_var("State", "s", "t", color=C_STATE, font_size=22)
        state_desc = make_label("Processed screen", font_size=14, color=GREY_B)
        state_label = VGroup(state_title, state_desc).arrange(DOWN, buff=0.05, aligned_edge=RIGHT)
        state_label.next_to(state_arc, LEFT, buff=0.18)

        state_snap = SurroundingRectangle(
            court.frame,
            color=C_STATE,
            buff=0.04,
            stroke_width=2.5,
            fill_color=C_STATE_FILL,
            fill_opacity=0.22,
            corner_radius=0.08,
        ).set_z_index(10)
        state_badge = SurroundingRectangle(
            state_label,
            color=C_STATE,
            buff=0.09,
            stroke_width=1.8,
            fill_color=C_STATE_FILL,
            fill_opacity=0.14,
            corner_radius=0.08,
        )
        self.play(FadeIn(state_snap), run_time=0.25)
        self.play(
            ReplacementTransform(state_snap, state_badge, path_arc=-PI / 8),
            Create(state_arc, run_time=0.75),
            FadeIn(state_label, run_time=0.55),
            run_time=0.80,
            rate_func=smooth,
        )
        self.play(FadeOut(state_badge), run_time=0.22)

        # Channel 2: Action a_t (Outer right BLUE arc)
        action_arc = CurvedArrow(
            start_point=agent_node[0].get_right() + RIGHT * 0.08,
            end_point=env_node[0].get_right() + RIGHT * 0.08,
            angle=-PI / 3.2,
            color=C_AGENT,
            stroke_width=3.0,
            tip_length=0.19,
        )
        action_title = make_term_with_var("Action", "a", "t", color=C_AGENT, font_size=22)
        action_desc = make_label("UP · STAY · DOWN", font_size=13, color=GREY_B)
        action_label = VGroup(action_title, action_desc).arrange(DOWN, buff=0.05, aligned_edge=LEFT)
        action_label.next_to(action_arc, RIGHT, buff=0.18)

        up_arrow = Arrow(
            court.right_paddle.get_top() + UP * 0.03,
            court.right_paddle.get_top() + UP * 0.36,
            buff=0,
            color=C_POS,
            stroke_width=3.2,
            tip_length=0.14,
        )
        down_arrow = Arrow(
            court.right_paddle.get_bottom() + DOWN * 0.03,
            court.right_paddle.get_bottom() + DOWN * 0.36,
            buff=0,
            color=GREY_C,
            stroke_width=2.0,
            tip_length=0.12,
        )
        self.play(
            Create(action_arc, run_time=0.70),
            FadeIn(action_label, shift=LEFT * 0.10, run_time=0.55),
            FadeIn(up_arrow),
            FadeIn(down_arrow),
        )
        self.play(
            FadeOut(down_arrow),
            Indicate(up_arrow, color=C_POS, scale_factor=1.18),
            court.right_paddle.animate.move_to(court.court_point(0.86, 0.34)),
            up_arrow.animate.shift(UP * 0.16),
            run_time=0.55,
        )
        self.play(FadeOut(up_arrow), run_time=0.20)

        # Channel 3: Reward r_t (Dedicated GOLDEN inner channel between Environment and Agent!)
        reward_arrow = Arrow(
            start=env_node[0].get_top() + LEFT * 0.62 + UP * 0.06,
            end=agent_node[0].get_bottom() + LEFT * 0.62 + DOWN * 0.06,
            buff=0.02,
            color=C_REWARD,
            stroke_width=3.0,
            tip_length=0.18,
        )
        reward_title = make_term_with_var("Reward", "r", "t", color=C_REWARD, font_size=22)
        reward_vals = VGroup(
            Text("+1", font=FONT_MONO, font_size=16, color=C_POS),
            Text("/", font=FONT_MONO, font_size=14, color=GREY_C),
            Text("0", font=FONT_MONO, font_size=16, color=GREY_B),
            Text("/", font=FONT_MONO, font_size=14, color=GREY_C),
            Text("−1", font=FONT_MONO, font_size=16, color=C_NEG),
        ).arrange(RIGHT, buff=0.06)
        reward_label = VGroup(reward_title, reward_vals).arrange(DOWN, buff=0.05, aligned_edge=LEFT)
        reward_label.next_to(reward_arrow, RIGHT, buff=0.18)

        self.play(
            Create(reward_arrow, run_time=0.65),
            FadeIn(reward_label, shift=UP * 0.10, run_time=0.55),
        )

        # =====================================================================
        # SLIDE 6 (Page 8): LIVE PIPELINE DATA FLOW + CONCRETE VALUES -> RETURN G
        # =====================================================================
        self.next_slide(
            notes=(
                "[Page 8 — Live Cycle & Cumulative Return G]\n"
                "Watch one cycle live. The Agent strikes, beats the opponent, and gets +1. "
                "Its goal is not just one point, but all future rewards: G = r_1 + r_2 + r_3."
            ),
        )

        # Clear Slide 5 caption cleanly before placing Return Equation in the bottom zone
        self.play(FadeOut(cap_s5, shift=DOWN * 0.10), run_time=0.30)

        # Build consistent semantic Return Equation (Principle #9: unified color language!)
        goal_prefix = make_serif("Goal: maximize future reward", font_size=23, color=GREY_A)
        eq_G = make_math("<i>G</i>  =", font_size=26, color=C_REWARD)
        eq_r1 = make_math('<i>r</i><span size="64%" rise="-3000">1</span>', font_size=26, color=C_REWARD)
        eq_plus2 = make_math("+", font_size=24, color=GREY_A)
        eq_r2 = make_math('<i>r</i><span size="64%" rise="-3000">2</span>', font_size=26, color=C_REWARD)
        eq_p2 = VGroup(eq_plus2, eq_r2).arrange(RIGHT, buff=0.14)
        eq_plus3 = make_math("+", font_size=24, color=GREY_A)
        eq_r3 = make_math('<i>r</i><span size="64%" rise="-3000">3</span>', font_size=26, color=C_REWARD)
        eq_dots = make_math("+  …", font_size=24, color=GREY_A)
        eq_p3 = VGroup(eq_plus3, eq_r3, eq_dots).arrange(RIGHT, buff=0.14)

        eq_terms = VGroup(eq_G, eq_r1, eq_p2, eq_p3).arrange(RIGHT, buff=0.18)
        eq_terms.next_to(goal_prefix, RIGHT, buff=0.34)
        for part in (eq_G, eq_r1, eq_r2, eq_r3):
            part.align_to(goal_prefix, UP).shift(DOWN * 0.02)
        for sym in (eq_plus2, eq_plus3, eq_dots):
            sym.match_y(eq_G)
        eq_row = VGroup(goal_prefix, eq_terms)
        eq_row.move_to(DOWN * 2.86)

        # Concrete example values directly below r_1, r_2, r_3 (Principle #10!)
        ex_v1 = Text("+1", font=FONT_MONO, font_size=15, color=C_POS).next_to(eq_r1, DOWN, buff=0.12)
        ex_v2 = Text("0", font=FONT_MONO, font_size=15, color=GREY_B).next_to(eq_r2, DOWN, buff=0.12)
        ex_v3 = Text("+1", font=FONT_MONO, font_size=15, color=C_POS).next_to(eq_r3, DOWN, buff=0.12)
        ex_label = make_label("e.g.", font_size=14, color=GREY_C).next_to(ex_v1, LEFT, buff=0.22)
        concrete_subrow = VGroup(ex_label, ex_v1, ex_v2, ex_v3)

        state_flash_arc = state_arc.copy().set_stroke(color=TEAL_A, width=6.5)
        action_flash_arc = action_arc.copy().set_stroke(color=BLUE_A, width=6.5)
        reward_flash_arr = reward_arrow.copy().set_stroke(color=WHITE, width=6.5)

        # Live data pill showing concrete action flowing through the diagram (Catalog #23)
        live_act_pill = make_pill_badge("a_t = UP", color=C_AGENT, font_size=13).next_to(
            action_label, DOWN, buff=0.12, aligned_edge=LEFT
        )

        ball_trail_2 = TracedPath(
            court.ball.get_center,
            dissipating_time=0.32,
            stroke_color=YELLOW,
            stroke_width=2.4,
            stroke_opacity=[0, 0.72],
        )
        self.add(ball_trail_2)

        # Cycle 1: State arrives -> Agent picks UP -> strikes & scores +1
        self.play(
            ShowPassingFlash(state_flash_arc, time_width=0.45, run_time=0.70),
            court.ball.animate.move_to(court.court_point(0.81, 0.26)),
            run_time=0.70,
            rate_func=linear,
        )
        self.play(
            Indicate(agent_node[0], color=BLUE_A, scale_factor=1.04),
            ShowPassingFlash(action_flash_arc, time_width=0.45, run_time=0.65),
            FadeIn(live_act_pill, shift=UP * 0.08),
            court.right_paddle.animate.move_to(court.court_point(0.86, 0.26)),
            run_time=0.65,
        )
        self.play(
            Flash(court.ball.get_center(), color=C_AGENT, line_length=0.13, flash_radius=0.08, run_time=0.18),
            court.ball.animate.move_to(court.court_point(-0.95, 0.56)),
            court.left_paddle.animate.move_to(court.court_point(-0.86, -0.14)),
            run_time=0.75,
            rate_func=linear,
        )

        new_right_score = court.make_score_mob("right", 1)
        plus_one = Text("+1", font=FONT_MONO, font_size=32, color=C_POS).set_z_index(12)
        plus_one.move_to(court.court_point(0.0, 0.14))

        self.play(
            Transform(court.right_score, new_right_score),
            FadeIn(plus_one, scale=1.28),
            ShowPassingFlash(reward_flash_arr, time_width=0.55, run_time=0.80),
            Indicate(reward_title, color=YELLOW, scale_factor=1.12),
            FadeIn(goal_prefix, shift=UP * 0.10),
            Write(eq_G),
            run_time=0.85,
        )
        # Morph +1 directly from court into r_1 + reveal concrete (+1) chip
        self.play(
            ReplacementTransform(plus_one, eq_r1, path_arc=-PI / 5),
            FadeIn(ex_label),
            FadeIn(ex_v1, shift=UP * 0.06),
            FadeOut(live_act_pill),
            run_time=0.80,
            rate_func=smooth,
        )
        self.remove(ball_trail_2)
        court.ball.move_to(court.court_point(0.0, 0.0))

        # Cycle 2: Rally continues (0 reward step -> r_2, then future r_3 + ...)
        live_act_pill_2 = make_pill_badge("a_t = DOWN", color=C_AGENT, font_size=13).next_to(
            action_label, DOWN, buff=0.12, aligned_edge=LEFT
        )
        self.play(
            ShowPassingFlash(state_flash_arc.copy(), time_width=0.45, run_time=0.55),
            court.ball.animate.move_to(court.court_point(0.81, -0.32)),
            run_time=0.55,
            rate_func=linear,
        )
        self.play(
            ShowPassingFlash(action_flash_arc.copy(), time_width=0.45, run_time=0.55),
            FadeIn(live_act_pill_2, shift=UP * 0.06),
            court.right_paddle.animate.move_to(court.court_point(0.86, -0.32)),
            run_time=0.55,
        )
        self.play(
            Flash(court.ball.get_center(), color=C_AGENT, line_length=0.13, flash_radius=0.08, run_time=0.18),
            court.ball.animate.move_to(court.court_point(-0.55, 0.16)),
            court.left_paddle.animate.move_to(court.court_point(-0.86, 0.12)),
            Write(eq_p2),
            FadeIn(ex_v2, shift=UP * 0.06),
            FadeOut(live_act_pill_2),
            run_time=0.68,
        )
        self.play(Write(eq_p3), FadeIn(ex_v3, shift=UP * 0.06), run_time=0.62)
        self.play(Circumscribe(eq_terms, color=YELLOW, time_width=1.4, run_time=0.85))
        self.wait(0.25)

        # =====================================================================
        # SLIDE 7 (Page 9): LINKED DUAL PANEL + ValueTracker(γ) + SLIDER
        # =====================================================================
        self.next_slide(
            notes=(
                "[Page 9 — Visual-First Discount Factor γ = 0.99]\n"
                "Wait: should a point now and a point 200 steps later count equally? "
                "Nearer rewards are more certain, so we shrink future weight by 0.99 each step—"
                "from 1.00 down to 0.13. We call this discount factor gamma, 0.99."
            ),
        )

        rl_right_group = VGroup(
            agent_node,
            env_node,
            state_arc,
            state_label,
            action_arc,
            action_label,
            reward_arrow,
            reward_label,
        )

        t_disc, u_disc, sub_disc = make_header_group(
            "Wait: Should Every Future +1 Count Equally?",
            subtitle_text="Metric: Future reward weight vs. decision delay k",
            title_size=34,
            underline_color=YELLOW,
            subtitle_color=GREY_B,
        )

        # Keep persistent eq_row anchored at bottom while clearing upper stage!
        self.play(
            FadeOut(court, shift=LEFT * 0.30),
            FadeOut(rl_right_group, shift=RIGHT * 0.30),
            FadeOut(concrete_subrow, shift=DOWN * 0.12),
            eq_row.animate.move_to(DOWN * 3.12),
            ReplacementTransform(title, t_disc),
            ReplacementTransform(underline, u_disc),
            ReplacementTransform(subtitle, sub_disc),
            run_time=0.80,
            rate_func=smooth,
        )
        title, underline, subtitle = t_disc, u_disc, sub_disc

        # Shared ValueTracker driving BOTH Left Curve+Slider AND Right 4-Bar Chart!
        gamma_tracker = ValueTracker(1.00)

        # Structured 2-column grid for Linked Dual Panel (Catalog Pattern #24)
        p7_left = Rectangle(width=5.85, height=3.85, stroke_opacity=0, fill_opacity=0)
        p7_right = Rectangle(width=5.85, height=3.85, stroke_opacity=0, fill_opacity=0)
        p7_grid = VGroup(p7_left, p7_right).arrange_in_grid(rows=1, cols=2, buff=0.65)
        if p7_grid.width > SAFE_WIDTH:
            p7_grid.scale_to_fit_width(SAFE_WIDTH)
        p7_grid.move_to(ORIGIN + DOWN * 0.08)

        # --- LEFT PANEL: Axes + Live Exponential Curve + Interactive Slider ---
        axes = Axes(
            x_range=[0, 210, 50],
            y_range=[0, 1.15, 0.25],
            x_length=5.0,
            y_length=2.45,
            tips=False,
            axis_config={
                "color": GREY_B,
                "stroke_width": 1.8,
                "include_ticks": True,
                "tick_size": 0.06,
            },
        )
        axes.move_to(p7_left.get_center() + DOWN * 0.35 + RIGHT * 0.16)

        # Pango-only axis ticks & labels (zero LaTeX!)
        x_ticks = VGroup()
        for xv in (0, 50, 100, 150, 200):
            lbl = Text(str(xv), font=FONT_MONO, font_size=12, color=GREY_B)
            lbl.next_to(axes.c2p(xv, 0), DOWN, buff=0.12)
            x_ticks.add(lbl)
        y_ticks = VGroup()
        for yv, ytxt in ((0.0, "0.0"), (0.5, "0.5"), (1.0, "1.0")):
            lbl = Text(ytxt, font=FONT_MONO, font_size=12, color=GREY_B)
            lbl.next_to(axes.c2p(0, yv), LEFT, buff=0.12)
            y_ticks.add(lbl)
        x_axis_name = make_label("Decision delay k", font_size=14, color=GREY_A).next_to(x_ticks, DOWN, buff=0.10)
        y_axis_name = make_label("Weight", font_size=14, color=GREY_A).next_to(axes.y_axis.get_top(), UP, buff=0.10)

        # Reference horizontal dashed guide at weight = 1.0
        ref_one = DashedLine(
            axes.c2p(0, 1.0),
            axes.c2p(205, 1.0),
            color=GREY_C,
            stroke_width=1.3,
            stroke_opacity=0.45,
            dash_length=0.10,
        )

        # Interactive slider above left axes (Catalog Pattern #20, range 0.96 -> 1.00)
        slider_min, slider_max = 0.96, 1.00
        slider_len = 3.2
        slider_track = Line(LEFT * (slider_len / 2), RIGHT * (slider_len / 2), color=GREY_B, stroke_width=3.0)
        slider_track.move_to(p7_left.get_top() + DOWN * 0.36 + RIGHT * 0.16)
        s_min_lbl = Text("0.96", font=FONT_MONO, font_size=12, color=GREY_C).next_to(slider_track, LEFT, buff=0.10)
        s_max_lbl = Text("1.00", font=FONT_MONO, font_size=12, color=GREY_C).next_to(slider_track, RIGHT, buff=0.10)

        def slider_pos(val: float) -> np.ndarray:
            frac = np.clip((val - slider_min) / (slider_max - slider_min), 0.0, 1.0)
            return slider_track.point_from_proportion(float(frac))

        slider_handle = always_redraw(
            lambda: Triangle(fill_color=YELLOW, fill_opacity=1.0, stroke_color=YELLOW, stroke_width=1.0)
            .scale(0.10)
            .rotate(PI)
            .move_to(slider_pos(gamma_tracker.get_value()) + UP * 0.12)
        )
        slider_readout = always_redraw(
            lambda: Text(
                f"per-step multiplier = {gamma_tracker.get_value():.2f}",
                font=FONT_MONO,
                font_size=15,
                color=YELLOW,
            ).next_to(slider_track, UP, buff=0.36)
        )

        # Live exponential decay curve & shaded area
        decay_curve = always_redraw(
            lambda: axes.plot(
                lambda k: gamma_tracker.get_value() ** k,
                x_range=[0, 200],
                color=YELLOW,
                stroke_width=3.2,
            )
        )
        decay_area = always_redraw(
            lambda: axes.get_area(
                axes.plot(lambda k: gamma_tracker.get_value() ** k, x_range=[0, 200]),
                x_range=[0, 200],
                color=YELLOW,
                opacity=0.15,
            )
        )

        # 4 concrete delay checkpoints synchronized across BOTH panels (Codex M6 exact!)
        delay_specs = [
            (0, "0", C_POS),
            (1, "+1", C_POS),
            (50, "+50", YELLOW),
            (200, "+200", C_AGENT),
        ]

        curve_dots = always_redraw(
            lambda: VGroup(
                *[
                    Dot(
                        axes.c2p(k, gamma_tracker.get_value() ** k),
                        radius=0.075,
                        color=col,
                        stroke_color=WHITE,
                        stroke_width=1.0,
                    )
                    for k, _, col in delay_specs
                ]
            )
        )

        # --- RIGHT PANEL: Linked 4-Bar Chart driven by SAME gamma_tracker ---
        bar_w = 0.80
        max_bar_h = 2.45
        ghost_slots = VGroup()
        bar_ghosts: list[RoundedRectangle] = []
        delay_lbls = VGroup()

        for k, k_str, _ in delay_specs:
            ghost = RoundedRectangle(
                corner_radius=0.06,
                width=bar_w,
                height=max_bar_h,
                stroke_color=GREY_C,
                stroke_width=1.4,
                stroke_opacity=0.35,
                fill_opacity=0.0,
            )
            bar_ghosts.append(ghost)
            ghost_slots.add(ghost)

        ghost_slots.arrange_in_grid(rows=1, cols=4, buff=0.52)
        ghost_slots.move_to(p7_right.get_center() + DOWN * 0.25)
        # Align bar floor identically with left Axes y=0 baseline!
        bar_floor_y = axes.c2p(0, 0)[1]
        ghost_slots.shift(UP * (bar_floor_y - ghost_slots.get_bottom()[1]))

        floor_line = Line(
            bar_ghosts[0].get_bottom() + LEFT * 0.36,
            bar_ghosts[-1].get_bottom() + RIGHT * 0.36,
            stroke_color=GREY_B,
            stroke_width=1.8,
        )
        for ghost, (_, k_str, _) in zip(bar_ghosts, delay_specs):
            d_lbl = Text(k_str, font=FONT_MONO, font_size=14, color=GREY_A)
            d_lbl.next_to(ghost.get_bottom(), DOWN, buff=0.14)
            delay_lbls.add(d_lbl)
        right_axis_name = make_label("Decision delay k (decisions)", font_size=14, color=GREY_A).next_to(
            delay_lbls, DOWN, buff=0.10
        )
        right_panel_head = make_serif("Weight on a future +1", font_size=18, color=GREY_A).next_to(
            ghost_slots, UP, buff=0.52
        )

        # Live updating bars (fill_opacity=0.76 >= 0.6 rule!) + live value labels
        def build_live_bars() -> VGroup:
            g_val = gamma_tracker.get_value()
            group = VGroup()
            for ghost, (k, _, col) in zip(bar_ghosts, delay_specs):
                w = g_val ** k
                h = max(0.24, max_bar_h * w)
                bar_col = C_POS if w > 0.85 else (YELLOW if w > 0.40 else C_AGENT)
                b = RoundedRectangle(
                    corner_radius=0.05,
                    width=bar_w,
                    height=h,
                    stroke_color=bar_col,
                    stroke_width=2.0,
                    fill_color=bar_col,
                    fill_opacity=0.76,
                )
                b.move_to(ghost.get_bottom() + UP * (h / 2))
                v_txt = Text(f"{w:.2f}", font=FONT_MONO, font_size=16, color=bar_col)
                v_txt.next_to(b, UP, buff=0.10)
                group.add(VGroup(b, v_txt))
            return group

        live_bars = always_redraw(build_live_bars)

        # Step A: Reveal BOTH panels at gamma = 1.00 (Geometry Before Algebra!)
        self.play(
            Create(axes, run_time=0.70),
            FadeIn(x_ticks),
            FadeIn(y_ticks),
            FadeIn(x_axis_name),
            FadeIn(y_axis_name),
            Create(ref_one),
            Create(slider_track),
            FadeIn(s_min_lbl),
            FadeIn(s_max_lbl),
            FadeIn(slider_handle),
            FadeIn(slider_readout),
            Create(floor_line),
            LaggedStart(*[FadeIn(g) for g in bar_ghosts], lag_ratio=0.08),
            FadeIn(delay_lbls),
            FadeIn(right_axis_name),
            FadeIn(right_panel_head),
            run_time=0.90,
        )
        self.add(decay_area, decay_curve, curve_dots, live_bars)
        self.wait(0.45, frozen_frame=False)

        # Step B: Parameter Manipulation (Principle #5) — sweep 1.00 -> 0.99 smoothly!
        self.play(
            gamma_tracker.animate.set_value(0.99),
            run_time=1.65,
            rate_func=smooth,
        )
        self.wait(0.35, frozen_frame=False)

        # Freeze dynamic updaters cleanly before introducing the symbol & morphing formula
        slider_readout.clear_updaters()
        slider_handle.clear_updaters()
        decay_area.clear_updaters()
        decay_curve.clear_updaters()
        curve_dots.clear_updaters()
        live_bars.clear_updaters()

        # Step C: NOW name the symbol (Visual First, Symbol Second!)
        gamma_badge = VGroup(
            make_serif("Discount factor ", font_size=19, color=GREY_A),
            make_math("<i>γ</i> = 0.99", font_size=21, color=YELLOW),
        ).arrange(RIGHT, buff=0.08)
        gamma_badge.move_to(slider_readout.get_center() + UP * 0.04)

        sub_disc_named = safe_text(
            "Metric: Future reward weight vs. decision delay k  (γ = 0.99: 0.99^50 ≈ 0.61, 0.99^200 ≈ 0.13)",
            font=FONT_SANS,
            font_size=15,
            color=GREY_B,
            max_width=11.8,
        ).next_to(underline, DOWN, buff=0.10)

        # Target discounted return equation at bottom
        d_prefix = make_serif("Goal: maximize discounted return", font_size=23, color=GREY_A)
        d_G = make_math("<i>G</i>  =", font_size=26, color=C_REWARD)
        d_r1 = make_math('<i>r</i><span size="64%" rise="-3000">1</span>', font_size=26, color=C_REWARD)
        d_plus2 = make_math("+", font_size=24, color=GREY_A)
        d_g1 = make_math("<i>γ</i>", font_size=26, color=YELLOW)
        d_r2 = make_math('<i>r</i><span size="64%" rise="-3000">2</span>', font_size=26, color=C_REWARD)
        d_plus3 = make_math("+", font_size=24, color=GREY_A)
        d_g2 = make_math('<i>γ</i><span size="64%" rise="4200">2</span>', font_size=26, color=YELLOW)
        d_r3 = make_math('<i>r</i><span size="64%" rise="-3000">3</span>', font_size=26, color=C_REWARD)
        d_dots = make_math("+  …", font_size=24, color=GREY_A)

        d_t2 = VGroup(d_g1, d_r2).arrange(RIGHT, buff=0.06)
        d_t3 = VGroup(d_g2, d_r3).arrange(RIGHT, buff=0.06)
        d_terms = VGroup(d_G, d_r1, d_plus2, d_t2, d_plus3, d_t3, d_dots).arrange(RIGHT, buff=0.16)
        d_terms.next_to(d_prefix, RIGHT, buff=0.30)
        for part in (d_G, d_r1, d_g1, d_r2, d_r3):
            part.align_to(d_prefix, UP).shift(DOWN * 0.02)
        d_g2.align_to(d_r3, DOWN).shift(UP * 0.06)
        for sym in (d_plus2, d_plus3, d_dots):
            sym.match_y(d_G)
        d_row = VGroup(d_prefix, d_terms)
        d_row.move_to(DOWN * 3.12)

        self.play(
            ReplacementTransform(slider_readout, gamma_badge),
            ReplacementTransform(subtitle, sub_disc_named),
            run_time=0.60,
        )
        subtitle = sub_disc_named
        self.play(
            ReplacementTransform(goal_prefix, d_prefix),
            ReplacementTransform(eq_G, d_G),
            ReplacementTransform(eq_r1, d_r1),
            ReplacementTransform(eq_plus2, d_plus2),
            ReplacementTransform(eq_r2, d_r2),
            ReplacementTransform(eq_plus3, d_plus3),
            ReplacementTransform(eq_r3, d_r3),
            ReplacementTransform(eq_dots, d_dots),
            TransformFromCopy(gamma_badge[1], d_g1, path_arc=-PI / 6),
            TransformFromCopy(gamma_badge[1], d_g2, path_arc=-PI / 6),
            run_time=1.00,
            rate_func=smooth,
        )
        self.play(
            Indicate(d_g1, color=YELLOW, scale_factor=1.22, run_time=0.65),
            Indicate(d_g2, color=YELLOW, scale_factor=1.22, run_time=0.65),
            Circumscribe(gamma_badge[1], color=YELLOW, buff=0.06, run_time=0.75),
        )
        self.wait(0.25)

        # =====================================================================
        # SLIDE 8 (Page 10): HEATMAP CROP OF 84x84 PROCESSED FRAME -> BRIDGE DQN
        # =====================================================================
        self.next_slide(
            notes=(
                "[Page 10 — The Real Challenge: Full 84×84 Court Pixels -> DQN]\n"
                "There is one big challenge. The Agent never gets clean coordinates—"
                "only the full 84-by-84 grayscale court resized from the 210×160 screen "
                "(including the left opponent paddle, ball, right DQN paddle, and scoreboard); "
                "the right panel zooms into a 7×7 local patch of that full frame. "
                "How do we map pixels to actions? Deep Q-Networks."
            ),
        )

        disc_stage = VGroup(
            axes,
            x_ticks,
            y_ticks,
            x_axis_name,
            y_axis_name,
            ref_one,
            slider_track,
            s_min_lbl,
            s_max_lbl,
            slider_handle,
            gamma_badge,
            decay_area,
            decay_curve,
            curve_dots,
            floor_line,
            ghost_slots,
            delay_lbls,
            right_axis_name,
            right_panel_head,
            live_bars,
            d_row,
        )

        t_px, u_px, sub_px = make_header_group(
            "The Real Challenge: Processed Pixels",
            subtitle_text="Input observation: full 84 × 84 grayscale court (right shows a 7 × 7 local zoom)",
            title_size=36,
            underline_color=C_STATE,
            subtitle_color=GREY_B,
        )

        # Structured 2-column layout for Persistent Court + 7x7 Heatmap Crop
        p8_left = Rectangle(width=4.80, height=3.45, stroke_opacity=0, fill_opacity=0)
        p8_right = Rectangle(width=6.30, height=3.45, stroke_opacity=0, fill_opacity=0)
        p8_grid = VGroup(p8_left, p8_right).arrange_in_grid(rows=1, cols=2, buff=0.85)
        if p8_grid.width > SAFE_WIDTH:
            p8_grid.scale_to_fit_width(SAFE_WIDTH)
        p8_grid.move_to(ORIGIN + DOWN * 0.08)

        # Position persistent PongCourt cleanly inside p8_left
        court.move_to(p8_left.get_center())
        court.ball.move_to(court.court_point(0.54, 0.04))
        court.right_paddle.move_to(court.court_point(0.86, 0.02))

        full_obs_box = SurroundingRectangle(
            court.frame,
            color=C_AGENT,
            buff=0.07,
            stroke_width=2.2,
        )
        left_caption = make_label("Full Input: 84 × 84 Grayscale Court", font_size=15, color=C_AGENT).next_to(
            full_obs_box, UP, buff=0.14
        )
        left_sub = make_label(
            "Includes left opponent · ball · right DQN · score (210×160 resized)",
            font_size=12.5,
            color=GREY_B,
        )
        if left_sub.width > full_obs_box.width + 0.35:
            left_sub.scale_to_fit_width(full_obs_box.width + 0.35)
        left_sub.next_to(full_obs_box, DOWN, buff=0.15)

        self.play(
            FadeOut(disc_stage, shift=DOWN * 0.22),
            ReplacementTransform(title, t_px),
            ReplacementTransform(underline, u_px),
            ReplacementTransform(subtitle, sub_px),
            FadeIn(court, shift=RIGHT * 0.28),
            Create(full_obs_box),
            FadeIn(left_caption, shift=UP * 0.08),
            FadeIn(left_sub, shift=UP * 0.08),
            run_time=0.80,
            rate_func=smooth,
        )
        title, underline, subtitle = t_px, u_px, sub_px

        zoom_rect = SurroundingRectangle(
            VGroup(court.ball, court.right_paddle),
            color=C_STATE,
            buff=0.13,
            stroke_width=2.6,
        )

        pixel_grid = make_heatmap_crop(rows=7, cols=7, cell_size=0.39)
        grid_border = SurroundingRectangle(pixel_grid, color=C_STATE, buff=0.025, stroke_width=2.0)
        px_brace = Brace(grid_border, RIGHT, color=C_STATE, buff=0.15)
        px_dim = make_serif("7 × 7 Local Zoom\nfrom full 84 × 84\ncourt frame", font_size=17, color=C_STATE)
        px_dim.next_to(px_brace, RIGHT, buff=0.14)

        right_visual = VGroup(pixel_grid, grid_border, px_brace, px_dim)
        if right_visual.width > p8_right.width:
            right_visual.scale_to_fit_width(p8_right.width)
        right_visual.move_to(p8_right.get_center() + UP * 0.08)

        right_caption = make_label("Local Zoom (7 × 7 Pixel Patch)", font_size=15, color=C_STATE).next_to(
            grid_border, UP, buff=0.16
        )
        legend = make_intensity_legend(width=grid_border.width * 0.78)
        legend.next_to(grid_border, DOWN, buff=0.16)

        conn_top = DashedLine(
            zoom_rect.get_corner(UP + RIGHT),
            grid_border.get_corner(UP + LEFT),
            color=C_STATE,
            stroke_width=1.8,
            dash_length=0.11,
        )
        conn_bot = DashedLine(
            zoom_rect.get_corner(DOWN + RIGHT),
            grid_border.get_corner(DOWN + LEFT),
            color=C_STATE,
            stroke_width=1.8,
            dash_length=0.11,
        )

        # Bottom Question Bridge -> Clip 02 (DQN)
        q_part1 = make_serif("No coordinates — only pixel grids.  How do we map pixels to", font_size=22, color=GREY_A)
        q_var = make_math('<i>a</i><span size="64%" rise="-3000">t</span>', font_size=24, color=C_AGENT)
        q_mark = make_serif("?", font_size=22, color=GREY_A)
        q_arrow = make_serif("->", font_size=24, color=GREY_B)
        q_dqn = make_serif("DQN", font_size=26, color=C_REWARD)

        q_var.next_to(q_part1, RIGHT, buff=0.12).align_to(q_part1, UP)
        q_mark.next_to(q_var, RIGHT, buff=0.06).align_to(q_part1, UP)
        q_arrow.next_to(q_mark, RIGHT, buff=0.26).match_y(q_part1)
        q_dqn.next_to(q_arrow, RIGHT, buff=0.22).match_y(q_part1)
        bridge_q = VGroup(q_part1, q_var, q_mark, q_arrow, q_dqn)
        if bridge_q.width > 12.4:
            bridge_q.scale_to_fit_width(12.4)
        bridge_q.move_to(ORIGIN).to_edge(DOWN, buff=CAPTION_BUFF)

        self.play(Create(zoom_rect), run_time=0.50)
        self.play(
            Create(conn_top),
            Create(conn_bot),
            TransformFromCopy(zoom_rect, grid_border),
            FadeIn(right_caption, shift=UP * 0.08),
            run_time=0.70,
            rate_func=smooth,
        )
        # Sweep-reveal the 49 heatmap cells (Catalog Pattern #25)
        self.play(
            LaggedStart(*[FadeIn(cell, scale=0.82) for cell in pixel_grid], lag_ratio=0.014),
            GrowFromCenter(px_brace),
            FadeIn(px_dim, shift=RIGHT * 0.10),
            FadeIn(legend, shift=UP * 0.08),
            run_time=1.05,
        )
        self.play(FadeIn(bridge_q, shift=UP * 0.12), run_time=0.60)
        self.play(Circumscribe(q_dqn, color=YELLOW, buff=0.08, time_width=1.4, run_time=0.85))
        self.wait(0.25)
