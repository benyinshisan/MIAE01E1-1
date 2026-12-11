"""Slide 1 (A1): Reinforcement Learning & Discount Factor — Clean-Slate 3Blue1Brown Edition.

Built from scratch strictly from `outline.md` (A1 content + 2:15 / ~190-word budget)
and the `manim` skill (`visual-design-principles.md`, `visual-design-catalog.md`,
`paper-explainer.md`, `production-quality.md`).

8 interactive `manim-slides` stops:
  - Slide 1: Luminous Pong arena draws from darkness + Question Frame
  - Slide 2 (loop=True): Seamless closed-loop Pong rally while speaker opens
  - Slide 3: Camera zoom + dark spotlight (0.12 dim) + geometric UP/STAY/DOWN ghost fan
  - Slide 4: Continuous morphing from arena into luminous orbital Agent & Environment nodes
  - Slide 5: Circular 3-channel orbital loop (State s_t / Action a_t / Reward r_t)
  - Slide 6: Live rally rollout -> impulse reward timeline -> morph to G = r_1 + r_2 + r_3 + ...
  - Slide 7: Shared ValueTracker(gamma) sweep (1.00 -> 0.97 -> 0.99) linking curve, slider,
             and 4 delay pillars (0, +1, +50, +200 decisions) -> gamma = 0.99 & discounted return
  - Slide 8: Truth vs Illusion + Strikethrough (x, y) -> 84x84 = 7,056 pixel values
             (7x7 zoomed heatmap crop) -> bridge to Deep Q-Networks (DQN)
"""

from __future__ import annotations

import numpy as np
from manim import (
    BLUE_A,
    BLUE_C,
    DOWN,
    GOLD_C,
    GREEN_C,
    GREY_A,
    GREY_B,
    GREY_C,
    GREY_D,
    LEFT,
    ORIGIN,
    PI,
    RIGHT,
    TEAL_A,
    TEAL_C,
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
    GrowArrow,
    GrowFromCenter,
    GrowFromEdge,
    Indicate,
    LaggedStart,
    Line,
    MovingCameraScene,
    Rectangle,
    ReplacementTransform,
    Restore,
    RoundedRectangle,
    ShowPassingFlash,
    SurroundingRectangle,
    TracedPath,
    Transform,
    TransformFromCopy,
    Triangle,
    VGroup,
    ValueTracker,
    Write,
    always_redraw,
    linear,
    smooth,
)
from manim_slides import Slide

from style_manim_3b1b import (
    C,
    CAPTION_BUFF,
    DIM_OP,
    SAFE_W,
    LuminousPongArena,
    caption_zone,
    concept_with_sym,
    make_orbital_node,
    make_pixel_heatmap,
    make_uint8_ramp,
    math_markup,
    math_var,
    minimal_title,
    mono,
    sans,
    serif,
    setup_canvas,
)


def leg_time(p1: np.ndarray, p2: np.ndarray, speed: float = 4.7) -> float:
    return max(0.24, float(np.linalg.norm(p2 - p1)) / speed)


class Slide01RLFoundations(Slide, MovingCameraScene):
    def construct(self) -> None:
        setup_canvas(self)
        self.camera.frame.save_state()

        # =====================================================================
        # SLIDE 1: COLD OPEN — LUMINOUS ARENA + QUESTION FRAME (FULL_CENTER)
        # =====================================================================
        title = minimal_title("Reinforcement Learning", size=42)

        arena = LuminousPongArena(width=7.4, height=4.35)
        arena.move_to(ORIGIN + DOWN * 0.04)

        # Exact closed-loop elastic reflection waypoints
        p_left = arena.pt(-0.79, -0.06)
        p_wall = arena.pt(0.08, -0.95)
        p_right = arena.pt(0.81, -0.14)

        arena.left_paddle.move_to(arena.pt(-0.86, -0.06))
        arena.right_paddle.move_to(arena.pt(0.86, -0.34))
        arena.ball.move_to(p_left)

        hook_q = caption_zone(
            "No rules. No teacher. Just pixels and a score — how does a machine learn?",
            color=YELLOW,
            size=24,
        )

        self.play(Write(title, run_time=0.80))
        self.play(
            FadeIn(arena.bg, run_time=0.45),
            Create(arena.top_rail, run_time=0.60),
            Create(arena.bot_rail, run_time=0.60),
            LaggedStart(
                FadeIn(arena.left_edge),
                FadeIn(arena.right_edge),
                Create(arena.net),
                FadeIn(arena.left_score),
                FadeIn(arena.right_score),
                DrawBorderThenFill(arena.left_paddle),
                DrawBorderThenFill(arena.right_paddle),
                GrowFromCenter(arena.ball),
                lag_ratio=0.08,
                run_time=0.80,
            ),
            FadeIn(hook_q, shift=UP * 0.16, run_time=0.70),
        )

        # =====================================================================
        # SLIDE 2 (loop=True): HYPNOTIC SEAMLESS PONG RALLY
        # =====================================================================
        self.next_slide(
            loop=True,
            notes=(
                "[Slides 1–2 · 0:00–0:20 · 24 words]\n"
                "Let's look at Reinforcement Learning through Atari Pong. "
                "Imagine teaching a machine to play from scratch, with zero rules given. "
                "How does it learn?"
            ),
        )

        comet = TracedPath(
            arena.ball.get_center,
            dissipating_time=0.35,
            stroke_color=YELLOW,
            stroke_width=3.2,
            stroke_opacity=[0.0, 0.85],
        )
        self.add(comet)

        self.play(
            Flash(p_left, color=C["neg"], line_length=0.14, flash_radius=0.08, run_time=0.20),
            arena.ball.animate.move_to(p_wall),
            arena.right_paddle.animate.move_to(arena.pt(0.86, -0.26)),
            run_time=leg_time(p_left, p_wall),
            rate_func=linear,
        )
        self.play(
            Flash(p_wall, color=WHITE, line_length=0.12, flash_radius=0.07, run_time=0.18),
            arena.ball.animate.move_to(p_right),
            arena.right_paddle.animate.move_to(arena.pt(0.86, -0.14)),
            run_time=leg_time(p_wall, p_right),
            rate_func=linear,
        )
        self.play(
            Flash(p_right, color=C["agent"], line_length=0.15, flash_radius=0.09, run_time=0.20),
            arena.ball.animate.move_to(p_left),
            arena.right_paddle.animate.move_to(arena.pt(0.86, -0.34)),
            run_time=leg_time(p_right, p_left, speed=5.0),
            rate_func=linear,
        )
        self.remove(comet)

        # =====================================================================
        # SLIDE 3: CAMERA ZOOM + DARK SPOTLIGHT + GEOMETRIC GHOST ACTION FAN
        # =====================================================================
        self.next_slide(
            notes=(
                "[Slide 3 · 0:20–0:34 · 17 words]\n"
                "First, our learner is the Agent. "
                "It only controls this blue paddle on the right: up, stay, or down."
            ),
        )

        p_center_left = arena.pt(-0.24, 0.06)
        p_agent_mid = arena.pt(0.86, 0.0)
        zoom_target = arena.pt(0.40, 0.0)

        self.play(
            FadeOut(hook_q, shift=DOWN * 0.14),
            arena.ball.animate.move_to(p_center_left),
            arena.right_paddle.animate.move_to(p_agent_mid),
            # Opacity Layering (Principle #2): aggressively dim non-agent elements
            arena.left_paddle.animate.set_opacity(DIM_OP),
            arena.left_score.animate.set_opacity(DIM_OP),
            arena.net.animate.set_opacity(DIM_OP),
            arena.left_edge.animate.set_opacity(DIM_OP),
            self.camera.frame.animate.scale(0.56).move_to(zoom_target),
            run_time=1.10,
            rate_func=smooth,
        )

        # Geometric Ghost Action Fan directly ON the paddle (Geometry Before Algebra!)
        paddle_box = SurroundingRectangle(
            arena.right_paddle,
            color=C["agent"],
            buff=0.11,
            stroke_width=2.5,
            corner_radius=0.06,
        ).set_z_index(10)

        ghost_dy = arena.right_paddle.height * 1.14
        ghost_up = arena.right_paddle.copy().shift(UP * ghost_dy).set_fill(C["pos"], opacity=0.24).set_stroke(C["pos"], width=1.6)
        ghost_down = arena.right_paddle.copy().shift(DOWN * ghost_dy).set_fill(BLUE_A, opacity=0.24).set_stroke(BLUE_A, width=1.6)

        arr_up = Arrow(
            paddle_box.get_top() + UP * 0.04,
            ghost_up.get_top() + UP * 0.14,
            buff=0,
            color=C["pos"],
            stroke_width=2.5,
            tip_length=0.14,
        ).shift(RIGHT * 0.28)
        lbl_up = mono("UP", size=12, color=C["pos"]).next_to(ghost_up, LEFT, buff=0.18)
        lbl_stay = mono("STAY", size=11, color=GREY_B).next_to(paddle_box, RIGHT, buff=0.16)

        arr_down = Arrow(
            paddle_box.get_bottom() + DOWN * 0.04,
            ghost_down.get_bottom() + DOWN * 0.14,
            buff=0,
            color=BLUE_A,
            stroke_width=2.5,
            tip_length=0.14,
        ).shift(RIGHT * 0.28)
        lbl_down = mono("DOWN", size=12, color=BLUE_A).next_to(ghost_down, LEFT, buff=0.18)

        agent_callout_title = serif("Agent", size=30, color=C["agent"]).set_z_index(12)
        agent_callout_sub = sans("Only controls\nthis paddle", size=14, color=GREY_A).set_z_index(12)
        agent_callout = VGroup(agent_callout_title, agent_callout_sub).arrange(DOWN, buff=0.07, aligned_edge=RIGHT)
        agent_callout.next_to(paddle_box, LEFT, buff=0.58)

        ghost_fan = VGroup(ghost_up, ghost_down, arr_up, arr_down, lbl_up, lbl_stay, lbl_down)

        self.play(
            Create(paddle_box),
            Write(agent_callout_title),
            FadeIn(agent_callout_sub, shift=UP * 0.06),
            LaggedStart(
                FadeIn(ghost_up, shift=UP * 0.10),
                GrowArrow(arr_up),
                FadeIn(lbl_up),
                FadeIn(lbl_stay),
                FadeIn(ghost_down, shift=DOWN * 0.10),
                GrowArrow(arr_down),
                FadeIn(lbl_down),
                lag_ratio=0.09,
            ),
            run_time=0.95,
        )
        # Brief live paddle test inside the zoom (up -> down -> stay)
        self.play(arena.right_paddle.animate.shift(UP * 0.26), run_time=0.35, rate_func=smooth)
        self.play(arena.right_paddle.animate.shift(DOWN * 0.52), run_time=0.45, rate_func=smooth)
        self.play(arena.right_paddle.animate.shift(UP * 0.26), run_time=0.35, rate_func=smooth)

        # =====================================================================
        # SLIDE 4: CONTINUOUS MORPHING INTO LUMINOUS ORBITAL NODES (DUAL_PANEL)
        # =====================================================================
        self.next_slide(
            notes=(
                "[Slide 4 · 0:34–0:48 · 19 words]\n"
                "Pulling back, that paddle is the Agent. "
                "Everything else—the ball, opponent, and game physics—is the Environment."
            ),
        )

        # Restore dimmed arena parts BEFORE zooming out so parent transform never overwrites them
        self.play(
            FadeOut(ghost_fan),
            FadeOut(agent_callout_sub, shift=DOWN * 0.06),
            arena.left_paddle.animate.set_opacity(0.92),
            arena.left_score.animate.set_opacity(1.0),
            arena.net.animate.set_opacity(0.45),
            arena.left_edge.animate.set_opacity(0.45),
            run_time=0.40,
        )

        t_loop = minimal_title("The Agent–Environment Loop", size=38)

        # Structured 2-column DUAL_PANEL grid shifted slightly UP to reserve bottom strip for Slide 6 timeline
        left_slot = Rectangle(width=4.65, height=3.50, stroke_opacity=0, fill_opacity=0)
        right_slot = Rectangle(width=7.25, height=3.50, stroke_opacity=0, fill_opacity=0)
        dual_slots = VGroup(left_slot, right_slot).arrange_in_grid(rows=1, cols=2, buff=0.55)
        if dual_slots.width > SAFE_W:
            dual_slots.scale_to_fit_width(SAFE_W)
        dual_slots.move_to(ORIGIN + UP * 0.28)

        arena_scale = left_slot.width / arena.bg.width
        arena_bundle = VGroup(arena, paddle_box, agent_callout_title)

        self.play(
            Restore(self.camera.frame),
            ReplacementTransform(title, t_loop),
            arena_bundle.animate.scale(arena_scale).move_to(left_slot.get_center()),
            run_time=1.05,
            rate_func=smooth,
        )
        title = t_loop

        # Luminous orbital stadium nodes inside right_slot
        loop_c = right_slot.get_center() + RIGHT * 0.12
        agent_node = make_orbital_node(
            "Agent",
            "Selects actions",
            stroke=C["agent"],
            fill=C["agent_fill"],
            width=2.80,
            height=0.98,
        ).move_to(loop_c + UP * 1.24)
        agent_node.set_z_index(10)

        env_node = make_orbital_node(
            "Environment",
            "Ball, opponent & physics",
            stroke=C["env"],
            fill=C["env_fill"],
            width=2.95,
            height=0.98,
        ).move_to(loop_c + DOWN * 1.20)
        env_node.set_z_index(10)

        # Morph paddle highlight + "Agent" smoothly along an arc into Agent orbital node
        self.play(
            ReplacementTransform(paddle_box, agent_node[1], path_arc=-PI / 6),
            ReplacementTransform(agent_callout_title, agent_node[2][0], path_arc=-PI / 6),
            FadeIn(agent_node[0]),
            run_time=0.95,
            rate_func=smooth,
        )
        self.play(FadeIn(agent_node[2][1], shift=UP * 0.06), run_time=0.30)

        # Trace luminous purple border around arena and morph into Environment orbital node
        env_trace = SurroundingRectangle(
            arena.bg,
            color=C["env"],
            buff=0.05,
            stroke_width=2.6,
            corner_radius=0.08,
        ).set_z_index(10)
        self.play(Create(env_trace), run_time=0.45)
        self.play(
            ReplacementTransform(env_trace, env_node[1], path_arc=PI / 7),
            FadeIn(env_node[0]),
            run_time=0.85,
            rate_func=smooth,
        )
        self.play(FadeIn(env_node[2], shift=UP * 0.06), run_time=0.30)

        cap_s4 = caption_zone(
            "The Agent chooses actions; everything else in the game is the Environment.",
            color=GREY_A,
            size=22,
        )
        self.play(FadeIn(cap_s4, shift=UP * 0.10), run_time=0.45)

        # =====================================================================
        # SLIDE 5: 3-CHANNEL ORBITAL FEEDBACK LOOP (STATE / ACTION / REWARD)
        # =====================================================================
        self.next_slide(
            notes=(
                "[Slide 5 · 0:48–1:12 · 35 words]\n"
                "They form a closed loop. The Environment sends a State, s_t—a processed screen. "
                "The Agent chooses an Action, a_t. "
                "Scoring gives +1, conceding gives −1, and other steps give 0."
            ),
        )

        cap_s5 = caption_zone(
            "Every step forms a closed loop: processed screen, action, and reward.",
            color=GREY_A,
            size=22,
        )
        self.play(ReplacementTransform(cap_s4, cap_s5), run_time=0.40)

        # Channel 1: State s_t (Outer left TEAL orbit)
        state_arc = CurvedArrow(
            start_point=env_node[1].get_left() + LEFT * 0.10,
            end_point=agent_node[1].get_left() + LEFT * 0.10,
            angle=-PI / 3.1,
            color=C["state"],
            stroke_width=3.2,
            tip_length=0.20,
        )
        state_lbl = VGroup(
            concept_with_sym("State", "s", "t", color=C["state"], size=22),
            sans("Processed screen", size=14, color=GREY_B),
        ).arrange(DOWN, buff=0.05, aligned_edge=RIGHT)
        state_lbl.next_to(state_arc, LEFT, buff=0.18)

        # Peel a glowing teal screen slice from the Pong arena into the State label
        screen_slice = SurroundingRectangle(
            arena.bg,
            color=C["state"],
            buff=0.03,
            stroke_width=2.6,
            fill_color=C["state_fill"],
            fill_opacity=0.24,
        ).set_z_index(12)
        state_frame = SurroundingRectangle(
            state_lbl,
            color=C["state"],
            buff=0.08,
            stroke_width=1.6,
            fill_color=C["state_fill"],
            fill_opacity=0.14,
            corner_radius=0.08,
        )
        self.play(FadeIn(screen_slice), run_time=0.25)
        self.play(
            ReplacementTransform(screen_slice, state_frame, path_arc=-PI / 8),
            Create(state_arc),
            FadeIn(state_lbl),
            run_time=0.80,
            rate_func=smooth,
        )
        self.play(FadeOut(state_frame), run_time=0.22)

        # Channel 2: Action a_t (Outer right BLUE orbit)
        action_arc = CurvedArrow(
            start_point=agent_node[1].get_right() + RIGHT * 0.10,
            end_point=env_node[1].get_right() + RIGHT * 0.10,
            angle=-PI / 3.1,
            color=C["agent"],
            stroke_width=3.2,
            tip_length=0.20,
        )
        action_lbl = VGroup(
            concept_with_sym("Action", "a", "t", color=C["agent"], size=22),
            sans("UP · STAY · DOWN", size=13, color=GREY_B),
        ).arrange(DOWN, buff=0.05, aligned_edge=LEFT)
        action_lbl.next_to(action_arc, RIGHT, buff=0.18)

        up_hint = Arrow(
            arena.right_paddle.get_top() + UP * 0.02,
            arena.right_paddle.get_top() + UP * 0.34,
            buff=0,
            color=C["pos"],
            stroke_width=3.0,
            tip_length=0.13,
        )
        self.play(
            Create(action_arc, run_time=0.70),
            FadeIn(action_lbl, shift=LEFT * 0.10, run_time=0.55),
            FadeIn(up_hint),
        )
        self.play(
            arena.right_paddle.animate.move_to(arena.pt(0.86, 0.34)),
            up_hint.animate.shift(UP * 0.18),
            run_time=0.55,
            rate_func=smooth,
        )
        self.play(FadeOut(up_hint), run_time=0.20)

        # Channel 3: Reward r_t (Dedicated GOLDEN inner orbit rising through the center)
        reward_arrow = Arrow(
            start=env_node[1].get_top() + LEFT * 0.62 + UP * 0.08,
            end=agent_node[1].get_bottom() + LEFT * 0.62 + DOWN * 0.08,
            buff=0.02,
            color=C["reward"],
            stroke_width=3.2,
            tip_length=0.19,
        )
        reward_vals = VGroup(
            mono("+1", size=16, color=C["pos"]),
            mono("/", size=14, color=GREY_C),
            mono("0", size=16, color=GREY_B),
            mono("/", size=14, color=GREY_C),
            mono("−1", size=16, color=C["neg"]),
        ).arrange(RIGHT, buff=0.06)
        reward_lbl = VGroup(
            concept_with_sym("Reward", "r", "t", color=C["reward"], size=22),
            reward_vals,
        ).arrange(DOWN, buff=0.05, aligned_edge=LEFT)
        reward_lbl.next_to(reward_arrow, RIGHT, buff=0.18)

        self.play(
            GrowArrow(reward_arrow, run_time=0.65),
            FadeIn(reward_lbl, shift=UP * 0.10, run_time=0.55),
        )
        # Pulse all 3 channels in sequence to show a living loop
        self.play(
            ShowPassingFlash(state_arc.copy().set_stroke(TEAL_A, width=6.0), time_width=0.45, run_time=0.55),
            ShowPassingFlash(action_arc.copy().set_stroke(BLUE_A, width=6.0), time_width=0.45, run_time=0.55),
            ShowPassingFlash(reward_arrow.copy().set_stroke(WHITE, width=6.0), time_width=0.50, run_time=0.55),
        )

        # =====================================================================
        # SLIDE 6: LIVE RALLY ROLLOUT -> REWARD TIMELINE -> RETURN EQUATION G
        # =====================================================================
        self.next_slide(
            notes=(
                "[Slide 6 · 1:12–1:30 · 28 words]\n"
                "Watch one rally live. The Agent strikes, beats the opponent, and earns +1. "
                "Its goal is the sum of future rewards: G = r_1 + r_2 + r_3."
            ),
        )

        self.play(FadeOut(cap_s5, shift=DOWN * 0.10), run_time=0.30)

        # Build bottom 2-part strip: Left = Impulse Reward Timeline; Right = Return Equation G
        tl_line = Arrow(LEFT * 1.9, RIGHT * 2.1, buff=0, color=GREY_B, stroke_width=2.0, tip_length=0.15)
        tl_title = sans("Reward timeline", size=14, color=GREY_B).next_to(tl_line, DOWN, buff=0.42)
        tick_xs = [-1.35, -0.35, 0.65, 1.45]
        tick_names = ["t=1", "t=2", "t=3", "…"]
        tl_ticks = VGroup()
        for tx, tname in zip(tick_xs, tick_names):
            if tname != "…":
                tk = Line(UP * 0.06, DOWN * 0.06, stroke_color=GREY_B, stroke_width=1.6).move_to(RIGHT * tx)
                tl_ticks.add(tk)
            lbl = mono(tname, size=12, color=GREY_B).move_to(RIGHT * tx + DOWN * 0.22)
            tl_ticks.add(lbl)
        timeline_base = VGroup(tl_line, tl_ticks, tl_title)

        # Return equation group
        eq_goal = serif("Goal:", size=23, color=GREY_A)
        eq_G = math_markup("<i>G</i>  =", size=27, color=C["reward"])
        eq_r1 = math_var("r", sub="1", size=27, color=C["reward"])
        eq_plus2 = math_markup("+", size=25, color=GREY_A)
        eq_r2 = math_var("r", sub="2", size=27, color=C["reward"])
        eq_plus3 = math_markup("+", size=25, color=GREY_A)
        eq_r3 = math_var("r", sub="3", size=27, color=C["reward"])
        eq_dots = math_markup("+  …", size=25, color=GREY_A)

        eq_p2 = VGroup(eq_plus2, eq_r2).arrange(RIGHT, buff=0.14)
        eq_p3 = VGroup(eq_plus3, eq_r3, eq_dots).arrange(RIGHT, buff=0.14)
        eq_terms = VGroup(eq_G, eq_r1, eq_p2, eq_p3).arrange(RIGHT, buff=0.18)
        eq_terms.next_to(eq_goal, RIGHT, buff=0.26)
        for p in (eq_G, eq_r1, eq_r2, eq_r3):
            p.align_to(eq_goal, UP).shift(DOWN * 0.02)
        for s in (eq_plus2, eq_plus3, eq_dots):
            s.match_y(eq_G)
        eq_row = VGroup(eq_goal, eq_terms)

        bottom_strip = VGroup(timeline_base, eq_row).arrange(RIGHT, buff=0.95)
        if bottom_strip.width > SAFE_W:
            bottom_strip.scale_to_fit_width(SAFE_W)
        bottom_strip.move_to(ORIGIN).to_edge(DOWN, buff=0.52)

        # Compute exact world anchors for the 3 timeline impulses AFTER positioning bottom_strip
        tl_origin_x = tl_line.get_left()[0]
        tl_scale = tl_line.width / 4.0
        t1_pos = np.array([tl_origin_x + 0.55 * tl_scale, tl_line.get_y(), 0.0])
        t2_pos = np.array([tl_origin_x + 1.55 * tl_scale, tl_line.get_y(), 0.0])
        t3_pos = np.array([tl_origin_x + 2.55 * tl_scale, tl_line.get_y(), 0.0])

        spike1 = Rectangle(width=0.22, height=0.68, fill_color=C["pos"], fill_opacity=0.88, stroke_color=C["pos"], stroke_width=1.8)
        spike1.move_to(t1_pos + UP * (spike1.height / 2))
        spike1_lbl = mono("+1", size=14, color=C["pos"]).next_to(spike1, UP, buff=0.06)

        dot2 = Dot(t2_pos, radius=0.075, color=GREY_A)
        dot2_lbl = mono("0", size=14, color=GREY_B).next_to(dot2, UP, buff=0.10)

        spike3 = Rectangle(width=0.22, height=0.68, fill_color=C["pos"], fill_opacity=0.88, stroke_color=C["pos"], stroke_width=1.8)
        spike3.move_to(t3_pos + UP * (spike3.height / 2))
        spike3_lbl = mono("+1", size=14, color=C["pos"]).next_to(spike3, UP, buff=0.06)

        self.play(GrowArrow(tl_line), FadeIn(tl_ticks), FadeIn(tl_title), run_time=0.55)

        trail2 = TracedPath(
            arena.ball.get_center,
            dissipating_time=0.30,
            stroke_color=YELLOW,
            stroke_width=2.4,
            stroke_opacity=[0, 0.78],
        )
        self.add(trail2)

        # Rally 1: State pulse -> Action pulse -> Strike -> Score 0 -> 1 -> +1 lands on timeline t=1!
        self.play(
            ShowPassingFlash(state_arc.copy().set_stroke(TEAL_A, width=6.5), time_width=0.45, run_time=0.65),
            arena.ball.animate.move_to(arena.pt(0.81, 0.28)),
            run_time=0.65,
            rate_func=linear,
        )
        self.play(
            Indicate(agent_node[1], color=BLUE_A, scale_factor=1.05),
            ShowPassingFlash(action_arc.copy().set_stroke(BLUE_A, width=6.5), time_width=0.45, run_time=0.60),
            arena.right_paddle.animate.move_to(arena.pt(0.86, 0.28)),
            run_time=0.60,
        )
        self.play(
            Flash(arena.ball.get_center(), color=C["agent"], line_length=0.13, flash_radius=0.08, run_time=0.18),
            arena.ball.animate.move_to(arena.pt(-0.95, 0.56)),
            arena.left_paddle.animate.move_to(arena.pt(-0.86, -0.14)),
            run_time=0.72,
            rate_func=linear,
        )

        score_1 = arena.make_score("right", 1)
        pop_plus1 = mono("+1", size=30, color=C["pos"]).move_to(arena.pt(0.0, 0.12)).set_z_index(14)

        self.play(
            Transform(arena.right_score, score_1),
            FadeIn(pop_plus1, scale=1.25),
            ShowPassingFlash(reward_arrow.copy().set_stroke(WHITE, width=6.5), time_width=0.55, run_time=0.75),
            Indicate(reward_lbl[0], color=YELLOW, scale_factor=1.10),
            run_time=0.75,
        )
        # +1 physically lands on t=1 as a green impulse spike!
        self.play(
            ReplacementTransform(pop_plus1, spike1_lbl, path_arc=-PI / 5),
            GrowFromEdge(spike1, DOWN),
            run_time=0.75,
            rate_func=smooth,
        )
        self.remove(trail2)
        arena.ball.move_to(arena.pt(0.0, 0.0))

        # Rally 2: mid-rally return (r_2 = 0) then next point (r_3 = +1)
        self.play(
            ShowPassingFlash(state_arc.copy().set_stroke(TEAL_A, width=6.0), time_width=0.45, run_time=0.50),
            arena.ball.animate.move_to(arena.pt(0.81, -0.30)),
            arena.right_paddle.animate.move_to(arena.pt(0.86, -0.30)),
            run_time=0.55,
            rate_func=linear,
        )
        self.play(
            Flash(arena.ball.get_center(), color=C["agent"], line_length=0.12, flash_radius=0.07, run_time=0.16),
            arena.ball.animate.move_to(arena.pt(-0.55, 0.14)),
            arena.left_paddle.animate.move_to(arena.pt(-0.86, 0.10)),
            GrowFromCenter(dot2),
            FadeIn(dot2_lbl, shift=UP * 0.06),
            run_time=0.60,
        )
        self.play(
            GrowFromEdge(spike3, DOWN),
            FadeIn(spike3_lbl, shift=UP * 0.06),
            run_time=0.45,
        )

        # Geometry Before Algebra: timeline spikes morph directly into G = r_1 + r_2 + r_3 + ...
        self.play(FadeIn(eq_goal, shift=UP * 0.08), Write(eq_G), run_time=0.50)
        self.play(
            TransformFromCopy(spike1, eq_r1, path_arc=-PI / 7),
            run_time=0.65,
            rate_func=smooth,
        )
        self.play(
            Write(eq_plus2),
            TransformFromCopy(dot2, eq_r2, path_arc=-PI / 7),
            run_time=0.60,
            rate_func=smooth,
        )
        self.play(
            Write(eq_plus3),
            TransformFromCopy(spike3, eq_r3, path_arc=-PI / 7),
            Write(eq_dots),
            run_time=0.65,
            rate_func=smooth,
        )
        self.play(Circumscribe(eq_terms, color=YELLOW, time_width=1.4, run_time=0.80))
        self.wait(0.25)

        # =====================================================================
        # SLIDE 7: LINKED DUAL PANEL + ValueTracker(γ) TWO-STAGE SWEEP
        #          1.00 -> 0.97 (myopic collapse!) -> 0.99 (sweet spot!)
        # =====================================================================
        self.next_slide(
            notes=(
                "[Slide 7 · 1:30–2:00 · 40 words]\n"
                "Wait: should a point now and a point 200 decisions later count the same? "
                "Nearer rewards are more certain, so we shrink future weight by 0.99 each step—"
                "from 1.00 down to 0.13. That is discount factor gamma, 0.99."
            ),
        )

        orbital_all = VGroup(
            agent_node,
            env_node,
            state_arc,
            state_lbl,
            action_arc,
            action_lbl,
            reward_arrow,
            reward_lbl,
        )
        timeline_all = VGroup(timeline_base, spike1, spike1_lbl, dot2, dot2_lbl, spike3, spike3_lbl)

        t_disc = minimal_title("Should Every Future +1 Count Equally?", color=YELLOW, size=36)

        # Keep eq_row as Persistent Context anchored at the bottom!
        self.play(
            FadeOut(arena, shift=LEFT * 0.30),
            FadeOut(orbital_all, shift=RIGHT * 0.30),
            FadeOut(timeline_all, shift=DOWN * 0.20),
            eq_row.animate.move_to(ORIGIN + DOWN * 3.16),
            ReplacementTransform(title, t_disc),
            run_time=0.80,
            rate_func=smooth,
        )
        title = t_disc

        # Shared ValueTracker driving Slider + Left Exponential Curve + Right 4 Pillars!
        gamma = ValueTracker(1.00)

        # Top Centered Interactive Slider (Catalog #20) — Visual First (no symbol γ yet!)
        s_min, s_max = 0.96, 1.00
        slider_track = Line(LEFT * 2.1, RIGHT * 2.1, stroke_color=GREY_B, stroke_width=3.2)
        slider_track.move_to(UP * 2.02)
        s_lbl_l = mono("0.96", size=13, color=GREY_C).next_to(slider_track, LEFT, buff=0.14)
        s_lbl_r = mono("1.00", size=13, color=GREY_C).next_to(slider_track, RIGHT, buff=0.14)

        def s_pt(v: float) -> np.ndarray:
            frac = float(np.clip((v - s_min) / (s_max - s_min), 0.0, 1.0))
            return slider_track.point_from_proportion(frac)

        slider_handle = always_redraw(
            lambda: Triangle(fill_color=YELLOW, fill_opacity=1.0, stroke_color=YELLOW, stroke_width=1.0)
            .scale(0.11)
            .rotate(PI)
            .move_to(s_pt(gamma.get_value()) + UP * 0.13)
        )
        slider_readout = always_redraw(
            lambda: mono(f"weight kept per decision = {gamma.get_value():.2f}", size=17, color=YELLOW)
            .next_to(slider_track, UP, buff=0.34)
        )

        # Structured 2-column Linked Dual Panel below slider
        p7_l = Rectangle(width=5.85, height=3.45, stroke_opacity=0, fill_opacity=0)
        p7_r = Rectangle(width=5.85, height=3.45, stroke_opacity=0, fill_opacity=0)
        p7_grid = VGroup(p7_l, p7_r).arrange_in_grid(rows=1, cols=2, buff=0.70)
        if p7_grid.width > SAFE_W:
            p7_grid.scale_to_fit_width(SAFE_W)
        p7_grid.move_to(ORIGIN + DOWN * 0.42)

        # Left Panel: Continuous Decay Curve w(k) = gamma^k
        axes = Axes(
            x_range=[0, 210, 50],
            y_range=[0, 1.15, 0.25],
            x_length=5.0,
            y_length=2.45,
            tips=False,
            axis_config={"color": GREY_B, "stroke_width": 1.8, "include_ticks": True, "tick_size": 0.06},
        ).move_to(p7_l.get_center() + RIGHT * 0.16 + DOWN * 0.05)

        x_ticks = VGroup(
            *[mono(str(x), size=12, color=GREY_B).next_to(axes.c2p(x, 0), DOWN, buff=0.12) for x in (0, 50, 100, 150, 200)]
        )
        y_ticks = VGroup(
            *[mono(t, size=12, color=GREY_B).next_to(axes.c2p(0, y), LEFT, buff=0.12) for y, t in ((0.0, "0.0"), (0.5, "0.5"), (1.0, "1.0"))]
        )
        x_cap = sans("Decision delay k", size=14, color=GREY_A).next_to(x_ticks, DOWN, buff=0.10)
        y_cap = sans("Weight", size=14, color=GREY_A).next_to(axes.y_axis.get_top(), UP, buff=0.10)

        ref_flat = DashedLine(
            axes.c2p(0, 1.0),
            axes.c2p(205, 1.0),
            color=GREY_C,
            stroke_width=1.2,
            stroke_opacity=0.42,
            dash_length=0.10,
        )

        # Exact Codex M6 decision delays: 0, +1, +50, +200
        delays = [
            (0, "0"),
            (1, "+1"),
            (50, "+50"),
            (200, "+200"),
        ]

        def weight_color(w: float) -> str:
            if w > 0.85:
                return C["pos"]
            if w > 0.35:
                return YELLOW
            return C["agent"]

        decay_curve = always_redraw(
            lambda: axes.plot(
                lambda k: gamma.get_value() ** k,
                x_range=[0, 200],
                color=YELLOW,
                stroke_width=3.4,
            )
        )
        decay_area = always_redraw(
            lambda: axes.get_area(
                axes.plot(lambda k: gamma.get_value() ** k, x_range=[0, 200]),
                x_range=[0, 200],
                color=YELLOW,
                opacity=0.16,
            )
        )
        curve_markers = always_redraw(
            lambda: VGroup(
                *[
                    VGroup(
                        DashedLine(
                            axes.c2p(k, 0),
                            axes.c2p(k, gamma.get_value() ** k),
                            color=weight_color(gamma.get_value() ** k),
                            stroke_width=1.4,
                            stroke_opacity=0.55,
                            dash_length=0.07,
                        ),
                        Dot(
                            axes.c2p(k, gamma.get_value() ** k),
                            radius=0.078,
                            color=weight_color(gamma.get_value() ** k),
                            stroke_color=WHITE,
                            stroke_width=1.0,
                        ),
                    )
                    for k, _ in delays
                ]
            )
        )

        # Right Panel: 4 Linked Concrete Reward Pillars on identical floor baseline
        bar_w = 0.84
        max_h = 2.45
        ghosts = VGroup(
            *[
                RoundedRectangle(
                    corner_radius=0.06,
                    width=bar_w,
                    height=max_h,
                    stroke_color=GREY_C,
                    stroke_width=1.3,
                    stroke_opacity=0.32,
                    fill_opacity=0.0,
                )
                for _ in delays
            ]
        ).arrange_in_grid(rows=1, cols=4, buff=0.52)
        ghosts.move_to(p7_r.get_center())
        ghosts.shift(UP * (axes.c2p(0, 0)[1] - ghosts.get_bottom()[1]))

        floor_line = Line(
            ghosts[0].get_bottom() + LEFT * 0.35,
            ghosts[-1].get_bottom() + RIGHT * 0.35,
            stroke_color=GREY_B,
            stroke_width=1.8,
        )
        delay_lbls = VGroup(
            *[mono(lbl, size=14, color=GREY_A).next_to(g.get_bottom(), DOWN, buff=0.14) for g, (_, lbl) in zip(ghosts, delays)]
        )
        r_cap = sans("Decision delay k (decisions)", size=14, color=GREY_A).next_to(delay_lbls, DOWN, buff=0.10)

        def make_live_pillars() -> VGroup:
            gv = gamma.get_value()
            out = VGroup()
            for g, (k, _) in zip(ghosts, delays):
                w = gv ** k
                h = max(0.06, max_h * w)
                col = weight_color(w)
                bar = RoundedRectangle(
                    corner_radius=0.05 if h >= 0.20 else 0.02,
                    width=bar_w,
                    height=h,
                    stroke_color=col,
                    stroke_width=2.0,
                    fill_color=col,
                    fill_opacity=0.80,
                )
                bar.move_to(g.get_bottom() + UP * (h / 2))
                val_txt = mono(f"{w:.2f}", size=16, color=col).next_to(bar, UP, buff=0.10)
                out.add(VGroup(bar, val_txt))
            return out

        live_pillars = always_redraw(make_live_pillars)

        # Reveal flat baseline at 1.00
        self.play(
            Create(slider_track),
            FadeIn(s_lbl_l),
            FadeIn(s_lbl_r),
            FadeIn(slider_handle),
            FadeIn(slider_readout),
            Create(axes, run_time=0.65),
            FadeIn(x_ticks),
            FadeIn(y_ticks),
            FadeIn(x_cap),
            FadeIn(y_cap),
            Create(ref_flat),
            Create(floor_line),
            LaggedStart(*[FadeIn(g) for g in ghosts], lag_ratio=0.07),
            FadeIn(delay_lbls),
            FadeIn(r_cap),
            run_time=0.90,
        )
        self.add(decay_area, decay_curve, curve_markers, live_pillars)
        self.wait(0.45, frozen_frame=False)

        # Bret Victor Parameter Manipulation: plunge to 0.97 (myopic!) then lift to 0.99!
        self.play(gamma.animate.set_value(0.97), run_time=1.10, rate_func=smooth)
        self.wait(0.25, frozen_frame=False)
        self.play(gamma.animate.set_value(0.99), run_time=1.05, rate_func=smooth)
        self.wait(0.35, frozen_frame=False)

        # Freeze dynamic updaters cleanly before introducing the symbol γ = 0.99
        for dyn in (slider_readout, slider_handle, decay_area, decay_curve, curve_markers, live_pillars):
            dyn.clear_updaters()

        # Visual First, Symbol Second: NOW name γ = 0.99!
        gamma_badge = VGroup(
            serif("Discount factor ", size=21, color=GREY_A),
            math_markup("<i>γ</i> = 0.99", size=23, color=YELLOW),
        ).arrange(RIGHT, buff=0.08)
        gamma_badge.move_to(slider_readout.get_center() + UP * 0.04)

        # Target discounted return equation
        d_goal = serif("Discounted return:", size=23, color=GREY_A)
        d_G = math_markup("<i>G</i>  =", size=27, color=C["reward"])
        d_r1 = math_var("r", sub="1", size=27, color=C["reward"])
        d_p2 = math_markup("+", size=25, color=GREY_A)
        d_g1 = math_markup("<i>γ</i>", size=27, color=YELLOW)
        d_r2 = math_var("r", sub="2", size=27, color=C["reward"])
        d_p3 = math_markup("+", size=25, color=GREY_A)
        d_g2 = math_var("γ", sup="2", size=27, color=YELLOW)
        d_r3 = math_var("r", sub="3", size=27, color=C["reward"])
        d_dots = math_markup("+  …", size=25, color=GREY_A)

        d_t2 = VGroup(d_g1, d_r2).arrange(RIGHT, buff=0.06)
        d_t3 = VGroup(d_g2, d_r3).arrange(RIGHT, buff=0.06)
        d_terms = VGroup(d_G, d_r1, d_p2, d_t2, d_p3, d_t3, d_dots).arrange(RIGHT, buff=0.16)
        d_terms.next_to(d_goal, RIGHT, buff=0.28)
        for p in (d_G, d_r1, d_g1, d_r2, d_r3):
            p.align_to(d_goal, UP).shift(DOWN * 0.02)
        d_g2.align_to(d_r3, DOWN).shift(UP * 0.06)
        for s in (d_p2, d_p3, d_dots):
            s.match_y(d_G)
        d_row = VGroup(d_goal, d_terms).move_to(ORIGIN + DOWN * 3.16)

        self.play(ReplacementTransform(slider_readout, gamma_badge), run_time=0.55)
        self.play(
            ReplacementTransform(eq_goal, d_goal),
            ReplacementTransform(eq_G, d_G),
            ReplacementTransform(eq_r1, d_r1),
            ReplacementTransform(eq_plus2, d_p2),
            ReplacementTransform(eq_r2, d_r2),
            ReplacementTransform(eq_plus3, d_p3),
            ReplacementTransform(eq_r3, d_r3),
            ReplacementTransform(eq_dots, d_dots),
            TransformFromCopy(gamma_badge[1], d_g1, path_arc=-PI / 6),
            TransformFromCopy(gamma_badge[1], d_g2, path_arc=-PI / 6),
            run_time=1.00,
            rate_func=smooth,
        )
        self.play(
            Indicate(d_g1, color=YELLOW, scale_factor=1.24, run_time=0.65),
            Indicate(d_g2, color=YELLOW, scale_factor=1.24, run_time=0.65),
            Circumscribe(gamma_badge[1], color=YELLOW, buff=0.07, run_time=0.75),
        )
        self.wait(0.25)

        # =====================================================================
        # SLIDE 8: TRUTH VS ILLUSION + STRIKETHROUGH + 7x7 HEATMAP -> DQN
        # =====================================================================
        self.next_slide(
            notes=(
                "[Slide 8 · 2:00–2:15 · 27 words]\n"
                "One big catch: the Agent never sees clean coordinates—"
                "only an 84-by-84 grid of processed pixels. "
                "How do we map pixels to actions? Deep Q-Networks."
            ),
        )

        s7_all = VGroup(
            slider_track,
            s_lbl_l,
            s_lbl_r,
            slider_handle,
            gamma_badge,
            axes,
            x_ticks,
            y_ticks,
            x_cap,
            y_cap,
            ref_flat,
            decay_area,
            decay_curve,
            curve_markers,
            floor_line,
            ghosts,
            delay_lbls,
            r_cap,
            live_pillars,
            d_row,
        )

        t_px = minimal_title("The Catch: No Clean Coordinates", color=WHITE, size=38)

        # Structured 2-column layout: Left = What Humans See; Right = What Agent Sees (7x7 Heatmap)
        p8_l = Rectangle(width=4.85, height=3.60, stroke_opacity=0, fill_opacity=0)
        p8_r = Rectangle(width=6.35, height=3.60, stroke_opacity=0, fill_opacity=0)
        p8_grid = VGroup(p8_l, p8_r).arrange_in_grid(rows=1, cols=2, buff=0.85)
        if p8_grid.width > SAFE_W:
            p8_grid.scale_to_fit_width(SAFE_W)
        p8_grid.move_to(ORIGIN + UP * 0.16)

        arena.move_to(p8_l.get_center() + UP * 0.20)
        arena.ball.move_to(arena.pt(0.54, 0.04))
        arena.right_paddle.move_to(arena.pt(0.86, 0.02))

        human_head = sans("What humans see", size=16, color=GREY_A).next_to(arena.bg, UP, buff=0.18)

        # Catalog #19 Strikethrough for Conceptual Revision!
        coord_lie = mono("Clean (x, y) coordinates", size=17, color=GREY_B).next_to(arena.bg, DOWN, buff=0.28)
        strike = Line(
            coord_lie.get_left() + LEFT * 0.08,
            coord_lie.get_right() + RIGHT * 0.08,
            stroke_color=C["neg"],
            stroke_width=3.2,
        )
        coord_truth = mono("84 × 84 = 7,056 pixel values", size=17, color=C["state"]).next_to(coord_lie, DOWN, buff=0.14)

        self.play(
            FadeOut(s7_all, shift=DOWN * 0.22),
            ReplacementTransform(title, t_px),
            FadeIn(arena, shift=RIGHT * 0.25),
            FadeIn(human_head, shift=UP * 0.08),
            FadeIn(coord_lie, shift=UP * 0.08),
            run_time=0.80,
            rate_func=smooth,
        )
        title = t_px

        # Strike out the convenient illusion and reveal the raw 7,056 numbers
        self.play(Create(strike, run_time=0.45), coord_lie.animate.set_opacity(0.45))
        self.play(FadeIn(coord_truth, shift=UP * 0.08), run_time=0.45)

        zoom_box = SurroundingRectangle(
            VGroup(arena.ball, arena.right_paddle),
            color=C["state"],
            buff=0.13,
            stroke_width=2.6,
        )

        heatmap = make_pixel_heatmap(cell_size=0.40)
        hm_border = SurroundingRectangle(heatmap, color=C["state"], buff=0.025, stroke_width=2.2)
        px_brace = Brace(hm_border, RIGHT, color=C["state"], buff=0.16)
        px_dim = serif("Full frame:\n84 × 84\nprocessed", size=20, color=C["state"]).next_to(px_brace, RIGHT, buff=0.15)

        right_block = VGroup(heatmap, hm_border, px_brace, px_dim)
        right_block.move_to(p8_r.get_center() + UP * 0.05)

        agent_head = sans("What the Agent sees (7 × 7 zoomed crop)", size=16, color=C["state"]).next_to(
            hm_border, UP, buff=0.18
        )
        ramp = make_uint8_ramp(width=hm_border.width * 0.80).next_to(hm_border, DOWN, buff=0.18)

        ray_top = DashedLine(
            zoom_box.get_corner(UP + RIGHT),
            hm_border.get_corner(UP + LEFT),
            color=C["state"],
            stroke_width=1.8,
            dash_length=0.11,
        )
        ray_bot = DashedLine(
            zoom_box.get_corner(DOWN + RIGHT),
            hm_border.get_corner(DOWN + LEFT),
            color=C["state"],
            stroke_width=1.8,
            dash_length=0.11,
        )

        # Centered golden bridge into Clip 02 (DQN)
        b1 = serif("How do we turn 7,056 pixel values into", size=22, color=GREY_A)
        b_var = math_var("a", sub="t", size=25, color=C["agent"])
        b_q = serif("?", size=22, color=GREY_A)
        b_arr = serif("->", size=24, color=GREY_B)
        b_dqn = serif("Deep Q-Networks (DQN)", size=25, color=YELLOW)

        b_var.next_to(b1, RIGHT, buff=0.12).align_to(b1, UP)
        b_q.next_to(b_var, RIGHT, buff=0.06).align_to(b1, UP)
        b_arr.next_to(b_q, RIGHT, buff=0.26).match_y(b1)
        b_dqn.next_to(b_arr, RIGHT, buff=0.22).match_y(b1)
        bridge = VGroup(b1, b_var, b_q, b_arr, b_dqn)
        if bridge.width > 12.4:
            bridge.scale_to_fit_width(12.4)
        bridge.move_to(ORIGIN).to_edge(DOWN, buff=CAPTION_BUFF)

        self.play(Create(zoom_box), run_time=0.45)
        self.play(
            Create(ray_top),
            Create(ray_bot),
            TransformFromCopy(zoom_box, hm_border),
            FadeIn(agent_head, shift=UP * 0.08),
            run_time=0.70,
            rate_func=smooth,
        )
        self.play(
            LaggedStart(*[FadeIn(cell, scale=0.80) for cell in heatmap], lag_ratio=0.013),
            GrowFromCenter(px_brace),
            FadeIn(px_dim, shift=RIGHT * 0.10),
            FadeIn(ramp, shift=UP * 0.08),
            run_time=1.05,
        )
        self.play(FadeIn(bridge, shift=UP * 0.12), run_time=0.55)
        self.play(Circumscribe(b_dqn, color=YELLOW, buff=0.08, time_width=1.4, run_time=0.85))
        self.wait(0.25)
