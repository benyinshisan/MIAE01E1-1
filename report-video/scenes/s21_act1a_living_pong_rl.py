"""Act 1A · Living Pong RL Intuition (4 click-pauses, borderless 3b1b dark academic).

Designed for CS undergraduates — zero colored text boxes, persistent Living Pong stage:
  Beat 1: The RL feedback loop (State s_t, Action a_t, Reward r_t) synced live to Pong
  Beat 2: What the machine actually sees — 7x7 grayscale pixel zoom (no coordinates!)
  Beat 3: Why stack 4 frames? Single-frame ambiguity vs. 4-frame motion trail + formula morph
  Beat 4: From pixels to expected future reward — Q(s, a) formula highlight + live Q-bars
"""
from __future__ import annotations

import numpy as np
from manim import *
from manim_slides import Slide

BG_COLOR = "#0F1115"
COURT_BG = "#141821"
BORDER_COL = "#2A3040"
TEXT_MAIN = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
CYAN = "#58C4DD"
GOLD = "#E5B567"
GREEN = "#83C167"
RED = "#E06C75"
SLATE = "#64748B"

FONT_SERIF = "Liberation Serif"
FONT_SANS = "Liberation Sans"
FONT_MONO = "Liberation Mono"


def mtex(markup: str, size: float = 28, color: str = TEXT_MAIN) -> MarkupText:
    """Crisp serif mathematical typography via Pango MarkupText."""
    return MarkupText(markup, font=FONT_SERIF, font_size=size, color=color)


class Act1aLivingPongRL(Slide):
    def construct(self) -> None:
        self.camera.background_color = ManimColor(BG_COLOR)

        # ---- Borderless 3b1b Header ----
        title = MarkupText(
            f"Act 1 · Teaching a Machine to Play <span foreground='{CYAN}'>Pong</span>",
            font=FONT_SERIF,
            font_size=34,
            color=TEXT_MAIN,
        ).to_edge(UP, buff=0.32)
        h_rule = Line(LEFT * 5.8, RIGHT * 5.8, stroke_width=1.2, color=BORDER_COL).next_to(title, DOWN, buff=0.14)
        accent_rule = Line(LEFT * 1.1, RIGHT * 1.1, stroke_width=2.6, color=CYAN).move_to(h_rule.get_center())

        # ---- Persistent Living Pong Court (Left) ----
        court_w, court_h = 5.6, 3.6
        court_center = LEFT * 3.55 + DOWN * 0.12
        court = Rectangle(
            width=court_w,
            height=court_h,
            fill_color=COURT_BG,
            fill_opacity=1.0,
            stroke_color=BORDER_COL,
            stroke_width=1.5,
        ).move_to(court_center)

        net = DashedLine(
            court.get_top() + DOWN * 0.14,
            court.get_bottom() + UP * 0.14,
            dash_length=0.12,
            dashed_ratio=0.45,
            stroke_width=1.3,
            color=BORDER_COL,
        )

        lbl_left = Text("Built-in Opponent", font=FONT_MONO, font_size=14, color=TEXT_MUTED)
        lbl_left.next_to(court, UP, buff=0.14).align_to(court, LEFT)
        lbl_right = Text("RL Agent (Right)", font=FONT_MONO, font_size=14, color=CYAN)
        lbl_right.next_to(court, UP, buff=0.14).align_to(court, RIGHT)

        score_l = Text("0", font=FONT_MONO, font_size=26, color=TEXT_MUTED).move_to(court_center + LEFT * 0.85 + UP * 1.28)
        score_r = Text("0", font=FONT_MONO, font_size=26, color=CYAN).move_to(court_center + RIGHT * 0.85 + UP * 1.28)

        pad_l = Rectangle(width=0.11, height=0.72, fill_color=TEXT_MUTED, fill_opacity=0.85, stroke_width=0)
        pad_l.move_to(court_center + LEFT * 2.45 + DOWN * 0.25)

        pad_r = Rectangle(width=0.11, height=0.72, fill_color=CYAN, fill_opacity=0.95, stroke_width=0)
        pad_r.move_to(court_center + RIGHT * 2.45 + DOWN * 0.55)

        ball = Dot(point=court_center + LEFT * 1.9 + DOWN * 0.2, radius=0.085, color=GOLD)

        court_grp = VGroup(court, net, lbl_left, lbl_right, score_l, score_r, pad_l, pad_r, ball)

        # ---- BEAT 1: Borderless RL Loop synced to Living Pong ----
        rx = RIGHT * 3.25
        loop_title = Text("The Reinforcement Learning Loop", font=FONT_SERIF, font_size=24, color=TEXT_MAIN)
        loop_title.move_to(rx + UP * 1.75)

        # Pure typographic nodes (no heavy colored boxes!)
        node_agent = VGroup(
            Text("Agent", font=FONT_SERIF, font_size=28, color=CYAN),
            Text("picks a paddle move", font=FONT_SANS, font_size=13.5, color=TEXT_MUTED),
        ).arrange(DOWN, buff=0.06).move_to(rx + UP * 0.82)

        node_env = VGroup(
            Text("Pong Environment", font=FONT_SERIF, font_size=26, color=TEXT_MAIN),
            Text("updates ball & score", font=FONT_SANS, font_size=13.5, color=TEXT_MUTED),
        ).arrange(DOWN, buff=0.06).move_to(rx + DOWN * 1.38)

        arr_state = CurvedArrow(
            node_env.get_left() + LEFT * 0.25 + UP * 0.12,
            node_agent.get_left() + LEFT * 0.45 + DOWN * 0.12,
            angle=-0.50,
            color=CYAN,
            stroke_width=2.2,
            tip_length=0.18,
        )
        arr_action = CurvedArrow(
            node_agent.get_right() + RIGHT * 0.55 + DOWN * 0.12,
            node_env.get_right() + RIGHT * 0.25 + UP * 0.12,
            angle=-0.50,
            color=GOLD,
            stroke_width=2.2,
            tip_length=0.18,
        )
        arr_reward = Arrow(
            node_env.get_top() + LEFT * 0.35 + UP * 0.08,
            node_agent.get_bottom() + LEFT * 0.35 + DOWN * 0.08,
            buff=0.08,
            color=GREEN,
            stroke_width=2.2,
            max_tip_length_to_length_ratio=0.16,
        )

        lbl_state = VGroup(
            mtex("<i>s</i><sub>t</sub>", 28, CYAN),
            Text("screen", font=FONT_SANS, font_size=13, color=TEXT_MUTED),
        ).arrange(DOWN, buff=0.04).next_to(arr_state, LEFT, buff=0.18)

        lbl_action = VGroup(
            mtex("<i>a</i><sub>t</sub>", 28, GOLD),
            Text("UP / STAY / DOWN", font=FONT_MONO, font_size=11.5, color=TEXT_MUTED),
        ).arrange(DOWN, buff=0.04).next_to(arr_action, RIGHT, buff=0.16)

        lbl_reward = VGroup(
            mtex("<i>r</i><sub>t</sub>", 26, GREEN),
            Text("+1 / 0 / −1", font=FONT_MONO, font_size=12.5, color=TEXT_MUTED),
        ).arrange(DOWN, buff=0.04).next_to(arr_reward, RIGHT, buff=0.12)

        beat1_right = VGroup(loop_title, node_agent, node_env, arr_state, arr_action, arr_reward, lbl_state, lbl_action, lbl_reward)

        caption_b1 = Text("No rules given — only trial, error, and score.", font=FONT_SERIF, slant=ITALIC, font_size=19, color=GOLD)
        caption_b1.to_edge(DOWN, buff=0.38)

        self.play(
            Write(title),
            Create(h_rule),
            Create(accent_rule),
            FadeIn(court_grp, shift=UP * 0.1),
            FadeIn(beat1_right, shift=UP * 0.1),
            run_time=1.0,
            rate_func=smooth,
        )

        # Live synced rally: ball comes right -> Agent moves UP -> hits -> scores +1!
        self.play(
            ball.animate.move_to(court_center + RIGHT * 2.32 + UP * 0.45),
            pad_r.animate.move_to(court_center + RIGHT * 2.45 + UP * 0.45),
            Indicate(lbl_action, color=GOLD, scale_factor=1.18),
            run_time=0.95,
            rate_func=smooth,
        )
        score_r_1 = Text("1", font=FONT_MONO, font_size=26, color=GREEN).move_to(score_r.get_center())
        self.play(
            ball.animate.move_to(court_center + LEFT * 2.75 + UP * 0.95),
            pad_l.animate.move_to(court_center + LEFT * 2.45 + DOWN * 0.15),
            Transform(score_r, score_r_1),
            Indicate(lbl_reward, color=GREEN, scale_factor=1.22),
            FadeIn(caption_b1, shift=UP * 0.08),
            run_time=0.95,
            rate_func=smooth,
        )
        self.next_slide()

        # ---- BEAT 2: What the Machine Actually Sees (7x7 Pixel Grid) ----
        ball_pos_b2 = court_center + RIGHT * 1.45 + UP * 0.15
        pad_r_pos_b2 = court_center + RIGHT * 2.45 + UP * 0.15
        crop_box = Rectangle(
            width=1.45, height=1.25, stroke_color=CYAN, stroke_width=2.0, fill_opacity=0.06, fill_color=CYAN
        ).move_to(court_center + RIGHT * 1.92 + UP * 0.15)

        pixel_title = Text("What the Agent Actually Sees", font=FONT_SERIF, font_size=24, color=TEXT_MAIN)
        pixel_title.move_to(rx + UP * 1.78)
        pixel_sub = Text("No (x, y) coordinates — only an 84×84 grayscale grid", font=FONT_SANS, font_size=14, color=TEXT_MUTED)
        pixel_sub.next_to(pixel_title, DOWN, buff=0.1)

        grid_vals = [
            [0,   0,   0,   0, 0,   0, 0],
            [0,   0,   0,   0, 0, 185, 0],
            [0, 236, 236,   0, 0, 210, 0],
            [0, 236, 236,   0, 0, 210, 0],
            [0,   0,   0,   0, 0, 210, 0],
            [0,   0,   0,   0, 0, 185, 0],
            [0,   0,   0,   0, 0,   0, 0],
        ]
        cell_sz = 0.42
        grid_grp = VGroup()
        for r in range(7):
            for c in range(7):
                v = grid_vals[r][c]
                if v == 236:
                    fc, fo, tc = GOLD, 0.85, BG_COLOR
                elif v >= 180:
                    fc, fo, tc = CYAN, 0.72, BG_COLOR
                else:
                    fc, fo, tc = COURT_BG, 1.0, SLATE
                sq = Square(side_length=cell_sz, fill_color=fc, fill_opacity=fo, stroke_color=BORDER_COL, stroke_width=0.9)
                sq.move_to(rx + DOWN * 0.22 + RIGHT * (c - 3) * cell_sz + DOWN * (r - 3) * cell_sz)
                num = Text(str(v), font=FONT_MONO, font_size=10.5, color=tc).move_to(sq.get_center())
                grid_grp.add(VGroup(sq, num))

        z_top = DashedLine(crop_box.get_corner(UR), grid_grp.get_corner(UL), dash_length=0.1, color=CYAN, stroke_width=1.4, stroke_opacity=0.65)
        z_bot = DashedLine(crop_box.get_corner(DR), grid_grp.get_corner(DL), dash_length=0.1, color=CYAN, stroke_width=1.4, stroke_opacity=0.65)

        formula_b2 = mtex(
            f"<span foreground='{CYAN}'><i>s</i><sub>t</sub> ∈ {{0, …, 255}}<sup>84×84</sup></span>"
            f"   ⟶   "
            f"<span foreground='{GOLD}'><i>a</i><sub>t</sub> ∈ {{UP, STAY, DOWN}}</span>",
            size=22,
        ).to_edge(DOWN, buff=0.36)

        self.play(
            FadeOut(beat1_right),
            FadeOut(caption_b1),
            ball.animate.move_to(ball_pos_b2),
            pad_r.animate.move_to(pad_r_pos_b2),
            Create(crop_box),
            run_time=0.75,
            rate_func=smooth,
        )
        self.play(
            Create(z_top),
            Create(z_bot),
            FadeIn(pixel_title),
            FadeIn(pixel_sub),
            FadeIn(grid_grp, scale=0.92),
            Write(formula_b2),
            run_time=0.95,
            rate_func=smooth,
        )
        self.next_slide()

        # ---- BEAT 3: Why Stack 4 Frames? (Velocity Ambiguity -> Motion Trail) ----
        center_ball = court_center + UP * 0.18
        ambig_l = DashedLine(center_ball, center_ball + LEFT * 1.15 + DOWN * 0.45, dash_length=0.1, color=RED, stroke_width=2.2)
        ambig_r = DashedLine(center_ball, center_ball + RIGHT * 1.15 + UP * 0.45, dash_length=0.1, color=RED, stroke_width=2.2)
        q_mark = Text("?", font=FONT_SERIF, font_size=34, color=RED).next_to(center_ball, UP, buff=0.25)

        stack_title = Text("One Frame Has No Velocity", font=FONT_SERIF, font_size=24, color=TEXT_MAIN)
        stack_title.move_to(rx + UP * 1.75)

        stack_frames = VGroup()
        frame_labels = ["t-3", "t-2", "t-1", "t"]
        for i in range(4):
            f_rect = Rectangle(
                width=2.2, height=1.55,
                fill_color=COURT_BG, fill_opacity=0.88,
                stroke_color=CYAN if i == 3 else BORDER_COL,
                stroke_width=2.0 if i == 3 else 1.2,
            )
            offset = RIGHT * (i * 0.36 - 0.54) + DOWN * (i * 0.24 - 0.15)
            f_rect.move_to(rx + DOWN * 0.15 + offset)
            mb = Dot(
                f_rect.get_center() + LEFT * 0.55 + DOWN * 0.25 + RIGHT * (i * 0.36) + UP * (i * 0.16),
                radius=0.055,
                color=GOLD,
                fill_opacity=0.35 + 0.21 * i,
            )
            fl = Text(frame_labels[i], font=FONT_MONO, font_size=11, color=CYAN if i == 3 else TEXT_MUTED)
            fl.next_to(f_rect.get_corner(UL), DR, buff=0.08)
            stack_frames.add(VGroup(f_rect, mb, fl))

        ghosts = VGroup(*[
            Dot(
                center_ball + LEFT * (0.42 * (3 - i)) + DOWN * (0.16 * (3 - i)),
                radius=0.08,
                color=GOLD,
                fill_opacity=0.22 + 0.18 * i,
            )
            for i in range(3)
        ])
        vel_arrow = Arrow(
            center_ball + LEFT * 1.25 + DOWN * 0.48,
            center_ball + RIGHT * 0.55 + UP * 0.22,
            buff=0,
            color=GREEN,
            stroke_width=2.4,
            max_tip_length_to_length_ratio=0.14,
        )

        formula_b3 = mtex(
            f"<span foreground='{CYAN}'><i>s</i><sub>t</sub> ∈ ℝ<sup><span foreground='{GOLD}'><b>4</b></span>×84×84</sup></span>"
            f"   ⟶   "
            f"<span foreground='{GREEN}'>position + velocity</span>",
            size=23,
        ).to_edge(DOWN, buff=0.36)

        self.play(
            FadeOut(VGroup(crop_box, z_top, z_bot, pixel_title, pixel_sub, grid_grp)),
            ball.animate.move_to(center_ball),
            Create(ambig_l),
            Create(ambig_r),
            FadeIn(q_mark),
            FadeIn(stack_title),
            run_time=0.7,
            rate_func=smooth,
        )
        self.play(
            FadeOut(VGroup(ambig_l, ambig_r, q_mark)),
            FadeIn(ghosts),
            GrowArrow(vel_arrow),
            LaggedStart(*[FadeIn(sf, shift=RIGHT * 0.15) for sf in stack_frames], lag_ratio=0.18),
            Transform(formula_b2, formula_b3),
            run_time=1.05,
            rate_func=smooth,
        )
        self.next_slide()

        # ---- BEAT 4: Expected Future Reward Q(s, a) + Live Q-Bars ----
        q_title = Text("Scoring Each Action: Q(s, a)", font=FONT_SERIF, font_size=24, color=TEXT_MAIN)
        q_title.move_to(rx + UP * 1.78)

        q_formula = mtex(
            f"<span foreground='{CYAN}'><i>Q</i>(<i>s</i>, <i>a</i>)</span> = "
            f"𝔼[ <span foreground='{GREEN}'><i>r</i><sub>t</sub></span> + "
            f"<span foreground='{GOLD}'>γ</span><i>r</i><sub>t+1</sub> + "
            f"<span foreground='{GOLD}'>γ<sup>2</sup></span><i>r</i><sub>t+2</sub> + … ]",
            size=23,
        ).move_to(rx + UP * 1.05)

        actions = [("UP", 1.84, GREEN), ("STAY", 0.72, SLATE), ("DOWN", 0.35, SLATE)]
        bars_grp = VGroup()
        bar_rects = []
        base_y = 0.08
        for idx, (act_name, val, col) in enumerate(actions):
            y = base_y - idx * 0.62
            a_lbl = Text(act_name, font=FONT_MONO, font_size=16, color=TEXT_MAIN if idx == 0 else TEXT_MUTED)
            a_lbl.move_to(rx + LEFT * 1.85 + UP * y)
            bg_bar = Rectangle(width=2.6, height=0.26, fill_color=COURT_BG, fill_opacity=1.0, stroke_color=BORDER_COL, stroke_width=0.8)
            bg_bar.align_to(rx + LEFT * 1.15, LEFT).set_y(y)
            fg_w = max(0.08, 2.6 * (val / 2.2))
            fg_bar = Rectangle(width=fg_w, height=0.26, fill_color=col, fill_opacity=0.92, stroke_width=0)
            fg_bar.align_to(bg_bar, LEFT).set_y(y)
            v_lbl = Text(f"+{val:.2f}", font=FONT_MONO, font_size=15, color=col if idx == 0 else TEXT_MUTED)
            v_lbl.next_to(bg_bar, RIGHT, buff=0.18)
            bars_grp.add(VGroup(a_lbl, bg_bar, fg_bar, v_lbl))
            bar_rects.append(fg_bar)

        argmax_tex = mtex(
            f"<span foreground='{CYAN}'><i>a</i>* = argmax<sub><i>a</i></sub> <i>Q</i>(<i>s</i>, <i>a</i>)</span>"
            f"  =  "
            f"<span foreground='{GREEN}'><b>UP</b></span>",
            size=24,
        ).to_edge(DOWN, buff=0.36)

        self.play(
            FadeOut(VGroup(stack_title, stack_frames, ghosts, vel_arrow, formula_b2)),
            FadeIn(q_title),
            Write(q_formula),
            FadeIn(bars_grp, shift=UP * 0.1),
            run_time=0.95,
            rate_func=smooth,
        )
        self.play(
            ball.animate.move_to(court_center + RIGHT * 2.32 + UP * 0.72),
            pad_r.animate.move_to(court_center + RIGHT * 2.45 + UP * 0.72),
            Indicate(bar_rects[0], color=GREEN, scale_factor=1.06),
            Write(argmax_tex),
            run_time=1.0,
            rate_func=smooth,
        )
        self.wait(0.25)
