"""3Blue1Brown Master Style — Replay Buffer & uint8 RAM Flow (TokyoNight 1080p60).

Follows manim-3b1b-codeflow:
- 1-to-1 variable binding: buf, pos, idx, batch, x, ram_saved
- Circular ring buffer write + wrap-around (% 200,000)
- Discrete slot highlight + TransformFromCopy sampling into GPU batch + /255.0 cast
- Visual RAM comparison (22.0 GB float32 -> 5.6 GB uint8, ~4x saved)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

from manim import *

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from story_code_panel import REPLAY_LINES, CodePanel

BG_COLOR = "#0F1115"
PANEL_BG = "#141620"
PANEL_BD = "#3B4261"

TEAL_0 = "#243559"
TEAL_1 = "#2E4C80"
TEAL_2 = "#2F6C94"
TEAL_3 = "#2A858C"
TEAL_HI = "#256E5E"
TEAL_ACC = "#7DCFFF"
TEAL_DIM = "#202436"

C_WHITE = "#C0CAF5"
C_MUTED = "#7882A4"
C_GREEN = "#9ECE6A"
C_YELLOW = "#FFD447"
C_RED = "#F7768E"
C_PURPLE = "#BB9AF7"

SERIF = "Cambria"
MONO = "Consolas"

class ThreeB1BReplayBufferFlow(Scene):
    def construct(self):
        self.camera.background_color = BG_COLOR

        # ── Top-Left Title ───────────────────────────────────────────────
        title = MarkupText(
            "Circular <i>uint8</i> Replay Buffer  &amp;  GPU Cast",
            font=SERIF, font_size=26.5, color=C_WHITE,
        ).move_to([-2.70, 3.36, 0])

        subtitle = Text("Simplified excerpts · Sampling shown before the buffer wraps", font="Segoe UI", font_size=10.5, color=C_MUTED).move_to([-2.60, 2.90, 0])

        # ── Top-Right Code Block ─────────────────────────────────────────
        code = CodePanel("buffer.py | ReplayBuffer", REPLAY_LINES, (0, 2, 3, 6, 7, 11, 2))
        code.group.move_to([4.18, 2.02, 0])

        # ── Bottom-Right Mini Pong + 4x84x84 Frame Stack Capture ─────────
        pong_w, pong_h = 5.05, 2.15
        pong_c = np.array([4.18, -2.02, 0.0])
        pong_box = Rectangle(
            width=pong_w, height=pong_h,
            fill_color=PANEL_BG, fill_opacity=0.95,
            stroke_color=PANEL_BD, stroke_width=1.0,
        ).move_to(pong_c)
        net = DashedLine(
            pong_c + UP * (pong_h / 2 - 0.12),
            pong_c + DOWN * (pong_h / 2 - 0.12),
            dash_length=0.11, color=PANEL_BD, stroke_width=1.1,
        )
        opp_pad = Rectangle(width=0.10, height=0.46, fill_color="#565F89", fill_opacity=0.9, stroke_width=0).move_to(
            pong_c + LEFT * 2.10 + UP * 0.12
        )
        ai_pad = Rectangle(width=0.11, height=0.46, fill_color=TEAL_ACC, fill_opacity=1.0, stroke_width=0).move_to(
            pong_c + RIGHT * 2.10 + DOWN * 0.10
        )
        ball = Dot(pong_c + np.array([-0.25, 0.18, 0.0]), radius=0.068, color=C_WHITE)

        # 4 stacked uint8 mini frames floating in corner of pong_box
        stack_frames = VGroup()
        for k in range(4):
            fr = Rectangle(
                width=0.46, height=0.34,
                fill_color=TEAL_1 if k < 3 else TEAL_ACC,
                fill_opacity=0.32 + k * 0.14,
                stroke_color=C_WHITE if k == 3 else TEAL_ACC,
                stroke_width=1.0,
            ).move_to(pong_c + np.array([-1.35 + k * 0.10, -0.58 + k * 0.08, 0]))
            stack_frames.add(fr)
        stack_lbl = Text("4×84×84 uint8", font=MONO, font_size=9.5, color=TEAL_ACC).next_to(stack_frames, RIGHT, buff=0.14)
        pong_cap = MarkupText(
            "<i>frame_stack</i>  ->  <i>buf</i>[<i>pos</i>]", font=SERIF, font_size=13.0, color=C_MUTED,
        ).next_to(pong_box, DOWN, buff=0.14)
        pong_group = VGroup(pong_box, net, opp_pad, ai_pad, ball, stack_frames, stack_lbl, pong_cap)

        # ── Left Stage Top: Circular Ring Buffer (16 slots) ──────────────
        ring_c = np.array([-4.45, 0.88, 0.0])
        r_in, r_out = 1.08, 1.72
        n_slots = 16
        ring_sectors: list[AnnularSector] = []
        slot_centers: list[np.ndarray] = []
        slot_cols = [TEAL_0, TEAL_1, TEAL_2, TEAL_3]

        for i in range(n_slots):
            ang = PI / 2.0 - i * (TAU / n_slots)
            da = TAU / n_slots
            sec = AnnularSector(
                inner_radius=r_in, outer_radius=r_out,
                angle=da * 0.88, start_angle=ang - da * 0.44,
                fill_color=slot_cols[i % 4] if i < 12 else TEAL_DIM,
                fill_opacity=0.90 if i < 12 else 0.55,
                stroke_color=PANEL_BD, stroke_width=1.0,
            ).shift(ring_c)
            ring_sectors.append(sec)
            rm = (r_in + r_out) / 2.0
            slot_centers.append(ring_c + np.array([rm * math.cos(ang), rm * math.sin(ang), 0.0]))

        ring_grp = VGroup(*ring_sectors)
        ring_center_lbl = MarkupText(
            "200k slots\n<span foreground=\"#9ECE6A\">uint8 [0..255]</span>",
            font=SERIF, font_size=13.0, color=C_WHITE,
        ).move_to(ring_c)

        # pos pointer outside ring
        pos_idx = 12
        pos_ang = PI / 2.0 - pos_idx * (TAU / n_slots)
        pos_dot = Dot(ring_c + np.array([(r_out + 0.24) * math.cos(pos_ang), (r_out + 0.24) * math.sin(pos_ang), 0.0]),
                      radius=0.08, color=C_YELLOW)
        pos_lbl = MarkupText("<i>pos</i>", font=SERIF, font_size=14.0, color=C_YELLOW).next_to(pos_dot, LEFT, buff=0.10)

        # ── Left Stage Right: GPU Mini-Batch Tensor (B=32 -> float32/255) ─
        batch_c = np.array([-0.65, 0.88, 0.0])
        batch_box = Rectangle(
            width=3.20, height=3.15,
            fill_color=PANEL_BG, fill_opacity=0.95,
            stroke_color=PANEL_BD, stroke_width=1.1,
        ).move_to(batch_c)
        batch_hdr = MarkupText("GPU Batch (<i>B</i> = 32)", font=SERIF, font_size=14.0, color=TEAL_ACC).move_to(
            batch_c + UP * 1.28
        )
        batch_cells = VGroup()
        sample_vals_u8 = ["236", "042", "185", "000"]
        sample_vals_f32 = ["0.93", "0.16", "0.73", "0.00"]
        cell_cols = [TEAL_ACC, TEAL_1, TEAL_2, TEAL_DIM]
        for r_i in range(4):
            cy = batch_c[1] + 0.58 - r_i * 0.56
            rect = Rectangle(
                width=2.65, height=0.42,
                fill_color=cell_cols[r_i], fill_opacity=0.35,
                stroke_color=TEAL_ACC, stroke_width=1.0,
            ).move_to([batch_c[0], cy, 0])
            txt = Text(f"idx[{r_i}] : uint8 = {sample_vals_u8[r_i]}", font=MONO, font_size=10.5, color=C_WHITE).move_to(rect)
            batch_cells.add(VGroup(rect, txt))
        batch_grp = VGroup(batch_box, batch_hdr)

        # ── Bottom-Left: RAM Comparison Bars (22.0 GB vs 5.6 GB) ─────────
        ram_origin = np.array([-6.10, -2.85, 0.0])
        ram_title = MarkupText(
            "Host RAM (200k × 4 × 84 × 84):  <span foreground=\"#9ECE6A\"><b>~4× Saved</b></span>",
            font=SERIF, font_size=13.5, color=C_WHITE,
        ).move_to([-2.70, -1.62, 0])

        bar_f32 = Rectangle(width=5.40, height=0.40, fill_color=C_RED, fill_opacity=0.82, stroke_color=C_WHITE, stroke_width=1.0).move_to(
            ram_origin + RIGHT * 2.70 + UP * 0.62
        )
        lbl_f32 = Text("float32   22.0 GB", font=MONO, font_size=11.5, color=C_RED, weight=BOLD).next_to(bar_f32, RIGHT, buff=0.18)

        bar_u8 = Rectangle(width=1.38, height=0.40, fill_color=C_GREEN, fill_opacity=0.90, stroke_color=C_WHITE, stroke_width=1.1).move_to(
            ram_origin + RIGHT * 0.69 + UP * 0.05
        )
        lbl_u8 = Text("uint8      5.6 GB", font=MONO, font_size=11.5, color=C_GREEN, weight=BOLD).next_to(bar_u8, RIGHT, buff=0.18)
        ram_grp = VGroup(ram_title, bar_f32, lbl_f32, bar_u8, lbl_u8)

        # ==================================================================
        # ACT 0: Progressive Disclosure Entrance
        # ==================================================================
        self.play(
            Write(title, run_time=0.75, rate_func=smooth),
            Succession(Wait(0.30), FadeIn(subtitle, run_time=0.42)),
            LaggedStart(*[FadeIn(s, scale=0.92) for s in ring_sectors], lag_ratio=0.03, run_time=0.75),
            FadeIn(ring_center_lbl, pos_dot, pos_lbl),
        )
        self.play(
            FadeIn(code.bg, code.hdr, code.hl_bar, code.arrow),
            Create(code.rule),
            LaggedStart(*[FadeIn(cm, shift=RIGHT * 0.10) for cm in code.code_mobs], lag_ratio=0.04, run_time=0.65),
            FadeIn(batch_grp, pong_group),
        )

        # ==================================================================
        # STEP 1: Line 0 & 1 -> Write frame_stack into buf[pos]
        # ==================================================================
        self.play(code.step_to(0), run_time=0.35, rate_func=smooth)
        fly_frame = stack_frames[-1].copy().set_color(C_YELLOW)
        self.play(
            code.step_to(1),
            fly_frame.animate.move_to(slot_centers[pos_idx]).scale(0.85),
            run_time=0.78,
            rate_func=smooth,
        )
        self.play(
            ring_sectors[pos_idx].animate.set_fill(TEAL_ACC, opacity=0.92),
            FadeOut(fly_frame),
            Flash(slot_centers[pos_idx], color=C_YELLOW, line_length=0.14, flash_radius=0.18, run_time=0.32),
        )

        # ==================================================================
        # STEP 2: Line 2 -> pos = (pos + 1) % 200000
        # ==================================================================
        next_idx = (pos_idx + 1) % n_slots
        next_ang = PI / 2.0 - next_idx * (TAU / n_slots)
        next_pos_pt = ring_c + np.array([(r_out + 0.24) * math.cos(next_ang), (r_out + 0.24) * math.sin(next_ang), 0.0])
        self.play(
            code.step_to(2),
            pos_dot.animate.move_to(next_pos_pt),
            pos_lbl.animate.next_to(next_pos_pt, LEFT, buff=0.10),
            run_time=0.58,
            rate_func=smooth,
        )

        # ==================================================================
        # STEP 3 & 4: Line 3 & 4 -> Uniform Random Sampling -> GPU Batch
        # ==================================================================
        pick_indices = [1, 5, 8, 11]
        self.play(
            code.step_to(3),
            *[ring_sectors[k].animate.set_fill(C_YELLOW, opacity=0.92).set_stroke(C_WHITE, width=1.8) for k in pick_indices],
            run_time=0.55,
            rate_func=smooth,
        )
        self.play(
            code.step_to(4),
            LaggedStart(
                *[
                    TransformFromCopy(ring_sectors[k], batch_cells[r_i], path_arc=-0.25)
                    for r_i, k in enumerate(pick_indices)
                ],
                lag_ratio=0.08,
                run_time=0.95,
                rate_func=smooth,
            ),
        )

        # ==================================================================
        # STEP 5: Line 5 -> float32(batch) / 255.0 on GPU
        # ==================================================================
        cast_cells = []
        for r_i in range(4):
            cy = batch_c[1] + 0.58 - r_i * 0.56
            rect = Rectangle(
                width=2.65, height=0.42,
                fill_color=TEAL_HI, fill_opacity=0.65,
                stroke_color=C_GREEN, stroke_width=1.2,
            ).move_to([batch_c[0], cy, 0])
            txt = Text(f"x[{r_i}]   : float = {sample_vals_f32[r_i]}", font=MONO, font_size=10.5, color=C_GREEN, weight=BOLD).move_to(rect)
            cast_cells.append(VGroup(rect, txt))

        self.play(
            code.step_to(5),
            *[ReplacementTransform(batch_cells[r_i], cast_cells[r_i]) for r_i in range(4)],
            run_time=0.72,
            rate_func=smooth,
        )
        self.play(Flash(batch_c, color=C_GREEN, line_length=0.16, flash_radius=0.22, run_time=0.30))

        # ==================================================================
        # STEP 6: Line 6 -> ~4x Host RAM Savings Reveal
        # ==================================================================
        self.play(
            code.step_to(6),
            FadeIn(ram_title),
            GrowFromEdge(bar_f32, LEFT, rate_func=rush_from),
            GrowFromEdge(bar_u8, LEFT, rate_func=rush_from),
            FadeIn(lbl_f32, lbl_u8),
            run_time=0.85,
            rate_func=smooth,
        )
        self.wait(0.95)
