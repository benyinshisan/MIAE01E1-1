"""Visual Comparison: 4 Graphical Ways to Represent Action Selection Probability.

2x2 synchronized showcase in the 3Blue1Brown dark palette:
  1. Stacked Probability Bar + Random Dart (ideal for epsilon-greedy)
  2. Probability Wheel + Spinner (classic stochastic sampling)
  3. In-Game Paddle Vector Arrows (spatial zero-chart intuition for Pong)
  4. Neural Flow Splitting (3b1b curved ribbons, scales to many options)

All four panels share the exact same distribution:
  UP = 65% (Blue), DOWN = 18% (Gold), NOOP = 12% (Purple), FIRE = 5% (Red)
and animate two synchronized sampling draws:
  - Draw #1 -> UP   (high probability / exploit)
  - Draw #2 -> DOWN (lower probability / explore)
"""
from __future__ import annotations

import math
from manim import *

BG_CANVAS = "#16181D"
CARD_BG = "#1B1F27"
CARD_BORDER = "#333A48"

C_BLUE = "#58C4DD"
C_GOLD = "#F4D03F"
C_PURPLE = "#C77DFF"
C_RED = "#FC6255"
C_GREEN = "#83C167"
C_TEAL = "#5CD0B3"
C_MUTED = "#9AA4B6"
C_WHITE = "#F0F0F0"

ACTIONS = [
    ("UP", 0.65, C_BLUE),
    ("DOWN", 0.18, C_GOLD),
    ("NOOP", 0.12, C_PURPLE),
    ("FIRE", 0.05, C_RED),
]


def ease_out_cubic(t: float) -> float:
    return 1.0 - (1.0 - t) ** 3


class ProbVizShowcase(Scene):
    def construct(self):
        self.camera.background_color = BG_CANVAS

        # ── Header (generous gap between title and legend) ────────────────
        title = Text(
            "Action Selection Probability: 4 Visual Styles",
            font="DejaVu Sans",
            font_size=22,
            weight=BOLD,
            color=C_WHITE,
        ).to_edge(UP, buff=0.26).to_edge(LEFT, buff=0.42)

        legend_items = VGroup()
        for name, prob, col in ACTIONS:
            dot = Dot(radius=0.068, color=col)
            lbl = Text(
                f"{name} {int(prob * 100)}%",
                font="DejaVu Sans",
                font_size=13,
                color=C_WHITE,
            )
            lbl.next_to(dot, RIGHT, buff=0.07)
            legend_items.add(VGroup(dot, lbl))
        legend_items.arrange(RIGHT, buff=0.22)
        legend_items.to_edge(UP, buff=0.30).to_edge(RIGHT, buff=0.42)

        # ── 2x2 Card Grid ─────────────────────────────────────────────────
        card_w, card_h = 6.55, 3.05
        centers = {
            "bar": np.array([-3.45, 1.48, 0.0]),
            "wheel": np.array([3.45, 1.48, 0.0]),
            "paddle": np.array([-3.45, -1.80, 0.0]),
            "flow": np.array([3.45, -1.80, 0.0]),
        }

        card_titles_cfg = [
            ("bar", "1. Stacked Bar + Random Dart", C_TEAL),
            ("wheel", "2. Probability Wheel + Spinner", C_GOLD),
            ("paddle", "3. In-Game Paddle Arrows", C_BLUE),
            ("flow", "4. Neural Flow Splitting", C_PURPLE),
        ]
        card_group = VGroup()
        for key, label, col in card_titles_cfg:
            rect = RoundedRectangle(
                width=card_w,
                height=card_h,
                corner_radius=0.14,
                fill_color=CARD_BG,
                fill_opacity=1.0,
                stroke_color=CARD_BORDER,
                stroke_width=1.4,
            ).move_to(centers[key])
            hdr = Text(label, font="DejaVu Sans", font_size=17, weight=BOLD, color=col)
            hdr.move_to(
                rect.get_corner(UL) + np.array([0.22 + hdr.width / 2, -0.26, 0.0])
            )
            card_group.add(rect, hdr)

        # Bottom status banner
        status_pill = RoundedRectangle(
            width=8.8,
            height=0.42,
            corner_radius=0.21,
            fill_color="#202530",
            fill_opacity=1.0,
            stroke_color=CARD_BORDER,
            stroke_width=1.2,
        ).to_edge(DOWN, buff=0.16)
        status_text = Text(
            "Same Policy Distribution  •  Compare 4 Non-Numeric Visual Metaphors",
            font="DejaVu Sans",
            font_size=15,
            color=C_MUTED,
        ).move_to(status_pill)

        # ==================================================================
        # PANEL 1: Stacked Probability Bar + Random Dart
        # ==================================================================
        bar_c = centers["bar"] + np.array([0.0, -0.10, 0.0])
        bar_total_w = 5.50
        bar_h = 0.62
        bar_left_x = bar_c[0] - bar_total_w / 2

        bar_segs = VGroup()
        bar_seg_bounds = {}
        cur_x = bar_left_x
        for name, prob, col in ACTIONS:
            seg_w = bar_total_w * prob
            seg = Rectangle(
                width=seg_w,
                height=bar_h,
                fill_color=col,
                fill_opacity=0.84,
                stroke_color=BG_CANVAS,
                stroke_width=2.0,
            ).move_to(np.array([cur_x + seg_w / 2, bar_c[1], 0.0]))
            bar_segs.add(seg)
            bar_seg_bounds[name] = (cur_x, cur_x + seg_w, seg)
            if seg_w > 0.50:
                fs = 14 if seg_w > 0.85 else 11
                t = Text(
                    name,
                    font="DejaVu Sans",
                    font_size=fs,
                    weight=BOLD,
                    color=BG_CANVAS,
                ).move_to(seg)
                bar_segs.add(t)
            cur_x += seg_w

        bar_frame = RoundedRectangle(
            width=bar_total_w + 0.04,
            height=bar_h + 0.04,
            corner_radius=0.06,
            fill_opacity=0.0,
            stroke_color=C_WHITE,
            stroke_width=1.2,
            stroke_opacity=0.35,
        ).move_to(bar_c)

        up_l, up_r, _ = bar_seg_bounds["UP"]
        _, fire_r, _ = bar_seg_bounds["FIRE"]
        exploit_line = Line(
            np.array([up_l + 0.04, bar_c[1] - 0.50, 0]),
            np.array([up_r - 0.04, bar_c[1] - 0.50, 0]),
            color=C_BLUE,
            stroke_width=2.2,
        )
        exploit_lbl = Text(
            "Greedy / Exploit",
            font="DejaVu Sans",
            font_size=13,
            color=C_BLUE,
        ).next_to(exploit_line, DOWN, buff=0.10)

        explore_line = Line(
            np.array([up_r + 0.06, bar_c[1] - 0.50, 0]),
            np.array([fire_r - 0.04, bar_c[1] - 0.50, 0]),
            color=C_GOLD,
            stroke_width=2.2,
        )
        explore_lbl = Text(
            "ε-Explore Tail",
            font="DejaVu Sans",
            font_size=13,
            color=C_GOLD,
        ).next_to(explore_line, DOWN, buff=0.10)

        dart_x = ValueTracker(bar_left_x + 0.35 * bar_total_w)
        dart = always_redraw(
            lambda: VGroup(
                Triangle(
                    fill_color=C_WHITE,
                    fill_opacity=1.0,
                    stroke_color=C_GOLD,
                    stroke_width=1.8,
                )
                .scale(0.14)
                .rotate(PI)
                .move_to(np.array([dart_x.get_value(), bar_c[1] + 0.50, 0.0])),
                Text(
                    "u ~ U(0,1)",
                    font="DejaVu Sans Mono",
                    font_size=12,
                    color=C_WHITE,
                ).move_to(np.array([dart_x.get_value(), bar_c[1] + 0.78, 0.0])),
            )
        )

        panel1_static = VGroup(
            bar_segs, bar_frame, exploit_line, exploit_lbl, explore_line, explore_lbl
        )

        # ==================================================================
        # PANEL 2: Probability Wheel + Spinner (with visible needle!)
        # ==================================================================
        wheel_c = centers["wheel"] + np.array([-0.88, -0.18, 0.0])
        wheel_r = 1.02
        wheel_inner = 0.24
        wheel_sector_groups = {}
        wheel_group = VGroup()
        start_angle = PI / 2
        sector_mid_angles = {}
        for name, prob, col in ACTIONS:
            sweep = -prob * TAU
            sec = AnnularSector(
                inner_radius=wheel_inner,
                outer_radius=wheel_r,
                start_angle=start_angle,
                angle=sweep,
                fill_color=col,
                fill_opacity=0.84,
                stroke_color=BG_CANVAS,
                stroke_width=2.2,
            ).shift(wheel_c)
            mid_a = start_angle + sweep / 2
            sector_mid_angles[name] = mid_a
            s_grp = VGroup(sec)
            if prob >= 0.15:
                lbl_pos = wheel_c + np.array(
                    [math.cos(mid_a) * 0.65, math.sin(mid_a) * 0.65, 0.0]
                )
                lbl = Text(
                    name, font="DejaVu Sans", font_size=12, weight=BOLD, color=BG_CANVAS
                ).move_to(lbl_pos)
                s_grp.add(lbl)
            wheel_sector_groups[name] = s_grp
            wheel_group.add(s_grp)
            start_angle += sweep

        needle_angle = ValueTracker(PI / 2)

        def build_needle():
            ang = needle_angle.get_value()
            tip = wheel_c + np.array([math.cos(ang) * 0.90, math.sin(ang) * 0.90, 0.0])
            tail = wheel_c - np.array([math.cos(ang) * 0.20, math.sin(ang) * 0.20, 0.0])
            shaft_bg = Line(tail, tip, color=BG_CANVAS, stroke_width=7.0)
            shaft = Line(tail, tip, color=C_WHITE, stroke_width=3.8)
            head = Dot(tip, radius=0.065, color=C_GOLD, stroke_color=BG_CANVAS, stroke_width=1.5)
            hub = Dot(wheel_c, radius=0.11, color=C_WHITE, stroke_color=BG_CANVAS, stroke_width=2.2)
            return VGroup(shaft_bg, shaft, head, hub)

        needle = always_redraw(build_needle)
        needle.set_z_index(10)

        wheel_badge_bg = RoundedRectangle(
            width=2.15,
            height=1.15,
            corner_radius=0.12,
            fill_color="#141820",
            fill_opacity=1.0,
            stroke_color=CARD_BORDER,
            stroke_width=1.2,
        ).move_to(centers["wheel"] + np.array([1.75, -0.18, 0.0]))
        wheel_badge_sub = Text(
            "Spinner Lands On",
            font="DejaVu Sans",
            font_size=12,
            color=C_MUTED,
        ).move_to(wheel_badge_bg.get_top() + DOWN * 0.28)
        wheel_badge_val = Text(
            "READY",
            font="DejaVu Sans",
            font_size=22,
            weight=BOLD,
            color=C_MUTED,
        ).move_to(wheel_badge_bg.get_center() + DOWN * 0.14)

        panel2_static = VGroup(wheel_group, wheel_badge_bg, wheel_badge_sub, wheel_badge_val)

        # ==================================================================
        # PANEL 3: In-Game Paddle Vector Arrows (kept strictly inside court)
        # ==================================================================
        court_c = centers["paddle"] + np.array([0.0, -0.22, 0.0])
        court_w, court_h = 5.65, 2.08
        court_bg = RoundedRectangle(
            width=court_w,
            height=court_h,
            corner_radius=0.08,
            fill_color="#0E1117",
            fill_opacity=1.0,
            stroke_color="#2D3545",
            stroke_width=1.5,
        ).move_to(court_c)
        mid_line = DashedLine(
            court_c + UP * (court_h / 2 - 0.08),
            court_c + DOWN * (court_h / 2 - 0.08),
            color="#2E3646",
            stroke_width=1.5,
            dash_length=0.12,
        )
        opp_paddle = RoundedRectangle(
            width=0.11, height=0.46, corner_radius=0.03,
            fill_color=C_MUTED, fill_opacity=0.65, stroke_width=0,
        ).move_to(court_c + np.array([-2.35, 0.16, 0.0]))

        ball_start = court_c + np.array([-0.55, 0.08, 0.0])
        ball = Dot(ball_start, radius=0.075, color=C_WHITE)
        ball_trail = Line(
            ball_start + np.array([-0.70, -0.22, 0.0]),
            ball_start,
            color=C_WHITE,
            stroke_width=2.0,
            stroke_opacity=0.35,
        )
        ball_unit = VGroup(ball_trail, ball)
        ball_unit_start = ball_unit.get_center().copy()

        ai_paddle_base = court_c + np.array([2.05, -0.05, 0.0])
        ai_paddle = RoundedRectangle(
            width=0.13, height=0.46, corner_radius=0.03,
            fill_color=C_BLUE, fill_opacity=1.0, stroke_color=C_WHITE, stroke_width=1.0,
        ).move_to(ai_paddle_base)

        up_arrow = Arrow(
            start=ai_paddle.get_top() + UP * 0.03,
            end=ai_paddle.get_top() + UP * 0.56,
            buff=0,
            color=C_BLUE,
            stroke_width=6.2,
            max_tip_length_to_length_ratio=0.34,
        )
        up_lbl = Text("UP", font="DejaVu Sans", font_size=12, weight=BOLD, color=C_BLUE).next_to(
            up_arrow, LEFT, buff=0.10
        )

        down_arrow = Arrow(
            start=ai_paddle.get_bottom() + DOWN * 0.03,
            end=ai_paddle.get_bottom() + DOWN * 0.36,
            buff=0,
            color=C_GOLD,
            stroke_width=3.6,
            max_tip_length_to_length_ratio=0.44,
        )
        down_lbl = Text("DOWN", font="DejaVu Sans", font_size=11, color=C_GOLD).next_to(
            down_arrow, LEFT, buff=0.10
        )

        noop_ring = Circle(
            radius=0.18, color=C_PURPLE, stroke_width=2.2, stroke_opacity=0.75
        ).move_to(ai_paddle_base)
        fire_spark = Dot(
            ai_paddle_base + LEFT * 0.14, radius=0.052, color=C_RED, fill_opacity=0.85
        )

        paddle_caption = Text(
            "Arrow length = probability",
            font="DejaVu Sans",
            font_size=11,
            color=C_MUTED,
        ).move_to(court_c + np.array([-1.42, -0.78, 0.0]))

        paddle_rig = VGroup(ai_paddle, up_arrow, up_lbl, down_arrow, down_lbl, noop_ring, fire_spark)
        panel3_static = VGroup(court_bg, mid_line, opp_paddle, ball_unit, paddle_caption, paddle_rig)

        # ==================================================================
        # PANEL 4: Neural Flow Splitting (3b1b Curved Ribbons)
        # ==================================================================
        flow_c = centers["flow"] + np.array([0.0, -0.22, 0.0])
        src_pos = flow_c + np.array([-2.25, 0.0, 0.0])
        src_node = VGroup(
            Circle(radius=0.40, fill_color="#232938", fill_opacity=1.0, stroke_color=C_PURPLE, stroke_width=2.6),
            Text("π(a|s)", font="DejaVu Sans", font_size=15, weight=BOLD, color=C_WHITE),
        ).move_to(src_pos)

        ys = [0.76, 0.25, -0.26, -0.76]
        flow_curves = {}
        flow_pills = {}
        flow_group = VGroup()
        stroke_map = {"UP": 11.0, "DOWN": 4.5, "NOOP": 3.0, "FIRE": 1.6}
        opac_map = {"UP": 0.85, "DOWN": 0.72, "NOOP": 0.62, "FIRE": 0.55}

        for (name, prob, col), dy in zip(ACTIONS, ys):
            dst_pos = flow_c + np.array([2.05, dy, 0.0])
            pill_bg = RoundedRectangle(
                width=1.18,
                height=0.38,
                corner_radius=0.19,
                fill_color="#141820",
                fill_opacity=1.0,
                stroke_color=col,
                stroke_width=1.8,
            ).move_to(dst_pos)
            pill_txt = Text(name, font="DejaVu Sans", font_size=13, weight=BOLD, color=col).move_to(pill_bg)
            pill = VGroup(pill_bg, pill_txt)
            flow_pills[name] = pill

            p0 = src_pos + RIGHT * 0.40
            p3 = dst_pos + LEFT * 0.60
            p1 = p0 + RIGHT * 1.45
            p2 = p3 + LEFT * 1.45
            curve = CubicBezier(
                p0, p1, p2, p3,
                color=col,
                stroke_width=stroke_map[name],
                stroke_opacity=opac_map[name],
            )
            flow_curves[name] = curve
            flow_group.add(curve, pill)

        flow_group.add(src_node)
        panel4_static = flow_group

        # ==================================================================
        # ACT 0: Clean Entrance
        # ==================================================================
        self.play(
            FadeIn(title, shift=DOWN * 0.15),
            FadeIn(legend_items, shift=DOWN * 0.15),
            FadeIn(card_group),
            FadeIn(status_pill),
            FadeIn(status_text),
            run_time=0.8,
        )
        self.play(
            FadeIn(panel1_static),
            FadeIn(dart),
            FadeIn(panel2_static),
            FadeIn(needle),
            FadeIn(panel3_static),
            FadeIn(panel4_static),
            run_time=0.9,
        )
        self.wait(0.7)

        # Ambient neural particles flowing proportionally before Draw #1
        ambient_anims = []
        counts = {"UP": 4, "DOWN": 2, "NOOP": 1, "FIRE": 1}
        for name, _, col in ACTIONS:
            c = flow_curves[name]
            n = counts[name]
            for k in range(n):
                d = Dot(radius=0.055 if name == "UP" else 0.042, color=C_WHITE)
                ambient_anims.append(
                    Succession(
                        Wait(k * 0.18),
                        FadeIn(d, run_time=0.08),
                        MoveAlongPath(d, c, run_time=0.72, rate_func=linear),
                        FadeOut(d, run_time=0.08),
                    )
                )
        self.play(*ambient_anims)

        # ==================================================================
        # ACT 1: Synchronized Sample #1 -> UP (High Prob / Exploit)
        # ==================================================================
        new_status_1 = Text(
            "Sample #1  →  Selected: UP   (65% High Probability — Exploit)",
            font="DejaVu Sans",
            font_size=15,
            weight=BOLD,
            color=C_BLUE,
        ).move_to(status_pill)

        up_seg_l, up_seg_r, up_seg_rect = bar_seg_bounds["UP"]
        target_dart_1 = up_seg_l + 0.56 * (up_seg_r - up_seg_l)
        target_wheel_1 = sector_mid_angles["UP"] - 2 * TAU

        self.play(
            Transform(status_text, new_status_1),
            dart_x.animate.set_value(bar_left_x + 0.88 * bar_total_w),
            run_time=0.35,
            rate_func=smooth,
        )

        pulse_1 = Dot(radius=0.085, color=C_WHITE)
        self.play(
            dart_x.animate.set_value(target_dart_1),
            needle_angle.animate.set_value(target_wheel_1),
            MoveAlongPath(pulse_1, flow_curves["UP"]),
            run_time=1.35,
            rate_func=ease_out_cubic,
        )
        self.remove(pulse_1)

        bar_hl_up = SurroundingRectangle(up_seg_rect, color=C_WHITE, buff=0.03, stroke_width=3.2)
        up_bisector = np.array([math.cos(sector_mid_angles["UP"]), math.sin(sector_mid_angles["UP"]), 0.0])
        new_wheel_val_1 = Text(
            "UP", font="DejaVu Sans", font_size=26, weight=BOLD, color=C_BLUE
        ).move_to(wheel_badge_val)

        self.play(
            Create(bar_hl_up),
            wheel_sector_groups["UP"].animate.shift(up_bisector * 0.10),
            Transform(wheel_badge_val, new_wheel_val_1),
            wheel_badge_bg.animate.set_stroke(C_BLUE, width=2.2),
            ai_paddle.animate.shift(UP * 0.26),
            up_arrow.animate.shift(UP * 0.26).set_color(C_WHITE),
            up_lbl.animate.shift(UP * 0.26).set_color(C_WHITE),
            down_arrow.animate.set_opacity(0.18),
            down_lbl.animate.set_opacity(0.18),
            noop_ring.animate.set_opacity(0.12),
            fire_spark.animate.set_opacity(0.12),
            ball_unit.animate.shift(RIGHT * 1.45 + UP * 0.24),
            flow_pills["UP"][0].animate.set_fill(C_BLUE, opacity=0.32).set_stroke(C_WHITE, width=2.8),
            flow_curves["UP"].animate.set_stroke(C_WHITE, width=13.0, opacity=0.95),
            run_time=0.75,
        )
        self.wait(1.3)

        # ==================================================================
        # RESET BETWEEN DRAWS
        # ==================================================================
        self.play(
            FadeOut(bar_hl_up),
            wheel_sector_groups["UP"].animate.shift(-up_bisector * 0.10),
            wheel_badge_bg.animate.set_stroke(CARD_BORDER, width=1.2),
            ai_paddle.animate.move_to(ai_paddle_base),
            up_arrow.animate.shift(DOWN * 0.26).set_color(C_BLUE),
            up_lbl.animate.shift(DOWN * 0.26).set_color(C_BLUE),
            down_arrow.animate.set_opacity(1.0),
            down_lbl.animate.set_opacity(1.0),
            noop_ring.animate.set_opacity(0.75),
            fire_spark.animate.set_opacity(0.85),
            ball_unit.animate.move_to(ball_unit_start),
            flow_pills["UP"][0].animate.set_fill("#141820", opacity=1.0).set_stroke(C_BLUE, width=1.8),
            flow_curves["UP"].animate.set_stroke(C_BLUE, width=11.0, opacity=0.85),
            run_time=0.55,
        )

        # ==================================================================
        # ACT 2: Synchronized Sample #2 -> DOWN (Lower Prob / Explore)
        # ==================================================================
        new_status_2 = Text(
            "Sample #2  →  Selected: DOWN   (18% Lower Probability — Explore)",
            font="DejaVu Sans",
            font_size=15,
            weight=BOLD,
            color=C_GOLD,
        ).move_to(status_pill)

        dn_seg_l, dn_seg_r, dn_seg_rect = bar_seg_bounds["DOWN"]
        target_dart_2 = dn_seg_l + 0.52 * (dn_seg_r - dn_seg_l)
        target_wheel_2 = sector_mid_angles["DOWN"] - 4 * TAU

        self.play(
            Transform(status_text, new_status_2),
            dart_x.animate.set_value(bar_left_x + 0.18 * bar_total_w),
            run_time=0.35,
            rate_func=smooth,
        )

        pulse_2 = Dot(radius=0.085, color=C_GOLD)
        self.play(
            dart_x.animate.set_value(target_dart_2),
            needle_angle.animate.set_value(target_wheel_2),
            MoveAlongPath(pulse_2, flow_curves["DOWN"]),
            run_time=1.35,
            rate_func=ease_out_cubic,
        )
        self.remove(pulse_2)

        bar_hl_dn = SurroundingRectangle(dn_seg_rect, color=C_WHITE, buff=0.03, stroke_width=3.2)
        dn_bisector = np.array([math.cos(sector_mid_angles["DOWN"]), math.sin(sector_mid_angles["DOWN"]), 0.0])
        new_wheel_val_2 = Text(
            "DOWN", font="DejaVu Sans", font_size=24, weight=BOLD, color=C_GOLD
        ).move_to(wheel_badge_val)

        self.play(
            Create(bar_hl_dn),
            wheel_sector_groups["DOWN"].animate.shift(dn_bisector * 0.12),
            Transform(wheel_badge_val, new_wheel_val_2),
            wheel_badge_bg.animate.set_stroke(C_GOLD, width=2.2),
            ai_paddle.animate.shift(DOWN * 0.24).set_fill(C_GOLD),
            down_arrow.animate.shift(DOWN * 0.24).set_color(C_WHITE),
            down_lbl.animate.shift(DOWN * 0.24).set_color(C_WHITE),
            up_arrow.animate.set_opacity(0.18),
            up_lbl.animate.set_opacity(0.18),
            noop_ring.animate.set_opacity(0.12),
            fire_spark.animate.set_opacity(0.12),
            ball_unit.animate.shift(RIGHT * 1.45 + DOWN * 0.22),
            flow_pills["DOWN"][0].animate.set_fill(C_GOLD, opacity=0.32).set_stroke(C_WHITE, width=2.8),
            flow_curves["DOWN"].animate.set_stroke(C_WHITE, width=7.5, opacity=0.95),
            run_time=0.75,
        )
        self.wait(1.8)
