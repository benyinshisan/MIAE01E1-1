"""Visual-First Pseudocode-to-Graphics Animation: How DQN Updates Q-Values.

Layout:
- Left (~62% stage): Large graphical animation of Q-value bars (Policy θ vs Frozen Target θ⁻),
  a glowing Target Line y, visual TD gap arrow + Huber clamp jaws, physical bar-pull update,
  and wave-sync into Target θ⁻ — almost zero raw numbers!
- Top-Right (~34%): Compact VS Code Dark+ pseudocode card stepping line-by-line.
- Bottom-Right (~34%): Live mini Pong court illustrating the exact transition s --(UP)--> s'.
"""
from __future__ import annotations

import html
import sys
from pathlib import Path

from manim import *

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from vscode_highlight import (
    VSCODE_ARROW,
    VSCODE_BG,
    VSCODE_BORDER,
    VSCODE_HEADER,
    VSCODE_LINE_BORDER,
    VSCODE_LINE_HL,
    VSCODE_TEXT,
    tokenize_python_line,
)

BG_CANVAS = "#16181D"
STAGE_BG = "#1B1F27"
STAGE_BORDER = "#333A48"

C_BLUE = "#58C4DD"
C_PURPLE = "#C77DFF"
C_GREEN = "#83C167"
C_GOLD = "#F4D03F"
C_RED = "#FC6255"
C_TEAL = "#5CD0B3"
C_MUTED = "#9AA4B6"
C_WHITE = "#F0F0F0"


def make_pseudo_line(code: str, font_size: int = 13.5) -> MarkupText:
    parts = []
    for chunk, hex_col in tokenize_python_line(code):
        if not chunk:
            continue
        parts.append(f'<span foreground="{hex_col}">{html.escape(chunk)}</span>')
    return MarkupText(
        "".join(parts),
        font="Liberation Mono",
        font_size=font_size,
        disable_ligatures=True,
    )


class CompactPseudocodeCard:
    """Compact VS Code Dark+ pseudocode card placed in the top-right corner."""

    def __init__(self, title: str, lines: list[str], width: float = 4.95, height: float = 3.15):
        self.bg = RoundedRectangle(
            corner_radius=0.12, width=width, height=height,
            fill_color=VSCODE_BG, fill_opacity=1.0,
            stroke_color=VSCODE_BORDER, stroke_width=1.6,
        )
        title_h = 0.38
        self.titlebar = Rectangle(
            width=width - 0.02, height=title_h,
            fill_color=VSCODE_HEADER, fill_opacity=1.0, stroke_width=0,
        ).align_to(self.bg, UP).shift(DOWN * 0.01)
        ty = self.titlebar.get_center()[1]

        dots = VGroup(
            Dot(radius=0.05, color="#FF5F56"),
            Dot(radius=0.05, color="#FFBD2E"),
            Dot(radius=0.05, color="#27C93F"),
        ).arrange(RIGHT, buff=0.08).align_to(self.titlebar, LEFT).shift(RIGHT * 0.16).set_y(ty)

        tab = Text(title, font="Liberation Mono", font_size=12.5, color=VSCODE_TEXT)
        tab.next_to(dots, RIGHT, buff=0.20).set_y(ty)

        self.code_mobs: list[MarkupText] = []
        self.row_ys: list[float] = []
        line_step = 0.44
        top_y = self.bg.get_top()[1] - title_h - 0.36
        left_x = self.bg.get_left()[0] + 0.30

        for i, src in enumerate(lines):
            y = top_y - i * line_step
            self.row_ys.append(y)
            m = make_pseudo_line(src, font_size=13.0)
            max_w = width - 0.44
            if m.width > max_w:
                m.scale(max_w / m.width)
            m.move_to([left_x + m.width / 2.0, y, 0])
            self.code_mobs.append(m)

        self.hl_bar = Rectangle(
            width=width - 0.08, height=line_step * 0.88,
            fill_color=VSCODE_LINE_HL, fill_opacity=0.45,
            stroke_color=VSCODE_LINE_BORDER, stroke_width=1.2,
        )
        self.arrow = Triangle(fill_color=VSCODE_ARROW, fill_opacity=1.0, stroke_width=0).scale(0.07).rotate(-PI / 2)
        self.hl_bar.move_to([self.bg.get_center()[0], self.row_ys[0], 0])
        self.arrow.move_to([self.bg.get_left()[0] + 0.15, self.row_ys[0], 0])

        self.group = VGroup(self.bg, self.titlebar, dots, tab, self.hl_bar, *self.code_mobs, self.arrow)

    def step_to(self, idx: int) -> AnimationGroup:
        y = self.code_mobs[idx].get_center()[1]
        return AnimationGroup(
            self.hl_bar.animate.set_y(y),
            self.arrow.animate.set_y(y),
            run_time=0.55,
        )


def make_mini_pong(width: float = 4.95, height: float = 2.25) -> dict:
    """Mini Pong court in bottom-right showing physical state transition s --(UP)--> s'."""
    box = RoundedRectangle(
        corner_radius=0.12, width=width, height=height,
        fill_color="#11151C", fill_opacity=1.0,
        stroke_color=STAGE_BORDER, stroke_width=1.6,
    )
    lbl = Text("Game Context:  s  →  UP  →  s'", font="Liberation Sans", font_size=13, color=C_TEAL, weight=BOLD)
    lbl.align_to(box, UL).shift(RIGHT * 0.16 + DOWN * 0.10)

    # Dashed center net
    net = DashedLine(
        [box.get_center()[0], box.get_top()[1] - 0.42, 0],
        [box.get_center()[0], box.get_bottom()[1] + 0.18, 0],
        color="#2E3646", stroke_width=1.4, dash_length=0.08,
    )
    # Left paddle (opponent)
    p_left = RoundedRectangle(
        corner_radius=0.03, width=0.11, height=0.58,
        fill_color=C_MUTED, fill_opacity=0.85, stroke_width=0,
    ).move_to([box.get_left()[0] + 0.38, box.get_center()[1] - 0.12, 0])

    # Right paddle (DQN Agent)
    p_right = RoundedRectangle(
        corner_radius=0.03, width=0.11, height=0.58,
        fill_color=C_BLUE, fill_opacity=1.0, stroke_width=0,
    ).move_to([box.get_right()[0] - 0.38, box.get_center()[1] - 0.38, 0])

    # Ball
    ball = Dot(radius=0.08, color=C_GOLD).move_to([box.get_center()[0] - 0.25, box.get_center()[1] + 0.10, 0])
    # Up arrow next to right paddle
    up_arr = Arrow(
        p_right.get_top() + UP * 0.02, p_right.get_top() + UP * 0.46,
        buff=0, color=C_BLUE, stroke_width=3.2, max_tip_length_to_length_ratio=0.45,
    )
    up_txt = Text("UP", font="Liberation Mono", font_size=11, color=C_BLUE, weight=BOLD).next_to(up_arr, LEFT, buff=0.06)

    grp = VGroup(box, lbl, net, p_left, p_right, ball, up_arr, up_txt)
    return {"group": grp, "box": box, "p_right": p_right, "ball": ball, "up_arr": up_arr, "up_txt": up_txt}


def make_bar_chart_panel(
    title: str,
    accent: str,
    heights: list[float],
    base_y: float,
    center_x: float,
    width: float = 3.65,
    panel_h: float = 4.95,
) -> dict:
    """Create a pure graphical 4-action Q-value bar chart (heights only, zero number clutter)."""
    actions = ["NOOP", "FIRE", "UP", "DOWN"]
    panel = RoundedRectangle(
        corner_radius=0.12, width=width, height=panel_h,
        fill_color=STAGE_BG, fill_opacity=1.0,
        stroke_color=accent, stroke_width=1.7,
    ).move_to([center_x, base_y + panel_h / 2.0 - 0.65, 0])

    t = Text(title, font="Liberation Sans", font_size=15, color=accent, weight=BOLD)
    t.move_to([center_x, panel.get_top()[1] - 0.28, 0])

    baseline = Line(
        [center_x - width / 2.0 + 0.28, base_y, 0],
        [center_x + width / 2.0 - 0.28, base_y, 0],
        color="#4B5568", stroke_width=1.8,
    )

    bars = []
    labels = []
    bar_w = 0.56
    xs = [center_x - 1.14, center_x - 0.38, center_x + 0.38, center_x + 1.14]
    for x, h, act in zip(xs, heights, actions):
        b = RoundedRectangle(
            corner_radius=0.06, width=bar_w, height=h,
            fill_color=accent, fill_opacity=0.80,
            stroke_color=C_WHITE, stroke_width=1.1,
        )
        b.move_to([x, base_y + h / 2.0, 0])
        lbl = Text(act, font="Liberation Mono", font_size=11.5, color=C_MUTED, weight=BOLD)
        lbl.move_to([x, base_y - 0.24, 0])
        bars.append(b)
        labels.append(lbl)

    grp = VGroup(panel, t, baseline, *bars, *labels)
    return {"group": grp, "panel": panel, "title": t, "baseline": baseline, "bars": bars, "labels": labels, "xs": xs, "base_y": base_y}


def make_caption(msg: str, accent: str = C_GOLD) -> VGroup:
    pill = RoundedRectangle(
        corner_radius=0.10, width=13.2, height=0.52,
        fill_color="#1B2028", fill_opacity=1.0,
        stroke_color=accent, stroke_width=1.5,
    ).to_edge(DOWN, buff=0.16)
    txt = Text(msg, font="Liberation Sans", font_size=15.5, color=C_WHITE, weight=BOLD).move_to(pill)
    if txt.width > 12.7:
        txt.scale(12.7 / txt.width)
    return VGroup(pill, txt)


class CodeFlowVisualQUpdate(Scene):
    def construct(self):
        self.camera.background_color = BG_CANVAS

        # Header
        title = Text("How One Training Step Reshapes Q-Values", font="Liberation Sans", font_size=28, color=C_WHITE, weight=BOLD)
        title.to_edge(UP, buff=0.18)
        sub = Text("Visualizing DQN's TD Backup, Error Clipping & Target Sync — Zero Number Clutter", font="Liberation Sans", font_size=14.5, color=C_MUTED)
        sub.next_to(title, DOWN, buff=0.06)
        hline = Line(LEFT * 6.5, RIGHT * 6.5, color=C_BLUE, stroke_width=1.8).next_to(sub, DOWN, buff=0.08)
        self.play(FadeIn(VGroup(title, sub, hline), run_time=0.5))

        # --- TOP-RIGHT: Compact VS Code Dark+ Pseudocode ---
        pseudo_lines = [
            "y = r + γ * max Q_target(s')",
            "q = Q_policy(s)[action]",
            "err = clip(y - q, -1, +1)",
            "Q_policy(s)[action] += α * err",
            "# every 10,000 updates:",
            "Q_target ← Q_policy",
        ]
        code_card = CompactPseudocodeCard("agent_update.py (pseudocode)", pseudo_lines, width=4.95, height=3.15)
        code_card.group.move_to([4.12, 1.00, 0])

        # --- BOTTOM-RIGHT: Live Mini Pong Context ---
        pong = make_mini_pong(width=4.95, height=2.25)
        pong["group"].move_to([4.12, -1.85, 0])

        # --- LARGE LEFT CANVAS: Policy Q(s,a) Bars + Frozen Target Q(s',a') Bars ---
        base_y = -2.18
        policy_ch = make_bar_chart_panel(
            "Policy Net  Q(s, a; θ)", C_BLUE,
            heights=[1.25, 0.70, 1.15, 0.95],  # UP starts LOW (1.15)
            base_y=base_y, center_x=-4.65, width=3.65, panel_h=5.55,
        )
        target_ch = make_bar_chart_panel(
            "Target Net  Q(s', a'; θ⁻) ❄", C_PURPLE,
            heights=[1.40, 0.95, 2.95, 1.85],  # UP is TALLEST (2.95)
            base_y=base_y, center_x=-0.75, width=3.65, panel_h=5.55,
        )

        cap = make_caption("Step 1: Frozen Target Net evaluates next state s' — tallest bar sets the TD target line y", C_PURPLE)

        self.play(
            FadeIn(policy_ch["group"]), FadeIn(target_ch["group"]),
            FadeIn(code_card.group), FadeIn(pong["group"]), FadeIn(cap),
            run_time=0.85,
        )
        # Animate mini Pong paddle moving UP + ball hitting paddle -> s'
        self.play(
            pong["p_right"].animate.shift(UP * 0.42),
            pong["ball"].animate.move_to([pong["box"].get_right()[0] - 0.52, pong["box"].get_center()[1] + 0.08, 0]),
            FadeOut(pong["up_arr"]), FadeOut(pong["up_txt"]),
            run_time=0.75,
        )
        self.wait(0.4)

        # --- STEP 1: Line 0 -> max Q_target(s') + reward -> Golden Target Line y ---
        max_bar = target_ch["bars"][2]  # UP in target
        target_y_level = base_y + 3.45  # max bar height (2.95) + reward boost (0.50)

        # Dim non-max bars in Target, glow UP bar
        dim_t = [target_ch["bars"][i].animate.set_opacity(0.25) for i in (0, 1, 3)]
        max_glow = max_bar.animate.set_fill(C_PURPLE, opacity=1.0).set_stroke(C_GOLD, width=3.0)

        # Small "+r" reward cap stacked on top of max bar
        r_cap = RoundedRectangle(
            corner_radius=0.04, width=0.56, height=0.50,
            fill_color=C_GOLD, fill_opacity=0.88, stroke_color=C_WHITE, stroke_width=1.0,
        ).move_to([target_ch["xs"][2], base_y + 2.95 + 0.25, 0])
        r_lbl = Text("+r", font="Liberation Mono", font_size=12, color="#16181D", weight=BOLD).move_to(r_cap)

        # Golden horizontal dashed Target Line y shooting from Target chart across to Policy chart!
        target_line = DashedLine(
            [policy_ch["panel"].get_left()[0] + 0.22, target_y_level, 0],
            [target_ch["xs"][2] + 0.35, target_y_level, 0],
            color=C_GOLD, stroke_width=2.8, dash_length=0.11,
        )
        y_tag = VGroup(
            RoundedRectangle(corner_radius=0.06, width=1.18, height=0.34, fill_color="#332A12", fill_opacity=1.0, stroke_color=C_GOLD, stroke_width=1.5),
            Text("Target y", font="Liberation Mono", font_size=12, color=C_GOLD, weight=BOLD),
        )
        y_tag[1].move_to(y_tag[0])
        y_tag.move_to([policy_ch["panel"].get_left()[0] + 0.85, target_y_level + 0.28, 0])

        self.play(*dim_t, max_glow, FadeIn(r_cap, shift=DOWN * 0.2), FadeIn(r_lbl), run_time=0.8)
        self.play(Create(target_line), FadeIn(y_tag), run_time=0.85)
        self.wait(1.3)

        # --- STEP 2: Line 1 -> q = Q_policy(s)[action] (Select ONLY UP bar in Policy) ---
        cap2 = make_caption("Step 2: Select ONLY the executed action (UP) — the gap to Target y is the TD error", C_BLUE)
        pol_up = policy_ch["bars"][2]
        dim_p = [policy_ch["bars"][i].animate.set_opacity(0.20) for i in (0, 1, 3)]
        pol_glow = pol_up.animate.set_fill(C_BLUE, opacity=1.0).set_stroke(C_WHITE, width=2.8)
        sel_ring = SurroundingRectangle(VGroup(pol_up, policy_ch["labels"][2]), color=C_BLUE, buff=0.08, corner_radius=0.08, stroke_width=2.2)

        # Big red vertical TD error arrow spanning the gap from pol_up top to target_y_level
        gap_x = policy_ch["xs"][2]
        gap_bot = base_y + 1.15 + 0.04
        gap_top = target_y_level - 0.04
        err_arrow = DoubleArrow(
            [gap_x, gap_bot, 0], [gap_x, gap_top, 0],
            buff=0, color=C_RED, stroke_width=4.5, max_tip_length_to_length_ratio=0.14,
        )
        err_lbl = Text("large error!", font="Liberation Sans", font_size=12.5, color=C_RED, weight=BOLD)
        err_lbl.next_to(err_arrow, RIGHT, buff=0.10)

        self.play(code_card.step_to(1), Transform(cap, cap2), *dim_p, pol_glow, Create(sel_ring), run_time=0.85)
        self.play(GrowArrow(err_arrow), FadeIn(err_lbl), run_time=0.75)
        self.wait(1.4)

        # --- STEP 3: Line 2 -> clip(y - q, -1, +1) (Clamp jaws visually compress red arrow!) ---
        cap3 = make_caption("Step 3: Huber clip clamps the oversized error arrow so one extreme sample can't explode Q", C_GREEN)
        clamped_top = gap_bot + 1.15  # visibly shorter bounded arrow
        clamp_bar = Line(
            [gap_x - 0.42, clamped_top, 0], [gap_x + 0.42, clamped_top, 0],
            color=C_GREEN, stroke_width=3.2,
        )
        clamp_tag = Text("clip ≤ 1", font="Liberation Mono", font_size=11.5, color=C_GREEN, weight=BOLD)
        clamp_tag.next_to(clamp_bar, RIGHT, buff=0.08)

        clamped_arrow = Arrow(
            [gap_x, gap_bot, 0], [gap_x, clamped_top - 0.04, 0],
            buff=0, color=C_GREEN, stroke_width=5.0, max_tip_length_to_length_ratio=0.22,
        )

        self.play(
            code_card.step_to(2), Transform(cap, cap3),
            Create(clamp_bar), FadeIn(clamp_tag),
            Transform(err_arrow, clamped_arrow), FadeOut(err_lbl),
            run_time=0.95,
        )
        self.wait(1.4)

        # --- STEP 4: Line 3 -> Physically pull ONLY the chosen UP bar upward! ---
        cap4 = make_caption("Step 4: Gradient step pulls ONLY the chosen UP bar upward toward y — Target θ⁻ stays frozen!", C_GOLD)
        new_h = 2.20
        new_pol_up = RoundedRectangle(
            corner_radius=0.06, width=0.56, height=new_h,
            fill_color=C_GOLD, fill_opacity=0.92,
            stroke_color=C_WHITE, stroke_width=2.6,
        ).move_to([gap_x, base_y + new_h / 2.0, 0])
        new_sel_ring = SurroundingRectangle(VGroup(new_pol_up, policy_ch["labels"][2]), color=C_GOLD, buff=0.08, corner_radius=0.08, stroke_width=2.4)

        self.play(
            code_card.step_to(3), Transform(cap, cap4),
            Transform(pol_up, new_pol_up),
            Transform(sel_ring, new_sel_ring),
            FadeOut(err_arrow), FadeOut(clamp_bar), FadeOut(clamp_tag),
            run_time=1.05,
        )
        # Restore opacity of other Policy bars so full updated Policy shape is visible
        self.play(*[policy_ch["bars"][i].animate.set_opacity(0.80) for i in (0, 1, 3)], FadeOut(sel_ring), run_time=0.55)
        self.wait(1.3)

        # --- STEP 5: Line 5 -> Q_target ← Q_policy (Wave sync morphs Target bars to match Policy!) ---
        cap5 = make_caption("Step 5: Every 10,000 updates, Target Net θ⁻ syncs its bar heights to match Policy θ", C_GOLD)
        sync_arc = CurvedArrow(
            policy_ch["panel"].get_top() + UP * 0.05 + RIGHT * 0.4,
            target_ch["panel"].get_top() + UP * 0.05 + LEFT * 0.4,
            angle=-0.38, color=C_GOLD, stroke_width=3.6,
        )
        # Morph all 4 target bars to match updated Policy heights [1.25, 0.70, 2.20, 0.95]
        new_t_heights = [1.25, 0.70, 2.20, 0.95]
        morph_t = []
        for i, nh in enumerate(new_t_heights):
            nb = RoundedRectangle(
                corner_radius=0.06, width=0.56, height=nh,
                fill_color=C_PURPLE, fill_opacity=0.88,
                stroke_color=C_GOLD, stroke_width=1.8,
            ).move_to([target_ch["xs"][i], base_y + nh / 2.0, 0])
            morph_t.append(Transform(target_ch["bars"][i], nb))

        new_t_title = Text("Target Net  Q(s', a'; θ⁻) ✓", font="Liberation Sans", font_size=15, color=C_GOLD, weight=BOLD)
        new_t_title.move_to(target_ch["title"])

        self.play(
            code_card.step_to(5), Transform(cap, cap5),
            FadeOut(r_cap), FadeOut(r_lbl), FadeOut(target_line), FadeOut(y_tag),
            Create(sync_arc),
            target_ch["panel"].animate.set_stroke(C_GOLD, width=2.4),
            Transform(target_ch["title"], new_t_title),
            *morph_t,
            run_time=1.15,
        )
        self.wait(2.2)
