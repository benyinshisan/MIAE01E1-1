"""Clean-slate 3Blue1Brown visual system built from the `manim` skill.

Design pillars (`rules/visual-design-principles.md`, `rules/color-palettes.md`,
`rules/production-quality.md`, `templates/style.py`):
- Studio deep charcoal-black canvas (#121419) so semantic 3b1b colors glow cleanly
- Zero PowerPoint chrome (no persistent grey subtitle bars or boxed UI clutter)
- Strict semantic palette:
    AGENT / ACTION  = BLUE_C (#58C4DD)
    STATE / PIXELS  = TEAL_C (#5CD0B3)
    REWARD / FOCUS  = YELLOW / GOLD_C
    POSITIVE / WIN  = GREEN_C
    OPPONENT / ERR  = RED_C
    ENVIRONMENT     = PURPLE_C
- Opacity layering contract: PRIMARY=1.0, CONTEXT=0.35, DIM=0.12
- Zero LaTeX runtime dependency (crisp Cambria / Cambria Math / Consolas via Pango)
"""

from __future__ import annotations

import numpy as np
from manim import (
    BLUE_A,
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
    PURPLE_C,
    PURPLE_E,
    RED_C,
    RED_E,
    RIGHT,
    TEAL_A,
    TEAL_C,
    TEAL_E,
    UP,
    WHITE,
    YELLOW,
    DashedLine,
    Dot,
    Line,
    ManimColor,
    MarkupText,
    Rectangle,
    RoundedRectangle,
    Scene,
    Square,
    SurroundingRectangle,
    Text,
    VGroup,
    interpolate_color,
)

# ── Semantic Color System (Color as Semantic Data — Principle #9) ───────────
BG_CANVAS = "#121419"       # Deep studio 3b1b blackboard
ARENA_BG = "#090B10"        # Subtle dark playfield inside studio canvas

C = {
    "agent": BLUE_C,
    "agent_fill": BLUE_E,
    "state": TEAL_C,
    "state_fill": TEAL_E,
    "reward": YELLOW,
    "gold": GOLD_C,
    "pos": GREEN_C,
    "pos_fill": GREEN_E,
    "neg": RED_C,
    "neg_fill": RED_E,
    "env": PURPLE_C,
    "env_fill": PURPLE_E,
    "text": WHITE,
    "sub": GREY_A,
    "muted": GREY_B,
    "dim": GREY_C,
    "grid": GREY_D,
}

# ── Opacity Layering Contract (Principle #2 & production-quality.md §8) ─────
PRIMARY_OP = 1.0
CONTEXT_OP = 0.35
DIM_OP = 0.12

# ── Typography & Safe Layout Constants ──────────────────────────────────────
FONT_SERIF = "Cambria"
FONT_MATH = "Cambria Math"
FONT_SANS = "Segoe UI"
FONT_MONO = "Consolas"

SAFE_W = 12.6
CAPTION_W = 12.2
CAPTION_BUFF = 0.48
TOP_BUFF = 0.36


def setup_canvas(scene: Scene) -> None:
    """Initialize deep studio 3Blue1Brown canvas."""
    scene.camera.background_color = ManimColor(BG_CANVAS)


def serif(text: str, size: int = 28, color: str = WHITE, max_width: float | None = None) -> Text:
    mob = Text(text, font=FONT_SERIF, font_size=size, color=color)
    if max_width is not None and mob.width > max_width:
        mob.scale_to_fit_width(max_width)
    return mob


def sans(text: str, size: int = 18, color: str = GREY_B, max_width: float | None = None) -> Text:
    mob = Text(text, font=FONT_SANS, font_size=size, color=color)
    if max_width is not None and mob.width > max_width:
        mob.scale_to_fit_width(max_width)
    return mob


def mono(text: str, size: int = 18, color: str = WHITE) -> Text:
    return Text(text, font=FONT_MONO, font_size=size, color=color)


def math_markup(markup: str, size: int = 28, color: str = WHITE) -> MarkupText:
    return MarkupText(markup, font=FONT_MATH, font_size=size, color=color)


def math_var(sym: str, sub: str | None = None, sup: str | None = None, size: int = 28, color: str = WHITE) -> MarkupText:
    body = f"<i>{sym}</i>"
    if sub:
        body += f'<span size="64%" rise="-3000">{sub}</span>'
    if sup:
        body += f'<span size="64%" rise="4200">{sup}</span>'
    return math_markup(body, size=size, color=color)


def concept_with_sym(word: str, sym: str, sub: str, color: str, size: int = 23) -> VGroup:
    w = serif(word, size=size, color=color)
    v = math_var(sym, sub=sub, size=size + 2, color=color)
    v.next_to(w, RIGHT, buff=0.10).align_to(w, UP).shift(DOWN * 0.02)
    return VGroup(w, v)


def minimal_title(text: str, color: str = WHITE, size: int = 38) -> Text:
    """Clean 3b1b top title — zero PPT underline/subtitle clutter."""
    mob = serif(text, size=size, color=color, max_width=12.4)
    mob.to_edge(UP, buff=TOP_BUFF)
    return mob


def caption_zone(text: str, color: str = GREY_A, size: int = 23) -> Text:
    """Caption Zone (Principle #16): strictly reserved bottom band y < -2.6."""
    mob = serif(text, size=size, color=color, max_width=CAPTION_W)
    mob.move_to(ORIGIN).to_edge(DOWN, buff=CAPTION_BUFF)
    return mob


def make_orbital_node(
    title: str,
    subtitle: str,
    stroke: str,
    fill: str,
    width: float = 2.75,
    height: float = 1.02,
) -> VGroup:
    """Luminous 3b1b stadium node with soft outer halo (no flat PowerPoint card)."""
    halo = RoundedRectangle(
        corner_radius=height / 2,
        width=width + 0.12,
        height=height + 0.12,
        stroke_color=stroke,
        stroke_width=1.4,
        stroke_opacity=0.28,
        fill_opacity=0.0,
    )
    core = RoundedRectangle(
        corner_radius=height / 2,
        width=width,
        height=height,
        stroke_color=stroke,
        stroke_width=2.6,
        fill_color=fill,
        fill_opacity=0.30,
    )
    t_mob = serif(title, size=25, color=stroke)
    s_mob = sans(subtitle, size=13, color=GREY_A)
    labels = VGroup(t_mob, s_mob).arrange(DOWN, buff=0.05)
    labels.move_to(core.get_center())
    return VGroup(halo, core, labels)


class LuminousPongArena(VGroup):
    """Minimalist 3Blue1Brown Atari Pong arena: luminous rails, soft playfield, crisp geometry."""

    def __init__(self, width: float = 7.2, height: float = 4.3, **kwargs):
        super().__init__(**kwargs)
        self.arena_w = width
        self.arena_h = height

        self.bg = Rectangle(
            width=width,
            height=height,
            stroke_width=0.0,
            fill_color=ARENA_BG,
            fill_opacity=0.95,
        )
        # Luminous top & bottom arcade rails + ultra-subtle side hairlines
        half_w, half_h = width / 2, height / 2
        self.top_rail = Line(
            LEFT * half_w + UP * half_h,
            RIGHT * half_w + UP * half_h,
            stroke_color=GREY_A,
            stroke_width=2.6,
        )
        self.bot_rail = Line(
            LEFT * half_w + DOWN * half_h,
            RIGHT * half_w + DOWN * half_h,
            stroke_color=GREY_A,
            stroke_width=2.6,
        )
        self.left_edge = Line(
            LEFT * half_w + UP * half_h,
            LEFT * half_w + DOWN * half_h,
            stroke_color=GREY_D,
            stroke_width=1.2,
            stroke_opacity=0.45,
        )
        self.right_edge = Line(
            RIGHT * half_w + UP * half_h,
            RIGHT * half_w + DOWN * half_h,
            stroke_color=GREY_D,
            stroke_width=1.2,
            stroke_opacity=0.45,
        )
        self.frame_group = VGroup(self.top_rail, self.bot_rail, self.left_edge, self.right_edge)

        self.net = DashedLine(
            UP * (half_h - 0.14),
            DOWN * (half_h - 0.14),
            dash_length=0.14,
            dashed_ratio=0.45,
            stroke_color=GREY_C,
            stroke_width=1.6,
            stroke_opacity=0.45,
        )

        self.left_score = mono("0", size=34, color=GREY_C)
        self.right_score = mono("0", size=34, color=C["agent"])
        self.left_score.move_to(LEFT * (width * 0.14) + UP * (height * 0.35))
        self.right_score.move_to(RIGHT * (width * 0.14) + UP * (height * 0.35))

        pw = width * 0.024
        ph = height * 0.21
        self.left_paddle = RoundedRectangle(
            corner_radius=0.03,
            width=pw,
            height=ph,
            fill_color=C["neg"],
            fill_opacity=0.92,
            stroke_color=C["neg"],
            stroke_width=1.4,
        ).move_to(LEFT * (width * 0.43))

        self.right_paddle = RoundedRectangle(
            corner_radius=0.03,
            width=pw,
            height=ph,
            fill_color=C["agent"],
            fill_opacity=0.95,
            stroke_color=BLUE_A,
            stroke_width=1.5,
        ).move_to(RIGHT * (width * 0.43))

        self.ball = Dot(radius=height * 0.023, color=WHITE)
        self.ball.move_to(ORIGIN)

        self.add(
            self.bg,
            self.frame_group,
            self.net,
            self.left_score,
            self.right_score,
            self.left_paddle,
            self.right_paddle,
            self.ball,
        )

    def pt(self, nx: float, ny: float) -> np.ndarray:
        c = self.bg.get_center()
        return c + RIGHT * (nx * self.bg.width / 2) + UP * (ny * self.bg.height / 2)

    def make_score(self, side: str, val: int) -> Text:
        target = self.right_score if side == "right" else self.left_score
        col = C["agent"] if side == "right" else GREY_C
        mob = mono(str(val), size=34, color=col)
        mob.match_height(target).move_to(target.get_center())
        return mob


def make_pixel_heatmap(cell_size: float = 0.42) -> VGroup:
    """Catalog #25: Rich luminance heatmap (7x7 zoomed crop of ball + right paddle)."""
    grid_vals = [
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 185, 0],
        [0, 236, 236, 0, 0, 210, 0],
        [0, 236, 236, 0, 0, 210, 0],
        [0, 0, 0, 0, 0, 210, 0],
        [0, 0, 0, 0, 0, 185, 0],
        [0, 0, 0, 0, 0, 0, 0],
    ]
    base_dark = ManimColor("#12161E")
    cells = VGroup()
    for r in range(7):
        for col_idx in range(7):
            v = grid_vals[r][col_idx]
            alpha = v / 255.0
            if v == 0:
                fill_col = base_dark
                op = 0.94
            elif col_idx < 4:
                fill_col = interpolate_color(base_dark, WHITE, alpha)
                op = 0.95
            else:
                fill_col = interpolate_color(TEAL_E, BLUE_B, alpha)
                op = 0.90
            sq = Square(
                side_length=cell_size,
                stroke_color=GREY_D,
                stroke_width=0.9,
                fill_color=fill_col,
                fill_opacity=op,
            )
            txt_col = "#0B0D12" if alpha > 0.60 else GREY_C
            num = mono(str(v), size=11, color=txt_col).move_to(sq.get_center())
            cells.add(VGroup(sq, num))
    cells.arrange_in_grid(rows=7, cols=7, buff=0.022)
    return cells


def make_uint8_ramp(width: float = 3.0) -> VGroup:
    """Smooth 0..255 uint8 intensity gradient bar."""
    n = 20
    seg_w = width / n
    base_dark = ManimColor("#12161E")
    segs = VGroup(
        *[
            Rectangle(
                width=seg_w,
                height=0.14,
                stroke_width=0,
                fill_color=interpolate_color(base_dark, WHITE, i / (n - 1)),
                fill_opacity=0.96,
            )
            for i in range(n)
        ]
    ).arrange(RIGHT, buff=0)
    box = SurroundingRectangle(segs, color=GREY_C, buff=0, stroke_width=1.0)
    l0 = mono("0", size=12, color=GREY_B).next_to(box, LEFT, buff=0.10)
    l255 = mono("255", size=12, color=WHITE).next_to(box, RIGHT, buff=0.10)
    cap = sans("uint8 grayscale intensity", size=12, color=GREY_B).next_to(box, DOWN, buff=0.07)
    return VGroup(segs, box, l0, l255, cap)
