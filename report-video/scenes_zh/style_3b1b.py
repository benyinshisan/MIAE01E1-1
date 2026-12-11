"""Authentic 3Blue1Brown visual styling & primitives for ManimCE.

Refined following `adithya-s-k/manim_skill` (manim-composer + manimce-best-practices):
- Classic 3b1b dark charcoal canvas (#1C1C1C), no distracting background grid unless plotting
- Native Manim shade hierarchy (BLUE_C/E, TEAL_C/E, GREEN_C, YELLOW, RED_C, PURPLE_C/E, GREY_A..E)
- Translucent colored fills (opacity 0.18-0.28) + crisp strokes (DrawBorderThenFill)
- ShowPassingFlash, TracedPath, Circumscribe, LaggedStart, and MovingCameraScene zoom/pan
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
    Circle,
    DashedLine,
    Dot,
    Line,
    ManimColor,
    MarkupText,
    RoundedRectangle,
    Scene,
    Square,
    Text,
    VGroup,
    interpolate_color,
)

# ---------------------------------------------------------------------------
# Classic 3Blue1Brown Palette (aligned with manim_skill visual-techniques.md)
# ---------------------------------------------------------------------------
BG_3B1B = "#1A1B26"        # Classic 3b1b dark charcoal
COURT_BG = "#141620"       # Deep matte black for Pong screen inside charcoal canvas

TEXT_MAIN = ManimColor("#C0CAF5")          # Pure crisp white for primary 3b1b typography
TEXT_SUB = ManimColor("#7882A4")          # Soft grey for secondary annotations
TEXT_DIM = ManimColor("#565F89")

C_AGENT = ManimColor("#7DCFFF")           # #58C4DD - Agent / Policy / Action
C_AGENT_FILL = ManimColor("#243559")
C_STATE = ManimColor("#73DACA")           # #5CD0B3 - State / Observation / Pixels
C_STATE_FILL = ManimColor("#256E5E")
C_REWARD = ManimColor("#FFD447")          # #FFFF00 - Key highlights / Reward signal
C_POS = ManimColor("#9ECE6A")            # #83C167 - Positive reward (+1) / Win
C_NEG = ManimColor("#F7768E")              # #FC6255 - Negative reward (-1) / Opponent
C_ENV = ManimColor("#BB9AF7")           # #9A72AC - Environment / Dynamics
C_ENV_FILL = ManimColor("#2E2A4A")

# Typography (Computer Modern-like serif + clean sans/mono fallback on Windows)
FONT_SERIF = "Noto Serif SC"
FONT_MATH = "Noto Serif SC"
FONT_SANS = "Noto Sans SC"
FONT_MONO = "Noto Sans SC"

# ---------------------------------------------------------------------------
# Manim Skill Layout & Opacity Contract (rules/production-quality.md)
# ---------------------------------------------------------------------------
PRIMARY_OPACITY = 1.0     # Active element being explained right now
CONTEXT_OPACITY = 0.35    # Persistent context (visible, non-competing)
DIM_OPACITY = 0.14        # Aggressive dimming on dark #1C1C1C canvas
GRID_OPACITY = 0.16       # Structural guides & subtle axes lines

SAFE_WIDTH = 12.6         # Max width inside 14.2-unit frame (0.8 margin/side)
CAPTION_MAX_WIDTH = 12.2  # Caption zone width cap
TITLE_BUFF = 0.28         # Top safe-zone buff (leaves room for centered subtitle)
CAPTION_BUFF = 0.48       # Bottom caption zone buff (y < -2.5 contract)


def safe_text(
    text: str,
    font: str = FONT_SERIF,
    font_size: int = 24,
    color: str = TEXT_MAIN,
    max_width: float = SAFE_WIDTH,
) -> Text:
    """Create text guaranteed never to overflow horizontal safe bounds."""
    mob = Text(text, font=font, font_size=font_size, color=color)
    if mob.width > max_width:
        mob.scale_to_fit_width(max_width)
    return mob


def make_header_group(
    title_text: str,
    subtitle_text: str | None = None,
    title_size: int = 36,
    underline_color: str = GREY_B,
    subtitle_color: str = GREY_B,
) -> tuple[Text, Line, Text | None]:
    """Consistent top safe-zone header: centered title, underline, optional centered subtitle."""
    title = safe_text(title_text, font=FONT_SERIF, font_size=title_size, color=TEXT_MAIN, max_width=12.4)
    title.to_edge(UP, buff=TITLE_BUFF)
    underline = make_underline(title, color=underline_color, buff=0.07)
    subtitle = None
    if subtitle_text:
        subtitle = safe_text(
            subtitle_text,
            font=FONT_SANS,
            font_size=15,
            color=subtitle_color,
            max_width=11.8,
        )
        subtitle.next_to(underline, DOWN, buff=0.10)
    return title, underline, subtitle


def make_caption_note(
    text: str,
    color: str = GREY_A,
    font_size: int = 22,
    max_width: float = CAPTION_MAX_WIDTH,
    font: str = FONT_SERIF,
) -> Text:
    """Bottom caption-zone note obeying buff >= 0.48 and width cap."""
    mob = safe_text(text, font=font, font_size=font_size, color=color, max_width=max_width)
    mob.to_edge(DOWN, buff=CAPTION_BUFF)
    return mob


def make_pill_badge(
    text: str,
    color: str = YELLOW,
    fill_color: str = COURT_BG,
    font: str = FONT_MONO,
    font_size: int = 16,
    fill_opacity: float = 0.80,
) -> VGroup:
    """Compact semantic pill for concrete live values (e.g. a_t = UP, r_1 = +1)."""
    lbl = Text(text, font=font, font_size=font_size, color=color)
    bg = RoundedRectangle(
        corner_radius=0.08,
        width=lbl.width + 0.28,
        height=lbl.height + 0.18,
        stroke_color=color,
        stroke_width=1.8,
        fill_color=fill_color,
        fill_opacity=fill_opacity,
    )
    lbl.move_to(bg.get_center())
    return VGroup(bg, lbl)


def setup_3b1b_scene(scene: Scene, bg_color: str = BG_3B1B) -> None:
    """Configure classic 3b1b dark charcoal canvas with zero visual clutter."""
    scene.camera.background_color = ManimColor(bg_color)


def make_title(text: str, font_size: int = 40, color: str = TEXT_MAIN) -> Text:
    return Text(text, font=FONT_SERIF, font_size=font_size, color=color)


def make_serif(text: str, font_size: int = 28, color: str = TEXT_MAIN) -> Text:
    if "θ⁻" in text:
        markup = text.replace("θ⁻", 'θ<span size="68%" rise="4200">−</span>')
        return MarkupText(markup, font=FONT_SERIF, font_size=font_size, color=color)
    return Text(text, font=FONT_SERIF, font_size=font_size, color=color)


def make_label(text: str, font_size: int = 22, color: str = TEXT_SUB) -> Text:
    if "θ⁻" in text:
        markup = text.replace("θ⁻", 'θ<span size="68%" rise="4200">−</span>')
        return MarkupText(markup, font=FONT_SANS, font_size=font_size, color=color)
    return Text(text, font=FONT_SANS, font_size=font_size, color=color)


def make_math(markup: str, font_size: int = 28, color: str = TEXT_MAIN) -> MarkupText:
    """Render clean italic math symbols via Pango Markup (fast, LaTeX-free)."""
    return MarkupText(markup, font=FONT_MATH, font_size=font_size, color=color)


def math_var(symbol: str, sub: str | None = None, color: str = TEXT_MAIN, font_size: int = 28) -> MarkupText:
    if sub:
        markup = f'<i>{symbol}</i><span size="64%" rise="-3000">{sub}</span>'
    else:
        markup = f"<i>{symbol}</i>"
    return make_math(markup, font_size=font_size, color=color)


def make_term_with_var(term: str, sym: str, sub: str, color: str, font_size: int = 25) -> VGroup:
    """Baseline-aligned serif concept name paired with italic math symbol."""
    word = make_serif(term, font_size=font_size, color=color)
    var = math_var(sym, sub, color=color, font_size=font_size + 1)
    var.next_to(word, RIGHT, buff=0.11)
    var.align_to(word, UP).shift(DOWN * 0.03)
    return VGroup(word, var)


def make_underline(title_mob: Text, color: str = GREY_B, buff: float = 0.09) -> Line:
    y = title_mob.get_bottom()[1] - buff
    return Line(
        [title_mob.get_left()[0], y, 0],
        [title_mob.get_right()[0], y, 0],
        stroke_color=color,
        stroke_width=1.8,
        stroke_opacity=0.65,
    )


def make_3b1b_node(
    title: str,
    subtitle: str | None = None,
    stroke_color: str = C_AGENT,
    fill_color: str = C_AGENT_FILL,
    width: float = 2.9,
    height: float = 1.05,
    title_size: int = 28,
    subtitle_size: int = 15,
) -> VGroup:
    """Authentic 3b1b translucent tinted rectangle with crisp colored stroke (no SaaS neon glow)."""
    box = RoundedRectangle(
        corner_radius=0.12,
        width=width,
        height=height,
        stroke_color=stroke_color,
        stroke_width=2.5,
        fill_color=fill_color,
        fill_opacity=0.26,
    )
    t_mob = make_serif(title, font_size=title_size, color=stroke_color)
    if subtitle:
        s_mob = make_label(subtitle, font_size=subtitle_size, color=GREY_A)
        text_group = VGroup(t_mob, s_mob).arrange(DOWN, buff=0.08)
    else:
        text_group = VGroup(t_mob)
    text_group.move_to(box.get_center())
    return VGroup(box, text_group)


def make_pixel_patch(rows: int = 7, cols: int = 7, cell_size: float = 0.34) -> VGroup:
    """3b1b-style pixel matrix showing how the agent actually sees a zoomed Pong patch."""
    # Mini pattern: white ball near center-left, blue/bright paddle column on right
    intensities = [
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 185, 0],
        [0, 236, 236, 0, 0, 210, 0],
        [0, 236, 236, 0, 0, 210, 0],
        [0, 0, 0, 0, 0, 210, 0],
        [0, 0, 0, 0, 0, 185, 0],
        [0, 0, 0, 0, 0, 0, 0],
    ]
    cells = VGroup()
    for r in range(rows):
        for c in range(cols):
            val = intensities[r][c]
            alpha = val / 255.0
            fill = interpolate_color(GREY_E, WHITE if c < 4 else BLUE_B, alpha)
            sq = Square(
                side_length=cell_size,
                stroke_color=GREY_D,
                stroke_width=1.0,
                fill_color=fill,
                fill_opacity=0.22 + 0.72 * alpha,
            )
            num_color = "#141620" if alpha > 0.65 else GREY_C
            num = Text(str(val), font=FONT_MONO, font_size=10, color=num_color)
            num.move_to(sq.get_center())
            cells.add(VGroup(sq, num))
    cells.arrange_in_grid(rows=rows, cols=cols, buff=0.025)
    return cells


class PongCourt(VGroup):
    """Minimalist 3b1b-styled Atari Pong court with clean geometry and scoreboard."""

    def __init__(
        self,
        width: float = 6.2,
        height: float = 3.9,
        left_color: str = C_NEG,
        right_color: str = C_AGENT,
        ball_color: str = WHITE,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.court_w = width
        self.court_h = height

        self.frame = RoundedRectangle(
            corner_radius=0.08,
            width=width,
            height=height,
            stroke_color=GREY_B,
            stroke_width=2.2,
            fill_color=COURT_BG,
            fill_opacity=0.96,
        )

        self.net = DashedLine(
            start=UP * (height / 2 - 0.14),
            end=DOWN * (height / 2 - 0.14),
            dash_length=0.15,
            dashed_ratio=0.45,
            stroke_color=GREY_D,
            stroke_width=1.8,
        )

        self.left_score = Text("0", font=FONT_MONO, font_size=34, color=GREY_C)
        self.right_score = Text("0", font=FONT_MONO, font_size=34, color=right_color)
        self.left_score.move_to(LEFT * (width * 0.14) + UP * (height * 0.36))
        self.right_score.move_to(RIGHT * (width * 0.14) + UP * (height * 0.36))

        paddle_w = width * 0.026
        paddle_h = height * 0.21
        self.left_paddle = RoundedRectangle(
            corner_radius=0.03,
            width=paddle_w,
            height=paddle_h,
            fill_color=left_color,
            fill_opacity=0.92,
            stroke_color=left_color,
            stroke_width=1.2,
        )
        self.right_paddle = RoundedRectangle(
            corner_radius=0.03,
            width=paddle_w,
            height=paddle_h,
            fill_color=right_color,
            fill_opacity=0.92,
            stroke_color=right_color,
            stroke_width=1.2,
        )
        self.left_paddle.move_to(LEFT * (width * 0.43))
        self.right_paddle.move_to(RIGHT * (width * 0.43))

        ball_r = height * 0.024
        self.ball = Dot(radius=ball_r, color=ball_color)
        self.ball.move_to(ORIGIN)

        self.add(
            self.frame,
            self.net,
            self.left_score,
            self.right_score,
            self.left_paddle,
            self.right_paddle,
            self.ball,
        )

    def court_point(self, nx: float, ny: float):
        center = self.frame.get_center()
        half_w = self.frame.width / 2
        half_h = self.frame.height / 2
        return center + RIGHT * (nx * half_w) + UP * (ny * half_h)

    def make_score_mob(self, side: str, value: int) -> Text:
        color = C_AGENT if side == "right" else GREY_C
        target = self.right_score if side == "right" else self.left_score
        mob = Text(str(value), font=FONT_MONO, font_size=34, color=color)
        mob.match_height(target)
        mob.move_to(target.get_center())
        return mob
