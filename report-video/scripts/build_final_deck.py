"""Build the unified 30-slide offline 3Blue1Brown-style presentation for MIAE01.

Produces:
1. report-video/renders/MIAE01-Final-Presentation.pptx
   - 30 slides (20.000 x 11.250 in, matching manim-slides 1920x1080 @ 96 dpi)
   - 8 static TokyoNight PPTX slides (P1.1, P1.2, P2, P3, P4.1, P4.2, P5.1, P5.2)
   - 22 auto-playing 1080p60 embedded MP4 animation slides:
       * Compressed manim-slides chapters: A1' (4), A2' (3), A3 (4), A4' (2), A5 (5)
       * 4 flagship 3b1b code-flow animations: s14 (P10), s16 (P11), s15 (P12), s17 (P21)
   - Global page numbers 1/30 .. 30/30 stamped cleanly at bottom-right on all 30 slides
2. report-video/renders/MIAE01-Final-Presentation-Backup.pdf
   - 30-page static PDF backup (8 static slides + 22 settled 1080p end-frames, same 1/30..30/30)
3. report-video/cache/qa_static/static-*.png
   - Rendered PNG previews of all 8 static slides for visual QA
"""
from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
REPORT_DIR = REPO_ROOT / "report-video"
CACHE_DIR = REPORT_DIR / "cache"
RENDERS_DIR = REPORT_DIR / "renders"

TOTAL_PAGES = 30

# Theme 1 · Minimalist Dark Academic / Borderless 3b1b Blackboard Palette
BG_DARK = RGBColor(0x0F, 0x11, 0x15)
BG_CARD = RGBColor(0x15, 0x19, 0x21)
BG_CODE = RGBColor(0x15, 0x19, 0x21)
C_TEXT = RGBColor(0xF1, 0xF5, 0xF9)
C_MUTED = RGBColor(0x94, 0xA3, 0xB8)
C_FOOT = RGBColor(0x64, 0x74, 0x8B)
C_BLUE = RGBColor(0x58, 0xC4, 0xDD)      # 3b1b steel cyan
C_BLUE_FILL = RGBColor(0x0F, 0x11, 0x15) # borderless void
C_TEAL = RGBColor(0x58, 0xC4, 0xDD)      # unified cyan
C_TEAL_FILL = RGBColor(0x0F, 0x11, 0x15)
C_GREEN = RGBColor(0x83, 0xC1, 0x67)     # 3b1b sage green (data only)
C_GREEN_FILL = RGBColor(0x0F, 0x11, 0x15)
C_RED = RGBColor(0xE0, 0x6C, 0x75)       # muted coral (data only)
C_RED_FILL = RGBColor(0x0F, 0x11, 0x15)
C_GOLD = RGBColor(0xE5, 0xB5, 0x67)      # 3b1b warm gold
C_GOLD_FILL = RGBColor(0x0F, 0x11, 0x15)
C_PURPLE = RGBColor(0x94, 0xA3, 0xB8)    # quiet slate
C_PURPLE_FILL = RGBColor(0x0F, 0x11, 0x15)
C_BORDER = RGBColor(0x26, 0x2B, 0x36)

FONT_SERIF = "Liberation Serif"
FONT_SANS = "Liberation Sans"
FONT_MONO = "Liberation Mono"

SLIDE_W = Inches(20.0)
SLIDE_H = Inches(11.25)

P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"


def set_slide_bg(slide, color: RGBColor = BG_DARK) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_color: RGBColor,
    line_color: RGBColor | None = None,
    line_pt: float = 1.75,
    rounded: bool = True,
):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    if rounded and sh.adjustments:
        sh.adjustments[0] = 0.06
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill_color
    if line_color is not None:
        sh.line.color.rgb = line_color
        sh.line.width = Pt(line_pt)
    else:
        sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    font_name: str = FONT_SANS,
    font_size: float = 20,
    color: RGBColor = C_TEXT,
    bold: bool = False,
    italic: bool = False,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    line_spacing: float = 1.18,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    lines = text.split("\n")
    for idx, line in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        run = p.add_run()
        run.text = line
        run.font.name = font_name
        run.font.size = Pt(font_size)
        run.font.color.rgb = color
        run.font.bold = bold
        run.font.italic = italic
    return tb


def add_header(slide, title: str, subtitle: str, accent: RGBColor = C_BLUE) -> None:
    add_textbox(
        slide, 0.8, 0.36, 18.4, 0.82, title,
        font_name=FONT_SERIF, font_size=39, color=C_TEXT, bold=True, align=PP_ALIGN.CENTER,
    )
    add_rect(slide, 1.8, 1.24, 16.4, 0.018, C_BORDER, line_color=None, rounded=False)
    add_rect(slide, 8.6, 1.23, 2.8, 0.036, accent, line_color=None, rounded=False)
    add_textbox(
        slide, 0.8, 1.34, 18.4, 0.48, subtitle,
        font_name=FONT_SANS, font_size=18.5, color=C_MUTED, align=PP_ALIGN.CENTER,
    )


def add_footer(slide, text: str) -> None:
    add_textbox(
        slide, 0.7, 10.55, 17.3, 0.45, text,
        font_name=FONT_SANS, font_size=15, color=C_FOOT, align=PP_ALIGN.LEFT,
    )


def add_page_number(slide, page_num: int, total_pages: int = TOTAL_PAGES) -> None:
    add_textbox(
        slide, 18.35, 10.52, 1.35, 0.48, f"{page_num}/{total_pages}",
        font_name=FONT_MONO, font_size=16, color=C_MUTED, bold=True, align=PP_ALIGN.RIGHT,
    )


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    body_lines: list[str],
    accent: RGBColor = C_BLUE,
    fill_color: RGBColor = C_BLUE_FILL,
    title_size: float = 24,
    body_size: float = 18.5,
) -> None:
    """Borderless 3b1b floating block: slim left accent rule + serif title + clean chalk text."""
    add_rect(slide, left, top + 0.08, 0.048, max(0.6, height - 0.22), accent, line_color=None, rounded=False)
    add_textbox(
        slide, left + 0.24, top + 0.06, width - 0.30, 0.52, title,
        font_name=FONT_SERIF, font_size=title_size, color=accent, bold=True,
    )
    tb = slide.shapes.add_textbox(
        Inches(left + 0.24), Inches(top + 0.60), Inches(width - 0.30), Inches(height - 0.66)
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, line in enumerate(body_lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(7)
        p.line_spacing = 1.22
        run = p.add_run()
        run.text = line
        run.font.name = FONT_SANS
        run.font.size = Pt(body_size)
        run.font.color.rgb = RGBColor(0xDC, 0xE3, 0xEE)


# ---------------------------------------------------------------------------
# VISUAL-FIRST HELPERS (KPI CARDS + ASPECT-RATIO-SAFE CHART EMBEDDING)
# ---------------------------------------------------------------------------
CHARTS_DIR = CACHE_DIR / "charts"


def add_picture_fitted(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float):
    """Embed a PNG chart centered inside (left, top, max_w, max_h) without distortion."""
    from PIL import Image
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    box_ratio = max_w / max_h
    if ratio >= box_ratio:
        w = max_w
        h = max_w / ratio
        x = left
        y = top + (max_h - h) / 2.0
    else:
        h = max_h
        w = max_h * ratio
        x = left + (max_w - w) / 2.0
        y = top
    return slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def add_kpi_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    big_num: str,
    label: str,
    sub: str = "",
    accent: RGBColor = C_BLUE,
    fill_color: RGBColor = C_BLUE_FILL,
    num_size: float = 36,
) -> None:
    """Borderless 3b1b floating stat anchor: luminous figure + slim hairline + label."""
    add_textbox(
        slide, left + 0.10, top + 0.12, width - 0.20, 0.74, big_num,
        font_name=FONT_MONO, font_size=num_size + 2, color=accent, bold=True, align=PP_ALIGN.CENTER,
    )
    rule_w = min(2.2, width * 0.48)
    add_rect(slide, left + (width - rule_w) / 2.0, top + 0.86, rule_w, 0.025, C_BORDER, line_color=None, rounded=False)
    add_textbox(
        slide, left + 0.10, top + 0.94, width - 0.20, 0.44, label,
        font_name=FONT_SERIF, font_size=18.5, color=C_TEXT, bold=True, align=PP_ALIGN.CENTER,
    )
    if sub:
        add_textbox(
            slide, left + 0.10, top + 1.36, width - 0.20, height - 1.44, sub,
            font_name=FONT_SANS, font_size=14.5, color=C_MUTED, align=PP_ALIGN.CENTER, line_spacing=1.18,
        )


def ensure_charts() -> dict[str, Path]:
    import sys
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import generate_static_charts as gsc
    return gsc.generate_all_charts()


# ---------------------------------------------------------------------------
# 8 STATIC SLIDE BUILDERS (VISUAL-FIRST, LOW-TEXT, CHART-DRIVEN)
# ---------------------------------------------------------------------------

def build_p1_1(slide) -> None:
    """Page 1: Cover — Hero Pong-to-DQN Visual Diagram + Concise Track Pills."""
    set_slide_bg(slide)
    add_textbox(
        slide, 0.8, 0.48, 18.4, 1.05,
        "Replicating & Stress-Testing Nature DQN on Atari Pong",
        font_name=FONT_SERIF, font_size=46, color=C_TEXT, bold=True, align=PP_ALIGN.CENTER,
    )
    add_rect(slide, 2.2, 1.58, 15.6, 0.018, C_BORDER, rounded=False)
    add_rect(slide, 8.2, 1.57, 3.6, 0.036, C_BLUE, rounded=False)
    add_textbox(
        slide, 1.0, 1.72, 18.0, 0.50,
        "Junhao Huang (Part 1–2a)  ·  Kunlong Shen (Part 2b–4a)  ·  Bowen Chen (Part 4b–5)   |   MIAE01 Final Presentation",
        font_name=FONT_SANS, font_size=19, color=C_MUTED, align=PP_ALIGN.CENTER,
    )

    add_picture_fitted(slide, CHARTS_DIR / "chart_p1_arena.png", 1.1, 2.38, 17.8, 5.15)

    add_card(
        slide, 1.1, 7.72, 8.6, 2.50,
        "Track 1 · Single-Player DQN Replication",
        [
            "• 4×84×84 raw pixels → PyTorch Nature DQN (ALE/Pong-v5)",
            "• Live code flows: ε-Greedy, uint8 ReplayBuffer, Bellman TD",
            "• Budget sweep: 2.5M 3-seed archive → 5M matched extension",
        ],
        accent=C_BLUE, fill_color=C_BLUE_FILL, title_size=22, body_size=17.0,
    )
    add_card(
        slide, 10.3, 7.72, 8.6, 2.50,
        "Track 2 · Two-Player Legal Opponent & Indago",
        [
            "• Frozen 5M DQN (Right) vs. legal opponent (Left)",
            "• Causal audit: 64 same-state forks with 8-step legal macros",
            "• Formal study: 4,500 full matches + equal-frame controls",
        ],
        accent=C_TEAL, fill_color=C_TEAL_FILL, title_size=22, body_size=17.0,
    )
    add_footer(slide, "All claims anchored to versioned evidence archives (Issues #25, #28, #40, #41, #44, #56, #57).")


def build_p1_2(slide) -> None:
    """Page 2: Motivation & Scope — Benchmark Chart Left + Crisp RQ Cards Right."""
    set_slide_bg(slide)
    add_header(
        slide,
        "Nature DQN (2015): Motivation, Benchmarks & Two Questions",
        "Part 1 · Why Atari Pong and What Our Experiments Test",
        accent=C_BLUE,
    )

    add_picture_fitted(slide, CHARTS_DIR / "chart_p1_2_benchmark.png", 0.75, 2.05, 11.4, 8.15)

    add_card(
        slide, 12.45, 2.15, 6.75, 2.25,
        "Core Mapping · Raw Pixels → Action",
        [
            "4×84×84 uint8  →  3 Conv + FC512  →  Q*(s, a)",
            "Q*(s, a) = max_π E[ Σ γ^t r_t | s_0=s, a_0=a ]  (49 Atari games)",
        ],
        accent=C_BLUE, fill_color=C_BLUE_FILL, title_size=21.5, body_size=17.2,
    )
    add_card(
        slide, 12.45, 4.65, 6.75, 2.55,
        "RQ1 · Budget & Scaling (1P Pong)",
        [
            "• 2.5M steps (~10M frames) vs. Human (+9.3)",
            "• Matched Δ: 2.5M (−6.72) → 5.0M (+15.36 ± 4.61)",
        ],
        accent=C_GREEN, fill_color=C_GREEN_FILL, title_size=21.5, body_size=17.2,
    )
    add_card(
        slide, 12.45, 7.45, 6.75, 2.60,
        "RQ2 · Q-Audit & Causal Shift (2P)",
        [
            "• Local Q-probe: Q(s, a⁺) > Q(s, a⁻) ?",
            "• Action shift P(a_t | s_t^opp) & equal-frame Δ vs. 0",
        ],
        accent=C_TEAL, fill_color=C_TEAL_FILL, title_size=21.5, body_size=17.2,
    )
    add_footer(slide, "Source: Mnih et al., Nature 518 (2015); course project scope defined in docs/course-report.md.")


def build_p2(slide) -> None:
    """Page 13: Benchmark Protocol & Three Training Clocks (clean visual layout after s15)."""
    set_slide_bg(slide)
    add_header(
        slide,
        "Benchmark Protocol & Three Training Clocks",
        "Single-player ALE/Pong-v5 · independent 30-game final-checkpoint evaluation",
        accent=C_GOLD,
    )

    # Full-width side-by-side visual charts (TD code already animated live on Page 12!)
    add_picture_fitted(slide, CHARTS_DIR / "chart_p2_protocol.png", 0.65, 2.08, 9.25, 5.20)
    add_picture_fitted(slide, CHARTS_DIR / "chart_p2_clocks.png", 10.10, 2.08, 9.25, 5.20)

    # Bottom row: 3 Evaluation KPI badges + 1 Key Deviation Synthesis Card
    add_kpi_card(slide, 0.75, 7.60, 3.60, 2.45, "≤ 30", "Random No-op", "start frames per game", C_BLUE, C_BLUE_FILL, num_size=34)
    add_kpi_card(slide, 4.65, 7.60, 3.60, 2.45, "18,000", "Frame Cap", "real frames / eval episode", C_GOLD, C_GOLD_FILL, num_size=34)
    add_kpi_card(slide, 8.55, 7.60, 3.60, 2.45, "0.05", "Eval ε · 30 Games", "fixed final ckpt (no cherry-pick)", C_GREEN, C_GREEN_FILL, num_size=34)

    add_card(
        slide, 12.45, 7.60, 6.80, 2.45,
        "Three Key Protocol Clocks",
        [
            "• Paper: 50M frames | Torch7: 50M iters | Ours: 2.5M / 5M decisions",
            "• 1 gradient update / 4 eligible decisions; target sync every 10k updates",
        ],
        accent=C_TEAL, fill_color=C_TEAL_FILL, title_size=20.5, body_size=16.5,
    )
    add_footer(slide, "Sources: docs/deviations.md, docs/paper-code-audit.md, miae01_dqn/agent.py (animated on Page 12).")


def build_p3(slide, issue44: dict) -> None:
    """Page 18: Numerical Reproducibility (TF32) & Local Q-Value Diagnostic Boundary."""
    set_slide_bg(slide)
    add_header(
        slide,
        "Engineering Audits: TF32 Reproducibility & Local Q-Value Diagnostic",
        "Fixed-weight replay sensitivity (Issue #57) & next ordinary point probe (Issue #44)",
        accent=C_RED,
    )

    # Left: TF32 exact-match chart (uint8 RAM already animated in s16 on Page 11)
    add_picture_fitted(slide, CHARTS_DIR / "chart_p3_1_tf32.png", 0.65, 2.02, 8.65, 6.05)
    # Right: Funnel + Donut + 95% CI Q-probe chart
    add_picture_fitted(slide, CHARTS_DIR / "chart_p3_2_qprobe.png", 9.55, 2.02, 9.80, 6.05)

    # Bottom synthesis strips
    add_card(
        slide, 0.75, 8.22, 8.55, 2.05,
        "Numerical & Memory Takeaways",
        [
            "• allow_tf32=False restores 4/4 exact replay (vs. 1/4 default CUDA)",
            "• uint8 buffer (Page 11): 22.0 GB → 5.6 GB (~4× RAM saved); 2P runs on Linux/WSL",
        ],
        accent=C_BLUE, fill_color=C_BLUE_FILL, title_size=20.0, body_size=15.8,
    )
    add_card(
        slide, 9.60, 8.22, 9.65, 2.05,
        "Local Q-Probe & 1P → 2P OOD Boundary",
        [
            "• 9/30 (30%, 95% CI 14.3–46.7%) next-point ranking ≠ global return Σ γ^k r_{t+k}",
            "• Visual OOD shift s_t^(2P) ∉ Train(1P) → bridges directly to 2P causal audit (Pages 19–21)",
        ],
        accent=C_RED, fill_color=C_RED_FILL, title_size=20.0, body_size=15.8,
    )
    add_footer(slide, "Sources: docs/evidence/issue-57/pilot/evidence/handoff-*.json & docs/evidence/issue-44/summary.json.")


def build_p4_1(slide, outcomes: list[dict]) -> None:
    """Page 27: Complete-Match Win Rates — Hero Grouped Bar + CI Chart + 3 KPI Cards."""
    set_slide_bg(slide)
    add_header(
        slide,
        "Complete-Match Win Rates Across 3 Fixed 5M Targets",
        "27 runs · 45 checkpoints × 100 sealed families = 4,500 learned games (+ 600 reference)",
        accent=C_GREEN,
    )

    add_picture_fitted(slide, CHARTS_DIR / "chart_p4_1_winrates.png", 0.65, 2.02, 13.1, 8.25)

    add_kpi_card(
        slide, 14.05, 2.15, 5.20, 1.85,
        "4,500 / 4,500", "Naturally Completed", "0 timeouts · 0 ambiguous · 0 serve penalties",
        C_GREEN, C_GREEN_FILL, num_size=32,
    )
    add_kpi_card(
        slide, 14.05, 4.22, 5.20, 1.85,
        "90.7% – 97.7%", "Indago-Assisted Wins", "All 9 main-arm 95% lower bounds > 50%",
        C_TEAL, C_TEAL_FILL, num_size=32,
    )
    add_kpi_card(
        slide, 14.05, 6.29, 5.20, 1.85,
        "85.1M Frames", "Total Audited Spend", "2,700 main + 1,800 equal-cost control games",
        C_BLUE, C_BLUE_FILL, num_size=32,
    )
    add_card(
        slide, 14.05, 8.36, 5.20, 1.82,
        "Key Pattern",
        [
            "• Unchanged student already wins 88%; Target 3 adds +8.7 to +9.7 pp across all arms.",
        ],
        accent=C_GOLD, fill_color=C_GOLD_FILL, title_size=19.5, body_size=15.8,
    )
    add_footer(slide, "Source: docs/evidence/issue-57/formal/analysis/outcomes.csv & results.md.")


def build_p4_2(slide, contrasts: list[dict]) -> None:
    """Page 28: Equal-Cost Forest Plot Left + Search Concentration Visual Right."""
    set_slide_bg(slide)
    add_header(
        slide,
        "Equal-Frame Cost Control & Search Concentration",
        "Assisted minus equal-emulator-frame ordinary win rate (overshoot ≤ 3 frames)",
        accent=C_GOLD,
    )

    add_picture_fitted(slide, CHARTS_DIR / "chart_p4_2_forest.png", 0.65, 2.02, 10.6, 7.15)
    add_picture_fitted(slide, CHARTS_DIR / "chart_p4_2_concentration.png", 11.45, 2.02, 7.85, 7.15)

    add_rect(slide, 0.75, 9.38, 0.05, 0.76, C_BLUE, line_color=None, rounded=False)
    add_textbox(
        slide, 0.95, 9.42, 10.0, 0.72,
        "Equal-Cost Verdict: All 3 Indago contrasts (+1.3, +1.0, +1.7 pp) cross 0 → no overall sample-efficiency gain established.",
        font_name=FONT_SANS, font_size=16.5, color=C_TEXT, bold=True, valign=MSO_ANCHOR.MIDDLE,
    )
    add_rect(slide, 11.45, 9.38, 0.05, 0.76, C_RED, line_color=None, rounded=False)
    add_textbox(
        slide, 11.65, 9.42, 7.40, 0.72,
        "Root Cause: Only 31 legal macros → Sampling already scans all; guided runs collapse to 1–5 macros.",
        font_name=FONT_SANS, font_size=16.0, color=C_TEXT, bold=True, valign=MSO_ANCHOR.MIDDLE,
    )
    add_footer(slide, "Source: docs/evidence/issue-57/formal/analysis/contrasts.csv, costs.csv & search.csv.")


def build_p5_1(slide) -> None:
    """Page 29: Key Takeaway & Future Directions — Thesis Banner + 3 Visual KPI Pillars."""
    set_slide_bg(slide)
    add_header(
        slide,
        "Key Takeaway & Future Directions",
        "Part 5 · Synthesizing Replication, Causal Isolation, and Equal-Budget Evaluation",
        accent=C_TEAL,
    )

    add_rect(slide, 2.6, 2.10, 14.8, 0.02, C_BORDER, line_color=None, rounded=False)
    add_rect(slide, 2.6, 3.52, 14.8, 0.02, C_BORDER, line_color=None, rounded=False)
    add_textbox(
        slide, 1.25, 2.22, 17.5, 1.20,
        "“Benchmark scores are only one check: reliable policy evaluation also matches budgets,\nverifies numerical settings, and tests robustness under controlled changes.”",
        font_name=FONT_SERIF, font_size=26.5, color=C_TEXT, italic=True, align=PP_ALIGN.CENTER, line_spacing=1.24,
    )

    pillars = [
        (0.95, "+29.86", "1. Matched Budgets",
         "2.5M (−6.72) → 5M (+15.36 ± 4.61)\nAll 3 matched 4070 seeds beat Human (+9.3)",
         C_BLUE, C_BLUE_FILL),
        (7.15, "61–64 / 64", "2. Controlled Causality",
         "Legal moves flip DQN before ball paths differ\nTF32 audit: 4/4 (CPU & no-TF32) vs. 1/4 default",
         C_GOLD, C_GOLD_FILL),
        (13.35, "~0 pp Δ", "3. Equal-Cost Rigor",
         "90.7–97.7% wins across 4,500 full matches\nEqual-frame Indago contrasts cross 0 (574/576)",
         C_GREEN, C_GREEN_FILL),
    ]
    for x, big, title, sub, acc, fill in pillars:
        add_rect(slide, x + 0.4, 3.92, 4.90, 0.025, C_BORDER, line_color=None, rounded=False)
        add_textbox(slide, x + 0.2, 4.10, 5.30, 0.95, big,
                    font_name=FONT_MONO, font_size=42, color=acc, bold=True, align=PP_ALIGN.CENTER)
        add_rect(slide, x + 1.1, 5.12, 3.50, 0.035, acc, rounded=False)
        add_textbox(slide, x + 0.2, 5.28, 5.30, 0.52, title,
                    font_name=FONT_SERIF, font_size=23, color=C_TEXT, bold=True, align=PP_ALIGN.CENTER)
        add_textbox(slide, x + 0.25, 5.88, 5.20, 1.65, sub,
                    font_name=FONT_SANS, font_size=17.0, color=C_MUTED, align=PP_ALIGN.CENTER, line_spacing=1.32)

    add_card(
        slide, 0.95, 8.05, 8.80, 2.05,
        "Next Step 1 · Expand Macro Action Space",
        ["• Go beyond 31 discrete macros so surrogate search has real optimization headroom."],
        accent=C_PURPLE, fill_color=C_PURPLE_FILL, title_size=20.5, body_size=17.0,
    )
    add_card(
        slide, 10.25, 8.05, 8.80, 2.05,
        "Next Step 2 · Diversity-Aware Acquisition",
        ["• Prevent 1–5 macro collapse and re-verify under the same equal-emulator-frame protocol."],
        accent=C_TEAL, fill_color=C_TEAL_FILL, title_size=20.5, body_size=17.0,
    )
    add_footer(slide, "All conclusions bounded to Pong and archived experimental protocols (Issues #25–#57).")


def build_p5_2(slide) -> None:
    """Page 30: References, Team Contributions & Academic Integrity."""
    set_slide_bg(slide)
    add_header(
        slide,
        "References, Team Contributions & Academic Integrity",
        "Part 5 · Citations, Shared Evidence & AI Assistance Disclosure",
        accent=C_BLUE,
    )

    add_card(
        slide, 0.85, 2.25, 9.1, 3.35,
        "References & Software Stack",
        [
            "• Mnih et al., Nature 518 (2015) · Torch7 baseline",
            "• Biagiola & Tonella, ACM TOSEM (2024) — Indago",
            "• PyTorch · ALE-Py · Gymnasium · PettingZoo / Multi-Agent ALE",
            "• Evidence Archives: Issues #25, #28, #40/#41, #44, #56, #57",
        ],
        accent=C_BLUE, fill_color=C_BLUE_FILL, title_size=22.5, body_size=17.5,
    )

    add_card(
        slide, 10.25, 2.25, 8.9, 3.35,
        "Team Contributions (Report Table 11)",
        [
            "• Junhao Huang (2260032112): ReplayBuffer · Trainer · Win32 · Part 1–2a",
            "• Kunlong Shen (2260031685): Envs · Resume · 5M Ext · Part 2b–4a",
            "• Bowen Chen (2260031814): QNetwork · Diag. · Causal/Indago · Part 4b–5",
        ],
        accent=C_GREEN, fill_color=C_GREEN_FILL, title_size=22.5, body_size=17.0,
    )

    add_card(
        slide, 0.85, 6.40, 9.1, 2.35,
        "Shared Evidence Accounting",
        [
            "• DQN (Sat) ∩ Indago (Mon) = 1 shared Pong archive (counted once)",
            "• Indago Parking replication archived separately",
        ],
        accent=C_GOLD, fill_color=C_GOLD_FILL, title_size=21.5, body_size=17.0,
    )

    add_card(
        slide, 10.25, 6.40, 8.9, 2.35,
        "AI Assistance & Verification",
        [
            "• AI-assisted: code drafting · data scripts · slide visuals",
            "• Human-verified: 100% metrics, figures & logs cross-checked",
        ],
        accent=C_TEAL, fill_color=C_TEAL_FILL, title_size=21.5, body_size=17.0,
    )
    add_footer(slide, "Thank you! Ready for 2-minute English Q&A (quick-jump index available for Pages 10–30).")


# ---------------------------------------------------------------------------
# ANIMATION SLIDE EMBEDDING + LOSSLESS CONCAT + AUTOPLAY TIMING
# ---------------------------------------------------------------------------

def extract_frame(mp4_path: Path, out_png: Path, end_frame: bool = False) -> Path:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y"]
    if end_frame:
        cmd += ["-sseof", "-0.08"]
    cmd += ["-i", str(mp4_path), "-frames:v", "1", str(out_png)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out_png


def concat_mp4s(mp4_paths: list[Path], out_mp4: Path) -> Path:
    """Losslessly concatenate Manim partial slide clips (identical 1080p60 codec)."""
    if len(mp4_paths) == 1:
        return mp4_paths[0]
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    list_file = out_mp4.with_suffix(".txt")
    list_file.write_text(
        "\n".join(f"file '{p.resolve()}'" for p in mp4_paths) + "\n",
        encoding="utf-8",
    )
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(list_file), "-c", "copy", str(out_mp4)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return out_mp4


def attach_autoplay_timing(slide, movie_shape_id: int) -> None:
    for existing in slide._element.findall(f"{{{P_NS}}}timing"):
        slide._element.remove(existing)
    timing_xml = (
        f'<p:timing xmlns:p="{P_NS}">'
        '<p:tnLst><p:par>'
        '<p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot">'
        '<p:childTnLst><p:video><p:cMediaNode vol="80000">'
        '<p:cTn id="2" fill="hold" display="0">'
        '<p:stCondLst><p:cond delay="0"/></p:stCondLst>'
        '</p:cTn>'
        f'<p:tgtEl><p:spTgt spid="{movie_shape_id}"/></p:tgtEl>'
        '</p:cMediaNode></p:video></p:childTnLst>'
        '</p:cTn></p:par></p:tnLst></p:timing>'
    )
    slide._element.append(etree.fromstring(timing_xml))


def _embed_video_slide(
    prs: Presentation,
    mp4_path: Path,
    poster_dir: Path,
    stem: str,
    page_counter: list[int],
    static_backup_mode: bool = False,
) -> None:
    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)
    set_slide_bg(slide)
    if static_backup_mode:
        end_png = extract_frame(mp4_path, poster_dir / f"end_{stem}.png", end_frame=True)
        slide.shapes.add_picture(str(end_png), 0, 0, width=SLIDE_W, height=SLIDE_H)
    else:
        start_png = extract_frame(mp4_path, poster_dir / f"start_{stem}.png", end_frame=False)
        movie = slide.shapes.add_movie(
            str(mp4_path),
            0, 0,
            width=SLIDE_W,
            height=SLIDE_H,
            poster_frame_image=str(start_png),
            mime_type="video/mp4",
        )
        attach_autoplay_timing(slide, movie.shape_id)
    add_page_number(slide, page_counter[0], TOTAL_PAGES)
    page_counter[0] += 1


def add_animation_groups(
    prs: Presentation,
    scene_name: str,
    index_groups: list[list[int]],
    page_counter: list[int],
    static_backup_mode: bool = False,
) -> int:
    cfg_path = CACHE_DIR / "slides" / f"{scene_name}.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    slides_meta = cfg["slides"]
    poster_dir = CACHE_DIR / "posters" / scene_name
    merged_dir = CACHE_DIR / "merged_clips" / scene_name

    for g_idx, indices in enumerate(index_groups):
        mp4s = [CACHE_DIR / slides_meta[i]["file"] for i in indices]
        tag = f"g{g_idx+1:02d}_" + "-".join(str(i) for i in indices)
        clip_path = concat_mp4s(mp4s, merged_dir / f"{tag}.mp4")
        _embed_video_slide(prs, clip_path, poster_dir, tag, page_counter, static_backup_mode)
    return len(index_groups)


def add_standalone_video_slide(
    prs: Presentation,
    mp4_path: Path,
    tag: str,
    page_counter: list[int],
    static_backup_mode: bool = False,
) -> None:
    if not mp4_path.exists():
        raise FileNotFoundError(f"Missing standalone code-flow video: {mp4_path}")
    poster_dir = CACHE_DIR / "posters" / "codeflow"
    _embed_video_slide(prs, mp4_path, poster_dir, tag, page_counter, static_backup_mode)


def build_deck(static_backup_mode: bool = False) -> Presentation:
    ensure_charts()
    issue44 = json.loads((REPO_ROOT / "docs/evidence/issue-44/summary.json").read_text(encoding="utf-8"))
    with (REPO_ROOT / "docs/evidence/issue-57/formal/analysis/outcomes.csv").open("r", encoding="utf-8", newline="") as f:
        outcomes = list(csv.DictReader(f))
    with (REPO_ROOT / "docs/evidence/issue-57/formal/analysis/contrasts.csv").open("r", encoding="utf-8", newline="") as f:
        contrasts = list(csv.DictReader(f))

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]
    page = [1]

    def add_static(builder, *args):
        sl = prs.slides.add_slide(blank)
        builder(sl, *args)
        add_page_number(sl, page[0], TOTAL_PAGES)
        page[0] += 1

    # === 30-Page Refactored Sequence ===
    # Part 1 & Part 2a — Junhao Huang (Pages 1–11)
    add_static(build_p1_1)                                                                   # Page 1
    add_static(build_p1_2)                                                                   # Page 2
    add_animation_groups(prs, "RLBasicsPong", [[0, 1, 2, 3, 4], [5], [6], [7]], page, static_backup_mode)  # Pages 3–6 (4)
    add_animation_groups(prs, "DQNMechanism", [[0, 1, 2], [3], [4, 5, 6]], page, static_backup_mode)       # Pages 7–9 (3)
    add_standalone_video_slide(prs, RENDERS_DIR / "s14_3b1b_master_flow_1080p60.mp4", "s14", page, static_backup_mode)        # Page 10
    add_standalone_video_slide(prs, RENDERS_DIR / "s16_3b1b_replay_buffer_flow_1080p60.mp4", "s16", page, static_backup_mode) # Page 11

    # Part 2b, Part 3 & Part 4a — Kunlong Shen (Pages 12–21)
    add_standalone_video_slide(prs, RENDERS_DIR / "s15_3b1b_q_update_flow_1080p60.mp4", "s15", page, static_backup_mode)      # Page 12
    add_static(build_p2)                                                                     # Page 13
    add_animation_groups(prs, "ReplicationBudgetCurves", [[0], [1], [2], [3]], page, static_backup_mode)   # Pages 14–17 (4)
    add_static(build_p3, issue44)                                                            # Page 18
    add_animation_groups(prs, "CausalChallengerStudy", [[0], [1]], page, static_backup_mode)               # Pages 19–20 (2)
    add_standalone_video_slide(prs, RENDERS_DIR / "s17_3b1b_parallel_pong_flow_1080p60.mp4", "s17", page, static_backup_mode) # Page 21

    # Part 4b & Part 5 — Bowen Chen (Pages 22–30)
    add_animation_groups(prs, "IndagoOptionSearch", [[0], [1], [2], [3], [4]], page, static_backup_mode)   # Pages 22–26 (5)
    add_static(build_p4_1, outcomes)                                                         # Page 27
    add_static(build_p4_2, contrasts)                                                        # Page 28
    add_static(build_p5_1)                                                                   # Page 29
    add_static(build_p5_2)                                                                   # Page 30

    assert page[0] - 1 == TOTAL_PAGES, f"Expected {TOTAL_PAGES} slides, got {page[0] - 1}"
    return prs


def build_static_only_qa_deck() -> Path:
    ensure_charts()
    issue44 = json.loads((REPO_ROOT / "docs/evidence/issue-44/summary.json").read_text(encoding="utf-8"))
    with (REPO_ROOT / "docs/evidence/issue-57/formal/analysis/outcomes.csv").open("r", encoding="utf-8", newline="") as f:
        outcomes = list(csv.DictReader(f))
    with (REPO_ROOT / "docs/evidence/issue-57/formal/analysis/contrasts.csv").open("r", encoding="utf-8", newline="") as f:
        contrasts = list(csv.DictReader(f))

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]
    specs = [
        (1, build_p1_1, ()),
        (2, build_p1_2, ()),
        (13, build_p2, ()),
        (18, build_p3, (issue44,)),
        (27, build_p4_1, (outcomes,)),
        (28, build_p4_2, (contrasts,)),
        (29, build_p5_1, ()),
        (30, build_p5_2, ()),
    ]
    for pnum, fn, args in specs:
        sl = prs.slides.add_slide(blank)
        fn(sl, *args)
        add_page_number(sl, pnum, TOTAL_PAGES)

    out_pptx = CACHE_DIR / "static_8_slides.pptx"
    prs.save(str(out_pptx))
    return out_pptx


def main() -> None:
    RENDERS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Build 8 static slides QA deck & render PNGs
    qa_dir = CACHE_DIR / "qa_static"
    qa_dir.mkdir(parents=True, exist_ok=True)
    for old_png in qa_dir.glob("static-*.png"):
        old_png.unlink()
    static_pptx = build_static_only_qa_deck()
    subprocess.run(
        ["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(qa_dir), str(static_pptx)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["pdftoppm", "-png", "-r", "120", str(qa_dir / "static_8_slides.pdf"), str(qa_dir / "static")],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    print("Rendered 8 static QA PNGs in:", qa_dir)

    # 2. Build final 30-slide interactive offline PPTX (with embedded auto-playing MP4s)
    final_pptx = RENDERS_DIR / "MIAE01-Final-Presentation.pptx"
    prs_main = build_deck(static_backup_mode=False)
    prs_main.save(str(final_pptx))
    print(f"Saved 30-slide interactive PPTX: {final_pptx} ({final_pptx.stat().st_size / (1024*1024):.2f} MB)")

    # 3. Build 30-page static PDF backup (end-frame PNGs for all 22 animations + 8 static slides)
    backup_pptx = CACHE_DIR / "MIAE01-Final-Presentation-Backup.pptx"
    prs_backup = build_deck(static_backup_mode=True)
    prs_backup.save(str(backup_pptx))
    subprocess.run(
        ["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(RENDERS_DIR), str(backup_pptx)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    backup_pdf = RENDERS_DIR / "MIAE01-Final-Presentation-Backup.pdf"
    print(f"Saved 30-page static PDF backup: {backup_pdf} ({backup_pdf.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
