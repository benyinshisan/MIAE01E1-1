"""Build the unified 38-slide offline 3Blue1Brown-style presentation for MIAE01.

Produces:
1. report-video/renders/MIAE01-Final-Presentation.pptx
   - 38 slides (20.000 x 11.250 in, matching manim-slides 1920x1080 @ 96 dpi)
   - 9 static 3b1b-themed PPTX slides (P1.1, P1.2, P2, P3.1, P3.2, P4.1, P4.2, P5.1, P5.2)
   - 29 auto-playing 1080p60 embedded MP4 animation slides (A1..A5 from cache/slides/*.json)
   - Global page numbers 1/38 .. 38/38 stamped cleanly at bottom-right on all 38 slides
2. report-video/renders/MIAE01-Final-Presentation-Backup.pdf
   - 38-page static PDF backup (9 static slides + 29 settled 1080p end-frames, same 1/38..38/38)
3. report-video/cache/qa_static/p*.png
   - Rendered PNG previews of all 9 static slides for mandatory visual QA
"""
from __future__ import annotations

import ast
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

# Exact 3b1b palette (matching style_3b1b.py)
BG_DARK = RGBColor(0x1C, 0x1C, 0x1C)
BG_CARD = RGBColor(0x14, 0x14, 0x14)
BG_CODE = RGBColor(0x11, 0x13, 0x17)
C_TEXT = RGBColor(0xF0, 0xF0, 0xF0)
C_MUTED = RGBColor(0xB8, 0xB8, 0xB8)
C_FOOT = RGBColor(0x8E, 0x8E, 0x8E)
C_BLUE = RGBColor(0x58, 0xC4, 0xDD)
C_BLUE_FILL = RGBColor(0x16, 0x2B, 0x33)
C_TEAL = RGBColor(0x5C, 0xD0, 0xB3)
C_TEAL_FILL = RGBColor(0x14, 0x2B, 0x27)
C_GREEN = RGBColor(0x83, 0xC1, 0x67)
C_GREEN_FILL = RGBColor(0x1B, 0x2E, 0x1B)
C_RED = RGBColor(0xFC, 0x62, 0x55)
C_RED_FILL = RGBColor(0x33, 0x1A, 0x19)
C_GOLD = RGBColor(0xF7, 0xD9, 0x6F)
C_GOLD_FILL = RGBColor(0x33, 0x2B, 0x14)
C_PURPLE = RGBColor(0x9A, 0x72, 0xAC)
C_PURPLE_FILL = RGBColor(0x28, 0x1E, 0x2E)
C_BORDER = RGBColor(0x44, 0x44, 0x44)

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
        slide, 0.8, 0.38, 18.4, 0.82, title,
        font_name=FONT_SERIF, font_size=40, color=C_TEXT, bold=True, align=PP_ALIGN.CENTER,
    )
    line = add_rect(slide, 2.2, 1.24, 15.6, 0.035, accent, line_color=None, rounded=False)
    _ = line
    add_textbox(
        slide, 0.8, 1.34, 18.4, 0.50, subtitle,
        font_name=FONT_SANS, font_size=20, color=C_MUTED, align=PP_ALIGN.CENTER,
    )


def add_footer(slide, text: str) -> None:
    add_textbox(
        slide, 0.7, 10.55, 17.3, 0.45, text,
        font_name=FONT_SANS, font_size=15, color=C_FOOT, align=PP_ALIGN.LEFT,
    )


def add_page_number(slide, page_num: int, total_pages: int = 38) -> None:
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
    add_rect(slide, left, top, width, height, fill_color, line_color=accent, line_pt=2.0)
    add_textbox(
        slide, left + 0.24, top + 0.16, width - 0.48, 0.52, title,
        font_name=FONT_SERIF, font_size=title_size, color=accent, bold=True,
    )
    tb = slide.shapes.add_textbox(
        Inches(left + 0.24), Inches(top + 0.72), Inches(width - 0.48), Inches(height - 0.86)
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, line in enumerate(body_lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(8)
        p.line_spacing = 1.18
        run = p.add_run()
        run.text = line
        run.font.name = FONT_SANS
        run.font.size = Pt(body_size)
        run.font.color.rgb = C_TEXT


def _hex_to_rgb(hex_str: str) -> RGBColor:
    h = hex_str.lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def add_code_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    header: str,
    code_lines: list[tuple[str, RGBColor]] | list[str],
    accent: RGBColor = C_TEAL,
    font_size: float = 15.5,
    start_line: int = 1,
) -> None:
    """VS Code Dark+ syntax-highlighted code editor card with titlebar & line numbers."""
    import sys
    sdir = str(Path(__file__).resolve().parent)
    if sdir not in sys.path:
        sys.path.insert(0, sdir)
    from vscode_highlight import tokenize_python_line

    # VS Code Dark+ window frame
    add_rect(slide, left, top, width, height, RGBColor(0x1E, 0x1E, 0x1E), line_color=RGBColor(0x3C, 0x3C, 0x3C), line_pt=1.8)
    # Titlebar strip
    add_rect(slide, left + 0.02, top + 0.02, width - 0.04, 0.50, RGBColor(0x25, 0x25, 0x26), line_color=None, rounded=False)
    # Subtle accent underline under titlebar
    add_rect(slide, left + 0.02, top + 0.52, width - 0.04, 0.025, accent, line_color=None, rounded=False)
    # macOS-style window dots
    for di, dcol in enumerate([RGBColor(0xFF, 0x5F, 0x56), RGBColor(0xFF, 0xBD, 0x2E), RGBColor(0x27, 0xC9, 0x3F)]):
        dot = slide.shapes.add_shape(
            MSO_SHAPE.OVAL, Inches(left + 0.20 + di * 0.24), Inches(top + 0.19), Inches(0.15), Inches(0.15)
        )
        dot.fill.solid()
        dot.fill.fore_color.rgb = dcol
        dot.line.fill.background()
        dot.shadow.inherit = False
    # Filename tab text
    add_textbox(
        slide, left + 0.96, top + 0.11, width - 1.15, 0.36, header,
        font_name=FONT_MONO, font_size=14.0, color=RGBColor(0xD4, 0xD4, 0xD4), bold=True,
    )
    # Token-level VS Code Dark+ highlighted lines
    tb = slide.shapes.add_textbox(
        Inches(left + 0.18), Inches(top + 0.64), Inches(width - 0.36), Inches(height - 0.74)
    )
    tf = tb.text_frame
    tf.word_wrap = False
    gutter_rgb = RGBColor(0x85, 0x85, 0x85)
    for idx, item in enumerate(code_lines):
        raw_txt = item[0] if isinstance(item, tuple) else item
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.line_spacing = 1.24
        # Line number gutter
        r_num = p.add_run()
        r_num.text = f"{start_line + idx:>3d}  " if raw_txt.strip() else "     "
        r_num.font.name = FONT_MONO
        r_num.font.size = Pt(font_size)
        r_num.font.color.rgb = gutter_rgb
        for chunk, hex_col in tokenize_python_line(raw_txt):
            if not chunk:
                continue
            r = p.add_run()
            r.text = chunk
            r.font.name = FONT_MONO
            r.font.size = Pt(font_size)
            r.font.color.rgb = _hex_to_rgb(hex_col)


def add_simple_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    header_color: RGBColor = C_BLUE,
    font_size: float = 16.5,
) -> None:
    tbl_shape = slide.shapes.add_table(
        len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tbl = tbl_shape.table
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)

    for ci, h in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = RGBColor(0x26, 0x2E, 0x3B)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER if ci > 0 else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h
        r.font.name = FONT_SANS
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = header_color

    for ri, row in enumerate(rows):
        bg = RGBColor(0x1A, 0x1F, 0x27) if ri % 2 == 0 else RGBColor(0x21, 0x27, 0x31)
        for ci, val in enumerate(row):
            cell = tbl.cell(ri + 1, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if ci > 0 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = val
            r.font.name = FONT_MONO if ci > 0 else FONT_SANS
            r.font.size = Pt(font_size - 0.5)
            r.font.color.rgb = C_TEXT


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
    add_rect(slide, left, top, width, height, fill_color, line_color=accent, line_pt=2.0)
    add_textbox(
        slide, left + 0.18, top + 0.16, width - 0.36, 0.72, big_num,
        font_name=FONT_MONO, font_size=num_size, color=accent, bold=True, align=PP_ALIGN.CENTER,
    )
    add_textbox(
        slide, left + 0.18, top + 0.88, width - 0.36, 0.45, label,
        font_name=FONT_SANS, font_size=18.5, color=C_TEXT, bold=True, align=PP_ALIGN.CENTER,
    )
    if sub:
        add_textbox(
            slide, left + 0.18, top + 1.32, width - 0.36, height - 1.44, sub,
            font_name=FONT_SANS, font_size=15.0, color=C_MUTED, align=PP_ALIGN.CENTER, line_spacing=1.15,
        )


def ensure_charts() -> dict[str, Path]:
    import sys
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import generate_static_charts as gsc
    return gsc.generate_all_charts()


# ---------------------------------------------------------------------------
# 9 STATIC SLIDE BUILDERS (VISUAL-FIRST, LOW-TEXT, CHART-DRIVEN)
# ---------------------------------------------------------------------------

def build_p1_1(slide) -> None:
    """Page 1: Cover — Hero Pong-to-DQN Visual Diagram + Concise Track Pills."""
    set_slide_bg(slide)
    add_textbox(
        slide, 0.8, 0.48, 18.4, 1.05,
        "Replicating & Stress-Testing Nature DQN on Atari Pong",
        font_name=FONT_SERIF, font_size=46, color=C_TEXT, bold=True, align=PP_ALIGN.CENTER,
    )
    add_rect(slide, 3.0, 1.58, 14.0, 0.04, C_BLUE, rounded=False)
    add_textbox(
        slide, 1.0, 1.72, 18.0, 0.50,
        "Junhao Huang (Part 1–2)  ·  Kunlong Shen (Part 2–4a)  ·  Bowen Chen (Part 4b–5)   |   MIAE01 Final Presentation",
        font_name=FONT_SANS, font_size=19, color=C_MUTED, align=PP_ALIGN.CENTER,
    )

    # Center Hero Visual Diagram
    add_picture_fitted(slide, CHARTS_DIR / "chart_p1_arena.png", 1.1, 2.38, 17.8, 5.15)

    # Bottom: 2 ultra-concise Track Pills (3 crisp lines each, zero prose wall)
    add_card(
        slide, 1.1, 7.72, 8.6, 2.50,
        "Track 1 · Single-Player DQN Replication",
        [
            "• 4×84×84 raw pixels → PyTorch Nature DQN (ALE/Pong-v5)",
            "• Budget sweep: 2.5M 3-seed archive → 5M matched extension",
            "• Engineering audits: uint8 RAM, TF32 replay, local Q-probe",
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

    # Left (58%): Visual Benchmark Bar Chart
    add_picture_fitted(slide, CHARTS_DIR / "chart_p1_2_benchmark.png", 0.75, 2.05, 11.4, 8.15)

    # Right (38%): 2 concise RQ cards + 1 compact context strip
    add_card(
        slide, 12.45, 2.15, 6.75, 2.20,
        "Why Nature DQN Matters",
        [
            "• One CNN + RL algorithm across 49 Atari games from raw pixels alone — no hand-crafted features.",
        ],
        accent=C_BLUE, fill_color=C_BLUE_FILL, title_size=21.5, body_size=17.5,
    )
    add_card(
        slide, 12.45, 4.60, 6.75, 2.55,
        "RQ1 · Replication & Budget",
        [
            "• Does a 2.5M-step PyTorch DQN beat Human (+9.3)?",
            "• How much does extending 2.5M → 5M on identical hardware help?",
        ],
        accent=C_GREEN, fill_color=C_GREEN_FILL, title_size=21.5, body_size=17.5,
    )
    add_card(
        slide, 12.45, 7.40, 6.75, 2.65,
        "RQ2 · Diagnostics & Robustness",
        [
            "• Do local Q-values match next-point outcomes?",
            "• Can legal opponent moves shift DQN actions, and does Indago beat equal-frame training?",
        ],
        accent=C_TEAL, fill_color=C_TEAL_FILL, title_size=21.5, body_size=17.5,
    )
    add_footer(slide, "Source: Mnih et al., Nature 518 (2015); course project scope defined in docs/course-report.md.")


def build_p2(slide) -> None:
    """Page 18: Benchmark Protocol, Visual Clock Timeline & Real PyTorch Core."""
    set_slide_bg(slide)
    add_header(
        slide,
        "Benchmark Protocol, Training Clocks & Real PyTorch Core",
        "Single-player ALE/Pong-v5 · independent 30-game final-checkpoint evaluation",
        accent=C_GOLD,
    )

    # Top-left: Compact 4-row comparison table
    add_simple_table(
        slide, 0.75, 2.12, 9.6, 3.65,
        headers=["Dimension", "Nature Paper", "Torch7", "Our Project"],
        rows=[
            ["Horizon", "50M frames", "50M iters", "2.5M / 5M steps"],
            ["Raw Frames", "50M (49 games)", "≤4 / iter", "~10M / 20M"],
            ["Replay Cap", "1,000,000", "1,000,000", "200k (uint8)"],
            ["Eval Rule", "30 ep (best)", "ε = 0.05", "30 ep (final)"],
        ],
        col_widths=[2.1, 2.5, 2.2, 2.8],
        header_color=C_GOLD,
        font_size=16.5,
    )

    # Bottom-left: Visual Training Clock Timeline
    add_picture_fitted(slide, CHARTS_DIR / "chart_p2_clocks.png", 0.75, 6.02, 9.6, 4.15)

    # Right: Real PyTorch Code Card with inline comments (no redundant prose box)
    add_code_card(
        slide, 10.65, 2.12, 8.55, 5.85,
        "miae01_dqn/agent.py  (L104–125 · VS Code Dark+)",
        [
            ("with torch.no_grad():  # freeze target θ⁻", C_BLUE),
            ("    next_q = self.target(next_obs).max(1).values", C_TEXT),
            ("    expected = rewards + gamma * (~dones) * next_q", C_TEXT),
            ("", C_TEXT),
            ("# select Q(s, a) for executed action", C_MUTED),
            ("predicted = self.policy(obs).gather(1, act).squeeze(1)", C_BLUE),
            ("losses = huber_clip(predicted - expected, clip=1.0)", C_GREEN),
            ("self.optimizer.zero_grad(set_to_none=True)", C_TEXT),
            ("losses.sum().backward()", C_RED),
            ("self.optimizer.step()", C_TEXT),
            ("", C_TEXT),
            ("def sync_target(self) -> None:  # every 10k updates", C_GOLD),
            ("    self.target.load_state_dict(self.policy.state_dict())", C_TEXT),
        ],
        accent=C_BLUE,
        font_size=14.8,
        start_line=104,
    )

    # Bottom-right: 3 compact visual KPI badges
    add_kpi_card(slide, 10.65, 8.22, 2.72, 1.95, "≤ 30", "Random No-op", "start frames", C_BLUE, C_BLUE_FILL, num_size=30)
    add_kpi_card(slide, 13.56, 8.22, 2.72, 1.95, "18,000", "Frame Cap", "per eval episode", C_GOLD, C_GOLD_FILL, num_size=30)
    add_kpi_card(slide, 16.47, 8.22, 2.72, 1.95, "0.05", "Eval ε", "final ckpt only", C_GREEN, C_GREEN_FILL, num_size=30)

    add_footer(slide, "Sources: docs/deviations.md, docs/paper-code-audit.md, miae01_dqn/agent.py.")


def build_p3_1(slide) -> None:
    """Page 23: Engineering Takeaways — Two Hero Data Charts + Compact Code Snippets."""
    set_slide_bg(slide)
    add_header(
        slide,
        "Engineering Audits: Memory Efficiency & TF32 Reproducibility",
        "Visualizing ~4× uint8 RAM savings and fixed-weight CUDA TF32 replay sensitivity",
        accent=C_GREEN,
    )

    # Top-left: RAM & Peak RSS chart
    add_picture_fitted(slide, CHARTS_DIR / "chart_p3_1_ram.png", 0.75, 2.02, 9.05, 4.95)
    # Top-right: TF32 exact match chart
    add_picture_fitted(slide, CHARTS_DIR / "chart_p3_1_tf32.png", 10.15, 2.02, 9.05, 4.95)

    # Bottom-left: Compact uint8 forward code
    add_code_card(
        slide, 0.75, 7.15, 9.05, 2.45,
        "miae01_dqn/network.py · On-the-Fly uint8 → float32 Cast",
        [
            ("def forward(self, x: torch.Tensor) -> torch.Tensor:", C_BLUE),
            ("    x = x.to(dtype=torch.float32) / 255.0   # ~4x RAM saved", C_GREEN),
            ("    return self.q_head(self.features(x))", C_TEXT),
        ],
        accent=C_GREEN,
        font_size=15.5,
        start_line=45,
    )

    # Bottom-right: Compact TF32 switch code
    add_code_card(
        slide, 10.15, 7.15, 9.05, 2.45,
        "CUDA TF32 Diagnostic Switch · Restores 4/4 Exact Match",
        [
            ("torch.backends.cuda.matmul.allow_tf32 = False", C_GOLD),
            ("torch.backends.cudnn.allow_tf32 = False", C_GOLD),
            ("# Fixed-weight replay sensitivity (not sole variance)", C_MUTED),
        ],
        accent=C_BLUE,
        font_size=16.5,
    )

    # Single clean bottom strip
    add_textbox(
        slide, 0.85, 9.75, 18.3, 0.55,
        "Platform scope: 1P core runs on Windows; 2P Multi-Agent ALE runs on Linux/WSL · Weights & Atari ROMs stay outside Git.",
        font_name=FONT_SANS, font_size=15.5, color=C_MUTED, align=PP_ALIGN.CENTER,
    )
    add_footer(slide, "Evidence: docs/course-report.md, docs/evidence/issue-57/pilot/evidence/handoff-*.json, miae01_dqn/network.py.")


def build_p3_2(slide, issue44: dict) -> None:
    """Page 24: Local Q-Value Diagnostic — Funnel + Donut + CI Chart Left, Crisp Scope Right."""
    set_slide_bg(slide)
    add_header(
        slide,
        "Local Q-Value Diagnostic & Generalization Boundary",
        "Next ordinary point on one frozen 2.5M 4070 seed-1 checkpoint (Issue #44)",
        accent=C_RED,
    )

    # Left (62%): Funnel + Donut + 95% CI Chart
    add_picture_fitted(slide, CHARTS_DIR / "chart_p3_2_qprobe.png", 0.65, 2.02, 12.1, 8.20)

    # Right (35%): 3 crisp visual badges / concise cards
    add_card(
        slide, 13.05, 2.18, 6.20, 2.45,
        "Careful Reading",
        [
            "• Tests local next-point ranking (not global discounted return G_t).",
            "• Scoped strictly to 1 frozen 2.5M ckpt (eval −14.87).",
        ],
        accent=C_RED, fill_color=C_RED_FILL, title_size=21, body_size=16.8,
    )
    add_card(
        slide, 13.05, 4.88, 6.20, 2.45,
        "Scope Boundaries",
        [
            "• Atari Pong only; 3 fixed 5M targets for 2P tests.",
            "• 1P pixel policies face OOD visual shifts in 2P play.",
        ],
        accent=C_GOLD, fill_color=C_GOLD_FILL, title_size=21, body_size=16.8,
    )
    add_card(
        slide, 13.05, 7.58, 6.20, 2.45,
        "Bridge → Clip 04 (Pages 25–29)",
        [
            "• Can legal opponent paddle moves alone flip a frozen DQN's actions?",
            "• Next: 64 same-state causal forks (Issue #56).",
        ],
        accent=C_TEAL, fill_color=C_TEAL_FILL, title_size=21, body_size=16.8,
    )
    add_footer(slide, "Source: docs/evidence/issue-44/summary.json (seed1_cap200k_retrain, 256 forks, 30 valid pairs).")


def build_p4_1(slide, outcomes: list[dict]) -> None:
    """Page 35: Complete-Match Win Rates — Hero Grouped Bar + CI Chart + 3 KPI Cards."""
    set_slide_bg(slide)
    add_header(
        slide,
        "Complete-Match Win Rates Across 3 Fixed 5M Targets",
        "27 runs · 45 checkpoints × 100 sealed families = 4,500 learned games (+ 600 reference)",
        accent=C_GREEN,
    )

    # Left (68%): Hero Grouped Bar Chart with 95% CI whiskers + 88% baseline
    add_picture_fitted(slide, CHARTS_DIR / "chart_p4_1_winrates.png", 0.65, 2.02, 13.1, 8.25)

    # Right (29%): 3 big KPI badges + 1 concise key-finding card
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
    """Page 36: Equal-Cost Forest Plot Left + Search Concentration Visual Right."""
    set_slide_bg(slide)
    add_header(
        slide,
        "Equal-Frame Cost Control & Search Concentration",
        "Assisted minus equal-emulator-frame ordinary win rate (overshoot ≤ 3 frames)",
        accent=C_GOLD,
    )

    # Left (54%): Hero Forest Plot
    add_picture_fitted(slide, CHARTS_DIR / "chart_p4_2_forest.png", 0.65, 2.02, 10.6, 7.15)
    # Right (42%): Search Concentration & Macro Diversity chart
    add_picture_fitted(slide, CHARTS_DIR / "chart_p4_2_concentration.png", 11.45, 2.02, 7.85, 7.15)

    # Bottom: 2 crisp 1-line synthesis strips (replacing 3 long prose boxes)
    add_rect(slide, 0.75, 9.32, 10.4, 0.92, C_BLUE_FILL, line_color=C_BLUE, line_pt=1.6)
    add_textbox(
        slide, 0.95, 9.42, 10.0, 0.72,
        "Equal-Cost Verdict: All 3 Indago contrasts (+1.3, +1.0, +1.7 pp) cross 0 → no overall sample-efficiency gain established.",
        font_name=FONT_SANS, font_size=16.5, color=C_TEXT, bold=True, valign=MSO_ANCHOR.MIDDLE,
    )
    add_rect(slide, 11.45, 9.32, 7.80, 0.92, C_RED_FILL, line_color=C_RED, line_pt=1.6)
    add_textbox(
        slide, 11.65, 9.42, 7.40, 0.72,
        "Root Cause: Only 31 legal macros → Sampling already scans all; guided runs collapse to 1–5 macros.",
        font_name=FONT_SANS, font_size=16.0, color=C_TEXT, bold=True, valign=MSO_ANCHOR.MIDDLE,
    )
    add_footer(slide, "Source: docs/evidence/issue-57/formal/analysis/contrasts.csv, costs.csv & search.csv.")


def build_p5_1(slide) -> None:
    """Page 37: Key Takeaway & Future Directions — Thesis Banner + 3 Visual KPI Pillars."""
    set_slide_bg(slide)
    add_header(
        slide,
        "Key Takeaway & Future Directions",
        "Part 5 · Synthesizing Replication, Causal Isolation, and Equal-Budget Evaluation",
        accent=C_TEAL,
    )

    # Hero Thesis Banner
    add_rect(slide, 0.95, 2.08, 18.1, 1.48, C_TEAL_FILL, line_color=C_TEAL, line_pt=2.5)
    add_textbox(
        slide, 1.25, 2.22, 17.5, 1.20,
        "“Benchmark scores are only one check: reliable policy evaluation also matches budgets,\nverifies numerical settings, and tests robustness under controlled changes.”",
        font_name=FONT_SERIF, font_size=26.5, color=C_TEXT, italic=True, align=PP_ALIGN.CENTER, line_spacing=1.24,
    )

    # Three Visual KPI Pillar Cards (giant hero number + concise 2-line takeaway)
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
        add_rect(slide, x, 3.88, 5.70, 3.85, fill, line_color=acc, line_pt=2.2)
        add_textbox(slide, x + 0.2, 4.10, 5.30, 0.95, big,
                    font_name=FONT_MONO, font_size=42, color=acc, bold=True, align=PP_ALIGN.CENTER)
        add_rect(slide, x + 1.1, 5.12, 3.50, 0.035, acc, rounded=False)
        add_textbox(slide, x + 0.2, 5.28, 5.30, 0.52, title,
                    font_name=FONT_SERIF, font_size=23, color=C_TEXT, bold=True, align=PP_ALIGN.CENTER)
        add_textbox(slide, x + 0.25, 5.88, 5.20, 1.65, sub,
                    font_name=FONT_SANS, font_size=17.0, color=C_MUTED, align=PP_ALIGN.CENTER, line_spacing=1.32)

    # Bottom: 2 concise side-by-side Next Steps badges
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
    """Page 38: References, Team Contributions & Academic Integrity (clean & scannable)."""
    set_slide_bg(slide)
    add_header(
        slide,
        "References, Team Contributions & Academic Integrity",
        "Part 5 · Citations, Shared Evidence & AI Assistance Disclosure",
        accent=C_BLUE,
    )

    add_card(
        slide, 0.85, 2.10, 9.1, 4.55,
        "Key References & Stack",
        [
            "• Mnih et al., Nature 518, 529–533 (2015) & Torch7 release.",
            "• Biagiola & Tonella, ACM TOSEM (2024) — Indago framework.",
            "• PyTorch, ALE-Py, Gymnasium, PettingZoo, Multi-Agent ALE.",
            "• Archived Evidence: Issues #25, #28, #40/#41, #44, #56, #57.",
        ],
        accent=C_BLUE, fill_color=C_BLUE_FILL, title_size=22.5, body_size=17.5,
    )

    add_card(
        slide, 10.25, 2.10, 8.9, 4.55,
        "Team Contributions (Report Table 11)",
        [
            "• Junhao Huang (2260032112): ReplayBuffer, Trainer, Windows verification, Part 1–2.",
            "• Kunlong Shen (2260031685): Envs, checkpoint/resume, 5M extension, Part 2–4a.",
            "• Bowen Chen (2260031814): QNetwork, Agent/Runner, diagnostics & causal/Indago, Part 4b–5.",
        ],
        accent=C_GREEN, fill_color=C_GREEN_FILL, title_size=22.5, body_size=17.2,
    )

    add_card(
        slide, 0.85, 6.95, 9.1, 3.10,
        "Dual-Course Shared Evidence",
        [
            "• Saturday's DQN project and Monday's Indago project share the same versioned Pong evidence; experiments are counted once.",
            "• Original Indago Parking replication is documented separately.",
        ],
        accent=C_GOLD, fill_color=C_GOLD_FILL, title_size=21.5, body_size=17.0,
    )

    add_card(
        slide, 10.25, 6.95, 8.9, 3.10,
        "AI Assistance & Verification",
        [
            "• AI assisted with code drafting, data scripting, and slide visuals.",
            "• Every metric, figure, and citation was manually verified against raw logs.",
        ],
        accent=C_TEAL, fill_color=C_TEAL_FILL, title_size=21.5, body_size=17.0,
    )
    add_footer(slide, "Thank you! Ready for 2-minute English Q&A (quick-jump index available for Pages 11–38).")


# ---------------------------------------------------------------------------
# ANIMATION SLIDE EMBEDDING + AUTOPLAY TIMING
# ---------------------------------------------------------------------------

def extract_frame(mp4_path: Path, out_png: Path, end_frame: bool = False) -> Path:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y"]
    if end_frame:
        cmd += ["-sseof", "-0.08"]
    cmd += ["-i", str(mp4_path), "-frames:v", "1", str(out_png)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out_png


def attach_autoplay_timing(slide, movie_shape_id: int) -> None:
    # python-pptx's add_movie() already appends a <p:timing> with delay="indefinite" (click-to-play).
    # OOXML CT_Slide allows at most ONE <p:timing> child under <p:sld>; remove any existing one first
    # so PowerPoint neither triggers a repair error nor drops autoplay.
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


def add_animation_slides(
    prs: Presentation,
    scene_name: str,
    page_counter: list[int],
    static_backup_mode: bool = False,
) -> int:
    cfg_path = CACHE_DIR / "slides" / f"{scene_name}.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    blank_layout = prs.slide_layouts[6]
    poster_dir = CACHE_DIR / "posters" / scene_name
    count = 0
    for idx, s in enumerate(cfg["slides"]):
        mp4_path = CACHE_DIR / s["file"]
        slide = prs.slides.add_slide(blank_layout)
        set_slide_bg(slide)
        if static_backup_mode:
            end_png = extract_frame(mp4_path, poster_dir / f"end_{idx+1:02d}.png", end_frame=True)
            slide.shapes.add_picture(str(end_png), 0, 0, width=SLIDE_W, height=SLIDE_H)
        else:
            start_png = extract_frame(mp4_path, poster_dir / f"start_{idx+1:02d}.png", end_frame=False)
            movie = slide.shapes.add_movie(
                str(mp4_path),
                0, 0,
                width=SLIDE_W,
                height=SLIDE_H,
                poster_frame_image=str(start_png),
                mime_type="video/mp4",
            )
            attach_autoplay_timing(slide, movie.shape_id)
        add_page_number(slide, page_counter[0], 38)
        page_counter[0] += 1
        count += 1
    return count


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
        add_page_number(sl, page[0], 38)
        page[0] += 1

    # Exact 38-page sequence from outline.md
    add_static(build_p1_1)                           # Page 1
    add_static(build_p1_2)                           # Page 2
    add_animation_slides(prs, "RLBasicsPong", page, static_backup_mode)             # Pages 3-10 (8)
    add_animation_slides(prs, "DQNMechanism", page, static_backup_mode)             # Pages 11-17 (7)
    add_static(build_p2)                             # Page 18
    add_animation_slides(prs, "ReplicationBudgetCurves", page, static_backup_mode)  # Pages 19-22 (4)
    add_static(build_p3_1)                           # Page 23
    add_static(build_p3_2, issue44)                  # Page 24
    add_animation_slides(prs, "CausalChallengerStudy", page, static_backup_mode)    # Pages 25-29 (5)
    add_animation_slides(prs, "IndagoOptionSearch", page, static_backup_mode)       # Pages 30-34 (5)
    add_static(build_p4_1, outcomes)                 # Page 35
    add_static(build_p4_2, contrasts)                # Page 36
    add_static(build_p5_1)                           # Page 37
    add_static(build_p5_2)                           # Page 38

    assert page[0] - 1 == 38, f"Expected 38 slides, got {page[0] - 1}"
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
        (18, build_p2, ()),
        (23, build_p3_1, ()),
        (24, build_p3_2, (issue44,)),
        (35, build_p4_1, (outcomes,)),
        (36, build_p4_2, (contrasts,)),
        (37, build_p5_1, ()),
        (38, build_p5_2, ()),
    ]
    for pnum, fn, args in specs:
        sl = prs.slides.add_slide(blank)
        fn(sl, *args)
        add_page_number(sl, pnum, 38)

    out_pptx = CACHE_DIR / "static_9_slides.pptx"
    prs.save(str(out_pptx))
    return out_pptx


def main() -> None:
    RENDERS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Build 9 static slides QA deck & render PNGs
    qa_dir = CACHE_DIR / "qa_static"
    qa_dir.mkdir(parents=True, exist_ok=True)
    static_pptx = build_static_only_qa_deck()
    subprocess.run(
        ["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(qa_dir), str(static_pptx)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["pdftoppm", "-png", "-r", "120", str(qa_dir / "static_9_slides.pdf"), str(qa_dir / "static")],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    print("Rendered 9 static QA PNGs in:", qa_dir)

    # 2. Build final 38-slide interactive offline PPTX (with embedded auto-playing MP4s)
    final_pptx = RENDERS_DIR / "MIAE01-Final-Presentation.pptx"
    prs_main = build_deck(static_backup_mode=False)
    prs_main.save(str(final_pptx))
    print(f"Saved 38-slide interactive PPTX: {final_pptx} ({final_pptx.stat().st_size / (1024*1024):.2f} MB)")

    # 3. Build 38-page static PDF backup (end-frame PNGs for all 29 animations + 9 static slides)
    backup_pptx = CACHE_DIR / "MIAE01-Final-Presentation-Backup.pptx"
    prs_backup = build_deck(static_backup_mode=True)
    prs_backup.save(str(backup_pptx))
    subprocess.run(
        ["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(RENDERS_DIR), str(backup_pptx)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    backup_pdf = RENDERS_DIR / "MIAE01-Final-Presentation-Backup.pdf"
    print(f"Saved 38-page static PDF backup: {backup_pdf} ({backup_pdf.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
