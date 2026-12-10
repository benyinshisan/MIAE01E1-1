"""Build the 38-step Living Pong 3Blue1Brown Story Edition for MIAE01.

Locked structure (based on v5 LivingPong-36step + expanded speaker-friendly Act 5):
- Act 1 (P1–P19 · Junhao Huang):
    P1 Cover + P2–P9 RLBasicsPong (with Pong rules strip) + P10–P16 DQNMechanism
    + P17 s14_3b1b_master_flow + P18 s16_3b1b_replay_buffer_flow + P19 s15_3b1b_q_update_flow
- Act 2 (P20–P24 · Kunlong Shen):
    P20 Replication Summary + P21–P24 Act2LivingPongEvolution
- Act 3 (P25–P29 · Kunlong Shen):
    P25–P28 Act3LivingPongAnomaly + P29 s17_3b1b_parallel_pong_flow
- Act 4 (P30–P33 · Bowen Chen):
    P30–P33 Act4LivingPongIndago (updated ghost-paddle & fanned-trajectory visuals)
- Act 5 (P34–P38 · Bowen Chen — expanded 1-idea-per-slide presentation design):
    P34 Act 5.1 · 4,500 Matches: High Win Rates (no equal-frame spoiler)
    P35 Act 5.2 · The Plot Twist: Count Every Emulator Frame (~0 pp gain)
    P36 Act 5.3 · Why Indago Couldn't Accelerate Further (31-macro collapse)
    P37 Act 5.4 · One Takeaway & What Comes Next (standalone closing synthesis)
    P38 Credits, Team Contributions & Q&A
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
REPORT_DIR = REPO_ROOT / "report-video"
CACHE_DIR = REPORT_DIR / "cache"
CHARTS_DIR = CACHE_DIR / "charts"
RENDERS_DIR = REPORT_DIR / "renders"
OUT_DIR = Path("/working_dir/c_3457804c473f48f0/artifacts/file_generation/ttl=63d/output")

TOTAL_PAGES = 38

# Borderless 3b1b Blackboard Palette
BG_DARK = RGBColor(0x0F, 0x11, 0x15)
C_TEXT = RGBColor(0xF1, 0xF5, 0xF9)
C_SOFT = RGBColor(0xDC, 0xE3, 0xEE)
C_MUTED = RGBColor(0x94, 0xA3, 0xB8)
C_FOOT = RGBColor(0x64, 0x74, 0x8B)
C_BORDER = RGBColor(0x26, 0x2B, 0x36)
C_CYAN = RGBColor(0x58, 0xC4, 0xDD)   # 3b1b steel cyan
C_GOLD = RGBColor(0xE5, 0xB5, 0x67)   # 3b1b warm gold
C_GREEN = RGBColor(0x83, 0xC1, 0x67)  # 3b1b sage green
C_RED = RGBColor(0xE0, 0x6C, 0x75)    # muted coral

FONT_SERIF = "Liberation Serif"
FONT_SANS = "Liberation Sans"
FONT_MONO = "Liberation Mono"

SLIDE_W = Inches(20.0)
SLIDE_H = Inches(11.25)
P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"


def set_bg(slide) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = BG_DARK


def add_line(slide, left: float, top: float, width: float, height: float, color: RGBColor) -> None:
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    sh.fill.solid()
    sh.fill.fore_color.rgb = color
    sh.line.fill.background()
    sh.shadow.inherit = False


def add_text(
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
    line_spacing: float = 1.22,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, line in enumerate(text.split("\n")):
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


def add_header(slide, title: str, subtitle: str, accent: RGBColor = C_CYAN) -> None:
    add_text(slide, 0.8, 0.42, 18.4, 0.82, title, FONT_SERIF, 40, C_TEXT, bold=True, align=PP_ALIGN.CENTER)
    add_line(slide, 2.0, 1.30, 16.0, 0.016, C_BORDER)
    add_line(slide, 8.6, 1.29, 2.8, 0.036, accent)
    add_text(slide, 0.8, 1.42, 18.4, 0.48, subtitle, FONT_SANS, 18.5, C_MUTED, align=PP_ALIGN.CENTER)


def add_page_num(slide, page_num: int) -> None:
    add_text(slide, 18.35, 10.52, 1.35, 0.46, f"{page_num}/{TOTAL_PAGES}", FONT_MONO, 15.5, C_FOOT, bold=True, align=PP_ALIGN.RIGHT)


def add_picture_fitted(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float):
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    if ratio >= (max_w / max_h):
        w, h = max_w, max_w / ratio
        x, y = left, top + (max_h - h) / 2.0
    else:
        h, w = max_h, max_h * ratio
        x, y = left + (max_w - w) / 2.0, top
    return slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def add_stat_anchor(
    slide,
    left: float,
    top: float,
    width: float,
    big_num: str,
    label: str,
    sub: str,
    accent: RGBColor,
    num_size: float = 42,
) -> None:
    """Pure 3b1b floating number anchor — zero box, zero clutter."""
    add_text(slide, left, top, width, 0.82, big_num, FONT_MONO, num_size, accent, bold=True, align=PP_ALIGN.CENTER)
    rw = min(2.4, width * 0.44)
    add_line(slide, left + (width - rw) / 2.0, top + 0.84, rw, 0.025, C_BORDER)
    add_text(slide, left, top + 0.94, width, 0.44, label, FONT_SERIF, 20, C_TEXT, bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, left, top + 1.38, width, 0.50, sub, FONT_SANS, 15, C_MUTED, align=PP_ALIGN.CENTER)


def add_cue_block(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    kicker: str,
    body: str,
    accent: RGBColor,
    kicker_size: float = 21,
    body_size: float = 16.5,
) -> None:
    """Borderless speaker cue with a thin vertical accent bar (zero boxed cards)."""
    add_line(slide, left, top + 0.06, 0.055, height - 0.14, accent)
    add_text(slide, left + 0.24, top, width - 0.24, 0.46, kicker, FONT_SERIF, kicker_size, accent, bold=True)
    add_text(slide, left + 0.24, top + 0.48, width - 0.24, height - 0.48, body, FONT_SANS, body_size, C_SOFT, line_spacing=1.32)


# ---------------------------------------------------------------------------
# STATIC SLIDES: P1, P20 + EXPANDED SPEAKER-FRIENDLY ACT 5 (P34–P38)
# ---------------------------------------------------------------------------

def build_p1_cover(slide) -> None:
    """Page 1: Pure 3b1b Story Hook."""
    set_bg(slide)
    add_text(
        slide, 0.8, 0.72, 18.4, 1.05,
        "Can a Machine Learn Pong from Pixels Alone?",
        FONT_SERIF, 48, C_TEXT, bold=True, align=PP_ALIGN.CENTER,
    )
    add_line(slide, 2.6, 1.84, 14.8, 0.016, C_BORDER)
    add_line(slide, 8.2, 1.83, 3.6, 0.038, C_CYAN)
    add_text(
        slide, 1.0, 1.98, 18.0, 0.52,
        "Replicating Nature DQN, Discovering a Legal Challenger, and Auditing Indago",
        FONT_SANS, 21, C_MUTED, align=PP_ALIGN.CENTER,
    )

    add_picture_fitted(slide, CHARTS_DIR / "chart_p1_arena.png", 1.1, 2.85, 17.8, 5.85)

    add_text(
        slide, 1.0, 9.15, 18.0, 0.45,
        "Act 1  Pixels → DQN     ·     Act 2  Replication     ·     Act 3  The Anomaly     ·     Act 4  Challenger & Indago     ·     Act 5  The Twist",
        FONT_SANS, 15.5, C_CYAN, align=PP_ALIGN.CENTER,
    )
    add_text(
        slide, 1.0, 9.75, 18.0, 0.48,
        "Junhao Huang  ·  Kunlong Shen  ·  Bowen Chen     |     MIAE01 Final Presentation",
        FONT_SERIF, 18.5, C_MUTED, align=PP_ALIGN.CENTER,
    )


def build_p20_replication(slide) -> None:
    """Page 20: Act 2 One-Slide Replication Summary."""
    set_bg(slide)
    add_header(
        slide,
        "Act 2 · Replicating Nature DQN in One Glance",
        "2.5M steps fall short; 5M matched steps beat Human across all 3 seeds",
        accent=C_GREEN,
    )

    add_picture_fitted(slide, CHARTS_DIR / "chart_p1_2_benchmark.png", 0.75, 2.15, 11.4, 7.65)

    add_stat_anchor(
        slide, 12.6, 2.35, 6.6,
        "+15.36", "5M Matched Extension",
        "Up from −6.72 at 2.5M  ·  all 3 seeds beat Human (+9.3)",
        C_GREEN, num_size=46,
    )
    add_stat_anchor(
        slide, 12.6, 5.05, 6.6,
        "4× Less RAM", "200k uint8 Replay Buffer",
        "22.0 GB → 5.6 GB host RAM  ·  fits cleanly on student GPUs",
        C_CYAN, num_size=40,
    )
    add_stat_anchor(
        slide, 12.6, 7.65, 6.6,
        "4 / 4 Exact", "Reproducibility Verified",
        "Cross-host & CUDA TF32=OFF fixed-weight replay audited",
        C_GOLD, num_size=40,
    )

    add_text(
        slide, 0.8, 10.48, 17.2, 0.45,
        "Single-player ALE/Pong-v5  ·  30-game independent final-checkpoint evaluation (ε = 0.05).",
        FONT_SANS, 14.5, C_FOOT,
    )


def build_p34_act5_winrates(slide) -> None:
    """Page 34: Act 5.1 — High Win Rates Across 4,500 Matches (no equal-frame spoiler yet)."""
    set_bg(slide)
    add_header(
        slide,
        "Act 5 · At First Glance, Indago Looks Dominant",
        "4,500 complete two-player matches against 3 frozen 5M DQN champions",
        accent=C_GREEN,
    )

    add_picture_fitted(slide, CHARTS_DIR / "chart_act5_winrates.png", 0.65, 2.15, 11.85, 7.85)

    add_stat_anchor(
        slide, 13.0, 2.35, 6.2,
        "88.7% – 97.7%", "Indago-Assisted Win Rate",
        "90.7% (T1)  ·  88.7% (T2)  ·  97.7% (T3) across 300 games/bar",
        C_GREEN, num_size=36,
    )
    add_stat_anchor(
        slide, 13.0, 4.95, 6.2,
        "4,500 / 4,500", "Clean Natural Finishes",
        "0 timeouts  ·  0 left serve penalties  ·  100 held-out families",
        C_CYAN, num_size=36,
    )
    add_stat_anchor(
        slide, 13.0, 7.55, 6.2,
        "88.0%", "Unchanged Student Baseline",
        "Already dominates frozen DQN — so how much did search add?",
        C_GOLD, num_size=38,
    )

    add_text(
        slide, 0.8, 10.48, 17.2, 0.45,
        "Two-player match win rate  ·  27 training runs / 45 frozen checkpoints × 100 families = 4,500 matches (+600 reference).",
        FONT_SANS, 14.5, C_FOOT,
    )


def build_p35_act5_equal_frame(slide) -> None:
    """Page 35: Act 5.2 — The Plot Twist: Count Every Emulator Frame."""
    set_bg(slide)
    add_header(
        slide,
        "Act 5 · The Plot Twist: Count Every Emulator Frame",
        "When ordinary learning gets the exact same simulator frames, Indago's edge vanishes",
        accent=C_GOLD,
    )

    add_picture_fitted(slide, CHARTS_DIR / "chart_act5_equal_frame.png", 0.65, 2.15, 12.15, 7.80)

    # Right column: Giant zero-delta anchor + 3 clean speaker cues
    add_stat_anchor(
        slide, 13.15, 2.25, 6.1,
        "~0 pp Δ", "Net Indago Gain at Equal Frames",
        "+1.3, +1.0, +1.7 pp — all three 95% CIs cross zero",
        C_GOLD, num_size=44,
    )
    add_cue_block(
        slide, 13.25, 4.75, 5.95, 1.50,
        "1 · Strict Equal-Frame Accounting",
        "Ordinary learning extended to match total assisted + search frames (within ±3 frames).",
        C_CYAN, kicker_size=19.5, body_size=15.5,
    )
    add_cue_block(
        slide, 13.25, 6.45, 5.95, 1.50,
        "2 · No Reliable Indago Advantage",
        "Every Indago interval straddles 0 pp — extra simulator budget explains the headline gain.",
        C_GREEN, kicker_size=19.5, body_size=15.5,
    )
    add_cue_block(
        slide, 13.25, 8.15, 5.95, 1.45,
        "3 · Exploratory Outlier Noted",
        "Random on Target 2 (+9.7 pp) is unadjusted and does not generalize across T1 / T3.",
        C_MUTED, kicker_size=19.5, body_size=15.5,
    )

    add_text(
        slide, 0.8, 10.48, 17.2, 0.45,
        "85,125,899 total emulator frames audited  ·  95% crossed-bootstrap confidence intervals across 100 opening families.",
        FONT_SANS, 14.5, C_FOOT,
    )


def build_p36_act5_collapse(slide) -> None:
    """Page 36: Act 5.3 — Why Indago Couldn't Accelerate Further (31-Macro Collapse)."""
    set_bg(slide)
    add_header(
        slide,
        "Act 5 · Why Didn't Indago Accelerate Further?",
        "In a 31-macro search space, uniform sampling already covers nearly everything",
        accent=C_RED,
    )

    add_picture_fitted(slide, CHARTS_DIR / "chart_act5_collapse.png", 0.65, 2.15, 11.75, 7.80)

    add_stat_anchor(
        slide, 12.95, 2.35, 6.25,
        "31", "Total Legal Opening Macros",
        "Small enough for random search to cover 25–28 per run",
        C_GOLD, num_size=46,
    )
    add_stat_anchor(
        slide, 12.95, 4.95, 6.25,
        "574 / 576", "Sampling = Hill Climbing (99.7%)",
        "Almost zero headroom left for local hill-climbing steps",
        C_RED, num_size=40,
    )
    add_stat_anchor(
        slide, 12.95, 7.55, 6.25,
        "1 – 5", "Distinct Guided Picks per Run",
        "Surrogate repeatedly locks onto the same few favorite macros",
        C_CYAN, num_size=44,
    )

    add_text(
        slide, 0.8, 10.48, 17.2, 0.45,
        "Scalability boundary: 1 game + 31 legal macros leaves large-scale search behavior open for future work.",
        FONT_SANS, 14.5, C_FOOT,
    )


def build_p37_act5_takeaway(slide) -> None:
    """Page 37: Act 5.4 — Standalone Closing Moral, 3-Pillar Synthesis & Next Steps."""
    set_bg(slide)
    add_header(
        slide,
        "Takeaway · Beyond the Benchmark Score",
        "Three lessons from pixels, legal challengers, and honest frame accounting",
        accent=C_CYAN,
    )

    # Centerpiece 3b1b thesis quote
    add_line(slide, 2.6, 2.45, 14.8, 0.018, C_BORDER)
    add_line(slide, 8.8, 2.44, 2.4, 0.036, C_GOLD)
    add_text(
        slide, 1.4, 2.82, 17.2, 2.15,
        "“A high benchmark score is only Act 1.\n"
        "Freeze the champion, poke it with a legal challenger,\n"
        "and count every frame honestly.”",
        FONT_SERIF, 32, C_TEXT, italic=True, align=PP_ALIGN.CENTER, line_spacing=1.35,
    )
    add_line(slide, 2.6, 5.25, 14.8, 0.018, C_BORDER)

    # Three clean borderless horizontal pillars
    add_cue_block(
        slide, 1.0, 5.95, 5.5, 3.35,
        "01 · Match Budgets Honestly",
        "2.5M steps fell short (−6.72), while 5M matched steps beat Human (+15.36 vs. +9.3).\n\nUnder equal emulator frames, Indago's headline gain disappears (~0 pp).",
        C_GREEN, kicker_size=22, body_size=16.5,
    )
    add_cue_block(
        slide, 7.25, 5.95, 5.5, 3.35,
        "02 · Verify Causality & Numerics",
        "Legal opponent moves rewrite a frozen 5M DQN's actions in 61–64 / 64 families before ball trajectory diverges.\n\nDisabling TF32 restores 4/4 exact replay.",
        C_RED, kicker_size=22, body_size=16.5,
    )
    add_cue_block(
        slide, 13.5, 5.95, 5.5, 3.35,
        "03 · What Comes Next",
        "Expand beyond 31 opening macros into richer multi-step spaces.\n\nAdd diversity-aware acquisition and always evaluate under equal-frame controls.",
        C_GOLD, kicker_size=22, body_size=16.5,
    )


def build_p38_credits(slide) -> None:
    """Page 38: Minimalist Credits, Team Roles & Q&A."""
    set_bg(slide)
    add_header(
        slide,
        "Thank You · Questions?",
        "MIAE01 Machine Learning Programming and Tools  ·  Atari Pong DQN Project",
        accent=C_CYAN,
    )

    add_line(slide, 1.6, 2.75, 0.05, 3.20, C_CYAN)
    add_text(slide, 1.95, 2.72, 7.6, 0.50, "Team & Contributions", FONT_SERIF, 25, C_CYAN, bold=True)
    add_text(
        slide, 1.95, 3.38, 7.6, 2.65,
        "Junhao Huang (2260032112)\n"
        "ReplayBuffer · Trainer · Act 1\n\n"
        "Kunlong Shen (2260031685)\n"
        "Environments · 5M Extension · Act 2–3\n\n"
        "Bowen Chen (2260031814)\n"
        "QNetwork · Causal & Indago Audits · Act 4–5",
        FONT_SANS, 17.5, C_SOFT, line_spacing=1.25,
    )

    add_line(slide, 10.6, 2.75, 0.05, 3.20, C_GOLD)
    add_text(slide, 10.95, 2.72, 7.8, 0.50, "Core References & Integrity", FONT_SERIF, 25, C_GOLD, bold=True)
    add_text(
        slide, 10.95, 3.38, 7.8, 2.65,
        "• Mnih et al., Nature 518 (2015) — Nature DQN\n"
        "• Biagiola & Tonella, ACM TOSEM (2024) — Indago\n"
        "• PyTorch · ALE-Py · Gymnasium · PettingZoo\n"
        "• Shared Pong evidence archive counted once (Issues #25–#57)\n"
        "• AI-assisted visuals & drafting; 100% metrics human-verified",
        FONT_SANS, 17.0, C_SOFT, line_spacing=1.42,
    )

    add_line(slide, 3.2, 7.45, 13.6, 0.016, C_BORDER)
    add_text(
        slide, 1.0, 7.95, 18.0, 0.85,
        "Ready for Q&A",
        FONT_SERIF, 36, C_TEXT, bold=True, align=PP_ALIGN.CENTER,
    )
    add_text(
        slide, 1.0, 8.85, 18.0, 0.48,
        "Backup data available for multi-host hardware, TF32 replay logs, and 30-pair local Q-probe",
        FONT_SANS, 16.5, C_MUTED, align=PP_ALIGN.CENTER,
    )


# ---------------------------------------------------------------------------
# VIDEO EMBEDDING & LOSSLESS CONCAT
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
    if len(mp4_paths) == 1:
        return mp4_paths[0]
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    list_file = out_mp4.with_suffix(".txt")
    list_file.write_text("\n".join(f"file '{p.resolve()}'" for p in mp4_paths) + "\n", encoding="utf-8")
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(list_file), "-c", "copy", str(out_mp4)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return out_mp4


def attach_autoplay(slide, movie_shape_id: int) -> None:
    for existing in slide._element.findall(f"{{{P_NS}}}timing"):
        slide._element.remove(existing)
    xml = (
        f'<p:timing xmlns:p="{P_NS}"><p:tnLst><p:par>'
        '<p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot">'
        '<p:childTnLst><p:video><p:cMediaNode vol="80000">'
        '<p:cTn id="2" fill="hold" display="0"><p:stCondLst><p:cond delay="0"/></p:stCondLst></p:cTn>'
        f'<p:tgtEl><p:spTgt spid="{movie_shape_id}"/></p:tgtEl>'
        '</p:cMediaNode></p:video></p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>'
    )
    slide._element.append(etree.fromstring(xml))


def embed_video(prs: Presentation, mp4_path: Path, poster_dir: Path, stem: str, page: list[int], backup: bool) -> None:
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(sl)
    if backup:
        png = extract_frame(mp4_path, poster_dir / f"end_{stem}.png", end_frame=True)
        sl.shapes.add_picture(str(png), 0, 0, width=SLIDE_W, height=SLIDE_H)
    else:
        png = extract_frame(mp4_path, poster_dir / f"start_{stem}.png", end_frame=False)
        mv = sl.shapes.add_movie(str(mp4_path), 0, 0, width=SLIDE_W, height=SLIDE_H, poster_frame_image=str(png), mime_type="video/mp4")
        attach_autoplay(sl, mv.shape_id)
    add_page_num(sl, page[0])
    page[0] += 1


def add_anim_groups(prs: Presentation, scene: str, groups: list[list[int]], page: list[int], backup: bool) -> None:
    cfg = json.loads((CACHE_DIR / "slides" / f"{scene}.json").read_text(encoding="utf-8"))
    slides_meta = cfg["slides"]
    pdir = CACHE_DIR / "posters_story" / scene
    mdir = CACHE_DIR / "merged_story" / scene
    for idx, grp in enumerate(groups):
        mp4s = [CACHE_DIR / slides_meta[i]["file"] for i in grp]
        tag = f"s{idx+1:02d}_" + "-".join(str(i) for i in grp)
        clip = concat_mp4s(mp4s, mdir / f"{tag}.mp4")
        embed_video(prs, clip, pdir, tag, page, backup)


def build_story_deck(backup: bool = False) -> Presentation:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]
    page = [1]

    def add_static(fn):
        sl = prs.slides.add_slide(blank)
        fn(sl)
        add_page_num(sl, page[0])
        page[0] += 1

    # Act 1 · From Pixels to DQN + Flagship Code Flows — Junhao Huang (P1–P19)
    add_static(build_p1_cover)                                                                                   # P1
    add_anim_groups(prs, "RLBasicsPong", [[i] for i in range(8)], page, backup)                                  # P2–P9
    add_anim_groups(prs, "DQNMechanism", [[i] for i in range(7)], page, backup)                                  # P10–P16
    embed_video(prs, RENDERS_DIR / "s14_3b1b_master_flow_1080p60.mp4", CACHE_DIR / "posters_story/code", "s14", page, backup)        # P17
    embed_video(prs, RENDERS_DIR / "s16_3b1b_replay_buffer_flow_1080p60.mp4", CACHE_DIR / "posters_story/code", "s16", page, backup) # P18
    embed_video(prs, RENDERS_DIR / "s15_3b1b_q_update_flow_1080p60.mp4", CACHE_DIR / "posters_story/code", "s15", page, backup)      # P19

    # Act 2 · Watching DQN Learn Pong — Kunlong Shen (P20–P24)
    add_static(build_p20_replication)                                                                            # P20
    add_anim_groups(prs, "Act2LivingPongEvolution", [[i] for i in range(4)], page, backup)                       # P21–P24

    # Act 3 · The Anomaly & Birth of the Legal Challenger — Kunlong Shen (P25–P29)
    add_anim_groups(prs, "Act3LivingPongAnomaly", [[i] for i in range(4)], page, backup)                         # P25–P28
    embed_video(prs, RENDERS_DIR / "s17_3b1b_parallel_pong_flow_1080p60.mp4", CACHE_DIR / "posters_story/code", "s17", page, backup) # P29

    # Act 4 · Hunting Weak Spots with Indago — Bowen Chen (P30–P33)
    add_anim_groups(prs, "Act4LivingPongIndago", [[i] for i in range(4)], page, backup)                          # P30–P33

    # Act 5 · Expanded Speaker-Friendly Data & Closing — Bowen Chen (P34–P38)
    add_static(build_p34_act5_winrates)                                                                          # P34
    add_static(build_p35_act5_equal_frame)                                                                       # P35
    add_static(build_p36_act5_collapse)                                                                          # P36
    add_static(build_p37_act5_takeaway)                                                                          # P37
    add_static(build_p38_credits)                                                                                # P38

    assert page[0] - 1 == TOTAL_PAGES, f"Expected {TOTAL_PAGES}, got {page[0] - 1}"
    return prs


def main() -> None:
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import generate_static_charts as gsc
    gsc.generate_all_charts()

    # 1. QA all 7 static slides
    qa_dir = CACHE_DIR / "qa_story"
    qa_dir.mkdir(parents=True, exist_ok=True)
    for f in qa_dir.glob("story-*.png"):
        f.unlink()
    prs_qa = Presentation()
    prs_qa.slide_width = SLIDE_W
    prs_qa.slide_height = SLIDE_H
    for pnum, fn in [
        (1, build_p1_cover),
        (20, build_p20_replication),
        (34, build_p34_act5_winrates),
        (35, build_p35_act5_equal_frame),
        (36, build_p36_act5_collapse),
        (37, build_p37_act5_takeaway),
        (38, build_p38_credits),
    ]:
        sl = prs_qa.slides.add_slide(prs_qa.slide_layouts[6])
        fn(sl)
        add_page_num(sl, pnum)
    qa_pptx = qa_dir / "story_7_static.pptx"
    prs_qa.save(str(qa_pptx))
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(qa_dir), str(qa_pptx)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["pdftoppm", "-png", "-r", "120", str(qa_dir / "story_7_static.pdf"), str(qa_dir / "story")], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # 2. Full 38-step interactive PPTX
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_pptx = OUT_DIR / "MIAE01-Final-Presentation-LivingPong-38step.pptx"
    prs_main = build_story_deck(backup=False)
    prs_main.save(str(out_pptx))
    print(f"Saved 38-step Living Pong Story PPTX: {out_pptx} ({out_pptx.stat().st_size / (1024*1024):.2f} MB)")

    # 3. Full 38-step static Backup PDF
    bk_pptx = CACHE_DIR / "MIAE01-Final-Presentation-LivingPong-38step-Backup.pptx"
    prs_bk = build_story_deck(backup=True)
    prs_bk.save(str(bk_pptx))
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(OUT_DIR), str(bk_pptx)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    out_pdf = OUT_DIR / "MIAE01-Final-Presentation-LivingPong-38step-Backup.pdf"
    print(f"Saved 38-step Living Pong Story Backup PDF: {out_pdf} ({out_pdf.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
