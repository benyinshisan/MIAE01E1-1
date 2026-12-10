"""Build the 22-slide 5-Act 3Blue1Brown Story Edition for MIAE01.

Ultra-low-text, borderless #0F1115 blackboard design:
- 5 ultra-minimalist static slides (P1, P10, P20, P21, P22) carrying only visual charts & key numbers
- 17 auto-playing 1080p60 embedded MP4 animation slides (reusing all 5 Manim chapters + s14-s17)
- Global page numbers 1/22 .. 22/22
"""
from __future__ import annotations

import csv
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

TOTAL_PAGES = 32

# Theme 1 · Borderless 3b1b Blackboard Palette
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
    add_text(slide, 0.8, 1.40, 18.4, 0.48, subtitle, FONT_SANS, 18.5, C_MUTED, align=PP_ALIGN.CENTER)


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
    add_text(slide, left, top + 1.38, width, 0.46, sub, FONT_SANS, 15, C_MUTED, align=PP_ALIGN.CENTER)


# ---------------------------------------------------------------------------
# 5 ULTRA-MINIMALIST 3B1B STATIC SLIDES (SPOKEN-STORY FIRST)
# ---------------------------------------------------------------------------

def build_p1_cover(slide) -> None:
    """Page 1: Pure 3b1b Story Hook — Title + Hero Arena Visual + Minimal Speaker Credits."""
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

    # Hero visual floating in generous dark space
    add_picture_fitted(slide, CHARTS_DIR / "chart_p1_arena.png", 1.1, 2.85, 17.8, 5.85)

    # Minimal 5-act visual breadcrumb (1 quiet line, zero boxes)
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


def build_p10_replication(slide) -> None:
    """Page 10: Act 2 One-Slide Replication Summary (no deep multi-host detour)."""
    set_bg(slide)
    add_header(
        slide,
        "Act 2 · Replicating Nature DQN in One Glance",
        "2.5M steps fall short; 5M matched steps beat Human across all 3 seeds",
        accent=C_GREEN,
    )

    add_picture_fitted(slide, CHARTS_DIR / "chart_p1_2_benchmark.png", 0.75, 2.15, 11.4, 7.65)

    # Right column: 3 giant borderless 3b1b floating anchors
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


def build_p20_twist(slide) -> None:
    """Page 20: Act 5 The Plot Twist — 4,500 Matches vs. Equal-Frame Control."""
    set_bg(slide)
    add_header(
        slide,
        "Act 5 · High Win Rates — Until We Count Every Frame",
        "4,500 complete two-player matches against 3 frozen 5M DQN champions",
        accent=C_GOLD,
    )

    add_picture_fitted(slide, CHARTS_DIR / "chart_p4_1_winrates.png", 0.55, 2.02, 9.75, 6.35)
    add_picture_fitted(slide, CHARTS_DIR / "chart_p4_2_forest.png", 10.45, 2.02, 8.95, 6.35)

    # Bottom: 3 ultra-clean floating stat anchors (zero boxes)
    add_stat_anchor(
        slide, 0.85, 8.50, 5.6,
        "90.7% – 97.7%", "Indago-Assisted Win Rate",
        "4,500 / 4,500 matches completed naturally",
        C_GREEN, num_size=34,
    )
    add_stat_anchor(
        slide, 7.20, 8.50, 5.6,
        "88.0%", "Unchanged Student Baseline",
        "Already dominates frozen 5M DQN without search",
        C_CYAN, num_size=34,
    )
    add_stat_anchor(
        slide, 13.55, 8.50, 5.6,
        "~0 pp Δ", "Equal-Frame Indago Gain",
        "+1.3, +1.0, +1.7 pp — all 95% CIs cross 0",
        C_GOLD, num_size=34,
    )


def build_p21_why(slide) -> None:
    """Page 21: Act 5 Why It Collapsed (31 Macros) & One-Sentence 3b1b Moral."""
    set_bg(slide)
    add_header(
        slide,
        "Why Indago Couldn't Accelerate Further",
        "In a 31-macro space, uniform sampling already covers everything",
        accent=C_RED,
    )

    add_picture_fitted(slide, CHARTS_DIR / "chart_p4_2_concentration.png", 0.75, 2.05, 10.4, 7.85)

    # Right side: 2 giant anchors + 1 quiet closing thesis quote
    add_stat_anchor(
        slide, 11.75, 2.35, 3.6,
        "31", "Legal Macros",
        "Entire search space",
        C_GOLD, num_size=46,
    )
    add_stat_anchor(
        slide, 15.65, 2.35, 3.6,
        "1 – 5", "Guided Picks",
        "574/576 identical",
        C_RED, num_size=46,
    )

    add_line(slide, 11.95, 5.10, 7.1, 0.018, C_BORDER)
    add_text(
        slide, 11.85, 5.45, 7.3, 2.80,
        "“A high benchmark score is only Act 1.\n\n"
        "Freeze the champion, poke it with a legal challenger, and count every frame honestly.”",
        FONT_SERIF, 24.5, C_TEXT, italic=True, align=PP_ALIGN.LEFT, line_spacing=1.35,
    )
    add_line(slide, 11.95, 8.45, 7.1, 0.018, C_BORDER)
    add_text(
        slide, 11.85, 8.75, 7.3, 0.90,
        "Next: expand beyond 31 macros & add diversity-aware acquisition under equal-frame budgets.",
        FONT_SANS, 16.0, C_MUTED, line_spacing=1.28,
    )


def build_p22_credits(slide) -> None:
    """Page 22: Minimalist Credits, Team Roles & Q&A."""
    set_bg(slide)
    add_header(
        slide,
        "Thank You · Questions?",
        "MIAE01 Machine Learning Programming and Tools  ·  Atari Pong DQN Project",
        accent=C_CYAN,
    )

    # Left: Team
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

    # Right: References & Integrity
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

    # Act 1 · From Pixels to DQN (Original Modular Act 1 + Bellman Q-Update) — Junhao Huang (Clicks 1–17)
    add_static(build_p1_cover)                                                              # P1
    add_anim_groups(prs, "RLBasicsPong", [[i] for i in range(8)], page, backup)             # P2–P9 (8 click-pauses)
    add_anim_groups(prs, "DQNMechanism", [[i] for i in range(7)], page, backup)             # P10–P16 (7 click-pauses)
    embed_video(prs, RENDERS_DIR / "s15_3b1b_q_update_flow_1080p60.mp4", CACHE_DIR / "posters_story/code", "s15", page, backup)  # P17

    # Act 2 · Watching DQN Learn Pong — Kunlong Shen (Clicks 18–21)
    add_anim_groups(prs, "Act2LivingPongEvolution", [[i] for i in range(4)], page, backup)  # P18–P21 (4 click-pauses)

    # Act 3 · The Anomaly & Birth of the Legal Challenger — Kunlong Shen (Clicks 22–25)
    add_anim_groups(prs, "Act3LivingPongAnomaly", [[i] for i in range(4)], page, backup)    # P22–P25 (4 click-pauses)

    # Act 4 · Hunting Weak Spots with Indago — Bowen Chen (Clicks 26–29)
    add_anim_groups(prs, "Act4LivingPongIndago", [[i] for i in range(4)], page, backup)     # P26–P29 (4 click-pauses)

    # Act 5 · The Plot Twist & Moral — Bowen Chen (Clicks 30–32)
    add_static(build_p20_twist)                                                              # P30
    add_static(build_p21_why)                                                                # P31
    add_static(build_p22_credits)                                                            # P32

    assert page[0] - 1 == TOTAL_PAGES, f"Expected {TOTAL_PAGES}, got {page[0] - 1}"
    return prs


def main() -> None:
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import generate_static_charts as gsc
    gsc.generate_all_charts()

    # 1. QA static 5 slides
    qa_dir = CACHE_DIR / "qa_story"
    qa_dir.mkdir(parents=True, exist_ok=True)
    for f in qa_dir.glob("story-*.png"):
        f.unlink()
    prs_qa = Presentation()
    prs_qa.slide_width = SLIDE_W
    prs_qa.slide_height = SLIDE_H
    for pnum, fn in [(1, build_p1_cover), (30, build_p20_twist), (31, build_p21_why), (32, build_p22_credits)]:
        sl = prs_qa.slides.add_slide(prs_qa.slide_layouts[6])
        fn(sl)
        add_page_num(sl, pnum)
    qa_pptx = qa_dir / "story_5_static.pptx"
    prs_qa.save(str(qa_pptx))
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(qa_dir), str(qa_pptx)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["pdftoppm", "-png", "-r", "120", str(qa_dir / "story_5_static.pdf"), str(qa_dir / "story")], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # 2. Full 22-page interactive PPTX
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_pptx = OUT_DIR / "MIAE01-Final-Presentation-Hybrid-32step.pptx"
    prs_main = build_story_deck(backup=False)
    prs_main.save(str(out_pptx))
    print(f"Saved 32-step Hybrid Story PPTX: {out_pptx} ({out_pptx.stat().st_size / (1024*1024):.2f} MB)")

    # 3. Full 22-page static Backup PDF
    bk_pptx = CACHE_DIR / "MIAE01-Final-Presentation-Hybrid-32step-Backup.pptx"
    prs_bk = build_story_deck(backup=True)
    prs_bk.save(str(bk_pptx))
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(OUT_DIR), str(bk_pptx)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    out_pdf = OUT_DIR / "MIAE01-Final-Presentation-Hybrid-32step-Backup.pdf"
    print(f"Saved 32-step Hybrid Story Backup PDF: {out_pdf} ({out_pdf.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
