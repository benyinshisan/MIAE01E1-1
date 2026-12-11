"""Validate and visually export the 38-slide Chinese deck with local PowerPoint."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.oxml.ns import qn

REPORT_DIR = Path(__file__).resolve().parent.parent
TOTAL_SLIDES = 38
PPTX_PATH = REPORT_DIR / "renders" / "MIAE01-Final-Presentation-LivingPong-38step-ZH.pptx"
QA_DIR = REPORT_DIR / "cache_zh" / "qa_zh38"
STATIC_PAGES = {1, 20, 34, 35, 36, 37, 38}


def validate_deck() -> dict:
    prs = Presentation(PPTX_PATH)
    assert len(prs.slides) == TOTAL_SLIDES, f"Expected {TOTAL_SLIDES} slides, found {len(prs.slides)}"
    video_pages: list[int] = []
    page_footers: list[str] = []
    bounds_warnings: list[str] = []
    for page, slide in enumerate(prs.slides, start=1):
        expected_footer = f"{page}/{TOTAL_SLIDES}"
        footer_count = 0
        media_shapes = []
        for shape in slide.shapes:
            if shape.left < 0 or shape.top < 0 or shape.left + shape.width > prs.slide_width or shape.top + shape.height > prs.slide_height:
                bounds_warnings.append(f"slide {page}: out-of-bounds shape {shape.name}")
            if getattr(shape, "has_text_frame", False):
                footer_count += sum(shape.text.count(expected_footer) for _ in [1])
            if shape.shape_type == MSO_SHAPE_TYPE.MEDIA:
                media_shapes.append(shape)
        assert footer_count == 1, f"slide {page}: expected one {expected_footer} footer, found {footer_count}"
        page_footers.append(expected_footer)
        if page in STATIC_PAGES:
            assert not media_shapes, f"slide {page}: unexpected media shape"
            continue
        assert len(media_shapes) == 1, f"slide {page}: expected one media shape, found {len(media_shapes)}"
        movie = media_shapes[0]
        blip = movie._element.find(".//" + qn("a:blip"))
        video = movie._element.find(".//" + qn("a:videoFile"))
        assert blip is not None and blip.get(qn("r:embed")), f"slide {page}: missing poster relationship"
        assert video is not None and video.get(qn("r:link")), f"slide {page}: missing video relationship"
        poster_part = slide.part.related_part(blip.get(qn("r:embed")))
        video_part = slide.part.related_part(video.get(qn("r:link")))
        assert poster_part.content_type.startswith("image/"), f"slide {page}: poster is not an image"
        assert video_part.content_type == "video/mp4", f"slide {page}: unexpected video type {video_part.content_type}"
        assert len(video_part.blob) > 1000, f"slide {page}: embedded video is empty"
        video_pages.append(page)
    assert len(video_pages) == TOTAL_SLIDES - len(STATIC_PAGES), f"Expected {TOTAL_SLIDES - len(STATIC_PAGES)} video slides, found {len(video_pages)}"
    return {
        "pptx": str(PPTX_PATH),
        "bytes": PPTX_PATH.stat().st_size,
        "slides": len(prs.slides),
        "video_slides": video_pages,
        "static_slides": sorted(STATIC_PAGES),
        "footers": page_footers,
        "media_and_posters_valid": True,
        "shape_bounds_warnings": bounds_warnings,
    }


def export_with_powerpoint() -> None:
    QA_DIR.mkdir(parents=True, exist_ok=True)
    for old in QA_DIR.glob("slide_*.png"):
        old.unlink()
    ps1 = QA_DIR / "export_slides.ps1"
    pptx_literal = str(PPTX_PATH.resolve()).replace("'", "''")
    qa_literal = str(QA_DIR.resolve()).replace("'", "''")
    ps1.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        f"$pptx = '{pptx_literal}'\n"
        f"$outDir = '{qa_literal}'\n"
        "$app = $null\n$deck = $null\n"
        "try {\n"
        "  $app = New-Object -ComObject PowerPoint.Application\n"
        "  $deck = $app.Presentations.Open($pptx, -1, 0, 0)\n"
        f"  if ($deck.Slides.Count -ne {TOTAL_SLIDES}) {{ throw \"Expected {TOTAL_SLIDES} slides, got $($deck.Slides.Count)\" }}\n"
        "  foreach ($slide in $deck.Slides) {\n"
        "    $name = Join-Path $outDir ('slide_{0:D2}.png' -f $slide.SlideIndex)\n"
        "    $slide.Export($name, 'PNG', 1920, 1080)\n"
        "  }\n"
        "} finally {\n"
        "  if ($deck -ne $null) { $deck.Close() }\n"
        "  if ($app -ne $null) { $app.Quit() }\n"
        "  if ($deck -ne $null) { [void][Runtime.InteropServices.Marshal]::ReleaseComObject($deck) }\n"
        "  if ($app -ne $null) { [void][Runtime.InteropServices.Marshal]::ReleaseComObject($app) }\n"
        "  [GC]::Collect()\n  [GC]::WaitForPendingFinalizers()\n"
        "}\n",
        encoding="utf-8-sig",
    )
    subprocess.run(
        ["powershell.exe", "-NoProfile", "-STA", "-ExecutionPolicy", "Bypass", "-File", str(ps1)],
        check=True,
    )
    exported = sorted(QA_DIR.glob("slide_*.png"))
    assert len(exported) == TOTAL_SLIDES, f"PowerPoint exported {len(exported)} slide PNGs instead of {TOTAL_SLIDES}"


def extract_embedded_video_end_frames() -> None:
    """Replace video-slide posters with end frames extracted from the actual PPTX media."""
    prs = Presentation(PPTX_PATH)
    ffmpeg = REPORT_DIR / "cache" / "bin" / "ffmpeg.exe"
    temp_video = QA_DIR / "_current_embedded_video.mp4"
    font_path = Path("C:/Windows/Fonts/NotoSansSC-VF.ttf")
    footer_font = ImageFont.truetype(str(font_path), 21) if font_path.exists() else ImageFont.load_default()
    try:
        for page, slide in enumerate(prs.slides, start=1):
            if page in STATIC_PAGES:
                continue
            movie = next(shape for shape in slide.shapes if shape.shape_type == MSO_SHAPE_TYPE.MEDIA)
            video = movie._element.find(".//" + qn("a:videoFile"))
            video_part = slide.part.related_part(video.get(qn("r:link")))
            temp_video.write_bytes(video_part.blob)
            output = QA_DIR / f"slide_{page:02d}.png"
            subprocess.run(
                [str(ffmpeg), "-y", "-sseof", "-0.08", "-i", str(temp_video), "-frames:v", "1", str(output)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            with Image.open(output) as source:
                frame = source.convert("RGB")
            draw = ImageDraw.Draw(frame)
            footer = f"{page}/{TOTAL_SLIDES}"
            box = draw.textbbox((0, 0), footer, font=footer_font)
            draw.text((1890 - (box[2] - box[0]), 1012), footer, font=footer_font, fill=(100, 116, 139))
            frame.save(output)
    finally:
        temp_video.unlink(missing_ok=True)


def make_contact_sheet() -> Path:
    font_path = Path("C:/Windows/Fonts/NotoSansSC-VF.ttf")
    font = ImageFont.truetype(str(font_path), 22) if font_path.exists() else ImageFont.load_default()
    columns, thumb_w, thumb_h, label_h = 4, 480, 270, 30
    rows = (TOTAL_SLIDES + columns - 1) // columns
    sheet = Image.new("RGB", (columns * thumb_w, rows * (thumb_h + label_h)), (15, 17, 21))
    draw = ImageDraw.Draw(sheet)
    for page in range(1, TOTAL_SLIDES + 1):
        with Image.open(QA_DIR / f"slide_{page:02d}.png") as source:
            frame = source.convert("RGB").resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        index = page - 1
        x = (index % columns) * thumb_w
        y = (index // columns) * (thumb_h + label_h)
        sheet.paste(frame, (x, y + label_h))
        draw.text((x + 10, y + 2), f"Slide {page:02d}  ·  {page}/{TOTAL_SLIDES}", font=font, fill=(220, 227, 238))
    output = QA_DIR / "contact_sheet.png"
    sheet.save(output)
    return output


def main() -> None:
    report = validate_deck()
    export_with_powerpoint()
    extract_embedded_video_end_frames()
    report["contact_sheet"] = str(make_contact_sheet())
    report["exported_slides"] = TOTAL_SLIDES
    report["video_end_frames"] = TOTAL_SLIDES - len(STATIC_PAGES)
    (QA_DIR / "validation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
