"""Put the verified 21–2 replay on English slide 24 with translated labels.

The overlay shows the challenger's 17 straight points (source t=4.0s..23.4s,
played at 1.5x real speed) instead of the closing rallies.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from compose_p24_real_demo import (
    DEMO_END_S, DEMO_MP4, DEMO_SPEED, DEMO_START_S, FFMPEG, OVERLAY_DELAY_S, OV_H,
    OV_W, OV_X, OV_Y, REPORT_DIR, TOTAL_DUR_S,
)

CACHE_DIR = REPORT_DIR / "cache_en"
OUT_MP4 = REPORT_DIR / "renders_en" / "p24_challenger_21_2_en_1080p30.mp4"
FONT_DIR = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
BG = (15, 19, 32, 255)
INK = "#ecf0f7"
MUTED = "#aab5c9"
ORANGE = "#ffb064"
GREEN = "#94db76"


def write_labels(path: Path) -> None:
    image = Image.new("RGBA", (1280, 960))
    draw = ImageDraw.Draw(image)

    def label(position, text, size, color, *, bold=False, anchor=None):
        font = ImageFont.truetype(str(FONT_DIR / ("segoeuib.ttf" if bold else "segoeui.ttf")), size)
        draw.text(position, text, font=font, fill=color, anchor=anchor)

    # Cover the editorial labels only. The court and live scores stay visible.
    draw.rectangle((36, 140, 300, 218), fill=BG)
    label((44, 145), "Held-out evaluation", 23, MUTED)
    label((44, 181), "Opening 70304", 19, MUTED)

    for x, side, name, detail, color in (
        (58, "LEFT", "Challenger", "Pixel policy · seed 29102", ORANGE),
        (1018, "RIGHT", "Frozen Target", "DQN · 5M decisions", GREEN),
    ):
        draw.rectangle((x - 4, 299, x + 246, 409), fill=BG)
        label((x, 302), side, 17, color)
        label((x, 329), name, 32, INK, bold=True)
        label((x, 382), detail, 17, MUTED)

    draw.rectangle((380, 912, 900, 958), fill=BG)
    label((640, 924), "1.5× playback · excerpt from the 21:2 win", 18, MUTED, anchor="ma")
    image.save(path)


def main() -> None:
    scene = json.loads((CACHE_DIR / "slides" / "ChallengerStoryBridge.json").read_text(encoding="utf-8"))
    entrance = CACHE_DIR / scene["slides"][2]["file"]

    qa_dir = CACHE_DIR / "qa_p24_en"
    qa_dir.mkdir(parents=True, exist_ok=True)
    labels = qa_dir / "playing_labels.png"
    write_labels(labels)

    filters = (
        f"[0:v]fps=30,tpad=stop_mode=clone:stop_duration={TOTAL_DUR_S}[bg];"
        "[1:v][2:v]overlay[playing];"
        f"[playing]trim=start={DEMO_START_S}:end={DEMO_END_S},"
        f"setpts=(PTS-STARTPTS)/{DEMO_SPEED},fps=30,"
        f"scale={OV_W}:{OV_H}:flags=lanczos,format=rgba,"
        "fade=t=in:st=0:d=0.35:alpha=1,tpad=stop_mode=clone:stop_duration=2,"
        f"setpts=PTS+{OVERLAY_DELAY_S}/TB[demo];"
        f"[bg][demo]overlay={OV_X}:{OV_Y}:eof_action=pass,"
        f"trim=duration={TOTAL_DUR_S},format=yuv420p[out]"
    )
    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    temp = OUT_MP4.with_suffix(".tmp.mp4")
    subprocess.run(
        [str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y", "-i", str(entrance),
         "-i", str(DEMO_MP4), "-i", str(labels),
         "-filter_complex", filters, "-map", "[out]", "-c:v", "libx264", "-preset", "medium",
         "-crf", "17", "-movflags", "+faststart", str(temp)],
        check=True,
    )
    temp.replace(OUT_MP4)
    for tag, time in (("early", "7.0"), ("mid", "16.0"), ("late", "26.0")):
        subprocess.run(
            [str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y", "-ss", time,
             "-i", str(OUT_MP4), "-frames:v", "1", str(qa_dir / f"p24_{tag}.png")],
            check=True,
        )
    print(f"Composed {OUT_MP4} ({OUT_MP4.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
