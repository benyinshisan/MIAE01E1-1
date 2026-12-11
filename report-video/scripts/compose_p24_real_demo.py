"""Composite the real 21:2 gameplay excerpt into P24 (ChallengerStoryBridge slide 3).

Takes the rendered Manim entrance clip of ChallengerStoryBridge slide index 2
(``s23_challenger_story.py`` CLICK 3), holds its settled frame, and overlays the
challenger's 17 straight points (t=4.0s..23.4s of
``docs/evidence/pong-imitation/demo/pong-challenger-win-21-2.mp4``) pixel-accurately
inside the coral 4:3 viewport on the right. That source window is the stretch in
which the left (challenger) paddle camps at the top edge and re-scores every
rally, so it is played at 1.5x real speed (0.75x of the 2x recording) to fill the
viewport window without leaving the run.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
REPORT_DIR = REPO / "report-video"
CACHE_DIR = REPORT_DIR / "cache_zh"
RENDERS_DIR = REPORT_DIR / "renders_zh"
FFMPEG = REPORT_DIR / "cache" / "bin" / ("ffmpeg.exe" if sys.platform == "win32" else "ffmpeg")
DEMO_MP4 = REPO / "docs" / "evidence" / "pong-imitation" / "demo" / "pong-challenger-win-21-2.mp4"
OUT_MP4 = RENDERS_DIR / "p24_challenger_21_2_zh_1080p30.mp4"

# Exact pixel box of m_box (mc=[3.20, 0.20], size=768x576 px) with 2px inset inside coral border
OV_X, OV_Y, OV_W, OV_H = 1010, 227, 764, 572
DEMO_START_S = 4.0
DEMO_END_S = 23.4
DEMO_SPEED = 0.75
OVERLAY_DELAY_S = 2.45
TOTAL_DUR_S = 28.40
FOOTER_TEXT = "1.5× 播放 · 21:2 大胜节选"
FONT_DIR = Path("C:/Windows/Fonts")


def _footer_patch(path: Path) -> None:
    """Cover the baked-in '完整对局 · 2× 播放' line with the excerpt speed."""
    image = Image.new("RGBA", (1280, 960), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rectangle((380, 910, 900, 958), fill=(16, 21, 34, 255))
    font = ImageFont.truetype(str(FONT_DIR / "msyh.ttc"), 18)
    draw.text((640, 924), FOOTER_TEXT, font=font, fill="#aab5c9", anchor="ma")
    image.save(path)


def main() -> int:
    cfg = json.loads((CACHE_DIR / "slides" / "ChallengerStoryBridge.json").read_text(encoding="utf-8"))
    slide3_mp4 = CACHE_DIR / cfg["slides"][2]["file"]
    if not slide3_mp4.exists():
        raise FileNotFoundError(slide3_mp4)
    if not DEMO_MP4.exists():
        raise FileNotFoundError(DEMO_MP4)

    qa_dir = CACHE_DIR / "qa_p24_demo"
    qa_dir.mkdir(parents=True, exist_ok=True)
    footer = qa_dir / "footer_zh.png"
    _footer_patch(footer)

    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    fc = (
        f"[0:v]fps=30,tpad=stop_mode=clone:stop_duration={TOTAL_DUR_S}[bg];"
        f"[1:v][2:v]overlay[playing];"
        f"[playing]trim=start={DEMO_START_S}:end={DEMO_END_S},"
        f"setpts=(PTS-STARTPTS)/{DEMO_SPEED},fps=30,"
        f"scale={OV_W}:{OV_H}:flags=lanczos,format=rgba,"
        f"fade=t=in:st=0:d=0.35:alpha=1,tpad=stop_mode=clone:stop_duration=2.0,"
        f"setpts=PTS+({OVERLAY_DELAY_S})/TB[demo];"
        f"[bg][demo]overlay=x={OV_X}:y={OV_Y}:eof_action=pass,"
        f"trim=duration={TOTAL_DUR_S},setpts=PTS-STARTPTS,format=yuv420p[out]"
    )
    cmd = [
        str(FFMPEG), "-y",
        "-i", str(slide3_mp4),
        "-i", str(DEMO_MP4),
        "-i", str(footer),
        "-filter_complex", fc,
        "-map", "[out]",
        "-c:v", "libx264", "-preset", "medium", "-crf", "17",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(OUT_MP4),
    ]
    subprocess.run(cmd, check=True)
    for tag, ts in [("early", "7.0"), ("mid", "16.0"), ("late", "26.0")]:
        subprocess.run(
            [str(FFMPEG), "-y", "-ss", ts, "-i", str(OUT_MP4), "-frames:v", "1", str(qa_dir / f"p24_{tag}.png")],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    print(f"Composed {OUT_MP4} ({OUT_MP4.stat().st_size / (1024*1024):.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
