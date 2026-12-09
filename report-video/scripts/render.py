"""Helper CLI to render Manim scenes & Manim-Slides decks cleanly into report-video/renders/."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg


QUALITY_MAP = {
    "l": ("-ql", "480p15", 854, 480),
    "m": ("-qm", "720p30", 1280, 720),
    "h": ("-qh", "1080p60", 1920, 1080),
    "k": ("-qk", "2160p60", 3840, 2160),
}


def ensure_ffmpeg_on_path(env: dict[str, str]) -> Path:
    if os.name != "nt":
        sys_ffmpeg = shutil.which("ffmpeg")
        if sys_ffmpeg:
            return Path(sys_ffmpeg)
    ffmpeg_src = Path(imageio_ffmpeg.get_ffmpeg_exe())
    shim_dir = Path(__file__).resolve().parent.parent / "cache" / "bin"
    shim_dir.mkdir(parents=True, exist_ok=True)
    shim_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    ffmpeg_shim = shim_dir / shim_name
    if not ffmpeg_shim.exists():
        shutil.copy2(ffmpeg_src, ffmpeg_shim)
        if os.name != "nt":
            ffmpeg_shim.chmod(0o755)
    env["PATH"] = str(shim_dir) + os.pathsep + env.get("PATH", "")
    return ffmpeg_shim


def resolve_manim_slides_exe() -> str:
    exe_name = "manim-slides.exe" if os.name == "nt" else "manim-slides"
    candidate = Path(sys.executable).parent / exe_name
    if candidate.exists():
        return str(candidate)
    found = shutil.which("manim-slides")
    if found:
        return found
    return exe_name


def extract_preview_frames(ffmpeg_exe: Path, video_path: Path, out_dir: Path, timestamps: list[float]) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for idx, ts in enumerate(timestamps, start=1):
        img_path = out_dir / f"frame_{idx:02d}_{ts:05.1f}s.png"
        cmd = [
            str(ffmpeg_exe),
            "-y",
            "-ss",
            f"{ts:.2f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            str(img_path),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if img_path.exists():
            saved.append(img_path)
    return saved


def main() -> int:
    parser = argparse.ArgumentParser(description="Render Manim scenes or Manim-Slides decks into report-video/renders/")
    parser.add_argument("scene_file", help="Path to scene python file (e.g. report-video/scenes/s01_rl_basics.py)")
    parser.add_argument("scene_name", help="Scene class name (e.g. RLBasicsPong)")
    parser.add_argument("-q", "--quality", choices=["l", "m", "h", "k"], default="h", help="Render quality")
    parser.add_argument(
        "--slides",
        action="store_true",
        help="Render via manim-slides and export interactive PPTX (and HTML if --html is passed)",
    )
    parser.add_argument(
        "--html",
        action="store_true",
        help="Also export self-contained RevealJS HTML deck (requires --slides)",
    )
    parser.add_argument(
        "--frames",
        type=str,
        default="",
        help="Comma-separated timestamps in seconds to extract preview PNGs",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent.parent
    rv_root = repo_root / "report-video"
    scene_file = Path(args.scene_file).resolve()
    cache_dir = rv_root / "cache"
    media_dir = cache_dir / "media"
    slides_cache = cache_dir / "slides"
    renders_dir = rv_root / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(rv_root / "scenes") + os.pathsep + env.get("PYTHONPATH", "")
    ffmpeg_exe = ensure_ffmpeg_on_path(env)

    q_flag, q_folder, width, height = QUALITY_MAP[args.quality]
    manim_slides_exe = resolve_manim_slides_exe()

    # Both standard Scene and manim-slides Slide render cleanly via `python -m manim render`
    # (Slide automatically writes slide metadata into <cwd>/slides/ during render).
    cmd = [
        sys.executable,
        "-m",
        "manim",
        "render",
        q_flag,
        "--media_dir",
        str(media_dir),
        str(scene_file),
        args.scene_name,
    ]
    print("Running:", " ".join(cmd))
    res = subprocess.run(cmd, env=env, cwd=str(cache_dir))

    if res.returncode != 0:
        return res.returncode

    expected_mp4 = media_dir / "videos" / scene_file.stem / q_folder / f"{args.scene_name}.mp4"
    if expected_mp4.exists():
        final_mp4 = renders_dir / f"{scene_file.stem}_{q_folder}.mp4"
        shutil.copy2(expected_mp4, final_mp4)
        print(f"Full MP4 copied to: {final_mp4}")

        if args.frames.strip():
            timestamps = [float(t.strip()) for t in args.frames.split(",") if t.strip()]
            preview_dir = renders_dir / "previews" / f"{scene_file.stem}_{q_folder}"
            saved = extract_preview_frames(ffmpeg_exe, final_mp4, preview_dir, timestamps)
            print(f"Extracted {len(saved)} preview frames in: {preview_dir}")
            for p in saved:
                print("  -", p)

    if args.slides:
        slides_out = renders_dir / "slides"
        slides_out.mkdir(parents=True, exist_ok=True)

        # 1. Export editable PPTX (auto-plays each beat and freezes on last frame)
        pptx_out = slides_out / f"{scene_file.stem}_{q_folder}.pptx"
        pptx_cmd = [
            manim_slides_exe,
            "convert",
            "--folder",
            str(slides_cache),
            "--to",
            "pptx",
            f"-cwidth={width}",
            f"-cheight={height}",
            "-cauto_play_media=true",
            args.scene_name,
            str(pptx_out),
        ]
        print("Exporting PPTX:", " ".join(pptx_cmd))
        res_pptx = subprocess.run(pptx_cmd, env=env, cwd=str(cache_dir))
        if res_pptx.returncode != 0:
            # Windows locks .pptx if open in PowerPoint; fallback to a sibling filename
            pptx_fallback = slides_out / f"{scene_file.stem}_{q_folder}_latest.pptx"
            print(f"Primary PPTX locked/failed; exporting fallback: {pptx_fallback}")
            pptx_cmd[-1] = str(pptx_fallback)
            res_pptx = subprocess.run(pptx_cmd, env=env, cwd=str(cache_dir))
            if res_pptx.returncode != 0:
                return res_pptx.returncode
            print(f"PPTX slide deck ready at: {pptx_fallback}")
        else:
            print(f"PPTX slide deck ready at: {pptx_out}")

        # 2. Optionally export standalone RevealJS HTML deck (supports seamless looping slides!)
        if args.html:
            html_out = slides_out / f"{scene_file.stem}_{q_folder}.html"
            html_cmd = [
                manim_slides_exe,
                "convert",
                "--folder",
                str(slides_cache),
                "--to",
                "html",
                "--one-file",
                "-cslide_number=true",
                "-ccontrols=true",
                args.scene_name,
                str(html_out),
            ]
            print("Exporting HTML:", " ".join(html_cmd))
            res_html = subprocess.run(html_cmd, env=env, cwd=str(cache_dir))
            if res_html.returncode != 0:
                return res_html.returncode
            print(f"Standalone HTML deck ready at: {html_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
