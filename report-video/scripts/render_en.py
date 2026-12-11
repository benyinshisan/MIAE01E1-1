"""Render the English Living Pong scenes locally at 1920x1080.

The default 30 fps matches the filenames consumed by build_story_deck.py and
keeps the code-flow renders practical on a CPU-only Windows workstation.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPORT_DIR = Path(__file__).resolve().parent.parent
SCENES_DIR = REPORT_DIR / "scenes"
CACHE_DIR = REPORT_DIR / "cache_en"
RENDERS_DIR = REPORT_DIR / "renders_en"
FFMPEG_BIN = REPORT_DIR / "cache" / "bin"

SLIDE_SCENES = {
    "s01": ("s01_rl_basics.py", "RLBasicsPong"),
    "s02": ("s02_dqn_mechanism.py", "DQNMechanism"),
    "s18": ("s18_act3_living_pong_anomaly.py", "Act3LivingPongAnomaly"),
    "s20": ("s20_act4_living_pong_indago.py", "Act4LivingPongIndago"),
    "s23": ("s23_challenger_story.py", "ChallengerStoryBridge"),
}
VIDEO_SCENES = {
    "s14": ("s14_3b1b_master_flow.py", "ThreeB1BMasterFlow"),
    "s16": ("s16_3b1b_replay_buffer_flow.py", "ThreeB1BReplayBufferFlow"),
    "s15": ("s15_3b1b_q_update_flow.py", "ThreeB1BQUpdateFlow"),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", help="Comma-separated scene keys (default: all required scenes)")
    parser.add_argument("--fps", type=int, default=30, choices=(30, 60))
    parser.add_argument("--skip-existing", action="store_true", help="Reuse completed scene outputs")
    args = parser.parse_args()

    selected = set(args.only.split(",")) if args.only else set(SLIDE_SCENES) | set(VIDEO_SCENES)
    unknown = selected - set(SLIDE_SCENES) - set(VIDEO_SCENES)
    if unknown:
        parser.error(f"Unknown scene keys: {', '.join(sorted(unknown))}")

    env = os.environ.copy()
    env["PATH"] = str(FFMPEG_BIN) + os.pathsep + env.get("PATH", "")
    env["PYTHONPATH"] = str(SCENES_DIR) + os.pathsep + env.get("PYTHONPATH", "")
    media_dir = CACHE_DIR / "media"
    slides_dir = CACHE_DIR / "slides"
    logs_dir = CACHE_DIR / "render_logs"
    for directory in (media_dir, slides_dir, logs_dir, RENDERS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    failures: list[str] = []
    jobs = [(key, spec, True) for key, spec in SLIDE_SCENES.items()]
    jobs += [(key, spec, False) for key, spec in VIDEO_SCENES.items()]
    for key, (filename, scene_name), is_slide in jobs:
        if key not in selected:
            continue
        scene_file = SCENES_DIR / filename
        expected_mp4 = media_dir / "videos" / scene_file.stem / f"1080p{args.fps}" / f"{scene_name}.mp4"
        final_mp4 = RENDERS_DIR / f"{scene_file.stem}_1080p{args.fps}.mp4"
        expected_json = slides_dir / f"{scene_name}.json"
        if args.skip_existing and ((is_slide and expected_json.exists()) or (not is_slide and final_mp4.exists())):
            print(f"Skipping {key}: existing output found", flush=True)
            continue

        print(f"\n=== Rendering {key}: {scene_name} at 1920x1080/{args.fps} fps ===", flush=True)
        cmd = [
            sys.executable, "-m", "manim", "render",
            "-r", "1920,1080", "--fps", str(args.fps),
            "--media_dir", str(media_dir), str(scene_file), scene_name,
        ]
        with (logs_dir / f"{key}_{scene_name}.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(cmd, env=env, cwd=CACHE_DIR, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode != 0:
            failures.append(f"{key} ({scene_name}): exit {result.returncode}; see {logs_dir / f'{key}_{scene_name}.log'}")
            print(f"FAILED: {failures[-1]}", flush=True)
            continue
        if is_slide:
            if not expected_json.exists():
                failures.append(f"{key} ({scene_name}): missing {expected_json}")
                continue
            print(f"Slide metadata: {expected_json}", flush=True)
        else:
            if not expected_mp4.exists():
                failures.append(f"{key} ({scene_name}): missing {expected_mp4}")
                continue
            shutil.copy2(expected_mp4, final_mp4)
            print(f"Video: {final_mp4}", flush=True)

    if failures:
        print("\nRender failures:\n" + "\n".join(failures), flush=True)
        return 1
    print("\nAll selected English scenes rendered successfully.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
