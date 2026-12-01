"""Record a complete, fingerprint-verified formal Pong win."""

import argparse
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from miae01_dqn.pong_arena import PongArena, load_pong_policy
from miae01_dqn.pong_challenger import _derive_seed, stack_sha256
from miae01_dqn.pong_failure_search import sha256_file
from tools.pong_imitation_native import load_imitation_policy


WIDTH, HEIGHT, FPS = 1280, 960, 60
GAME_X, GAME_Y = 320, 60
GAME_W, GAME_H = 640, 840
INK = "#ecf0f7"
MUTED = "#aab5c9"
ORANGE = "#ffb064"
GREEN = "#94db76"


def load(path):
    return json.loads(path.read_text())


def layout(right, left, mode, font_paths):
    def font(size, bold=False):
        return ImageFont.truetype(str(font_paths[bold]), size)

    canvas = Image.new("RGB", (WIDTH, HEIGHT), "#101522")
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((GAME_X - 2, GAME_Y - 2, GAME_X + GAME_W + 1, GAME_Y + GAME_H + 1), outline="#536078", width=2)
    draw.text((42, 82), "Pong", font=font(46, True), fill=INK)
    draw.text((44, 146), "正式留出评测", font=font(23), fill=MUTED)
    draw.text((44, 182), "开局 70304", font=font(19), fill=MUTED)

    for x, color, side, name, details, score in (
        (42, ORANGE, "左侧", "挑战者", "像素策略 · seed 29102", left),
        (1002, GREEN, "右侧", "冻结目标", "DQN · 500 万决策", right),
    ):
        draw.rectangle((x, 303, x + 4, 402), fill=color)
        draw.text((x + 16, 302), side, font=font(17), fill=color)
        draw.text((x + 16, 331), name, font=font(33, True), fill=INK)
        draw.text((x + 16, 383), details, font=font(17), fill=MUTED)
        draw.text((x + 12, 414), str(score), font=font(88, True), fill=color)

    if mode == "finished":
        draw.text((44, 620), "挑战者获胜", font=font(32, True), fill=ORANGE)
        draw.text((44, 668), "自然完赛 · 最终比分", font=font(18), fill=MUTED)
    draw.text((WIDTH // 2, 924), {
        "fast": "完整对局 · 2× 播放",
        "match_point": "赛点 · 原速播放",
        "finished": "对局结束 · 已核验最终比分",
    }[mode], anchor="ma", font=font(18), fill=MUTED)
    return np.array(canvas)


class Recorder:
    def __init__(self, pipe, font_paths):
        self.pipe = pipe
        self.font_paths = font_paths
        self.panel_key = None
        self.panel = None
        self.frames = 0

    def paint(self, rgb, right, left, mode, repeats=1):
        key = right, left, mode
        if key != self.panel_key:
            self.panel = layout(*key, self.font_paths)
            self.panel_key = key
        image = self.panel.copy()
        image[GAME_Y:GAME_Y + GAME_H, GAME_X:GAME_X + GAME_W] = cv2.resize(
            rgb, (GAME_W, GAME_H), interpolation=cv2.INTER_NEAREST
        )
        frame = image.tobytes()
        for _ in range(repeats):
            self.pipe.write(frame)
        self.frames += repeats


def replay(args, recorder):
    freeze = load(args.evidence / "formal-freeze.json")
    condition = load(args.evidence / "formal-seed-29102.json")
    accepted = load(args.evidence / "formal-gate.json")
    record = next(game for game in condition["games"] if game["case_id"] == "formal-70304")
    if sha256_file(args.evidence / "formal-seed-29102.json") != accepted["training_seeds"]["29102"]["evaluation_sha256"]:
        raise ValueError("formal evaluation file digest differs")
    if not accepted["passed"] or not record["won"] or record["serve_penalties"]:
        raise ValueError("expected a clean win in the verified formal cohort")
    model = freeze["students"]["29102"]
    if condition["agent_sha256"] != model["sha256"] or condition["target_sha256"] != freeze["target_sha256"]:
        raise ValueError("formal policy digests differ")
    target = load_pong_policy(args.target, condition["target_sha256"], epsilon=condition["target_epsilon"],
                              seed=_derive_seed(record["seed"], "target"))
    student = load_imitation_policy(args.student, model["sha256"], architecture=condition["agent_architecture"],
                                    seed=_derive_seed(record["seed"], "challenger"))
    with PongArena(max_frames=condition["max_frames"]) as arena:
        observation = arena.reset(record["seed"], record["prefix"])
        if stack_sha256(observation) != record["start_obs_sha256"]:
            raise ValueError("opening did not replay exactly")

        recorder.paint(arena.rgb, 0, 0, "fast", repeats=45)
        original_step = arena._env.step
        captured_frames = 0

        def capture(actions):
            nonlocal captured_frames
            result = original_step(actions)
            captured_frames += 1
            right, left = arena.score
            match_point = left >= 20
            if match_point or captured_frames % 2 == 0:
                recorder.paint(result[0]["first_0"], right, left, "match_point" if match_point else "fast")
            return result

        arena._env.step = capture
        decisions = 0
        while True:
            observation, _, _, terminated, truncated, info = arena.step(target(observation), student(observation))
            decisions += 1
            if terminated or truncated:
                break
        right, left = arena.score
        actual = (right, left, arena.frames, decisions, terminated, truncated)
        expected = (record["target_score"], record["challenger_score"], record["frames"], record["decisions"],
                    record["terminated"], record["truncated"])
        if actual != expected:
            raise ValueError(f"recorded game differs from formal game: {actual} != {expected}")
        final_image = arena.rgb.copy()
        displayed_score = arena.read_scoreboard()
        if displayed_score != (right, left):
            if displayed_score != (right, left - 1):
                raise ValueError(f"unexpected final native scoreboard {displayed_score}")
            # ALE ends on the point's scoring tick. The native numerals lag
            # by one tick, so omit them only from the editorial final hold.
            final_image[:24] = (16, 21, 34)
        recorder.paint(final_image, right, left, "finished", repeats=3 * FPS)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--ffmpeg", type=Path, required=True)
    parser.add_argument("--font-regular", type=Path, required=True)
    parser.add_argument("--font-bold", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    temp = args.out.with_name(f".{args.out.stem}.encode.mp4")
    cmd = [str(args.ffmpeg), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
           "-pixel_format", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS), "-i", "-",
           "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(temp)]
    try:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
            recorder = Recorder(process.stdin, (args.font_regular, args.font_bold))
            record = replay(args, recorder)
            process.stdin.close()
            if process.wait():
                raise RuntimeError("video encoder failed")
        subprocess.run([str(args.ffmpeg), "-v", "error", "-i", str(temp), "-f", "null", "-"], check=True)
        temp.replace(args.out)
    finally:
        temp.unlink(missing_ok=True)
    print(json.dumps({"file": str(args.out), "case_id": record["case_id"], "score": record["score"],
                      "video_frames": recorder.frames, "video_seconds": recorder.frames / FPS,
                      "sha256": sha256_file(args.out)}), flush=True)


if __name__ == "__main__":
    main()
