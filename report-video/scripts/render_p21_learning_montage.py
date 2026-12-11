"""Render P21 single-slide 4x4 real ALE Pong learning montage + synced real curve (1080p60).

Replaces old P21-P24 (4 synthetic Manim slides) with one authentic 3Blue1Brown-style
animated slide showing:
  - Left: 16 curated real ALE Pong skill examples, 6x real-time, from early snapshots
    and archived weights across seeds with calibrated middle-example epsilon.
    D01-D16 are example IDs, not consecutive training checkpoints.
  - Right: Real 3-seed evaluation curve (+/- 1 std band) + Seed 2 companion trace loaded
    directly from ``runs/pong-budget-5m-seed{1,2,3}/evaluations.json``; independent
    of the illustrative tile ordering, with no fabricated zero-step measurement.

Usage (production with 16 recorded clips):
  .venv-train/Scripts/python.exe report-video/scripts/render_p21_learning_montage.py \
      --clips-dir report-video/cache/montage_clips \
      --out report-video/renders_zh/p21_learning_montage_zh_1080p60.mp4

Usage (dry-run aesthetic preview using available clips):
  .venv-train/Scripts/python.exe report-video/scripts/render_p21_learning_montage.py \
      --clips-dir report-video/cache/montage_test --allow-preview-fill \
      --out report-video/cache/p21_preview_1080p60.mp4
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

REPO = Path(__file__).resolve().parents[2]
REPORT_DIR = REPO / "report-video"
FFMPEG = REPORT_DIR / "cache" / "bin" / ("ffmpeg.exe" if sys.platform == "win32" else "ffmpeg")

W, H = 1920, 1080
FPS = 60

# Borderless 3b1b Blackboard Palette (exact match to build_story_deck_zh.py)
BG_HEX = (15, 17, 21)          # #0F1115
PANEL_BG = (19, 23, 32)        # #131720
BORDER_DIM = (38, 43, 54)      # #262B36
AXIS_COL = (62, 71, 89)        # #3E4759
GRID_COL = (29, 34, 44)        # #1D222C
C_TEXT = (241, 245, 249)       # #F1F5F9
C_SOFT = (220, 227, 238)       # #DCE3EE
C_MUTED = (148, 163, 184)      # #94A3B8
C_FOOT = (100, 116, 139)       # #64748B
C_CYAN = (88, 196, 221)        # #58C4DD
C_GOLD = (229, 181, 103)       # #E5B567
C_GREEN = (131, 193, 103)      # #83C167
C_CORAL = (224, 108, 117)      # #E06C75

FONT_SERIF_PATH = Path("C:/Windows/Fonts/NotoSerifSC-VF.ttf")
FONT_SANS_PATH = Path("C:/Windows/Fonts/NotoSansSC-VF.ttf")
FONT_MONO_PATH = Path("C:/Windows/Fonts/CascadiaMono.ttf")
FONT_MONO_FALLBACK = Path("C:/Windows/Fonts/consolab.ttf")

# 16 evenly spaced steps in [0, 5.0M]
TOTAL_STEPS = 5_000_000
N_TILES = 16
GRID_STEPS = [round(k * TOTAL_STEPS / (N_TILES - 1)) for k in range(N_TILES)]
GRID_STEPS_M = [s / 1e6 for s in GRID_STEPS]

# Left 4x4 grid geometry
GX0, GY0 = 56, 206
TILE_W, TILE_H = 230, 174
GAP_X, GAP_Y = 14, 14

# Right chart geometry
PX0, PX1 = 1146, 1848
PY0, PY1 = 344, 838

# Timeline choreography (seconds)
# Start at t=0 with header/blueprint/axes crisp so slide poster frame is never blank.
INTRO_HOLD = 0.45
ROW_DURS = [0.95, 1.08, 1.18, 1.32]  # crescendo pacing across the 4 rows
TILE_STARTS: list[float] = []
_acc = INTRO_HOLD
for _k in range(N_TILES):
    TILE_STARTS.append(_acc)
    _acc += ROW_DURS[_k // 4]
REVEAL_END = _acc
FINALE_HOLD = 4.60
TOTAL_DUR = REVEAL_END + FINALE_HOLD
POP_DUR = 0.36


def load_font(path: Path, size: int, weight: int | None = None) -> ImageFont.FreeTypeFont:
    p = path if path.exists() else FONT_SANS_PATH
    f = ImageFont.truetype(str(p), size)
    if weight is not None:
        try:
            f.set_variation_by_axes([weight])
        except Exception:
            pass
    return f


def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if v < lo else (hi if v > hi else v)


def smoothstep(t: float) -> float:
    t = clamp(t)
    return t * t * (3.0 - 2.0 * t)


def ease_out_cubic(t: float) -> float:
    t = clamp(t)
    u = 1.0 - t
    return 1.0 - u * u * u


def lerp_rgb(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = clamp(t)
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * t)),
        int(round(c1[1] + (c2[1] - c1[1]) * t)),
        int(round(c1[2] + (c2[2] - c1[2]) * t)),
    )


def score_to_color(score: float) -> tuple[int, int, int]:
    """Semantic 3b1b color ramp: Coral (-21) -> Gold (-6..+2) -> Cyan/Green (+9.3..+21)."""
    if score <= -15.0:
        t = clamp((score + 21.0) / 6.0)
        return lerp_rgb(C_CORAL, (226, 138, 111), t)
    if score <= 0.0:
        t = clamp((score + 15.0) / 15.0)
        return lerp_rgb((226, 138, 111), C_GOLD, t)
    if score <= 9.3:
        t = clamp(score / 9.3)
        return lerp_rgb(C_GOLD, C_GREEN, t * 0.78)
    t = clamp((score - 9.3) / 9.0)
    return lerp_rgb(lerp_rgb(C_GOLD, C_GREEN, 0.78), C_GREEN, t)


def tile_stage_color(step_m: float, score_mean: float) -> tuple[int, int, int]:
    if step_m <= 1.05:
        return C_CORAL
    if step_m <= 2.40:
        return C_GOLD
    if step_m <= 3.75:
        return C_CYAN
    return C_GREEN


def stage_caption(step_m: float, score_mean: float) -> tuple[str, tuple[int, int, int]]:
    if step_m <= 1.05:
        return "阶段 1 · 初期随机探索：球拍尚未学会追踪", C_CORAL
    if step_m <= 2.40:
        return "阶段 2 · 策略萌芽：开始接住慢球但失误偏多", C_GOLD
    if step_m <= 3.75:
        return "阶段 3 · 多拍对抗：快速逼近 0 分均势线", C_CYAN
    if score_mean < 9.3:
        return "阶段 4 · 突破爬升：胜率反超并逼近人类基准", C_GREEN
    return "阶段 4 · 训练成功：3/3 种子稳定超越人类 (+9.3)", C_GREEN


def load_real_eval_curves() -> dict:
    """Load authentic 3-seed evaluation curves from runs/pong-budget-5m-seed{1,2,3}."""
    seeds = {}
    for s in (1, 2, 3):
        p = REPO / "runs" / f"pong-budget-5m-seed{s}" / "evaluations.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        # Plot measured evaluations only. The paper random baseline is a reference,
        # not a fabricated zero-step measurement of these three seeds.
        xs = [e["at_frame"] / 4e6 for e in data]
        ys = [float(e["mean"]) for e in data]
        seeds[s] = (np.array(xs, dtype=np.float64), np.array(ys, dtype=np.float64))

    xs = seeds[1][0]
    mat = np.stack([seeds[s][1] for s in (1, 2, 3)], axis=0)  # [3, 21]
    mean = mat.mean(axis=0)
    # Sample std (ddof=1) matches official P20 figure +15.36 +/- 4.61
    std = mat.std(axis=0, ddof=1)
    return {
        "xs": xs,
        "mean": mean,
        "std": std,
        "seed1": seeds[1][1],
        "seed2": seeds[2][1],
        "seed3": seeds[3][1],
    }


def step_to_px(step_m: float) -> float:
    return PX0 + (step_m / 5.0) * (PX1 - PX0)


def score_to_py(score: float) -> float:
    return PY1 - ((score + 21.0) / 42.0) * (PY1 - PY0)


def draw_dashed_line(draw: ImageDraw.ImageDraw, x0: float, y0: float, x1: float, y1: float,
                     color, width: int = 2, dash: int = 12, gap: int = 8) -> None:
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy)
    if dist < 1e-3:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(pos + dash, dist)
        draw.line(
            [(x0 + ux * pos, y0 + uy * pos), (x0 + ux * end, y0 + uy * end)],
            fill=color, width=width,
        )
        pos += dash + gap


def draw_mixed_centered_title(draw: ImageDraw.ImageDraw, y: int, segments: list[tuple[str, tuple[int, int, int]]],
                              font: ImageFont.FreeTypeFont) -> None:
    widths = [draw.textbbox((0, 0), txt, font=font)[2] for txt, _ in segments]
    total_w = sum(widths)
    x = (W - total_w) / 2.0
    for (txt, col), w in zip(segments, widths):
        draw.text((x, y), txt, font=font, fill=col)
        x += w


def build_static_backdrop(curves: dict) -> tuple[np.ndarray, dict]:
    """Pre-render crisp static background (title, subtitle, blueprint 4x4, axes, legend)."""
    SS = 2  # 2x supersampling for crisp typography and hairlines
    img = Image.new("RGB", (W * SS, H * SS), BG_HEX)
    d = ImageDraw.Draw(img)

    f_title = load_font(FONT_SERIF_PATH, 46 * SS, weight=700)
    f_sub = load_font(FONT_SANS_PATH, 22 * SS, weight=400)
    f_sec = load_font(FONT_SANS_PATH, 19 * SS, weight=600)
    f_sec_r = load_font(FONT_SANS_PATH, 17 * SS, weight=500)
    f_mono_sm = load_font(FONT_MONO_PATH if FONT_MONO_PATH.exists() else FONT_MONO_FALLBACK, 16 * SS)
    f_mono_slot = load_font(FONT_MONO_PATH if FONT_MONO_PATH.exists() else FONT_MONO_FALLBACK, 20 * SS)
    f_lbl = load_font(FONT_SANS_PATH, 16 * SS, weight=500)
    f_lbl_b = load_font(FONT_SANS_PATH, 17 * SS, weight=700)
    f_axis_t = load_font(FONT_SANS_PATH, 17 * SS, weight=500)

    # ── 1. Header ──────────────────────────────────────────────────────────
    segs = [
        ("第二幕 · 从 0 到 500 万步：见证 DQN 学会打 ", C_TEXT),
        ("Pong", C_GREEN),
    ]
    ws = [d.textbbox((0, 0), t, font=f_title)[2] for t, _ in segs]
    tx = (W * SS - sum(ws)) / 2.0
    for (t, c), w in zip(segs, ws):
        d.text((tx, 26 * SS), t, font=f_title, fill=c)
        tx += w

    # Divider line + green center accent
    d.rectangle([192 * SS, 102 * SS, 1728 * SS, 104 * SS], fill=BORDER_DIM)
    d.rectangle([820 * SS, 101 * SS, 1100 * SS, 105 * SS], fill=C_GREEN)

    sub = "左：实机技能示例（跨种子存档；中段调 ε，非连续检查点）｜右：独立的真实三种子学习曲线"
    sb = d.textbbox((0, 0), sub, font=f_sub)
    d.text(((W * SS - (sb[2] - sb[0])) / 2.0, 118 * SS), sub, font=f_sub, fill=C_MUTED)

    # ── 2. Left 4x4 Section Header & Blueprint Slots ───────────────────────
    d.text((GX0 * SS, 172 * SS), "技能示例矩阵 · D01–D16（非训练时点标签）", font=f_sec, fill=C_SOFT)
    r_note = "6× 加速 · 橙 CPU / 绿 DQN"
    rb = d.textbbox((0, 0), r_note, font=f_sec_r)
    grid_right = GX0 + 4 * TILE_W + 3 * GAP_X
    d.text((grid_right * SS - (rb[2] - rb[0]), 174 * SS), r_note, font=f_sec_r, fill=C_GREEN)

    for k in range(N_TILES):
        r, c = divmod(k, 4)
        x0 = GX0 + c * (TILE_W + GAP_X)
        y0 = GY0 + r * (TILE_H + GAP_Y)
        x1, y1 = x0 + TILE_W, y0 + TILE_H
        d.rounded_rectangle(
            [x0 * SS, y0 * SS, x1 * SS, y1 * SS],
            radius=6 * SS, fill=PANEL_BG, outline=(32, 39, 52), width=2,
        )
        # Subtle corner ticks + waiting step label
        lbl = f"D{k + 1:02d}"
        lb = d.textbbox((0, 0), lbl, font=f_mono_slot)
        d.text(
            ((x0 + x1) * SS / 2.0 - (lb[2] - lb[0]) / 2.0, (y0 + y1) * SS / 2.0 - (lb[3] - lb[1]) / 2.0 - 4 * SS),
            lbl, font=f_mono_slot, fill=(56, 66, 86),
        )

    # Stage legend strip below 4x4 grid
    leg_y = GY0 + 4 * TILE_H + 3 * GAP_Y + 14
    stage_items = [
        (C_CORAL, "0–1M 实存快照"),
        (C_GOLD, "2.5M / 5M 存档"),
        (C_CYAN, "中段 ε 经调整"),
        (C_GREEN, "示例非配对评估"),
    ]
    lx = GX0 * SS
    for col, label in stage_items:
        d.ellipse([lx, (leg_y + 5) * SS, lx + 11 * SS, (leg_y + 16) * SS], fill=col)
        d.text((lx + 18 * SS, leg_y * SS), label, font=f_lbl, fill=C_MUTED)
        lw = d.textbbox((0, 0), label, font=f_lbl)[2]
        lx += lw + 44 * SS

    # ── 3. Right Chart Axes & Reference Baselines ──────────────────────────
    # Horizontal subtle gridlines
    for yv in (21, 10, 0, -10, -21):
        py = score_to_py(yv) * SS
        if yv == 0:
            draw_dashed_line(d, PX0 * SS, py, PX1 * SS, py, (78, 90, 112), width=2, dash=14, gap=10)
        elif yv != -21:
            d.line([(PX0 * SS, py), (PX1 * SS, py)], fill=GRID_COL, width=2)
        t_str = f"{yv:+d}" if yv != 0 else "0"
        tb = d.textbbox((0, 0), t_str, font=f_mono_sm)
        d.text((PX0 * SS - (tb[2] - tb[0]) - 14 * SS, py - (tb[3] - tb[1]) / 2.0 - 2 * SS),
               t_str, font=f_mono_sm, fill=C_MUTED)

    # Random baseline (-20.7)
    py_rand = score_to_py(-20.7) * SS
    draw_dashed_line(d, PX0 * SS, py_rand, PX1 * SS, py_rand, (118, 62, 68), width=2, dash=10, gap=8)
    r_lbl = "随机 −20.7"
    rlb = d.textbbox((0, 0), r_lbl, font=f_lbl)
    d.text((PX1 * SS - (rlb[2] - rlb[0]) - 4 * SS, py_rand - (rlb[3] - rlb[1]) - 8 * SS),
           r_lbl, font=f_lbl, fill=(168, 92, 99))

    # Human baseline (+9.3) — label on LEFT open sky so right crossing area stays 100% clear
    py_hum = score_to_py(9.3) * SS
    draw_dashed_line(d, PX0 * SS, py_hum, PX1 * SS, py_hum, C_GOLD, width=3, dash=16, gap=10)
    h_lbl = "人类基准 +9.3"
    hlb = d.textbbox((0, 0), h_lbl, font=f_lbl_b)
    d.text(((PX0 + 14) * SS, py_hum - (hlb[3] - hlb[1]) - 10 * SS),
           h_lbl, font=f_lbl_b, fill=C_GOLD)

    # Main axes spines
    d.line([(PX0 * SS, PY0 * SS), (PX0 * SS, PY1 * SS)], fill=AXIS_COL, width=3)
    d.line([(PX0 * SS, PY1 * SS), (PX1 * SS, PY1 * SS)], fill=AXIS_COL, width=3)

    # X ticks
    for xm in (0.0, 1.0, 2.0, 2.5, 3.0, 4.0, 5.0):
        px = step_to_px(xm) * SS
        d.line([(px, PY1 * SS), (px, (PY1 + 7) * SS)], fill=AXIS_COL, width=2)
        lbl = f"{xm:.1f}M" if xm not in (0.0,) else "0M"
        tb = d.textbbox((0, 0), lbl, font=f_mono_sm)
        col = C_GOLD if xm == 2.5 else (C_GREEN if xm == 5.0 else C_MUTED)
        d.text((px - (tb[2] - tb[0]) / 2.0, (PY1 + 14) * SS), lbl, font=f_mono_sm, fill=col)

    x_title = "真实评估：百万决策步（约 4× 名义原始帧）"
    xtb = d.textbbox((0, 0), x_title, font=f_axis_t)
    d.text((((PX0 + PX1) * SS - (xtb[2] - xtb[0])) / 2.0, (PY1 + 46) * SS), x_title, font=f_axis_t, fill=C_FOOT)

    # Clean minimalist chart legend in top-left open sky
    lg_x, lg_y = (PX0 + 18) * SS, (PY0 + 10) * SS
    d.line([(lg_x, lg_y + 12 * SS), (lg_x + 30 * SS, lg_y + 12 * SS)], fill=C_GREEN, width=6)
    d.text((lg_x + 40 * SS, lg_y), "3 种子真实均值 ± 1σ（30 局评估）", font=f_lbl, fill=C_SOFT)
    d.line([(lg_x, lg_y + 42 * SS), (lg_x + 30 * SS, lg_y + 42 * SS)], fill=(120, 138, 162), width=2)
    d.text((lg_x + 40 * SS, lg_y + 30 * SS), "各单种子真实轨迹（Seed 1 / 2 / 3）", font=f_lbl, fill=C_MUTED)

    # Bottom subtle divider (above bridge strip)
    d.rectangle([56 * SS, 982 * SS, 1864 * SS, 984 * SS], fill=BORDER_DIM)

    # Downsample 2x -> 1x with Lanczos for ultra-clean AA
    base = np.array(img.resize((W, H), Image.Resampling.LANCZOS), dtype=np.uint8)

    # Reusable 1x fonts for dynamic overlays
    fonts = {
        "stat_lbl": load_font(FONT_SANS_PATH, 17, weight=500),
        "stat_step": load_font(FONT_MONO_PATH if FONT_MONO_PATH.exists() else FONT_MONO_FALLBACK, 44),
        "stat_unit": load_font(FONT_SANS_PATH, 20, weight=500),
        "stat_score": load_font(FONT_MONO_PATH if FONT_MONO_PATH.exists() else FONT_MONO_FALLBACK, 50),
        "stage_sub": load_font(FONT_SANS_PATH, 18, weight=600),
        "pill": load_font(FONT_MONO_PATH if FONT_MONO_PATH.exists() else FONT_MONO_FALLBACK, 15),
        "badge": load_font(FONT_SANS_PATH, 16, weight=700),
        "badge_mono": load_font(FONT_MONO_PATH if FONT_MONO_PATH.exists() else FONT_MONO_FALLBACK, 18),
        "bridge": load_font(FONT_SERIF_PATH, 23, weight=600),
        "bridge_b": load_font(FONT_SERIF_PATH, 23, weight=700),
    }
    return base, fonts


def load_clips(clips_dir: Path, allow_preview_fill: bool) -> list[np.ndarray]:
    """Load 16 gameplay clips [T, 210, 160, 3], pre-resized to (TILE_H, TILE_W, 3)."""
    avail: dict[int, np.ndarray] = {}
    for p in sorted(clips_dir.glob("clip_*.npz")):
        d = np.load(p)
        meta = json.loads(str(d["meta"]))
        step = int(meta["step"])
        frames = d["frames"]  # [T, 210, 160, 3]
        # Mask tiny top-left 2x8 Atari scanline notch & add 5px authentic header breathing room
        # so the Atari top scoreboard digits never touch the tile bezel.
        fixed = frames.copy()
        header_bg = fixed[:, 0:1, 14:15, :]  # authentic Atari brown header tone
        fixed[:, 0:2, 0:10, :] = header_bg
        pad_top = np.broadcast_to(header_bg, (len(fixed), 5, 160, 3)).copy()
        padded = np.concatenate([pad_top, fixed], axis=1)  # [T, 215, 160, 3]
        resized = np.empty((len(padded), TILE_H, TILE_W, 3), dtype=np.uint8)
        for i in range(len(padded)):
            resized[i] = cv2.resize(padded[i], (TILE_W, TILE_H), interpolation=cv2.INTER_AREA)
        avail[step] = resized

    if not avail:
        raise FileNotFoundError(f"No clip_*.npz files found in {clips_dir}")

    clips: list[np.ndarray] = []
    avail_steps = sorted(avail.keys())
    for target in GRID_STEPS:
        if target in avail:
            clips.append(avail[target])
        else:
            # Allow nearest match within 5000 steps; otherwise require preview flag
            nearest = min(avail_steps, key=lambda s: abs(s - target))
            if abs(nearest - target) <= 5000 or allow_preview_fill:
                clips.append(avail[nearest])
            else:
                raise FileNotFoundError(
                    f"Missing clip for step {target} in {clips_dir} (found steps: {avail_steps})"
                )
    return clips


def build_step_pill(step_m: float, accent: tuple[int, int, int], font: ImageFont.FreeTypeFont) -> np.ndarray:
    """Pre-render crisp RGBA micro-pill for a tile's bottom-left corner."""
    lbl = f"D{int(round(step_m * 3)) + 1:02d}"
    pw, ph = 78, 22
    im = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    dr.rounded_rectangle([0, 0, pw - 1, ph - 1], radius=4, fill=(15, 17, 21, 224))
    dr.rounded_rectangle([0, 0, 4, ph - 1], radius=2, fill=(*accent, 255))
    tb = dr.textbbox((0, 0), lbl, font=font)
    dr.text((11, (ph - (tb[3] - tb[1])) / 2.0 - 2), lbl, font=font, fill=(241, 245, 249, 255))
    return np.array(im, dtype=np.uint8)


def alpha_blit(dst: np.ndarray, src_rgba: np.ndarray, x: int, y: int, alpha_scale: float = 1.0) -> None:
    sh, sw = src_rgba.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(dst.shape[1], x + sw), min(dst.shape[0], y + sh)
    if x0 >= x1 or y0 >= y1:
        return
    sx0, sy0 = x0 - x, y0 - y
    patch = src_rgba[sy0:sy0 + (y1 - y0), sx0:sx0 + (x1 - x0)]
    a = (patch[:, :, 3:4].astype(np.float32) / 255.0) * alpha_scale
    roi = dst[y0:y1, x0:x1].astype(np.float32)
    dst[y0:y1, x0:x1] = np.clip(roi * (1.0 - a) + patch[:, :, :3].astype(np.float32) * a, 0, 255).astype(np.uint8)


def eval_curve_at(xs: np.ndarray, ys: np.ndarray, x: float) -> float:
    return float(np.interp(x, xs, ys))


def sample_curve_prefix(xs: np.ndarray, ys: np.ndarray, x_end: float, n_pts: int = 240) -> tuple[np.ndarray, np.ndarray]:
    if x_end <= xs[0]:
        return np.array([xs[0]]), np.array([ys[0]])
    # Dense uniform samples up to x_end plus exact knot points <= x_end for zero rounding drift
    dense = np.linspace(xs[0], x_end, max(2, int(n_pts * (x_end / 5.0)) + 2))
    knots = xs[xs < x_end]
    grid = np.unique(np.concatenate([dense, knots, np.array([x_end])]))
    return grid, np.interp(grid, xs, ys)


def render_video(clips_dir: Path, out_mp4: Path, allow_preview_fill: bool, preview_frames: Path | None,
                 qa_only: bool = False) -> None:
    curves = load_real_eval_curves()
    base_frame, fonts = build_static_backdrop(curves)
    clips = load_clips(clips_dir, allow_preview_fill)

    # Pre-compute stage colors & micro-pills per tile
    tile_colors = [
        tile_stage_color(GRID_STEPS_M[k], eval_curve_at(curves["xs"], curves["mean"], GRID_STEPS_M[k]))
        for k in range(N_TILES)
    ]
    pills = [build_step_pill(GRID_STEPS_M[k], tile_colors[k], fonts["pill"]) for k in range(N_TILES)]

    # Exact crossing point where 3-seed mean crosses Human (+9.3)
    cross_m = 4.43
    for i in range(len(curves["xs"]) - 1):
        y0, y1 = curves["mean"][i], curves["mean"][i + 1]
        if y0 < 9.3 <= y1:
            frac = (9.3 - y0) / (y1 - y0)
            cross_m = float(curves["xs"][i] + frac * (curves["xs"][i + 1] - curves["xs"][i]))
            break

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    total_frames = int(round(TOTAL_DUR * FPS))

    cmd = [
        str(FFMPEG), "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "17",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = None
    if not qa_only:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert proc.stdin is not None

    # Snapshots for visual QA
    qa_times = [0.0, 2.0, 6.0, 10.5, 15.0, 18.2, 20.5, TOTAL_DUR - 0.1]
    qa_frames = {int(round(t * FPS)): idx for idx, t in enumerate(qa_times)}
    if preview_frames is not None:
        preview_frames.mkdir(parents=True, exist_ok=True)

    frame_indices = sorted(qa_frames.keys()) if qa_only else range(total_frames)
    for fi in frame_indices:
        t = fi / FPS
        canvas = base_frame.copy()

        # ── Compute synchronized curve cursor step_m(t) ────────────────────
        if t < TILE_STARTS[0]:
            cur_step_m = 0.0
            active_tile = -1
        elif t >= REVEAL_END:
            cur_step_m = 5.0
            active_tile = N_TILES - 1
        else:
            # Find which tile beat we are in
            active_tile = 0
            for k in range(N_TILES):
                if t >= TILE_STARTS[k]:
                    active_tile = k
            beat_start = TILE_STARTS[active_tile]
            beat_end = TILE_STARTS[active_tile + 1] if active_tile + 1 < N_TILES else REVEAL_END
            prev_m = GRID_STEPS_M[active_tile - 1] if active_tile > 0 else 0.0
            tgt_m = GRID_STEPS_M[active_tile]
            # Curve sweeps smoothly across the first 70% of each beat
            u = smoothstep((t - beat_start) / ((beat_end - beat_start) * 0.72))
            cur_step_m = prev_m + (tgt_m - prev_m) * u

        cur_mean = eval_curve_at(curves["xs"], curves["mean"], cur_step_m)
        cur_col = score_to_color(cur_mean)

        # ── 1. Composite 4x4 Live Pong Tiles ───────────────────────────────
        for k in range(N_TILES):
            dt = t - TILE_STARTS[k]
            if dt < 0.0:
                continue
            r, c = divmod(k, 4)
            x0 = GX0 + c * (TILE_W + GAP_X)
            y0 = GY0 + r * (TILE_H + GAP_Y)
            col = tile_colors[k]

            # Real gameplay frame index (offset slightly per tile so tiles don't all serve in unison)
            clip = clips[k]
            clip_fi = (int(round(dt * FPS)) + k * 23) % len(clip)
            tile_rgb = clip[clip_fi]

            prog = ease_out_cubic(dt / POP_DUR)
            if prog < 0.999:
                scale = 0.88 + 0.12 * prog
                sw = max(2, int(round(TILE_W * scale)))
                sh = max(2, int(round(TILE_H * scale)))
                scaled = cv2.resize(tile_rgb, (sw, sh), interpolation=cv2.INTER_AREA)
                ox = x0 + (TILE_W - sw) // 2
                oy = y0 + (TILE_H - sh) // 2
                roi = canvas[oy:oy + sh, ox:ox + sw].astype(np.float32)
                canvas[oy:oy + sh, ox:ox + sw] = np.clip(
                    roi * (1.0 - prog) + scaled.astype(np.float32) * prog, 0, 255
                ).astype(np.uint8)
                # Glow border while scaling in
                cv2.rectangle(canvas, (ox, oy), (ox + sw - 1, oy + sh - 1), col, 2)
            else:
                canvas[y0:y0 + TILE_H, x0:x0 + TILE_W] = tile_rgb
                # Crisp stage-colored border; subtle spotlight pulse on newest active tile
                is_hot = (k == active_tile and t < REVEAL_END + 0.6)
                flash = max(0.0, 1.0 - dt / 0.55)
                if is_hot or flash > 0.02:
                    glow_col = lerp_rgb(col, (255, 255, 255), 0.35 * flash)
                    # Subtle 2px outer aura
                    aura = lerp_rgb(BG_HEX, col, 0.32 + 0.45 * flash)
                    cv2.rectangle(canvas, (x0 - 3, y0 - 3), (x0 + TILE_W + 2, y0 + TILE_H + 2), aura, 2)
                    cv2.rectangle(canvas, (x0 - 1, y0 - 1), (x0 + TILE_W, y0 + TILE_H), glow_col, 2)
                else:
                    border_c = lerp_rgb(BORDER_DIM, col, 0.62)
                    cv2.rectangle(canvas, (x0 - 1, y0 - 1), (x0 + TILE_W, y0 + TILE_H), border_c, 2)

                # Bottom-left step pill (sits cleanly on bottom gray Atari bar)
                alpha_blit(canvas, pills[k], x0 + 6, y0 + TILE_H - 26, alpha_scale=1.0)

        # ── 2. Right-Hand Dynamic Curve & Live Readouts ────────────────────
        overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)

        # Shaded +/- 1 std band (real 3-seed variance) + subtle individual seed traces
        gx, gy_mean = sample_curve_prefix(curves["xs"], curves["mean"], cur_step_m)
        _, gy_std = sample_curve_prefix(curves["xs"], curves["std"], cur_step_m)
        gy_seeds = [sample_curve_prefix(curves["xs"], curves[s], cur_step_m)[1] for s in ("seed1", "seed2", "seed3")]

        if len(gx) >= 2:
            # Color-graded +/- 1 std band (per-segment trapezoid matching score color ramp)
            for i in range(len(gx) - 1):
                x_a, x_b = step_to_px(gx[i]), step_to_px(gx[i + 1])
                ya_hi = score_to_py(clamp(gy_mean[i] + gy_std[i], -21.0, 21.0))
                ya_lo = score_to_py(clamp(gy_mean[i] - gy_std[i], -21.0, 21.0))
                yb_hi = score_to_py(clamp(gy_mean[i + 1] + gy_std[i + 1], -21.0, 21.0))
                yb_lo = score_to_py(clamp(gy_mean[i + 1] - gy_std[i + 1], -21.0, 21.0))
                seg_c = score_to_color(0.5 * (gy_mean[i] + gy_mean[i + 1]))
                od.polygon([(x_a, ya_hi), (x_b, yb_hi), (x_b, yb_lo), (x_a, ya_lo)], fill=(*seg_c, 34))

            # Subtle real individual seed trajectories (Seed 1/2/3)
            for ys in gy_seeds:
                s_pts = [(step_to_px(x), score_to_py(y)) for x, y in zip(gx, ys)]
                od.line(s_pts, fill=(148, 163, 184, 72), width=1)

            # Vertical subtle drop hairline at cursor
            cx_px = step_to_px(cur_step_m)
            cy_px = score_to_py(cur_mean)
            od.line([(cx_px, cy_px), (cx_px, PY1)], fill=(*cur_col, 68), width=2)

            # Color-graded hero curve (3-seed mean) + soft glow
            pts = [(step_to_px(x), score_to_py(y)) for x, y in zip(gx, gy_mean)]
            for i in range(len(pts) - 1):
                seg_c = score_to_color(0.5 * (gy_mean[i] + gy_mean[i + 1]))
                od.line([pts[i], pts[i + 1]], fill=(*seg_c, 58), width=10)
            for i in range(len(pts) - 1):
                seg_c = score_to_color(0.5 * (gy_mean[i] + gy_mean[i + 1]))
                od.line([pts[i], pts[i + 1]], fill=(*seg_c, 255), width=4)

            # Unlocked checkpoint dots along the curve
            for k in range(N_TILES):
                if t >= TILE_STARTS[k] and curves["xs"][0] <= GRID_STEPS_M[k] <= cur_step_m + 1e-4:
                    mx = step_to_px(GRID_STEPS_M[k])
                    my = score_to_py(eval_curve_at(curves["xs"], curves["mean"], GRID_STEPS_M[k]))
                    mc = score_to_color(eval_curve_at(curves["xs"], curves["mean"], GRID_STEPS_M[k]))
                    r_dot = 4.0 if k < N_TILES - 1 else 5.5
                    od.ellipse([mx - r_dot, my - r_dot, mx + r_dot, my + r_dot], fill=(*mc, 255))

            # Glowing leading cursor dot
            pulse = 0.5 + 0.5 * math.sin(t * 7.0)
            r_outer = 11.0 + 3.5 * pulse
            od.ellipse([cx_px - r_outer, cy_px - r_outer, cx_px + r_outer, cy_px + r_outer], fill=(*cur_col, 55))
            od.ellipse([cx_px - 6, cy_px - 6, cx_px + 6, cy_px + 6], fill=(*cur_col, 255), outline=(255, 255, 255, 220), width=2)

        # Milestone 1: 2.5M marker (-14.50) — placed cleanly below-left of both curves
        if cur_step_m >= 2.50:
            a25 = smoothstep((cur_step_m - 2.50) / 0.18)
            mx = step_to_px(2.5)
            my = score_to_py(eval_curve_at(curves["xs"], curves["mean"], 2.5))
            od.ellipse([mx - 5, my - 5, mx + 5, my + 5], fill=(*C_GOLD, int(255 * a25)))
            t25 = "2.5M: −14.50"
            tb25 = od.textbbox((0, 0), t25, font=fonts["badge"])
            tw25, th25 = tb25[2] - tb25[0], tb25[3] - tb25[1]
            lx25, ly25 = mx - tw25 - 12, my + 24
            od.line([(mx - 3, my + 6), (lx25 + tw25 - 4, ly25)], fill=(*C_GOLD, int(140 * a25)), width=1)
            od.rounded_rectangle([lx25 - 6, ly25 - 3, lx25 + tw25 + 6, ly25 + th25 + 4], radius=4,
                                 fill=(15, 17, 21, int(215 * a25)))
            od.text((lx25, ly25), t25, font=fonts["badge"], fill=(*C_GOLD, int(245 * a25)))

        # Milestone 2: Crossing Human (+9.3) — crisp badge below-right of crossing ring, zero overlap
        if cur_step_m >= cross_m:
            ah = smoothstep((cur_step_m - cross_m) / 0.20)
            hx = step_to_px(cross_m)
            hy = score_to_py(9.3)
            od.ellipse([hx - 12, hy - 12, hx + 12, hy + 12], outline=(*C_GOLD, int(200 * ah)), width=2)
            od.ellipse([hx - 5, hy - 5, hx + 5, hy + 5], fill=(*C_GOLD, int(255 * ah)))
            th_txt = "跨越人类线"
            thb = od.textbbox((0, 0), th_txt, font=fonts["badge"])
            thw, thh = thb[2] - thb[0], thb[3] - thb[1]
            txh, tyh = hx - 14, hy + 20
            od.line([(hx, hy + 6), (txh + thw // 2, tyh - 2)], fill=(*C_GOLD, int(150 * ah)), width=1)
            od.rounded_rectangle([txh - 6, tyh - 3, txh + thw + 6, tyh + thh + 4], radius=4,
                                 fill=(15, 17, 21, int(230 * ah)))
            od.text((txh, tyh), th_txt, font=fonts["badge"], fill=(*C_GOLD, int(250 * ah)))

        # Milestone 3: Final 5.0M champion callout (+15.36 ± 4.61) — clean top-right sky above Seed 2
        if t >= REVEAL_END - 0.15:
            af = smoothstep((t - (REVEAL_END - 0.15)) / 0.55)
            fx = step_to_px(5.0)
            fy = score_to_py(curves["mean"][-1])
            od.ellipse([fx - 18, fy - 18, fx + 18, fy + 18], outline=(*C_GREEN, int(165 * af)), width=2)
            badge_txt = "5.0M  +15.36 ± 4.61"
            bb = od.textbbox((0, 0), badge_txt, font=fonts["badge_mono"])
            bw, bh = bb[2] - bb[0], bb[3] - bb[1]
            # Anchor safely above Seed 2's +18.33 peak (y=376) with generous clear air
            bx, by = PX1 - bw - 12, PY0 - 16
            od.line([(bx + bw - 14, by + bh + 7), (fx - 5, fy - 15)], fill=(*C_GREEN, int(170 * af)), width=2)
            od.rounded_rectangle([bx - 10, by - 5, bx + bw + 10, by + bh + 7], radius=6,
                                 fill=(18, 28, 22, int(240 * af)), outline=(*C_GREEN, int(235 * af)), width=2)
            od.text((bx, by), badge_txt, font=fonts["badge_mono"], fill=(*C_GREEN, int(255 * af)))

        # ── Live Floating Numeric Anchors (Top of Right Column) ────────────
        # Left anchor: current training step
        od.text((1082, 172), "当前训练进度", font=fonts["stat_lbl"], fill=(*C_MUTED, 255))
        step_str = f"{cur_step_m:.2f}M"
        od.text((1080, 198), step_str, font=fonts["stat_step"], fill=(*C_TEXT, 255))
        sb_w = od.textbbox((0, 0), step_str, font=fonts["stat_step"])[2]
        od.text((1080 + sb_w + 10, 224), "决策步", font=fonts["stat_unit"], fill=(*C_MUTED, 255))

        # Right anchor: live 3-seed eval score
        r_hdr = "Pong 评估得分（3 种子均值）"
        rhb = od.textbbox((0, 0), r_hdr, font=fonts["stat_lbl"])
        od.text((1854 - (rhb[2] - rhb[0]), 172), r_hdr, font=fonts["stat_lbl"], fill=(*C_MUTED, 255))
        sc_str = f"{cur_mean:+.2f}".replace("-", "−") if cur_step_m >= curves["xs"][0] else "N/A"
        scb = od.textbbox((0, 0), sc_str, font=fonts["stat_score"])
        od.text((1854 - (scb[2] - scb[0]), 194), sc_str, font=fonts["stat_score"], fill=(*cur_col, 255))

        # Stage narrative subtitle below anchors
        st_txt, st_col = stage_caption(cur_step_m, cur_mean)
        od.rectangle([1082, 266, 1086, 290], fill=(*st_col, 255))
        od.text((1098, 264), st_txt, font=fonts["stage_sub"], fill=(*st_col, 255))

        # Subtle horizontal divider between stat anchors and chart
        od.line([(1082, 308), (1854, 308)], fill=(*BORDER_DIM, 220), width=1)

        # ── 3. Finale Bottom Synthesis & Bridge Line (replaces old P24) ────
        if t >= REVEAL_END - 0.10:
            ab = smoothstep((t - (REVEAL_END - 0.10)) / 0.60)
            y_shift = int(round((1.0 - ab) * 10))
            parts = [
                ("3 / 3 种子超越人类 (+9.3)", (*C_GREEN, int(255 * ab)), fonts["bridge_b"]),
                ("   ·   ", (*C_FOOT, int(255 * ab)), fonts["bridge"]),
                ("最终评估 +15.36 ± 4.61", (*C_CYAN, int(255 * ab)), fonts["bridge_b"]),
                ("   ·   ", (*C_FOOT, int(255 * ab)), fonts["bridge"]),
                ("冠军权重已冻结，下一步迎接「挑战者」压力测试 →", (*C_GOLD, int(255 * ab)), fonts["bridge_b"]),
            ]
            pw_list = [od.textbbox((0, 0), s, font=f)[2] for s, _, f in parts]
            bx = (W - 140 - sum(pw_list)) / 2.0 + 40  # slight left bias to leave room for 21/39 page num
            by = 1004 + y_shift
            for (s, c, f), pw in zip(parts, pw_list):
                od.text((bx, by), s, font=f, fill=c)
                bx += pw

        # Composite RGBA overlay onto canvas
        ov_arr = np.array(overlay, dtype=np.uint8)
        alpha_blit(canvas, ov_arr, 0, 0, alpha_scale=1.0)

        # Save QA keyframes if requested
        if preview_frames is not None and fi in qa_frames:
            idx = qa_frames[fi]
            Image.fromarray(canvas).save(preview_frames / f"qa_frame_{idx:02d}_t{t:05.2f}s.png")

        if proc is not None and proc.stdin is not None:
            proc.stdin.write(canvas.tobytes())

    if proc is not None and proc.stdin is not None:
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed ({ret}):\n{err}")
        print(f"Rendered {out_mp4} ({out_mp4.stat().st_size / (1024*1024):.2f} MB, {total_frames} frames @ {FPS}fps, {TOTAL_DUR:.2f}s)")
    else:
        print(f"Rendered {len(qa_frames)} QA frames into {preview_frames}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-preview-fill", action="store_true")
    ap.add_argument("--qa-frames", default=None)
    ap.add_argument("--qa-only", action="store_true")
    args = ap.parse_args()
    render_video(
        Path(args.clips_dir),
        Path(args.out),
        allow_preview_fill=args.allow_preview_fill,
        preview_frames=Path(args.qa_frames) if args.qa_frames else None,
        qa_only=args.qa_only,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
