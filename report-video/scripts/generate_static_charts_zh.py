"""Generate Simplified Chinese high-DPI matplotlib charts & schematics for the 5 presentation slides."""
from __future__ import annotations

import ast
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

# Optional Linux Noto collections; Windows uses the installed Noto Sans SC font.
for _ttc in (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
):
    if Path(_ttc).exists():
        fm.fontManager.addfont(_ttc)

REPO_ROOT = Path(__file__).resolve().parents[2]
CHARTS_DIR = REPO_ROOT / "report-video" / "cache_zh" / "charts"

# Theme 1 · Minimalist Dark Academic / 3b1b Borderless Blackboard Palette
BG = "#0F1115"
PANEL = "#0F1115"       # Seamless blackboard void (no boxed plot frames)
SURFACE = "#151921"     # Whisper-subtle fill only for court/legend
GRID = "#222733"
BORDER = "#2B3140"
TEXT = "#F1F5F9"
MUTED = "#94A3B8"
DIM = "#64748B"
BLUE = "#58C4DD"        # 3b1b steel cyan
GREEN = "#83C167"       # 3b1b sage green
GOLD = "#E5B567"        # 3b1b muted warm gold
RED = "#E06C75"         # muted coral
TEAL = "#58C4DD"        # unified 3b1b cyan (strict 2-accent discipline)
PURPLE = "#64748B"      # quiet slate for secondary/control bars
ORANGE = "#E5B567"
SLATE = "#3B4455"

MONO_FONT = "DejaVu Sans Mono"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": BORDER,
    "axes.labelcolor": TEXT,
    "xtick.color": MUTED,
    "ytick.color": TEXT,
    "text.color": TEXT,
    "font.family": "sans-serif",
    "font.sans-serif": ["Noto Sans SC", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "savefig.facecolor": BG,
    "savefig.edgecolor": BG,
})


def save_fig(fig: plt.Figure, name: str) -> Path:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    out = CHARTS_DIR / name
    fig.savefig(out, dpi=240, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return out


def make_p1_arena() -> Path:
    """Page 1 hero schematic: 2-track Pong court + pixel-to-action flow."""
    fig, ax = plt.subplots(figsize=(11.2, 3.5))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 3.5)
    ax.axis("off")

    # Left: Pong Court
    court = patches.FancyBboxPatch(
        (0.25, 0.35), 4.7, 2.75, boxstyle="round,pad=0.06,rounding_size=0.14",
        facecolor=SURFACE, edgecolor=BORDER, linewidth=1.3
    )
    ax.add_patch(court)
    ax.plot([2.6, 2.6], [0.48, 2.98], linestyle="--", color=BORDER, lw=1.6)
    ax.add_patch(patches.FancyBboxPatch(
        (0.55, 1.45), 0.16, 0.78, boxstyle="round,pad=0.01,rounding_size=0.04",
        facecolor=TEAL, edgecolor=TEAL
    ))
    ax.text(1.08, 0.56, "左侧：合规\n对手", color=TEAL, fontsize=9.8, ha="center", va="bottom", fontweight="bold")
    ax.add_patch(patches.FancyBboxPatch(
        (4.48, 1.15), 0.16, 0.78, boxstyle="round,pad=0.01,rounding_size=0.04",
        facecolor=BLUE, edgecolor=BLUE
    ))
    ax.text(4.06, 0.56, "右侧：DQN\n策略", color=BLUE, fontsize=9.8, ha="center", va="bottom", fontweight="bold")

    # Ball trajectory
    bx = [0.85, 2.1, 3.5, 4.35]
    by = [1.85, 2.65, 1.85, 1.48]
    ax.plot(bx, by, color=GOLD, lw=2.0, linestyle=":", alpha=0.9)
    for x, y, a in zip(bx[:-1], by[:-1], [0.25, 0.45, 0.7]):
        ax.add_patch(patches.Circle((x, y), 0.08, facecolor=GOLD, alpha=a))
    ax.add_patch(patches.Circle((bx[-1], by[-1]), 0.11, facecolor=GOLD, edgecolor="none"))
    ax.text(2.6, 2.84, "Atari Pong（ALE / 双人对抗）", color=TEXT, fontsize=10.5, ha="center", fontweight="bold")

    ax.annotate("", xy=(5.65, 1.72), xytext=(5.05, 1.72),
                arrowprops=dict(arrowstyle="-|>", color=GOLD, lw=2.2))

    # Middle: 4x84x84 Pixel Stack
    for i in range(4):
        off = i * 0.11
        ax.add_patch(patches.Rectangle(
            (5.75 + off, 1.12 - off * 0.6), 1.35, 1.35,
            facecolor="#151921", edgecolor=BLUE, lw=1.4, alpha=0.90
        ))
    ax.text(6.60, 0.44, "4×84×84 uint8\n原始像素帧", color=BLUE, fontsize=9.8, ha="center", fontweight="bold")

    ax.annotate("", xy=(8.05, 1.72), xytext=(7.48, 1.72),
                arrowprops=dict(arrowstyle="-|>", color=GOLD, lw=2.2))

    # Right: Nature DQN Box -> Q-values
    dqn = patches.FancyBboxPatch(
        (8.15, 0.95), 2.8, 1.65, boxstyle="round,pad=0.06,rounding_size=0.14",
        facecolor="#151921", edgecolor=BORDER, lw=1.3
    )
    ax.add_patch(dqn)
    ax.text(9.55, 2.25, "Nature DQN (PyTorch)", color=GREEN, fontsize=11, ha="center", fontweight="bold")
    ax.text(9.55, 1.78, "3 卷积层 → FC512 → Q(s, a)", color=TEXT, fontsize=9.3, ha="center")
    acts = [("NOOP", 0.45, MUTED), ("UP", 0.92, GOLD), ("DOWN", 0.30, MUTED)]
    for idx, (lbl, val, col) in enumerate(acts):
        y = 1.44 - idx * 0.20
        ax.text(8.35, y, lbl, color=col, fontsize=8.2, va="center", family=MONO_FONT, fontweight="bold")
        ax.add_patch(patches.Rectangle((9.05, y - 0.055), val * 1.65, 0.11, facecolor=col, alpha=0.88))

    return save_fig(fig, "chart_p1_arena.png")


def make_p1_2_benchmark() -> Path:
    """Page 20 visual: Pong Score Spectrum highlighting OUR 2.5M & 5.0M replication vs published baselines."""
    fig, ax = plt.subplots(figsize=(8.4, 5.5))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)

    items = [
        ("随机策略\n（参考基准）", -20.7, 0.0, RED, False, "−20.7"),
        ("★ 2.5M 主档\n（混合硬件，3 种子）", -6.72, 13.17, GOLD, True, "−6.72 ± 13.17"),
        ("2.5M 配对起点\n（同机 4070 Ti SUPER）", -14.50, 0.64, MUTED, False, "−14.50 ± 0.64"),
        ("人类测试者\n（Mnih 等, 2015）", 9.3, 0.0, MUTED, False, "+9.3"),
        ("★ 5.0M 配对延展\n（同机 4070 Ti SUPER）", 15.36, 4.61, BLUE, True, "+15.36 ± 4.61"),
        ("Nature DQN 论文\n（50M 帧，最佳权重）", 18.9, 1.3, GREEN, False, "+18.9 ± 1.3"),
    ]
    labels = [it[0] for it in items]
    vals = [it[1] for it in items]
    errs = [it[2] for it in items]
    colors = [it[3] for it in items]
    is_ours = [it[4] for it in items]
    txt_lbls = [it[5] for it in items]
    y_pos = np.arange(len(items))

    # Subtle spotlight band behind our 5.0M headline result
    ax.axhspan(4 - 0.40, 4 + 0.40, color=BLUE, alpha=0.10, zorder=0)

    ax.axvline(0, color=DIM, lw=1.2, linestyle="--", zorder=1)
    ax.axvline(9.3, color=GOLD, lw=1.4, linestyle=":", alpha=0.85, zorder=1)
    ax.text(9.6, 0.05, "人类线 +9.3", color=GOLD, fontsize=9.2, fontweight="bold", va="bottom", ha="left")

    for y, v, err, col, ours, tlbl in zip(y_pos, vals, errs, colors, is_ours, txt_lbls):
        ax.barh(
            y, v, height=0.54 if ours else 0.46,
            color=col, alpha=0.95 if ours else 0.68,
            edgecolor=TEXT if ours else "none",
            linewidth=1.8 if ours else 0.0,
            zorder=3,
        )
        if err > 0:
            ax.errorbar(v, y, xerr=err, fmt="none", ecolor=TEXT, elinewidth=1.8, capsize=4.5, zorder=4)
        if v < 0:
            if err > 0:
                ax.text(
                    v, y + 0.34, tlbl, color=GOLD,
                    va="bottom", ha="center", fontsize=10.8,
                    fontweight="bold", zorder=6,
                    bbox=dict(facecolor=BG, edgecolor="none", alpha=0.82, pad=1.2),
                )
            else:
                ax.text(
                    v - 0.8, y, tlbl, color=col,
                    va="center", ha="right", fontsize=10.5,
                    fontweight="bold", zorder=5,
                )
        else:
            offset_x = v + err + 0.9 if err > 0 else v + 0.8
            ax.text(
                offset_x, y, tlbl, color=BLUE if (ours and v > 0) else col,
                va="center", ha="left", fontsize=11.5 if ours else 10.5,
                fontweight="bold", zorder=5,
            )

    ax.set_yticks(y_pos)
    ytick_objs = ax.set_yticklabels(labels, fontsize=10.5, fontweight="bold")
    for idx, tick in enumerate(ytick_objs):
        if is_ours[idx]:
            tick.set_color(BLUE if vals[idx] > 0 else GOLD)
        else:
            tick.set_color(TEXT)

    ax.set_xlim(-29.5, 34.5)
    ax.set_ylim(-0.6, 5.65)
    ax.set_xlabel("单人 Atari Pong 得分（范围：−21 至 +21）", fontsize=10.5, color=MUTED, labelpad=8)
    ax.set_title("单人 Atari Pong 得分对比：参考基准 vs 本项目复现", fontsize=13.0, fontweight="bold", color=TEXT, pad=12)
    ax.grid(axis="x", color=GRID, linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    ax.text(
        0.5, -0.22,
        "★ 均值 ± 跨种子样本标准差；2.5M 主档与 5M 延展非同一组样本，不作配对差。",
        transform=ax.transAxes, ha="center", va="top", fontsize=9.6, color=BLUE, fontweight="bold"
    )

    return save_fig(fig, "chart_p1_2_benchmark.png")


def make_act5_winrates(outcomes: list[dict]) -> Path:
    """Act 5.1 presentation chart: Clean 3-arm win rates (no equal-cost spoiler yet)."""
    lookup = {(int(r["target"]), r["arm"]): r for r in outcomes}
    arms = [
        ("ordinary", "常规学习", SLATE),
        ("random", "随机搜索辅助", BLUE),
        ("hc", "Indago 辅助", GREEN),
    ]

    fig, ax = plt.subplots(figsize=(9.8, 6.2))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)

    x = np.arange(3)
    width = 0.24
    offsets = [-width, 0.0, width]

    ax.axhline(88.0, color=GOLD, linestyle="--", lw=2.0, zorder=5, label="未改动学生基线 (88.0%)")
    ax.axhline(50.0, color=RED, linestyle=":", lw=1.5, alpha=0.75, zorder=2)
    ax.text(-0.46, 51.2, "50% 均势线", color=RED, ha="left", va="bottom",
            fontsize=10.2, fontweight="bold", alpha=0.9, zorder=6,
            bbox=dict(facecolor=BG, edgecolor="none", alpha=0.88, pad=1.8))

    for (arm_key, arm_lbl, col), off in zip(arms, offsets):
        vals, err_lo, err_hi = [], [], []
        for t in (1, 2, 3):
            r = lookup[(t, arm_key)]
            wr = float(r["win_rate"]) * 100.0
            lo, hi = [v * 100.0 for v in ast.literal_eval(r["crossed_95"])]
            vals.append(wr)
            err_lo.append(wr - lo)
            err_hi.append(hi - wr)
        bars = ax.bar(x + off, vals, width=width * 0.88, color=col, alpha=0.92,
                      edgecolor="none", label=arm_lbl, zorder=3)
        ax.errorbar(x + off, vals, yerr=[err_lo, err_hi], fmt="none",
                    ecolor=TEXT, elinewidth=1.6, capsize=4.0, alpha=0.85, zorder=4)
        for b, v, eh in zip(bars, vals, err_hi):
            txt_col = TEXT if col == SLATE else col
            ax.text(b.get_x() + b.get_width() / 2, min(v + eh + 1.0, 102.6),
                    f"{v:.1f}%", color=txt_col, ha="center", va="bottom",
                    fontsize=11.0, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(["目标 1\n(5M 种子 1)", "目标 2\n(5M 种子 2)", "目标 3\n(5M 种子 3)"],
                       fontsize=12.5, fontweight="bold")
    ax.set_ylim(46, 108)
    ax.set_xlim(-0.52, 2.52)
    ax.set_ylabel("完整对局胜率 (%)", fontsize=12.5, color=MUTED, labelpad=10)
    ax.grid(axis="y", color=GRID, linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, frameon=False,
              fontsize=11.2, labelcolor=TEXT)

    return save_fig(fig, "chart_act5_winrates.png")


def make_act5_equal_frame(contrasts: list[dict]) -> Path:
    """Act 5.2 presentation chart: Big, uncluttered Equal-Emulator-Frame Forest Plot."""
    lookup = {(int(r["target"]), r["comparison"]): r for r in contrasts}
    rows = [
        ("Indago 对比 等帧常规  (T1)", 1, "hc minus ordinary-cost-hc", GREEN, True),
        ("Indago 对比 等帧常规  (T2)", 2, "hc minus ordinary-cost-hc", GREEN, True),
        ("Indago 对比 等帧常规  (T3)", 3, "hc minus ordinary-cost-hc", GREEN, True),
        ("随机搜索 对比 等帧常规  (T1)", 1, "random minus ordinary-cost-random", MUTED, False),
        ("随机搜索 对比 等帧常规  (T2)", 2, "random minus ordinary-cost-random", GOLD, False),
        ("随机搜索 对比 等帧常规  (T3)", 3, "random minus ordinary-cost-random", MUTED, False),
    ]

    fig, ax = plt.subplots(figsize=(10.4, 6.0))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)

    # Subtle highlight band around zero
    ax.axvspan(-0.3, 0.3, color=RED, alpha=0.14, zorder=1)
    ax.axvline(0.0, color=RED, linestyle="--", lw=2.4, zorder=2)
    ax.text(0.5, 5.58, "0 pp（无额外优势）", color=RED, fontsize=11.2, fontweight="bold")

    y_pos = np.arange(len(rows))[::-1]
    for y, (lbl, t, comp, col, is_primary) in zip(y_pos, rows):
        r = lookup[(t, comp)]
        d = float(r["difference"]) * 100.0
        lo, hi = [v * 100.0 for v in ast.literal_eval(r["crossed_95"])]
        lw = 3.4 if is_primary else 2.2
        ms = 11.0 if is_primary else 8.5
        alp = 1.0 if is_primary else 0.78
        ax.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt="o", color=col, ecolor=col,
                    markersize=ms, elinewidth=lw, capsize=6.0, alpha=alp, zorder=4)
        ax.text(hi + 0.9, y, f"{d:+.1f} pp  [{lo:+.1f}, {hi:+.1f}]", color=col,
                va="center", ha="left", fontsize=11.0 if is_primary else 10.0,
                fontweight="bold" if is_primary else "normal",
                family=MONO_FONT, alpha=alp)

    ax.axhline(2.5, color=BORDER, linestyle=":", lw=1.4)
    ax.text(-12.8, 2.66, "核心对比 · INDAGO", color=GREEN, fontsize=9.5, fontweight="bold")
    ax.text(-12.8, 2.18, "参考对比 · 随机搜索", color=MUTED, fontsize=9.5, fontweight="bold")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows], fontsize=11.2, fontweight="bold")
    for tick, r in zip(ax.get_yticklabels(), rows):
        tick.set_color(TEXT if r[4] else MUTED)

    ax.set_xlim(-13.5, 35.5)
    ax.set_ylim(-0.65, 5.95)
    ax.set_xlabel("相对等帧常规训练的胜率差（百分点 pp，95% 置信区间）",
                  fontsize=11.2, color=MUTED, labelpad=10)
    ax.grid(axis="x", color=GRID, linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    return save_fig(fig, "chart_act5_equal_frame.png")


def make_act5_collapse() -> Path:
    """Act 5.3 presentation chart: Large, clean 31-macro search collapse diagnostic."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.4, 6.0), gridspec_kw={"height_ratios": [1.0, 1.45]})
    fig.patch.set_facecolor(BG)

    # Top panel: 574/576 identical picks
    ax1.set_facecolor(PANEL)
    ax1.barh([0], [574 / 576 * 100], color=RED, height=0.52, edgecolor="none", alpha=0.92)
    ax1.barh([0], [2 / 576 * 100], left=[574 / 576 * 100], color=GREEN, height=0.52)
    ax1.text(49, 0, "574 / 576  成对决策完全一致  (99.7%)", color=BG, ha="center", va="center",
             fontsize=13.5, fontweight="bold")
    ax1.set_xlim(0, 100)
    ax1.set_ylim(-0.55, 0.55)
    ax1.set_yticks([])
    ax1.set_xlabel("采样 vs. 爬山搜索一致率 (%)", fontsize=11.0, color=MUTED, labelpad=6)
    ax1.set_title("1 · 爬山搜索（HC）极少偏离朴素采样", fontsize=13.5, fontweight="bold",
                  color=TEXT, loc="left", pad=10)
    for sp in ("top", "right", "left"):
        ax1.spines[sp].set_visible(False)

    # Bottom panel: Macro diversity range
    ax2.set_facecolor(PANEL)
    methods = ["引导搜索\n（采样 / HC）", "随机搜索\n（均匀分布）"]
    y = np.arange(2)
    ax2.barh(y, [5, 28], color=[RED, BLUE], alpha=0.28, height=0.48)
    ax2.barh(y, [4, 3], left=[1, 25], color=[RED, BLUE], alpha=0.92, height=0.48, edgecolor="none")
    ax2.axvline(31, color=GOLD, linestyle="--", lw=2.0)
    ax2.text(30.4, 1.44, "完整空间 = 31 个合规宏动作", color=GOLD, ha="right",
             fontsize=11.0, fontweight="bold")
    ax2.text(6.2, 0, "1–5 个不同宏动作（锁定于少数高频开局）", color=RED,
             va="center", fontsize=11.8, fontweight="bold")
    ax2.text(24.0, 1, "25–28 个不同宏动作", color=TEXT,
             va="center", ha="right", fontsize=11.8, fontweight="bold")

    ax2.set_yticks(y)
    ax2.set_yticklabels(methods, fontsize=11.8, fontweight="bold")
    ax2.set_xlim(0, 33.5)
    ax2.set_ylim(-0.55, 1.65)
    ax2.set_xlabel("单次运行选中的不同合规开局宏动作数", fontsize=11.0, color=MUTED, labelpad=8)
    ax2.set_title("2 · 随机搜索已几乎覆盖全部 31 个宏动作", fontsize=13.5, fontweight="bold",
                  color=TEXT, loc="left", pad=10)
    ax2.grid(axis="x", color=GRID, linestyle="--", alpha=0.45)
    ax2.set_axisbelow(True)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)

    fig.tight_layout(h_pad=2.2)
    return save_fig(fig, "chart_act5_collapse.png")


def generate_all_charts() -> dict[str, Path]:
    with (REPO_ROOT / "docs/evidence/issue-57/formal/analysis/outcomes.csv").open("r", encoding="utf-8", newline="") as f:
        outcomes = list(csv.DictReader(f))
    with (REPO_ROOT / "docs/evidence/issue-57/formal/analysis/contrasts.csv").open("r", encoding="utf-8", newline="") as f:
        contrasts = list(csv.DictReader(f))

    return {
        "p1_arena": make_p1_arena(),
        "p1_2_benchmark": make_p1_2_benchmark(),
        "act5_winrates": make_act5_winrates(outcomes),
        "act5_equal_frame": make_act5_equal_frame(contrasts),
        "act5_collapse": make_act5_collapse(),
    }


if __name__ == "__main__":
    out = generate_all_charts()
    for k, p in out.items():
        print(f"{k}: {p} ({p.stat().st_size // 1024} KB)")
