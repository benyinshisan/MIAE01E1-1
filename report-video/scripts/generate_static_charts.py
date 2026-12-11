"""Generate TokyoNight-themed high-DPI matplotlib charts & schematics for the 9 static slides."""
from __future__ import annotations

import ast
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
CHARTS_DIR = REPO_ROOT / "report-video" / "cache_en" / "charts"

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

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": BORDER,
    "axes.labelcolor": TEXT,
    "xtick.color": MUTED,
    "ytick.color": TEXT,
    "text.color": TEXT,
    "font.family": "Segoe UI",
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
    ax.text(1.02, 0.56, "Left: Legal\nOpponent", color=TEAL, fontsize=9.5, ha="center", va="bottom", fontweight="bold")
    ax.add_patch(patches.FancyBboxPatch(
        (4.48, 1.15), 0.16, 0.78, boxstyle="round,pad=0.01,rounding_size=0.04",
        facecolor=BLUE, edgecolor=BLUE
    ))
    ax.text(4.12, 0.56, "Right: DQN\nPolicy", color=BLUE, fontsize=9.5, ha="center", va="bottom", fontweight="bold")

    # Ball trajectory
    bx = [0.85, 2.1, 3.5, 4.35]
    by = [1.85, 2.65, 1.85, 1.48]
    ax.plot(bx, by, color=GOLD, lw=2.0, linestyle=":", alpha=0.9)
    for x, y, a in zip(bx[:-1], by[:-1], [0.25, 0.45, 0.7]):
        ax.add_patch(patches.Circle((x, y), 0.08, facecolor=GOLD, alpha=a))
    ax.add_patch(patches.Circle((bx[-1], by[-1]), 0.11, facecolor=GOLD, edgecolor="none"))
    ax.text(2.6, 2.84, "Atari Pong (ALE / Multi-Agent)", color=TEXT, fontsize=10.5, ha="center", fontweight="bold")

    ax.annotate("", xy=(5.65, 1.72), xytext=(5.05, 1.72),
                arrowprops=dict(arrowstyle="-|>", color=GOLD, lw=2.2))

    # Middle: 4x84x84 Pixel Stack
    for i in range(4):
        off = i * 0.11
        ax.add_patch(patches.Rectangle(
            (5.75 + off, 1.12 - off * 0.6), 1.35, 1.35,
            facecolor="#151921", edgecolor=BLUE, lw=1.4, alpha=0.90
        ))
    ax.text(6.60, 0.44, "4×84×84 uint8\nRaw Pixels", color=BLUE, fontsize=9.8, ha="center", fontweight="bold")

    ax.annotate("", xy=(8.05, 1.72), xytext=(7.48, 1.72),
                arrowprops=dict(arrowstyle="-|>", color=GOLD, lw=2.2))

    # Right: Nature DQN Box -> Q-values
    dqn = patches.FancyBboxPatch(
        (8.15, 0.95), 2.8, 1.65, boxstyle="round,pad=0.06,rounding_size=0.14",
        facecolor="#151921", edgecolor=BORDER, lw=1.3
    )
    ax.add_patch(dqn)
    ax.text(9.55, 2.25, "Nature DQN (PyTorch)", color=GREEN, fontsize=11, ha="center", fontweight="bold")
    ax.text(9.55, 1.78, "3 Conv → FC512 → Q(s, a)", color=TEXT, fontsize=9.5, ha="center", family="Consolas")
    acts = [("NOOP", 0.45, MUTED), ("UP", 0.92, GOLD), ("DOWN", 0.30, MUTED)]
    for idx, (lbl, val, col) in enumerate(acts):
        y = 1.44 - idx * 0.20
        ax.text(8.35, y, lbl, color=col, fontsize=8.2, va="center", family="Consolas", fontweight="bold")
        ax.add_patch(patches.Rectangle((9.05, y - 0.055), val * 1.65, 0.11, facecolor=col, alpha=0.88))

    return save_fig(fig, "chart_p1_arena.png")


def make_p1_2_benchmark() -> Path:
    """P20: keep the mixed-HW primary and paired RTX 4070 extension separate."""
    fig, ax = plt.subplots(figsize=(8.4, 5.8))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)

    items = [
        ("Random Policy\n(reference)", -20.7, 0.0, RED, False, "−20.7"),
        ("2.5M PRIMARY\n(Mixed HW · issue 28)", -6.72, 13.17, GOLD, True, "−6.72 ± 13.17"),
        ("2.5M Paired Start\n(RTX 4070 · issue 41)", -14.50, 0.64, MUTED, False, "−14.50 ± 0.64"),
        ("Human Tester\n(Mnih et al., 2015)", 9.3, 0.0, MUTED, False, "+9.3"),
        ("5.0M MATCHED EXTENSION\n(Paired RTX 4070 · issue 41)", 15.36, 4.61, BLUE, True, "+15.36 ± 4.61"),
        ("Nature DQN\n(50M frames · best checkpoint)", 18.9, 1.3, GREEN, False, "+18.9 ± 1.3"),
    ]
    labels = [it[0] for it in items]
    vals = [it[1] for it in items]
    errs = [it[2] for it in items]
    colors = [it[3] for it in items]
    is_ours = [it[4] for it in items]
    txt_lbls = [it[5] for it in items]
    y_pos = np.arange(len(items))

    ax.axhspan(1 - 0.39, 1 + 0.39, color=GOLD, alpha=0.07, zorder=0)
    ax.axhspan(4 - 0.39, 4 + 0.39, color=BLUE, alpha=0.10, zorder=0)
    ax.axvline(0, color=DIM, lw=1.2, linestyle="--", zorder=1)
    ax.axvline(9.3, color=GOLD, lw=1.4, linestyle=":", alpha=0.85, zorder=1)
    ax.text(9.6, 5.46, "Human +9.3", color=GOLD, fontsize=9.2, fontweight="bold", va="top", ha="left")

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
                    v, y + 0.33, tlbl, color=GOLD if ours else col,
                    va="bottom", ha="center", fontsize=10.2,
                    fontweight="bold", zorder=6,
                    bbox=dict(facecolor=BG, edgecolor="none", alpha=0.86, pad=1.1),
                )
            else:
                ax.text(v - 0.8, y, tlbl, color=col, va="center", ha="right", fontsize=10.5, fontweight="bold", zorder=5)
        else:
            offset_x = v + err + 0.9 if err > 0 else v + 0.8
            ax.text(
                offset_x, y, tlbl, color=BLUE if (ours and v > 0) else col,
                va="center", ha="left", fontsize=11.0 if ours else 10.5,
                fontweight="bold", zorder=5,
            )

    ax.set_yticks(y_pos)
    ytick_objs = ax.set_yticklabels(labels, fontsize=9.8, fontweight="bold")
    for idx, tick in enumerate(ytick_objs):
        tick.set_color((BLUE if vals[idx] > 0 else GOLD) if is_ours[idx] else TEXT)
    ax.set_xlim(-29.5, 35.5)
    ax.set_ylim(-0.6, 5.65)
    ax.set_xlabel("Single-Player Atari Pong Score  (range −21 to +21)", fontsize=10.5, color=MUTED, labelpad=8)
    ax.set_title("Replication Results · Primary and Paired Extension Kept Separate", fontsize=13.0, fontweight="bold", color=TEXT, pad=12)
    ax.grid(axis="x", color=GRID, linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.text(
        0.5, -0.20,
        "Distinct cohorts: issue-28 mixed-HW primary ≠ issue-41 paired extension; no −6.72 → +15.36 paired claim.",
        transform=ax.transAxes, ha="center", va="top", fontsize=9.4, color=BLUE, fontweight="bold",
    )
    return save_fig(fig, "chart_p1_2_benchmark.png")


def make_p2_protocol() -> Path:
    """Page 18 top-left visual + mathematical replacement for pure-text protocol table."""
    fig = plt.figure(figsize=(8.6, 3.35))
    fig.patch.set_facecolor(BG)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.45, 0.95], hspace=0.40)

    # Top: Horizontal Visual Scale Comparison (Horizon & Replay Cap)
    ax = fig.add_subplot(gs[0])
    ax.set_facecolor(PANEL)
    protocols = [
        "Our Project\n(2.5M→5M dec)",
        "Torch7 Ref\n(50M iters)",
        "Nature 2015\n(50M frames)",
    ]
    raw_frames_m = [20.0, 200.0, 50.0]  # 5M dec * 4 = 20M nominal; Torch7 50M iters * <=4 = 200M
    replay_lbls = [
        "~10M→20M nominal frames  |  200k uint8  |  30 ep (final)",
        "≤4 frames/iter  |  1M replay  |  ε = 0.05",
        "50M raw frames  |  1M replay  |  30 ep (best)",
    ]
    cols = [GREEN, PURPLE, GOLD]
    y = np.arange(len(protocols))

    bars = ax.barh(y, raw_frames_m, height=0.52, color=cols, alpha=0.88, edgecolor="none")
    for b, v, lbl, c in zip(bars, raw_frames_m, replay_lbls, cols):
        ax.text(v + 3.5, b.get_y() + b.get_height() / 2, lbl,
                color=c, va="center", ha="left", fontsize=8.8, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(protocols, fontsize=9.5, fontweight="bold")
    ax.set_xlim(0, 395)
    ax.set_xlabel("Nominal Raw Emulator Frames (Millions, 4 frames / decision)", fontsize=8.8, color=MUTED)
    ax.set_title("Protocol Clock & Replay Capacity Comparison", fontsize=11.0, fontweight="bold", color=TEXT, pad=6)
    ax.grid(axis="x", color=GRID, linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    # Bottom: Mathematical Bellman Target & Huber Objective Box
    ax_math = fig.add_subplot(gs[1])
    ax_math.set_facecolor(BG)
    ax_math.set_xlim(0, 10)
    ax_math.set_ylim(0, 2.0)
    ax_math.axis("off")

    ax_math.plot([0.3, 9.7], [1.92, 1.92], color=BORDER, lw=1.0)
    ax_math.plot([0.3, 9.7], [0.06, 0.06], color=BORDER, lw=1.0)
    ax_math.text(
        5.0, 1.35,
        r"$y_i = r_i + \gamma(1 - d_i)\max_{a'} Q(s'_i, a'; \theta^-)$"
        + "     "
        + r"$\mathcal{L}(\theta) = \mathbb{E}[\mathrm{Huber}_{\delta=1}(Q(s_i, a_i; \theta) - y_i)]$",
        color=TEXT, fontsize=11.5, ha="center", va="center"
    )
    ax_math.text(
        5.0, 0.45,
        r"Target Network Sync: $\theta^- \leftarrow \theta$ every $10{,}000$ gradient updates  ·  $\gamma = 0.99$  ·  batch $= 32$",
        color=TEAL, fontsize=9.2, ha="center", va="center"
    )

    return save_fig(fig, "chart_p2_protocol.png")


def make_p2_clocks() -> Path:
    """Page 18 bottom-left visual: Three Training Clocks & Schedule Timeline."""
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.2)
    ax.axis("off")

    ax.text(0.25, 2.85, "Our 5M Decision Schedule (1 Decision = 4 Nominal Raw Frames)",
            color=GOLD, fontsize=11.5, fontweight="bold")

    y = 1.65
    ax.plot([0.5, 9.5], [y, y], color=BORDER, lw=4.5, solid_capstyle="round")
    ax.plot([0.5, 1.35], [y, y], color=RED, lw=6.5, solid_capstyle="round")
    ax.plot([1.35, 3.2], [y, y], color=GOLD, lw=6.5, solid_capstyle="round")
    ax.plot([3.2, 6.35], [y, y], color=BLUE, lw=6.5, solid_capstyle="round")
    ax.plot([6.35, 9.5], [y, y], color=GREEN, lw=6.5, solid_capstyle="round")

    milestones = [
        (0.5, "0", "ε = 1.0", RED, 0.55),
        (1.35, "12.5k", "Warm-up\nends", RED, -0.68),
        (3.2, "250k", "ε → 0.10", GOLD, 0.55),
        (6.35, "2.5M", "Primary\nArchive", BLUE, -0.68),
        (9.5, "5.0M", "Matched\nExtension", GREEN, 0.55),
    ]
    for x, top_lbl, sub_lbl, col, dy in milestones:
        ax.add_patch(patches.Circle((x, y), 0.14, facecolor=col, edgecolor=BG, lw=1.8, zorder=5))
        ax.text(x, y + dy, f"{top_lbl}\n{sub_lbl}", color=col, fontsize=8.8,
                ha="center", va="center", fontweight="bold")

    ax.text(5.0, 0.22, "Target Sync: every 10k grad updates   ·   Replay Cap: 200k uint8   ·   Eval: 30 games (ε = 0.05, final ckpt)",
            color=MUTED, fontsize=8.7, ha="center")

    return save_fig(fig, "chart_p2_clocks.png")


def make_p3_1_ram() -> Path:
    """Page 23 left visual: uint8 vs float32 RAM & measured Peak RSS."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.6), gridspec_kw={"width_ratios": [1.0, 1.25]})
    fig.patch.set_facecolor(BG)

    ax1.set_facecolor(PANEL)
    bars1 = ax1.bar(["float32", "uint8"], [22.0, 5.6], color=[RED, GREEN], width=0.52, edgecolor="none")
    for b, v, c in zip(bars1, [22.0, 5.6], [RED, GREEN]):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.8, f"~{v:.1f} GB", color=c, ha="center", fontsize=11, fontweight="bold")
    ax1.annotate("~4× less\nRAM", xy=(1, 8.6), xytext=(0.56, 16.5), color=GOLD, fontsize=10.2, fontweight="bold", ha="center",
                 arrowprops=dict(arrowstyle="-|>", color=GOLD, lw=1.8))
    ax1.set_ylim(0, 26.5)
    ax1.set_title("200k Buffer Array", fontsize=11.5, fontweight="bold", color=TEXT, pad=8)
    ax1.set_ylabel("Host RAM (GB)", fontsize=9.5, color=MUTED)
    ax1.grid(axis="y", color=GRID, linestyle="--", alpha=0.5)
    ax1.set_axisbelow(True)
    for sp in ("top", "right"):
        ax1.spines[sp].set_visible(False)

    ax2.set_facecolor(PANEL)
    caps = ["50k", "100k", "200k"]
    rss = [2.32, 3.64, 6.35]
    bars2 = ax2.bar(caps, rss, color=[TEAL, BLUE, GREEN], width=0.52, edgecolor="none")
    for b, v in zip(bars2, rss):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.22, f"{v:.2f} GiB", color=TEXT, ha="center", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(0, 7.8)
    ax2.set_title("Measured Peak RSS", fontsize=11.5, fontweight="bold", color=TEXT, pad=8)
    ax2.set_ylabel("Peak RSS (GiB)", fontsize=9.5, color=MUTED)
    ax2.grid(axis="y", color=GRID, linestyle="--", alpha=0.5)
    ax2.set_axisbelow(True)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)

    fig.tight_layout(w_pad=1.6)
    return save_fig(fig, "chart_p3_1_ram.png")


def make_p3_1_tf32() -> Path:
    """Page 23 right visual: Fixed-Weight TF32 Replay Exact Match."""
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)

    backends = ["CPU\n(Reference)", "CUDA Default\n(TF32 ON)", "CUDA Fixed\n(TF32 OFF)"]
    matches = [4, 1, 4]
    colors = [SLATE, RED, GREEN]

    bars = ax.bar(backends, matches, color=colors, width=0.48, edgecolor="none")
    for b, v, c in zip(bars, matches, colors):
        lbl = f"{v} / 4 exact"
        ax.text(b.get_x() + b.get_width() / 2, v + 0.16, lbl, color=(MUTED if c == SLATE else c), ha="center", fontsize=12, fontweight="bold")

    ax.axhline(4, color=MUTED, linestyle=":", lw=1.2, alpha=0.7)
    ax.set_ylim(0, 4.9)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_ylabel("Exact Match Games (out of 4)", fontsize=10, color=MUTED)
    ax.set_title("Fixed-Weight Replay Audit (4 SHA-256 Verified Weights)", fontsize=11.5, fontweight="bold", color=TEXT, pad=10)
    ax.grid(axis="y", color=GRID, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    ax.text(1, 2.35, "TF32 drift\nbreaks replay!", color=RED, ha="center", fontsize=10, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#0F1115", edgecolor="none"))

    return save_fig(fig, "chart_p3_1_tf32.png")


def make_p3_2_qprobe(issue44: dict) -> Path:
    """Page 24 visual: Funnel + Donut (9/30 vs 21/30) + 95% CI vs 50% chance."""
    agree = int(issue44["q_higher_for_winning_action"])
    total = int(issue44["valid_pairs"])
    disagree = int(issue44["q_lower_for_winning_action"])
    rate = float(issue44["proportion_higher"]) * 100.0
    ci_lo, ci_hi = [x * 100.0 for x in issue44["cluster_bootstrap"]["interval"]]

    fig = plt.figure(figsize=(8.6, 5.4))
    fig.patch.set_facecolor(BG)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.85, 1.85], width_ratios=[1.1, 1.2], hspace=0.38, wspace=0.25)

    ax_top = fig.add_subplot(gs[0, :])
    ax_top.set_facecolor(BG)
    ax_top.set_xlim(0, 10)
    ax_top.set_ylim(0, 1.5)
    ax_top.axis("off")

    steps = [
        (0.2, 2.6, "64 Opening\nFamilies", BLUE),
        (3.6, 2.6, "256 Unique\nState Forks", TEAL),
        (7.0, 2.8, "30 Valid Pairs\n(UP vs DOWN)", GOLD),
    ]
    for x, w, txt, col in steps:
        ax_top.plot([x + 0.15, x + w - 0.15], [0.22, 0.22], color=col, lw=2.0)
        ax_top.text(x + w / 2, 0.72, txt, color=col, ha="center", va="center", fontsize=11, fontweight="bold")
    for x1, x2 in [(2.88, 3.52), (6.28, 6.92)]:
        ax_top.annotate("", xy=(x2, 0.72), xytext=(x1, 0.72),
                        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=2.2))

    ax_pie = fig.add_subplot(gs[1, 0])
    ax_pie.set_facecolor(BG)
    ax_pie.pie(
        [agree, disagree],
        colors=[GREEN, RED],
        startangle=90,
        counterclock=False,
        wedgeprops=dict(width=0.36, edgecolor=BG, linewidth=2.5),
    )
    ax_pie.text(0, 0.08, f"{rate:.0f}%", color=RED, ha="center", va="center", fontsize=26, fontweight="bold")
    ax_pie.text(0, -0.22, f"{agree}/{total} higher", color=MUTED, ha="center", va="center", fontsize=9.2, fontweight="bold")
    ax_pie.set_title("Winning Action Ranked Higher?", fontsize=12, fontweight="bold", color=TEXT, pad=4)

    ax_ci = fig.add_subplot(gs[1, 1])
    ax_ci.set_facecolor(PANEL)
    ax_ci.axvline(50.0, color=GOLD, linestyle="--", lw=1.8, label="50% Chance")
    ax_ci.errorbar(rate, 0.5, xerr=[[rate - ci_lo], [ci_hi - rate]], fmt="o",
                   color=RED, ecolor=RED, markersize=11, elinewidth=3.2, capsize=8)
    ax_ci.text(rate, 0.68, f"{rate:.1f}%", color=RED, ha="center", fontsize=13, fontweight="bold")
    ax_ci.text(25.5, 0.25, f"95% CI: [{ci_lo:.1f}%, {ci_hi:.1f}%]", color=TEXT, ha="center", fontsize=9.8)
    ax_ci.text(51.5, 0.86, "50% chance", color=GOLD, ha="left", fontsize=9.8, fontweight="bold")
    ax_ci.set_xlim(0, 72)
    ax_ci.set_ylim(0, 1.0)
    ax_ci.set_yticks([])
    ax_ci.set_xlabel("Agreement Rate (%)", fontsize=10.5, color=MUTED)
    ax_ci.set_title("Family-Cluster Bootstrap 95% CI", fontsize=12, fontweight="bold", color=TEXT, pad=8)
    ax_ci.grid(axis="x", color=GRID, linestyle="--", alpha=0.5)
    for sp in ("top", "right", "left"):
        ax_ci.spines[sp].set_visible(False)

    return save_fig(fig, "chart_p3_2_qprobe.png")


def make_p4_1_winrates(outcomes: list[dict]) -> Path:
    """Page 35 hero chart: Grouped Win Rates with 95% CI error bars across Targets 1–3."""
    lookup = {(int(r["target"]), r["arm"]): r for r in outcomes}
    arms = [
        ("ordinary", "Ordinary", SLATE),
        ("random", "Random-assisted", BLUE),
        ("hc", "Indago-assisted", GREEN),
        ("ordinary-cost-hc", "Ord (Indago-cost)", GOLD),
    ]

    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)

    x = np.arange(3)
    width = 0.19
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]

    ax.axhline(88.0, color=GOLD, linestyle="--", lw=1.8, zorder=2, label="Unchanged Student Baseline (88.0%)")
    ax.axhline(50.0, color=RED, linestyle=":", lw=1.4, alpha=0.75, zorder=2, label="50% Parity Line")

    for (arm_key, arm_lbl, col), off in zip(arms, offsets):
        vals, err_lo, err_hi = [], [], []
        for t in (1, 2, 3):
            r = lookup[(t, arm_key)]
            wr = float(r["win_rate"]) * 100.0
            lo, hi = [v * 100.0 for v in ast.literal_eval(r["crossed_95"])]
            vals.append(wr)
            err_lo.append(wr - lo)
            err_hi.append(hi - wr)
        bars = ax.bar(x + off, vals, width=width * 0.92, color=col, alpha=0.90,
                      edgecolor=BG, lw=0.8, label=arm_lbl, zorder=3)
        ax.errorbar(x + off, vals, yerr=[err_lo, err_hi], fmt="none",
                    ecolor=TEXT, elinewidth=1.4, capsize=3.5, zorder=4)
        for b, v, eh in zip(bars, vals, err_hi):
            ax.text(b.get_x() + b.get_width() / 2, min(v + eh + 0.8, 102.2),
                    f"{v:.1f}%", color=(MUTED if col == SLATE else col), ha="center", va="bottom", fontsize=8.7, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(["Target 1\n(Seed 1 · 5M)", "Target 2\n(Seed 2 · 5M)", "Target 3\n(Seed 3 · 5M)"],
                       fontsize=11.5, fontweight="bold")
    ax.set_ylim(45, 106)
    ax.set_ylabel("Two-Player Complete-Match Win Rate (%)", fontsize=11, color=MUTED)
    ax.set_title("Complete-Match Win Rates & 95% Crossed-Bootstrap CIs (300 Games / Bar)",
                 fontsize=13, fontweight="bold", color=TEXT, pad=12)
    ax.grid(axis="y", color=GRID, linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    ax.legend(loc="lower right", ncol=2, frameon=True, facecolor="#151921", edgecolor=BORDER,
              fontsize=9.2, labelcolor=TEXT)

    return save_fig(fig, "chart_p4_1_winrates.png")


def make_p4_2_forest(contrasts: list[dict]) -> Path:
    """Page 36 left hero chart: Equal-Cost Forest Plot (Assisted - Equal-Cost Ordinary, pp)."""
    lookup = {(int(r["target"]), r["comparison"]): r for r in contrasts}
    rows = [
        ("Indago − Ord (T1)", 1, "hc minus ordinary-cost-hc", TEAL),
        ("Indago − Ord (T2)", 2, "hc minus ordinary-cost-hc", TEAL),
        ("Indago − Ord (T3)", 3, "hc minus ordinary-cost-hc", TEAL),
        ("Random − Ord (T1)", 1, "random minus ordinary-cost-random", BLUE),
        ("Random − Ord (T2)", 2, "random minus ordinary-cost-random", GOLD),
        ("Random − Ord (T3)", 3, "random minus ordinary-cost-random", BLUE),
    ]

    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)

    ax.axvline(0.0, color=RED, linestyle="--", lw=2.0, zorder=2)
    ax.text(0.4, 5.45, "0 pp Reference", color=RED, fontsize=9.5, fontweight="bold")

    y_pos = np.arange(len(rows))[::-1]
    for y, (lbl, t, comp, col) in zip(y_pos, rows):
        r = lookup[(t, comp)]
        d = float(r["difference"]) * 100.0
        lo, hi = [v * 100.0 for v in ast.literal_eval(r["crossed_95"])]
        ax.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt="o", color=col, ecolor=col,
                    markersize=9.5, elinewidth=2.8, capsize=5.5, zorder=4)
        ax.text(hi + 0.7, y, f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]", color=col,
                va="center", ha="left", fontsize=9.8, fontweight="bold", family="Consolas")

    ax.axhline(2.5, color=BORDER, linestyle=":", lw=1.2)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows], fontsize=10.8, fontweight="bold")
    ax.set_xlim(-13.5, 31.0)
    ax.set_ylim(-0.6, 5.85)
    ax.set_xlabel("Win-Rate Difference vs. Equal-Frame Ordinary (percentage points)", fontsize=10, color=MUTED)
    ax.set_title("Equal-Emulator-Frame Contrasts (95% Bootstrap CI)", fontsize=12.5, fontweight="bold", color=TEXT, pad=10)
    ax.grid(axis="x", color=GRID, linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    return save_fig(fig, "chart_p4_2_forest.png")


def make_p4_2_concentration() -> Path:
    """Page 36 right visual: 574/576 (99.7%) agreement gauge + macro diversity bar."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.8, 5.2), gridspec_kw={"height_ratios": [1.0, 1.35]})
    fig.patch.set_facecolor(BG)

    ax1.set_facecolor(PANEL)
    ax1.barh([0], [574 / 576 * 100], color=RED, height=0.45, edgecolor="none")
    ax1.barh([0], [2 / 576 * 100], left=[574 / 576 * 100], color=GREEN, height=0.45)
    ax1.text(50, 0, "574 / 576  (99.7% Identical Picks)", color=BG, ha="center", va="center",
             fontsize=11.5, fontweight="bold")
    ax1.set_xlim(0, 100)
    ax1.set_ylim(-0.55, 0.55)
    ax1.set_yticks([])
    ax1.set_xlabel("Sampling vs. Hill Climbing Agreement (%)", fontsize=9.5, color=MUTED)
    ax1.set_title("Search Concentration Across Paired Decisions", fontsize=11.8, fontweight="bold", color=TEXT, pad=8)
    for sp in ("top", "right", "left"):
        ax1.spines[sp].set_visible(False)

    ax2.set_facecolor(PANEL)
    methods = ["Guided Search\n(Sampling / HC)", "Random Search\n(Uniform)"]
    y = np.arange(2)
    ax2.barh(y, [5, 28], color=[RED, BLUE], alpha=0.35, height=0.46)
    ax2.barh(y, [4, 3], left=[1, 25], color=[RED, BLUE], alpha=0.92, height=0.46, edgecolor="none")
    ax2.axvline(31, color=GOLD, linestyle="--", lw=1.6)
    ax2.text(30.4, 1.42, "31 legal macros total", color=GOLD, ha="right", fontsize=9.2, fontweight="bold")
    ax2.text(6.2, 0, "1–5 distinct macros", color=RED, va="center", fontsize=11, fontweight="bold")
    ax2.text(24.2, 1, "25–28 distinct", color=TEXT, va="center", ha="right", fontsize=11, fontweight="bold")

    ax2.set_yticks(y)
    ax2.set_yticklabels(methods, fontsize=10.5, fontweight="bold")
    ax2.set_xlim(0, 33)
    ax2.set_ylim(-0.5, 1.6)
    ax2.set_xlabel("Distinct Legal Macros Selected per Run", fontsize=9.8, color=MUTED)
    ax2.set_title("Why HC Has Almost No Headroom (31-Macro Collapse)", fontsize=11.5, fontweight="bold", color=TEXT, pad=8)
    ax2.grid(axis="x", color=GRID, linestyle="--", alpha=0.45)
    ax2.set_axisbelow(True)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)

    fig.tight_layout(h_pad=1.6)
    return save_fig(fig, "chart_p4_2_concentration.png")




def make_act5_winrates(outcomes: list[dict]) -> Path:
    """Act 5.1 presentation chart: Clean 3-arm win rates (no equal-cost spoiler yet)."""
    lookup = {(int(r["target"]), r["arm"]): r for r in outcomes}
    arms = [
        ("ordinary", "Ordinary Learning", SLATE),
        ("random", "Random-Assisted", BLUE),
        ("hc", "Indago-Assisted", GREEN),
    ]

    fig, ax = plt.subplots(figsize=(9.8, 6.2))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)

    x = np.arange(3)
    width = 0.24
    offsets = [-width, 0.0, width]

    ax.axhline(88.0, color=GOLD, linestyle="--", lw=2.0, zorder=5, label="Unchanged Student (88.0%)")
    ax.axhline(50.0, color=RED, linestyle=":", lw=1.5, alpha=0.75, zorder=2)
    ax.text(-0.46, 51.2, "50% Parity", color=RED, ha="left", va="bottom",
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
    ax.set_xticklabels(["Target 1\n(5M Seed 1)", "Target 2\n(5M Seed 2)", "Target 3\n(5M Seed 3)"],
                       fontsize=12.5, fontweight="bold")
    ax.set_ylim(46, 108)
    ax.set_xlim(-0.52, 2.52)
    ax.set_ylabel("Complete-Match Win Rate (%)", fontsize=12.5, color=MUTED, labelpad=10)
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
        ("Indago vs. Equal-Frame Ord  (T1)", 1, "hc minus ordinary-cost-hc", GREEN, True),
        ("Indago vs. Equal-Frame Ord  (T2)", 2, "hc minus ordinary-cost-hc", GREEN, True),
        ("Indago vs. Equal-Frame Ord  (T3)", 3, "hc minus ordinary-cost-hc", GREEN, True),
        ("Random vs. Equal-Frame Ord  (T1)", 1, "random minus ordinary-cost-random", MUTED, False),
        ("Random vs. Equal-Frame Ord  (T2)", 2, "random minus ordinary-cost-random", GOLD, False),
        ("Random vs. Equal-Frame Ord  (T3)", 3, "random minus ordinary-cost-random", MUTED, False),
    ]

    fig, ax = plt.subplots(figsize=(10.2, 6.0))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)

    # Subtle highlight band around zero
    ax.axvspan(-0.3, 0.3, color=RED, alpha=0.14, zorder=1)
    ax.axvline(0.0, color=RED, linestyle="--", lw=2.4, zorder=2)
    ax.text(0.5, 5.58, "0 pp  Reference", color=RED, fontsize=11.5, fontweight="bold")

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
                va="center", ha="left", fontsize=11.2 if is_primary else 10.2,
                fontweight="bold" if is_primary else "normal",
                family="Consolas", alpha=alp)

    ax.axhline(2.5, color=BORDER, linestyle=":", lw=1.4)
    ax.text(-12.8, 2.66, "PRIMARY · INDAGO", color=GREEN, fontsize=9.5, fontweight="bold")
    ax.text(-12.8, 2.18, "REFERENCE · RANDOM", color=MUTED, fontsize=9.5, fontweight="bold")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows], fontsize=11.5, fontweight="bold")
    for tick, r in zip(ax.get_yticklabels(), rows):
        tick.set_color(TEXT if r[4] else MUTED)

    ax.set_xlim(-13.5, 33.5)
    ax.set_ylim(-0.65, 5.95)
    ax.set_xlabel("Win-Rate Difference vs. Equal-Frame Ordinary (percentage points, 95% CI)",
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
    ax1.text(49, 0, "574 / 576  Paired Decisions Identical  (99.7%)", color=BG, ha="center", va="center",
             fontsize=13.5, fontweight="bold")
    ax1.set_xlim(0, 100)
    ax1.set_ylim(-0.55, 0.55)
    ax1.set_yticks([])
    ax1.set_xlabel("Sampling vs. Hill Climbing Agreement (%)", fontsize=11.0, color=MUTED, labelpad=6)
    ax1.set_title("1 · Hill Climbing Rarely Differs from Plain Sampling", fontsize=13.5, fontweight="bold",
                  color=TEXT, loc="left", pad=10)
    for sp in ("top", "right", "left"):
        ax1.spines[sp].set_visible(False)

    # Bottom panel: Macro diversity range
    ax2.set_facecolor(PANEL)
    methods = ["Guided Search\n(Sampling / HC)", "Random Search\n(Uniform)"]
    y = np.arange(2)
    ax2.barh(y, [5, 28], color=[RED, BLUE], alpha=0.28, height=0.48)
    ax2.barh(y, [4, 3], left=[1, 25], color=[RED, BLUE], alpha=0.92, height=0.48, edgecolor="none")
    ax2.axvline(31, color=GOLD, linestyle="--", lw=2.0)
    ax2.text(30.4, 1.44, "Full space = 31 legal macros", color=GOLD, ha="right",
             fontsize=11.0, fontweight="bold")
    ax2.text(6.2, 0, "1–5 distinct macros  (locked onto same favorites)", color=RED,
             va="center", fontsize=12.0, fontweight="bold")
    ax2.text(24.0, 1, "25–28 distinct macros", color=TEXT,
             va="center", ha="right", fontsize=12.0, fontweight="bold")

    ax2.set_yticks(y)
    ax2.set_yticklabels(methods, fontsize=12.0, fontweight="bold")
    ax2.set_xlim(0, 33.5)
    ax2.set_ylim(-0.55, 1.65)
    ax2.set_xlabel("Distinct Legal Opening Macros Selected per Run", fontsize=11.0, color=MUTED, labelpad=8)
    ax2.set_title("2 · Random Search Already Covers Almost All 31 Macros", fontsize=13.5, fontweight="bold",
                  color=TEXT, loc="left", pad=10)
    ax2.grid(axis="x", color=GRID, linestyle="--", alpha=0.45)
    ax2.set_axisbelow(True)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)

    fig.tight_layout(h_pad=2.2)
    return save_fig(fig, "chart_act5_collapse.png")


def generate_all_charts() -> dict[str, Path]:
    issue44 = json.loads((REPO_ROOT / "docs/evidence/issue-44/summary.json").read_text(encoding="utf-8"))
    with (REPO_ROOT / "docs/evidence/issue-57/formal/analysis/outcomes.csv").open("r", encoding="utf-8", newline="") as f:
        outcomes = list(csv.DictReader(f))
    with (REPO_ROOT / "docs/evidence/issue-57/formal/analysis/contrasts.csv").open("r", encoding="utf-8", newline="") as f:
        contrasts = list(csv.DictReader(f))

    return {
        "p1_arena": make_p1_arena(),
        "p1_2_benchmark": make_p1_2_benchmark(),
        "p2_protocol": make_p2_protocol(),
        "p2_clocks": make_p2_clocks(),
        "p3_1_ram": make_p3_1_ram(),
        "p3_1_tf32": make_p3_1_tf32(),
        "p3_2_qprobe": make_p3_2_qprobe(issue44),
        "p4_1_winrates": make_p4_1_winrates(outcomes),
        "p4_2_forest": make_p4_2_forest(contrasts),
        "p4_2_concentration": make_p4_2_concentration(),
        "act5_winrates": make_act5_winrates(outcomes),
        "act5_equal_frame": make_act5_equal_frame(contrasts),
        "act5_collapse": make_act5_collapse(),
    }


if __name__ == "__main__":
    out = generate_all_charts()
    for k, p in out.items():
        print(f"{k}: {p} ({p.stat().st_size // 1024} KB)")
