"""Editable, shared bilingual benchmark chart for the story deck."""

from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN


# Score, SD, palette colour, and localized labels share one record per result.
RESULTS = (
    (18.9, 1.3, "58C4DD", ("Published Nature DQN", "50M reported frames · best checkpoint"),
     ("论文 Nature DQN", "论文报告 5,000 万帧 · 最佳权重")),
    (15.36, 4.61, "83C167", ("5M paired endpoint", "Same RTX 4070 Ti SUPER"),
     ("500 万步 · 配对终点", "同一台 RTX 4070 Ti SUPER")),
    (9.3, None, "E5B567", ("Human tester", "Published reference"),
     ("人类测试者", "论文参考分数")),
    (-6.72, 13.17, "E06C75", ("2.5M primary cohort", "Mixed hardware · 3 seeds"),
     ("250 万步 · 主档", "混合硬件 · 3 个种子")),
    (-14.50, 0.64, "55975F", ("2.5M paired starting point", "Same RTX 4070 Ti SUPER"),
     ("250 万步 · 配对起点", "同一台 RTX 4070 Ti SUPER")),
    (-20.7, None, "657890", ("Random policy", "Published reference"),
     ("随机策略", "论文参考分数")),
)

COPY = {
    "en": (
        "Single-player Atari Pong score (−21 to +21)",
        "Paired gain: +29.86 ± 4.32 points · All 3 seeds exceeded the human reference at 5M.",
        "Mixed-hardware primary cohort is separate. Error bars show SD across project seeds or published evaluation games.",
        "Paper: 50M frames, 49 game-specific models · Project: 2.5M/5M decisions ≈ 10M/20M nominal raw frames",
        "Fixed-weight replay: 4/4 exact with CUDA TF32 off.",
    ),
    "zh": (
        "单人 Atari Pong 得分（−21 至 +21）",
        "同机配对提升 +29.86 ± 4.32 分，5M 时 3 个种子均超过人类参考线。",
        "混合硬件主档单独统计。误差条为标准差，项目数据按种子统计，论文数据按评估局统计。",
        "论文：5,000 万帧、49 个独立游戏模型 · 本项目：250 万 / 500 万决策步，约合 1,000 万 / 2,000 万名义原始帧",
        "固定权重推理：关闭 CUDA TF32 后，4/4 次精确回放。",
    ),
}


def draw_replication_chart(slide, *, locale, add_text, add_line, sans):
    label_index = {"en": 3, "zh": 4}[locale]
    axis_title, paired_result, cohorts, clock, replay = COPY[locale]
    foreground = RGBColor.from_string("F1F5F9")
    muted = RGBColor.from_string("A6B5C8")
    grid = RGBColor.from_string("26303F")
    zero = RGBColor.from_string("738198")
    mono = "Consolas"

    plot_left, plot_right = 6.05, 18.75
    domain_min, domain_max = -24, 24

    def score_x(score):
        return plot_left + (score - domain_min) / (domain_max - domain_min) * (plot_right - plot_left)

    def number(value, sd):
        if sd is None or (value, sd) == (18.9, 1.3):
            precision = 1
        else:
            precision = 2
        score_text = format(value, f"+.{precision}f").replace("-", "−")
        return score_text if sd is None else f"{score_text} ± {sd:.{precision}f}"

    for tick in (-20, -10, 0, 10, 20):
        x = score_x(tick)
        axis_color = zero if tick == 0 else grid
        add_line(slide, x, 2.17, 0.018, 5.60, axis_color)
        tick_text = str(tick).replace("-", "−") if tick <= 0 else f"+{tick}"
        add_text(slide, x - 0.35, 7.85, 0.70, 0.30, tick_text, mono, 13, muted, align=PP_ALIGN.CENTER)

    for row, record in enumerate(sorted(RESULTS, key=lambda item: item[0], reverse=True)):
        value, sd, color = record[:3]
        name, detail = record[label_index]
        accent = RGBColor.from_string(color)
        y = 2.15 + 0.94 * row
        x_end, x_zero = score_x(value), score_x(0)
        bar_top = y + 0.37
        add_text(slide, 1.22, y, 4.62, 0.38, name, sans, 19, foreground, bold=True)
        add_text(slide, 1.22, y + 0.41, 4.62, 0.31, detail, sans, 14, muted)
        add_line(slide, min(x_zero, x_end), bar_top, abs(x_end - x_zero), 0.25, accent)

        if sd is not None:
            low, high = score_x(value - sd), score_x(value + sd)
            center = bar_top + 0.118
            add_line(slide, low, center, high - low, 0.014, foreground)
            for x in (low, high):
                add_line(slide, x, center - 0.08, 0.014, 0.17, foreground)

        value_x = min(plot_right - 2.12, max(plot_left, x_end - 1.06))
        add_text(slide, value_x, y - 0.01, 2.12, 0.34, number(value, sd), mono, 16, foreground, bold=True, align=PP_ALIGN.CENTER)

    add_text(slide, plot_left, 8.23, plot_right - plot_left, 0.34, axis_title, sans, 15, muted, align=PP_ALIGN.CENTER)
    add_line(slide, 1.22, 8.76, 17.53, 0.014, grid)
    add_text(slide, 1.22, 8.94, 17.53, 0.38, paired_result, sans, 18, RGBColor.from_string("83C167"), bold=True)
    add_text(slide, 1.22, 9.39, 17.53, 0.30, cohorts, sans, 14, muted)
    add_text(slide, 1.22, 9.85, 12.95, 0.42, clock, sans, 12.5, muted)
    add_text(slide, 14.30, 9.85, 4.45, 0.42, replay, sans, 12.5, muted, align=PP_ALIGN.RIGHT)
