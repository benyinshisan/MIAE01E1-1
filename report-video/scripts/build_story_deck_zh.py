"""Build the 38-slide Simplified Chinese Living Pong 3Blue1Brown Story Edition."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from lxml import etree
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
REPORT_DIR = REPO_ROOT / "report-video"
CACHE_DIR = REPORT_DIR / "cache_zh"
CHARTS_DIR = CACHE_DIR / "charts"
RENDERS_DIR = REPORT_DIR / "renders_zh"
OUT_DIR = REPORT_DIR / "renders"
FFMPEG_BIN = REPORT_DIR / "cache" / "bin"
FFMPEG = str(FFMPEG_BIN / ("ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"))
if not Path(FFMPEG).exists():
    FFMPEG = "ffmpeg"

TOTAL_PAGES = 38

# Borderless 3b1b Blackboard Palette
BG_DARK = RGBColor(0x0F, 0x11, 0x15)
C_TEXT = RGBColor(0xF1, 0xF5, 0xF9)
C_SOFT = RGBColor(0xDC, 0xE3, 0xEE)
C_MUTED = RGBColor(0x94, 0xA3, 0xB8)
C_FOOT = RGBColor(0x64, 0x74, 0x8B)
C_BORDER = RGBColor(0x26, 0x2B, 0x36)
C_CYAN = RGBColor(0x58, 0xC4, 0xDD)
C_GOLD = RGBColor(0xE5, 0xB5, 0x67)
C_GREEN = RGBColor(0x83, 0xC1, 0x67)
C_RED = RGBColor(0xE0, 0x6C, 0x75)

FONT_SERIF = "Noto Serif SC"
FONT_SANS = "Noto Sans SC"
FONT_MONO = "Noto Sans SC"

SLIDE_W = Inches(20.0)
SLIDE_H = Inches(11.25)
P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"


def set_bg(slide) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = BG_DARK


def add_line(slide, left: float, top: float, width: float, height: float, color: RGBColor) -> None:
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    sh.fill.solid()
    sh.fill.fore_color.rgb = color
    sh.line.fill.background()
    sh.shadow.inherit = False


def add_text(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    font_name: str = FONT_SANS,
    font_size: float = 20,
    color: RGBColor = C_TEXT,
    bold: bool = False,
    italic: bool = False,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    line_spacing: float = 1.24,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        run = p.add_run()
        run.text = line
        run.font.name = font_name
        run.font.size = Pt(font_size)
        run.font.color.rgb = color
        run.font.bold = bold
        run.font.italic = italic
    return tb


def add_header(slide, title: str, subtitle: str, accent: RGBColor = C_CYAN) -> None:
    add_text(slide, 0.8, 0.42, 18.4, 0.84, title, FONT_SERIF, 38, C_TEXT, bold=True, align=PP_ALIGN.CENTER)
    add_line(slide, 2.0, 1.32, 16.0, 0.016, C_BORDER)
    add_line(slide, 8.6, 1.31, 2.8, 0.036, accent)
    add_text(slide, 0.8, 1.44, 18.4, 0.48, subtitle, FONT_SANS, 18, C_MUTED, align=PP_ALIGN.CENTER)


def add_page_num(slide, page_num: int) -> None:
    add_text(slide, 18.35, 10.52, 1.35, 0.46, f"{page_num}/{TOTAL_PAGES}", FONT_MONO, 15.5, C_FOOT, bold=True, align=PP_ALIGN.RIGHT)


def add_picture_fitted(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float):
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    if ratio >= (max_w / max_h):
        w, h = max_w, max_w / ratio
        x, y = left, top + (max_h - h) / 2.0
    else:
        h, w = max_h, max_h * ratio
        x, y = left + (max_w - w) / 2.0, top
    return slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def add_stat_anchor(
    slide,
    left: float,
    top: float,
    width: float,
    big_num: str,
    label: str,
    sub: str,
    accent: RGBColor,
    num_size: float = 40,
) -> None:
    add_text(slide, left, top, width, 0.82, big_num, FONT_MONO, num_size, accent, bold=True, align=PP_ALIGN.CENTER)
    rw = min(2.4, width * 0.44)
    add_line(slide, left + (width - rw) / 2.0, top + 0.84, rw, 0.025, C_BORDER)
    add_text(slide, left, top + 0.94, width, 0.44, label, FONT_SERIF, 19.5, C_TEXT, bold=True, align=PP_ALIGN.CENTER)
    add_text(slide, left, top + 1.40, width, 0.52, sub, FONT_SANS, 14.5, C_MUTED, align=PP_ALIGN.CENTER)


def add_cue_block(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    kicker: str,
    body: str,
    accent: RGBColor,
    kicker_size: float = 20,
    body_size: float = 15.5,
) -> None:
    add_line(slide, left, top + 0.06, 0.055, height - 0.14, accent)
    add_text(slide, left + 0.24, top, width - 0.24, 0.46, kicker, FONT_SERIF, kicker_size, accent, bold=True)
    add_text(slide, left + 0.24, top + 0.48, width - 0.24, height - 0.48, body, FONT_SANS, body_size, C_SOFT, line_spacing=1.34)


# ---------------------------------------------------------------------------
# STATIC SLIDES (CHINESE): P1, P20, P35–P39
# ---------------------------------------------------------------------------

def build_p1_cover(slide) -> None:
    set_bg(slide)
    add_text(
        slide, 0.8, 0.68, 18.4, 1.05,
        "机器能否仅凭屏幕像素学会打 Pong？",
        FONT_SERIF, 46, C_TEXT, bold=True, align=PP_ALIGN.CENTER,
    )
    add_line(slide, 2.6, 1.82, 14.8, 0.016, C_BORDER)
    add_line(slide, 8.2, 1.81, 3.6, 0.038, C_CYAN)
    add_text(
        slide, 1.0, 1.98, 18.0, 0.52,
        "复现 Nature DQN、发现合法双人挑战者，并对 Indago 搜索进行等帧审计",
        FONT_SANS, 20.5, C_MUTED, align=PP_ALIGN.CENTER,
    )

    add_picture_fitted(slide, CHARTS_DIR / "chart_p1_arena.png", 1.1, 2.85, 17.8, 5.85)

    add_text(
        slide, 1.0, 9.15, 18.0, 0.45,
        "第一幕 像素→DQN    ·    第二幕 复现基准    ·    第三幕 因果异常    ·    第四幕 挑战者与 Indago    ·    第五幕 等帧反转",
        FONT_SANS, 15.5, C_CYAN, align=PP_ALIGN.CENTER,
    )
    add_text(
        slide, 1.0, 9.75, 18.0, 0.48,
        "黄俊皓  ·  沈坤龙  ·  陈博文     |     MIAE01 期末展示",
        FONT_SERIF, 18.5, C_MUTED, align=PP_ALIGN.CENTER,
    )


def build_p20_replication(slide) -> None:
    set_bg(slide)
    add_header(
        slide,
        "第二幕 · Nature DQN 单人复现总览",
        "主档与配对延展分别报告：同机 2.5M −14.50 → 5M +15.36，3/3 种子超越人类线",
        accent=C_GREEN,
    )

    add_picture_fitted(slide, CHARTS_DIR / "chart_p1_2_benchmark.png", 0.75, 2.15, 11.4, 7.65)

    add_stat_anchor(
        slide, 12.6, 2.35, 6.6,
        "+15.36", "5M 同机配对延展均分",
        "同机 2.5M −14.50 ± 0.64 → 5M +15.36 ± 4.61；增益 +29.86 ± 4.32",
        C_GREEN, num_size=44,
    )
    add_stat_anchor(
        slide, 12.6, 5.05, 6.6,
        "省 4× 内存", "200k uint8 经验回放池",
        "22.0 GB → 5.6 GB 主机内存 · 轻松适配学生级 GPU",
        C_CYAN, num_size=36,
    )
    add_stat_anchor(
        slide, 12.6, 7.65, 6.6,
        "4 / 4 复现", "数值可复现性验证",
        "关闭 CUDA TF32 后固定权重推理实现 4/4 完全一致回放",
        C_GOLD, num_size=36,
    )

    add_text(
        slide, 0.8, 10.48, 17.2, 0.45,
        "论文：50M frames / 每游戏独立模型（49 游戏）；本项目：2.5M / 5M decisions ≈ 10M / 20M 名义原始帧。",
        FONT_SANS, 12.5, C_FOOT,
    )


def build_challenger_bridge_static(slide) -> None:
    set_bg(slide)
    add_header(
        slide,
        "转折 · 训好冠军之后，为什么转向「挑战者」？",
        "单人基准已超越人类（+15.36）——与其继续堆步数刷分，不如换个视角检验冻结策略的真实边界",
        accent=C_GOLD,
    )

    col_w = 5.45
    xs = [0.95, 7.28, 13.60]
    top_y = 2.45
    col_h = 4.35

    add_cue_block(
        slide, xs[0], top_y, col_w, col_h,
        "01 · 基准饱和：单人刷分收益递减",
        "5M 步 Nature DQN 已稳定击败内置电脑（+15.36 vs 人类 +9.3）。\n\n"
        "继续拉长单人训练步数只是重复调参，难以回答更深的问题：智能体究竟是真正理解球路，还是记住了固定套路？",
        C_GREEN, kicker_size=21, body_size=16.5,
    )
    add_text(slide, 6.45, 4.15, 0.78, 0.70, "→", FONT_SERIF, 36, C_MUTED, bold=True, align=PP_ALIGN.CENTER)

    add_cue_block(
        slide, xs[1], top_y, col_w, col_h,
        "02 · 反常发现：球路相同，动作骤变",
        "将冠军权重冻结并放入双人对局后，我们发现了一个反直觉现象：\n\n"
        "在球的位置与轨迹完全相同的瞬间，仅微调左侧对手的合法走位，右侧 DQN 的决策就可能从 UP 骤变为 DOWN。",
        C_RED, kicker_size=21, body_size=16.5,
    )
    add_text(slide, 12.78, 4.15, 0.78, 0.70, "→", FONT_SERIF, 36, C_MUTED, bold=True, align=PP_ALIGN.CENTER)

    add_cue_block(
        slide, xs[2], top_y, col_w, col_h,
        "03 · 视角转换：设计合规「挑战者」",
        "因此我们彻底冻结 DQN 权重，转而站在对手视角构建严格守规的左侧「挑战者（Challenger）」：\n\n"
        "先做严格因果分叉审计，再引入 Indago 自动搜索它的薄弱开局。",
        C_CYAN, kicker_size=21, body_size=16.5,
    )

    add_line(slide, 2.2, 7.42, 15.6, 0.018, C_BORDER)
    add_line(slide, 8.4, 7.41, 3.2, 0.036, C_GOLD)
    add_text(
        slide, 1.2, 7.82, 17.6, 0.95,
        "核心研究问题：一个在单人基准超越人类的冻结 DQN，在合规对手的针对性试探下有多稳健？",
        FONT_SERIF, 24.5, C_TEXT, bold=True, align=PP_ALIGN.CENTER,
    )
    add_text(
        slide, 1.2, 8.95, 17.6, 0.55,
        "第三幕 因果异常验证    →    第四幕 挑战者与 Indago 适配    →    第五幕 等帧公平审计",
        FONT_SANS, 17.5, C_GOLD, bold=True, align=PP_ALIGN.CENTER,
    )
    add_text(
        slide, 0.8, 10.48, 17.2, 0.45,
        "承上启下：保持右侧 5M Nature DQN 权重完全冻结，将研究焦点转向可控、可审计的双人合规对抗。",
        FONT_SANS, 14.5, C_FOOT,
    )


def build_p35_act5_winrates(slide) -> None:
    set_bg(slide)
    add_header(
        slide,
        "第五幕 · 初看之下，Indago 的完整对局胜率很高",
        "针对 3 个冻结 5M DQN 冠军完成 4,500 场完整双人对局",
        accent=C_GREEN,
    )

    add_picture_fitted(slide, CHARTS_DIR / "chart_act5_winrates.png", 0.65, 2.15, 11.85, 7.85)

    add_stat_anchor(
        slide, 13.0, 2.35, 6.2,
        "88.7% – 97.7%", "Indago 辅助胜率",
        "T1 90.7% · T2 88.7% · T3 97.7%（每柱 300 局）",
        C_GREEN, num_size=34,
    )
    add_stat_anchor(
        slide, 13.0, 4.95, 6.2,
        "4,500 / 4,500", "全部自然完赛",
        "0 超时 · 0 左侧发球罚分 · 100 个封闭测试开局家族",
        C_CYAN, num_size=34,
    )
    add_stat_anchor(
        slide, 13.0, 7.55, 6.2,
        "88.0%", "未改学生原始基线",
        "零搜索时已大幅领先冻结 DQN —— 搜索到底多贡献了多少？",
        C_GOLD, num_size=38,
    )

    add_text(
        slide, 0.8, 10.48, 17.2, 0.45,
        "双人完整对局胜率 · 27 次训练 / 45 个冻结权重 × 100 开局家族 = 4,500 局（另加 600 局参考对照）。",
        FONT_SANS, 14.5, C_FOOT,
    )


def build_p36_act5_equal_frame(slide) -> None:
    set_bg(slide)
    add_header(
        slide,
        "第五幕 · 剧情反转：把每一帧模拟器成本算清楚",
        "等帧预算下，三个目标均未检出可靠净优势；置信区间跨零不等于证明效果为零",
        accent=C_GOLD,
    )

    add_picture_fitted(slide, CHARTS_DIR / "chart_act5_equal_frame.png", 0.65, 2.15, 12.15, 7.80)

    add_stat_anchor(
        slide, 13.15, 2.25, 6.1,
        "未检出净优势", "等帧预算下的 Indago 净增益",
        "+1.3、+1.0、+1.7 百分点 —— 三条 95% 区间全部跨零",
        C_GOLD, num_size=38,
    )
    add_cue_block(
        slide, 13.25, 4.75, 5.95, 1.50,
        "1 · 严格等帧核算",
        "延长普通学习至与「辅助训练 + 搜索」完全相同的总帧数（误差 ≤ 3 帧）。",
        C_CYAN, kicker_size=19, body_size=15,
    )
    add_cue_block(
        slide, 13.25, 6.45, 5.95, 1.50,
        "2 · 无可靠净优势",
        "全部 3 个目标的 95% 区间均跨 0；当前样本不足以证明稳定增益或效果等于零。",
        C_GREEN, kicker_size=19, body_size=15,
    )
    add_cue_block(
        slide, 13.25, 8.15, 5.95, 1.45,
        "3 · 透明记录单点离群值",
        "Random 在 T2 的 +9.7 pp 属未校正探索性离群值，未在 T1 / T3 复现。",
        C_MUTED, kicker_size=19, body_size=15,
    )

    add_text(
        slide, 0.8, 10.48, 17.2, 0.45,
        "累计审计 85,125,899 模拟器帧 · 基于 100 个开局家族的 95% 交叉自助法置信区间。",
        FONT_SANS, 14.5, C_FOOT,
    )


def build_p37_act5_collapse(slide) -> None:
    set_bg(slide)
    add_header(
        slide,
        "第五幕 · 为什么 Indago 没能进一步提速？",
        "在仅有 31 个合法开局宏的紧凑空间里，均匀随机采样几乎已覆盖全局",
        accent=C_RED,
    )

    add_picture_fitted(slide, CHARTS_DIR / "chart_act5_collapse.png", 0.65, 2.15, 11.75, 7.80)

    add_stat_anchor(
        slide, 12.95, 2.35, 6.25,
        "31", "合法开局宏总数",
        "空间足够小，随机搜索单轮即可覆盖 25–28 个不同宏",
        C_GOLD, num_size=46,
    )
    add_stat_anchor(
        slide, 12.95, 4.95, 6.25,
        "574 / 576", "采样与爬山完全一致 (99.7%)",
        "局部爬山（Hill Climbing）几乎没有额外改进空间",
        C_RED, num_size=38,
    )
    add_stat_anchor(
        slide, 12.95, 7.55, 6.25,
        "1 – 5", "引导搜索每轮选中的宏数量",
        "代理模型反复锁定在少数几个热门宏上，多样性坍缩",
        C_CYAN, num_size=42,
    )

    add_text(
        slide, 0.8, 10.48, 17.2, 0.45,
        "规模边界：单游戏 + 31 宏空间过于紧凑，更大搜索空间的表现留待后续工作验证。",
        FONT_SANS, 14.5, C_FOOT,
    )


def build_p38_act5_takeaway(slide) -> None:
    set_bg(slide)
    add_header(
        slide,
        "总结 · 超越单人基准高分",
        "从像素学习、合法对抗到诚实算帧的三条核心启示",
        accent=C_CYAN,
    )

    add_line(slide, 2.6, 2.45, 14.8, 0.018, C_BORDER)
    add_line(slide, 8.8, 2.44, 2.4, 0.036, C_GOLD)
    add_text(
        slide, 1.4, 2.82, 17.2, 2.15,
        "「高基准分只是第一幕。\n"
        "把冠军冻结，用合法挑战者去试探它，\n"
        "并且诚实地算清每一帧成本。」",
        FONT_SERIF, 31, C_TEXT, align=PP_ALIGN.CENTER, line_spacing=1.38,
    )
    add_line(slide, 2.6, 5.25, 14.8, 0.018, C_BORDER)

    add_cue_block(
        slide, 1.0, 5.95, 5.5, 3.35,
        "01 · 诚实对齐预算",
        "混合硬件主档 2.5M：−6.72；同机配对延展：−14.50 → +15.36（5M）。\n\n等帧下未检出 Indago 可靠净优势；区间跨零不证明零效果。",
        C_GREEN, kicker_size=21, body_size=15.5,
    )
    add_cue_block(
        slide, 7.25, 5.95, 5.5, 3.35,
        "02 · 验证因果与数值",
        "在 61–64 / 64 个开局家族中，球路尚未分化前，左拍合法移动即可改写冻结 DQN 的动作。\n\n固定权重推理中，关闭 TF32 恢复 4/4 精确回放。",
        C_RED, kicker_size=21, body_size=15.5,
    )
    add_cue_block(
        slide, 13.5, 5.95, 5.5, 3.35,
        "03 · 下一步方向",
        "将搜索空间从 31 个开局宏扩展到更丰富的多步动作序列。\n\n引入多样性感知采集策略，并始终坚持等帧对照评测。",
        C_GOLD, kicker_size=21, body_size=15.5,
    )


def build_p39_credits(slide) -> None:
    set_bg(slide)
    add_header(
        slide,
        "感谢聆听 · 欢迎提问",
        "MIAE01 机器学习编程与工具  ·  Atari Pong DQN 课程项目",
        accent=C_CYAN,
    )

    add_line(slide, 1.6, 2.75, 0.05, 3.80, C_CYAN)
    add_text(slide, 1.95, 2.72, 7.6, 0.50, "团队成员与分工", FONT_SERIF, 24, C_CYAN, bold=True)
    add_text(
        slide, 1.95, 3.38, 7.6, 3.30,
        "黄俊皓（2260032112）· 第一幕\n"
        "回放缓冲区与训练主循环\n"
        "跨模块测试与 Windows 独立验收\n\n"
        "沈坤龙（2260031685）· 第二至三幕\n"
        "Atari 环境、5M 延展训练与像素挑战者\n"
        "制作当前 38 页中英文动画 PPT\n\n"
        "陈博文（2260031814）· 第四至五幕\n"
        "QNetwork、Agent/Runner 与独立评估器\n"
        "因果与等帧实验、课程报告及 16 页初版 PPT",
        FONT_SANS, 15.5, C_SOFT, line_spacing=1.15,
    )

    add_line(slide, 10.6, 2.75, 0.05, 3.80, C_GOLD)
    add_text(slide, 10.95, 2.72, 7.8, 0.50, "参考文献与学术诚信声明", FONT_SERIF, 24, C_GOLD, bold=True)
    add_text(
        slide, 10.95, 3.38, 7.8, 3.30,
        "• Mnih et al., Nature 518 (2015) — Nature DQN\n"
        "• Biagiola & Tonella, ACM TOSEM (2024) — Indago\n"
        "• PyTorch · ALE-Py · Gymnasium · PettingZoo\n"
        "• 全部实验结果存于统一可复现 Pong 项目归档\n"
        "• AI 辅助文稿与可视化制作；全部数据由团队人工核验",
        FONT_SANS, 16.5, C_SOFT, line_spacing=1.42,
    )

    add_line(slide, 3.2, 7.45, 13.6, 0.016, C_BORDER)
    add_text(
        slide, 1.0, 7.95, 18.0, 0.85,
        "欢迎提问与交流",
        FONT_SERIF, 34, C_TEXT, bold=True, align=PP_ALIGN.CENTER,
    )
    add_text(
        slide, 1.0, 8.85, 18.0, 0.48,
        "备选讨论：DQN 核心公式 · Replay Buffer 内存优化 · 因果分叉流程 · Indago 等帧分析",
        FONT_SANS, 16.0, C_MUTED, align=PP_ALIGN.CENTER,
    )


# ---------------------------------------------------------------------------
# VIDEO EMBEDDING & LOSSLESS CONCAT
# ---------------------------------------------------------------------------

def extract_frame(mp4_path: Path, out_png: Path, end_frame: bool = False, seek: float | None = None) -> Path:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cmd = [FFMPEG, "-y"]
    if end_frame:
        cmd += ["-sseof", "-0.08"]
    elif seek is not None:
        cmd += ["-ss", f"{seek:.2f}"]
    cmd += ["-i", str(mp4_path), "-frames:v", "1", str(out_png)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out_png


def concat_mp4s(mp4_paths: list[Path], out_mp4: Path) -> Path:
    if len(mp4_paths) == 1:
        return mp4_paths[0]
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    list_file = out_mp4.with_suffix(".txt")
    list_file.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in mp4_paths) + "\n", encoding="utf-8")
    subprocess.run(
        [FFMPEG, "-y", "-f", "concat", "-safe", "0", "-i", str(list_file), "-c", "copy", str(out_mp4)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return out_mp4


def resolve_p21_montage() -> Path:
    """Use the coordinator's montage when available, otherwise a local placeholder."""
    real_mp4 = RENDERS_DIR / "p21_learning_montage_zh_1080p60.mp4"
    if real_mp4.exists():
        return real_mp4

    placeholder = REPORT_DIR / "cache" / "placeholder_p21.mp4"
    if not placeholder.exists():
        placeholder.parent.mkdir(parents=True, exist_ok=True)
        png = placeholder.with_suffix(".png")
        image = Image.new("RGB", (1920, 1080), (15, 17, 21))
        draw = ImageDraw.Draw(image)
        font_path = Path("C:/Windows/Fonts/NotoSansSC-VF.ttf")
        font = ImageFont.truetype(str(font_path), 92) if font_path.exists() else ImageFont.load_default()
        text = "P21 占位"
        box = draw.textbbox((0, 0), text, font=font)
        draw.text(((1920 - (box[2] - box[0])) / 2, (1080 - (box[3] - box[1])) / 2), text, font=font, fill=(241, 245, 249))
        image.save(png)
        subprocess.run(
            [
                FFMPEG, "-y", "-loop", "1", "-framerate", "30", "-i", str(png),
                "-t", "5", "-r", "30", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(placeholder),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    print(f"WARNING: P21 montage not found; using temporary placeholder: {placeholder}")
    return placeholder


def attach_autoplay(slide, movie_shape_id: int) -> None:
    for existing in slide._element.findall(f"{{{P_NS}}}timing"):
        slide._element.remove(existing)
    xml = (
        f'<p:timing xmlns:p="{P_NS}"><p:tnLst><p:par>'
        '<p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot">'
        '<p:childTnLst><p:video><p:cMediaNode vol="80000">'
        '<p:cTn id="2" fill="hold" display="0"><p:stCondLst><p:cond delay="0"/></p:stCondLst></p:cTn>'
        f'<p:tgtEl><p:spTgt spid="{movie_shape_id}"/></p:tgtEl>'
        '</p:cMediaNode></p:video></p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>'
    )
    slide._element.append(etree.fromstring(xml))


def embed_video(prs: Presentation, mp4_path: Path, poster_dir: Path, stem: str, page: list[int], backup: bool,
                poster_seek: float | None = None) -> None:
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(sl)
    if backup:
        png = extract_frame(mp4_path, poster_dir / f"end_{stem}.png", end_frame=True)
        sl.shapes.add_picture(str(png), 0, 0, width=SLIDE_W, height=SLIDE_H)
    else:
        png = extract_frame(mp4_path, poster_dir / f"start_{stem}.png", end_frame=False, seek=poster_seek)
        mv = sl.shapes.add_movie(str(mp4_path), 0, 0, width=SLIDE_W, height=SLIDE_H, poster_frame_image=str(png), mime_type="video/mp4")
        attach_autoplay(sl, mv.shape_id)
    add_page_num(sl, page[0])
    page[0] += 1


def add_anim_groups(prs: Presentation, scene: str, groups: list[list[int]], page: list[int], backup: bool) -> None:
    cfg = json.loads((CACHE_DIR / "slides" / f"{scene}.json").read_text(encoding="utf-8"))
    slides_meta = cfg["slides"]
    pdir = CACHE_DIR / "posters_story" / scene
    mdir = CACHE_DIR / "merged_story" / scene
    for idx, grp in enumerate(groups):
        mp4s = [CACHE_DIR / slides_meta[i]["file"] for i in grp]
        tag = f"s{idx+1:02d}_" + "-".join(str(i) for i in grp)
        clip = concat_mp4s(mp4s, mdir / f"{tag}.mp4")
        embed_video(prs, clip, pdir, tag, page, backup)


def build_story_deck(backup: bool = False) -> Presentation:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    blank = prs.slide_layouts[6]
    page = [1]

    def add_static(fn):
        sl = prs.slides.add_slide(blank)
        fn(sl)
        add_page_num(sl, page[0])
        page[0] += 1

    # Act 1 (P1–P19)
    add_static(build_p1_cover)                                                                                   # P1
    add_anim_groups(prs, "RLBasicsPong", [[i] for i in range(8)], page, backup)                                  # P2–P9
    add_anim_groups(prs, "DQNMechanism", [[i] for i in range(7)], page, backup)                                  # P10–P16
    embed_video(prs, RENDERS_DIR / "s14_3b1b_master_flow_1080p30.mp4", CACHE_DIR / "posters_story/code", "s14", page, backup)        # P17
    embed_video(prs, RENDERS_DIR / "s16_3b1b_replay_buffer_flow_1080p30.mp4", CACHE_DIR / "posters_story/code", "s16", page, backup) # P18
    embed_video(prs, RENDERS_DIR / "s15_3b1b_q_update_flow_1080p30.mp4", CACHE_DIR / "posters_story/code", "s15", page, backup)      # P19

    # Act 2 (P20–P21) + Challenger Transition Bridge (P22–P25, P24 embeds real 21:2 demo)
    add_static(build_p20_replication)                                                                            # P20
    embed_video(prs, resolve_p21_montage(), CACHE_DIR / "posters_story/code", "p21_montage", page, backup)        # P21
    add_anim_groups(prs, "ChallengerStoryBridge", [[0], [1]], page, backup)                                      # P22–P23
    embed_video(prs, RENDERS_DIR / "p24_challenger_21_2_zh_1080p30.mp4", CACHE_DIR / "posters_story/code", "p24_demo", page, backup, poster_seek=9.5) # P24
    add_anim_groups(prs, "ChallengerStoryBridge", [[3]], page, backup)                                           # P25

    # Act 3 (P26–P29)
    add_anim_groups(prs, "Act3LivingPongAnomaly", [[i] for i in range(4)], page, backup)                         # P26–P29

    # Act 4 (P30–P33)
    add_anim_groups(prs, "Act4LivingPongIndago", [[i] for i in range(4)], page, backup)                          # P30–P33

    # Act 5 and closing (P34–P38)
    add_static(build_p35_act5_winrates)                                                                          # P34
    add_static(build_p36_act5_equal_frame)                                                                       # P35
    add_static(build_p37_act5_collapse)                                                                          # P36
    add_static(build_p38_act5_takeaway)                                                                          # P37
    add_static(build_p39_credits)                                                                                # P38

    assert page[0] - 1 == TOTAL_PAGES, f"Expected {TOTAL_PAGES}, got {page[0] - 1}"
    return prs


def regenerate_static_charts() -> None:
    scripts_dir = str(Path(__file__).resolve().parent)
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    try:
        import generate_static_charts_zh as gsc
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        chart_python = shutil.which("python")
        if chart_python is None:
            raise RuntimeError("Matplotlib is unavailable in both the Manim venv and system Python") from exc
        print(f"Matplotlib is not in the Manim venv; regenerating charts with: {chart_python}")
        subprocess.run([chart_python, str(REPORT_DIR / "scripts" / "generate_static_charts_zh.py")], check=True)
    else:
        gsc.generate_all_charts()


def main() -> None:
    regenerate_static_charts()
    soffice = shutil.which("soffice")
    pdftoppm = shutil.which("pdftoppm")

    # 1. Keep the seven-static-slide QA deck; PDF conversion is optional locally.
    qa_dir = CACHE_DIR / "qa_story"
    qa_dir.mkdir(parents=True, exist_ok=True)
    for f in qa_dir.glob("story-*.png"):
        f.unlink()
    prs_qa = Presentation()
    prs_qa.slide_width = SLIDE_W
    prs_qa.slide_height = SLIDE_H
    for pnum, fn in [
        (1, build_p1_cover),
        (20, build_p20_replication),
        (34, build_p35_act5_winrates),
        (35, build_p36_act5_equal_frame),
        (36, build_p37_act5_collapse),
        (37, build_p38_act5_takeaway),
        (38, build_p39_credits),
    ]:
        sl = prs_qa.slides.add_slide(prs_qa.slide_layouts[6])
        fn(sl)
        add_page_num(sl, pnum)
    qa_pptx = qa_dir / "story_7_static_zh.pptx"
    prs_qa.save(str(qa_pptx))
    if soffice and pdftoppm:
        subprocess.run([soffice, "--headless", "--convert-to", "pdf", "--outdir", str(qa_dir), str(qa_pptx)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run([pdftoppm, "-png", "-r", "120", str(qa_dir / "story_7_static_zh.pdf"), str(qa_dir / "story")], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        print("WARNING: soffice/pdftoppm unavailable; skipped static-QA PDF rendering (chart PNGs are available).")

    # 2. Full 38-slide interactive Chinese PPTX.
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_pptx = OUT_DIR / "MIAE01-Final-Presentation-LivingPong-38step-ZH.pptx"
    prs_main = build_story_deck(backup=False)
    prs_main.save(str(out_pptx))
    print(f"Saved 38-slide Chinese PPTX: {out_pptx} ({out_pptx.stat().st_size / (1024*1024):.2f} MB)")

    # 3. Backup PDF is optional because LibreOffice is not installed on this machine.
    if soffice:
        bk_pptx = CACHE_DIR / "MIAE01-Final-Presentation-LivingPong-38step-ZH-Backup.pptx"
        prs_bk = build_story_deck(backup=True)
        prs_bk.save(str(bk_pptx))
        subprocess.run([soffice, "--headless", "--convert-to", "pdf", "--outdir", str(OUT_DIR), str(bk_pptx)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        out_pdf = OUT_DIR / "MIAE01-Final-Presentation-LivingPong-38step-ZH-Backup.pdf"
        print(f"Saved 38-slide Chinese Backup PDF: {out_pdf} ({out_pdf.stat().st_size / (1024*1024):.2f} MB)")
    else:
        print("WARNING: soffice unavailable; skipped the backup PPTX/PDF build.")


if __name__ == "__main__":
    main()
