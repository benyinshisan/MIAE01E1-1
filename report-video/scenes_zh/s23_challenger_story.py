"""Transition · Challenger Story Bridge (4 manim-slides animated pages, ZH).

Theme 1 Borderless 3b1b Blackboard (#0F1115):
  Click 1 (P25): DQN beats built-in Pong AI -> Freeze DQN -> Introduce Challenger (Metric 1: Challenger > Frozen DQN)
  Click 2 (P26): Challenger training pipeline (RGB tracker demos -> 24-dim pixel geometry -> 24->64->64->6 BC classifier)
  Click 3 (P27): Victory over Frozen DQN (258/300 = 86.0%, 21:2 max-margin win) -> Discovering opponent perturbation anomaly
  Click 4 (P28): Metric Upgrade (min Frozen DQN Score) -> Targeted Challenger training & bridge to Act 3 Causal + Act 4 Indago
"""
from __future__ import annotations

import numpy as np
from manim import *
from manim_slides import Slide

BG_COLOR = "#0F1115"
COURT_BG = "#141821"
COURT_BD = "#2B3140"
C_TEXT = "#F1F5F9"
C_SOFT = "#DCE3EE"
C_MUTED = "#94A3B8"
C_DIM = "#475569"
C_CYAN = "#58C4DD"
C_GOLD = "#E5B567"
C_GREEN = "#83C167"
C_CORAL = "#E06C75"
C_PURPLE = "#B084EB"

SERIF = "Noto Serif CJK SC"
SANS = "Noto Sans CJK SC"
MONO = "Noto Sans Mono CJK SC"


def _make_header(title_markup: str, accent: str) -> tuple[VGroup, Line, Line]:
    t = MarkupText(title_markup, font=SERIF, font_size=28.0, color=C_TEXT).move_to([0.0, 3.45, 0.0])
    r_bg = Line([-5.8, 3.04, 0], [5.8, 3.04, 0], color=COURT_BD, stroke_width=1.0)
    r_hi = Line([-1.5, 3.04, 0], [1.5, 3.04, 0], color=accent, stroke_width=2.4)
    return t, r_bg, r_hi


class ChallengerStoryBridge(Slide):
    def construct(self):
        self.camera.background_color = ManimColor(BG_COLOR)

        # ==================================================================
        # CLICK 1 (P25): DQN Beats Built-in AI -> Freeze DQN -> Challenger
        # ==================================================================
        title, r_bg, r_hi = _make_header(
            "转折 1 · 击败自带基准之后，为何训练<span foreground='#58C4DD'>挑战者</span>？",
            C_CYAN,
        )

        # Left: Pong Court showing DQN defeating built-in AI, then freezing & swapping left opponent
        cc = np.array([-3.35, 0.05, 0.0])
        cw, ch = 5.8, 3.55
        court_box = Rectangle(
            width=cw, height=ch, fill_color=COURT_BG, fill_opacity=0.96,
            stroke_color=COURT_BD, stroke_width=1.4,
        ).move_to(cc)
        net = DashedLine(
            cc + UP * (ch / 2 - 0.14), cc + DOWN * (ch / 2 - 0.14),
            dash_length=0.12, color=COURT_BD, stroke_width=1.2,
        )
        l_pad = Rectangle(width=0.13, height=0.64, fill_color=C_MUTED, fill_opacity=0.90, stroke_width=0).move_to(
            cc + np.array([-cw / 2 + 0.34, 0.25, 0.0])
        )
        r_pad = Rectangle(width=0.13, height=0.64, fill_color=C_GREEN, fill_opacity=0.98, stroke_width=0).move_to(
            cc + np.array([cw / 2 - 0.34, -0.25, 0.0])
        )
        ball = Dot(cc + np.array([1.8, -0.25, 0.0]), radius=0.09, color=C_GOLD)

        lbl_left = Text("左侧：自带默认程序", font=SANS, font_size=12.5, weight=BOLD, color=C_MUTED).next_to(
            court_box, UP, buff=0.14
        ).align_to(court_box, LEFT)
        lbl_right = Text("右侧：5M DQN (+15.36)", font=SANS, font_size=12.5, weight=BOLD, color=C_GREEN).next_to(
            court_box, UP, buff=0.14
        ).align_to(court_box, RIGHT)
        court_cap = Text("单人自带程序（规则/线性默认对手）已被稳定击败", font=SANS, font_size=12.5, color=C_MUTED).next_to(
            court_box, DOWN, buff=0.18
        )

        # Right side: Story motivation + Metric 1 card
        p1_head = Text("视角转换：从「继续刷分」到「攻防对抗」", font=SERIF, font_size=19.0, weight=BOLD, color=C_GOLD).move_to(
            [3.25, 1.85, 0.0]
        )
        b1 = MarkupText(
            "• 5M DQN 已轻松战胜 Pong 自带默认程序（+15.36）\n"
            "• 继续在单人环境刷分边际收益低，难验真实鲁棒性\n"
            "• 新思路：<span foreground='#58C4DD'><b>彻底冻结右侧 DQN</b></span>，在左侧训练合规挑战者",
            font=SANS, font_size=14.0, color=C_SOFT, line_spacing=1.35,
        ).next_to(p1_head, DOWN, buff=0.32).align_to(p1_head, LEFT)
        if b1.width > 6.1:
            b1.scale_to_fit_width(6.1)
        b1.align_to(p1_head, LEFT)

        metric1_title = Text("阶段 1 评价指标 · 击败冻结 DQN", font=SERIF, font_size=16.0, weight=BOLD, color=C_CYAN)
        metric1_eq = MarkupText(
            "<span foreground='#58C4DD'><b>Score(挑战者)</b></span>  &gt;  <span foreground='#83C167'><b>Score(冻结 DQN)</b></span>",
            font=MONO, font_size=16.5, color=C_TEXT,
        )
        metric1_sub = Text("完整双人对局自然完赛 · 0 超时 · 0 发球罚分", font=SANS, font_size=12.5, color=C_MUTED)
        m1_inner = VGroup(metric1_title, metric1_eq, metric1_sub).arrange(DOWN, buff=0.14)
        m1_box = SurroundingRectangle(
            m1_inner, color=C_CYAN, buff=0.22, stroke_width=1.6,
            fill_color=COURT_BG, fill_opacity=0.80, corner_radius=0.10,
        )
        m1_card = VGroup(m1_box, m1_inner).move_to([3.25, -1.05, 0.0])

        self.play(
            Write(title, run_time=0.65), Create(r_bg, run_time=0.45), Create(r_hi, run_time=0.45),
            FadeIn(court_box, net, l_pad, r_pad, ball, lbl_left, lbl_right, court_cap, run_time=0.50),
        )
        # DQN fires winning shot past built-in AI
        self.play(
            ball.animate.move_to(cc + np.array([-cw / 2 - 0.12, -0.75, 0.0])),
            l_pad.animate.move_to(cc + np.array([-cw / 2 + 0.34, 0.55, 0.0])),
            run_time=0.70, rate_func=linear,
        )
        # Freeze DQN on the right & morph Left Built-in AI into Challenger
        freeze_box = SurroundingRectangle(r_pad, color=C_CYAN, buff=0.10, stroke_width=2.0, corner_radius=0.04)
        freeze_tag = Text("权重冻结", font=SANS, font_size=11.0, weight=BOLD, color=C_CYAN).next_to(freeze_box, LEFT, buff=0.10)
        lbl_left_new = Text("左侧：合规挑战者 (Challenger)", font=SANS, font_size=12.5, weight=BOLD, color=C_CYAN).move_to(
            lbl_left
        ).align_to(court_box, LEFT)
        court_cap_new = Text("冻结右侧 5M DQN，在双人赛场训练左侧合规挑战者", font=SANS, font_size=12.5, color=C_CYAN).move_to(court_cap)

        self.play(
            Create(freeze_box, run_time=0.45),
            FadeIn(freeze_tag, shift=LEFT * 0.08, run_time=0.40),
            l_pad.animate.set_fill(C_CYAN).move_to(cc + np.array([-cw / 2 + 0.34, 0.0, 0.0])),
            Transform(lbl_left, lbl_left_new),
            Transform(court_cap, court_cap_new),
            run_time=0.65,
        )
        self.play(
            FadeIn(p1_head, shift=UP * 0.10, run_time=0.45),
            FadeIn(b1, shift=UP * 0.08, run_time=0.55),
        )
        self.play(FadeIn(m1_card, shift=UP * 0.12, run_time=0.55))
        self.play(Circumscribe(metric1_eq, color=C_GOLD, buff=0.06, run_time=0.75))
        self.next_slide()

        # ==================================================================
        # CLICK 2 (P26): How the Challenger Is Trained (Repository Method)
        # ==================================================================
        s1_stage = VGroup(
            court_box, net, l_pad, r_pad, ball, lbl_left, lbl_right, court_cap,
            freeze_box, freeze_tag, p1_head, b1, m1_card,
        )
        t2, r_bg2, r_hi2 = _make_header(
            "转折 2 · 挑战者训练方法：<span foreground='#58C4DD'>行为克隆</span> + <span foreground='#E5B567'>像素几何</span>",
            C_GOLD,
        )

        def _pipe_card(step_tag: str, head: str, body: str, col: str, w: float = 2.75, h: float = 2.65) -> VGroup:
            box = RoundedRectangle(
                corner_radius=0.10, width=w, height=h,
                stroke_color=col, stroke_width=1.8, fill_color=COURT_BG, fill_opacity=0.88,
            )
            st = Text(step_tag, font=MONO, font_size=11.5, weight=BOLD, color=col)
            hd = Text(head, font=SERIF, font_size=16.5, weight=BOLD, color=C_TEXT)
            bd = Text(body, font=SANS, font_size=12.2, color=C_SOFT, line_spacing=1.28)
            inner = VGroup(st, hd, bd).arrange(DOWN, buff=0.16)
            if inner.width > w - 0.28:
                inner.scale_to_fit_width(w - 0.28)
            inner.move_to(box.get_center())
            return VGroup(box, inner)

        c1 = _pipe_card(
            "STEP 1 · 采集示范",
            "RGB 追踪教师",
            "ball_tracker 实时定位\n球与左拍位置\n采集 79,484 条决策\n（71,455 独特帧栈）",
            C_GOLD,
        )
        c2 = _pipe_card(
            "STEP 2 · 像素特征",
            "24 维几何表示",
            "仅从 4×84×84 灰度图\n提取 6 项球/拍特征\n不读游戏内存\n完全遵守视觉规则",
            C_CYAN,
        )
        c3 = _pipe_card(
            "STEP 3 · 行为克隆",
            "轻量 MLP 分类器",
            "结构：24→64→64→6\n交叉熵损失 · 12 轮\n每批 128（64 待发 +\n64 回合阶段均衡）",
            C_PURPLE,
        )
        c4 = _pipe_card(
            "STEP 4 · 独立上场",
            "像素挑战者",
            "脱离教师独立对局\n动作准确率 98.09%\n待发召回 100%\n零作弊 · 3 种子验证",
            C_GREEN,
        )

        pipe_cards = VGroup(c1, c2, c3, c4).arrange(RIGHT, buff=0.52)
        if pipe_cards.width > 12.6:
            pipe_cards.scale_to_fit_width(12.6)
        pipe_cards.move_to(UP * 0.42)

        pipe_arrows = VGroup(*[
            Arrow(
                pipe_cards[i].get_right(), pipe_cards[i + 1].get_left(),
                buff=0.06, color=C_MUTED, stroke_width=2.4, tip_length=0.18,
            )
            for i in range(3)
        ])

        p2_note = MarkupText(
            "为何用行为克隆起步？直接从零用 RL 训双人挑战者容易卡在发球与稀疏奖励；"
            "先用 <span foreground='#58C4DD'><b>像素几何行为克隆</b></span> 快速得到稳定的合规对手。",
            font=SANS, font_size=14.0, color=C_SOFT,
        ).move_to(DOWN * 1.95)
        if p2_note.width > 12.4:
            p2_note.scale_to_fit_width(12.4)

        p2_pill_txt = MarkupText(
            "对照评价指标 1：<span foreground='#83C167'><b>Score(挑战者) &gt; Score(冻结 DQN)</b></span>   ·   "
            "3 颗独立种子 × 100 个未见正式开局 = 300 场盲测",
            font=SANS, font_size=13.5, color=C_TEXT,
        ).move_to(DOWN * 2.82)
        if p2_pill_txt.width > 12.0:
            p2_pill_txt.scale_to_fit_width(12.0)
        p2_pill_bg = SurroundingRectangle(
            p2_pill_txt, color=C_GREEN, buff=0.16, stroke_width=1.2,
            fill_color=COURT_BG, fill_opacity=0.75, corner_radius=0.08,
        )
        p2_pill = VGroup(p2_pill_bg, p2_pill_txt)

        self.play(
            FadeOut(s1_stage, shift=DOWN * 0.18),
            ReplacementTransform(title, t2),
            ReplacementTransform(r_bg, r_bg2),
            ReplacementTransform(r_hi, r_hi2),
            run_time=0.70,
        )
        title, r_bg, r_hi = t2, r_bg2, r_hi2
        self.play(
            LaggedStart(*[FadeIn(c, shift=RIGHT * 0.18) for c in pipe_cards], lag_ratio=0.16, run_time=1.05),
            LaggedStart(*[Create(a) for a in pipe_arrows], lag_ratio=0.18, run_time=0.95),
        )
        flashes = VGroup(*[a.copy().set_stroke(color=C_GOLD, width=5.0) for a in pipe_arrows])
        self.play(LaggedStart(*[ShowPassingFlash(f, time_width=0.55) for f in flashes], lag_ratio=0.22, run_time=0.95))
        self.play(FadeIn(p2_note, shift=UP * 0.08), FadeIn(p2_pill, shift=UP * 0.10), run_time=0.60)
        self.next_slide()

        # ==================================================================
        # CLICK 3 (P27): Beat Frozen DQN (86%, 21:2) -> Discover Anomaly!
        # ==================================================================
        s2_stage = VGroup(pipe_cards, pipe_arrows, p2_note, p2_pill)
        t3, r_bg3, r_hi3 = _make_header(
            "转折 3 · 战胜冻结 DQN 后，探究<span foreground='#E5B567'>最大分差</span>发现反常",
            C_CORAL,
        )

        # Left panel: Verified victory over Frozen DQN (258/300 = 86.0%, 21:2 demo)
        win_big = Text("258 / 300 胜", font=MONO, font_size=34.0, weight=BOLD, color=C_GREEN)
        win_sub = Text("胜率 86.0%（95% CI: 77.7% – 93.0%）", font=SANS, font_size=13.5, color=C_SOFT)
        seed_rows = VGroup(
            Text("种子 29102：90 / 100 胜  （场均 +7.83）", font=MONO, font_size=12.5, color=C_CYAN),
            Text("种子 29103：89 / 100 胜  （场均 +7.73）", font=MONO, font_size=12.5, color=C_CYAN),
            Text("种子 29104：79 / 100 胜  （场均 +5.54）", font=MONO, font_size=12.5, color=C_CYAN),
        ).arrange(DOWN, buff=0.10, aligned_edge=LEFT)
        margin_badge = MarkupText(
            "最大分差实战：<span foreground='#E5B567'><b>21 : 2</b></span>（23 分全为普通得分，0 罚分）",
            font=SANS, font_size=13.0, color=C_TEXT,
        )
        left_grp = VGroup(win_big, win_sub, seed_rows, margin_badge).arrange(DOWN, buff=0.22)
        if left_grp.width > 5.5:
            left_grp.scale_to_fit_width(5.5)
        left_box = SurroundingRectangle(
            left_grp, color=C_GREEN, buff=0.26, stroke_width=1.6,
            fill_color=COURT_BG, fill_opacity=0.80, corner_radius=0.12,
        )
        left_panel = VGroup(left_box, left_grp).move_to([-3.35, 0.25, 0.0])

        # Right panel: Mini animated Pong court showing perturbation anomaly on 21:2
        mc = np.array([3.30, 0.45, 0.0])
        mcw, mch = 5.4, 2.85
        m_box = Rectangle(
            width=mcw, height=mch, fill_color=COURT_BG, fill_opacity=0.95,
            stroke_color=C_CORAL, stroke_width=1.8,
        ).move_to(mc)
        m_net = DashedLine(mc + UP * (mch / 2 - 0.12), mc + DOWN * (mch / 2 - 0.12), dash_length=0.10, color=COURT_BD, stroke_width=1.0)
        m_lpad = Rectangle(width=0.12, height=0.55, fill_color=C_CYAN, fill_opacity=0.95, stroke_width=0).move_to(
            mc + np.array([-mcw / 2 + 0.32, 0.0, 0.0])
        )
        m_rpad = Rectangle(width=0.12, height=0.55, fill_color=C_GREEN, fill_opacity=0.95, stroke_width=0).move_to(
            mc + np.array([mcw / 2 - 0.32, 0.15, 0.0])
        )
        m_ball = Dot(mc + np.array([-0.55, 0.18, 0.0]), radius=0.08, color=C_GOLD)
        m_path = Arrow(
            mc + np.array([-0.55, 0.18, 0.0]), mc + np.array([1.75, 0.32, 0.0]),
            buff=0.05, color=C_GOLD, stroke_width=2.2, tip_length=0.16,
        )
        m_hdr = Text("深挖 21:2 最大分差时的意外发现：", font=SERIF, font_size=15.0, weight=BOLD, color=C_CORAL).next_to(
            m_box, UP, buff=0.14
        ).align_to(m_box, LEFT)
        m_alert = MarkupText(
            "球路完全相同 · 左拍微扰  →  右侧 DQN <span foreground='#E06C75'><b>动作骤变失效！</b></span>",
            font=SANS, font_size=12.8, color=C_SOFT,
        ).next_to(m_box, DOWN, buff=0.16)
        if m_alert.width > 5.8:
            m_alert.scale_to_fit_width(5.8)

        p3_bottom = MarkupText(
            "关键转折：既然合法对手的微扰能让冻结 DQN 突然失效，我们就不止满足于「赢下它」——"
            "而是要<span foreground='#E5B567'><b>系统性压低它的得分</b></span>！",
            font=SERIF, font_size=15.5, color=C_TEXT,
        ).move_to(DOWN * 2.85)
        if p3_bottom.width > 12.6:
            p3_bottom.scale_to_fit_width(12.6)

        self.play(
            FadeOut(s2_stage, shift=DOWN * 0.18),
            ReplacementTransform(title, t3),
            ReplacementTransform(r_bg, r_bg3),
            ReplacementTransform(r_hi, r_hi3),
            run_time=0.70,
        )
        title, r_bg, r_hi = t3, r_bg3, r_hi3
        self.play(FadeIn(left_panel, shift=RIGHT * 0.15, run_time=0.65))
        self.play(Circumscribe(margin_badge, color=C_GOLD, buff=0.05, run_time=0.70))
        self.play(
            FadeIn(m_hdr, m_box, m_net, m_lpad, m_rpad, m_ball, run_time=0.50),
            Create(m_path, run_time=0.45),
        )
        # Animate left paddle slight legal perturbation -> right DQN panics/flips!
        dqn_flip_lbl = Text("UP ⇄ DOWN !", font=MONO, font_size=13.5, weight=BOLD, color=C_CORAL).next_to(
            m_rpad, LEFT, buff=0.14
        )
        self.play(
            m_lpad.animate.shift(UP * 0.55),
            m_rpad.animate.shift(DOWN * 0.72).set_fill(C_CORAL),
            FadeIn(dqn_flip_lbl, scale=1.15),
            Flash(m_rpad.get_center(), color=C_CORAL, line_length=0.18, flash_radius=0.25),
            run_time=0.80,
        )
        self.play(FadeIn(m_alert, shift=UP * 0.08), FadeIn(p3_bottom, shift=UP * 0.10), run_time=0.60)
        self.next_slide()

        # ==================================================================
        # CLICK 4 (P28): Metric Upgrade -> Minimize Frozen DQN Score!
        # ==================================================================
        s3_stage = VGroup(
            left_panel, m_hdr, m_box, m_net, m_lpad, m_rpad, m_ball, m_path, dqn_flip_lbl, m_alert, p3_bottom
        )
        t4, r_bg4, r_hi4 = _make_header(
            "转折 4 · 目标升级：让冻结 DQN <span foreground='#E06C75'>得分尽可能最小</span>",
            C_GOLD,
        )

        # Left card: Stage 1 Goal
        g1_tag = Text("阶段 1 · 击败目标（已完成）", font=MONO, font_size=13.0, weight=BOLD, color=C_GREEN)
        g1_eq = MarkupText(
            "<span foreground='#83C167'><b>Score(挑战者) &gt; Score(冻结 DQN)</b></span>",
            font=MONO, font_size=16.0, color=C_TEXT,
        )
        g1_desc = Text(
            "• 目标：证明合规像素挑战者能稳定赢下冻结 DQN\n"
            "• 方法：ball_tracker 示范 + 像素几何行为克隆\n"
            "• 结果：258 / 300 胜（86.0%），最高打出 21 : 2",
            font=SANS, font_size=13.2, color=C_SOFT, line_spacing=1.35,
        )
        g1_inner = VGroup(g1_tag, g1_eq, g1_desc).arrange(DOWN, buff=0.20, aligned_edge=LEFT)
        g1_box = SurroundingRectangle(
            g1_inner, color=C_GREEN, buff=0.26, stroke_width=1.6,
            fill_color=COURT_BG, fill_opacity=0.82, corner_radius=0.12,
        )
        g1_card = VGroup(g1_box, g1_inner)

        # Right card: Stage 2 Goal
        g2_tag = Text("阶段 2 · 极小化 DQN 得分（定向训练）", font=MONO, font_size=13.0, weight=BOLD, color=C_CORAL)
        g2_eq = MarkupText(
            "<span foreground='#E06C75'><b>min  Score(冻结 DQN)</b></span>",
            font=MONO, font_size=18.5, color=C_TEXT,
        )
        g2_desc = Text(
            "• 目标：最大化失分与失效暴露，让冻结 DQN 得分最低\n"
            "• 第 1 步（第三幕）：因果分叉确认对手微扰触发动作骤变\n"
            "• 第 2 步（第四至五幕）：用 Indago 挖掘失效开局并定向训练",
            font=SANS, font_size=13.2, color=C_SOFT, line_spacing=1.35,
        )
        g2_inner = VGroup(g2_tag, g2_eq, g2_desc).arrange(DOWN, buff=0.20, aligned_edge=LEFT)
        g2_box = SurroundingRectangle(
            g2_inner, color=C_CORAL, buff=0.26, stroke_width=2.0,
            fill_color=COURT_BG, fill_opacity=0.88, corner_radius=0.12,
        )
        g2_card = VGroup(g2_box, g2_inner)

        # Match heights cleanly
        th = max(g1_box.height, g2_box.height)
        g1_box.stretch_to_fit_height(th)
        g2_box.stretch_to_fit_height(th)
        g1_inner.move_to(g1_box.get_center())
        g2_inner.move_to(g2_box.get_center())

        mid_arrow = Arrow(LEFT * 0.45, RIGHT * 0.45, color=C_GOLD, stroke_width=3.2, tip_length=0.22)
        upgrade_lbl = Text("指标升级", font=SANS, font_size=12.0, weight=BOLD, color=C_GOLD).next_to(mid_arrow, UP, buff=0.08)
        arrow_grp = VGroup(mid_arrow, upgrade_lbl)

        dual_row = VGroup(g1_card, arrow_grp, g2_card).arrange(RIGHT, buff=0.35)
        if dual_row.width > 12.8:
            dual_row.scale_to_fit_width(12.8)
        dual_row.move_to(UP * 0.35)

        road_rule = Line([-5.8, -1.85, 0], [5.8, -1.85, 0], color=COURT_BD, stroke_width=1.1)
        road_txt = MarkupText(
            "<span foreground='#E06C75'><b>第三幕</b></span> 因果分叉拍清「微扰失效」    →    "
            "<span foreground='#58C4DD'><b>第四幕</b></span> Indago 挖掘失效开局    →    "
            "<span foreground='#E5B567'><b>第五幕</b></span> 等帧预算公平审计",
            font=SANS, font_size=14.5, color=C_SOFT,
        ).move_to(DOWN * 2.45)
        if road_txt.width > 12.6:
            road_txt.scale_to_fit_width(12.6)

        hook_end = Text(
            "现在进入第三幕：冻结 DQN 与合规挑战者的同状态因果分叉 →",
            font=SERIF, font_size=15.5, color=C_GOLD,
        ).move_to(DOWN * 3.20)

        self.play(
            FadeOut(s3_stage, shift=DOWN * 0.18),
            ReplacementTransform(title, t4),
            ReplacementTransform(r_bg, r_bg4),
            ReplacementTransform(r_hi, r_hi4),
            run_time=0.70,
        )
        self.play(FadeIn(g1_card, shift=RIGHT * 0.15, run_time=0.55))
        self.play(Create(mid_arrow, run_time=0.40), FadeIn(upgrade_lbl, shift=UP * 0.06, run_time=0.35))
        self.play(FadeIn(g2_card, shift=RIGHT * 0.18, run_time=0.60))
        self.play(Circumscribe(g2_eq, color=C_GOLD, buff=0.07, run_time=0.80))
        self.play(
            Create(road_rule, run_time=0.35),
            FadeIn(road_txt, shift=UP * 0.08, run_time=0.50),
            FadeIn(hook_end, shift=RIGHT * 0.12, run_time=0.50),
        )
        self.wait(0.55)
