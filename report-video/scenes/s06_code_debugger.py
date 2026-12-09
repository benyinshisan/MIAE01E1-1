"""VS Code Dark+ Breakpoint-Debugger Animations for 3 Core MIAE01-DQN Code Modules.

Scenes:
1. DebuggerAgentUpdate  -- miae01_dqn/agent.py (TD backup, gather, Huber clip, target sync)
2. DebuggerBufferUint8  -- miae01_dqn/buffer.py + network.py (uint8 ring buffer & GPU cast)
3. DebuggerCausalFork   -- miae01_dqn/pong_intervention.py (state restore, 8-step macro, ledger)
"""
from __future__ import annotations

import html
import sys
from pathlib import Path

from manim import *

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from vscode_highlight import (
    VSCODE_ARROW,
    VSCODE_BG,
    VSCODE_BORDER,
    VSCODE_BREAKPOINT,
    VSCODE_GUTTER,
    VSCODE_HEADER,
    VSCODE_LINE_BORDER,
    VSCODE_LINE_HL,
    VSCODE_TEXT,
    tokenize_python_line,
)

# Clean high-contrast palette for inspector panels
BG_CANVAS = "#16181D"
INSPECTOR_BG = "#1E222A"
INSPECTOR_BORDER = "#3B4252"
C_BLUE = "#58C4DD"
C_GREEN = "#83C167"
C_GOLD = "#F4D03F"
C_RED = "#FC6255"
C_TEAL = "#5CD0B3"
C_PURPLE = "#C77DFF"
C_MUTED = "#A0A8B8"
C_WHITE = "#F0F0F0"


def make_code_line_markup(lineno: int, code: str, font_size: int = 16) -> MarkupText:
    """Render one VS Code Dark+ highlighted Python line with line number."""
    num_str = f'<span foreground="{VSCODE_GUTTER}">{lineno:>3d}  </span>' if lineno > 0 else f'<span foreground="{VSCODE_GUTTER}">     </span>'
    parts = [num_str]
    for chunk, hex_col in tokenize_python_line(code):
        if not chunk:
            continue
        esc = html.escape(chunk)
        parts.append(f'<span foreground="{hex_col}">{esc}</span>')
    return MarkupText(
        "".join(parts),
        font="Liberation Mono",
        font_size=font_size,
        disable_ligatures=True,
    )


class VSCodeEditorPanel:
    """Reusable VS Code Dark+ editor frame with line numbers, breakpoints, and moving execution bar."""

    def __init__(
        self,
        filename: str,
        lines: list[tuple[int, str]],
        breakpoints: set[int],
        width: float = 7.45,
        height: float = 5.65,
        font_size: int = 15,
        line_step: float = 0.36,
    ):
        self.lines = lines
        self.line_step = line_step
        self.width = width
        self.height = height

        # Main window container
        self.bg = RoundedRectangle(
            corner_radius=0.14,
            width=width,
            height=height,
            fill_color=VSCODE_BG,
            fill_opacity=1.0,
            stroke_color=VSCODE_BORDER,
            stroke_width=1.8,
        )
        # Title bar
        title_h = 0.44
        self.titlebar = Rectangle(
            width=width - 0.02,
            height=title_h,
            fill_color=VSCODE_HEADER,
            fill_opacity=1.0,
            stroke_width=0,
        ).align_to(self.bg, UP).shift(DOWN * 0.01)

        ty = self.titlebar.get_center()[1]
        dots = VGroup(
            Dot(radius=0.065, color="#FF5F56"),
            Dot(radius=0.065, color="#FFBD2E"),
            Dot(radius=0.065, color="#27C93F"),
        ).arrange(RIGHT, buff=0.10).align_to(self.titlebar, LEFT).shift(RIGHT * 0.22)
        dots.set_y(ty)

        tab_lbl = Text(filename, font="Liberation Mono", font_size=14, color=VSCODE_TEXT)
        tab_lbl.next_to(dots, RIGHT, buff=0.28).set_y(ty)

        debug_badge = VGroup(
            RoundedRectangle(
                corner_radius=0.06, width=1.42, height=0.26,
                fill_color="#3B2314", fill_opacity=1.0,
                stroke_color="#F59E0B", stroke_width=1.2,
            ),
            Text("DEBUG · F10", font="Liberation Mono", font_size=11, color="#FBBF24", weight=BOLD),
        )
        debug_badge[1].move_to(debug_badge[0])
        debug_badge.align_to(self.titlebar, RIGHT).shift(LEFT * 0.18).set_y(ty)

        # Code lines
        self.code_mobs: list[MarkupText] = []
        self.bp_dots = VGroup()
        self.row_ys: list[float] = []

        top_y = self.bg.get_top()[1] - title_h - 0.30
        left_x = self.bg.get_left()[0] + 0.36

        for idx, (lineno, src) in enumerate(lines):
            y = top_y - idx * line_step
            self.row_ys.append(y)
            m = make_code_line_markup(lineno, src, font_size=font_size)
            m.move_to([left_x + m.width / 2.0, y, 0])
            # Clamp if a line is slightly wide
            max_code_w = width - 0.55
            if m.width > max_code_w:
                m.scale(max_code_w / m.width)
                m.move_to([left_x + m.width / 2.0, y, 0])
            self.code_mobs.append(m)

            if idx in breakpoints:
                bp = Dot(radius=0.065, color=VSCODE_BREAKPOINT)
                bp.move_to([self.bg.get_left()[0] + 0.19, y, 0])
                self.bp_dots.add(bp)

        # Active execution highlight bar + yellow pointer
        self.hl_bar = Rectangle(
            width=width - 0.08,
            height=line_step * 0.94,
            fill_color=VSCODE_LINE_HL,
            fill_opacity=0.42,
            stroke_color=VSCODE_LINE_BORDER,
            stroke_width=1.2,
        )
        self.exec_arrow = Triangle(
            fill_color=VSCODE_ARROW, fill_opacity=1.0, stroke_width=0
        ).scale(0.085).rotate(-PI / 2)

        self._position_cursor(0)

        self.group = VGroup(
            self.bg, self.titlebar, dots, tab_lbl, debug_badge,
            self.hl_bar, self.bp_dots, *self.code_mobs, self.exec_arrow,
        )

    def _position_cursor(self, row_idx: int) -> None:
        y = self.row_ys[row_idx]
        self.hl_bar.move_to([self.bg.get_center()[0], y, 0])
        self.exec_arrow.move_to([self.bg.get_left()[0] + 0.19, y, 0])

    def cursor_target_y(self, row_idx: int) -> float:
        return self.code_mobs[row_idx].get_center()[1]

    def move_cursor_anim(self, row_idx: int) -> AnimationGroup:
        y = self.cursor_target_y(row_idx)
        return AnimationGroup(
            self.hl_bar.animate.set_y(y),
            self.exec_arrow.animate.set_y(y),
            run_time=0.55,
        )


def make_header(title_str: str, sub_str: str, accent: str = C_BLUE) -> VGroup:
    title = Text(title_str, font="Liberation Sans", font_size=28, color=C_WHITE, weight=BOLD)
    title.to_edge(UP, buff=0.22)
    sub = Text(sub_str, font="Liberation Sans", font_size=15, color=C_MUTED)
    sub.next_to(title, DOWN, buff=0.08)
    bar = Line(LEFT * 6.5, RIGHT * 6.5, color=accent, stroke_width=2.0)
    bar.next_to(sub, DOWN, buff=0.10)
    return VGroup(title, sub, bar)


def make_inspector_box(title_str: str, width: float = 5.45, height: float = 5.65) -> tuple[VGroup, RoundedRectangle]:
    box = RoundedRectangle(
        corner_radius=0.14,
        width=width,
        height=height,
        fill_color=INSPECTOR_BG,
        fill_opacity=1.0,
        stroke_color=INSPECTOR_BORDER,
        stroke_width=1.8,
    )
    hdr = Rectangle(
        width=width - 0.02,
        height=0.44,
        fill_color="#252B36",
        fill_opacity=1.0,
        stroke_width=0,
    ).align_to(box, UP).shift(DOWN * 0.01)
    lbl = Text(title_str, font="Liberation Mono", font_size=14, color=C_GOLD, weight=BOLD)
    lbl.align_to(hdr, LEFT).shift(RIGHT * 0.20)
    lbl.set_y(hdr.get_center()[1])
    return VGroup(box, hdr, lbl), box


def make_watch_row(name: str, val: str, val_color: str = C_BLUE, width: float = 4.95) -> VGroup:
    bg = RoundedRectangle(
        corner_radius=0.07, width=width, height=0.46,
        fill_color="#161A22", fill_opacity=1.0,
        stroke_color="#2E3646", stroke_width=1.1,
    )
    k = Text(name, font="Liberation Mono", font_size=12.5, color="#9CDCFE", weight=BOLD)
    v = Text(val, font="Liberation Mono", font_size=12.0, color=val_color)
    max_k = width * 0.40
    if k.width > max_k:
        k.scale(max_k / k.width)
    max_v = width - k.width - 0.44
    if v.width > max_v:
        v.scale(max_v / v.width)
    k.align_to(bg, LEFT).shift(RIGHT * 0.14).set_y(bg.get_center()[1])
    v.align_to(bg, RIGHT).shift(LEFT * 0.14).set_y(bg.get_center()[1])
    return VGroup(bg, k, v)


def make_step_banner(text_str: str, accent: str = C_GOLD) -> VGroup:
    pill = RoundedRectangle(
        corner_radius=0.10, width=13.1, height=0.58,
        fill_color="#1B2028", fill_opacity=1.0,
        stroke_color=accent, stroke_width=1.6,
    ).to_edge(DOWN, buff=0.18)
    txt = Text(text_str, font="Liberation Sans", font_size=16, color=C_WHITE, weight=BOLD)
    txt.move_to(pill)
    if txt.width > 12.6:
        txt.scale(12.6 / txt.width)
    return VGroup(pill, txt)


# ===========================================================================
# SCENE 1: miae01_dqn/agent.py — Agent.update() & sync_target()
# ===========================================================================
class DebuggerAgentUpdate(Scene):
    def construct(self):
        self.camera.background_color = BG_CANVAS
        header = make_header(
            "Code Debugger 1: DQN TD Backup & Target Sync",
            "miae01_dqn/agent.py (L99–125) · VS Code Dark+ Breakpoint Walkthrough",
            accent=C_BLUE,
        )
        self.play(FadeIn(header, run_time=0.6))

        code_lines = [
            (99,  "batch = self.buffer.sample(32)"),
            (104, "with torch.no_grad():  # freeze target"),
            (105, "    next_q = self.target(next_obs).max(1).values"),
            (106, "    expected = rewards + gamma * (~dones) * next_q"),
            (107, "predicted = self.policy(obs).gather(1, actions)"),
            (108, "delta = predicted - expected"),
            (112, "losses = huber_clip(delta, clip=1.0)"),
            (116, "self.optimizer.zero_grad(set_to_none=True)"),
            (118, "losses.sum().backward()"),
            (121, "self.optimizer.step()"),
            (124, "def sync_target(self) -> None:  # /10k updates"),
            (125, "    self.target.load_state_dict(policy.state_dict())"),
        ]
        bps = {0, 2, 3, 4, 6, 9, 11}
        editor = VSCodeEditorPanel("miae01_dqn/agent.py", code_lines, bps, width=7.55, height=5.35, font_size=14, line_step=0.38)
        editor.group.move_to([-2.82, -0.18, 0])

        insp_grp, insp_box = make_inspector_box("WATCH · LIVE TENSORS & NETWORKS", width=5.35, height=5.35)
        insp_grp.move_to([3.85, -0.18, 0])

        self.play(FadeIn(editor.group, run_time=0.7), FadeIn(insp_grp, run_time=0.7))

        # Initial banner
        banner = make_step_banner("BP 1 (L99): Sample B=32 random transitions from uint8 ReplayBuffer", C_BLUE)
        w1 = make_watch_row("obs / next_obs", "(32, 4, 84, 84) uint8", C_TEAL, width=4.85)
        w2 = make_watch_row("actions", "[2, 3, 0, ...]  (UP/DN/NOOP)", C_GOLD, width=4.85)
        w3 = make_watch_row("rewards / dones", "[0.0, +1.0, ...] / [F, T, ...]", C_GREEN, width=4.85)
        watch_top = VGroup(w1, w2, w3).arrange(DOWN, buff=0.10)
        watch_top.move_to([insp_box.get_center()[0], insp_box.get_top()[1] - 1.48, 0])

        self.play(FadeIn(watch_top, lag_ratio=0.15), FadeIn(banner), run_time=0.9)
        self.wait(1.6)

        # BP 2: Line 105 (Frozen Target)
        b2 = make_step_banner("BP 2 (L105): Frozen Target θ⁻ computes max future Q under torch.no_grad()", C_PURPLE)
        w_nq = make_watch_row("next_q  [no_grad]", "[1.42, 0.85, ...]  (θ⁻ FROZEN)", C_PURPLE, width=4.85)
        w_nq.next_to(watch_top, DOWN, buff=0.12)
        self.play(editor.move_cursor_anim(2), Transform(banner, b2), FadeIn(w_nq, shift=UP * 0.1))
        self.wait(1.8)

        # BP 3: Line 106 (Expected TD Target with ~dones mask)
        b3 = make_step_banner("BP 3 (L106): Terminal mask (~dones) zeroes future Q when done=True", C_GOLD)
        w_exp = make_watch_row("expected (TD y)", "[1.41, +1.00, ...]  (done→r)", C_GOLD, width=4.85)
        w_exp.next_to(w_nq, DOWN, buff=0.10)
        self.play(editor.move_cursor_anim(3), Transform(banner, b3), FadeIn(w_exp, shift=UP * 0.1))
        self.wait(1.8)

        # BP 4: Line 107 (gather)
        b4 = make_step_banner("BP 4 (L107): policy(obs) outputs 32×6 Q-table; gather() picks executed action", C_BLUE)
        w_pred = make_watch_row("predicted Q(s,a)", "[0.95, 0.30, ...]  (gathered)", C_BLUE, width=4.85)
        w_pred.next_to(w_exp, DOWN, buff=0.10)
        self.play(editor.move_cursor_anim(4), Transform(banner, b4), FadeIn(w_pred, shift=UP * 0.1))
        self.wait(1.8)

        # BP 5: Line 112 (Huber clip)
        b5 = make_step_banner("BP 5 (L112): Huber clip bounds |delta| > 1.0 to prevent exploding gradients", C_GREEN)
        w_loss = make_watch_row("delta → Huber loss", "[-0.46, -0.70] → [0.11, 0.25]", C_GREEN, width=4.85)
        w_loss.next_to(w_pred, DOWN, buff=0.10)
        self.play(editor.move_cursor_anim(6), Transform(banner, b5), FadeIn(w_loss, shift=UP * 0.1))
        self.wait(1.8)

        # BP 6: Line 121 (optimizer.step) -> Update Online, Target stays Frozen
        b6 = make_step_banner("BP 6 (L121): Backward + RMSProp updates ONLY Online θ (Target θ⁻ untouched)", C_RED)
        net_online = RoundedRectangle(
            corner_radius=0.08, width=2.20, height=0.68,
            fill_color="#142C36", fill_opacity=1.0, stroke_color=C_BLUE, stroke_width=2.0,
        )
        net_online_lbl = Text("Online θ\nUPDATED ✓", font="Liberation Mono", font_size=12, color=C_BLUE, weight=BOLD).move_to(net_online)
        net_target = RoundedRectangle(
            corner_radius=0.08, width=2.20, height=0.68,
            fill_color="#251A30", fill_opacity=1.0, stroke_color=C_PURPLE, stroke_width=2.0,
        )
        net_target_lbl = Text("Target θ⁻\nFROZEN ❄", font="Liberation Mono", font_size=12, color=C_PURPLE, weight=BOLD).move_to(net_target)
        nets = VGroup(VGroup(net_online, net_online_lbl), VGroup(net_target, net_target_lbl)).arrange(RIGHT, buff=0.45)
        nets.next_to(w_loss, DOWN, buff=0.22)

        self.play(editor.move_cursor_anim(9), Transform(banner, b6), FadeIn(nets, shift=UP * 0.1))
        self.play(Indicate(net_online, color=C_GOLD, scale_factor=1.06))
        self.wait(1.5)

        # BP 7: Line 125 (sync_target every 10k updates)
        b7 = make_step_banner("BP 7 (L125): Every 10,000 gradient updates, copy Online θ → Target θ⁻", C_GOLD)
        sync_arrow = Arrow(net_online.get_right(), net_target.get_left(), buff=0.06, color=C_GOLD, stroke_width=3.5)
        synced_lbl = Text("Target θ⁻\nSYNCED ✓", font="Liberation Mono", font_size=12, color=C_GOLD, weight=BOLD).move_to(net_target)
        self.play(editor.move_cursor_anim(11), Transform(banner, b7), GrowArrow(sync_arrow))
        self.play(Transform(net_target_lbl, synced_lbl), net_target.animate.set_stroke(C_GOLD, width=2.5))
        self.wait(2.2)


# ===========================================================================
# SCENE 2: miae01_dqn/buffer.py + network.py — uint8 Ring Buffer & GPU Cast
# ===========================================================================
class DebuggerBufferUint8(Scene):
    def construct(self):
        self.camera.background_color = BG_CANVAS
        header = make_header(
            "Code Debugger 2: 4× RAM Savings via uint8 Ring Buffer",
            "miae01_dqn/buffer.py (L108–125) & network.py (L45–47)",
            accent=C_GREEN,
        )
        self.play(FadeIn(header, run_time=0.6))

        code_lines = [
            (108, "pos = self._pos"),
            (109, "next_pos = (pos + 1) % self._capacity"),
            (112, "self._obs[pos] = current_frame      # uint8"),
            (113, "self._obs[next_pos] = next_frame    # shared!"),
            (114, "self._actions[pos] = action"),
            (115, "self._rewards[pos] = reward"),
            (123, "self._pos = next_pos"),
            (124, "if self._pos == 0: self._full = True"),
            (0,   "# --- miae01_dqn/network.py (GPU forward) ---"),
            (45,  "def forward(self, x: torch.Tensor):"),
            (46,  "    x = x.to(dtype=torch.float32) / 255.0"),
            (47,  "    return self.q_head(self.features(x))"),
        ]
        bps = {0, 2, 3, 6, 10, 11}
        editor = VSCodeEditorPanel("buffer.py  +  network.py", code_lines, bps, width=7.55, height=5.35, font_size=14, line_step=0.38)
        editor.group.move_to([-2.82, -0.18, 0])

        insp_grp, insp_box = make_inspector_box("MEMORY · SINGLE-ARRAY RING & GPU CAST", width=5.35, height=5.35)
        insp_grp.move_to([3.85, -0.18, 0])
        self.play(FadeIn(editor.group, run_time=0.7), FadeIn(insp_grp, run_time=0.7))

        # Visual ring array (6 slots)
        slots = VGroup()
        slot_lbls = VGroup()
        for i in range(6):
            sq = RoundedRectangle(
                corner_radius=0.06, width=0.72, height=0.72,
                fill_color="#141820", fill_opacity=1.0,
                stroke_color="#4A5568", stroke_width=1.6,
            )
            idx_t = Text(f"[{i}]", font="Liberation Mono", font_size=11, color=C_MUTED).next_to(sq, DOWN, buff=0.06)
            slots.add(sq)
            slot_lbls.add(idx_t)
        ring_row = VGroup(*[VGroup(s, l) for s, l in zip(slots, slot_lbls)]).arrange(RIGHT, buff=0.10)
        ring_row.move_to([insp_box.get_center()[0], insp_box.get_top()[1] - 1.55, 0])

        ram_badge = make_watch_row("Host RAM (200k)", "5.6 GB uint8  (vs 22 GB fp32)", C_GREEN, width=4.85)
        ram_badge.next_to(ring_row, DOWN, buff=0.30)

        ptr_pos = Text("pos=2", font="Liberation Mono", font_size=12, color=C_GOLD, weight=BOLD).next_to(slots[2], UP, buff=0.12)
        ptr_nxt = Text("next=3", font="Liberation Mono", font_size=12, color=C_TEAL, weight=BOLD).next_to(slots[3], UP, buff=0.12)

        banner = make_step_banner("BP 1 (L108): Write pointer pos=2, successor slot next_pos=3 in one ring", C_GOLD)
        self.play(FadeIn(ring_row), FadeIn(ram_badge), FadeIn(ptr_pos), FadeIn(ptr_nxt), FadeIn(banner))
        self.wait(1.6)

        # BP 2: Write obs[2]
        b2 = make_step_banner("BP 2 (L112): Store current 4×84×84 frame as uint8 [0..255] at slot [2]", C_BLUE)
        s2_txt = Text("s_t", font="Liberation Mono", font_size=15, color=C_BLUE, weight=BOLD).move_to(slots[2])
        self.play(
            editor.move_cursor_anim(2), Transform(banner, b2),
            slots[2].animate.set_fill("#162B33", opacity=1.0).set_stroke(C_BLUE, width=2.2),
            FadeIn(s2_txt),
        )
        self.wait(1.5)

        # BP 3: Write next_obs at [3] (adjacent slot trick!)
        b3 = make_step_banner("BP 3 (L113): Store next_obs at slot [3] — shared with next push (no duplicate array!)", C_TEAL)
        s3_txt = Text("s_t+1", font="Liberation Mono", font_size=13, color=C_TEAL, weight=BOLD).move_to(slots[3])
        self.play(
            editor.move_cursor_anim(3), Transform(banner, b3),
            slots[3].animate.set_fill("#142B27", opacity=1.0).set_stroke(C_TEAL, width=2.2),
            FadeIn(s3_txt),
        )
        self.wait(1.6)

        # BP 4: Advance pointer
        b4 = make_step_banner("BP 4 (L123): Advance _pos → 3; slot under _pos is masked so sampling stays aligned", C_GOLD)
        new_pos = Text("pos=3", font="Liberation Mono", font_size=12, color=C_GOLD, weight=BOLD).next_to(slots[3], UP, buff=0.12)
        self.play(editor.move_cursor_anim(6), Transform(banner, b4), FadeOut(ptr_nxt), Transform(ptr_pos, new_pos))
        self.wait(1.5)

        # BP 5: On-the-fly GPU cast in network.py
        b5 = make_step_banner("BP 5 (network.py L46): Only tiny B=32 batch casts uint8 [0..255] → float32 [0..1] on GPU!", C_GREEN)
        w_gpu1 = make_watch_row("Input x (B=32)", "uint8  [0, 144, 236]  (0.9 MB)", C_TEAL, width=4.85)
        w_gpu2 = make_watch_row("x.float() / 255.0", "float32 [0.00, 0.56, 0.93]", C_GREEN, width=4.85)
        gpu_grp = VGroup(w_gpu1, w_gpu2).arrange(DOWN, buff=0.12).next_to(ram_badge, DOWN, buff=0.22)
        self.play(editor.move_cursor_anim(10), Transform(banner, b5), FadeIn(gpu_grp, shift=UP * 0.1))
        self.wait(1.8)

        # BP 6: Forward to 6 Q-values
        b6 = make_step_banner("BP 6 (network.py L47): Nature CNN → 6 Q-values · Measured Peak RSS = 6.35 GiB @ 200k", C_BLUE)
        w_out = make_watch_row("q_head(features)", "(32, 6) float32 Q-values ✓", C_BLUE, width=4.85)
        w_out.next_to(gpu_grp, DOWN, buff=0.12)
        self.play(editor.move_cursor_anim(11), Transform(banner, b6), FadeIn(w_out, shift=UP * 0.1))
        self.wait(2.2)


# ===========================================================================
# SCENE 3: miae01_dqn/pong_intervention.py — restore() & branch_rollout()
# ===========================================================================
class DebuggerCausalFork(Scene):
    def construct(self):
        self.camera.background_color = BG_CANVAS
        header = make_header(
            "Code Debugger 3: Same-State Causal Fork & Event Ledger",
            "miae01_dqn/pong_intervention.py (L101–155) · Parallel-Universe Isolation",
            accent=C_TEAL,
        )
        self.play(FadeIn(header, run_time=0.6))

        code_lines = [
            (132, "obs = restore(arena, snapshot, target, left)"),
            (101, "if capture(...).fingerprint() != snap.fp: raise"),
            (138, "for index in range(horizon):"),
            (139, "    right = target(obs)       # frozen 5M DQN"),
            (140, "    base_left = challenger(obs)"),
            (141, "    left = macro.action(index, base_left)"),
            (147, "    obs, rr, lr, term, trunc, _ = arena.step(...)"),
            (148, "    if rr < 0 and lr == 0: penalties[0] += -rr"),
            (150, "    if lr < 0 and rr == 0: penalties[1] += -lr"),
            (152, "    if arena.score != initial:"),
            (154, "        status = 'normal_point'"),
            (155, "        break"),
        ]
        bps = {0, 1, 3, 5, 6, 7, 10}
        editor = VSCodeEditorPanel("miae01_dqn/pong_intervention.py", code_lines, bps, width=7.55, height=5.35, font_size=14, line_step=0.38)
        editor.group.move_to([-2.82, -0.18, 0])

        insp_grp, insp_box = make_inspector_box("CAUSAL WATCH · SNAPSHOT & BRANCH STATE", width=5.35, height=5.35)
        insp_grp.move_to([3.85, -0.18, 0])
        self.play(FadeIn(editor.group, run_time=0.7), FadeIn(insp_grp, run_time=0.7))

        # BP 1: restore()
        banner = make_step_banner("BP 1 (L132): Restore exact ALE state + 4-frame stack + both policy RNGs", C_BLUE)
        w1 = make_watch_row("ALE + Stack + RNG", "Cloned from snapshot ✓", C_BLUE, width=4.85)
        w1.move_to([insp_box.get_center()[0], insp_box.get_top()[1] - 0.92, 0])
        self.play(FadeIn(w1, shift=UP * 0.1), FadeIn(banner))
        self.wait(1.5)

        # BP 2: SHA-256 fingerprint check
        b2 = make_step_banner("BP 2 (L101): SHA-256 fingerprint verifies bit-exact restoration before stepping", C_GREEN)
        w2 = make_watch_row("SHA-256 verify", "a7f9..3c == snap.fp  MATCH ✓", C_GREEN, width=4.85)
        w2.next_to(w1, DOWN, buff=0.10)
        self.play(editor.move_cursor_anim(1), Transform(banner, b2), FadeIn(w2, shift=UP * 0.1))
        self.wait(1.5)

        # BP 3: target(obs)
        b3 = make_step_banner("BP 3 (L139): Frozen 5M DQN (Right) picks action from identical initial obs", C_PURPLE)
        w3 = make_watch_row("index / right (DQN)", "index=0  ·  right = DOWN", C_PURPLE, width=4.85)
        w3.next_to(w2, DOWN, buff=0.10)
        self.play(editor.move_cursor_anim(3), Transform(banner, b3), FadeIn(w3, shift=UP * 0.1))
        self.wait(1.5)

        # BP 4: macro.action override
        b4 = make_step_banner("BP 4 (L141): For index < 8, legal macro overrides Left (e.g. Constant UP)", C_GOLD)
        w4 = make_watch_row("left = macro(0)", "base=STAY → OVERRIDE: UP", C_GOLD, width=4.85)
        w4.next_to(w3, DOWN, buff=0.10)
        self.play(editor.move_cursor_anim(5), Transform(banner, b4), FadeIn(w4, shift=UP * 0.1))
        self.wait(1.6)

        # BP 5: arena.step()
        b5 = make_step_banner("BP 5 (L147): Step emulator → 61–64/64 families shift Right DQN before ball differs!", C_TEAL)
        w5 = make_watch_row("DQN shift check", "Right flips UP (61–64 / 64)!", C_RED, width=4.85)
        w5.next_to(w4, DOWN, buff=0.10)
        self.play(editor.move_cursor_anim(6), Transform(banner, b5), FadeIn(w5, shift=UP * 0.1))
        self.wait(1.7)

        # BP 6: Serve penalty guard
        b6 = make_step_banner("BP 6 (L148–150): Serve penalties counted separately — never mixed into ordinary points", C_BLUE)
        w6 = make_watch_row("penalties [R, L]", "[0, 0]  (0 serve penalties)", C_TEAL, width=4.85)
        w6.next_to(w5, DOWN, buff=0.10)
        self.play(editor.move_cursor_anim(7), Transform(banner, b6), FadeIn(w6, shift=UP * 0.1))
        self.wait(1.5)

        # BP 7: Normal point break
        b7 = make_step_banner("BP 7 (L154): Score changes cleanly → status='normal_point', next_point='left' ✓", C_GREEN)
        w7 = make_watch_row("return dict", "status='normal_point' · LEFT", C_GREEN, width=4.85)
        w7.next_to(w6, DOWN, buff=0.10)
        self.play(editor.move_cursor_anim(10), Transform(banner, b7), FadeIn(w7, shift=UP * 0.1))
        self.wait(2.2)
