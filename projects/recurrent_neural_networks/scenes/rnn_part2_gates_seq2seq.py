"""Part II Manim scenes (s06 through s10): LSTM Cell Highway & Forget Gate,
LSTM Input & Output Gates, GRU Simplified Two-Gate Memory, Bidirectional & Deep
Multi-Layer RNNs, and Seq2Seq Bottleneck & Attention Alignment."""

import numpy as np

from scivid.manim_runner import SciVidScene
from rnn_solvers import (
    _add_axis_ticks,
    _frame_axes,
    _make_heatmap_grid,
    _make_plot_axes,
    _math_legend_entry,
    compute_attention_weights,
    simulate_bidirectional_context,
    simulate_gru_vs_lstm,
    simulate_lstm_cell_rollout,
    simulate_lstm_memory_highway,
    simulate_seq2seq_bottleneck,
)


# ---------------------------------------------------------------------------
# Scene 06: LSTM Cell Highway & Forget Gate (12 beats)
# ---------------------------------------------------------------------------

class LstmCellForgetGateScene(SciVidScene):
    scene_id = "s06_lstm_cell_forget_gate"
    default_duration_s = 86.0

    def construct(self):
        from manim import (
            Arrow, Axes, Circle, Create, DashedVMobject, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, ManimColor, MathTex, RIGHT, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("An additive cell highway carries gradients across time")
        headline.to_edge(UP, buff=0.34)

        sim = simulate_lstm_memory_highway(forget_f=0.97, input_i=0.15, n_steps=45)

        # Top schematic strip: Additive cell state conveyor c_{t-1} -> (x f_t) -> (+ i_t c~_t) -> c_t
        hy = 2.28
        hw_arrow = Arrow([-5.4, hy, 0.0], [5.4, hy, 0.0], buff=0.02, color=ManimColor("#4ADE80"), stroke_width=4.2)
        c_prev_lbl = MathTex(r"c_{t-1}", font_size=28, color=ManimColor("#4ADE80")).next_to([-5.4, hy, 0.0], LEFT, buff=0.14)
        c_next_lbl = MathTex(r"c_t", font_size=28, color=ManimColor("#4ADE80")).next_to([5.4, hy, 0.0], RIGHT, buff=0.14)

        op_f = VGroup(
            Circle(radius=0.28, fill_color=ManimColor("#141C2B"), fill_opacity=1.0, stroke_color=self.accent_alt(), stroke_width=2.6),
            MathTex(r"\times f_t", font_size=23, color=self.accent_alt()),
        ).move_to([-1.85, hy, 0.0])
        op_add = VGroup(
            Circle(radius=0.28, fill_color=ManimColor("#141C2B"), fill_opacity=1.0, stroke_color=self.accent(), stroke_width=2.6),
            MathTex(r"+", font_size=26, color=self.accent()),
        ).move_to([1.85, hy, 0.0])
        add_tag = MathTex(r"i_t \odot \tilde{c}_t", font_size=24, color=self.accent()).next_to(op_add, UP, buff=0.08)
        highway_grp = VGroup(hw_arrow, c_prev_lbl, c_next_lbl, op_f, op_add, add_tag)

        # Left framed plot: Stored memory c_t vs Vanilla RNN h_t across 45 steps
        ax_l, _, fr_l = _make_plot_axes(
            self, center=(-3.25, -0.45, 0.0), x_len=5.35, y_len=2.85,
            x_range=(0.0, 45.0, 15.0), y_range=(-0.25, 1.20, 0.5))
        xl_lab = MathTex(r"\text{Time step } t", font_size=24, color=self.ink()).next_to(fr_l, DOWN, buff=0.06)
        yl_lab = MathTex(r"\text{Stored memory}", font_size=24, color=self.ink()).next_to(fr_l, UP, buff=0.08)

        c_lstm_m = VMobject(color=ManimColor("#4ADE80"), stroke_width=3.8).set_points_as_corners(
            [ax_l.c2p(float(t), float(np.clip(v, -0.22, 1.16))) for t, v in zip(sim["t"], sim["c_lstm"])])
        c_rnn_m = DashedVMobject(
            VMobject(color=self.accent_alt(), stroke_width=3.2).set_points_as_corners(
                [ax_l.c2p(float(t), float(np.clip(v, -0.22, 1.16))) for t, v in zip(sim["t"], sim["h_rnn"])]),
            num_dashes=26)
        leg_l = VGroup(
            _math_legend_entry(self, r"\text{LSTM } c_t\;(f=0.97)", ManimColor("#4ADE80"), font_size=20),
            _math_legend_entry(self, r"\text{Vanilla } h_t", self.accent_alt(), font_size=20),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        # Upper-right open sky (t in [22, 44], y in [0.80, 1.12]) stays >0.55 units clear above c_lstm (<=0.51 there)
        leg_l.align_to(fr_l, RIGHT).shift(LEFT * 0.16)
        leg_l.align_to(fr_l, UP).shift(DOWN * 0.14)

        # Right framed semi-log plot: Backward gradient gain f^{lag} vs vanilla rho^{lag}
        ax_r = Axes(
            x_range=[0.0, 45.0, 15.0], y_range=[-6.5, 0.3, 2.0],
            x_length=5.35, y_length=2.85,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False},
        ).move_to([3.25, -0.45, 0.0])
        fr_r = _frame_axes(self, ax_r, (0.0, 45.0), (-6.5, 0.3), 2.0)
        xr_lab = MathTex(r"\text{Lag } (T - k)", font_size=24, color=self.ink()).next_to(fr_r, DOWN, buff=0.06)
        yr_lab = MathTex(r"\log_{10}(\text{gradient gain})", font_size=24, color=self.ink()).next_to(fr_r, UP, buff=0.08)

        g_lstm_c = VMobject(color=ManimColor("#4ADE80"), stroke_width=3.8).set_points_as_corners(
            [ax_r.c2p(float(t), float(np.clip(np.log10(max(1e-7, v)), -6.35, 0.2))) for t, v in zip(sim["t"], sim["grad_lstm"])])
        g_rnn_c = DashedVMobject(
            VMobject(color=self.accent_alt(), stroke_width=3.2).set_points_as_corners(
                [ax_r.c2p(float(t), float(np.clip(np.log10(max(1e-7, v)), -6.35, 0.2))) for t, v in zip(sim["t"], sim["grad_rnn"])]),
            num_dashes=26)
        leg_r = VGroup(
            _math_legend_entry(self, r"\partial c_T/\partial c_k \approx f^{\text{lag}}", ManimColor("#4ADE80"), font_size=20),
            _math_legend_entry(self, r"\text{Vanilla } \rho^{\text{lag}}", self.accent_alt(), font_size=20),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08)
        leg_r.align_to(fr_r, LEFT).shift(RIGHT * 0.16)
        leg_r.align_to(fr_r, DOWN).shift(UP * 0.14)

        # Bottom equations: Cell update + forget gate -> backward product (swapped cleanly)
        eq_cell = VGroup(
            MathTex(r"c_t", font_size=31, color=ManimColor("#4ADE80")),
            MathTex("=", font_size=31, color=self.ink()),
            MathTex(r"f_t \odot c_{t-1} + i_t \odot \tilde{c}_t, \quad f_t = \sigma(W_f[h_{t-1}, x_t] + b_f)", font_size=31, color=self.ink()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.22)

        eq_grad = MathTex(
            r"\frac{\partial c_T}{\partial c_k} \approx \prod_{j=k+1}^{T} \operatorname{diag}(f_j) \qquad (b_f > 0 \;\Rightarrow\; f_j \approx 1)",
            font_size=30, color=ManimColor("#4ADE80")).to_edge(DOWN, buff=0.22)

        # Beat 0 & 1: Headline + top cell highway strip
        self.play_for_beat(0, FadeIn(headline), total_beats=12, frac=1.00)
        self.play_for_beat(1, FadeIn(hw_arrow), FadeIn(c_prev_lbl), FadeIn(c_next_lbl), total_beats=12, frac=1.00)

        # Beat 2 & 3: Additive cell equation + forget / input gate nodes on highway
        self.play_for_beat(2, Write(eq_cell), total_beats=12, frac=1.00)
        self.play_for_beat(3, FadeIn(op_f), FadeIn(op_add), FadeIn(add_tag), total_beats=12, frac=1.00)

        # Beat 4, 5 & 6: Highlight forget gate f_t dimmer switch
        self.play_for_beat(4, Indicate(eq_cell[2], color=self.accent_alt(), scale_factor=1.0), total_beats=12, frac=1.00)
        self.play_for_beat(5, Indicate(op_f, color=self.accent_alt(), scale_factor=1.0), total_beats=12, frac=1.00)
        self.play_for_beat(6, Indicate(hw_arrow, color=ManimColor("#4ADE80"), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 7: Swap bottom equation cleanly -> backward gradient highway + right gradient-gain plot
        self.play_for_beat(7, FadeOut(eq_cell), total_beats=12, frac=0.35)
        self.play_for_beat(
            7, Write(eq_grad), FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab),
            Create(g_rnn_c), Create(g_lstm_c), FadeIn(leg_r), total_beats=12, frac=1.00)

        # Beat 8: Draw BOTH Vanilla h_t and green LSTM c_t + legend entries comfortably BEFORE hero capture (~75-80%)
        self.play_for_beat(
            8, FadeIn(fr_l), FadeIn(xl_lab), FadeIn(yl_lab),
            Create(c_rnn_m), Create(c_lstm_m), FadeIn(leg_l), total_beats=12, frac=1.00)

        # Beat 9: Spotlight the 45-step memory comparison frame
        self.play_for_beat(9, Indicate(c_lstm_m, color=ManimColor("#4ADE80"), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 10: Spotlight vanilla decay vs green LSTM holding past step 40
        self.play_for_beat(
            10, Indicate(c_rnn_m, color=self.accent_alt(), scale_factor=1.0),
            Indicate(c_lstm_m, color=ManimColor("#4ADE80"), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Scene 07 (LSTM Input & Output Gates)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(highway_grp),
            FadeOut(fr_l), FadeOut(xl_lab), FadeOut(yl_lab), FadeOut(c_lstm_m), FadeOut(c_rnn_m), FadeOut(leg_l),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab), FadeOut(g_lstm_c), FadeOut(g_rnn_c), FadeOut(leg_r),
            FadeOut(eq_grad))


# ---------------------------------------------------------------------------
# Scene 07: LSTM Input & Output Gates in Action (11 beats)
# ---------------------------------------------------------------------------

class LstmInputOutputGatesScene(SciVidScene):
    scene_id = "s07_lstm_input_output_gates"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Arrow, Create, DashedVMobject, DOWN, FadeIn, FadeOut, Indicate, LEFT,
            ManimColor, MathTex, Rectangle, RIGHT, RoundedRectangle, UP, VGroup,
            VMobject, Write,
        )

        headline = self.make_text("Write and read valves guard stored cell memory")
        headline.to_edge(UP, buff=0.34)

        sim = simulate_lstm_cell_rollout(n_steps=28)

        # Left side: Clean 4-block LSTM internal gate box diagram (shifted slightly up for 2-line bottom equation)
        outer = RoundedRectangle(
            corner_radius=0.14, width=5.35, height=3.45,
            fill_color=ManimColor("#141B27"), fill_opacity=0.92,
            stroke_color=ManimColor("#5B7090"), stroke_width=2.0).move_to([-3.30, 0.56, 0.0])
        hw_in = Arrow([-6.20, 1.70, 0.0], [-0.40, 1.70, 0.0], buff=0.02, color=ManimColor("#4ADE80"), stroke_width=3.6)
        hw_tag = MathTex(r"c_{t-1} \longrightarrow c_t", font_size=24, color=ManimColor("#4ADE80")).next_to(hw_in, UP, buff=0.06)

        gate_specs = [
            (r"f_t", 0.96, self.accent_alt(), -5.00),
            (r"i_t", 0.94, ManimColor("#4ADE80"), -3.88),
            (r"\tilde{c}_t", 0.87, self.highlight(), -2.76),
            (r"o_t", 0.92, self.accent(), -1.64),
        ]
        gate_bars = VGroup()
        for glbl, gval, col, gx in gate_specs:
            bg = Rectangle(width=0.68, height=1.45, fill_color=ManimColor("#1B2436"), fill_opacity=0.95,
                           stroke_color=col, stroke_width=2.0).move_to([gx, 0.38, 0.0])
            fh = max(0.08, gval * 1.35)
            fill = Rectangle(width=0.58, height=fh, fill_color=col, fill_opacity=0.78, stroke_width=0.0)
            fill.move_to([gx, 0.38 - 0.725 + 0.5 * fh, 0.0])
            lt = MathTex(glbl, font_size=26, color=col).next_to(bg, DOWN, buff=0.09)
            gate_bars.add(VGroup(bg, fill, lt))

        bus_lbl = MathTex(r"[h_{t-1},\; x_t]", font_size=24, color=self.ink()).move_to([-3.30, -0.96, 0.0])
        cell_diag = VGroup(outer, hw_in, hw_tag, gate_bars, bus_lbl)

        # Right side: Real multi-step LSTM rollout showing write (t=3..4), shield (t=6..20), read (t=21..23)
        ax_r, _, fr_r = _make_plot_axes(
            self, center=(3.30, 0.56, 0.0), x_len=5.35, y_len=3.45,
            x_range=(0.0, 27.0, 9.0), y_range=(-0.18, 1.85, 0.5))
        xr_lab = MathTex(r"\text{Time step } t", font_size=25, color=self.ink()).next_to(fr_r, DOWN, buff=0.08)
        yr_lab = MathTex(r"\text{Cell } c_t,\; \text{Hidden } h_t,\; \text{Gates}", font_size=23, color=self.ink()).next_to(fr_r, UP, buff=0.08)

        def tr(vals, col, sw=3.6):
            return VMobject(color=col, stroke_width=sw).set_points_as_corners(
                [ax_r.c2p(float(t), float(np.clip(v, -0.15, 1.80))) for t, v in zip(sim["t"], vals)])

        c_gate_i = DashedVMobject(tr(sim["i"], self.highlight(), 2.8), num_dashes=28)
        c_gate_o = DashedVMobject(tr(sim["o"], self.accent_alt(), 2.8), num_dashes=28)
        c_cell = tr(sim["c"], ManimColor("#4ADE80"), 4.0)
        c_hid = tr(sim["h"], self.accent(), 3.8)

        leg_r = VGroup(
            _math_legend_entry(self, r"c_t\;\text{(cell)}", ManimColor("#4ADE80"), font_size=20),
            _math_legend_entry(self, r"h_t\;\text{(output)}", self.accent(), font_size=20),
            _math_legend_entry(self, r"i_t\;\text{(write)}", self.highlight(), font_size=20),
            _math_legend_entry(self, r"o_t\;\text{(read)}", self.accent_alt(), font_size=20),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.07)
        leg_r.align_to(fr_r, RIGHT).shift(LEFT * 0.14)
        leg_r.align_to(fr_r, UP).shift(DOWN * 0.12)

        # Bottom 2-line equation block including candidate \tilde{c}_t (zero overlap with diagrams above)
        eq_io_top = MathTex(
            r"i_t = \sigma(W_i[h_{t-1}, x_t] + b_i), \qquad \tilde{c}_t = \tanh(W_c[h_{t-1}, x_t] + b_c)",
            font_size=25, color=self.ink())
        eq_io_bot = MathTex(
            r"o_t = \sigma(W_o[h_{t-1}, x_t] + b_o), \qquad h_t = o_t \odot \tanh(c_t)",
            font_size=25, color=self.ink())
        eq_io = VGroup(eq_io_top, eq_io_bot).arrange(DOWN, buff=0.14).to_edge(DOWN, buff=0.22)
        eq_p = MathTex(
            r"P_{\mathrm{LSTM}} = 4\,d_h\,(d_h + d_x + 1) \quad (4\times \text{ vanilla cell weights})",
            font_size=29, color=self.highlight()).to_edge(DOWN, buff=0.28)

        # Beat 0 & 1: Headline + left 4-gate LSTM schematic
        self.play_for_beat(0, FadeIn(headline), total_beats=11, frac=1.00)
        self.play_for_beat(1, FadeIn(cell_diag), total_beats=11, frac=1.00)

        # Beat 2 & 3: Write gate equations (including \tilde{c}_t) + highlight i_t and candidate \tilde{c}_t bars
        self.play_for_beat(2, Write(eq_io), total_beats=11, frac=1.00)
        self.play_for_beat(3, Indicate(gate_bars[1], color=ManimColor("#4ADE80"), scale_factor=1.0), Indicate(gate_bars[2], color=self.highlight(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 4 & 5: Highlight selective writing & output gate o_t bar
        self.play_for_beat(4, Indicate(hw_in, color=ManimColor("#4ADE80"), scale_factor=1.0), total_beats=11, frac=1.00)
        self.play_for_beat(5, Indicate(gate_bars[3], color=self.accent(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 6: Reveal right rollout frame + write spike i_t immediately
        self.play_for_beat(6, FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), Create(c_gate_i), FadeIn(leg_r[2]), total_beats=11, frac=1.00)

        # Beat 7: Draw cell state c_t and shielded output h_t
        self.play_for_beat(7, Create(c_cell), FadeIn(leg_r[0]), Create(c_hid), FadeIn(leg_r[1]), total_beats=11, frac=1.00)

        # Beat 8: Draw read gate o_t AND legend entry BEFORE hero capture (~75-80%)
        self.play_for_beat(8, Create(c_gate_o), FadeIn(leg_r[3]), total_beats=11, frac=1.00)

        # Beat 9: Spotlight read gate o_t opening to read c_t into h_t
        self.play_for_beat(
            9, Indicate(c_gate_o, color=self.accent_alt(), scale_factor=1.0),
            Indicate(c_hid, color=self.accent(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 10: Swap bottom equation cleanly -> 4x parameter count P_LSTM, then fade out into GRU
        self.play_for_beat(10, FadeOut(eq_io), total_beats=11, frac=0.22)
        self.play_for_beat(10, Write(eq_p), total_beats=11, frac=0.60)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(cell_diag),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab),
            FadeOut(c_gate_i), FadeOut(c_gate_o), FadeOut(c_cell), FadeOut(c_hid), FadeOut(leg_r),
            FadeOut(eq_p))


# ---------------------------------------------------------------------------
# Scene 08: GRU Simplified Two-Gate Memory (11 beats)
# ---------------------------------------------------------------------------

class GruTwoGateMemoryScene(SciVidScene):
    scene_id = "s08_gru_two_gate_memory"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Arrow, Circle, Create, DashedLine, DashedVMobject, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, Line, ManimColor, MathTex, Rectangle, RIGHT,
            RoundedRectangle, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Coupled update and reset gates trim cell size")
        headline.to_edge(UP, buff=0.34)

        sim = simulate_gru_vs_lstm(z_gate=0.25, r_gate=0.70, n_steps=30, d_h=256)

        # Center GRU cell schematic (Beats 0..5, zero blank center canvas, clean orthogonal routing)
        gru_outer = RoundedRectangle(
            corner_radius=0.14, width=8.80, height=3.65,
            fill_color=ManimColor("#141B27"), fill_opacity=0.92,
            stroke_color=ManimColor("#5B7090"), stroke_width=2.0).move_to([0.0, 0.38, 0.0])

        hy = 1.50
        h_in_lbl = MathTex(r"h_{t-1}", font_size=28, color=ManimColor("#4ADE80")).move_to([-5.05, hy, 0.0])
        h_out_lbl = MathTex(r"h_t", font_size=28, color=ManimColor("#4ADE80")).move_to([5.00, hy, 0.0])
        lane_left = Arrow([-4.55, hy, 0.0], [-2.56, hy, 0.0], buff=0.02, color=ManimColor("#4ADE80"), stroke_width=3.8, tip_length=0.16)
        lane_mid = Arrow([-1.84, hy, 0.0], [2.24, hy, 0.0], buff=0.02, color=ManimColor("#4ADE80"), stroke_width=3.8, tip_length=0.16)
        lane_right = Arrow([2.96, hy, 0.0], [4.55, hy, 0.0], buff=0.02, color=ManimColor("#4ADE80"), stroke_width=3.8, tip_length=0.16)
        x_in_arr = Arrow([-3.55, -1.95, 0.0], [-3.55, -1.12, 0.0], buff=0.02, color=self.accent(), stroke_width=2.8, tip_length=0.16)
        x_in_lbl = MathTex(r"x_t", font_size=26, color=self.accent()).next_to(x_in_arr, LEFT, buff=0.10)
        bus_h = Line([-3.55, -1.12, 0.0], [2.60, -1.12, 0.0], color=ManimColor("#6E84A2"), stroke_width=2.0)
        gru_highway_base = VGroup(h_in_lbl, h_out_lbl, lane_left, lane_mid, lane_right, x_in_arr, x_in_lbl, bus_h)

        node_keep = VGroup(
            Circle(radius=0.32, fill_color=ManimColor("#161E2E"), fill_opacity=1.0, stroke_color=self.accent(), stroke_width=2.4),
            MathTex(r"\times", font_size=24, color=self.accent()),
        ).move_to([-2.20, hy, 0.0])
        keep_tag = MathTex(r"1 - z_t", font_size=22, color=self.accent()).next_to(node_keep, UP, buff=0.08)

        node_add = VGroup(
            Circle(radius=0.30, fill_color=ManimColor("#161E2E"), fill_opacity=1.0, stroke_color=ManimColor("#4ADE80"), stroke_width=2.4),
            MathTex(r"+", font_size=24, color=ManimColor("#4ADE80")),
        ).move_to([2.60, hy, 0.0])

        node_write = VGroup(
            Circle(radius=0.26, fill_color=ManimColor("#161E2E"), fill_opacity=1.0, stroke_color=self.accent(), stroke_width=2.4),
            MathTex(r"\times", font_size=22, color=self.accent()),
        ).move_to([2.60, 0.62, 0.0])

        blk_z = VGroup(
            RoundedRectangle(corner_radius=0.10, width=1.60, height=0.72, fill_color=ManimColor("#1A2436"), fill_opacity=0.96, stroke_color=self.accent(), stroke_width=2.2),
            MathTex(r"z_t = \sigma(\cdot)", font_size=23, color=self.accent()),
        ).move_to([-2.20, -0.35, 0.0])
        blk_r = VGroup(
            RoundedRectangle(corner_radius=0.10, width=1.60, height=0.72, fill_color=ManimColor("#1A2436"), fill_opacity=0.96, stroke_color=self.highlight(), stroke_width=2.2),
            MathTex(r"r_t = \sigma(\cdot)", font_size=23, color=self.highlight()),
        ).move_to([0.20, -0.35, 0.0])
        blk_cand = VGroup(
            RoundedRectangle(corner_radius=0.10, width=1.70, height=0.72, fill_color=ManimColor("#1A2436"), fill_opacity=0.96, stroke_color=ManimColor("#4ADE80"), stroke_width=2.2),
            MathTex(r"\tilde{h}_t = \tanh(\cdot)", font_size=22, color=ManimColor("#4ADE80")),
        ).move_to([2.60, -0.35, 0.0])

        bus_taps = VGroup(
            Arrow([-2.20, -1.12, 0.0], [-2.20, -0.73, 0.0], buff=0.01, color=ManimColor("#6E84A2"), stroke_width=2.0, tip_length=0.12),
            Arrow([0.20, -1.12, 0.0], [0.20, -0.73, 0.0], buff=0.01, color=ManimColor("#6E84A2"), stroke_width=2.0, tip_length=0.12),
            Arrow([2.60, -1.12, 0.0], [2.60, -0.73, 0.0], buff=0.01, color=ManimColor("#6E84A2"), stroke_width=2.0, tip_length=0.12),
        )
        cand_up1 = Arrow([2.60, 0.03, 0.0], [2.60, 0.34, 0.0], buff=0.01, color=ManimColor("#4ADE80"), stroke_width=2.6, tip_length=0.14)
        cand_up2 = Arrow([2.60, 0.90, 0.0], [2.60, 1.18, 0.0], buff=0.01, color=ManimColor("#4ADE80"), stroke_width=2.6, tip_length=0.14)
        gru_blocks = VGroup(node_keep, keep_tag, node_add, node_write, blk_z, blk_r, blk_cand, bus_taps, cand_up1, cand_up2)

        # Coupled update gate z_t links: straight up to (1 - z_t) AND clean horizontal branch to (* z_t)
        z_up = Arrow([-2.20, 0.03, 0.0], [-2.20, 1.16, 0.0], buff=0.01, color=self.accent(), stroke_width=2.6, tip_length=0.14)
        z_branch = Arrow([-2.20, 0.62, 0.0], [2.32, 0.62, 0.0], buff=0.01, color=self.accent(), stroke_width=2.6, tip_length=0.14)
        z_tag = MathTex(r"z_t", font_size=22, color=self.accent()).move_to([0.20, 0.88, 0.0])
        gru_z_links = VGroup(z_up, z_branch, z_tag)

        # Reset gate r_t link scaling prior state into candidate \tilde{h}_t
        r_to_cand = Arrow([1.02, -0.35, 0.0], [1.73, -0.35, 0.0], buff=0.01, color=self.highlight(), stroke_width=2.8, tip_length=0.14)
        r_tag = MathTex(r"r_t \odot h_{t-1}", font_size=19, color=self.highlight()).move_to([1.38, 0.22, 0.0])
        gru_r_link = VGroup(r_to_cand, r_tag)

        gru_cell_grp = VGroup(gru_outer, gru_highway_base, gru_blocks, gru_z_links, gru_r_link)

        # Left framed plot: GRU h_t vs matched LSTM h_t across +/- pulses
        ax_l, _, fr_l = _make_plot_axes(
            self, center=(-3.25, 0.34, 0.0), x_len=5.35, y_len=3.55,
            x_range=(0.0, 30.0, 10.0), y_range=(-1.05, 1.05, 0.5))
        xl_lab = MathTex(r"\text{Time step } t", font_size=25, color=self.ink()).next_to(fr_l, DOWN, buff=0.08)
        yl_lab = MathTex(r"\text{Hidden state } h_t", font_size=25, color=self.ink()).next_to(fr_l, UP, buff=0.08)
        z0 = DashedLine(ax_l.c2p(0.0, 0.0), ax_l.c2p(30.0, 0.0), color=ManimColor("#5B6E8B"), stroke_width=1.5)

        c_lstm = DashedVMobject(
            VMobject(color=self.accent(), stroke_width=3.2).set_points_as_corners(
                [ax_l.c2p(float(t), float(v)) for t, v in zip(sim["t"], sim["h_lstm"])]),
            num_dashes=28)
        c_gru = VMobject(color=ManimColor("#4ADE80"), stroke_width=4.0).set_points_as_corners(
            [ax_l.c2p(float(t), float(v)) for t, v in zip(sim["t"], sim["h_gru"])])

        leg_l = VGroup(
            _math_legend_entry(self, r"\text{GRU (2 gates, 3 blocks)}", ManimColor("#4ADE80"), font_size=18),
            _math_legend_entry(self, r"\text{Matched LSTM (3 gates, 4 blocks)}", self.accent(), font_size=18),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.09)
        leg_l.align_to(fr_l, RIGHT).shift(LEFT * 0.14)
        leg_l.align_to(fr_l, UP).shift(DOWN * 0.14)

        # Right side: Exact parameter budget comparison bars (LSTM 100%, GRU 75%, Vanilla 25%)
        bar_title = MathTex(r"\text{Cell Weights }(d_x = d_h = 256)", font_size=29, color=self.ink()).move_to([3.30, 1.95, 0.0])
        specs = [
            ("LSTM", 1.00, f"{sim['p_lstm']:,} (100%)", self.accent(), 1.05),
            ("GRU", 0.75, f"{sim['p_gru']:,} (75%)", ManimColor("#4ADE80"), 0.05),
            ("Vanilla", 0.25, f"{sim['p_rnn']:,} (25%)", self.accent_alt(), -0.95),
        ]
        bar_grp = VGroup()
        max_w = 3.55
        left_x = 1.60
        for name, frac, tag, col, yp in specs:
            lbl = self.make_text(name, color=col).scale(0.56).move_to([left_x - 0.85, yp, 0.0])
            bg = Rectangle(width=max_w, height=0.46, fill_color=ManimColor("#1A2232"), fill_opacity=0.95,
                           stroke_color=ManimColor("#415270"), stroke_width=1.4).move_to([left_x + 0.5 * max_w, yp, 0.0])
            fg = Rectangle(width=max_w * frac, height=0.42, fill_color=col, fill_opacity=0.88, stroke_width=0.0)
            fg.move_to([left_x + 0.5 * max_w * frac, yp, 0.0])
            t_lbl = self.make_text(tag, color=self.ink()).scale(0.45).next_to(bg, DOWN, buff=0.06).align_to(bg, LEFT)
            bar_grp.add(VGroup(lbl, bg, fg, t_lbl))

        # Bottom GRU equations
        eq_gru = VGroup(
            MathTex(r"h_t", font_size=30, color=ManimColor("#4ADE80")),
            MathTex("=", font_size=30, color=self.ink()),
            MathTex(r"(1 - z_t)\odot h_{t-1} + z_t\odot\tilde{h}_t, \quad \tilde{h}_t = \tanh(W_h(r_t\odot h_{t-1}) + W_x x_t + b)", font_size=26, color=self.ink()),
        ).arrange(RIGHT, buff=0.20).to_edge(DOWN, buff=0.24)

        eq_ratio = MathTex(
            r"P_{\mathrm{GRU}} = 3\,d_h(d_h + d_x + 1) = \tfrac{3}{4}\,P_{\mathrm{LSTM}}",
            font_size=30, color=ManimColor("#4ADE80")).to_edge(DOWN, buff=0.24)

        # Beat 0: Headline + GRU cell outline & single h_{t-1} -> h_t memory highway immediately
        self.play_for_beat(0, FadeIn(headline), FadeIn(gru_outer), FadeIn(gru_highway_base), total_beats=11, frac=1.00)

        # Beat 1: Write GRU equation + reveal internal blocks (z_t, r_t, \tilde{h}_t, nodes)
        self.play_for_beat(1, Write(eq_gru), FadeIn(gru_blocks), total_beats=11, frac=1.00)

        # Beat 2: Connect coupled update gate z_t -> (1 - z_t) and z_t (scale_factor=1.0 prevents collision)
        self.play_for_beat(
            2, FadeIn(gru_z_links), Indicate(blk_z, color=self.accent(), scale_factor=1.0),
            Indicate(eq_gru[2], color=ManimColor("#4ADE80"), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 3: Highlight z_t ~ 0 copying prior state h_{t-1} straight ahead
        self.play_for_beat(
            3, Indicate(lane_left, color=ManimColor("#4ADE80"), scale_factor=1.0),
            Indicate(node_keep, color=ManimColor("#4ADE80"), scale_factor=1.0),
            Indicate(eq_gru[0], color=ManimColor("#4ADE80"), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 4: Highlight z_t -> 1 blending fresh candidate \tilde{h}_t
        self.play_for_beat(
            4, Indicate(blk_cand, color=self.accent(), scale_factor=1.0),
            Indicate(node_write, color=self.accent(), scale_factor=1.0),
            Indicate(eq_gru[2], color=self.accent(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 5: Connect and highlight reset gate r_t scaling prior state inside candidate \tilde{h}_t
        self.play_for_beat(
            5, FadeIn(gru_r_link), Indicate(blk_r, color=self.highlight(), scale_factor=1.0),
            Indicate(eq_gru[2], color=self.highlight(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 6: Smoothly cross-fade GRU schematic into pulse response plot
        self.play_for_beat(
            6, FadeOut(gru_outer), FadeOut(gru_highway_base), FadeOut(gru_blocks),
            FadeOut(gru_z_links), FadeOut(gru_r_link), total_beats=11, frac=0.35)
        self.play_for_beat(
            6, FadeIn(fr_l), FadeIn(xl_lab), FadeIn(yl_lab), Create(z0),
            Create(c_lstm), Create(c_gru), FadeIn(leg_l), total_beats=11, frac=1.00)

        # Beat 7: Spotlight GRU tracking LSTM + reveal parameter comparison bars BEFORE hero capture
        self.play_for_beat(
            7, Indicate(c_gru, color=ManimColor("#4ADE80"), scale_factor=1.0),
            FadeIn(bar_title), FadeIn(bar_grp), total_beats=11, frac=1.00)

        # Beat 8: Swap bottom equation cleanly -> 3/4 parameter count
        self.play_for_beat(8, FadeOut(eq_gru), total_beats=11, frac=0.35)
        self.play_for_beat(8, Write(eq_ratio), total_beats=11, frac=1.00)

        # Beat 9: Highlight 75% GRU savings bar
        self.play_for_beat(9, Indicate(bar_grp[1], color=ManimColor("#4ADE80"), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 10: Fade out into Scene 09 (Bidirectional & Deep Multi-Layer RNNs)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_l), FadeOut(xl_lab), FadeOut(yl_lab), FadeOut(z0),
            FadeOut(c_lstm), FadeOut(c_gru), FadeOut(leg_l),
            FadeOut(bar_title), FadeOut(bar_grp), FadeOut(eq_ratio))


# ---------------------------------------------------------------------------
# Scene 09: Bidirectional & Deep Multi-Layer RNNs (11 beats)
# ---------------------------------------------------------------------------

class BidirectionalDeepRnnsScene(SciVidScene):
    scene_id = "s09_bidirectional_deep_rnns"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Arrow, DOWN, FadeIn, FadeOut, Indicate, LEFT, ManimColor, MathTex,
            RIGHT, RoundedRectangle, UP, VGroup, Write,
        )

        headline = self.make_text("Forward and backward sweeps fuse full context")
        headline.to_edge(UP, buff=0.34)

        bi_sim = simulate_bidirectional_context(n_layers=2)
        tokens = bi_sim["tokens"]  # ["The", "bank", "by", "the", "river", "floods", "fast"]
        n_tok = len(tokens)
        xs = np.linspace(-5.10, 5.10, n_tok)

        y_tok = -1.65
        y_l1 = -0.25
        y_l2 = 1.35

        # Token labels along bottom
        tok_grp = VGroup()
        for idx, (tok, xp) in enumerate(zip(tokens, xs)):
            col = self.highlight() if idx == 1 else (ManimColor("#4ADE80") if idx == 4 else self.ink())
            t_m = self.make_text(tok, color=col).scale(0.62).move_to([xp, y_tok, 0.0])
            tok_grp.add(t_m)

        # Layer 1 & Layer 2 cells
        l1_nodes = VGroup()
        l2_nodes = VGroup()
        up_links = VGroup()
        fwd_l1 = VGroup()
        bwd_l1 = VGroup()
        fwd_l2 = VGroup()
        bwd_l2 = VGroup()

        for idx, xp in enumerate(xs):
            c1 = RoundedRectangle(
                corner_radius=0.10, width=0.88, height=0.62,
                fill_color=ManimColor("#161E2E"), fill_opacity=0.95,
                stroke_color=self.highlight() if idx == 1 else self.accent(), stroke_width=2.0).move_to([xp, y_l1, 0.0])
            t1 = MathTex(rf"h_{idx+1}^{{(1)}}", font_size=22, color=self.ink()).move_to(c1.get_center())
            l1_nodes.add(VGroup(c1, t1))

            c2 = RoundedRectangle(
                corner_radius=0.10, width=0.88, height=0.62,
                fill_color=ManimColor("#161E2E"), fill_opacity=0.95,
                stroke_color=self.highlight() if idx == 1 else ManimColor("#4ADE80"), stroke_width=2.0).move_to([xp, y_l2, 0.0])
            t2 = MathTex(rf"h_{idx+1}^{{(2)}}", font_size=22, color=self.ink()).move_to(c2.get_center())
            l2_nodes.add(VGroup(c2, t2))

            a_in = Arrow([xp, y_tok + 0.30, 0.0], [xp, y_l1 - 0.34, 0.0], buff=0.02, color=ManimColor("#6E84A2"), stroke_width=2.0)
            a_up = Arrow([xp, y_l1 + 0.34, 0.0], [xp, y_l2 - 0.34, 0.0], buff=0.02, color=ManimColor("#6E84A2"), stroke_width=2.0)
            up_links.add(VGroup(a_in, a_up))

            if idx < n_tok - 1:
                nx = xs[idx + 1]
                fwd_l1.add(Arrow([xp + 0.46, y_l1 + 0.12, 0.0], [nx - 0.46, y_l1 + 0.12, 0.0],
                                 buff=0.02, color=ManimColor("#4ADE80"), stroke_width=2.8))
                bwd_l1.add(Arrow([nx - 0.46, y_l1 - 0.12, 0.0], [xp + 0.46, y_l1 - 0.12, 0.0],
                                 buff=0.02, color=self.accent(), stroke_width=2.8))
                fwd_l2.add(Arrow([xp + 0.46, y_l2 + 0.12, 0.0], [nx - 0.46, y_l2 + 0.12, 0.0],
                                 buff=0.02, color=ManimColor("#4ADE80"), stroke_width=2.8))
                bwd_l2.add(Arrow([nx - 0.46, y_l2 - 0.12, 0.0], [xp + 0.46, y_l2 - 0.12, 0.0],
                                 buff=0.02, color=self.accent(), stroke_width=2.8))

        l1_tag = MathTex(r"\ell = 1", font_size=26, color=self.ink()).move_to([-6.10, y_l1, 0.0])
        l2_tag = MathTex(r"\ell = 2", font_size=26, color=self.ink()).move_to([-6.10, y_l2, 0.0])

        # Real sensitivity badge proving forward-only = 0.00 vs bidirectional > 0 at "bank"!
        sens_uni = MathTex(
            rf"\text{{Forward-only cue at bank: }} {bi_sim['uni_sensitivity_bank']:.2f}",
            font_size=24, color=self.accent_alt()).move_to([-3.10, 2.30, 0.0])
        sens_bi = MathTex(
            rf"\text{{Bidirectional cue at bank: }} {bi_sim['bi_sensitivity_bank']:.2f}",
            font_size=24, color=ManimColor("#4ADE80")).move_to([3.10, 2.30, 0.0])

        eq_bi = VGroup(
            MathTex(r"h_t^{(\ell)}", font_size=33, color=self.highlight()),
            MathTex("=", font_size=33, color=self.ink()),
            MathTex(r"\bigl[\,\overrightarrow{h}_t^{(\ell)} \;\|\; \overleftarrow{h}_t^{(\ell)}\,\bigr], \qquad \ell = 1, \dots, L", font_size=33, color=self.ink()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.22)

        # Beat 0 & 1: Headline + sentence tokens highlighting ambiguous "bank" and future cue "river"
        self.play_for_beat(0, FadeIn(headline), FadeIn(tok_grp), total_beats=11, frac=1.00)
        self.play_for_beat(1, Indicate(tok_grp[1], color=self.highlight()), Indicate(tok_grp[4], color=ManimColor("#4ADE80")), total_beats=11, frac=1.00)

        # Beat 2 & 3: Layer 1 nodes + forward left-to-right pass
        self.play_for_beat(2, FadeIn(l1_nodes), FadeIn(l1_tag), FadeIn(VGroup(*[g[0] for g in up_links])), total_beats=11, frac=1.00)
        self.play_for_beat(3, FadeIn(fwd_l1), total_beats=11, frac=1.00)

        # Beat 4: Write bidirectional concatenation equation
        self.play_for_beat(4, Write(eq_bi), total_beats=11, frac=1.00)

        # Beat 5: Add backward right-to-left blue sweep carrying "river" straight back to "bank"!
        self.play_for_beat(5, FadeIn(bwd_l1), total_beats=11, frac=1.00)

        # Beat 6 & 7: Show real sensitivity readouts (Forward = 0.00 vs Bidirectional > 0)
        self.play_for_beat(6, FadeIn(sens_uni), total_beats=11, frac=1.00)
        self.play_for_beat(7, FadeIn(sens_bi), Indicate(l1_nodes[1], color=self.highlight()), total_beats=11, frac=1.00)

        # Beat 8 & 9: Add second deep layer ell = 2 with bidirectional arrows
        self.play_for_beat(8, FadeIn(VGroup(*[g[1] for g in up_links])), FadeIn(l2_nodes), FadeIn(l2_tag), FadeIn(fwd_l2), FadeIn(bwd_l2), total_beats=11, frac=1.00)
        self.play_for_beat(9, Indicate(eq_bi, color=self.accent()), total_beats=11, frac=1.00)

        # Beat 10: Fade out into Scene 10 (Seq2Seq & Attention)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(tok_grp),
            FadeOut(l1_nodes), FadeOut(l2_nodes), FadeOut(up_links),
            FadeOut(fwd_l1), FadeOut(bwd_l1), FadeOut(fwd_l2), FadeOut(bwd_l2),
            FadeOut(l1_tag), FadeOut(l2_tag), FadeOut(sens_uni), FadeOut(sens_bi),
            FadeOut(eq_bi))


# ---------------------------------------------------------------------------
# Scene 10: Seq2Seq Encoder-Decoder Bottleneck & Attention Alignment (12 beats)
# ---------------------------------------------------------------------------

class Seq2SeqAttentionScene(SciVidScene):
    scene_id = "s10_seq2seq_attention"
    default_duration_s = 86.0

    def construct(self):
        from manim import (
            Create, DashedVMobject, DOWN, FadeIn, FadeOut, Indicate, LEFT,
            ManimColor, MathTex, Rectangle, RIGHT, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Dynamic attention breaks the single-vector bottleneck")
        headline.to_edge(UP, buff=0.34)

        bneck = simulate_seq2seq_bottleneck(bottle_dim=32)
        att = compute_attention_weights(temp=0.65, task="translate")

        # Left framed plot: Recall accuracy vs input length S (Fixed bottleneck c vs Attention)
        ax_l, _, fr_l = _make_plot_axes(
            self, center=(-3.20, 0.32, 0.0), x_len=5.05, y_len=3.45,
            x_range=(4.0, 48.0, 44.0), y_range=(0.0, 102.0, 50.0))
        tk_l_s, tk_l_l = _add_axis_ticks(self, ax_l, (4.0, 48.0), (0.0, 102.0), x_ticks=(10, 20, 40), y_ticks=(0, 50, 100), font_size=19)
        xl_lab = MathTex(r"\text{Source length } S", font_size=24, color=self.ink()).move_to([fr_l.get_x(), fr_l.get_bottom()[1] - 0.50, 0.0])
        yl_lab = MathTex(r"\text{Recall } [\%]", font_size=25, color=self.ink()).next_to(fr_l, UP, buff=0.08)

        c_fixed = VMobject(color=self.accent_alt(), stroke_width=4.0).set_points_as_corners(
            [ax_l.c2p(float(s), float(a)) for s, a in zip(bneck["S"], bneck["acc_fixed"])])
        c_attn = DashedVMobject(
            VMobject(color=ManimColor("#4ADE80"), stroke_width=3.6).set_points_as_corners(
                [ax_l.c2p(float(s), float(a)) for s, a in zip(bneck["S"], bneck["acc_attn"])]),
            num_dashes=26)

        leg_l = VGroup(
            _math_legend_entry(self, r"\text{Fixed } c\;(d=32)", self.accent_alt(), font_size=21),
            _math_legend_entry(self, r"\text{With Attention } c_t", ManimColor("#4ADE80"), font_size=21),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.09)
        leg_l.align_to(fr_l, LEFT).shift(RIGHT * 0.18)
        leg_l.align_to(fr_l, DOWN).shift(UP * 0.16)

        # Right side: Real 6x6 EN -> FR Softmax Attention Heatmap alpha_{t,s} (reconciled exact 1.00 row sums)
        hm_border, hm_cells, hm_labels = _make_heatmap_grid(
            self, att["alpha"], center=(3.35, 0.15, 0.0), box_side=3.30,
            row_labels=att["tgt"], col_labels=att["src"], show_vals=True)
        hm_title = MathTex(r"\text{Attention weights } \alpha_{t,s}", font_size=24, color=self.highlight()).next_to(hm_border, UP, buff=0.54)
        # Hollow gold highlight framing the swapped 2x2 block (onde/bleue <-> blue/wave) without filling the outer box
        swap_box = Rectangle(
            width=1.12, height=1.12, fill_opacity=0.0,
            stroke_color=self.highlight(), stroke_width=3.2,
        ).move_to([3.35, 0.15, 0.0])

        # Bottom equations: Seq2Seq fixed c -> Attention c_t, alpha_{t,s} (clean swap at frac=0.35)
        eq_s2s = MathTex(
            r"c = h_S^{\mathrm{enc}}, \qquad s_t = \mathrm{Dec}(s_{t-1}, y_{t-1}, c)",
            font_size=31, color=self.accent_alt()).to_edge(DOWN, buff=0.22)

        eq_att = MathTex(
            r"c_t = \sum_{s=1}^{S} \alpha_{t,s}\, h_s^{\mathrm{enc}}, \qquad \alpha_{t,s} = \frac{\exp(e_{t,s})}{\sum_{j=1}^{S}\exp(e_{t,j})}",
            font_size=29, color=ManimColor("#4ADE80")).to_edge(DOWN, buff=0.20)

        # Beat 0 & 1: Headline + Seq2Seq fixed bottleneck equation
        self.play_for_beat(0, FadeIn(headline), total_beats=12, frac=1.00)
        self.play_for_beat(1, Write(eq_s2s), total_beats=12, frac=1.00)

        # Beat 2 & 3: Highlight decoder update + reveal left recall chart with ticks & fixed bottleneck drop
        self.play_for_beat(2, Indicate(eq_s2s, color=self.accent_alt(), scale_factor=1.0), total_beats=12, frac=1.00)
        self.play_for_beat(
            3, FadeIn(fr_l), FadeIn(tk_l_s), FadeIn(tk_l_l), FadeIn(xl_lab), FadeIn(yl_lab),
            Create(c_fixed), FadeIn(leg_l[0]), total_beats=12, frac=1.00)

        # Beat 4: Highlight severe bottleneck drop past S = 20
        self.play_for_beat(4, Indicate(c_fixed, color=self.accent_alt(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 5: Swap bottom equation cleanly -> dynamic attention c_t and softmax alpha_{t,s}
        self.play_for_beat(5, FadeOut(eq_s2s), total_beats=12, frac=0.35)
        self.play_for_beat(5, Write(eq_att), total_beats=12, frac=1.00)

        # Beat 6 & 7: Reveal right 6x6 softmax attention alignment matrix
        self.play_for_beat(6, FadeIn(hm_border), FadeIn(hm_title), FadeIn(hm_labels), total_beats=12, frac=1.00)
        self.play_for_beat(7, FadeIn(hm_cells), total_beats=12, frac=1.00)

        # Beat 8 & 9: Highlight dynamic context & swapped EN->FR noun/adjective alignment
        self.play_for_beat(8, Indicate(eq_att, color=ManimColor("#4ADE80"), scale_factor=1.0), total_beats=12, frac=1.00)
        self.play_for_beat(9, FadeIn(swap_box), Indicate(hm_title, color=self.highlight(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 10: Plot dashed green attention recall staying high on long streams!
        self.play_for_beat(10, Create(c_attn), FadeIn(leg_l[1]), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Part III Scene 11 (3D ConvLSTM Space-Time Fields)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_l), FadeOut(tk_l_s), FadeOut(tk_l_l), FadeOut(xl_lab), FadeOut(yl_lab),
            FadeOut(c_fixed), FadeOut(c_attn), FadeOut(leg_l),
            FadeOut(hm_border), FadeOut(hm_cells), FadeOut(hm_labels), FadeOut(hm_title),
            FadeOut(swap_box), FadeOut(eq_att))
