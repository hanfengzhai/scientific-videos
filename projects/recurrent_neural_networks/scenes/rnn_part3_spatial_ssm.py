"""Part III Manim scenes (s11 through s15): 3D ConvLSTM Space-Time Tensor Cube,
ConvGRU & PredRNN Zigzag Memory, Echo State Reservoirs, 3D Linear SSM & Selective
Mamba, and Architecture Selection Guide & Full Recap."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from rnn_solvers import (
    _frame_axes,
    _heat_hex,
    _make_cube_wireframe,
    _make_plot_axes,
    _math_legend_entry,
    _vec_arrow3d,
    architecture_benchmark_matrix,
    compare_spatial_rnn_models,
    simulate_convlstm_2d_wave,
    simulate_esn_predictor,
    simulate_selective_mamba,
    simulate_ssm_3d_spiral,
)


# ---------------------------------------------------------------------------
# Scene 11: ConvRNN & ConvLSTM 3D Space-Time Tensor Evolution (12 beats)
# ---------------------------------------------------------------------------

class ConvLstmSpacetime3DScene(SciVid3DScene):
    scene_id = "s11_convlstm_spacetime_3d"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            Axes, Create, DEGREES, DOWN, FadeIn, FadeOut, Indicate, LEFT, Line,
            ManimColor, MathTex, OUT, Polygon, RIGHT, Rotate, UP, VGroup, VMobject,
        )

        self.set_camera_orientation(phi=60 * DEGREES, theta=-50 * DEGREES)

        headline = self.make_text("Spatial convolutions keep grid geometry intact across time")
        headline.to_edge(UP, buff=0.34)

        sim_3x3 = simulate_convlstm_2d_wave(grid_n=8, n_steps=8, kernel_size=3, speed=1.0)
        sim_1x1 = simulate_convlstm_2d_wave(grid_n=8, n_steps=8, kernel_size=1, speed=1.0)

        # Exact 1:1:1 3D space-time wireframe cube on left (x, y horizontal; time t vertical)
        cx, cy, cz = -1.95, 0.05, 0.0
        side = 3.10
        half = 0.5 * side
        cube_center = np.array([cx, cy, cz], dtype=float)
        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.4)

        # 5 horizontal space-time slices (t = 0, 2, 4, 6, 8) showing the moving 2D wave tensor!
        G = 8
        slice_steps = [0, 2, 4, 6, 8]
        z_levels = np.linspace(cz - half * 0.78, cz + half * 0.78, len(slice_steps))
        span_xy = side * 0.82
        cell_xy = span_xy / float(G)
        x0_g = cx - 0.5 * span_xy
        y0_g = cy - 0.5 * span_xy

        slices_grp = VGroup()
        for s_idx, (t_k, zv) in enumerate(zip(slice_steps, z_levels)):
            fld = sim_3x3["pred_fields"][t_k]
            sl = VGroup()
            for r in range(G):
                for c in range(G):
                    val = float(fld[r, c])
                    if val < 0.16:
                        continue
                    px0 = x0_g + c * cell_xy
                    py0 = y0_g + r * cell_xy
                    poly = Polygon(
                        [px0, py0, zv],
                        [px0 + cell_xy, py0, zv],
                        [px0 + cell_xy, py0 + cell_xy, zv],
                        [px0, py0 + cell_xy, zv],
                        fill_color=ManimColor(_heat_hex(val)),
                        fill_opacity=0.68,
                        stroke_color=ManimColor("#1C2738"), stroke_width=0.45, stroke_opacity=0.45,
                    )
                    poly.set_shade_in_3d(False)
                    sl.add(poly)
            # Outer perimeter border for this time slice
            perim = Polygon(
                [x0_g, y0_g, zv], [x0_g + span_xy, y0_g, zv],
                [x0_g + span_xy, y0_g + span_xy, zv], [x0_g, y0_g + span_xy, zv],
                fill_opacity=0.0, stroke_color=ManimColor("#6D84A8"), stroke_width=1.2, stroke_opacity=0.65,
            )
            perim.set_shade_in_3d(False)
            sl.add(perim)
            slices_grp.add(sl)

        # Glowing 3x3 convolutional receptive cone connecting slice 2 -> slice 3 around peak
        pk_c, pk_r = sim_3x3["peaks"][slice_steps[2]]
        kc = max(1, min(G - 2, int(round(pk_c))))
        kr = max(1, min(G - 2, int(round(pk_r))))
        z_lo, z_hi = float(z_levels[2]), float(z_levels[3])
        bx0 = x0_g + (kc - 1) * cell_xy
        by0 = y0_g + (kr - 1) * cell_xy
        bw3 = 3.0 * cell_xy
        top_pt = np.array([x0_g + (kc + 0.5) * cell_xy, y0_g + (kr + 0.5) * cell_xy, z_hi])
        stencil_base = Polygon(
            [bx0, by0, z_lo], [bx0 + bw3, by0, z_lo],
            [bx0 + bw3, by0 + bw3, z_lo], [bx0, by0 + bw3, z_lo],
            fill_opacity=0.0, stroke_color=self.highlight(), stroke_width=2.8,
        )
        stencil_base.set_shade_in_3d(False)
        stencil_rays = VGroup(
            Line([bx0, by0, z_lo], top_pt, color=self.highlight(), stroke_width=2.2),
            Line([bx0 + bw3, by0, z_lo], top_pt, color=self.highlight(), stroke_width=2.2),
            Line([bx0 + bw3, by0 + bw3, z_lo], top_pt, color=self.highlight(), stroke_width=2.2),
            Line([bx0, by0 + bw3, z_lo], top_pt, color=self.highlight(), stroke_width=2.2),
        )
        t_arrow = _vec_arrow3d(
            [cx - half * 0.92, cy - half * 0.92, cz - half * 0.78],
            [cx - half * 0.92, cy - half * 0.92, cz + half * 0.85],
            color=self.accent(), stroke_width=3.6, tip_len=0.16, tip_r=0.055)
        stencil_grp = VGroup(stencil_base, stencil_rays)

        # Fixed-in-frame right HUD: Real 1x1 pointwise vs 3x3 ConvLSTM spatial RMSE across steps!
        steps_arr = np.arange(1, len(sim_3x3["rmse"]), dtype=float)
        y_top = max(0.28, float(np.max(sim_1x1["rmse"])) * 1.20)
        ax_r = Axes(
            x_range=[1.0, 8.0, 2.0], y_range=[0.0, y_top, y_top / 2.0],
            x_length=5.10, y_length=2.75,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False},
        ).move_to([3.55, 0.90, 0.0])
        fr_r = _frame_axes(self, ax_r, (1.0, 8.0), (0.0, y_top), 2.0)
        hdr_r = MathTex(r"\text{2D Wave Error: } 1{\times}1 \text{ vs. } 3{\times}3\text{ ConvLSTM}", font_size=23, color=self.ink()).next_to(fr_r, UP, buff=0.10)
        xl_r = MathTex(r"\text{Step } t", font_size=24, color=self.ink()).next_to(fr_r, DOWN, buff=0.08)

        c_1x1 = VMobject(color=self.accent_alt(), stroke_width=3.8).set_points_as_corners(
            [ax_r.c2p(float(k), float(v)) for k, v in zip(steps_arr, sim_1x1["rmse"][1:])])
        c_3x3 = VMobject(color=ManimColor("#4ADE80"), stroke_width=4.2).set_points_as_corners(
            [ax_r.c2p(float(k), float(v)) for k, v in zip(steps_arr, sim_3x3["rmse"][1:])])

        sw_1 = Line([1.15, -1.05, 0.0], [1.60, -1.05, 0.0], color=self.accent_alt(), stroke_width=3.8)
        tx_1 = MathTex(rf"1\times 1\text{{ point (}}R^2={sim_1x1['mean_r2']:.2f})", font_size=23, color=self.accent_alt()).next_to(sw_1, RIGHT, buff=0.14)
        sw_3 = Line([1.15, -1.62, 0.0], [1.60, -1.62, 0.0], color=ManimColor("#4ADE80"), stroke_width=4.0)
        tx_3 = MathTex(rf"3\times 3\text{{ ConvLSTM (}}R^2={sim_3x3['mean_r2']:.2f})", font_size=23, color=ManimColor("#4ADE80")).next_to(sw_3, RIGHT, buff=0.14)

        eq_conv = MathTex(
            r"I_t = \sigma(W_{xi} * X_t + W_{hi} * H_{t-1} + b_i), \qquad C_t = F_t \odot C_{t-1} + I_t \odot \tilde{C}_t",
            font_size=27, color=self.ink()).to_edge(DOWN, buff=0.24)

        stroke_hud = [fr_r, c_1x1, c_3x3, sw_1, sw_3]
        text_hud = [headline, hdr_r, xl_r, tx_1, tx_3, eq_conv]
        self.add_fixed_in_frame_mobjects(*stroke_hud, *text_hud)
        for m in stroke_hud:
            m.set_fill(opacity=0.0)
            m.set_stroke(opacity=0.0)
        for m in text_hud:
            m.set_opacity(0.0)

        world_grp = VGroup(cube)

        # Beat 0 & 1: Headline + 1:1:1 space-time wireframe cube
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(cube), total_beats=12, frac=1.00)
        self.play_for_beat(1, FadeIn(slices_grp[0]), total_beats=12, frac=1.00)
        world_grp.add(slices_grp[0])

        # Beat 2 & 3: ConvLSTM equation with 2D spatial convolution operator *
        self.play_for_beat(2, eq_conv.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(3, Indicate(eq_conv, color=self.accent()), total_beats=12, frac=1.00)

        # Beat 4 & 5: Reveal remaining 4 evolving 2D slices + vertical time axis arrow t
        self.play_for_beat(4, FadeIn(slices_grp[1]), FadeIn(slices_grp[2]), total_beats=12, frac=1.00)
        self.play_for_beat(5, FadeIn(slices_grp[3]), FadeIn(slices_grp[4]), FadeIn(t_arrow), total_beats=12, frac=1.00)
        world_grp.add(slices_grp[1], slices_grp[2], slices_grp[3], slices_grp[4], t_arrow)

        # Beat 6 & 7: Rotate 3D space-time tensor + highlight 3x3 spatial receptive cone
        self.play_for_beat(6, Rotate(world_grp, angle=0.40, axis=OUT, about_point=cube_center), total_beats=12, frac=1.00)
        stencil_grp.rotate(0.40, axis=OUT, about_point=cube_center)
        self.play_for_beat(7, FadeIn(stencil_grp), total_beats=12, frac=1.00)
        world_grp.add(stencil_grp)

        # Beat 8: Gentle turn showing translation-equivariant local kernel
        self.play_for_beat(8, Rotate(world_grp, angle=0.42, axis=OUT, about_point=cube_center), total_beats=12, frac=1.00)

        # Beat 9: Right plot showing 1x1 pointwise lag error
        self.play_for_beat(
            9, fr_r.animate.set_stroke(opacity=1.0), hdr_r.animate.set_opacity(1.0), xl_r.animate.set_opacity(1.0),
            c_1x1.animate.set_stroke(opacity=1.0), sw_1.animate.set_stroke(opacity=1.0), tx_1.animate.set_opacity(1.0),
            total_beats=12, frac=1.00)

        # Beat 10: Overlay 3x3 ConvLSTM low error & high R^2
        self.play_for_beat(
            10, c_3x3.animate.set_stroke(opacity=1.0), sw_3.animate.set_stroke(opacity=1.0), tx_3.animate.set_opacity(1.0),
            Rotate(world_grp, angle=0.28, axis=OUT, about_point=cube_center),
            total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Scene 12 (ConvGRU & PredRNN)
        self.fade_out_at_end(
            FadeOut(world_grp),
            *[m.animate.set_stroke(opacity=0.0) for m in stroke_hud],
            *[m.animate.set_opacity(0.0) for m in text_hud])


# ---------------------------------------------------------------------------
# Scene 12: ConvGRU & PredRNN Spatiotemporal Memory (11 beats)
# ---------------------------------------------------------------------------

class ConvGruPredRnnScene(SciVidScene):
    scene_id = "s12_convgru_predrnn_memory"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Arrow, DashedLine, DOWN, FadeIn, FadeOut, Indicate, LEFT, ManimColor,
            MathTex, Rectangle, RIGHT, RoundedRectangle, UP, VGroup, Write,
        )

        headline = self.make_text("Lean spatial gates and zigzag paths sharpen forecasts")
        headline.to_edge(UP, buff=0.34)

        comp = compare_spatial_rnn_models(d_in=4, d_h=16, k=3)

        # Left 3-layer x 4-step space-time grid showing horizontal C_t + PredRNN zigzag M_t^l
        txs = [-5.15, -3.55, -1.95, -0.35]
        lys = [-1.05, 0.40, 1.85]  # ell = 1 (bottom) to ell = 3 (top), wider spacing for crisp zigzag arrows
        cells = VGroup()
        h_arrows = VGroup()
        v_arrows = VGroup()
        zig_arrows = VGroup()

        for li, ly in enumerate(lys):
            for ti, tx in enumerate(txs):
                bx = RoundedRectangle(
                    corner_radius=0.08, width=0.88, height=0.58,
                    fill_color=ManimColor("#161E2E"), fill_opacity=0.95,
                    stroke_color=self.accent(), stroke_width=1.8).move_to([tx, ly, 0.0])
                bt = MathTex(rf"t_{ti+1}", font_size=20, color=self.ink()).move_to(bx.get_center())
                cells.add(VGroup(bx, bt))
                if ti < len(txs) - 1:
                    h_arrows.add(Arrow([tx + 0.46, ly, 0.0], [txs[ti + 1] - 0.46, ly, 0.0],
                                       buff=0.03, color=ManimColor("#4ADE80"), stroke_width=2.5, tip_length=0.15))
                if li < len(lys) - 1:
                    v_arrows.add(Arrow([tx, ly + 0.31, 0.0], [tx, lys[li + 1] - 0.31, 0.0],
                                       buff=0.03, color=self.accent_alt(), stroke_width=2.5, tip_length=0.15))

        # Slimmer PredRNN diagonal zigzag links from top (t, L) -> bottom (t+1, 1)
        for ti in range(len(txs) - 1):
            zig_arrows.add(Arrow(
                [txs[ti] + 0.32, lys[-1] - 0.33, 0.0],
                [txs[ti + 1] - 0.32, lys[0] + 0.33, 0.0],
                buff=0.06, color=self.highlight(), stroke_width=2.7,
                tip_length=0.17, max_tip_length_to_length_ratio=0.10))

        l_tags = VGroup(
            MathTex(r"\ell=1", font_size=22, color=self.ink()).move_to([-6.05, lys[0], 0.0]),
            MathTex(r"\ell=2", font_size=22, color=self.ink()).move_to([-6.05, lys[1], 0.0]),
            MathTex(r"\ell=3", font_size=22, color=self.ink()).move_to([-6.05, lys[2], 0.0]),
        )

        # Right side: Parameter cost & multi-step rollout error comparison bars
        r_hdr = self.make_text("Spatial Model Trade-Off", color=self.ink()).scale(0.66).move_to([3.55, 2.05, 0.0])
        m_specs = [
            ("ConvLSTM", comp["rel_params"][0], comp["rollout_rmse"][0], self.accent(), 1.15),
            ("ConvGRU", comp["rel_params"][1], comp["rollout_rmse"][1], ManimColor("#4ADE80"), 0.05),
            ("PredRNN", comp["rel_params"][2], comp["rollout_rmse"][2], self.highlight(), -1.05),
        ]
        r_bars = VGroup()
        max_rel = float(np.max(comp["rel_params"]))
        bx_left = 1.85
        bw_max = 3.25
        for name, rel_p, rmse_v, col, yp in m_specs:
            nm = self.make_text(name, color=col).scale(0.54).move_to([bx_left - 0.85, yp, 0.0])
            bg = Rectangle(width=bw_max, height=0.40, fill_color=ManimColor("#1A2232"), fill_opacity=0.95,
                           stroke_color=ManimColor("#415270"), stroke_width=1.4).move_to([bx_left + 0.5 * bw_max, yp, 0.0])
            fg = Rectangle(width=bw_max * (rel_p / max_rel), height=0.36, fill_color=col, fill_opacity=0.88, stroke_width=0.0)
            fg.move_to([bx_left + 0.5 * bw_max * (rel_p / max_rel), yp, 0.0])
            st = MathTex(rf"{rel_p:.2f}\times\text{{ params}},\;\; \text{{RMSE }} {rmse_v:.3f}", font_size=20, color=self.ink()).next_to(bg, DOWN, buff=0.06).align_to(bg, LEFT)
            r_bars.add(VGroup(nm, bg, fg, st))

        # Bottom equations: ConvGRU -> PredRNN zigzag memory with matching layer superscript \ell
        eq_cgru = MathTex(
            r"H_t^{\ell} = (1 - Z_t^{\ell}) \odot H_{t-1}^{\ell} + Z_t^{\ell} \odot \tilde{H}_t^{\ell} \qquad (\text{ConvGRU: } 0.75\times\text{ params})",
            font_size=28, color=ManimColor("#4ADE80")).to_edge(DOWN, buff=0.22)
        eq_pred = MathTex(
            r"M_t^{\ell} = F_t^{\prime\,\ell}\odot M_t^{\ell-1} + I_t^{\prime\,\ell}\odot G_t^{\prime\,\ell}, \quad M_t^{0} = M_{t-1}^{L}, \quad H_t^{\ell} = O_t^{\ell}\odot\tanh(W_{1\times 1}*[C_t^{\ell}, M_t^{\ell}])",
            font_size=23, color=self.highlight()).to_edge(DOWN, buff=0.22)

        # Beat 0 & 1: Headline + ConvGRU equation
        self.play_for_beat(0, FadeIn(headline), total_beats=11, frac=1.00)
        self.play_for_beat(1, Write(eq_cgru), total_beats=11, frac=1.00)

        # Beat 2 & 3: Build 3-layer x 4-step horizontal grid (independent per-layer memory)
        self.play_for_beat(2, Indicate(eq_cgru, color=ManimColor("#4ADE80"), scale_factor=1.0), total_beats=11, frac=1.00)
        self.play_for_beat(3, FadeIn(cells), FadeIn(l_tags), FadeIn(h_arrows), total_beats=11, frac=1.00)

        # Beat 4: Highlight isolated horizontal lanes in place (scale_factor=1.0 prevents box collision)
        self.play_for_beat(4, Indicate(h_arrows, color=ManimColor("#4ADE80"), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 5: Swap bottom equation cleanly -> PredRNN zigzag memory M_t^l
        self.play_for_beat(5, FadeOut(eq_cgru), total_beats=11, frac=0.35)
        self.play_for_beat(5, Write(eq_pred), total_beats=11, frac=1.00)

        # Beat 6 & 7: Draw vertical upward M_t arrows + diagonal top-to-bottom zigzag links
        self.play_for_beat(6, FadeIn(v_arrows), total_beats=11, frac=1.00)
        self.play_for_beat(7, FadeIn(zig_arrows), total_beats=11, frac=1.00)

        # Beat 8: Highlight zigzag links in place (scale_factor=1.0)
        self.play_for_beat(8, Indicate(zig_arrows, color=self.highlight(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 9: Reveal right trade-off chart (ConvGRU 0.75x cost vs PredRNN lowest error)
        self.play_for_beat(9, FadeIn(r_hdr), FadeIn(r_bars), total_beats=11, frac=1.00)

        # Beat 10: Fade out into Scene 13 (Echo State Networks & Reservoirs)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(cells), FadeOut(l_tags), FadeOut(h_arrows),
            FadeOut(v_arrows), FadeOut(zig_arrows),
            FadeOut(r_hdr), FadeOut(r_bars), FadeOut(eq_pred))


# ---------------------------------------------------------------------------
# Scene 13: Echo State Networks & Reservoir Computing (11 beats)
# ---------------------------------------------------------------------------

class EchoStateReservoirsScene(SciVidScene):
    scene_id = "s13_echo_state_reservoirs"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Create, DashedLine, DashedVMobject, DOWN, FadeIn, FadeOut, Indicate,
            LEFT, ManimColor, MathTex, RIGHT, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("A frozen reservoir trains in one solve")
        headline.to_edge(UP, buff=0.34)

        esn_good = simulate_esn_predictor(rho=0.90, leak=0.95, lam=1e-4, n_res=24)
        esn_bad = simulate_esn_predictor(rho=2.20, leak=0.95, lam=1e-4, n_res=24)
        w0 = 150
        tr_end = esn_good["train_end"]
        t_end = float(len(esn_good["t"]) - 1)
        ts = esn_good["t"][w0:]

        # Top wide framed strip: 3 untrained frozen reservoir neuron echoes
        ax_top, _, fr_top = _make_plot_axes(
            self, center=(0.0, 1.55, 0.0), x_len=10.6, y_len=1.45,
            x_range=(float(w0), t_end, 20.0), y_range=(-1.12, 1.12, 1.0))
        top_hdr = self.make_text("Frozen Reservoir Neurons (N = 24, untrained)", color=self.accent()).scale(0.55).next_to(fr_top, UP, buff=0.06)
        top_y = MathTex(r"h_t", font_size=25, color=self.ink()).next_to(fr_top, LEFT, buff=0.14)

        t_cols = [self.accent(), self.highlight(), ManimColor("#4ADE80")]
        res_curves = VGroup()
        for k in range(3):
            vals = esn_good["traces"][w0:, k]
            res_curves.add(VMobject(color=t_cols[k], stroke_width=2.6).set_points_as_corners(
                [ax_top.c2p(float(t), float(np.clip(v, -1.08, 1.08))) for t, v in zip(ts, vals)]))

        # Bottom wide framed plot: Target wave vs Stable rho=0.90 vs Chaotic rho=2.20 on unseen test split
        ax_bot, _, fr_bot = _make_plot_axes(
            self, center=(0.0, -0.82, 0.0), x_len=10.6, y_len=2.15,
            x_range=(float(w0), t_end, 20.0), y_range=(-1.25, 1.25, 1.0))
        bot_x = MathTex(r"\text{Time step } t\;\;(\text{train } \mid \text{ unseen test})", font_size=23, color=self.ink()).next_to(fr_bot, DOWN, buff=0.06)
        bot_y = MathTex(r"\hat{y}_t", font_size=25, color=self.ink()).next_to(fr_bot, LEFT, buff=0.14)
        split_line = DashedLine(ax_bot.c2p(float(tr_end), -1.25), ax_bot.c2p(float(tr_end), 1.25), color=self.highlight(), stroke_width=2.2)

        c_true = VMobject(color=self.ink(), stroke_width=2.6).set_points_as_corners(
            [ax_bot.c2p(float(t), float(np.clip(v, -1.2, 1.2))) for t, v in zip(ts, esn_good["y_true"][w0:])])
        c_good = VMobject(color=ManimColor("#4ADE80"), stroke_width=3.8).set_points_as_corners(
            [ax_bot.c2p(float(t), float(np.clip(v, -1.2, 1.2))) for t, v in zip(ts, esn_good["y_pred"][w0:])])
        c_bad = DashedVMobject(
            VMobject(color=self.accent_alt(), stroke_width=3.2).set_points_as_corners(
                [ax_bot.c2p(float(t), float(np.clip(v, -1.2, 1.2))) for t, v in zip(ts[tr_end - w0:], esn_bad["y_pred"][tr_end:])]),
            num_dashes=22)

        leg_b = VGroup(
            _math_legend_entry(self, r"\text{Target}", self.ink(), font_size=20),
            _math_legend_entry(self, rf"\rho=0.90\;\text{{(test RMSE }}{esn_good['test_rmse']:.3f})", ManimColor("#4ADE80"), font_size=20),
            _math_legend_entry(self, rf"\rho=2.20\;\text{{(drift RMSE }}{esn_bad['test_rmse']:.2f})", self.accent_alt(), font_size=20),
        ).arrange(RIGHT, buff=0.32).scale(0.88).next_to(fr_bot, UP, buff=0.06)

        # Bottom equations: Reservoir state update -> Ridge readout W_out (clean swap)
        eq_res = MathTex(
            r"h_t = (1 - \alpha) h_{t-1} + \alpha \tanh(W_{\mathrm{res}} h_{t-1} + W_{\mathrm{in}} x_t) \quad (\text{frozen } W_{\mathrm{res}}, W_{\mathrm{in}})",
            font_size=26, color=self.ink()).to_edge(DOWN, buff=0.20)
        eq_ridge = MathTex(
            r"W_{\mathrm{out}} = Y H^{\top}(H H^{\top} + \lambda I)^{-1}, \qquad \rho(W_{\mathrm{res}}) < 1",
            font_size=29, color=ManimColor("#4ADE80")).to_edge(DOWN, buff=0.20)

        # Beat 0 & 1: Headline + frozen reservoir update equation
        self.play_for_beat(0, FadeIn(headline), total_beats=11, frac=1.00)
        self.play_for_beat(1, Write(eq_res), total_beats=11, frac=1.00)

        # Beat 2 & 3: Highlight leaking rate alpha & pond-ripple dynamics
        self.play_for_beat(2, Indicate(eq_res, color=self.accent()), total_beats=11, frac=1.00)
        self.play_for_beat(3, FadeIn(fr_top), FadeIn(top_hdr), FadeIn(top_y), total_beats=11, frac=1.00)

        # Beat 4: Draw real untrained reservoir neuron echoes
        self.play_for_beat(4, Create(res_curves), total_beats=11, frac=1.00)

        # Beat 5 & 6: Swap bottom equation cleanly -> one-step convex ridge solve W_out
        self.play_for_beat(5, FadeOut(eq_res), total_beats=11, frac=0.35)
        self.play_for_beat(5, Write(eq_ridge), total_beats=11, frac=1.00)
        self.play_for_beat(6, Indicate(eq_ridge, color=ManimColor("#4ADE80")), total_beats=11, frac=1.00)

        # Beat 7: Reveal bottom forecast panel + train/unseen split line + target wave
        self.play_for_beat(7, FadeIn(fr_bot), FadeIn(bot_x), FadeIn(bot_y), Create(split_line), Create(c_true), FadeIn(leg_b[0]), total_beats=11, frac=1.00)

        # Beat 8: Overlay stable rho=0.90 ESN forecast matching target on unseen test split
        self.play_for_beat(8, Create(c_good), FadeIn(leg_b[1]), total_beats=11, frac=1.00)

        # Beat 9: Overlay chaotic rho=2.20 drift breaking away on unseen steps!
        self.play_for_beat(9, Create(c_bad), FadeIn(leg_b[2]), total_beats=11, frac=1.00)

        # Beat 10: Fade out into Scene 14 (3D Linear SSM & Selective Mamba)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_top), FadeOut(top_hdr), FadeOut(top_y), FadeOut(res_curves),
            FadeOut(fr_bot), FadeOut(bot_x), FadeOut(bot_y), FadeOut(split_line),
            FadeOut(c_true), FadeOut(c_good), FadeOut(c_bad), FadeOut(leg_b), FadeOut(eq_ridge))


# ---------------------------------------------------------------------------
# Scene 14: Linear RNNs, HiPPO & Selective Mamba SSM in 3D (12 beats)
# ---------------------------------------------------------------------------

class LinearSsmMamba3DScene(SciVid3DScene):
    scene_id = "s14_linear_ssm_mamba_3d"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            Axes, Circle, DashedVMobject, DEGREES, DOWN, Indicate, Line,
            ManimColor, MathTex, OUT, UP, UpdateFromAlphaFunc, VGroup, VMobject,
        )

        self.set_camera_orientation(phi=58 * DEGREES, theta=-50 * DEGREES)

        headline = self.make_text("Selective step sizes pair fast scans with memory")
        headline.to_edge(UP, buff=0.34)

        ssm_3d = simulate_ssm_3d_spiral(n_steps=42, delta=0.18)
        mamba = simulate_selective_mamba(base_delta=0.25, n_steps=36)

        # Exact 1:1:1 3D wireframe cube on left showing HiPPO damped spiral + selective Mamba latch
        cx, cy, cz = -1.95, 0.05, 0.0
        side = 3.10
        half = 0.5 * side
        cube_center = np.array([cx, cy, cz], dtype=float)
        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.4)

        # 3D HiPPO damped harmonic spiral: (h_1(t), h_2(t), time z)
        h_seq = ssm_3d["h_seq"]
        max_xy = max(0.25, float(np.max(np.abs(h_seq[:, :2]))))
        z_spiral = np.linspace(cz - half * 0.80, cz + half * 0.80, len(h_seq))
        spiral_pts = [
            np.array([cx + (h_seq[k, 0] / max_xy) * half * 0.78,
                      cy + (h_seq[k, 1] / max_xy) * half * 0.78,
                      z_spiral[k]])
            for k in range(len(h_seq))
        ]
        spiral_curve = VMobject(color=self.accent(), stroke_width=3.8)
        spiral_curve.set_points_as_corners(spiral_pts)
        base_spiral = spiral_curve.copy()

        # 3D selective Mamba curve inside same cube: (h_mamba(t), delta_t, time z)
        z_m = np.linspace(cz - half * 0.80, cz + half * 0.80, len(mamba["t"]))
        d_max = max(0.3, float(np.max(mamba["delta_seq"])))
        mamba_3d_pts = [
            np.array([cx + float(np.clip(mamba["h_mamba"][k], -1.0, 1.0)) * half * 0.76,
                      cy + ((mamba["delta_seq"][k] / d_max) * 1.4 - 0.7) * half * 0.65,
                      z_m[k]])
            for k in range(len(mamba["t"]))
        ]
        mamba_3d_curve = VMobject(color=ManimColor("#4ADE80"), stroke_width=4.6)
        mamba_3d_curve.set_points_as_corners(mamba_3d_pts)
        base_mamba = mamba_3d_curve.copy()

        time_arr = _vec_arrow3d(
            [cx - half * 0.88, cy - half * 0.88, cz - half * 0.78],
            [cx - half * 0.88, cy - half * 0.88, cz + half * 0.84],
            color=self.highlight(), stroke_width=3.4, tip_len=0.15, tip_r=0.05)

        # Fixed-in-frame right HUD: Top = O(log T) parallel scan binary tree; Bottom = LTI vs Mamba state trace
        tree_nodes = VGroup()
        tree_edges = VGroup()
        leaves = 8
        x_lo, x_hi = 1.25, 5.85
        span_t = (x_hi - x_lo) / leaves
        lvl_ys = [1.20, 1.65, 2.10, 2.55]
        for lv in range(4):
            step_i = 1 << lv
            col = self.accent_alt() if lv == 3 else (ManimColor("#4ADE80") if lv >= 1 else self.accent())
            for i in range(0, leaves, step_i):
                nx = x_lo + (i + 0.5 * step_i) * span_t
                ny = lvl_ys[lv]
                if lv > 0:
                    hf = step_i >> 1
                    xl = x_lo + (i + 0.5 * hf) * span_t
                    xr = x_lo + (i + hf + 0.5 * hf) * span_t
                    tree_edges.add(Line([xl, lvl_ys[lv - 1] + 0.08, 0.0], [nx, ny - 0.08, 0.0], color=col, stroke_width=2.0))
                    tree_edges.add(Line([xr, lvl_ys[lv - 1] + 0.08, 0.0], [nx, ny - 0.08, 0.0], color=col, stroke_width=2.0))
                nd = Circle(radius=0.085, fill_color=col, fill_opacity=0.95, stroke_width=0.0).move_to([nx, ny, 0.0])
                tree_nodes.add(nd)
        tree_hdr = MathTex(r"\text{Parallel Scan Tree: Depth } \mathcal{O}(\log T)", font_size=23, color=self.ink()).move_to([3.55, 2.88, 0.0])

        # Right-lower plot: Selective Mamba vs fixed-Delta LTI SSM across signal + noise
        ax_r = Axes(
            x_range=[0.0, 35.0, 10.0], y_range=[-1.18, 1.18, 1.0],
            x_length=4.95, y_length=2.15,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False},
        ).move_to([3.55, -0.75, 0.0])
        fr_r = _frame_axes(self, ax_r, (0.0, 35.0), (-1.18, 1.18), 1.9)
        hdr_r = MathTex(r"\text{Selective Mamba vs. LTI SSM}", font_size=23, color=self.ink()).next_to(fr_r, UP, buff=0.06)

        c_lti = DashedVMobject(
            VMobject(color=self.accent(), stroke_width=3.0).set_points_as_corners(
                [ax_r.c2p(float(t), float(np.clip(v, -1.12, 1.12))) for t, v in zip(mamba["t"], mamba["h_lti"])]),
            num_dashes=26)
        c_mamba = VMobject(color=ManimColor("#4ADE80"), stroke_width=3.8).set_points_as_corners(
            [ax_r.c2p(float(t), float(np.clip(v, -1.12, 1.12))) for t, v in zip(mamba["t"], mamba["h_mamba"])])

        eq_sel = MathTex(r"\Delta_t = \operatorname{softplus}(s_{\Delta}(x_t)) \to 0 \;\Rightarrow\; \bar{A}_t \to I",
                         font_size=22, color=self.highlight()).next_to(fr_r, DOWN, buff=0.10)

        eq_ssm = MathTex(
            r"h_t = \bar{A}_t h_{t-1} + \bar{B}_t x_t, \quad y_t = C_t h_t, \quad \bar{A}_t = \exp(\Delta_t A)",
            font_size=29, color=self.ink()).to_edge(DOWN, buff=0.24)

        stroke_hud = [tree_edges, fr_r, c_lti, c_mamba]
        text_hud = [headline, tree_hdr, tree_nodes, hdr_r, eq_sel, eq_ssm]
        self.add_fixed_in_frame_mobjects(*stroke_hud, *text_hud)
        for m in stroke_hud:
            m.set_fill(opacity=0.0)
            m.set_stroke(opacity=0.0)
        for m in text_hud:
            m.set_opacity(0.0)

        for m in (cube, time_arr):
            m.set_fill(opacity=0.0)
            m.set_stroke(opacity=0.0)

        world_grp = VGroup(cube, time_arr)
        spin_state = [0.0]

        def _spin_3d(dt):
            da = -0.042 * float(dt)
            spin_state[0] += da
            world_grp.rotate(da, axis=OUT, about_point=cube_center)

        self.add(world_grp)
        self.add_updater(_spin_3d)
        self._ambient_active = True

        # Beat 0 & 1: Headline + 1:1:1 cube gently orbiting in place + linear SSM equation
        self.play_for_beat(
            0, headline.animate.set_opacity(1.0),
            UpdateFromAlphaFunc(cube, lambda m, a: m.set_stroke(opacity=a)),
            UpdateFromAlphaFunc(time_arr, lambda m, a: m.set_stroke(opacity=a)),
            total_beats=12, frac=1.00)
        self.play_for_beat(1, eq_ssm.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 2 & 3: Draw genuine 3D HiPPO damped harmonic state spiral in sync with cube spin
        self.play_for_beat(2, Indicate(eq_ssm, color=self.accent(), scale_factor=1.0), total_beats=12, frac=1.00)

        def _grow_spiral(mob, alpha):
            mob.pointwise_become_partial(base_spiral, 0.0, max(1e-4, float(alpha)))
            mob.rotate(spin_state[0], axis=OUT, about_point=cube_center)

        self.add(spiral_curve)
        self.play_for_beat(3, UpdateFromAlphaFunc(spiral_curve, _grow_spiral), total_beats=12, frac=0.25, max_anim_s=None)
        self.remove(spiral_curve)
        world_grp.add(spiral_curve)
        self.play_for_beat(3, total_beats=12, frac=1.00)

        # Beat 4 & 5: Reveal O(log T) associative parallel prefix scan tree on right HUD while cube orbits
        self.play_for_beat(
            4, tree_hdr.animate.set_opacity(1.0), tree_edges.animate.set_stroke(opacity=1.0), tree_nodes.animate.set_opacity(1.0),
            total_beats=12, frac=1.00)
        self.play_for_beat(5, Indicate(tree_hdr, color=self.highlight(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 6 & 7: Reveal fixed-LTI dashed trace fading through noise
        self.play_for_beat(6, fr_r.animate.set_stroke(opacity=1.0), hdr_r.animate.set_opacity(1.0), c_lti.animate.set_stroke(opacity=1.0), total_beats=12, frac=1.00)
        self.play_for_beat(7, eq_sel.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 8 & 9: Highlight softplus selective step Delta_t -> A_bar -> I + reveal Mamba green 2D & 3D curves
        self.play_for_beat(8, Indicate(eq_sel, color=self.highlight(), scale_factor=1.0), total_beats=12, frac=1.00)

        def _grow_mamba(mob, alpha):
            mob.pointwise_become_partial(base_mamba, 0.0, max(1e-4, float(alpha)))
            mob.rotate(spin_state[0], axis=OUT, about_point=cube_center)

        self.add(mamba_3d_curve)
        self.play_for_beat(
            9, c_mamba.animate.set_stroke(opacity=1.0), UpdateFromAlphaFunc(mamba_3d_curve, _grow_mamba),
            total_beats=12, frac=0.25, max_anim_s=None)
        self.remove(mamba_3d_curve)
        world_grp.add(mamba_3d_curve)
        self.play_for_beat(9, total_beats=12, frac=1.00)

        # Beat 10: Spotlight Mamba curve while 3D cube keeps orbiting continuously
        self.play_for_beat(10, Indicate(c_mamba, color=ManimColor("#4ADE80"), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Scene 15 while keeping continuous 3D orbit through final 9 s
        self.fade_out_at_end(
            UpdateFromAlphaFunc(cube, lambda m, a: m.set_stroke(opacity=1.0 - a)),
            UpdateFromAlphaFunc(time_arr, lambda m, a: m.set_stroke(opacity=1.0 - a)),
            UpdateFromAlphaFunc(spiral_curve, lambda m, a: m.set_stroke(opacity=1.0 - a)),
            UpdateFromAlphaFunc(mamba_3d_curve, lambda m, a: m.set_stroke(opacity=1.0 - a)),
            *[m.animate.set_stroke(opacity=0.0) for m in stroke_hud],
            *[m.animate.set_opacity(0.0) for m in text_hud])


# ---------------------------------------------------------------------------
# Scene 15: Choosing the Right Sequence Model & Full Recap (11 beats)
# ---------------------------------------------------------------------------

class ModelGuideRecapScene(SciVidScene):
    scene_id = "s15_model_guide_recap"
    default_duration_s = 74.0

    def construct(self):
        from manim import (
            DOWN, FadeIn, FadeOut, LEFT, ManimColor, MathTex, Rectangle, RIGHT,
            RoundedRectangle, UP, VGroup, Write,
        )

        headline = self.make_text("Match memory structure and cost to your task")
        headline.to_edge(UP, buff=0.34)

        eq_cost = MathTex(
            r"\text{Inference: } \mathcal{O}(1)/\text{step}, \qquad \text{Train depth: } \mathcal{O}(T) \text{ vs. } \mathcal{O}(\log T)",
            font_size=28, color=self.highlight()).to_edge(DOWN, buff=0.22)

        # ---- Part A (Beats 0..5): 4 Domain Cards + Compact 4-Model Benchmark Bars ----
        dom_specs = [
            ("1D Control", "GRU / LSTM", r"\mathcal{O}(1)\text{ step}", self.accent()),
            ("Offline Tags", "BiLSTM", r"\text{Past + Future}", self.highlight()),
            ("2D Grids", "ConvGRU / PredRNN", r"k\times k\text{ conv}", ManimColor("#4ADE80")),
            ("Ultra-Long", "SSM / Mamba", r"\mathcal{O}(\log T)\text{ scan}", self.accent_alt()),
        ]
        card_xs = [-4.65, -1.55, 1.55, 4.65]
        dom_cards = VGroup()
        dom_boxes = []
        for (d_t, d_m, d_c, col), sx in zip(dom_specs, card_xs):
            bx = RoundedRectangle(
                corner_radius=0.14, width=2.76, height=1.78,
                fill_color=ManimColor("#141C2B"), fill_opacity=0.95,
                stroke_color=ManimColor("#3A4760"), stroke_width=2.0).move_to([sx, 1.35, 0.0])
            t1 = self.make_text(d_t, color=col).scale(0.60).move_to([sx, 1.85, 0.0])
            t2 = self.make_text(d_m, color=self.ink()).scale(0.54).move_to([sx, 1.30, 0.0])
            t3 = MathTex(d_c, font_size=24, color=ManimColor("#B8C7DC")).move_to([sx, 0.76, 0.0])
            dom_boxes.append((bx, col))
            dom_cards.add(VGroup(bx, t1, t2, t3))

        # Real 8-model summary highlight strip (4 key models from architecture_benchmark_matrix)
        mat = architecture_benchmark_matrix()
        pick = [mat[0], mat[2], mat[5], mat[7]]  # Vanilla RNN, GRU, ConvGRU, SSM / Mamba
        bar_grp = VGroup()
        col_xs = [-3.10, -0.30, 2.50, 5.05]
        col_hdrs = [
            ("Memory", self.accent(), col_xs[0]),
            ("2D Grid", ManimColor("#4ADE80"), col_xs[1]),
            ("Parallel", self.highlight(), col_xs[2]),
            ("O(1) Step", self.accent_alt(), col_xs[3]),
        ]
        for ch_t, ch_c, ch_x in col_hdrs:
            bar_grp.add(self.make_text(ch_t, color=ch_c).scale(0.48).move_to([ch_x, -0.10, 0.0]))
        row_ys = [-0.62, -1.16, -1.70, -2.24]
        for row, ry in zip(pick, row_ys):
            bar_grp.add(self.make_text(row["name"], color=self.ink()).scale(0.48).move_to([-5.30, ry, 0.0]))
            for val, (_, ch_c, ch_x) in zip((row["mem"], row["spatial"], row["parallel"], row["infer"]), col_hdrs):
                bw = 1.65
                bg = Rectangle(width=bw, height=0.22, fill_color=ManimColor("#1A2232"), fill_opacity=0.95,
                               stroke_width=0.0).move_to([ch_x, ry, 0.0])
                fg = Rectangle(width=bw * (val / 10.0), height=0.22, fill_color=ch_c, fill_opacity=0.88, stroke_width=0.0)
                fg.align_to(bg, LEFT).move_to([ch_x - 0.5 * bw + 0.5 * bw * (val / 10.0), ry, 0.0])
                bar_grp.add(bg, fg)

        # ---- Part B (Beats 6..10): 3-Part Curriculum Roadmap + URL-Free Closing Studio Banner ----
        road_specs = [
            ("Part I: Core & BPTT", "Elman, Unroll, Clip", self.accent(), -4.15),
            ("Part II: Gated & Attn", "LSTM, GRU, BiRNN, Attention", ManimColor("#4ADE80"), 0.0),
            ("Part III: Spatial & SSM", "ConvLSTM, PredRNN, ESN, Mamba", self.highlight(), 4.15),
        ]
        road_cards = VGroup()
        road_boxes = []
        for r_t, r_s, col, rx in road_specs:
            bx = RoundedRectangle(
                corner_radius=0.14, width=3.75, height=1.75,
                fill_color=ManimColor("#161E2E"), fill_opacity=0.95,
                stroke_color=ManimColor("#3A4760"), stroke_width=2.0).move_to([rx, 0.92, 0.0])
            t1 = self.make_text(r_t, color=col).scale(0.58).move_to([rx, 1.24, 0.0])
            t2 = self.make_text(r_s, color=self.ink()).scale(0.44).move_to([rx, 0.58, 0.0])
            if t2.width > 3.40:
                t2.scale_to_fit_width(3.40)
            road_boxes.append((bx, col))
            road_cards.add(VGroup(bx, t1, t2))

        cta_box = RoundedRectangle(
            corner_radius=0.14, width=11.4, height=1.08,
            fill_color=ManimColor("#141E30"), fill_opacity=0.95,
            stroke_color=self.highlight(), stroke_width=2.6).move_to([0.0, -1.15, 0.0])
        cta_txt = self.make_text("Hands-on RNN Studio (19 Slides, 16 Labs)", color=self.highlight()).scale(0.84).move_to(cta_box.get_center())
        footer = self.make_text("Hands-on studio and open-source code linked below", color=self.accent()).scale(0.82).move_to([0.0, -2.50, 0.0])

        # Beat 0: Headline + O(1) vs O(log T) complexity law + 4-model benchmark matrix immediately (zero blank opening)
        self.play_for_beat(0, FadeIn(headline), Write(eq_cost), FadeIn(bar_grp), total_beats=11, frac=1.00)

        # Beat 1: Reveal all 4 domain recommendation cards
        self.play_for_beat(1, FadeIn(dom_cards), total_beats=11, frac=1.00)

        # Beat 2: Highlight Card 1 (1D Control -> GRU / LSTM)
        self.play_for_beat(2, dom_boxes[0][0].animate.set_stroke(dom_boxes[0][1], width=3.8), total_beats=11, frac=1.00)

        # Beat 3: Highlight Card 2 (Offline Tags -> BiLSTM)
        self.play_for_beat(
            3, dom_boxes[0][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            dom_boxes[1][0].animate.set_stroke(dom_boxes[1][1], width=3.8),
            total_beats=11, frac=1.00)

        # Beat 4: Highlight Card 3 (2D Grids -> ConvGRU / PredRNN)
        self.play_for_beat(
            4, dom_boxes[1][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            dom_boxes[2][0].animate.set_stroke(dom_boxes[2][1], width=3.8),
            total_beats=11, frac=1.00)

        # Beat 5: Highlight Card 4 (Ultra-Long -> ESN / Selective Mamba)
        self.play_for_beat(
            5, dom_boxes[2][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            dom_boxes[3][0].animate.set_stroke(dom_boxes[3][1], width=3.8),
            total_beats=11, frac=1.00)

        # Beat 6: Swap cleanly to 3-Part Roadmap (split frac avoids parent+child clash!)
        self.play_for_beat(6, FadeOut(dom_cards), FadeOut(bar_grp), FadeOut(eq_cost), FadeIn(road_cards), total_beats=11, frac=0.45)
        self.play_for_beat(6, road_boxes[0][0].animate.set_stroke(road_boxes[0][1], width=3.8), total_beats=11, frac=1.00)

        # Beat 7: Highlight Part II (Gated Cells)
        self.play_for_beat(
            7, road_boxes[0][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            road_boxes[1][0].animate.set_stroke(road_boxes[1][1], width=3.8),
            total_beats=11, frac=1.00)

        # Beat 8: Highlight Part III (Spatial & SSM) + reveal gold studio banner
        self.play_for_beat(
            8, road_boxes[1][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            road_boxes[2][0].animate.set_stroke(road_boxes[2][1], width=3.8),
            FadeIn(cta_box), FadeIn(cta_txt),
            total_beats=11, frac=1.00)

        # Beat 9: Reveal clean URL-free footer pointing to description below
        self.play_for_beat(9, road_boxes[2][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0), FadeIn(footer), total_beats=11, frac=1.00)

        # Beat 10: Gentle closing fade out
        self.fade_out_at_end(FadeOut(headline), FadeOut(road_cards), FadeOut(cta_box), FadeOut(cta_txt), FadeOut(footer))
