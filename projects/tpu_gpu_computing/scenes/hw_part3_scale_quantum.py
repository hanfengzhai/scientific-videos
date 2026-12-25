"""Part III Manim scenes (s11 through s15): Interconnects, Ring vs Tree AllReduce & ZeRO,
Pipeline 1F1B & Compiler Fusion, 3D Bloch Sphere Quantum Qubit, Quantum Gates/Noise/QEC,
and Six-Step Performance Playbook & Chip Advisor."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from hw_solvers import (
    _legend_entry,
    _make_cube_wireframe,
    _make_plot_axes,
    _make_sphere_wireframe,
    _math_legend_entry,
    _vec_arrow3d,
    allreduce_alpha_beta,
    apply_gate_sequence,
    bloch_rotation_arc,
    grover_search_simulation,
    kernel_fusion_analysis,
    pipeline_1f1b_analysis,
    quantum_noise_and_surface_code,
    workload_advisor_matrix,
    zero_sharding_memory,
)


# ---------------------------------------------------------------------------
# Scene 11: Multi-Chip Interconnects, Ring vs. Tree AllReduce & ZeRO (12 beats)
# ---------------------------------------------------------------------------

class InterconnectsAllReduceZeroScene(SciVidScene):
    scene_id = "s11_interconnects_allreduce_zero"
    default_duration_s = 86.0

    def construct(self):
        from manim import (
            Create, DashedLine, DOWN, FadeIn, FadeOut, Indicate, LEFT,
            ManimColor, MathTex, Rectangle, ReplacementTransform, RIGHT,
            Succession, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Fast links and sharding unite chips into one")
        headline.to_edge(UP, buff=0.34)

        ar = allreduce_alpha_beta(num_chips=64, alpha_us=5.0, bw_gbps=400.0)
        zr = zero_sharding_memory(params_b=70.0, dp_chips=64)

        # Left framed 4-spine log-log plot: Ring vs Tree AllReduce with crisp LaTeX numeric ticks
        ax_l, frame_l, fr_l = _make_plot_axes(
            self, center=(-3.32, 0.40, 0.0), x_len=5.05, y_len=3.55,
            x_range=(-2.1, 3.1, 1.0), y_range=(-1.6, 1.8, 1.0),
            x_ticks=[(-2, "10^{-2}"), (-1, "10^{-1}"), (0, "10^{0}"), (1, "10^{1}"), (2, "10^{2}"), (3, "10^{3}")],
            y_ticks=[(-1, "10^{-1}"), (0, "10^{0}"), (1, "10^{1}")],
        )
        xl_lab = MathTex(r"\text{Payload } M\;\text{[MB]}", font_size=23, color=self.ink()).next_to(fr_l, DOWN, buff=0.12).set_x(frame_l.get_center()[0])
        yl_lab = MathTex(r"\text{Time } T\;\text{[ms, } P=64\text{]}", font_size=24, color=self.ink()).next_to(frame_l, UP, buff=0.10)

        lx_m = np.log10(ar["msg_mb"])
        c_ring = VMobject(color=self.accent_alt(), stroke_width=4.2).set_points_as_corners(
            [ax_l.c2p(float(x), float(np.clip(math.log10(max(1e-4, y)), -1.52, 1.72))) for x, y in zip(lx_m, ar["t_ring_ms"])])
        c_tree = VMobject(color=self.highlight(), stroke_width=4.0).set_points_as_corners(
            [ax_l.c2p(float(x), float(np.clip(math.log10(max(1e-4, y)), -1.52, 1.72))) for x, y in zip(lx_m, ar["t_tree_ms"])])

        x_cross = float(np.clip(math.log10(max(1e-2, ar["crossover_mb"])), -1.9, 2.9))
        l_cross = DashedLine(ax_l.c2p(x_cross, -1.6), ax_l.c2p(x_cross, 1.8), color=self.accent(), stroke_width=2.0)
        cross_lbl = MathTex(rf"M^* \approx {ar['crossover_mb']:.0f}\;\text{{MB}}", font_size=21, color=self.accent()).move_to(ax_l.c2p(x_cross + 0.78, -1.18))

        leg_l = VGroup(
            _legend_entry(self, "Ring (Large M)", self.accent_alt(), 0.50),
            _legend_entry(self, "Tree (Small M)", self.highlight(), 0.50),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.10).move_to(ax_l.c2p(-0.55, 1.25))

        # Right framed 4-spine plot: ZeRO-0..3 per-chip memory with explicit y_min=0 (1 GB) & 10^0..10^3 ticks
        ax_r, frame_r, fr_r = _make_plot_axes(
            self, center=(3.52, 0.40, 0.0), x_len=5.05, y_len=3.55,
            x_range=(-0.6, 3.6, 1.0), y_range=(0.0, 3.4, 1.0),
            x_ticks=[],
            y_ticks=[(0, "10^{0}"), (1, "10^{1}"), (2, "10^{2}"), (3, "10^{3}")],
        )
        xr_lab = MathTex(r"\text{ZeRO Stage (70B Model, } N_d = 64\text{)}", font_size=22, color=self.ink()).next_to(frame_r, DOWN, buff=0.45)
        yr_lab = MathTex(r"\text{Memory / Chip [GB]}", font_size=24, color=self.ink()).next_to(frame_r, UP, buff=0.10)

        hbm_y = math.log10(80.0)
        hbm_line = DashedLine(ax_r.c2p(-0.6, hbm_y), ax_r.c2p(3.6, hbm_y), color=ManimColor("#4ADE80"), stroke_width=2.4)
        hbm_lbl = MathTex(r"80\;\text{GB Cap}", font_size=21, color=ManimColor("#4ADE80")).move_to(ax_r.c2p(2.96, 2.12))

        zero_bars = VGroup()
        bar_cols = [self.accent_alt(), self.highlight(), self.accent(), ManimColor("#4ADE80")]
        for st in (0, 1, 2, 3):
            gb = zr["stages"][st]["total_gb"]
            ly = float(np.clip(math.log10(max(1.5, gb)), 0.15, 3.22))
            p0 = ax_r.c2p(float(st), 0.0)
            p1 = ax_r.c2p(float(st), ly)
            bh = max(0.14, p1[1] - p0[1])
            bar = Rectangle(width=0.66, height=bh, fill_color=bar_cols[st], fill_opacity=0.88, stroke_width=0.0)
            bar.move_to([p0[0], p0[1] + 0.5 * bh, 0.0])
            val = MathTex(rf"{gb:.0f}" if gb >= 30 else rf"{gb:.1f}", font_size=20, color=bar_cols[st]).next_to(bar, UP, buff=0.06)
            tag = MathTex(rf"\text{{Z{st}}}", font_size=20, color=self.ink()).next_to(bar, DOWN, buff=0.09)
            zero_bars.add(VGroup(bar, val, tag))

        # Bottom equation: Ring AllReduce -> smooth ReplacementTransform on Beat 8 to ZeRO memory
        eq_ring = VGroup(
            MathTex(r"T_{\mathrm{ring}}", font_size=32, color=self.accent_alt()),
            MathTex("=", font_size=32, color=self.ink()),
            MathTex(r"2(P - 1)\alpha + 2\frac{P - 1}{P}\frac{M}{B}", font_size=32, color=self.highlight()),
        ).arrange(RIGHT, buff=0.20).to_edge(DOWN, buff=0.22)

        eq_zero = VGroup(
            MathTex(r"M_{\mathrm{chip}}", font_size=34, color=ManimColor("#4ADE80")),
            MathTex(r"\approx", font_size=34, color=self.ink()),
            MathTex(r"\frac{16\,\Psi}{N_d}\;\text{bytes}", font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.22)

        # Beat 0 & 1: Headline + left Ring/Tree axes with numeric ticks
        self.play_for_beat(0, FadeIn(headline), total_beats=12, frac=1.00)
        self.play_for_beat(1, FadeIn(fr_l), FadeIn(xl_lab), FadeIn(yl_lab), total_beats=12, frac=1.00)

        # Beat 2 & 3: Highlight topology chip count & payload axes before introducing Ring AllReduce
        self.play_for_beat(2, Indicate(yl_lab, color=self.accent()), total_beats=12, frac=1.00)
        self.play_for_beat(3, Indicate(xl_lab, color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 4 & 5: Write Ring AllReduce equation right on Beat 4 + plot Ring curve & highlight terms
        self.play_for_beat(4, Write(eq_ring), Create(c_ring), FadeIn(leg_l[0]), total_beats=12, frac=1.00)
        self.play_for_beat(5, Indicate(eq_ring[2], color=self.highlight()), Indicate(c_ring, color=self.accent_alt(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 6 & 7: Plot Tree AllReduce curve + exact crossover size M*
        self.play_for_beat(6, Create(c_tree), FadeIn(leg_l[1]), total_beats=12, frac=1.00)
        self.play_for_beat(7, Create(l_cross), FadeIn(cross_lbl), total_beats=12, frac=1.00)

        # Beat 8: Smoothly swap eq_ring -> eq_zero + reveal right ZeRO chart AND all Z0..Z3 bars BEFORE hero capture (~75-80%)!
        self.play_for_beat(
            8, ReplacementTransform(eq_ring, eq_zero),
            FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), Create(hbm_line), FadeIn(hbm_lbl),
            FadeIn(zero_bars[0]),
            total_beats=12, frac=0.52,
        )
        self.play_for_beat(
            8, FadeIn(zero_bars[1]), FadeIn(zero_bars[2]), FadeIn(zero_bars[3]),
            total_beats=12, frac=1.00,
        )

        # Beat 9: Highlight 1120 GB OOM bar blowing straight past 80 GB Cap
        self.play_for_beat(9, Indicate(zero_bars[0], color=self.accent_alt()), Indicate(hbm_lbl, color=ManimColor("#4ADE80")), total_beats=12, frac=1.00)

        # Beat 10: Sequentially highlight Z1 (optimizer) -> Z2 (gradients) -> Z3 (weights under 80 GB cap)
        self.play_for_beat(
            10,
            Succession(
                Indicate(zero_bars[1], color=self.highlight()),
                Indicate(zero_bars[2], color=self.accent()),
                Indicate(zero_bars[3], color=ManimColor("#4ADE80")),
            ),
            total_beats=12, frac=1.00, max_anim_s=4.5,
        )

        # Beat 11: Smooth fade out into Scene 12
        self.fade_out_at_end(
            FadeOut(headline),
            FadeOut(fr_l), FadeOut(xl_lab), FadeOut(yl_lab), FadeOut(c_ring), FadeOut(c_tree), FadeOut(l_cross), FadeOut(cross_lbl), FadeOut(leg_l),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab), FadeOut(hbm_line), FadeOut(hbm_lbl), FadeOut(zero_bars),
            FadeOut(eq_zero),
        )


# ---------------------------------------------------------------------------
# Scene 12: Pipeline 1F1B Bubbles, Tensor Parallelism & Kernel Fusion (11 beats)
# ---------------------------------------------------------------------------

class PipelineTpFusionScene(SciVidScene):
    scene_id = "s12_pipeline_1f1b_tp_fusion"
    default_duration_s = 82.0

    def construct(self):
        from manim import (
            Create, DoubleArrow, Dot, DOWN, FadeIn, FadeOut, Indicate, LEFT,
            ManimColor, MathTex, MoveAlongPath, Rectangle, ReplacementTransform,
            RIGHT, RoundedRectangle, Square, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Schedules, layer splits, and fusion hide cluster overhead")
        headline.to_edge(UP, buff=0.34)

        pp = pipeline_1f1b_analysis(stages=4)
        kf = kernel_fusion_analysis()

        # Top-left: True collision-free parity-interleaved 4-stage 1F1B schedule + compact Forward/Backward legend
        gantt = VGroup()
        p_st, m_mb, n_slots = 4, 4, 14
        cell_w, cell_h = 0.32, 0.26
        gantt_hdr = self.make_text("4-Stage 1F1B Pipeline", color=self.ink()).scale(0.52).move_to([-3.35, 2.66, 0.0])

        f_sw = Square(side_length=0.18, fill_color=self.accent(), fill_opacity=0.92, stroke_width=0.6, stroke_color=self.ink())
        f_tx = self.make_text("Forward (F)", color=self.accent()).scale(0.42)
        b_sw = Square(side_length=0.18, fill_color=self.highlight(), fill_opacity=0.92, stroke_width=0.6, stroke_color=self.ink())
        b_tx = self.make_text("Backward (B)", color=self.highlight()).scale(0.42)
        gantt_leg = VGroup(
            VGroup(f_sw, f_tx).arrange(RIGHT, buff=0.10),
            VGroup(b_sw, b_tx).arrange(RIGHT, buff=0.10),
        ).arrange(RIGHT, buff=0.42).move_to([-3.35, 2.30, 0.0])

        for st in range(p_st):
            yy = 1.94 - st * 0.31
            st_lbl = MathTex(rf"S_{st}", font_size=19, color=self.ink()).move_to([-5.88, yy, 0.0])
            gantt.add(st_lbl)
            f_slots = {2 * k + st for k in range(m_mb)}
            b_slots = {2 * k + (2 * p_st - 1 - st) for k in range(m_mb)}
            for slot in range(n_slots):
                xx = -5.46 + slot * 0.35
                if slot in f_slots:
                    col, op = self.accent(), 0.90
                elif slot in b_slots:
                    col, op = self.highlight(), 0.90
                else:
                    col, op = ManimColor("#1E2839"), 0.55
                gantt.add(Rectangle(width=cell_w, height=cell_h, fill_color=col, fill_opacity=op, stroke_width=0.6, stroke_color=self.ink()).move_to([xx, yy, 0.0]))

        # Bottom-left framed 4-spine plot: Pipeline bubble share vs microbatches m with crisp LaTeX ticks
        ax_l, frame_l, fr_l = _make_plot_axes(
            self, center=(-3.32, -0.82, 0.0), x_len=5.05, y_len=1.95,
            x_range=(1.0, 32.5, 8.0), y_range=(0.0, 82.0, 25.0),
            x_ticks=[(1, "1"), (8, "8"), (16, "16"), (24, "24"), (32, "32")],
            y_ticks=[(0, "0"), (25, "25"), (50, "50"), (75, "75")],
            tick_font_size=17,
        )
        xl_lab = MathTex(r"\text{Microbatches } m", font_size=21, color=self.ink()).next_to(fr_l, DOWN, buff=0.08).set_x(frame_l.get_center()[0])
        yl_lab = MathTex(r"\text{Idle Bubble [\%]}", font_size=21, color=self.ink()).next_to(frame_l, UP, buff=0.08)
        c_bub = VMobject(color=self.accent_alt(), stroke_width=4.0).set_points_as_corners(
            [ax_l.c2p(float(m), float(np.clip(100.0 * b, 1.0, 79.0))) for m, b in zip(pp["microbatches"], pp["bubble_frac"])])

        # Right Phase A (Beats 4..6): Dedicated Tensor Parallelism layer-split visual (NO Fusion axes yet!)
        tp_box = RoundedRectangle(
            corner_radius=0.14, width=5.15, height=3.55,
            fill_color=ManimColor("#141E2F"), fill_opacity=0.95,
            stroke_color=self.accent(), stroke_width=2.0,
        ).move_to([3.52, 0.40, 0.0])
        tp_hdr = self.make_text("Tensor Parallelism Split", color=self.accent()).scale(0.56).move_to([3.52, 1.82, 0.0])
        tp_sub = MathTex(r"\text{Split layer } W \text{ across } d_{\mathrm{tp}} \text{ local chips}", font_size=21, color=self.ink()).move_to([3.52, 1.32, 0.0])
        shard_cols = [self.accent(), ManimColor("#4ADE80"), self.highlight(), ManimColor("#C084FC")]
        tp_shards = VGroup()
        for idx, col in enumerate(shard_cols):
            sx = 1.92 + idx * 1.06
            sh = RoundedRectangle(
                corner_radius=0.08, width=0.86, height=1.22,
                fill_color=col, fill_opacity=0.22, stroke_color=col, stroke_width=2.2,
            ).move_to([sx, 0.25, 0.0])
            w_lbl = MathTex(rf"W_{idx + 1}", font_size=24, color=col).move_to([sx, 0.46, 0.0])
            c_lbl = MathTex(rf"\text{{Chip }}{idx}", font_size=18, color=self.ink()).move_to([sx, -0.06, 0.0])
            tp_shards.add(VGroup(sh, w_lbl, c_lbl))
        tp_link = DoubleArrow([1.50, -0.68, 0.0], [5.54, -0.68, 0.0], buff=0.04, color=self.highlight(), stroke_width=3.0, tip_length=0.16)
        tp_link_lbl = MathTex(r"\text{Fast Local NVLink / ICI AllReduce Sync}", font_size=20, color=self.highlight()).move_to([3.52, -1.04, 0.0])
        tp_card = VGroup(tp_box, tp_hdr, tp_sub, tp_shards, tp_link, tp_link_lbl)

        # Right Phase B (Beats 7..9): Compiler kernel fusion speedup vs merged chain length L with numeric ticks
        ax_r, frame_r, fr_r = _make_plot_axes(
            self, center=(3.52, 0.40, 0.0), x_len=5.05, y_len=3.55,
            x_range=(1.0, 10.2, 3.0), y_range=(0.0, 10.5, 2.0),
            x_ticks=[(1, "1"), (4, "4"), (7, "7"), (10, "10")],
            y_ticks=[(0, "0"), (2, "2"), (4, "4"), (6, "6"), (8, "8"), (10, "10")],
        )
        xr_lab = MathTex(r"\text{Merged Operations } L", font_size=23, color=self.ink()).next_to(fr_r, DOWN, buff=0.12).set_x(frame_r.get_center()[0])
        yr_lab = MathTex(r"\text{Fused Kernel Speedup [}\times\text{]}", font_size=24, color=self.ink()).next_to(frame_r, UP, buff=0.10)

        fus_pts = [ax_r.c2p(float(L), float(np.clip(sp, 0.5, 10.2))) for L, sp in zip(kf["chain_lens"], kf["speedup"])]
        c_fus = VMobject(color=ManimColor("#4ADE80"), stroke_width=4.4).set_points_as_corners(fus_pts)
        fus_dot = Dot(fus_pts[0], radius=0.09, color=ManimColor("#4ADE80"))
        c_eag = VMobject(color=self.accent_alt(), stroke_width=3.2).set_points_as_corners(
            [ax_r.c2p(1.0, 1.0), ax_r.c2p(10.0, 1.0)])

        leg_r = VGroup(
            _legend_entry(self, "XLA / Triton Fused", ManimColor("#4ADE80"), 0.50),
            _legend_entry(self, "Eager Baseline (1x)", self.accent_alt(), 0.50),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.11).move_to(ax_r.c2p(4.45, 8.25))

        # Bottom equations: bubble share -> TP scaling -> fused HBM (clean ReplacementTransform!)
        eq_bub = VGroup(
            MathTex(r"f_{\mathrm{bubble}}", font_size=33, color=self.accent_alt()),
            MathTex("=", font_size=33, color=self.ink()),
            MathTex(r"\frac{p - 1}{m + p - 1}", font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.20)

        eq_tp = VGroup(
            MathTex(r"\frac{T_{\mathrm{comm}}}{T_{\mathrm{comp}}}", font_size=34, color=self.accent()),
            MathTex(r"\propto", font_size=34, color=self.ink()),
            MathTex(r"\frac{d_{\mathrm{tp}}}{B_{\mathrm{link}}}", font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.18)

        eq_fus = VGroup(
            MathTex(r"\mathrm{HBM}_{\mathrm{fused}}", font_size=33, color=ManimColor("#4ADE80")),
            MathTex("=", font_size=33, color=self.ink()),
            MathTex(r"\frac{1}{L}\,\mathrm{HBM}_{\mathrm{eager}}", font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.20)

        # Beat 0 & 1: Headline + 4-stage 1F1B Gantt with F/B legend + bubble formula
        self.play_for_beat(0, FadeIn(headline), FadeIn(gantt_hdr), FadeIn(gantt_leg), FadeIn(gantt), total_beats=11, frac=1.00)
        self.play_for_beat(1, Write(eq_bub), total_beats=11, frac=1.00)

        # Beat 2 & 3: Reveal bubble share curve with numeric ticks dropping as microbatches m grow
        self.play_for_beat(2, FadeIn(fr_l), FadeIn(xl_lab), FadeIn(yl_lab), total_beats=11, frac=1.00)
        self.play_for_beat(3, Create(c_bub), total_beats=11, frac=1.00)

        # Beat 4, 5 & 6: Dedicated Tensor Parallelism card + T_comm / T_comp equation (NO Fusion axes during TP!)
        self.play_for_beat(4, FadeIn(tp_card), total_beats=11, frac=1.00)
        self.play_for_beat(5, ReplacementTransform(eq_bub, eq_tp), Indicate(tp_link, color=self.highlight()), total_beats=11, frac=1.00)
        self.play_for_beat(6, Indicate(tp_shards, color=self.accent()), total_beats=11, frac=1.00)

        # Beat 7: Fade out TP card cleanly -> reveal Fused Kernel Speedup axes, numeric ticks & eager 1x baseline
        self.play_for_beat(7, FadeOut(tp_card), total_beats=11, frac=0.30, max_anim_s=None)
        self.play_for_beat(7, FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), Create(c_eag), FadeIn(leg_r[1]), total_beats=11, frac=1.00)

        # Beat 8: Swap bottom equation -> HBM_fused AND draw green fusion speedup curve BEFORE hero capture (~75-80%)!
        self.play_for_beat(
            8, ReplacementTransform(eq_tp, eq_fus),
            Create(c_fus), FadeIn(leg_r[0]),
            total_beats=11, frac=1.00,
        )

        # Beat 9: Animate glowing marker gliding up the fused kernel speedup curve + highlight eq_fus
        self.play_for_beat(9, FadeIn(fus_dot), total_beats=11, frac=0.18, max_anim_s=None)
        self.play_for_beat(9, MoveAlongPath(fus_dot, c_fus), Indicate(eq_fus, color=ManimColor("#4ADE80")), total_beats=11, frac=1.00, max_anim_s=3.6)

        # Beat 10: Smooth fade out into Scene 13 (3D Quantum Bloch Sphere)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(gantt_hdr), FadeOut(gantt_leg), FadeOut(gantt),
            FadeOut(fr_l), FadeOut(xl_lab), FadeOut(yl_lab), FadeOut(c_bub),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab), FadeOut(c_eag), FadeOut(c_fus), FadeOut(fus_dot),
            FadeOut(leg_r), FadeOut(eq_fus),
        )


# ---------------------------------------------------------------------------
# Scene 13: 3D Quantum Bloch Sphere Qubits, Superposition & Phase Gates (12 beats)
# ---------------------------------------------------------------------------

class QuantumBlochSphere3DScene(SciVid3DScene):
    scene_id = "s13_quantum_bloch_sphere_3d"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            Create, DEGREES, Dot3D, DOWN, FadeIn, FadeOut, Indicate, Line,
            ManimColor, MathTex, OUT, RIGHT, Rotate, UP, VGroup, VMobject,
        )

        self.set_camera_orientation(phi=60 * DEGREES, theta=-48 * DEGREES)
        rot0 = self.camera.get_rotation_matrix()

        headline = self.make_text("Qubits hold complex amplitudes on a 3D sphere")
        headline.to_edge(UP, buff=0.34)

        cube_center = rot0.T @ np.array([-3.05, 0.05, 0.0])
        cx, cy, cz = float(cube_center[0]), float(cube_center[1]), float(cube_center[2])
        side = 2.95
        R = 1.02
        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.35)
        sphere = _make_sphere_wireframe(center=(cx, cy, cz), radius=R, color="#4A98B8", stroke_width=1.35, stroke_opacity=0.52)

        def to_world(bloch_v):
            return cube_center + np.asarray(bloch_v, dtype=float) * R

        # Pure-vector X, Y, Z Bloch axes & poles + invisible tip anchors for screen-projected x, y, z labels
        ax_x = _vec_arrow3d(cube_center, to_world([1.18, 0.0, 0.0]), color=ManimColor("#8FA4C2"), stroke_width=2.2, tip_len=0.14, tip_r=0.045)
        ax_y = _vec_arrow3d(cube_center, to_world([0.0, 1.18, 0.0]), color=ManimColor("#8FA4C2"), stroke_width=2.2, tip_len=0.14, tip_r=0.045)
        ax_z = _vec_arrow3d(cube_center, to_world([0.0, 0.0, 1.22]), color=ManimColor("#8FA4C2"), stroke_width=2.4, tip_len=0.14, tip_r=0.045)
        tip_x = Dot3D(point=to_world([1.36, 0.0, 0.0]), radius=0.001, fill_opacity=0.0)
        tip_y = Dot3D(point=to_world([0.0, 1.36, 0.0]), radius=0.001, fill_opacity=0.0)
        tip_z = Dot3D(point=to_world([0.0, 0.0, 1.40]), radius=0.001, fill_opacity=0.0)

        pole_0 = Dot3D(point=to_world([0.0, 0.0, 1.0]), radius=0.075, color=ManimColor("#4ADE80"))
        pole_1 = Dot3D(point=to_world([0.0, 0.0, -1.0]), radius=0.075, color=self.accent_alt())

        lbl_x = MathTex("x", font_size=24, color=self.ink())
        lbl_y = MathTex("y", font_size=24, color=self.ink())
        lbl_z = MathTex("z", font_size=24, color=self.ink())

        def _bind_axis_label(lbl_mob, tip_mob):
            def _upd(mob):
                p2d = self.camera.project_points(np.array([tip_mob.get_center()]))[0]
                mob.move_to([float(p2d[0]), float(p2d[1]), 0.0])
            _upd(lbl_mob)
            lbl_mob.add_updater(_upd)

        _bind_axis_label(lbl_x, tip_x)
        _bind_axis_label(lbl_y, tip_y)
        _bind_axis_label(lbl_z, tip_z)

        # Exact unitary rotation arcs from QuantumComputingModel:
        # 1) Hadamard H rotates |0> around (X+Z)/sqrt(2) by pi -> |+> = (1, 0, 0)
        psi_0 = np.array([1.0 + 0.0j, 0.0 + 0.0j])
        arc_h = bloch_rotation_arc(axis=[1.0, 0.0, 1.0], angle_rad=math.pi, psi0=psi_0, n_steps=40)
        psi_plus = arc_h["states"][-1]["psi"]
        # 2) Z phase gate rotates |+> around Z by pi -> |-> = (-1, 0, 0)
        arc_z = bloch_rotation_arc(axis=[0.0, 0.0, 1.0], angle_rad=math.pi, psi0=psi_plus, n_steps=40)

        h_trail = VMobject(color=self.accent(), stroke_width=4.6).set_points_as_corners([to_world(p) for p in arc_h["bloch_pts"]])
        z_trail = VMobject(color=self.accent_alt(), stroke_width=4.6).set_points_as_corners([to_world(p) for p in arc_z["bloch_pts"]])

        # Initial state vector arrow at |0> (rotates on sphere surface via exact unitary Rotate!)
        vec_0 = _vec_arrow3d(cube_center, to_world([0.0, 0.0, 1.0]), color=self.highlight(), stroke_width=5.4, tip_len=0.20, tip_r=0.075)

        # Fixed-in-frame right HUD (strict separation: stroke_hud vs text_hud!)
        eq_psi = VGroup(
            MathTex(r"|\psi\rangle", font_size=34, color=self.highlight()),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex(r"\alpha|0\rangle + \beta|1\rangle", font_size=34, color=self.accent()),
        ).arrange(RIGHT, buff=0.20).move_to([3.55, 2.22, 0.0])

        eq_bloch = MathTex(
            r"|\psi\rangle = \cos(\theta/2)|0\rangle + e^{i\phi}\sin(\theta/2)|1\rangle",
            font_size=25, color=self.highlight(),
        ).move_to([3.55, 1.44, 0.0])

        eq_norm = MathTex(r"|\alpha|^2 + |\beta|^2 = 1", font_size=34, color=ManimColor("#4ADE80")).to_edge(DOWN, buff=0.26)

        sw_h = Line([1.55, 0.62, 0.0], [2.02, 0.62, 0.0], color=self.accent(), stroke_width=4.6)
        tx_h = MathTex(r"H\text{ Gate: }|0\rangle \to |+\rangle = \frac{|0\rangle+|1\rangle}{\sqrt{2}}", font_size=22, color=self.accent()).next_to(sw_h, RIGHT, buff=0.14)

        sw_z = Line([1.55, -0.06, 0.0], [2.02, -0.06, 0.0], color=self.accent_alt(), stroke_width=4.6)
        tx_z = MathTex(r"Z\text{ Gate: }\phi \to \phi + \pi\;(50/50)", font_size=23, color=self.accent_alt()).next_to(sw_z, RIGHT, buff=0.14)

        pole_note = MathTex(r"\text{North: }|0\rangle \qquad \text{South: }|1\rangle", font_size=24, color=self.ink()).move_to([3.55, -0.82, 0.0])
        exp_note = MathTex(r"n\text{ Qubits} \Rightarrow 2^n\text{ States } (50 \to 16\text{ PB})", font_size=22, color=self.highlight()).move_to([3.55, -1.52, 0.0])

        stroke_hud = [sw_h, sw_z]
        text_hud = [headline, eq_psi, eq_bloch, eq_norm, tx_h, tx_z, pole_note, exp_note, lbl_x, lbl_y, lbl_z]
        self.add_fixed_in_frame_mobjects(*stroke_hud, *text_hud)
        for m in stroke_hud:
            m.set_fill(opacity=0.0)
            m.set_stroke(opacity=0.0)
        for m in text_hud:
            m.set_opacity(0.0)

        world_grp = VGroup(cube, sphere, ax_x, ax_y, ax_z, tip_x, tip_y, tip_z, pole_0, pole_1, vec_0)

        # Beat 0 & 1: Headline + 1:1:1 wireframe cube + 2^n memory wall tag
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(cube), total_beats=12, frac=1.00)
        self.play_for_beat(1, exp_note.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 2 & 3: Qubit state equation |psi> = alpha|0> + beta|1> and normalization |alpha|^2 + |beta|^2 = 1
        self.play_for_beat(2, eq_psi.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(3, eq_norm.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 4 & 5: Reveal 3D Bloch sphere + labeled x, y, z axes + Bloch angle equation (theta, phi) + poles
        self.add(tip_x, tip_y, tip_z)
        self.play_for_beat(
            4, FadeIn(sphere), FadeIn(ax_x), FadeIn(ax_y), FadeIn(ax_z),
            lbl_x.animate.set_opacity(1.0), lbl_y.animate.set_opacity(1.0), lbl_z.animate.set_opacity(1.0),
            eq_bloch.animate.set_opacity(1.0),
            total_beats=12, frac=1.00,
        )
        self.play_for_beat(5, FadeIn(pole_0), FadeIn(pole_1), FadeIn(vec_0), pole_note.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 6: Highlight measurement collapse probabilities |alpha|^2 and |beta|^2
        self.play_for_beat(6, Indicate(eq_norm, color=ManimColor("#4ADE80")), total_beats=12, frac=1.00)

        # Beat 7: Apply Hadamard gate H -> exact surface unitary rotation around (X+Z)/sqrt(2) by pi to |+>
        self.play_for_beat(
            7, Create(h_trail),
            Rotate(vec_0, angle=math.pi, axis=np.array([1.0, 0.0, 1.0]), about_point=cube_center),
            sw_h.animate.set_stroke(opacity=1.0), tx_h.animate.set_opacity(1.0),
            total_beats=12, frac=1.00,
        )
        world_grp.add(h_trail)

        # Beat 8: Apply Z phase gate -> exact surface unitary rotation around Z by pi to |->
        self.play_for_beat(
            8, Create(z_trail),
            Rotate(vec_0, angle=math.pi, axis=OUT, about_point=cube_center),
            sw_z.animate.set_stroke(opacity=1.0), tx_z.animate.set_opacity(1.0),
            total_beats=12, frac=1.00,
        )
        world_grp.add(z_trail)

        # Beat 9 & 10: Smooth 3D rotation of Bloch sphere cube (x, y, z labels track cleanly!) + 2^n scaling
        self.play_for_beat(9, Rotate(world_grp, angle=0.55, axis=OUT, about_point=cube_center), total_beats=12, frac=1.00)
        self.play_for_beat(10, Rotate(world_grp, angle=0.45, axis=OUT, about_point=cube_center), Indicate(exp_note, color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Scene 14
        self.fade_out_at_end(
            FadeOut(world_grp),
            *[m.animate.set_stroke(opacity=0.0) for m in stroke_hud],
            *[m.animate.set_opacity(0.0) for m in text_hud],
        )


# ---------------------------------------------------------------------------
# Scene 14: Quantum Gates, Interference, Noise & Surface-Code QEC (12 beats)
# ---------------------------------------------------------------------------

class QuantumGatesNoiseQecScene(SciVidScene):
    scene_id = "s14_quantum_gates_noise_qec"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            Create, DashedLine, Dot, DOWN, FadeIn, FadeOut, Indicate, LEFT, Line,
            ManimColor, MathTex, Rectangle, ReplacementTransform, RIGHT, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Interference boosts answers while noise needs error correction")
        if headline.width > 12.5:
            headline.scale_to_fit_width(12.5)
        headline.to_edge(UP, buff=0.34)

        seq = apply_gate_sequence(["H", "Z", "H"])
        grov = grover_search_simulation(n_qubits=6, target_idx=0, n_steps=12)
        qec = quantum_noise_and_surface_code()

        # Left Phase A (Beats 0..3): Signed amplitude bars for Start -> H -> Z -> H
        amp_cols = VGroup()
        step_titles = ("Start", "After H", "After Z", "After H")
        xs_c = [-5.45, -4.05, -2.65, -1.25]
        zero_y = 0.25
        for idx, (st_lbl, xc) in enumerate(zip(step_titles, xs_c)):
            psi = seq["history"][idx]["psi"]
            a0, a1 = float(np.real(psi[0])), float(np.real(psi[1]))
            card = Rectangle(width=1.22, height=3.15, fill_color=ManimColor("#141E2E"), fill_opacity=0.92, stroke_color=ManimColor("#3A4760"), stroke_width=1.6).move_to([xc, 0.28, 0.0])
            hdr = self.make_text(st_lbl, color=self.ink()).scale(0.44).move_to([xc, 1.56, 0.0])
            zline = Line([xc - 0.50, zero_y, 0.0], [xc + 0.50, zero_y, 0.0], color=ManimColor("#6A7D9B"), stroke_width=1.4)
            parts = [card, hdr, zline]
            for val, dx_b, col in ((a0, -0.22, self.accent()), (a1, 0.22, ManimColor("#C084FC"))):
                bh = abs(val) * 0.95
                if bh > 0.03:
                    by = zero_y + 0.5 * bh if val >= 0 else zero_y - 0.5 * bh
                    parts.append(Rectangle(width=0.32, height=bh, fill_color=col, fill_opacity=0.90, stroke_width=0.0).move_to([xc + dx_b, by, 0.0]))
            lbl_01 = MathTex(r"|0\rangle\;\;|1\rangle", font_size=19, color=self.ink()).move_to([xc, -1.04, 0.0])
            parts.append(lbl_01)
            amp_cols.add(VGroup(*parts))

        # Left Phase B (Beats 4..10): 6-qubit Grover 0..12 steps with numeric ticks + Peak dot & >= 28 px label clearance
        ax_gl, frame_gl, fr_gl = _make_plot_axes(
            self, center=(-3.32, 0.40, 0.0), x_len=5.05, y_len=3.55,
            x_range=(0.0, 12.2, 3.0), y_range=(0.0, 124.0, 25.0),
            x_ticks=[(0, "0"), (3, "3"), (6, "6"), (9, "9"), (12, "12")],
            y_ticks=[(0, "0"), (25, "25"), (50, "50"), (75, "75"), (100, "100")],
        )
        xgl_lab = MathTex(r"\text{Grover Iterations } (N = 64)", font_size=23, color=self.ink()).next_to(fr_gl, DOWN, buff=0.12).set_x(frame_gl.get_center()[0])
        ygl_lab = MathTex(r"\text{Target Probability [\%]}", font_size=24, color=self.ink()).next_to(frame_gl, UP, buff=0.10)
        c_grov = VMobject(color=ManimColor("#4ADE80"), stroke_width=4.2).set_points_as_corners(
            [ax_gl.c2p(float(k), float(np.clip(100.0 * p, 0.5, 102.0))) for k, p in zip(grov["steps"], grov["target_probs"])])
        grov_dot = Dot(ax_gl.c2p(6.0, float(100.0 * grov["target_probs"][6])), radius=0.085, color=self.highlight())
        grov_pk = MathTex(r"\text{Peak } 99.7\%\text{ at } 6\text{ steps}", font_size=21, color=self.highlight()).move_to(ax_gl.c2p(6.0, 113.5))

        # Right Phase A (Beats 6..7): Circuit fidelity F(D) vs depth D with numeric ticks & T1/T2 badge
        ax_r1, frame_r1, fr_r1 = _make_plot_axes(
            self, center=(3.52, 0.40, 0.0), x_len=5.05, y_len=3.55,
            x_range=(0.0, 400.0, 100.0), y_range=(0.0, 108.0, 25.0),
            x_ticks=[(0, "0"), (100, "100"), (200, "200"), (300, "300"), (400, "400")],
            y_ticks=[(0, "0"), (25, "25"), (50, "50"), (75, "75"), (100, "100")],
        )
        xr1_lab = MathTex(r"\text{Circuit Depth } D\;\text{[gates]}", font_size=23, color=self.ink()).next_to(fr_r1, DOWN, buff=0.12).set_x(frame_r1.get_center()[0])
        yr1_lab = MathTex(r"\text{Circuit Fidelity } F\;\text{[\%]}", font_size=24, color=self.ink()).next_to(frame_r1, UP, buff=0.10)
        c_f1 = VMobject(color=ManimColor("#4ADE80"), stroke_width=3.8).set_points_as_corners(
            [ax_r1.c2p(float(d), float(np.clip(100.0 * f, 0.5, 104.0))) for d, f in zip(qec["depths"], qec["fidelities"][0.001])])
        c_f2 = VMobject(color=self.highlight(), stroke_width=3.8).set_points_as_corners(
            [ax_r1.c2p(float(d), float(np.clip(100.0 * f, 0.5, 104.0))) for d, f in zip(qec["depths"], qec["fidelities"][0.003])])
        c_f3 = VMobject(color=self.accent_alt(), stroke_width=3.8).set_points_as_corners(
            [ax_r1.c2p(float(d), float(np.clip(100.0 * f, 0.5, 104.0))) for d, f in zip(qec["depths"], qec["fidelities"][0.015])])
        t1_t2_note = MathTex(r"T_1:\;|1\rangle\!\to\!|0\rangle,\;\; T_2 \le 2T_1", font_size=20, color=self.accent()).move_to(ax_r1.c2p(282.0, 96.0))
        leg_r1 = VGroup(
            _math_legend_entry(self, r"\epsilon_g = 0.1\%", ManimColor("#4ADE80"), 20),
            _math_legend_entry(self, r"\epsilon_g = 0.3\%", self.highlight(), 20),
            _math_legend_entry(self, r"\epsilon_g = 1.5\%", self.accent_alt(), 20),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.09).move_to(ax_r1.c2p(292.0, 72.0))

        # Right Phase B (Beats 8..10): Surface-code threshold p_L vs p with 10^{-6}..10^{-1} numeric ticks
        ax_r2, frame_r2, fr_r2 = _make_plot_axes(
            self, center=(3.52, 0.40, 0.0), x_len=5.05, y_len=3.55,
            x_range=(-3.05, -1.78, 0.5), y_range=(-6.2, -0.4, 1.0),
            x_ticks=[(-3.0, "10^{-3}"), (-2.5, r"3\times 10^{-3}"), (-2.0, "10^{-2}")],
            y_ticks=[(-6, "10^{-6}"), (-5, "10^{-5}"), (-4, "10^{-4}"), (-3, "10^{-3}"), (-2, "10^{-2}"), (-1, "10^{-1}")],
        )
        xr2_lab = MathTex(r"\text{Physical Gate Error } p", font_size=23, color=self.ink()).next_to(fr_r2, DOWN, buff=0.12).set_x(frame_r2.get_center()[0])
        yr2_lab = MathTex(r"\text{Logical Error } p_L", font_size=24, color=self.ink()).next_to(frame_r2, UP, buff=0.10)
        lp = np.log10(qec["p_phys"])
        c_d3 = VMobject(color=self.accent_alt(), stroke_width=3.4).set_points_as_corners(
            [ax_r2.c2p(float(x), float(np.clip(math.log10(max(1e-7, y)), -6.1, -0.5))) for x, y in zip(lp, qec["logical_errors"][3])])
        c_d5 = VMobject(color=self.highlight(), stroke_width=3.6).set_points_as_corners(
            [ax_r2.c2p(float(x), float(np.clip(math.log10(max(1e-7, y)), -6.1, -0.5))) for x, y in zip(lp, qec["logical_errors"][5])])
        c_d9 = VMobject(color=ManimColor("#4ADE80"), stroke_width=4.2).set_points_as_corners(
            [ax_r2.c2p(float(x), float(np.clip(math.log10(max(1e-7, y)), -6.1, -0.5))) for x, y in zip(lp, qec["logical_errors"][9])])
        th_line = DashedLine(ax_r2.c2p(-2.0, -6.2), ax_r2.c2p(-2.0, -0.4), color=self.accent(), stroke_width=2.0)
        th_lbl = MathTex(r"p_{\mathrm{th}} = 1\%", font_size=22, color=self.accent()).move_to(ax_r2.c2p(-2.24, -5.40))
        leg_r2 = VGroup(
            _math_legend_entry(self, r"d = 3", self.accent_alt(), 20),
            _math_legend_entry(self, r"d = 5", self.highlight(), 20),
            _math_legend_entry(self, r"d = 9", ManimColor("#4ADE80"), 20),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.09).move_to(ax_r2.c2p(-2.78, -1.20))

        # Bottom equation: Hadamard H|0> -> smooth ReplacementTransform on Beat 6 to Fidelity F + T2 <= 2 T1
        eq_had = VGroup(
            MathTex(r"H|0\rangle", font_size=34, color=self.accent()),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex(r"\frac{|0\rangle + |1\rangle}{\sqrt{2}}", font_size=35, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.20)

        eq_fid = VGroup(
            MathTex("F", font_size=33, color=self.highlight()),
            MathTex(r"\approx", font_size=33, color=self.ink()),
            MathTex(r"e^{-t / T_2}(1 - \epsilon_g)^D, \qquad T_2 \le 2T_1", font_size=33, color=self.accent_alt()),
        ).arrange(RIGHT, buff=0.20).to_edge(DOWN, buff=0.22)

        # Beat 0, 1 & 2: Headline + Hadamard equation + Start -> H -> Z -> H signed amplitude bars
        self.play_for_beat(0, FadeIn(headline), Write(eq_had), FadeIn(amp_cols[0]), FadeIn(amp_cols[1]), total_beats=12, frac=1.00)
        self.play_for_beat(1, FadeIn(amp_cols[2]), total_beats=12, frac=1.00)
        self.play_for_beat(2, FadeIn(amp_cols[3]), total_beats=12, frac=1.00)

        # Beat 3 & 4: Swap left bars cleanly -> 6-qubit Grover 0..12 probability curve + peak dot!
        self.play_for_beat(3, Indicate(amp_cols[3], color=ManimColor("#C084FC")), total_beats=12, frac=1.00)
        self.play_for_beat(4, FadeOut(amp_cols), total_beats=12, frac=0.32, max_anim_s=None)
        self.play_for_beat(4, FadeIn(fr_gl), FadeIn(xgl_lab), FadeIn(ygl_lab), Create(c_grov), FadeIn(grov_dot), FadeIn(grov_pk), total_beats=12, frac=1.00)

        # Beat 5: Introduce T1 energy relaxation vs T2 phase coherence (reveal right frame & T1/T2 badge)
        self.play_for_beat(5, FadeIn(fr_r1), FadeIn(xr1_lab), FadeIn(yr1_lab), FadeIn(t1_t2_note), total_beats=12, frac=1.00)

        # Beat 6 & 7: Smooth ReplacementTransform -> Fidelity F + T2 <= 2 T1 & plot fidelity decay curves
        self.play_for_beat(6, ReplacementTransform(eq_had, eq_fid), Indicate(t1_t2_note, color=self.accent()), total_beats=12, frac=1.00)
        self.play_for_beat(7, Create(c_f1), Create(c_f2), Create(c_f3), FadeIn(leg_r1), total_beats=12, frac=1.00)

        # Beat 8 & 9: Swap right Fidelity panel cleanly -> Surface-code threshold scaling with numeric ticks!
        self.play_for_beat(
            8,
            FadeOut(fr_r1), FadeOut(xr1_lab), FadeOut(yr1_lab), FadeOut(t1_t2_note),
            FadeOut(c_f1), FadeOut(c_f2), FadeOut(c_f3), FadeOut(leg_r1),
            total_beats=12, frac=0.32, max_anim_s=None,
        )
        self.play_for_beat(
            8,
            FadeIn(fr_r2), FadeIn(xr2_lab), FadeIn(yr2_lab), Create(th_line), FadeIn(th_lbl),
            total_beats=12, frac=1.00,
        )
        self.play_for_beat(9, Create(c_d3), Create(c_d5), Create(c_d9), FadeIn(leg_r2), total_beats=12, frac=1.00)

        # Beat 10: Highlight d=9 suppression below threshold
        self.play_for_beat(10, Indicate(c_d9, color=ManimColor("#4ADE80"), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Scene 15
        self.fade_out_at_end(
            FadeOut(headline),
            FadeOut(fr_gl), FadeOut(xgl_lab), FadeOut(ygl_lab), FadeOut(c_grov), FadeOut(grov_dot), FadeOut(grov_pk),
            FadeOut(fr_r2), FadeOut(xr2_lab), FadeOut(yr2_lab), FadeOut(th_line), FadeOut(th_lbl),
            FadeOut(c_d3), FadeOut(c_d5), FadeOut(c_d9), FadeOut(leg_r2),
            FadeOut(eq_fid),
        )


# ---------------------------------------------------------------------------
# Scene 15: Six-Step Performance Playbook, Chip Advisor & URL-Free Closing (10 beats)
# ---------------------------------------------------------------------------

class PlaybookChipAdvisorScene(SciVidScene):
    scene_id = "s15_playbook_chip_advisor"
    default_duration_s = 74.0

    def construct(self):
        from manim import (
            FadeIn, FadeOut, Indicate, ManimColor, MathTex, RoundedRectangle, UP, VGroup,
        )

        headline = self.make_text("Check rooflines, fix memory, then match the chip")
        headline.to_edge(UP, buff=0.34)

        # ---- Part A (Beats 0..5): Six-step performance playbook (2 rows x 3 cards, zero undefined acronyms) ----
        steps = [
            ("1. Check Roofline", r"I \;\text{vs.}\; I^*", self.accent(), 26),
            ("2. Pick Precision", r"\text{FP64 / BF16+FP32}", self.highlight(), 26),
            ("3. Clean Memory", r"\eta_{\mathrm{coal}} \to 1,\; +1\text{ pad}", ManimColor("#4ADE80"), 26),
            ("4. Tile and Fuse", r"I_{\mathrm{tile}} = T/b,\; 1/L", self.accent(), 26),
            ("5. Overlap Scale", r"\text{ZeRO / 1F1B / TP}", self.accent_alt(), 26),
            ("6. Match Chip", r"\text{CPU / GPU / TPU / Quantum}", self.highlight(), 22),
        ]
        play_cards = VGroup()
        play_borders = []
        xs3 = (-4.20, 0.0, 4.20)
        ys2 = (1.10, -1.15)
        for idx, (st_title, st_math, col, fs) in enumerate(steps):
            row, col_i = idx // 3, idx % 3
            cx, cy = xs3[col_i], ys2[row]
            box = RoundedRectangle(
                corner_radius=0.14, width=3.65, height=1.72,
                fill_color=ManimColor("#161E2E"), fill_opacity=0.95,
                stroke_color=ManimColor("#3A4760"), stroke_width=2.0,
            ).move_to([cx, cy, 0.0])
            t_m = self.make_text(st_title, color=col).scale(0.62).move_to([cx, cy + 0.36, 0.0])
            m_m = MathTex(st_math, font_size=fs, color=self.ink()).move_to([cx, cy - 0.30, 0.0])
            play_borders.append((box, col))
            play_cards.add(VGroup(box, t_m, m_m))

        # ---- Part B (Beats 6..9): 4-Chip Workload Advisor with concrete physical strengths + URL-Free Closing ----
        advisor = workload_advisor_matrix()
        strength_map = {
            "web_logic": "Low latency, branches",
            "physics_pde": "FP64 + flexible math",
            "llm_train": "Dense BF16/FP8 pods",
            "molecule_sim": "Exponential states",
        }
        adv_cols = [self.accent(), ManimColor("#4ADE80"), self.highlight(), ManimColor("#C084FC")]
        xs4 = (-4.65, -1.55, 1.55, 4.65)
        adv_cards = VGroup()
        for item, col, sx in zip(advisor, adv_cols, xs4):
            box = RoundedRectangle(
                corner_radius=0.14, width=2.82, height=1.95,
                fill_color=ManimColor("#151F30"), fill_opacity=0.95,
                stroke_color=col, stroke_width=2.2,
            ).move_to([sx, 0.90, 0.0])
            lbl_m = self.make_text(item["label"], color=self.ink()).scale(0.56).move_to([sx, 1.42, 0.0])
            win_m = self.make_text(item["winner"], color=col).scale(0.68).move_to([sx, 0.72, 0.0])
            str_m = self.make_text(strength_map[item["id"]], color=ManimColor("#B8C7DC")).scale(0.44).move_to([sx, 0.16, 0.0])
            adv_cards.add(VGroup(box, lbl_m, win_m, str_m))

        cta_box = RoundedRectangle(
            corner_radius=0.14, width=11.4, height=1.04,
            fill_color=ManimColor("#141E30"), fill_opacity=0.95,
            stroke_color=self.highlight(), stroke_width=2.6,
        ).move_to([0.0, -1.20, 0.0])
        cta_txt = self.make_text("Hands-on Hardware Studio (46 Slides, 43 Labs)", color=self.highlight()).scale(0.84).move_to(cta_box.get_center())
        footer = self.make_text("Hands-on studio and open-source code linked below", color=self.accent()).scale(0.86).move_to([0.0, -2.55, 0.0])

        # Beat 0: Headline + 6 playbook cards
        self.play_for_beat(0, FadeIn(headline), FadeIn(play_cards), total_beats=10, frac=1.00)

        # Beat 1..5: Highlight Steps 1 through 5 sequentially
        self.play_for_beat(1, play_borders[0][0].animate.set_stroke(play_borders[0][1], width=3.8), total_beats=10, frac=1.00)
        self.play_for_beat(
            2,
            play_borders[0][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            play_borders[1][0].animate.set_stroke(play_borders[1][1], width=3.8),
            total_beats=10, frac=1.00,
        )
        self.play_for_beat(
            3,
            play_borders[1][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            play_borders[2][0].animate.set_stroke(play_borders[2][1], width=3.8),
            total_beats=10, frac=1.00,
        )
        self.play_for_beat(
            4,
            play_borders[2][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            play_borders[3][0].animate.set_stroke(play_borders[3][1], width=3.8),
            total_beats=10, frac=1.00,
        )
        self.play_for_beat(
            5,
            play_borders[3][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            play_borders[4][0].animate.set_stroke(play_borders[4][1], width=3.8),
            total_beats=10, frac=1.00,
        )

        # Beat 6: Cleanly swap playbook cards (frac=0.45) -> 4-chip Workload Advisor cards!
        self.play_for_beat(6, FadeOut(play_cards), total_beats=10, frac=0.45)
        self.play_for_beat(6, FadeIn(adv_cards), total_beats=10, frac=1.00)

        # Beat 7: Highlight each chip's best-fit card across the 4-chip comparison chart
        self.play_for_beat(
            7,
            *[Indicate(adv_cards[i], color=adv_cols[i], scale_factor=1.04) for i in range(4)],
            total_beats=10, frac=1.00,
        )

        # Beat 8: Reveal Studio banner + URL-free footer together pointing to description below
        self.play_for_beat(8, FadeIn(cta_box), FadeIn(cta_txt), FadeIn(footer), total_beats=10, frac=1.00)

        # Beat 9: Warm closing hold then fade out
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(adv_cards), FadeOut(cta_box), FadeOut(cta_txt), FadeOut(footer),
        )
