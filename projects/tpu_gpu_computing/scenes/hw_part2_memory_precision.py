"""Part II Manim scenes (s06 through s10): Memory Speed Ladder & Bank Jams,
Roofline Model, On-Chip SRAM Tiling & FlashAttention, Floating-Point Formats,
and Mixed-Precision Iterative Refinement & Kahan/FP32 Accumulation."""

import math
import numpy as np

from scivid.manim_runner import SciVidScene
from hw_solvers import (
    FloatingPointPrecisionModel,
    MemoryRooflineModel,
    _legend_entry,
    _make_plot_axes,
    _math_legend_entry,
    accumulation_error_study,
    evaluate_roofline_curves,
    evaluate_tiling_and_flash,
    exact_online_softmax_attention,
    kernel_roofline_points,
    mixed_precision_iterative_refinement,
    simulate_memory_access,
)


# ---------------------------------------------------------------------------
# Scene 06: Memory Speed Ladder, Coalescing & 32-Bank Shared Memory Jams (11 beats)
# ---------------------------------------------------------------------------

class MemoryLadderBanksScene(SciVidScene):
    scene_id = "s06_memory_ladder_banks"
    default_duration_s = 82.0

    def construct(self):
        from manim import (
            DOWN, FadeIn, FadeOut, Indicate, LEFT, ManimColor,
            MathTex, Rectangle, ReplacementTransform, RIGHT, UP, VGroup, Write,
        )

        headline = self.make_text("Fast on-chip memory beats slow off-chip bandwidth")
        headline.to_edge(UP, buff=0.34)

        # Left panel: Memory speed ladder horizontal log-bandwidth bars (explicit log scale title)
        ladder = MemoryRooflineModel.MEMORY_LADDER
        lad_colors = [ManimColor("#4ADE80"), self.accent(), self.highlight(), self.accent_alt()]
        lad_grp = VGroup()
        lad_hdr = self.make_text("Memory Bandwidth Ladder (log scale)", color=self.ink()).scale(0.56).move_to([-3.45, 2.08, 0.0])
        for idx, (row, col) in enumerate(zip(ladder, lad_colors)):
            yy = 1.38 - idx * 0.72
            name_m = self.make_text(row["name"], color=self.ink()).scale(0.52).move_to([-5.68, yy, 0.0])
            frac_w = math.log10(row["bw_tbps"] + 1.0) / math.log10(201.0)
            bar = Rectangle(width=max(0.26, frac_w * 2.68), height=0.38, fill_color=col, fill_opacity=0.88, stroke_width=0.0)
            bar.align_to([-4.66, yy, 0.0], LEFT).set_y(yy)
            val_m = MathTex(rf"{row['bw_tbps']:.1f}\;\text{{TB/s}}", font_size=21, color=col).next_to(bar, RIGHT, buff=0.12)
            lad_grp.add(VGroup(name_m, bar, val_m))

        # Coalescing comparison badge under the ladder (s=1 vs s=32)
        m_good = simulate_memory_access(step_size=1)
        m_bad = simulate_memory_access(step_size=32)
        m_pad = simulate_memory_access(step_size=33)
        coal_txt = MathTex(
            rf"s=1:\; N_{{\mathrm{{trans}}}}={m_good['n_trans']}\;(100\%) \quad\text{{vs.}}\quad s=32:\; N_{{\mathrm{{trans}}}}={m_bad['n_trans']}\;(3.1\%)",
            font_size=21, color=self.highlight(),
        ).move_to([-3.45, -1.52, 0.0])

        # Right framed 4-spine plot: 32-bank shared memory hit counts with generous [-1.8, 32.8] x-padding
        ax_r, frame_r, fr_r = _make_plot_axes(
            self, center=(3.45, 0.40, 0.0), x_len=5.15, y_len=3.55,
            x_range=(-1.8, 32.8, 8.0), y_range=(0.0, 35.0, 8.0),
            x_ticks=[(0, "0"), (8, "8"), (16, "16"), (24, "24"), (31, "31")],
            y_ticks=[(0, "0"), (8, "8"), (16, "16"), (24, "24"), (32, "32")],
        )
        xr_lab = MathTex(r"\text{Shared Memory Bank } b_t \in [0, 31]", font_size=23, color=self.ink()).next_to(fr_r, DOWN, buff=0.12).set_x(frame_r.get_center()[0])
        yr_lab = MathTex(r"\text{Threads Hitting Bank}", font_size=24, color=self.ink()).next_to(frame_r, UP, buff=0.10)

        def build_bank_bars(counts, col, fill_op=0.90):
            grp = VGroup()
            for b_idx, cnt in enumerate(counts):
                if cnt <= 0:
                    continue
                p0 = ax_r.c2p(float(b_idx), 0.0)
                p1 = ax_r.c2p(float(b_idx), float(min(34, cnt)))
                bh = max(0.07, p1[1] - p0[1])
                bar = Rectangle(width=0.11, height=bh, fill_color=col, fill_opacity=fill_op, stroke_width=0.0)
                bar.move_to([p0[0], p0[1] + 0.5 * bh, 0.0])
                grp.add(bar)
            return grp

        bars_ghost = build_bank_bars(np.ones(32, dtype=int), ManimColor("#4ADE80"), fill_op=0.28)
        bars_jam = build_bank_bars(m_bad["bank_counts"], self.accent_alt(), fill_op=0.92)
        bars_pad = build_bank_bars(m_pad["bank_counts"], ManimColor("#4ADE80"), fill_op=0.90)
        jam_tag = MathTex(r"s = 32:\; 32\text{-way Bank 0 Jam}", font_size=23, color=self.accent_alt()).move_to(ax_r.c2p(17.5, 27.5))
        pad_tag = MathTex(r"s = 33\;(+1\text{ pad}):\; 1\text{-way Conflict Free}", font_size=22, color=ManimColor("#4ADE80")).move_to(ax_r.c2p(16.0, 27.5))

        # Bottom equation: coalescing -> smooth ReplacementTransform on Beat 7 to bank formula
        eq_coal = VGroup(
            MathTex(r"\eta_{\mathrm{coal}}", font_size=34, color=self.accent()),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex(r"\frac{1}{N_{\mathrm{trans}}}", font_size=35, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.24)

        eq_bank = VGroup(
            MathTex(r"b_t", font_size=34, color=self.highlight()),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex(r"(\mathrm{offset} + t \cdot s) \bmod 32", font_size=34, color=ManimColor("#4ADE80")),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.24)

        # Beat 0 & 1: Headline + Memory speed ladder bars
        self.play_for_beat(0, FadeIn(headline), FadeIn(lad_hdr), FadeIn(lad_grp), total_beats=11, frac=1.00)
        self.play_for_beat(1, Indicate(lad_grp[1], color=self.accent()), Indicate(lad_grp[3], color=self.accent_alt()), total_beats=11, frac=1.00)

        # Beat 2 & 3: Write coalescing efficiency equation eta_coal = 1 / N_trans
        self.play_for_beat(2, Write(eq_coal), total_beats=11, frac=1.00)
        self.play_for_beat(3, Indicate(eq_coal[2], color=self.highlight()), total_beats=11, frac=1.00)

        # Beat 4 & 5: Show s=1 (1 trip) vs s=32 (32 trips) coalescing comparison
        self.play_for_beat(4, FadeIn(coal_txt), total_beats=11, frac=1.00)
        self.play_for_beat(5, Indicate(coal_txt, color=self.accent_alt()), total_beats=11, frac=1.00)

        # Beat 6: Reveal right 32-bank shared-memory axes with numeric ticks
        self.play_for_beat(6, FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), total_beats=11, frac=1.00)

        # Beat 7: Smoothly transform eq_coal -> b_t bank equation
        self.play_for_beat(7, ReplacementTransform(eq_coal, eq_bank), total_beats=11, frac=1.00)

        # Beat 8: Show towering red 32-way bank jam at Bank 0 (with subtle y=1 conflict-free ghost bars)
        self.play_for_beat(8, FadeIn(bars_ghost), FadeIn(bars_jam), FadeIn(jam_tag), total_beats=11, frac=1.00)

        # Beat 9: Cleanly replace jammed spike (frac=0.35) with padded flat green bars (frac=1.00)
        self.play_for_beat(9, FadeOut(bars_jam), FadeOut(bars_ghost), FadeOut(jam_tag), total_beats=11, frac=0.35)
        self.play_for_beat(9, FadeIn(bars_pad), FadeIn(pad_tag), total_beats=11, frac=1.00)

        # Beat 10: Smooth fade out into Scene 07 (Roofline Model)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(lad_hdr), FadeOut(lad_grp), FadeOut(coal_txt),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab),
            FadeOut(bars_pad), FadeOut(pad_tag), FadeOut(eq_bank),
        )


# ---------------------------------------------------------------------------
# Scene 07: The Roofline Performance Model & Arithmetic Intensity (12 beats)
# ---------------------------------------------------------------------------

class RooflineModelScene(SciVidScene):
    scene_id = "s07_roofline_arithmetic_intensity"
    default_duration_s = 86.0

    def construct(self):
        from manim import (
            Arrow, Create, DashedLine, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, Line, ManimColor, MathTex, ReplacementTransform,
            RIGHT, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Arithmetic intensity splits memory-bound from compute-bound work")
        if headline.width > 12.5:
            headline.scale_to_fit_width(12.5)
        headline.to_edge(UP, buff=0.34)

        rf = evaluate_roofline_curves(precision="bf16")
        log_i = np.log10(rf["intensities"])
        devs = rf["devices"]

        # Lowered y_min=-1.55 guarantees Server CPU never clips flat against bottom spine;
        # raised y_max=3.98 gives generous clearance above B200 for GEMM and I* labels.
        ax, frame, fr = _make_plot_axes(
            self, center=(-1.35, 0.42, 0.0), x_len=7.10, y_len=3.95,
            x_range=(-1.10, 3.65, 1.0), y_range=(-1.55, 3.98, 1.0),
            x_ticks=[(-1, "10^{-1}"), (0, "10^{0}"), (1, "10^{1}"), (2, "10^{2}"), (3, "10^{3}")],
            y_ticks=[(-1, "10^{-1}"), (0, "10^{0}"), (1, "10^{1}"), (2, "10^{2}"), (3, "10^{3}")],
        )
        x_lab = MathTex(r"\text{Arithmetic Intensity } I\;\text{[FLOP / Byte]}", font_size=24, color=self.ink()).next_to(fr, DOWN, buff=0.10).set_x(frame.get_center()[0])
        y_lab = MathTex(r"\text{Performance } P(I)\;\text{[TFLOP/s, BF16]}", font_size=24, color=self.ink()).next_to(frame, UP, buff=0.10)

        def roof_curve(dev_key, col, sw=3.8):
            ys = np.clip(np.log10(np.maximum(1e-3, devs[dev_key]["attained_tflops"])), -1.50, 3.92)
            pts = [ax.c2p(float(x), float(y)) for x, y in zip(log_i, ys)]
            return VMobject(color=col, stroke_width=sw).set_points_as_corners(pts)

        c_cpu = roof_curve("server_cpu", ManimColor("#8FA4C2"), 3.2)
        c_tpu = roof_curve("tpu_v5p", self.highlight(), 3.6)
        c_h100 = roof_curve("h100", self.accent(), 4.2)
        c_b200 = roof_curve("b200", ManimColor("#4ADE80"), 3.8)

        # H100 balance ridge vertical dashed line; I* shifted left/up well clear of green B200 slope
        ridge_x = math.log10(devs["h100"]["ridge_i"])
        ridge_line = DashedLine(ax.c2p(ridge_x, -1.55), ax.c2p(ridge_x, 3.98), color=self.highlight(), stroke_width=2.0)
        ridge_lbl = MathTex(rf"I^* \approx {devs['h100']['ridge_i']:.0f}", font_size=23, color=self.highlight()).move_to(ax.c2p(ridge_x - 0.85, 3.64))
        reg_mem = MathTex(r"\text{Memory-Bound}", font_size=22, color=self.accent_alt()).move_to(ax.c2p(0.05, 2.85))
        reg_cmp = MathTex(r"\text{Compute-Bound}", font_size=21, color=ManimColor("#4ADE80")).move_to(ax.c2p(3.08, 2.15))

        # Real kernel markers: SpMV/AXPY/Decode on H100 ramp; GEMM on matching green B200 flat compute roof
        kpts_h100 = kernel_roofline_points(batch_size=1024, hidden_dim=4096, seq_len=2048, precision="bf16", hw_key="h100")
        kpt_gemm_b200 = kernel_roofline_points(batch_size=1024, hidden_dim=4096, seq_len=2048, precision="bf16", hw_key="b200")[3]
        kpts = kpts_h100[:3] + [kpt_gemm_b200]

        # Staggered label targets strictly in open dark canvas (>= 42 px clear of EVERY roofline, ridge & spine!)
        label_coords = [
            (0.38, -1.16),   # SpMV (strictly below Server CPU in open lower-right triangle)
            (1.08, -0.58),   # AXPY (staggered right/up strictly below Server CPU)
            (1.82, 0.08),    # Decode (staggered right/up strictly below Server CPU, left of ridge)
            (2.834, 3.72),   # GEMM (cleanly above matching green B200 roof, >= 22 px clear of B200 & H100)
        ]
        k_dots = VGroup()
        k_labels = VGroup()
        for idx, (pt, (tx_c, ty_c)) in enumerate(zip(kpts, label_coords)):
            lx = float(np.clip(math.log10(max(0.1, pt["intensity"])), -1.02, 3.55))
            ly = float(np.clip(math.log10(max(1e-3, pt["tflops"])), -1.48, 3.90))
            col = self.accent_alt() if pt["bound"] == "Memory" else ManimColor("#4ADE80")
            dot = Dot(ax.c2p(lx, ly), radius=0.085, color=col)
            lbl = MathTex(rf"\text{{{pt['label']}}}", font_size=19, color=col).move_to(ax.c2p(tx_c, ty_c))
            if idx < 3:
                # Non-crossing diagonal leader lines from dots to open lower-right labels
                p_start = dot.get_center()
                p_end = lbl.get_left() + LEFT * 0.06
                stem = Line(p_start, p_end, color=col, stroke_width=1.5, stroke_opacity=0.72)
                k_labels.add(VGroup(stem, lbl))
            else:
                k_labels.add(lbl)
            k_dots.add(dot)

        # Batch-size rightward arrow cleanly between Server CPU (1.26) and Compute-Bound (2.15)
        batch_arr = Arrow(ax.c2p(1.25, 1.78), ax.c2p(2.60, 1.78), color=self.highlight(), stroke_width=3.2, buff=0.05)
        batch_lbl = MathTex(r"\text{Larger Batch } M", font_size=21, color=self.highlight()).next_to(batch_arr, DOWN, buff=0.07)

        # Right clean legend with unified TFLOP/s units
        leg = VGroup(
            _legend_entry(self, "B200 (2250 TFLOP/s)", ManimColor("#4ADE80"), 0.45),
            _legend_entry(self, "H100 (989 TFLOP/s)", self.accent(), 0.45),
            _legend_entry(self, "TPU v5p (459 TFLOP/s)", self.highlight(), 0.45),
            _legend_entry(self, "Server CPU (18 TFLOP/s)", ManimColor("#8FA4C2"), 0.45),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([4.72, 0.78, 0.0])

        # Bottom equation: P(I) -> smooth ReplacementTransform on Beat 10 to I_GEMM
        eq_roof = VGroup(
            MathTex("P(I)", font_size=33, color=self.accent()),
            MathTex("=", font_size=33, color=self.ink()),
            MathTex(r"\min\!\left(P_{\mathrm{peak}},\, I \cdot B_{\mathrm{HBM}}\right), \quad I^* = \frac{P_{\mathrm{peak}}}{B_{\mathrm{HBM}}}", font_size=31, color=self.highlight()),
        ).arrange(RIGHT, buff=0.20).to_edge(DOWN, buff=0.22)

        eq_gemm = VGroup(
            MathTex(r"I_{\mathrm{GEMM}}", font_size=33, color=ManimColor("#4ADE80")),
            MathTex("=", font_size=33, color=self.ink()),
            MathTex(r"\frac{2MNK}{b(MK + KN + MN)}", font_size=33, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.22)

        # Beat 0 & 1: Headline + framed log-log axes with numeric ticks
        self.play_for_beat(0, FadeIn(headline), total_beats=12, frac=1.00)
        self.play_for_beat(1, FadeIn(fr), FadeIn(x_lab), FadeIn(y_lab), total_beats=12, frac=1.00)

        # Beat 2 & 3: Write Roofline equation & draw H100 roof ramp + flat ceiling
        self.play_for_beat(2, Write(eq_roof), total_beats=12, frac=1.00)
        self.play_for_beat(3, Create(c_h100), FadeIn(leg[1]), total_beats=12, frac=1.00)

        # Beat 4 & 5: Ridge point I* vertical line + Memory-Bound vs Compute-Bound regions
        self.play_for_beat(4, Create(ridge_line), FadeIn(ridge_lbl), total_beats=12, frac=1.00)
        self.play_for_beat(5, FadeIn(reg_mem), FadeIn(reg_cmp), total_beats=12, frac=1.00)

        # Beat 6 & 7: Overlay Server CPU, TPU v5p, and B200 ceilings
        self.play_for_beat(6, Create(c_cpu), FadeIn(leg[3]), Create(c_tpu), FadeIn(leg[2]), Create(c_b200), FadeIn(leg[0]), total_beats=12, frac=1.00)
        self.play_for_beat(7, Indicate(ridge_lbl, color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 8 & 9: Plot real kernels (SpMV, AXPY, Decode on H100; GEMM on matching green B200 roof)
        self.play_for_beat(8, FadeIn(k_dots[0]), FadeIn(k_labels[0]), FadeIn(k_dots[1]), FadeIn(k_labels[1]), total_beats=12, frac=1.00)
        self.play_for_beat(9, FadeIn(k_dots[2]), FadeIn(k_labels[2]), FadeIn(k_dots[3]), FadeIn(k_labels[3]), total_beats=12, frac=1.00)

        # Beat 10: Smooth ReplacementTransform -> I_GEMM + batch arrow
        self.play_for_beat(10, ReplacementTransform(eq_roof, eq_gemm), FadeIn(batch_arr), FadeIn(batch_lbl), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Scene 08 (SRAM Tiling & FlashAttention)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr), FadeOut(x_lab), FadeOut(y_lab),
            FadeOut(c_cpu), FadeOut(c_tpu), FadeOut(c_h100), FadeOut(c_b200),
            FadeOut(ridge_line), FadeOut(ridge_lbl), FadeOut(reg_mem), FadeOut(reg_cmp),
            FadeOut(k_dots), FadeOut(k_labels), FadeOut(batch_arr), FadeOut(batch_lbl),
            FadeOut(leg), FadeOut(eq_gemm),
        )


# ---------------------------------------------------------------------------
# Scene 08: On-Chip SRAM Tiling & IO-Aware FlashAttention (11 beats)
# ---------------------------------------------------------------------------

class SramTilingFlashAttentionScene(SciVidScene):
    scene_id = "s08_sram_tiling_flash_attention"
    default_duration_s = 82.0

    def construct(self):
        from manim import (
            Create, DoubleArrow, DOWN, FadeIn, FadeOut, Indicate, LEFT, ManimColor,
            MathTex, Rectangle, ReplacementTransform, RIGHT, Square, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Tiling in fast SRAM slashes off-chip memory traffic")
        headline.to_edge(UP, buff=0.34)

        # Verify exact online-softmax attention parity numerically
        flash_check = exact_online_softmax_attention(seq_len=64, head_dim=16, block_r=16, block_c=16)
        fl = evaluate_tiling_and_flash()

        # Left side: Complete Q, K^T, and V tile schematic over on-chip SRAM block
        mat_a = Square(side_length=1.55, stroke_color=self.ink(), stroke_width=1.8, fill_color=ManimColor("#141E2F"), fill_opacity=0.92).move_to([-5.45, 0.72, 0.0])
        mat_b = Square(side_length=1.55, stroke_color=self.ink(), stroke_width=1.8, fill_color=ManimColor("#141E2F"), fill_opacity=0.92).move_to([-3.45, 0.72, 0.0])
        mat_v = Square(side_length=1.55, stroke_color=self.ink(), stroke_width=1.8, fill_color=ManimColor("#141E2F"), fill_opacity=0.92).move_to([-1.45, 0.72, 0.0])
        tile_a = Square(side_length=0.48, fill_color=self.accent(), fill_opacity=0.82, stroke_color=self.highlight(), stroke_width=2.0).move_to([-5.45, 0.96, 0.0])
        tile_b = Square(side_length=0.48, fill_color=ManimColor("#4ADE80"), fill_opacity=0.82, stroke_color=self.highlight(), stroke_width=2.0).move_to([-3.68, 0.72, 0.0])
        tile_v = Square(side_length=0.48, fill_color=ManimColor("#C084FC"), fill_opacity=0.82, stroke_color=self.highlight(), stroke_width=2.0).move_to([-1.45, 0.96, 0.0])
        lbl_a = MathTex(r"Q\text{ / }A", font_size=23, color=self.accent()).next_to(mat_a, UP, buff=0.12)
        lbl_b = MathTex(r"K^T\text{ / }B", font_size=23, color=ManimColor("#4ADE80")).next_to(mat_b, UP, buff=0.12)
        lbl_v = MathTex(r"V\;\text{Tile}", font_size=23, color=ManimColor("#C084FC")).next_to(mat_v, UP, buff=0.12)

        sram_box = Rectangle(width=5.55, height=1.16, fill_color=ManimColor("#172838"), fill_opacity=0.95, stroke_color=self.highlight(), stroke_width=2.0).move_to([-3.45, -1.04, 0.0])
        sram_txt = MathTex(
            r"\text{SRAM: } Q, K^T, V \text{ tiles},\;\; m,\ell \text{ exact (err } < 10^{-13}\text{)}",
            font_size=20, color=self.highlight(),
        ).move_to(sram_box.get_center())
        assert flash_check["max_abs_err"] < 1e-12

        # Right framed 4-spine log-log plot: Standard O(N^2) vs FlashAttention HBM traffic with numeric ticks
        log_n = np.log2(fl["seq_lens"])
        log_std = np.log10(fl["standard_hbm_mb"])
        log_fl = np.log10(fl["flash_hbm_mb"])

        ax_r, frame_r, fr_r = _make_plot_axes(
            self, center=(3.48, 0.40, 0.0), x_len=5.15, y_len=3.55,
            x_range=(8.8, 14.3, 1.0), y_range=(0.0, 3.8, 1.0),
            x_ticks=[(9, "9"), (10, "10"), (11, "11"), (12, "12"), (13, "13"), (14, "14")],
            y_ticks=[(0, "10^{0}"), (1, "10^{1}"), (2, "10^{2}"), (3, "10^{3}")],
        )
        xr_lab = MathTex(r"\log_2 N \;\; (N = 512\text{ to }16384)", font_size=23, color=self.ink()).next_to(fr_r, DOWN, buff=0.12).set_x(frame_r.get_center()[0])
        yr_lab = MathTex(r"\text{HBM Traffic [MB]}", font_size=24, color=self.ink()).next_to(frame_r, UP, buff=0.10)

        c_std = VMobject(color=self.accent_alt(), stroke_width=4.2).set_points_as_corners(
            [ax_r.c2p(float(x), float(np.clip(y, 0.08, 3.72))) for x, y in zip(log_n, log_std)])
        c_fl = VMobject(color=ManimColor("#4ADE80"), stroke_width=4.2).set_points_as_corners(
            [ax_r.c2p(float(x), float(np.clip(y, 0.08, 3.72))) for x, y in zip(log_n, log_fl)])

        leg_r = VGroup(
            _legend_entry(self, "Standard Attention", self.accent_alt(), 0.50),
            _legend_entry(self, "FlashAttention (Tiled)", ManimColor("#4ADE80"), 0.50),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.10).move_to(ax_r.c2p(10.85, 3.22))

        gap_arr = DoubleArrow(
            ax_r.c2p(13.85, float(log_fl[-1]) + 0.08),
            ax_r.c2p(13.85, float(log_std[-1]) - 0.08),
            buff=0.04, color=self.highlight(), stroke_width=2.6, tip_length=0.14,
        )
        red_x = float(fl["hbm_reduction"][-1])
        gap_lbl = MathTex(rf"{red_x:.0f}\times\;\text{{less}}", font_size=20, color=self.highlight()).next_to(gap_arr, LEFT, buff=0.10)

        # Bottom equations: I_tile -> smooth ReplacementTransform on Beat 6 to HBM_flash
        eq_tile = VGroup(
            MathTex(r"I_{\mathrm{tile}}", font_size=35, color=self.accent()),
            MathTex(r"\approx", font_size=35, color=self.ink()),
            MathTex(r"\frac{T}{b}", font_size=36, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.24)

        eq_flash = VGroup(
            MathTex(r"\mathrm{HBM}_{\mathrm{flash}}", font_size=34, color=ManimColor("#4ADE80")),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex(r"\Theta\!\left(\frac{N^2 d^2}{M_{\mathrm{SRAM}}}\right)", font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.22)

        # Beat 0 & 1: Headline + matrix containers + glowing SRAM tiles
        self.play_for_beat(0, FadeIn(headline), FadeIn(mat_a), FadeIn(mat_b), FadeIn(lbl_a), FadeIn(lbl_b), total_beats=11, frac=1.00)
        self.play_for_beat(1, FadeIn(tile_a), FadeIn(tile_b), total_beats=11, frac=1.00)

        # Beat 2 & 3: Write I_tile = T / b + glide tiles across blocks
        self.play_for_beat(2, Write(eq_tile), total_beats=11, frac=1.00)
        self.play_for_beat(3, tile_a.animate.shift(RIGHT * 0.42), tile_b.animate.shift(DOWN * 0.42), total_beats=11, frac=1.00)

        # Beat 4 & 5: Reveal right HBM traffic plot with numeric ticks + quadratic standard attention curve
        self.play_for_beat(4, FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), total_beats=11, frac=1.00)
        self.play_for_beat(5, Create(c_std), FadeIn(leg_r[0]), total_beats=11, frac=1.00)

        # Beat 6: Smoothly transform eq_tile -> HBM_flash + reveal V tile & SRAM box
        self.play_for_beat(
            6, ReplacementTransform(eq_tile, eq_flash),
            FadeIn(mat_v), FadeIn(tile_v), FadeIn(lbl_v), FadeIn(sram_box),
            total_beats=11, frac=1.00,
        )

        # Beat 7: Online softmax stats + draw FlashAttention curve BEFORE ~75% hero capture!
        self.play_for_beat(7, FadeIn(sram_txt), Create(c_fl), FadeIn(leg_r[1]), total_beats=11, frac=1.00)

        # Beat 8: Glide K^T and V tiles through SRAM + highlight exact online-softmax parity
        self.play_for_beat(
            8, tile_b.animate.shift(RIGHT * 0.44), tile_v.animate.shift(DOWN * 0.44),
            Indicate(sram_txt, color=self.highlight()),
            total_beats=11, frac=1.00,
        )

        # Beat 9: Highlight green FlashAttention curve + HBM traffic reduction gap
        self.play_for_beat(
            9, Create(gap_arr), FadeIn(gap_lbl),
            Indicate(c_fl, color=ManimColor("#4ADE80"), scale_factor=1.0),
            total_beats=11, frac=1.00,
        )

        # Beat 10: Smooth fade out into Scene 09 (Floating-Point Formats)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(mat_a), FadeOut(mat_b), FadeOut(mat_v),
            FadeOut(tile_a), FadeOut(tile_b), FadeOut(tile_v),
            FadeOut(lbl_a), FadeOut(lbl_b), FadeOut(lbl_v), FadeOut(sram_box), FadeOut(sram_txt),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab),
            FadeOut(c_std), FadeOut(c_fl), FadeOut(leg_r), FadeOut(gap_arr), FadeOut(gap_lbl), FadeOut(eq_flash),
        )


# ---------------------------------------------------------------------------
# Scene 09: Floating-Point Formats (FP64, FP32, BF16, FP16, FP8) (11 beats)
# ---------------------------------------------------------------------------

class FloatingPointPrecisionScene(SciVidScene):
    scene_id = "s09_floating_point_precision"
    default_duration_s = 82.0

    def construct(self):
        from manim import (
            Dot, DOWN, FadeIn, FadeOut, Indicate, LEFT, ManimColor,
            MathTex, Rectangle, ReplacementTransform, RIGHT, UP, VGroup, Write,
        )

        headline = self.make_text("Fewer bits boost speed while trading range")
        headline.to_edge(UP, buff=0.34)

        # Left side: Bit-field layout bars for all 6 formats (shifted left for generous y-tick gap)
        fmt_order = [
            ("FP64", "FP64"),
            ("FP32", "FP32"),
            ("BF16", "BF16"),
            ("FP16", "FP16"),
            ("FP8_E4M3", "FP8 E4M3"),
            ("FP8_E5M2", "FP8 E5M2"),
        ]
        bars_grp = VGroup()
        bar_w = 3.18
        for idx, (key, lbl) in enumerate(fmt_order):
            spec = FloatingPointPrecisionModel.FORMATS[key]
            yy = 1.72 - idx * 0.62
            name_m = self.make_text(lbl, color=self.ink()).scale(0.48).move_to([-5.78, yy, 0.0])
            tot = float(spec["bits"])
            w_s = max(0.16, (1.0 / tot) * bar_w)
            w_e = max(0.30, (spec["exp"] / tot) * bar_w)
            w_m = max(0.30, bar_w - w_s - w_e)
            x_start = -4.68
            r_s = Rectangle(width=w_s, height=0.35, fill_color=self.accent(), fill_opacity=0.90, stroke_width=0.6, stroke_color=self.ink()).align_to([x_start, yy, 0.0], LEFT).set_y(yy)
            r_e = Rectangle(width=w_e, height=0.35, fill_color=self.highlight(), fill_opacity=0.90, stroke_width=0.6, stroke_color=self.ink()).next_to(r_s, RIGHT, buff=0.02)
            r_m = Rectangle(width=w_m, height=0.35, fill_color=ManimColor("#4ADE80"), fill_opacity=0.88, stroke_width=0.6, stroke_color=self.ink()).next_to(r_e, RIGHT, buff=0.02)
            tag = MathTex(rf"1/{spec['exp']}/{spec['mant']}", font_size=20, color=self.ink()).next_to(r_m, RIGHT, buff=0.10)
            bars_grp.add(VGroup(name_m, r_s, r_e, r_m, tag))

        bit_leg = VGroup(
            _legend_entry(self, "Sign", self.accent(), 0.48),
            _legend_entry(self, "Exponent", self.highlight(), 0.48),
            _legend_entry(self, "Mantissa", ManimColor("#4ADE80"), 0.48),
        ).arrange(RIGHT, buff=0.22).move_to([-3.05, 2.28, 0.0])

        # Right framed 4-spine plot: ALL 6 formats (including FP8_E5M2!) with numeric ticks & >= 16 px label buff
        ax_r, frame_r, fr_r = _make_plot_axes(
            self, center=(3.48, 0.40, 0.0), x_len=5.15, y_len=3.55,
            x_range=(-0.4, 17.6, 4.0), y_range=(0.0, 2.85, 0.5),
            x_ticks=[(0, "0"), (4, "4"), (8, "8"), (12, "12"), (16, "16")],
            y_ticks=[(0.5, "0.5"), (1.0, "1.0"), (1.5, "1.5"), (2.0, "2.0"), (2.5, "2.5")],
        )
        xr_lab = MathTex(r"-\log_{10}\epsilon_{\mathrm{mach}}\;\text{(Decimal Digits)}", font_size=23, color=self.ink()).next_to(fr_r, DOWN, buff=0.12).set_x(frame_r.get_center()[0])
        yr_lab = MathTex(r"\log_{10}\log_{10}(\text{Max Value})\;\text{(Range)}", font_size=22, color=self.ink()).next_to(frame_r, UP, buff=0.10)

        pt_specs = [
            ("FP64", "FP64", ManimColor("#4ADE80"), LEFT, 0.16, np.array([0.0, 0.0, 0.0])),
            ("FP32", "FP32", self.accent(), UP, 0.16, np.array([0.0, 0.0, 0.0])),
            ("BF16", "BF16", self.highlight(), UP, 0.16, np.array([0.0, 0.0, 0.0])),
            ("FP16", "FP16", self.accent_alt(), RIGHT, 0.16, np.array([0.0, 0.0, 0.0])),
            ("FP8_E4M3", "E4M3", ManimColor("#C084FC"), RIGHT, 0.16, np.array([0.0, -0.14, 0.0])),
            ("FP8_E5M2", "E5M2", ManimColor("#F472B6"), UP + RIGHT, 0.14, np.array([0.04, 0.04, 0.0])),
        ]
        fmt_dots = VGroup()
        for key, lbl, col, direction, buff_val, nudge in pt_specs:
            sp = FloatingPointPrecisionModel.FORMATS[key]
            dx = -math.log10(sp["eps"])
            dy = math.log10(math.log10(sp["max_val"]))
            d_m = Dot(ax_r.c2p(dx, dy), radius=0.09, color=col)
            t_m = MathTex(rf"\text{{{lbl}}}", font_size=21, color=col).next_to(d_m, direction, buff=buff_val).shift(nudge)
            fmt_dots.add(VGroup(d_m, t_m))

        # Bottom equation: IEEE value -> smooth ReplacementTransform on Beat 2 to eps_mach = 2^-M
        eq_fp = VGroup(
            MathTex("x", font_size=34, color=self.accent()),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex(r"(-1)^s \cdot 2^{e - \mathrm{bias}} \cdot \left(1 + m \cdot 2^{-M}\right)", font_size=33, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.24)

        eq_eps = VGroup(
            MathTex(r"\epsilon_{\mathrm{mach}}", font_size=36, color=ManimColor("#4ADE80")),
            MathTex("=", font_size=36, color=self.ink()),
            MathTex(r"2^{-M}", font_size=36, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.26)

        # Beat 0 & 1: Headline + IEEE floating-point equation + bit color key
        self.play_for_beat(0, FadeIn(headline), Write(eq_fp), total_beats=11, frac=1.00)
        self.play_for_beat(1, FadeIn(bit_leg), total_beats=11, frac=1.00)

        # Beat 2: Smoothly transform to machine epsilon eps_mach = 2^-M right when Beat 2 defines it
        self.play_for_beat(2, ReplacementTransform(eq_fp, eq_eps), total_beats=11, frac=1.00)

        # Beat 3: Reveal all 6 grouped bit-layout bars (FP64, FP32, BF16, FP16, E4M3, E5M2)
        self.play_for_beat(3, FadeIn(bars_grp), total_beats=11, frac=1.00)

        # Beat 4 & 5: Compare bit savings & indicate BOTH BF16 and FP16 on Beat 5
        self.play_for_beat(4, Indicate(bars_grp[0], color=self.accent()), total_beats=11, frac=1.00)
        self.play_for_beat(5, Indicate(bars_grp[2], color=self.highlight()), Indicate(bars_grp[3], color=self.accent_alt()), total_beats=11, frac=1.00)

        # Beat 6 & 7: Show FP16 narrow exponent vs BF16 wide exponent on right range-vs-digits map
        self.play_for_beat(6, FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), FadeIn(fmt_dots[3]), total_beats=11, frac=1.00)
        self.play_for_beat(7, FadeIn(fmt_dots[2]), FadeIn(fmt_dots[1]), total_beats=11, frac=1.00)

        # Beat 8: Show remaining FP64, FP8 E4M3, AND FP8 E5M2 dots across full map & highlight eps_mach
        self.play_for_beat(
            8, FadeIn(fmt_dots[0]), FadeIn(fmt_dots[4]), FadeIn(fmt_dots[5]),
            Indicate(eq_eps, color=ManimColor("#4ADE80")),
            total_beats=11, frac=1.00,
        )

        # Beat 9: Highlight FP64 scientific precision corner
        self.play_for_beat(9, Indicate(fmt_dots[0], color=ManimColor("#4ADE80")), total_beats=11, frac=1.00)

        # Beat 10: Smooth fade out into Scene 10 (Mixed Precision)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(bit_leg), FadeOut(bars_grp),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab), FadeOut(fmt_dots), FadeOut(eq_eps),
        )


# ---------------------------------------------------------------------------
# Scene 10: Mixed-Precision Accumulation, Kahan Sums & Iterative Refinement (11 beats)
# ---------------------------------------------------------------------------

class MixedPrecisionRefinementScene(SciVidScene):
    scene_id = "s10_mixed_precision_refinement"
    default_duration_s = 82.0

    def construct(self):
        from manim import (
            Create, DashedLine, Dot, DOWN, FadeIn, FadeOut, Indicate, LEFT,
            ManimColor, MathTex, MoveAlongPath, ReplacementTransform, RIGHT, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Fast low-bit multiplies pair with accurate high-bit sums")
        headline.to_edge(UP, buff=0.34)

        acc = accumulation_error_study(n_terms=512, small_val=1e-3)
        ir = mixed_precision_iterative_refinement(n=24, kappa=120.0, max_iter=8)

        # Left framed 4-spine semi-log plot: raised y_max=1.35 gives >= 35 px legend clearance above red BF16 curve!
        ax_l, frame_l, fr_l = _make_plot_axes(
            self, center=(-3.32, 0.40, 0.0), x_len=5.05, y_len=3.55,
            x_range=(0.0, 9.2, 3.0), y_range=(-9.2, 1.35, 3.0),
            x_ticks=[(0, "0"), (3, "3"), (6, "6"), (9, "9")],
            y_ticks=[(-9, "10^{-9}"), (-6, "10^{-6}"), (-3, "10^{-3}"), (0, "10^{0}")],
        )
        xl_lab = MathTex(r"\log_2 K \;\; (\text{Added Terms})", font_size=23, color=self.ink()).next_to(fr_l, DOWN, buff=0.12).set_x(frame_l.get_center()[0])
        yl_lab = MathTex(r"\text{Relative Sum Error}", font_size=24, color=self.ink()).next_to(frame_l, UP, buff=0.10)

        lx_acc = np.log2(acc["steps"])

        def acc_curve(vals, col, sw=3.8):
            ys = np.clip(np.log10(np.maximum(1e-12, vals)), -9.0, 0.20)
            return VMobject(color=col, stroke_width=sw).set_points_as_corners([ax_l.c2p(float(x), float(y)) for x, y in zip(lx_acc, ys)])

        c_bf16 = acc_curve(acc["err_bf16"], self.accent_alt(), 4.2)
        c_mix32 = acc_curve(acc["err_mix_fp32"], self.accent(), 4.0)
        c_kahan = acc_curve(acc["err_kahan_fp32"], ManimColor("#4ADE80"), 4.0)

        leg_l = VGroup(
            _legend_entry(self, "Pure BF16 Sum", self.accent_alt(), 0.44),
            _math_legend_entry(self, r"\text{BF16}\to\text{FP32 Acc}", self.accent(), 19),
            _legend_entry(self, "FP32 Kahan Sum", ManimColor("#4ADE80"), 0.44),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06).move_to(ax_l.c2p(2.25, 0.05))

        # Right framed 4-spine semi-log plot: Mixed-precision iterative refinement convergence with numeric ticks
        ax_r, frame_r, fr_r = _make_plot_axes(
            self, center=(3.52, 0.40, 0.0), x_len=5.05, y_len=3.55,
            x_range=(0.0, 8.2, 2.0), y_range=(-16.2, -0.4, 5.0),
            x_ticks=[(0, "0"), (2, "2"), (4, "4"), (6, "6"), (8, "8")],
            y_ticks=[(-15, "10^{-15}"), (-10, "10^{-10}"), (-5, "10^{-5}"), (-1, "10^{-1}")],
        )
        xr_lab = MathTex(r"\text{Refinement Iteration } k", font_size=23, color=self.ink()).next_to(fr_r, DOWN, buff=0.12).set_x(frame_r.get_center()[0])
        yr_lab = MathTex(r"\|b - A x_k\| / \|b\|", font_size=24, color=self.ink()).next_to(frame_r, UP, buff=0.10)

        fp32_floor_y = float(np.clip(math.log10(max(1e-16, ir["fp32_only_res"])), -15.8, -1.0))
        l_fp32 = DashedLine(ax_r.c2p(0.0, fp32_floor_y), ax_r.c2p(8.2, fp32_floor_y), color=self.highlight(), stroke_width=2.6)
        ir32_pts = [ax_r.c2p(float(k), float(np.clip(math.log10(max(1e-16, v)), -15.9, -0.8))) for k, v in zip(ir["iters"], ir["fp32_ir_res"])]
        ir16_pts = [ax_r.c2p(float(k), float(np.clip(math.log10(max(1e-16, v)), -15.9, -0.8))) for k, v in zip(ir["iters"], ir["fp16_ir_res"])]
        c_ir32 = VMobject(color=ManimColor("#4ADE80"), stroke_width=4.2).set_points_as_corners(ir32_pts)
        c_ir16 = VMobject(color=self.accent(), stroke_width=3.8).set_points_as_corners(ir16_pts)
        ir_dot = Dot(ir16_pts[0], radius=0.09, color=self.accent())

        leg_r = VGroup(
            _legend_entry(self, "FP32 Direct Only", self.highlight(), 0.46),
            _legend_entry(self, "FP16 + FP64 Refine", self.accent(), 0.46),
            _legend_entry(self, "FP32 + FP64 Refine", ManimColor("#4ADE80"), 0.46),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.09).move_to(ax_r.c2p(5.35, -3.15))

        # Bottom equation: mixed-precision accumulate -> smooth ReplacementTransform on Beat 7 to refinement
        eq_acc = VGroup(
            MathTex(r"c_{\mathrm{FP32}}", font_size=34, color=self.accent()),
            MathTex(r"\leftarrow", font_size=34, color=self.ink()),
            MathTex(r"c_{\mathrm{FP32}} + a_{\mathrm{BF16}}\, b_{\mathrm{BF16}}", font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.24)

        eq_ir = MathTex(
            r"r_k = b - A x_k,\qquad A_{\mathrm{low}}\, d_k = r_k,\qquad x_{k+1} = x_k + d_k",
            font_size=30, color=ManimColor("#4ADE80"),
        ).to_edge(DOWN, buff=0.24)

        # Beat 0 & 1: Headline + left summation error frame with numeric ticks
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr_l), FadeIn(xl_lab), FadeIn(yl_lab), total_beats=11, frac=1.00)
        self.play_for_beat(1, Create(c_bf16), FadeIn(leg_l[0]), total_beats=11, frac=1.00)

        # Beat 2 & 3: Highlight BF16 swamping + write FP32 accumulation equation
        self.play_for_beat(2, Indicate(c_bf16, color=self.accent_alt(), scale_factor=1.0), total_beats=11, frac=1.00)
        self.play_for_beat(3, Write(eq_acc), total_beats=11, frac=1.00)

        # Beat 4 & 5: Plot BF16->FP32 accumulator and Kahan compensated summation
        self.play_for_beat(4, Create(c_mix32), FadeIn(leg_l[1]), total_beats=11, frac=1.00)
        self.play_for_beat(5, Create(c_kahan), FadeIn(leg_l[2]), total_beats=11, frac=1.00)

        # Beat 6: Reveal right iterative refinement axes + FP32 stalled floor
        self.play_for_beat(6, FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), Create(l_fp32), FadeIn(leg_r[0]), total_beats=11, frac=1.00)

        # Beat 7: Smooth ReplacementTransform -> iterative refinement equations
        self.play_for_beat(7, ReplacementTransform(eq_acc, eq_ir), total_beats=11, frac=1.00)

        # Beat 8: Plot BOTH FP16 + FP64 and FP32 + FP64 refinement curves before hero capture!
        self.play_for_beat(8, Create(c_ir16), FadeIn(leg_r[1]), Create(c_ir32), FadeIn(leg_r[2]), total_beats=11, frac=1.00)

        # Beat 9: Animate tracking dot gliding down FP16+FP64 curve past FP32 floor to 1e-15 machine precision
        self.play_for_beat(9, FadeIn(ir_dot), total_beats=11, frac=0.20, max_anim_s=None)
        self.play_for_beat(9, MoveAlongPath(ir_dot, c_ir16), total_beats=11, frac=1.00, max_anim_s=3.6)

        # Beat 10: Smooth fade out into Part III (Multi-Chip Interconnects)
        self.fade_out_at_end(
            FadeOut(headline),
            FadeOut(fr_l), FadeOut(xl_lab), FadeOut(yl_lab), FadeOut(c_bf16), FadeOut(c_mix32), FadeOut(c_kahan), FadeOut(leg_l),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab), FadeOut(l_fp32), FadeOut(c_ir16), FadeOut(c_ir32), FadeOut(ir_dot), FadeOut(leg_r),
            FadeOut(eq_ir),
        )
