"""Part II Manim scenes (s06 through s10): DeepONet Branch & Trunk, Chen-Chen Universal
Approximation Theorem, 3D Fourier Neural Operator FFT Layer, Spectral Mode Truncation,
and Full FNO Lifting, Fourier Blocks & Projection Pipeline."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from no_solvers import (
    _add_axis_ticks,
    _apply_opacity_scale,
    _capture_opacity_targets,
    _clamped_curve,
    _fade_3d_overlay,
    _frame_axes,
    _heat_hex,
    _make_cube_wireframe,
    _make_plot_axes,
    _math_legend_entry,
    chen_chen_universal_approx,
    deeponet_branch_trunk_1d,
    fft2d_spectral_filter_3d,
    fno_pipeline_forward_1d,
    spectral_truncation_study,
)


# ---------------------------------------------------------------------------
# Scene 06: DeepONet Branch & Trunk Inner-Product Architecture (12 beats)
# ---------------------------------------------------------------------------

class DeepONetBranchTrunkScene(SciVidScene):
    scene_id = "s06_deeponet_branch_trunk"
    default_duration_s = 86.0

    def construct(self):
        from manim import (
            Create, DashedLine, DashedVMobject, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, ManimColor, MathTex, RIGHT, Transform, UP, VGroup, Write,
        )

        headline = self.make_text("Branch weights blend continuous trunk basis shapes")
        headline.to_edge(UP, buff=0.34)

        d1 = deeponet_branch_trunk_1d(n_sensors=12, basis_width=6, query_y=0.38, preset="sc")
        d2 = deeponet_branch_trunk_1d(n_sensors=12, basis_width=6, query_y=0.72, preset="sc")
        xs = d1["x"]

        # Top-Left panel: Input a(x) with m = 12 fixed sensor dots x_1..x_m + crisp numeric ticks & x label
        ax_b, _, fr_b = _make_plot_axes(
            self, center=(-3.32, 1.72, 0.0), x_len=5.05, y_len=1.74,
            x_range=(0.0, 1.0, 0.25), y_range=(-1.85, 1.85, 1.0),
            include_minor_x_ticks=False)
        ticks_b, xt_b, _ = _add_axis_ticks(
            self, ax_b,
            x_ticks=[(0.0, "0"), (0.5, "0.5"), (1.0, "1")],
            y_ticks=[(-1.0, "-1"), (0.0, "0"), (1.0, "1")],
            x_range=(0.0, 1.0), y_range=(-1.85, 1.85), font_size=17)
        b_hdr = MathTex(r"\text{Branch: } m=12\text{ sensors } a(x_j) \to b_k", font_size=22, color=self.accent()).next_to(fr_b, UP, buff=0.08)
        xb_lab = MathTex(r"x", font_size=21, color=self.ink()).next_to(xt_b, DOWN, buff=0.05)
        c_a = _clamped_curve(ax_b, xs, d1["a_fine"], (0.0, 1.0), (-1.80, 1.80), self.accent(), 3.2)
        sensor_dots = VGroup(*[
            Dot(ax_b.c2p(float(sx), float(sv)), radius=0.06, color=self.accent_alt())
            for sx, sv in zip(d1["s_xs"], d1["s_vals"])
        ])

        # Top-Right panel: Trunk continuous basis modes t_1(y)..t_4(y) at query y + numeric ticks & y label
        ax_t, _, fr_t = _make_plot_axes(
            self, center=(3.42, 1.72, 0.0), x_len=5.05, y_len=1.74,
            x_range=(0.0, 1.0, 0.25), y_range=(-1.25, 1.25, 0.5),
            include_minor_x_ticks=False)
        ticks_t, xt_t, _ = _add_axis_ticks(
            self, ax_t,
            x_ticks=[(0.0, "0"), (0.5, "0.5"), (1.0, "1")],
            y_ticks=[(-1.0, "-1"), (0.0, "0"), (1.0, "1")],
            x_range=(0.0, 1.0), y_range=(-1.25, 1.25), font_size=17)
        t_hdr = MathTex(r"\text{Trunk: continuous basis } t_k(y)", font_size=22, color=self.highlight()).next_to(fr_t, UP, buff=0.08)
        xt_lab = MathTex(r"y", font_size=21, color=self.ink()).next_to(xt_t, DOWN, buff=0.05)
        mode_cols = (ManimColor("#4ADE80"), self.accent(), self.highlight(), self.accent_alt())
        trunk_curves = VGroup(*[
            _clamped_curve(ax_t, xs, d1["trunk_modes"][k], (0.0, 1.0), (-1.20, 1.20), mode_cols[k], 2.5)
            for k in range(4)
        ])
        qline_t1 = DashedLine(ax_t.c2p(0.38, -1.25), ax_t.c2p(0.38, 1.25), color=self.accent_alt(), stroke_width=2.2)
        qline_t2 = DashedLine(ax_t.c2p(0.72, -1.25), ax_t.c2p(0.72, 1.25), color=self.accent_alt(), stroke_width=2.2)
        qdots_t1 = VGroup(*[Dot(ax_t.c2p(0.38, float(d1["trunk_at_y"][k])), radius=0.06, color=mode_cols[k]) for k in range(4)])
        qdots_t2 = VGroup(*[Dot(ax_t.c2p(0.72, float(d2["trunk_at_y"][k])), radius=0.06, color=mode_cols[k]) for k in range(4)])

        # Bottom panel: Dot-product output u(y) = sum b_k t_k(y) + b_0 with numeric ticks & y label
        u_lo, u_hi = -0.18, 0.34
        ax_o, _, fr_o = _make_plot_axes(
            self, center=(0.0, -1.16, 0.0), x_len=10.2, y_len=1.80,
            x_range=(0.0, 1.0, 0.25), y_range=(u_lo, u_hi, 0.1),
            include_minor_x_ticks=False)
        ticks_o, xt_o, _ = _add_axis_ticks(
            self, ax_o,
            x_ticks=[(0.0, "0"), (0.5, "0.5"), (1.0, "1")],
            y_ticks=[(-0.1, "-0.1"), (0.0, "0"), (0.2, "0.2")],
            x_range=(0.0, 1.0), y_range=(u_lo, u_hi), font_size=17)
        o_hdr = MathTex(r"\text{Output } u(y) = \langle \mathbf{b}(a), \mathbf{t}(y)\rangle + b_0", font_size=23, color=ManimColor("#4ADE80")).next_to(fr_o, UP, buff=0.07)
        xo_lab = MathTex(r"y", font_size=21, color=self.ink()).next_to(xt_o, DOWN, buff=0.04)

        c_utrue = DashedVMobject(_clamped_curve(ax_o, xs, d1["u_true"], (0.0, 1.0), (u_lo + 0.01, u_hi - 0.01), self.ink(), 2.8), num_dashes=36)
        c_utrue.set_z_index(10)
        c_upred = _clamped_curve(ax_o, xs, d1["u_pred"], (0.0, 1.0), (u_lo + 0.01, u_hi - 0.01), ManimColor("#4ADE80"), 4.0)
        qline_o1 = DashedLine(ax_o.c2p(0.38, u_lo), ax_o.c2p(0.38, u_hi), color=self.accent_alt(), stroke_width=2.2)
        qline_o2 = DashedLine(ax_o.c2p(0.72, u_lo), ax_o.c2p(0.72, u_hi), color=self.accent_alt(), stroke_width=2.2)
        qdot_o1 = Dot(ax_o.c2p(0.38, d1["pred_at_y"]), radius=0.09, color=self.accent_alt())
        qdot_o2 = Dot(ax_o.c2p(0.72, d2["pred_at_y"]), radius=0.09, color=self.accent_alt())

        # Place legend cleanly in open lower-left whitespace far from both y = 0.38 and y = 0.72 query lines
        leg_o = VGroup(
            _math_legend_entry(self, r"\text{Exact } u(y)", self.ink(), font_size=19, dashed=True),
            _math_legend_entry(self, r"\text{DeepONet}", ManimColor("#4ADE80"), font_size=19),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.07).move_to(ax_o.c2p(0.14, -0.105))

        eq_don = VGroup(
            MathTex(r"\mathcal{G}_\theta(a)(y)", font_size=29, color=ManimColor("#4ADE80")),
            MathTex("=", font_size=29, color=self.ink()),
            MathTex(r"\sum_{k=1}^{p} b_k\bigl(a(x_1),\dots,a(x_m)\bigr)\,t_k(y) + b_0", font_size=29, color=self.highlight()),
        ).arrange(RIGHT, buff=0.20).to_edge(DOWN, buff=0.14)

        # Beat 0 & 1: Headline + branch panel with ticks, x label, input field, and m sensors
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr_b), FadeIn(ticks_b), FadeIn(b_hdr), FadeIn(xb_lab), total_beats=12, frac=1.00)
        self.play_for_beat(1, Create(c_a), FadeIn(sensor_dots), total_beats=12, frac=1.00)

        # Beat 2 & 3: Highlight branch sensors + reveal trunk panel with ticks and y label
        self.play_for_beat(2, Indicate(sensor_dots, color=self.highlight()), total_beats=12, frac=1.00)
        self.play_for_beat(3, FadeIn(fr_t), FadeIn(ticks_t), FadeIn(t_hdr), FadeIn(xt_lab), total_beats=12, frac=1.00)

        # Beat 4: Draw trunk basis functions t_k(y) and query marker y
        self.play_for_beat(4, Create(trunk_curves), Create(qline_t1), FadeIn(qdots_t1), total_beats=12, frac=1.00)

        # Beat 5 & 6: Write full DeepONet inner-product equation + highlight pairing
        self.play_for_beat(5, Write(eq_don), total_beats=12, frac=1.00)
        self.play_for_beat(6, Indicate(eq_don[2], color=self.accent()), total_beats=12, frac=1.00)

        # Beat 7: Reveal bottom output plot comparing exact vs DeepONet inner product
        self.play_for_beat(
            7, FadeIn(fr_o), FadeIn(ticks_o), FadeIn(o_hdr), FadeIn(xo_lab),
            Create(c_utrue), Create(c_upred), FadeIn(leg_o), FadeIn(qline_o1), FadeIn(qdot_o1),
            total_beats=12, frac=1.00)

        # Beat 8 & 9: Sweep query coordinate y smoothly from 0.38 -> 0.72 across trunk & output
        self.play_for_beat(8, Transform(qline_t1, qline_t2), Transform(qdots_t1, qdots_t2), Transform(qline_o1, qline_o2), Transform(qdot_o1, qdot_o2), total_beats=12, frac=1.00)
        self.play_for_beat(9, Indicate(c_upred, color=self.highlight(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 10: Highlight equation setting up Chen-Chen universal approximation theorem
        self.play_for_beat(10, Indicate(eq_don[0], color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Scene 07
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_b), FadeOut(ticks_b), FadeOut(b_hdr), FadeOut(xb_lab), FadeOut(c_a), FadeOut(sensor_dots),
            FadeOut(fr_t), FadeOut(ticks_t), FadeOut(t_hdr), FadeOut(xt_lab), FadeOut(trunk_curves), FadeOut(qline_t1), FadeOut(qdots_t1),
            FadeOut(fr_o), FadeOut(ticks_o), FadeOut(o_hdr), FadeOut(xo_lab), FadeOut(c_utrue), FadeOut(c_upred), FadeOut(leg_o),
            FadeOut(qline_o1), FadeOut(qdot_o1), FadeOut(eq_don))


# ---------------------------------------------------------------------------
# Scene 07: Chen-Chen Universal Approximation Theorem (11 beats)
# ---------------------------------------------------------------------------

class ChenChenTheoremScene(SciVidScene):
    scene_id = "s07_chen_chen_theorem"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Axes, Create, DashedLine, DashedVMobject, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, ManimColor, MathTex, RIGHT, Transform, UP, VGroup, Write,
        )

        headline = self.make_text("Wider branch and trunk bases shrink worst error")
        headline.to_edge(UP, buff=0.34)

        cc = chen_chen_universal_approx(max_p=20, n_grid=128)
        xs = cc["x"]
        u_true = cc["sample_true"]
        y_lo, y_hi = -0.08, 0.74

        # Left panel: Nonlinear forced pendulum solution reconstructed at p = 2 -> 6 -> 12
        ax_l, _, fr_l = _make_plot_axes(
            self, center=(-3.32, 0.28, 0.0), x_len=5.20, y_len=3.55,
            x_range=(0.0, 1.0, 0.25), y_range=(y_lo, y_hi, 0.2),
            include_minor_x_ticks=False)
        ticks_l, xt_l, _ = _add_axis_ticks(
            self, ax_l,
            x_ticks=[(0.0, "0"), (0.5, "0.5"), (1.0, "1")],
            y_ticks=[(0.0, "0"), (0.2, "0.2"), (0.4, "0.4"), (0.6, "0.6")],
            x_range=(0.0, 1.0), y_range=(y_lo, y_hi), font_size=18)
        xl_lab = MathTex(r"y \in D = [0, 1]", font_size=24, color=self.ink()).next_to(xt_l, DOWN, buff=0.07)
        yl_lab = MathTex(r"\text{Nonlinear pendulum } \mathcal{G}^{\dagger}(a)", font_size=24, color=self.ink()).next_to(fr_l, UP, buff=0.12)

        c_true = DashedVMobject(_clamped_curve(ax_l, xs, u_true, (0.0, 1.0), (y_lo + 0.02, y_hi - 0.02), self.ink(), 2.8), num_dashes=32)
        c_true.set_z_index(10)
        c_p2 = _clamped_curve(ax_l, xs, cc["sample_recons"][2], (0.0, 1.0), (y_lo + 0.02, y_hi - 0.02), self.accent_alt(), 3.6)
        c_p6 = _clamped_curve(ax_l, xs, cc["sample_recons"][6], (0.0, 1.0), (y_lo + 0.02, y_hi - 0.02), self.highlight(), 3.8)
        c_p12 = _clamped_curve(ax_l, xs, cc["sample_recons"][12], (0.0, 1.0), (y_lo + 0.02, y_hi - 0.02), ManimColor("#4ADE80"), 4.0)

        leg_l = VGroup(
            _math_legend_entry(self, r"\text{Exact}", self.ink(), font_size=19, dashed=True),
            _math_legend_entry(self, r"\text{Basis sum}", ManimColor("#4ADE80"), font_size=19),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08).move_to(ax_l.c2p(0.24, 0.61))

        p_tag_2 = MathTex(r"p = 2\;\text{(underfit)}", font_size=22, color=self.accent_alt()).move_to(ax_l.c2p(0.75, 0.65))
        p_tag_6 = MathTex(r"p = 6\;\text{(tracking)}", font_size=22, color=self.highlight()).move_to(ax_l.c2p(0.75, 0.65))
        p_tag_12 = MathTex(r"p = 12\;\text{(locked)}", font_size=22, color=ManimColor("#4ADE80")).move_to(ax_l.c2p(0.75, 0.65))

        # Right panel: Semi-log worst-case sup error over K and mean error vs basis width p (~9% top & bottom pad)
        ax_r = Axes(
            x_range=[0.4, 21.0, 4.0], y_range=[-5.55, 0.55, 1.0],
            x_length=5.20, y_length=3.55,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False},
        ).move_to([3.42, 0.28, 0.0])
        fr_r = _frame_axes(self, ax_r, (0.4, 21.0), (-5.55, 0.55), 2.1)
        ticks_r, xt_r, _ = _add_axis_ticks(
            self, ax_r,
            x_ticks=[(4.0, "4"), (8.0, "8"), (12.0, "12"), (16.0, "16"), (20.0, "20")],
            y_ticks=[(-5.0, "-5"), (-4.0, "-4"), (-3.0, "-3"), (-2.0, "-2"), (-1.0, "-1"), (0.0, "0")],
            x_range=(0.4, 21.0), y_range=(-5.55, 0.55), font_size=17)
        xr_lab = MathTex(r"\text{Latent basis width } p", font_size=24, color=self.ink()).next_to(xt_r, DOWN, buff=0.07)
        yr_lab = MathTex(r"\log_{10}(\text{Uniform error})", font_size=24, color=self.ink()).next_to(fr_r, UP, buff=0.12)

        ps = cc["ps"].astype(float)
        c_sup = _clamped_curve(ax_r, ps, np.log10(cc["sup_errs"]), (0.5, 20.8), (-5.35, 0.35), self.accent_alt(), 4.0)
        c_mean = DashedVMobject(_clamped_curve(ax_r, ps, np.log10(cc["mean_errs"]), (0.5, 20.8), (-5.35, 0.35), ManimColor("#4ADE80"), 3.4), num_dashes=26)
        tol_line = DashedLine(ax_r.c2p(0.4, -2.0), ax_r.c2p(21.0, -2.0), color=self.highlight(), stroke_width=2.0)
        tol_lbl = MathTex(r"\varepsilon = 1\%", font_size=21, color=self.highlight()).move_to(ax_r.c2p(17.5, -1.60))
        dot_p12 = Dot(ax_r.c2p(12.0, float(np.log10(cc["sup_errs"][11]))), radius=0.075, color=ManimColor("#4ADE80"))

        leg_r = VGroup(
            _math_legend_entry(self, r"\sup_{a \in K}\text{ error}", self.accent_alt(), font_size=20),
            _math_legend_entry(self, r"\text{Mean error}", ManimColor("#4ADE80"), font_size=20, dashed=True),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.10).move_to(ax_r.c2p(14.6, -0.45))

        eq_cc = MathTex(
            r"\sup_{a \in K}\sup_{y \in D}\left|\mathcal{G}^{\dagger}(a)(y) - \sum_{k=1}^{p} b_k(a)\,t_k(y)\right| < \varepsilon",
            font_size=30, color=self.ink()).to_edge(DOWN, buff=0.22)

        # Beat 0 & 1: Headline + Chen-Chen universal approximation theorem
        self.play_for_beat(0, FadeIn(headline), Write(eq_cc), total_beats=11, frac=1.00)
        self.play_for_beat(1, Indicate(eq_cc, color=self.accent()), total_beats=11, frac=1.00)

        # Beat 2 & 3: Highlight target epsilon & reveal left frame with numeric ticks
        self.play_for_beat(2, Indicate(eq_cc, color=self.highlight()), total_beats=11, frac=1.00)
        self.play_for_beat(3, FadeIn(fr_l), FadeIn(ticks_l), FadeIn(xl_lab), FadeIn(yl_lab), total_beats=11, frac=1.00)

        # Beat 4: Exact nonlinear forced pendulum response + Exact legend item
        self.play_for_beat(4, Create(c_true), FadeIn(leg_l[0]), total_beats=11, frac=1.00)

        # Beat 5: Tiny basis p = 2 misses curve bends
        self.play_for_beat(5, Create(c_p2), FadeIn(p_tag_2), total_beats=11, frac=1.00)

        # Beat 6: Widen to p = 6 tracking closely
        self.play_for_beat(6, Transform(c_p2, c_p6), Transform(p_tag_2, p_tag_6), total_beats=11, frac=1.00)

        # Beat 7: Push to p = 12 locking onto exact truth!
        self.play_for_beat(7, Transform(c_p2, c_p12), Transform(p_tag_2, p_tag_12), FadeIn(leg_l[1]), total_beats=11, frac=1.00)

        # Beat 8: Right semi-log uniform error vs p crossing 1% target with crisp ticks
        self.play_for_beat(
            8, FadeIn(fr_r), FadeIn(ticks_r), FadeIn(xr_lab), FadeIn(yr_lab),
            Create(tol_line), FadeIn(tol_lbl),
            Create(c_sup), Create(c_mean), FadeIn(dot_p12), FadeIn(leg_r),
            total_beats=11, frac=1.00)

        # Beat 9: Highlight tradeoff curve in contrasting gold
        self.play_for_beat(9, Indicate(c_sup, color=self.highlight(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 10: Fade out into Scene 08 (3D FFT FNO Layer)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_l), FadeOut(ticks_l), FadeOut(xl_lab), FadeOut(yl_lab),
            FadeOut(c_true), FadeOut(c_p2), FadeOut(p_tag_2), FadeOut(leg_l),
            FadeOut(fr_r), FadeOut(ticks_r), FadeOut(xr_lab), FadeOut(yr_lab),
            FadeOut(tol_line), FadeOut(tol_lbl), FadeOut(c_sup), FadeOut(c_mean), FadeOut(dot_p12), FadeOut(leg_r),
            FadeOut(eq_cc))


# ---------------------------------------------------------------------------
# Scene 08: Fourier Neural Operator Layer via 2D FFT in 3D Cube (12 beats)
# ---------------------------------------------------------------------------

class FnoFftLayer3DScene(SciVid3DScene):
    scene_id = "s08_fno_fft_layer_3d"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            DEGREES, Dot3D, DOWN, FadeIn, FadeOut, Indicate, Line, ManimColor,
            MathTex, Polygon, RIGHT, UP, VGroup, VMobject,
        )

        self.set_camera_orientation(phi=58 * DEGREES, theta=-48 * DEGREES)

        headline = self.make_text("Fast Fourier transforms make global convolutions quick")
        headline.to_edge(UP, buff=0.34)

        cx, cy, cz = 0.0, 0.0, 0.0
        side = 3.05
        half = 0.5 * side
        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.35)

        fft_res = fft2d_spectral_filter_3d(n_grid=16, k_max=3)
        kx = fft_res["kx"]
        ky = fft_res["ky"]
        mag = fft_res["mag_shift"]
        k_lim = float(np.max(np.abs(kx)))
        mag_log = np.log1p(12.0 * mag)
        m_max = max(1e-6, float(np.max(mag_log)))

        def map_spec(kxv, kyv, mv):
            px = cx + (float(kxv) / max(1.0, k_lim)) * (half * 0.86)
            py = cy + (float(kyv) / max(1.0, k_lim)) * (half * 0.86)
            pz = cz - half * 0.72 + (float(mv) / m_max) * (side * 0.72)
            return np.array([px, py, pz])

        ny_s, nx_s = mag_log.shape
        spec_surf = VGroup()
        for j in range(ny_s - 1):
            for i in range(nx_s - 1):
                mv = 0.25 * (mag_log[j, i] + mag_log[j, i + 1] + mag_log[j + 1, i + 1] + mag_log[j + 1, i])
                frac = mv / m_max
                poly = Polygon(
                    map_spec(kx[i], ky[j], mag_log[j, i]),
                    map_spec(kx[i + 1], ky[j], mag_log[j, i + 1]),
                    map_spec(kx[i + 1], ky[j + 1], mag_log[j + 1, i + 1]),
                    map_spec(kx[i], ky[j + 1], mag_log[j + 1, i]),
                    fill_color=ManimColor(_heat_hex(frac)), fill_opacity=0.72,
                    stroke_color=ManimColor("#1A2434"), stroke_width=0.55, stroke_opacity=0.55,
                )
                poly.set_shade_in_3d(False)
                spec_surf.add(poly)

        c_idx = ny_s // 2
        peak_dot = Dot3D(
            point=map_spec(0.0, 0.0, mag_log[c_idx, c_idx]) + np.array([0.0, 0.0, 0.05]),
            radius=0.085, resolution=(3, 4), color=self.highlight(),
        ).set_shade_in_3d(False)
        peak_targets = _capture_opacity_targets(peak_dot)

        # Pure-vector glowing gold low-frequency cutoff cylinder |k| <= k_max = 3
        r_cyl = (float(fft_res["k_max"]) / max(1.0, k_lim)) * (half * 0.86)
        z_bot = cz - half * 0.74
        z_top = cz + half * 0.76
        cyl_grp = VGroup()
        ths = np.linspace(0.0, 2.0 * math.pi, 49)
        for z_ring in (z_bot, 0.5 * (z_bot + z_top), z_top):
            pts_r = [np.array([cx + r_cyl * math.cos(t), cy + r_cyl * math.sin(t), z_ring]) for t in ths]
            ring = VMobject(color=self.highlight(), stroke_width=3.2, stroke_opacity=0.92)
            ring.set_points_as_corners(pts_r)
            cyl_grp.add(ring)
        for ang_deg in range(0, 360, 45):
            ang = math.radians(ang_deg)
            p_lo = np.array([cx + r_cyl * math.cos(ang), cy + r_cyl * math.sin(ang), z_bot])
            p_hi = np.array([cx + r_cyl * math.cos(ang), cy + r_cyl * math.sin(ang), z_top])
            cyl_grp.add(Line(p_lo, p_hi, color=self.highlight(), stroke_width=2.2, stroke_opacity=0.80))
        cyl_targets = _capture_opacity_targets(cyl_grp)

        # Keep 3D cube pinned to pure screen-left while ambient camera rotates smoothly
        s_left = 1.85
        th0 = float(self.camera.get_theta())
        cur_offset = [np.array([s_left * math.sin(th0), -s_left * math.cos(th0), 0.0])]
        for mobj in (cube, spec_surf):
            mobj.shift(cur_offset[0])
        tracked_3d = [cube, spec_surf]

        def sync_screen_left(_dt):
            th = float(self.camera.get_theta())
            target = np.array([s_left * math.sin(th), -s_left * math.cos(th), 0.0])
            delta = target - cur_offset[0]
            if float(np.linalg.norm(delta)) > 1e-9:
                for mobj in tracked_3d:
                    mobj.shift(delta)
                cur_offset[0] = target

        # Fixed-in-frame right HUD (strict stroke vs text separation!)
        eq_conv = MathTex(r"\kappa * v = \mathcal{F}^{-1}\bigl(\mathcal{F}(\kappa)\cdot \mathcal{F}(v)\bigr)", font_size=26, color=self.accent()).move_to([3.55, 2.05, 0.0])
        eq_mix = MathTex(r"(R_\phi \cdot \mathcal{F}(v))_{k,c} = \sum_{j=1}^{d_v} R_{k,c,j}\,\mathcal{F}(v)_{k,j}", font_size=25, color=self.highlight()).move_to([3.55, 1.05, 0.0])

        s_sw = Line([1.82, 0.15, 0.0], [2.28, 0.15, 0.0], color=self.highlight(), stroke_width=4.8)
        s_tx = MathTex(r"|k| \le k_{\max}\;\text{kept modes}", font_size=24, color=self.highlight()).next_to(s_sw, RIGHT, buff=0.14)
        o_sw = Line([1.82, -0.45, 0.0], [2.28, -0.45, 0.0], color=ManimColor("#4ADE80"), stroke_width=4.8)
        o_tx = MathTex(r"\mathcal{O}(N^2) \longrightarrow \mathcal{O}(N\log N)", font_size=25, color=ManimColor("#4ADE80")).next_to(o_sw, RIGHT, buff=0.14)

        energy_tag = MathTex(rf"E_{{\mathrm{{kept}}}} = {fft_res['energy_kept'] * 100:.1f}\%", font_size=28, color=self.accent()).move_to([3.55, -1.35, 0.0])

        eq_fno = VGroup(
            MathTex(r"(\mathcal{K}v)(x)", font_size=36, color=self.accent()),
            MathTex("=", font_size=36, color=self.ink()),
            MathTex(r"\mathcal{F}^{-1}\!\Bigl(R_\phi \cdot \mathcal{F}(v)\Bigr)(x)", font_size=36, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.26)

        stroke_hud = [s_sw, o_sw]
        text_hud = [headline, eq_conv, eq_mix, s_tx, o_tx, energy_tag, eq_fno]
        self.add_fixed_in_frame_mobjects(*stroke_hud, *text_hud)
        for m in stroke_hud:
            m.set_fill(opacity=0.0)
            m.set_stroke(opacity=0.0)
        for m in text_hud:
            m.set_opacity(0.0)

        # Beat 0 & 1: Headline + cube, then reveal 3D spectrum surface right on Beat 1 alongside convolution theorem
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(cube), total_beats=12, frac=1.00)
        self.play_for_beat(1, FadeIn(spec_surf), eq_conv.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 2 & 3: Main bottom spectral layer equation (Kv)(x) = F^-1(R_phi * F(v))(x)
        self.play_for_beat(2, eq_fno.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(3, Indicate(eq_fno[2], color=self.ink()), total_beats=12, frac=1.00)

        # Beat 4 & 5: Start smooth continuous camera orbit across Beats 4-9 + highlight (0,0) DC peak
        for mobj in (cube, spec_surf, peak_dot, cyl_grp):
            mobj.add_updater(lambda _m: None)
        self.begin_ambient_camera_rotation(rate=0.045)
        self.add_updater(sync_screen_left)
        self.play_for_beat(4, total_beats=12, frac=1.00)

        _apply_opacity_scale(peak_targets, 0.0)
        peak_dot.shift(cur_offset[0])
        self.add(peak_dot)
        tracked_3d.append(peak_dot)
        self.play_for_beat(5, _fade_3d_overlay(peak_dot, peak_targets, 0.0, 1.0), total_beats=12, frac=1.00)

        # Beat 6 & 7: Raise glowing low-frequency cutoff cylinder |k| <= k_max + channel mixing R_{k,c,j}
        _apply_opacity_scale(cyl_targets, 0.0)
        cyl_grp.shift(cur_offset[0])
        self.add(cyl_grp)
        tracked_3d.append(cyl_grp)
        self.play_for_beat(6, _fade_3d_overlay(cyl_grp, cyl_targets, 0.0, 1.0), s_sw.animate.set_stroke(opacity=1.0), s_tx.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(7, eq_mix.animate.set_opacity(1.0), energy_tag.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 8 & 9: Inverse transform back to physical space + O(N^2) -> O(N log N) speedup while orbiting
        self.play_for_beat(8, Indicate(eq_fno, color=self.ink()), total_beats=12, frac=1.00)
        self.play_for_beat(9, o_sw.animate.set_stroke(opacity=1.0), o_tx.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 10: Highlight speedup while camera glides smoothly
        self.play_for_beat(10, Indicate(o_tx, color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 11: Stop ambient rotation cleanly before fade out into Scene 09
        hold_until = self.cue_seconds() - 0.87
        if hold_until > self._used_s + 0.05:
            self.play_to(hold_until)
        self.stop_ambient_camera_rotation()
        self.remove_updater(sync_screen_left)
        for mobj in tracked_3d:
            mobj.clear_updaters()
        self.fade_out_at_end(
            FadeOut(cube), FadeOut(spec_surf), FadeOut(peak_dot), FadeOut(cyl_grp),
            *[m.animate.set_stroke(opacity=0.0) for m in stroke_hud],
            *[m.animate.set_opacity(0.0) for m in text_hud])


# ---------------------------------------------------------------------------
# Scene 09: Spectral Mode Truncation & Smooth Global Filters (11 beats)
# ---------------------------------------------------------------------------

class SpectralModeTruncationScene(SciVidScene):
    scene_id = "s09_spectral_mode_truncation"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Axes, Create, DashedLine, DashedVMobject, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, ManimColor, MathTex, Rectangle, RIGHT, Transform,
            UP, VGroup, Write,
        )

        headline = self.make_text("Dropping high modes keeps weights mesh independent")
        headline.to_edge(UP, buff=0.34)

        tr = spectral_truncation_study(n_grid=128)
        xs = tr["x"]

        # Left panel: Smooth Darcy profile alongside 1D Burgers shock (k_max = 4 -> 16)
        ax_l, _, fr_l = _make_plot_axes(
            self, center=(-3.25, 0.25, 0.0), x_len=5.35, y_len=3.60,
            x_range=(0.0, 1.0, 0.25), y_range=(-1.25, 1.35, 0.5))
        xl_lab = MathTex(r"x \in [0, 1]", font_size=26, color=self.ink()).next_to(fr_l, DOWN, buff=0.10)
        yl_lab = MathTex(r"\text{Darcy vs. Burgers shock } u(x)", font_size=24, color=self.ink()).next_to(fr_l, UP, buff=0.10)

        c_darcy_ex = DashedVMobject(_clamped_curve(ax_l, xs, tr["u_darcy"], (0.0, 1.0), (-1.20, 1.30), self.accent(), 2.4), num_dashes=26)
        c_darcy_k4 = _clamped_curve(ax_l, xs, tr["darcy_k4"], (0.0, 1.0), (-1.20, 1.30), self.accent(), 3.2)
        c_exact = DashedVMobject(_clamped_curve(ax_l, xs, tr["u_shock"], (0.0, 1.0), (-1.20, 1.30), self.ink(), 2.8), num_dashes=32)
        c_exact.set_z_index(10)
        c_k4 = _clamped_curve(ax_l, xs, tr["shock_k4"], (0.0, 1.0), (-1.20, 1.30), self.accent_alt(), 3.6)
        c_k16 = _clamped_curve(ax_l, xs, tr["shock_k16"], (0.0, 1.0), (-1.20, 1.30), ManimColor("#4ADE80"), 4.0)

        # Matched dashed white swatch for exact Burgers + truncated Burgers entry updating coral -> green
        leg_l_trunc_k4 = _math_legend_entry(self, r"\text{Truncated}", self.accent_alt(), font_size=19)
        leg_l_trunc_k16 = _math_legend_entry(self, r"\text{Truncated}", ManimColor("#4ADE80"), font_size=19)
        leg_l = VGroup(
            _math_legend_entry(self, r"\text{Darcy}", self.accent(), font_size=19),
            _math_legend_entry(self, r"\text{Exact Burgers}", self.ink(), font_size=19, dashed=True),
            leg_l_trunc_k4,
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.08).move_to(ax_l.c2p(0.25, -0.78))
        leg_l_trunc_k16.move_to(leg_l_trunc_k4.get_center())

        tag_k4 = MathTex(rf"k_{{\max}}=4,\; E={tr['e_k4']*100:.1f}\%", font_size=23, color=self.accent_alt()).move_to(ax_l.c2p(0.68, 1.12))
        tag_k16 = MathTex(rf"k_{{\max}}=16,\; E={tr['e_k16']*100:.1f}\%", font_size=23, color=ManimColor("#4ADE80")).move_to(ax_l.c2p(0.68, 1.12))

        # Right panel: Log10 Fourier spectrum |u_hat_k| with cutoff gate k_max
        ax_r = Axes(
            x_range=[-0.8, 32.8, 8.0], y_range=[-4.2, 0.2, 1.0],
            x_length=5.35, y_length=3.60,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False},
        ).move_to([3.25, 0.25, 0.0])
        fr_r = _frame_axes(self, ax_r, (-0.8, 32.8), (-4.2, 0.2), 2.0)
        xr_lab = MathTex(r"\text{Wave number } k", font_size=26, color=self.ink()).next_to(fr_r, DOWN, buff=0.10)
        yr_lab = MathTex(r"\log_{10}|\hat{u}_k|\;\text{spectrum}", font_size=25, color=self.ink()).next_to(fr_r, UP, buff=0.10)

        def build_bars(k_cut):
            grp = VGroup()
            bw = 0.11
            for k in range(33):
                lv = max(-4.1, min(0.0, math.log10(max(1e-5, float(tr["mag_shock"][k])))))
                p0 = ax_r.c2p(float(k), -4.15)
                p1 = ax_r.c2p(float(k), lv)
                bh = max(0.04, p1[1] - p0[1])
                col = ManimColor("#4ADE80") if k <= k_cut else ManimColor("#4A5D7A")
                r = Rectangle(width=bw, height=bh, fill_color=col, fill_opacity=0.88, stroke_width=0.0)
                r.move_to([p0[0], p0[1] + 0.5 * bh, 0.0])
                grp.add(r)
            return grp

        bars_4 = build_bars(4)
        bars_16 = build_bars(16)
        ks_d = np.arange(33, dtype=float)
        log_d = np.log10(np.maximum(1e-5, tr["mag_darcy"][:33]))
        c_spec_darcy = _clamped_curve(ax_r, ks_d, log_d, (-0.5, 32.5), (-4.1, 0.1), self.accent(), 2.8)
        gate_4 = DashedLine(ax_r.c2p(4.5, -4.2), ax_r.c2p(4.5, 0.2), color=self.highlight(), stroke_width=2.8)
        gate_16 = DashedLine(ax_r.c2p(16.5, -4.2), ax_r.c2p(16.5, 0.2), color=self.highlight(), stroke_width=2.8)

        eq_trunc = MathTex(
            r"R_k = 0 \;\; (|k| > k_{\max}), \qquad |\theta_{\mathrm{spec}}| = 2\,k_{\max}\,d_v^2",
            font_size=32, color=self.ink()).to_edge(DOWN, buff=0.28)
        eq_pars = MathTex(
            r"1 - E_{\mathrm{kept}}(k_{\max}) = \frac{\sum_{|k|>k_{\max}} |\hat{u}_k|^2}{\sum_{k} |\hat{u}_k|^2} = \text{Rel. } L^2\text{ error}^2",
            font_size=28, color=self.highlight()).to_edge(DOWN, buff=0.26)

        # Beat 0 & 1: Headline + mode truncation & parameter budget equation
        self.play_for_beat(0, FadeIn(headline), Write(eq_trunc), total_beats=11, frac=1.00)
        self.play_for_beat(1, Indicate(eq_trunc, color=self.highlight()), total_beats=11, frac=1.00)

        # Beat 2 & 3: Emphasize conjugate symmetry & mesh-free count
        self.play_for_beat(2, Indicate(eq_trunc, color=self.accent()), total_beats=11, frac=1.00)
        self.play_for_beat(3, Indicate(eq_trunc, color=ManimColor("#4ADE80")), total_beats=11, frac=1.00)

        # Beat 4: Reveal left plot comparing smooth Darcy profile vs steep Burgers shock!
        self.play_for_beat(
            4, FadeIn(fr_l), FadeIn(xl_lab), FadeIn(yl_lab),
            Create(c_darcy_ex), Create(c_exact), FadeIn(leg_l[0]), FadeIn(leg_l[1]),
            total_beats=11, frac=1.00)

        # Beat 5: Reveal right log spectrum bars + Darcy decay + gold cutoff gate k_max = 4
        self.play_for_beat(5, FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), FadeIn(bars_4), Create(c_spec_darcy), Create(gate_4), total_beats=11, frac=1.00)

        # Beat 6: Draw k_max = 4 fits (Darcy smooth fit + coral ringing Burgers shock + legend entry)
        self.play_for_beat(6, Create(c_darcy_k4), Create(c_k4), FadeIn(tag_k4), FadeIn(leg_l_trunc_k4), total_beats=11, frac=1.00)

        # Beat 7: Swap bottom equation cleanly (frac=0.35 -> 1.00) to Parseval energy identity
        self.play_for_beat(7, FadeOut(eq_trunc), total_beats=11, frac=0.35)
        self.play_for_beat(7, Write(eq_pars), total_beats=11, frac=1.00)

        # Beat 8: Slide k_max = 4 -> 16! Reconstruction snaps onto shock as E_kept > 99%
        self.play_for_beat(
            8, Transform(gate_4, gate_16), Transform(bars_4, bars_16),
            Transform(c_k4, c_k16), Transform(tag_k4, tag_k16),
            Transform(leg_l_trunc_k4, leg_l_trunc_k16),
            total_beats=11, frac=1.00)

        # Beat 9: Highlight green sharp fit in contrasting gold
        self.play_for_beat(9, Indicate(c_k4, color=self.highlight(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 10: Fade out into Scene 10
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_l), FadeOut(xl_lab), FadeOut(yl_lab),
            FadeOut(c_darcy_ex), FadeOut(c_darcy_k4), FadeOut(c_exact), FadeOut(c_k4),
            FadeOut(leg_l[0]), FadeOut(leg_l[1]), FadeOut(leg_l_trunc_k4), FadeOut(tag_k4),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab),
            FadeOut(bars_4), FadeOut(c_spec_darcy), FadeOut(gate_4), FadeOut(eq_pars))


# ---------------------------------------------------------------------------
# Scene 10: Full FNO Lifting, Fourier Blocks & Projection Pipeline (12 beats)
# ---------------------------------------------------------------------------

class FnoArchitecturePipelineScene(SciVidScene):
    scene_id = "s10_fno_architecture_pipeline"
    default_duration_s = 86.0

    def construct(self):
        from manim import (
            Arrow, Create, DashedVMobject, DOWN, FadeIn, FadeOut, Indicate,
            ManimColor, MathTex, RIGHT, RoundedRectangle, Transform, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Lifting, Fourier blocks, skips, and projection connect")
        headline.to_edge(UP, buff=0.34)

        fno_on = fno_pipeline_forward_1d(n_grid=64, use_skip=True)
        fno_off = fno_pipeline_forward_1d(n_grid=64, use_skip=False)
        xs = fno_on["x"]

        # Top band: Crisp 6-block FNO pipeline P -> L1 -> L2 -> L3 -> Q with gold W_1, W_2, W_3 skip arcs
        specs = [
            (r"(a, x)", self.ink()),
            (r"P", self.accent()),
            (r"\mathcal{L}_1", self.highlight()),
            (r"\mathcal{L}_2", self.highlight()),
            (r"\mathcal{L}_3", self.highlight()),
            (r"Q \to u", ManimColor("#4ADE80")),
        ]
        bx_xs = [-5.00, -3.00, -1.00, 1.00, 3.00, 5.00]
        boxes = VGroup()
        box_rects = []
        arrows = VGroup()
        skip_arcs = VGroup()
        for idx, ((tex, col), sx) in enumerate(zip(specs, bx_xs)):
            r = RoundedRectangle(
                corner_radius=0.12, width=1.42, height=0.82,
                fill_color=ManimColor("#161F30"), fill_opacity=0.95,
                stroke_color=col, stroke_width=2.2).move_to([sx, 2.05, 0.0])
            t = MathTex(tex, font_size=27, color=col).move_to(r.get_center())
            box_rects.append(r)
            boxes.add(VGroup(r, t))
            if idx < len(specs) - 1:
                arrows.add(Arrow(
                    [sx + 0.74, 2.05, 0.0], [bx_xs[idx + 1] - 0.74, 2.05, 0.0],
                    buff=0.02, color=self.ink(), stroke_width=2.4, max_tip_length_to_length_ratio=0.45))
            if 2 <= idx <= 4:
                arc = VMobject(color=self.highlight(), stroke_width=2.4)
                arc.set_points_as_corners([
                    [sx - 0.50, 1.64, 0.0], [sx - 0.50, 1.38, 0.0],
                    [sx + 0.50, 1.38, 0.0], [sx + 0.50, 1.64, 0.0],
                ])
                w_lbl = MathTex(rf"W_{{{idx - 1}}}", font_size=20, color=self.highlight()).move_to([sx, 1.20, 0.0])
                skip_arcs.add(VGroup(arc, w_lbl))

        # Bottom-Left panel: 4 real latent channels evolving lift P -> L1 -> L2 -> L3
        stages = (fno_on["lift"][:4], fno_on["l1"][:4], fno_on["l2"][:4], fno_on["l3"][:4])
        c_lo = min(float(np.min(st)) for st in stages) - 0.14
        c_hi = max(float(np.max(st)) for st in stages) + 0.16
        ax_l, _, fr_l = _make_plot_axes(
            self, center=(-3.25, -0.78, 0.0), x_len=5.30, y_len=2.55,
            x_range=(0.0, 1.0, 0.25), y_range=(c_lo, c_hi, 0.5))
        l_hdr_p = MathTex(r"\text{Hidden channels: } P(a, x)", font_size=23, color=self.accent()).next_to(fr_l, UP, buff=0.08)
        l_hdr_1 = MathTex(r"\text{Hidden channels: } \mathcal{L}_1", font_size=23, color=self.accent()).next_to(fr_l, UP, buff=0.08)
        l_hdr_2 = MathTex(r"\text{Hidden channels: } \mathcal{L}_2", font_size=23, color=self.accent()).next_to(fr_l, UP, buff=0.08)
        l_hdr_3 = MathTex(r"\text{Hidden channels: } \mathcal{L}_3", font_size=23, color=self.accent()).next_to(fr_l, UP, buff=0.08)
        xl_lab = MathTex(r"x \in [0, 1]", font_size=23, color=self.ink()).next_to(fr_l, DOWN, buff=0.10)
        ch_cols = (self.accent(), ManimColor("#4ADE80"), self.accent_alt(), self.highlight())

        def build_stage_curves(arr4):
            return VGroup(*[
                _clamped_curve(ax_l, xs, arr4[c], (0.0, 1.0), (c_lo, c_hi), ch_cols[c], 2.8)
                for c in range(4)
            ])

        ch_lift = build_stage_curves(stages[0])
        ch_l1 = build_stage_curves(stages[1])
        ch_l2 = build_stage_curves(stages[2])
        ch_l3 = build_stage_curves(stages[3])

        # Bottom-Right panel: Output Q(v_L) WITH vs WITHOUT pointwise skip W on non-periodic Darcy
        u_lo = min(-0.06, float(np.min(fno_off["u_proj"])), float(np.min(fno_on["u_true"]))) - 0.04
        u_hi = max(float(np.max(fno_on["u_true"])), float(np.max(fno_off["u_proj"])), float(np.max(fno_on["u_proj"]))) * 1.28
        ax_r, _, fr_r = _make_plot_axes(
            self, center=(3.25, -0.78, 0.0), x_len=5.30, y_len=2.55,
            x_range=(0.0, 1.0, 0.25), y_range=(u_lo, u_hi, 0.25))
        r_hdr = MathTex(r"\text{Output } Q(v_L)\text{: Skip } W\text{ ON vs. OFF}", font_size=23, color=self.ink()).next_to(fr_r, UP, buff=0.08)
        xr_lab = MathTex(r"x \in [0, 1]", font_size=23, color=self.ink()).next_to(fr_r, DOWN, buff=0.10)

        c_true = DashedVMobject(_clamped_curve(ax_r, xs, fno_on["u_true"], (0.0, 1.0), (u_lo, u_hi), self.ink(), 2.8), num_dashes=30)
        c_true.set_z_index(10)
        c_off = _clamped_curve(ax_r, xs, fno_off["u_proj"], (0.0, 1.0), (u_lo, u_hi), self.accent_alt(), 3.4)
        c_on = _clamped_curve(ax_r, xs, fno_on["u_proj"], (0.0, 1.0), (u_lo, u_hi), ManimColor("#4ADE80"), 4.0)

        leg_r = VGroup(
            _math_legend_entry(self, r"\text{Exact}", self.ink(), font_size=20, dashed=True),
            _math_legend_entry(self, r"\text{No } W", self.accent_alt(), font_size=20),
            _math_legend_entry(self, r"\text{FFT} + W", ManimColor("#4ADE80"), font_size=20),
        ).arrange(RIGHT, buff=0.18).move_to(ax_r.c2p(0.50, u_lo + 0.89 * (u_hi - u_lo)))

        eq_full = MathTex(
            r"u = Q \circ \mathcal{L}_L \circ \cdots \circ \mathcal{L}_1 \circ P(a, x), \qquad \mathcal{L}_\ell(v) = \sigma\!\bigl(W_\ell v + \mathcal{K}_\ell v\bigr)",
            font_size=29, color=self.ink()).to_edge(DOWN, buff=0.22)

        # Beat 0 & 1: Headline + pipeline boxes + bottom composition formula
        self.play_for_beat(0, FadeIn(headline), FadeIn(boxes), FadeIn(arrows), Write(eq_full), total_beats=12, frac=1.00)
        self.play_for_beat(1, Indicate(box_rects[1], color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 2 & 3: Highlight input (a, x) + Fourier blocks L1..L3
        self.play_for_beat(2, Indicate(box_rects[0], color=self.highlight()), total_beats=12, frac=1.00)
        self.play_for_beat(3, Indicate(boxes[2:5], color=self.ink()), total_beats=12, frac=1.00)

        # Beat 4 & 5: Reveal gold pointwise skip arcs W_1, W_2, W_3 + highlight block update rule
        self.play_for_beat(4, Create(skip_arcs), total_beats=12, frac=1.00)
        self.play_for_beat(5, Indicate(eq_full, color=self.accent()), total_beats=12, frac=1.00)

        # Beat 6: Animate real latent channels evolving lift P -> L1 -> L2 -> L3!
        self.play_for_beat(6, FadeIn(fr_l), FadeIn(l_hdr_p), FadeIn(xl_lab), Create(ch_lift), total_beats=12, frac=0.25, max_anim_s=1.20)
        self.play_for_beat(6, Transform(ch_lift, ch_l1), Transform(l_hdr_p, l_hdr_1), total_beats=12, frac=0.50, max_anim_s=1.20)
        self.play_for_beat(6, Transform(ch_lift, ch_l2), Transform(l_hdr_p, l_hdr_2), total_beats=12, frac=0.75, max_anim_s=1.20)
        self.play_for_beat(6, Transform(ch_lift, ch_l3), Transform(l_hdr_p, l_hdr_3), total_beats=12, frac=1.00, max_anim_s=1.20)

        # Beat 7: Highlight projection Q
        self.play_for_beat(7, Indicate(box_rects[5], color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 8 & 9: Reveal right panel comparing FNO without W skip (boundary bleed) vs with W skip!
        self.play_for_beat(8, FadeIn(fr_r), FadeIn(r_hdr), FadeIn(xr_lab), Create(c_true), Create(c_off), FadeIn(leg_r[0]), FadeIn(leg_r[1]), total_beats=12, frac=1.00)
        self.play_for_beat(9, Create(c_on), FadeIn(leg_r[2]), total_beats=12, frac=1.00)

        # Beat 10: Highlight clean green FFT+W curve in contrasting gold before Part III geometry
        self.play_for_beat(10, Indicate(c_on, color=self.highlight(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Part III (Scene 11: 3D Geo-FNO & GNO)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(boxes), FadeOut(arrows), FadeOut(skip_arcs),
            FadeOut(fr_l), FadeOut(l_hdr_p), FadeOut(xl_lab), FadeOut(ch_lift),
            FadeOut(fr_r), FadeOut(r_hdr), FadeOut(xr_lab), FadeOut(c_true), FadeOut(c_off), FadeOut(c_on), FadeOut(leg_r),
            FadeOut(eq_full))
