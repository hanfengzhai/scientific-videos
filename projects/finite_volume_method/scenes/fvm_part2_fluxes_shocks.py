"""Part II Manim scenes (s06 through s10): Diffusive Face Gradients, Harmonic Conductivity,
Upwind vs. Central Advection, Cell Peclet Threshold, and Nonlinear Burgers Shock."""

import math
import numpy as np

from scivid.manim_runner import SciVidScene
from fvm_solvers import (
    _frame_axes,
    _legend_entry,
    _make_bar_axes,
    exact_conv_diff,
    exact_steady_diffusion,
    harmonic_conductivity,
    solve_burgers_periodic,
    solve_composite_diffusion,
    solve_conv_diff_fvm,
    solve_steady_diffusion,
)


# ---------------------------------------------------------------------------
# Scene 06: Diffusive Face Gradients & Three-Point Stencil (11 beats)
# ---------------------------------------------------------------------------

class DiffusiveFluxScene(SciVidScene):
    scene_id = "s06_diffusive_flux"
    default_duration_s = 78.0

    def construct(self):
        from manim import (
            Arrow, Create, DashedLine, DashedVMobject, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, Line, ManimColor, MathTex, Polygon, RIGHT, UP, VGroup, Write)

        headline = self.make_text("Two cell centers set diffusive face flux")
        headline.to_edge(UP, buff=0.38)

        sol = solve_steady_diffusion(n_cells=8, k=1.0, source=4.0, u_left=0.0, u_right=1.0)
        dx = sol["dx"]
        centers = sol["centers"]
        u_fvm = sol["u"]

        ax, _, fr = _make_bar_axes(self, center=(-2.20, 0.02, 0.0), x_len=7.0, y_len=3.85, y_range=(0.0, 1.35, 0.5))
        x0_l = self.make_math("0", color=self.ink()).next_to(ax.c2p(0.0, 0.0), DOWN, buff=0.12)
        x1_l = self.make_math("1", color=self.ink()).next_to(ax.c2p(1.0, 0.0), DOWN, buff=0.12)
        exact_c = DashedVMobject(
            ax.plot(lambda x: exact_steady_diffusion(x, k=1.0, source=4.0), x_range=[0.0, 1.0], color=self.ink(), stroke_width=2.6),
            num_dashes=34)

        # Beat 0: Headline + framed 1D bar with exact steady diffusion curve
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr), FadeIn(x0_l), FadeIn(x1_l), Create(exact_c), frac=1.00)

        # Beat 1: Fourier / Fick law q = -k du/dx on right panel
        eq_fourier = MathTex(r"q = -k\,\frac{du}{dx}", font_size=36, color=self.highlight()).move_to([3.70, 1.75, 0.0])
        self.play_for_beat(1, Write(eq_fourier), frac=1.00)

        # Beat 2: Highlight two neighboring cells i = 3 and i+1 = 4 sharing face x_{i+1/2}
        def cell_bar(idx, col, op=0.32):
            xa, xb = idx * dx, (idx + 1) * dx
            val = u_fvm[idx]
            return Polygon(
                ax.c2p(xa, 0.0), ax.c2p(xb, 0.0), ax.c2p(xb, val), ax.c2p(xa, val),
                fill_color=col, fill_opacity=op, stroke_color=col, stroke_width=2.4)

        b_i = cell_bar(3, self.accent(), 0.36)
        b_ip1 = cell_bar(4, self.highlight(), 0.36)
        face_line = DashedLine(ax.c2p(4 * dx, 0.0), ax.c2p(4 * dx, 1.35), color=self.accent_alt(), stroke_width=2.2)
        d_i = Dot(ax.c2p(centers[3], u_fvm[3]), radius=0.085, color=self.accent())
        d_ip1 = Dot(ax.c2p(centers[4], u_fvm[4]), radius=0.085, color=self.highlight())
        self.play_for_beat(2, FadeIn(b_i), FadeIn(b_ip1), Create(face_line), FadeIn(d_i), FadeIn(d_ip1), frac=1.00)

        # Beat 3: Straight-line slope connecting cell center i to i+1
        slope_seg = Line(ax.c2p(centers[3], u_fvm[3]), ax.c2p(centers[4], u_fvm[4]), color=self.accent_alt(), stroke_width=4.6)
        self.play_for_beat(3, Create(slope_seg), frac=1.00)

        # Beat 4: Two-point diffusive flux formula at bottom
        eq_flux = VGroup(
            MathTex(r"F_{i+1/2}", font_size=38, color=self.highlight()),
            MathTex(r"=", font_size=38, color=self.ink()),
            MathTex(r"-k\,\frac{\bar{u}_{i+1} - \bar{u}_i}{\Delta x}", font_size=38, color=self.accent()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.30)
        self.play_for_beat(4, Write(eq_flux), frac=1.00)

        # Beat 5: Steady cell balance F_{i+1/2} - F_{i-1/2} = S_i dx
        eq_bal = MathTex(r"F_{i+1/2} - F_{i-1/2} = S_i\,\Delta x", font_size=32, color=self.ink()).move_to([3.70, 0.80, 0.0])
        self.play_for_beat(5, Write(eq_bal), frac=1.00)

        # Beat 6: Three-point stencil with conductance D = k / dx
        eq_sten = MathTex(r"-D\bar{u}_{i-1} + 2D\bar{u}_i - D\bar{u}_{i+1} = S_i\Delta x", font_size=26, color=self.accent()).move_to([3.70, -0.08, 0.0])
        eq_d = MathTex(r"D = \frac{k}{\Delta x}", font_size=32, color=self.highlight()).move_to([3.70, -0.92, 0.0])
        self.play_for_beat(6, Write(eq_sten), Write(eq_d), frac=1.00)

        # Beat 7: Bring in west neighbor cell i-1 = 2 to complete the 3-point stencil
        b_im1 = cell_bar(2, ManimColor("#4ADE80"), 0.36)
        self.play_for_beat(7, FadeIn(b_im1), frac=0.50)
        self.play_for_beat(7, Indicate(b_im1, color=ManimColor("#4ADE80")), Indicate(b_i, color=self.accent()), Indicate(b_ip1, color=self.highlight()), frac=1.00)

        # Beat 8: Boundary half-cell wall conductance 2D at x = 0 and x = 1
        wall_tag = MathTex(r"\text{Walls: }\frac{\Delta x}{2} \Rightarrow 2D", font_size=30, color=self.accent_alt()).move_to([3.70, -1.72, 0.0])
        w_l = Dot(ax.c2p(0.0, 0.0), radius=0.095, color=self.accent_alt())
        w_r = Dot(ax.c2p(1.0, 1.0), radius=0.095, color=self.accent_alt())
        self.play_for_beat(8, FadeIn(w_l), FadeIn(w_r), Write(wall_tag), frac=1.00)

        # Beat 9: Reveal all 8 solved FVM cell-average bars + face flux arrows hugging exact parabola!
        all_bars = VGroup(*[cell_bar(i, self.accent(), 0.22) for i in range(8)])
        all_dots = VGroup(*[Dot(ax.c2p(centers[i], u_fvm[i]), radius=0.075, color=self.accent()) for i in range(8)])
        flux_arrs = VGroup()
        for i in (0, 2, 4, 6):
            fv = sol["face_fluxes"][i + 1]
            fx = (i + 1) * dx
            fy = 0.5 * (u_fvm[i] + u_fvm[i + 1])
            sgn = 1.0 if fv >= 0 else -1.0
            alen = max(0.05, min(0.11, abs(fv) * 0.035))
            flux_arrs.add(Arrow(ax.c2p(fx - sgn * alen, fy), ax.c2p(fx + sgn * alen, fy), buff=0.0, color=self.highlight(), stroke_width=3.2))
        self.play_for_beat(
            9,
            FadeOut(b_im1), FadeOut(b_i), FadeOut(b_ip1), FadeOut(d_i), FadeOut(d_ip1),
            FadeOut(slope_seg), FadeOut(face_line),
            FadeIn(all_bars), FadeIn(all_dots), Create(flux_arrs),
            frac=1.00)

        # Beat 10: Clean handoff into Harmonic Conductivity across Material Jumps (s07)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr), FadeOut(x0_l), FadeOut(x1_l), FadeOut(exact_c),
            FadeOut(all_bars), FadeOut(all_dots), FadeOut(flux_arrs), FadeOut(w_l), FadeOut(w_r),
            FadeOut(eq_fourier), FadeOut(eq_bal), FadeOut(eq_sten), FadeOut(eq_d), FadeOut(wall_tag), FadeOut(eq_flux))


# ---------------------------------------------------------------------------
# Scene 07: Harmonic Conductivity Across a Material Jump k_1 != k_2 (11 beats)
# ---------------------------------------------------------------------------

class HarmonicConductivityScene(SciVidScene):
    scene_id = "s07_harmonic_conductivity"
    default_duration_s = 78.0

    def construct(self):
        from manim import (
            Create, DashedLine, DashedVMobject, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, Line, ManimColor, MathTex, Polygon, Rectangle, RIGHT, UP, VGroup, Write)

        headline = self.make_text("Series half-cells need the harmonic mean")
        headline.to_edge(UP, buff=0.38)

        harm = solve_composite_diffusion(n_cells=6, k_left=10.0, k_right=1.0, avg_mode="harmonic")
        arith = solve_composite_diffusion(n_cells=6, k_left=10.0, k_right=1.0, avg_mode="arithmetic")
        centers = harm["centers"]

        ax, _, fr = _make_bar_axes(self, center=(-2.20, 0.02, 0.0), x_len=7.0, y_len=3.85, y_range=(0.0, 1.08, 0.5))
        x0_l = self.make_math("0", color=self.ink()).next_to(ax.c2p(0.0, 0.0), DOWN, buff=0.12)
        xm_l = self.make_math("0.5", color=self.highlight()).next_to(ax.c2p(0.5, 0.0), DOWN, buff=0.12)
        x1_l = self.make_math("1", color=self.ink()).next_to(ax.c2p(1.0, 0.0), DOWN, buff=0.12)

        # Left (k_1 = 10) and right (k_2 = 1) shaded material zones
        zone_l = Polygon(ax.c2p(0.0, 0.0), ax.c2p(0.5, 0.0), ax.c2p(0.5, 1.08), ax.c2p(0.0, 1.08),
                         fill_color=ManimColor("#34A8CC"), fill_opacity=0.10, stroke_width=0.0)
        zone_r = Polygon(ax.c2p(0.5, 0.0), ax.c2p(1.0, 0.0), ax.c2p(1.0, 1.08), ax.c2p(0.5, 1.08),
                         fill_color=ManimColor("#F7C948"), fill_opacity=0.10, stroke_width=0.0)
        seam = DashedLine(ax.c2p(0.5, 0.0), ax.c2p(0.5, 1.08), color=self.highlight(), stroke_width=2.2)
        k1_l = MathTex(r"k_1 = 10", font_size=30, color=self.accent()).move_to(ax.c2p(0.25, 0.94))
        k2_l = MathTex(r"k_2 = 1", font_size=30, color=self.highlight()).move_to(ax.c2p(0.75, 0.16))

        # Beat 0: Headline + composite bar regions k_1 = 10, k_2 = 1
        self.play_for_beat(0, FadeIn(headline), FadeIn(zone_l), FadeIn(zone_r), FadeIn(fr), Create(seam), FadeIn(x0_l), FadeIn(xm_l), FadeIn(x1_l), FadeIn(k1_l), FadeIn(k2_l), frac=1.00)

        # Beat 1: Exact kinked solution profile bending at x = 0.5
        u_mid = harm["u_mid_exact"]
        ex_l = DashedVMobject(Line(ax.c2p(0.0, 0.0), ax.c2p(0.5, u_mid), color=self.ink(), stroke_width=2.8), num_dashes=16)
        ex_r = DashedVMobject(Line(ax.c2p(0.5, u_mid), ax.c2p(1.0, 1.0), color=self.ink(), stroke_width=2.8), num_dashes=18)
        ex_dot = Dot(ax.c2p(0.5, u_mid), radius=0.085, color=self.highlight())
        self.play_for_beat(1, Create(ex_l), Create(ex_r), FadeIn(ex_dot), frac=1.00)

        # Beat 2: Arithmetic mean formula k_arith = (k_1 + k_2)/2 = 5.5
        eq_arith = MathTex(r"k_{\mathrm{arith}} = \frac{k_1 + k_2}{2} = 5.5", font_size=30, color=self.accent_alt()).move_to([3.70, 1.68, 0.0])
        self.play_for_beat(2, Write(eq_arith), frac=1.00)

        # Beat 3: Red arithmetic FVM curve diverging from exact kink
        a_pts = [ax.c2p(0.0, 0.0)] + [ax.c2p(centers[i], arith["u"][i]) for i in range(6)] + [ax.c2p(1.0, 1.0)]
        a_curve = VGroup(*[Line(a_pts[i], a_pts[i + 1], color=self.accent_alt(), stroke_width=3.8) for i in range(len(a_pts) - 1)])
        a_dots = VGroup(*[Dot(ax.c2p(centers[i], arith["u"][i]), radius=0.075, color=self.accent_alt()) for i in range(6)])
        self.play_for_beat(3, Create(a_curve), FadeIn(a_dots), frac=1.00)

        # Beat 4: Arithmetic flux error readout
        err_a_pct = arith["flux_rel_err"] * 100.0
        err_a = MathTex(rf"\text{{Arith flux err}} = {err_a_pct:.1f}\%", font_size=28, color=self.accent_alt()).move_to([3.70, 0.90, 0.0])
        self.play_for_beat(4, Write(err_a), frac=1.00)

        # Beat 5: Series half-cell schematic on right panel (dx/2 in k_1 + dx/2 in k_2 meeting at u_f)
        hl_box = Rectangle(width=1.45, height=0.82, fill_color=self.accent(), fill_opacity=0.28, stroke_color=self.accent(), stroke_width=2.0).move_to([2.97, -0.15, 0.0])
        hr_box = Rectangle(width=1.45, height=0.82, fill_color=self.highlight(), fill_opacity=0.28, stroke_color=self.highlight(), stroke_width=2.0).move_to([4.43, -0.15, 0.0])
        hl_t = MathTex(r"k_1", font_size=28, color=self.accent()).move_to(hl_box.get_center())
        hr_t = MathTex(r"k_2", font_size=28, color=self.highlight()).move_to(hr_box.get_center())
        uf_dot = Dot([3.70, -0.15, 0.0], radius=0.085, color=self.ink())
        uf_t = MathTex(r"u_f", font_size=28, color=self.ink()).next_to(uf_dot, UP, buff=0.52)
        half_grp = VGroup(hl_box, hr_box, hl_t, hr_t, uf_dot, uf_t)
        self.play_for_beat(5, FadeIn(half_grp), frac=1.00)

        # Beat 6: Series flux equality across both half-cells
        eq_ser = MathTex(r"q = -k_1\frac{u_f - \bar{u}_i}{\Delta x/2} = -k_2\frac{\bar{u}_{i+1} - u_f}{\Delta x/2}", font_size=24, color=self.ink()).move_to([3.70, -1.25, 0.0])
        self.play_for_beat(6, Write(eq_ser), frac=1.00)

        # Beat 7: Indicate u_f elimination
        self.play_for_beat(7, Indicate(uf_dot, color=self.highlight()), Indicate(uf_t, color=self.highlight()), frac=1.00)

        # Beat 8: Patankar harmonic mean formula at bottom (clean VGroup around "=")
        k_h = harmonic_conductivity(10.0, 1.0)
        eq_harm = VGroup(
            MathTex(r"k_{i+1/2}^{\mathrm{harm}}", font_size=38, color=self.accent()),
            MathTex(r"=", font_size=38, color=self.ink()),
            MathTex(rf"\frac{{2 k_1 k_2}}{{k_1 + k_2}} = {k_h:.2f}", font_size=38, color=ManimColor("#4ADE80")),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.30)
        self.play_for_beat(8, Write(eq_harm), frac=1.00)

        # Beat 9: Plot cyan harmonic FVM solution hitting exact cell centers with 0.00% flux error!
        h_pts = [ax.c2p(0.0, 0.0)] + [ax.c2p(centers[i], harm["u"][i]) for i in range(6)] + [ax.c2p(1.0, 1.0)]
        h_curve = VGroup(*[Line(h_pts[i], h_pts[i + 1], color=ManimColor("#4ADE80"), stroke_width=4.4) for i in range(len(h_pts) - 1)])
        h_dots = VGroup(*[Dot(ax.c2p(centers[i], harm["u"][i]), radius=0.085, color=ManimColor("#4ADE80")) for i in range(6)])
        err_h = MathTex(r"\text{Harmonic err} = 0.00\%", font_size=28, color=ManimColor("#4ADE80")).move_to([3.70, -1.92, 0.0])
        self.play_for_beat(9, Create(h_curve), FadeIn(h_dots), Write(err_h), frac=1.00)

        # Beat 10: Clean handoff into Upwind vs. Central Advection (s08)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(zone_l), FadeOut(zone_r), FadeOut(fr), FadeOut(seam),
            FadeOut(x0_l), FadeOut(xm_l), FadeOut(x1_l), FadeOut(k1_l), FadeOut(k2_l),
            FadeOut(ex_l), FadeOut(ex_r), FadeOut(ex_dot), FadeOut(a_curve), FadeOut(a_dots),
            FadeOut(h_curve), FadeOut(h_dots), FadeOut(eq_arith), FadeOut(err_a),
            FadeOut(half_grp), FadeOut(eq_ser), FadeOut(err_h), FadeOut(eq_harm))


# ---------------------------------------------------------------------------
# Scene 08: Upwind vs. Central Advective Fluxes (11 beats)
# ---------------------------------------------------------------------------

class UpwindVsCentralScene(SciVidScene):
    scene_id = "s08_upwind_vs_central"
    default_duration_s = 78.0

    def construct(self):
        from manim import (
            Arrow, Create, DashedLine, DashedVMobject, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, Line, ManimColor, MathTex, RIGHT, Transform, UP, VGroup, Write)

        headline = self.make_text("Moving flow favors the wind-side cell")
        headline.to_edge(UP, buff=0.38)

        ax, _, fr = _make_bar_axes(self, center=(-2.20, 0.02, 0.0), x_len=7.0, y_len=3.85, y_range=(-0.30, 1.15, 0.5))
        x0_l = self.make_math("0", color=self.ink()).next_to(ax.c2p(0.0, -0.30), DOWN, buff=0.12)
        xL_l = self.make_math("L", color=self.ink()).next_to(ax.c2p(1.0, -0.30), DOWN, buff=0.12)
        z_line = DashedLine(ax.c2p(0.0, 0.0), ax.c2p(1.0, 0.0), color=self.ink(), stroke_width=1.2, stroke_opacity=0.45)
        wind_arr = Arrow(ax.c2p(0.14, 0.96), ax.c2p(0.46, 0.96), buff=0.0, color=self.highlight(), stroke_width=4.4)
        wind_lbl = MathTex(r"a > 0", font_size=30, color=self.highlight()).next_to(wind_arr, RIGHT, buff=0.12)

        # Beat 0: Framed channel plot + wind velocity arrow a > 0
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr), FadeIn(x0_l), FadeIn(xL_l), FadeIn(z_line), Create(wind_arr), FadeIn(wind_lbl), frac=1.00)

        # Beat 1: Total advection-diffusion flux q = a u - k du/dx
        eq_q = MathTex(r"q = a\,u - k\,\frac{du}{dx}", font_size=34, color=self.ink()).move_to([3.70, 1.65, 0.0])
        self.play_for_beat(1, Write(eq_q), frac=1.00)

        # Beat 2: Exact smooth boundary layer at gentle flow a = 6
        ex_low = DashedVMobject(ax.plot(lambda x: exact_conv_diff(x, 6.0), x_range=[0.0, 1.0], color=self.ink(), stroke_width=2.6), num_dashes=34)
        self.play_for_beat(2, Create(ex_low), frac=1.00)

        # Beat 3: Bottom advective face flux equation
        eq_adv = VGroup(
            MathTex(r"F_{i+1/2}^{\mathrm{adv}}", font_size=36, color=self.highlight()),
            MathTex(r"=", font_size=36, color=self.ink()),
            MathTex(r"a\, u_{i+1/2}", font_size=36, color=self.accent()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.30)
        self.play_for_beat(3, Write(eq_adv), frac=1.00)

        # Beat 4: Central averaging formula on right panel
        eq_cen = MathTex(r"u_{i+1/2}^{\mathrm{cen}} = \frac{\bar{u}_i + \bar{u}_{i+1}}{2}", font_size=30, color=self.accent_alt()).move_to([3.70, 0.72, 0.0])
        self.play_for_beat(4, Write(eq_cen), frac=1.00)

        def plot_scheme_line(sol_dict, color):
            pts = [ax.c2p(0.0, 0.0)] + [ax.c2p(c, max(-0.29, u)) for c, u in zip(sol_dict["centers"], sol_dict["u"])] + [ax.c2p(1.0, 1.0)]
            segs = VGroup(*[Line(pts[i], pts[i + 1], color=color, stroke_width=3.8) for i in range(len(pts) - 1)])
            dots = VGroup(*[Dot(ax.c2p(c, max(-0.29, u)), radius=0.068, color=color) for c, u in zip(sol_dict["centers"], sol_dict["u"])])
            return VGroup(segs, dots)

        cen_low_d = solve_conv_diff_fvm(n_cells=10, vel=6.0, k=1.0, scheme="central")
        cen_hi_d = solve_conv_diff_fvm(n_cells=10, vel=30.0, k=1.0, scheme="central")
        up_hi_d = solve_conv_diff_fvm(n_cells=10, vel=30.0, k=1.0, scheme="upwind")

        cen_plot = plot_scheme_line(cen_low_d, self.accent_alt())
        leg_cen = _legend_entry(self, "Central", self.accent_alt()).move_to([3.65, -0.98, 0.0])

        # Beat 5: Gentle flow a = 6 -> central curve stays smooth and accurate
        self.play_for_beat(5, Create(cen_plot), FadeIn(leg_cen), frac=1.00)

        # Beat 6: Crank speed up to a = 30 (Pe_Delta = 3.0) -> central breaks into wild sawtooth zigzags!
        ex_hi = DashedVMobject(ax.plot(lambda x: exact_conv_diff(x, 30.0), x_range=[0.0, 1.0], color=self.ink(), stroke_width=2.6), num_dashes=34)
        cen_hi_plot = plot_scheme_line(cen_hi_d, self.accent_alt())
        spd_lbl = MathTex(r"a = 30\;\;(\mathrm{Pe}_\Delta = 3.0)", font_size=28, color=self.accent_alt()).next_to(wind_arr, RIGHT, buff=0.12)
        self.play_for_beat(6, Transform(ex_low, ex_hi), Transform(cen_plot, cen_hi_plot), Transform(wind_lbl, spd_lbl), frac=1.00)

        # Beat 7: Emphasize wind direction carrying information left-to-right
        self.play_for_beat(7, Indicate(wind_arr, color=self.highlight()), frac=1.00)

        # Beat 8: Upwind interpolation rule u_{i+1/2}^{up} = u_bar_i (a > 0)
        eq_up = MathTex(r"u_{i+1/2}^{\mathrm{up}} = \bar{u}_i\;\;(a > 0)", font_size=30, color=self.accent()).move_to([3.70, -0.10, 0.0])
        self.play_for_beat(8, Write(eq_up), frac=1.00)

        # Beat 9: Plot cyan monotone upwind curve -> zero zigzags!
        up_plot = plot_scheme_line(up_hi_d, self.accent())
        leg_up = _legend_entry(self, "Upwind", self.accent()).next_to(leg_cen, DOWN, buff=0.26, aligned_edge=LEFT)
        self.play_for_beat(9, Create(up_plot), FadeIn(leg_up), frac=1.00)

        # Beat 10: Clean handoff into Cell Peclet Oscillation Threshold (s09)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr), FadeOut(x0_l), FadeOut(xL_l), FadeOut(z_line),
            FadeOut(wind_arr), FadeOut(wind_lbl), FadeOut(ex_low), FadeOut(cen_plot), FadeOut(up_plot),
            FadeOut(eq_q), FadeOut(eq_cen), FadeOut(eq_up), FadeOut(leg_cen), FadeOut(leg_up), FadeOut(eq_adv))


# ---------------------------------------------------------------------------
# Scene 09: Cell Peclet Number Pe_Delta Crossing Threshold 2 (11 beats)
# ---------------------------------------------------------------------------

class PecletOscillationScene(SciVidScene):
    scene_id = "s09_peclet_oscillation"
    default_duration_s = 78.0

    def construct(self):
        from manim import (
            Axes, Create, DashedLine, DashedVMobject, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, Line, ManimColor, MathTex, Polygon, Rectangle, RIGHT,
            Transform, UP, VGroup, Write)

        headline = self.make_text("Crossing cell Peclet two flips neighbor sign")
        headline.to_edge(UP, buff=0.38)

        # Top-left framed solution plot
        ax = Axes(
            x_range=[0.0, 1.0, 0.25], y_range=[-0.35, 1.15, 0.5],
            x_length=6.8, y_length=2.65,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([-2.25, 0.88, 0.0])
        fr = _frame_axes(self, ax, (0.0, 1.0), (-0.35, 1.15), 2.0)
        z_line = DashedLine(ax.c2p(0.0, 0.0), ax.c2p(1.0, 0.0), color=self.ink(), stroke_width=1.2, stroke_opacity=0.45)
        neg_band = Polygon(
            ax.c2p(0.0, -0.35), ax.c2p(1.0, -0.35), ax.c2p(1.0, 0.0), ax.c2p(0.0, 0.0),
            fill_color=self.accent_alt(), fill_opacity=0.14, stroke_width=0.0)

        # Bottom-left horizontal Pe_Delta stability gauge [0, 6] split cleanly at 2.0
        gx0, gw, gy, gh = -5.65, 6.80, -1.55, 0.66
        split_x = gx0 + (2.0 / 6.0) * gw
        safe_box = Rectangle(width=split_x - gx0, height=gh, fill_color=ManimColor("#4ADE80"), fill_opacity=0.22, stroke_color=self.ink(), stroke_width=1.6)
        safe_box.move_to([0.5 * (gx0 + split_x), gy, 0.0])
        bad_box = Rectangle(width=(gx0 + gw) - split_x, height=gh, fill_color=self.accent_alt(), fill_opacity=0.22, stroke_color=self.ink(), stroke_width=1.6)
        bad_box.move_to([0.5 * (split_x + gx0 + gw), gy, 0.0])
        cut_line = Line([split_x, gy - 0.5 * gh - 0.14, 0.0], [split_x, gy + 0.5 * gh + 0.14, 0.0], color=self.highlight(), stroke_width=3.6)
        cut_lbl = MathTex(r"\mathrm{Pe}_\Delta = 2", font_size=28, color=self.highlight()).next_to(cut_line, UP, buff=0.08)
        safe_t = MathTex(r"a_E \ge 0", font_size=26, color=ManimColor("#4ADE80")).move_to(safe_box.get_center())
        bad_t = MathTex(r"a_E < 0", font_size=26, color=self.accent_alt()).move_to(bad_box.get_center())
        gauge_grp = VGroup(safe_box, bad_box, cut_line, cut_lbl, safe_t, bad_t)

        # Beat 0: Headline + framed plot + Pe_Delta stability gauge
        self.play_for_beat(0, FadeIn(headline), FadeIn(neg_band), FadeIn(fr), FadeIn(z_line), FadeIn(gauge_grp), frac=1.00)

        # Beat 1: Stencil equation a_P u_i = a_W u_{i-1} + a_E u_{i+1}
        eq_st = MathTex(r"a_P \bar{u}_i = a_W \bar{u}_{i-1} + a_E \bar{u}_{i+1}", font_size=30, color=self.ink()).move_to([3.70, 1.72, 0.0])
        self.play_for_beat(1, Write(eq_st), frac=1.00)

        # Beat 2: West and east neighbor weights a_W, a_E
        eq_aw = MathTex(r"a_W = D + \frac{a}{2}", font_size=30, color=self.accent()).move_to([3.70, 0.90, 0.0])
        eq_ae = MathTex(r"a_E = D - \frac{a}{2}", font_size=30, color=self.accent_alt()).move_to([3.70, 0.12, 0.0])
        self.play_for_beat(2, Write(eq_aw), Write(eq_ae), frac=1.00)

        # Beat 3: Indicate minus sign inside a_E
        self.play_for_beat(3, Indicate(eq_ae, color=self.accent_alt()), frac=1.00)

        # Beat 4: Bottom cell Peclet cutoff equation
        eq_pe = VGroup(
            MathTex(r"\mathrm{Pe}_\Delta = \frac{a\,\Delta x}{k} \le 2", font_size=34, color=self.highlight()),
            MathTex(r"\iff", font_size=34, color=self.ink()),
            MathTex(r"a_E = D\!\left(1 - \frac{\mathrm{Pe}_\Delta}{2}\right) \ge 0", font_size=34, color=self.accent()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.28)
        self.play_for_beat(4, Write(eq_pe), frac=1.00)

        def build_pe_state(pe_cell, scheme="central", color=None):
            n = 12
            d = solve_conv_diff_fvm(n_cells=n, vel=pe_cell * n, k=1.0, scheme=scheme)
            col = color if color is not None else (ManimColor("#4ADE80") if pe_cell <= 2.0 else self.accent_alt())
            pts = [ax.c2p(0.0, 0.0)] + [ax.c2p(c, max(-0.34, min(1.14, u))) for c, u in zip(d["centers"], d["u"])] + [ax.c2p(1.0, 1.0)]
            segs = VGroup(*[Line(pts[i], pts[i + 1], color=col, stroke_width=3.6) for i in range(len(pts) - 1)])
            dots = VGroup(*[Dot(ax.c2p(c, max(-0.34, min(1.14, u))), radius=0.062, color=col) for c, u in zip(d["centers"], d["u"])])
            ex = DashedVMobject(ax.plot(lambda x: exact_conv_diff(x, pe_cell * n), x_range=[0.0, 1.0], color=self.ink(), stroke_width=2.2), num_dashes=30)
            nx = gx0 + (pe_cell / 6.0) * gw
            needle = Line([nx, gy - 0.5 * gh - 0.16, 0.0], [nx, gy + 0.5 * gh + 0.16, 0.0], color=col, stroke_width=5.2)
            ae_ratio = 1.0 - 0.5 * pe_cell
            sign_s = "+" if ae_ratio >= 0 else ""
            readout = MathTex(rf"\mathrm{{Pe}}_\Delta = {pe_cell:.1f},\;\; a_E/D = {sign_s}{ae_ratio:.2f}", font_size=28, color=col).move_to([3.70, -0.82, 0.0])
            return VGroup(segs, dots), ex, needle, readout

        # Beat 5: Safe regime Pe_Delta = 1.0 (a_E / D = +0.50, monotone)
        c_curve, ex_c, needle, r_tag = build_pe_state(1.0)
        self.play_for_beat(5, Create(ex_c), Create(c_curve), Create(needle), Write(r_tag), frac=1.00)

        # Beat 6: Exact threshold Pe_Delta = 2.0 (a_E / D = 0.00)
        c2, ex2, n2, r2 = build_pe_state(2.0, color=self.highlight())
        self.play_for_beat(6, Transform(ex_c, ex2), Transform(c_curve, c2), Transform(needle, n2), Transform(r_tag, r2), frac=1.00)

        # Beat 7: Cross threshold to Pe_Delta = 4.0 (a_E / D = -1.00) -> sharp negative wiggles!
        c4, ex4, n4, r4 = build_pe_state(4.0, color=self.accent_alt())
        self.play_for_beat(7, Transform(ex_c, ex4), Transform(c_curve, c4), Transform(needle, n4), Transform(r_tag, r4), frac=1.00)

        # Beat 8: Highlight negative weight warning badge
        warn_tag = self.make_text("Negative weight sparks zigzags", color=self.accent_alt()).scale(0.66).move_to([3.70, -1.62, 0.0])
        self.play_for_beat(8, FadeIn(warn_tag), frac=0.50)
        self.play_for_beat(8, Indicate(warn_tag, color=self.accent_alt()), frac=1.00)

        # Beat 9: Overlay calm cyan upwind curve at Pe_Delta = 4.0 -> zero wiggles!
        up4, _, _, _ = build_pe_state(4.0, scheme="upwind", color=self.accent())
        up_ok = self.make_text("Upwind keeps all weights > 0", color=self.accent()).scale(0.66).move_to([3.70, -1.62, 0.0])
        self.play_for_beat(9, Create(up4), Transform(warn_tag, up_ok), frac=1.00)

        # Beat 10: Clean handoff into Nonlinear Burgers Shock (s10)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(neg_band), FadeOut(fr), FadeOut(z_line), FadeOut(gauge_grp),
            FadeOut(ex_c), FadeOut(c_curve), FadeOut(up4), FadeOut(needle),
            FadeOut(eq_st), FadeOut(eq_aw), FadeOut(eq_ae), FadeOut(r_tag), FadeOut(warn_tag), FadeOut(eq_pe))


# ---------------------------------------------------------------------------
# Scene 10: Nonlinear Inviscid Burgers Wave Steepening into a Shock (12 beats)
# ---------------------------------------------------------------------------

class BurgersShockScene(SciVidScene):
    scene_id = "s10_burgers_shock"
    default_duration_s = 84.0

    def construct(self):
        from manim import (
            Arrow, Create, DashedLine, DashedVMobject, DOWN, FadeIn, FadeOut,
            Indicate, Line, ManimColor, MathTex, RIGHT, Transform, UP, VGroup, Write)

        headline = self.make_text("Faster crests catch slower troughs into shocks")
        headline.to_edge(UP, buff=0.38)

        ax, _, fr = _make_bar_axes(self, center=(-2.20, 0.02, 0.0), x_len=7.0, y_len=3.85, y_range=(-0.05, 1.25, 0.4))
        x0_l = self.make_math("0", color=self.ink()).next_to(ax.c2p(0.0, -0.05), DOWN, buff=0.12)
        x1_l = self.make_math("1", color=self.ink()).next_to(ax.c2p(1.0, -0.05), DOWN, buff=0.12)

        # Beat 0: Framed periodic channel axes
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr), FadeIn(x0_l), FadeIn(x1_l), frac=1.00)

        # Beat 1: Burgers conservation law at bottom
        eq_bg = VGroup(
            MathTex(r"\frac{\partial u}{\partial t} + \frac{\partial}{\partial x}\!\left(\frac{1}{2}u^2\right)", font_size=36, color=self.ink()),
            MathTex(r"=", font_size=36, color=self.ink()),
            MathTex(r"0", font_size=36, color=self.ink()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.30)
        self.play_for_beat(1, Write(eq_bg), frac=1.00)

        # Beat 2: Local characteristic speed dx/dt = f'(u) = u
        eq_spd = MathTex(r"\frac{dx}{dt} = f'(u) = u", font_size=36, color=self.highlight()).move_to([3.70, 1.65, 0.0])
        self.play_for_beat(2, Write(eq_spd), frac=1.00)

        # Precompute genuine Godunov FVM Burgers snapshots at t = 0.0, 0.20, 0.34, 0.58
        s0 = solve_burgers_periodic(n_cells=110, t_target=0.00)
        s1 = solve_burgers_periodic(n_cells=110, t_target=0.20)
        s2 = solve_burgers_periodic(n_cells=110, t_target=0.34)
        s3 = solve_burgers_periodic(n_cells=110, t_target=0.58)

        def wave_polyline(sim_dict, color):
            pts = [ax.c2p(x, u) for x, u in zip(sim_dict["centers"], sim_dict["u"])]
            return VGroup(*[Line(pts[i], pts[i + 1], color=color, stroke_width=4.0) for i in range(len(pts) - 1)])

        init_dashed = DashedVMobject(
            ax.plot(lambda x: 0.5 + 0.5 * math.sin(2.0 * math.pi * x), x_range=[0.0, 1.0], color=self.ink(), stroke_width=2.2),
            num_dashes=36)
        cur_wave = wave_polyline(s0, self.accent())
        t_lbl = MathTex(r"t = 0.00", font_size=32, color=self.accent()).move_to([3.70, 0.78, 0.0])

        # Beat 3: Smooth initial sine wave u_0(x)
        self.play_for_beat(3, Create(init_dashed), Create(cur_wave), Write(t_lbl), frac=1.00)

        # Beat 4: Fast speed arrow at tall crest (x=0.25, u=1.0) vs tiny arrow at trough (x=0.75, u=0.0)
        arr_fast = Arrow(ax.c2p(0.25, 1.08), ax.c2p(0.49, 1.08), buff=0.0, color=ManimColor("#4ADE80"), stroke_width=4.6)
        arr_slow = Arrow(ax.c2p(0.75, 0.12), ax.c2p(0.81, 0.12), buff=0.0, color=ManimColor("#4ADE80"), stroke_width=4.0)
        self.play_for_beat(4, Create(arr_fast), Create(arr_slow), frac=1.00)

        # Beat 5: Steepening wave at t = 0.20
        w1 = wave_polyline(s1, self.highlight())
        t1 = MathTex(r"t = 0.20", font_size=32, color=self.highlight()).move_to([3.70, 0.78, 0.0])
        self.play_for_beat(5, FadeOut(arr_fast), FadeOut(arr_slow), Transform(cur_wave, w1), Transform(t_lbl, t1), frac=1.00)

        # Beat 6: Breaking time formula t_b = -1 / min u_0'(x)
        eq_tb = MathTex(r"t_b = -\frac{1}{\min u_0'(x)}", font_size=32, color=self.ink()).move_to([3.70, -0.05, 0.0])
        self.play_for_beat(6, Write(eq_tb), frac=1.00)

        # Beat 7: Exact breaking time t_b = 1/pi ~ 0.32
        eq_tb_val = MathTex(r"t_b = \frac{1}{\pi} \approx 0.32", font_size=34, color=self.highlight()).move_to([3.70, -0.90, 0.0])
        self.play_for_beat(7, Write(eq_tb_val), frac=1.00)

        # Beat 8: Vertical shock forms at t = 0.34!
        w2 = wave_polyline(s2, self.accent_alt())
        t2 = MathTex(r"t = 0.34\;\;(\text{shock})", font_size=30, color=self.accent_alt()).move_to([3.70, 0.78, 0.0])
        shock_idx2 = int(np.argmax((s2["u"] - np.roll(s2["u"], -1)) / s2["dx"]))
        xs2 = float(s2["centers"][shock_idx2])
        s_line = DashedLine(ax.c2p(xs2, -0.05), ax.c2p(xs2, 1.25), color=self.highlight(), stroke_width=2.6)
        self.play_for_beat(8, Transform(cur_wave, w2), Transform(t_lbl, t2), Create(s_line), frac=1.00)

        # Beat 9: Classical derivative blows up at the cliff
        blow_tag = MathTex(r"\left|\frac{\partial u}{\partial x}\right| \to \infty", font_size=32, color=self.accent_alt()).move_to([3.70, -1.72, 0.0])
        self.play_for_beat(9, Write(blow_tag), frac=1.00)

        # Beat 10: Post-breaking FVM shock glides smoothly to t = 0.58 conserving exact mass!
        w3 = wave_polyline(s3, self.accent_alt())
        t3 = MathTex(r"t = 0.58", font_size=32, color=self.accent_alt()).move_to([3.70, 0.78, 0.0])
        shock_idx3 = int(np.argmax((s3["u"] - np.roll(s3["u"], -1)) / s3["dx"]))
        xs3 = float(s3["centers"][shock_idx3])
        s_line3 = DashedLine(ax.c2p(xs3, -0.05), ax.c2p(xs3, 1.25), color=self.highlight(), stroke_width=2.6)
        mass_ok = MathTex(rf"\int u\, dx = {s3['mass_end']:.3f}", font_size=32, color=ManimColor("#4ADE80")).move_to([3.70, -1.72, 0.0])
        self.play_for_beat(10, Transform(cur_wave, w3), Transform(t_lbl, t3), Transform(s_line, s_line3), Transform(blow_tag, mass_ok), frac=1.00)

        # Beat 11: Clean handoff into Part III (Rankine-Hugoniot Jump Law, s11)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr), FadeOut(x0_l), FadeOut(x1_l),
            FadeOut(init_dashed), FadeOut(cur_wave), FadeOut(s_line),
            FadeOut(eq_spd), FadeOut(t_lbl), FadeOut(eq_tb), FadeOut(eq_tb_val),
            FadeOut(blow_tag), FadeOut(eq_bg))
