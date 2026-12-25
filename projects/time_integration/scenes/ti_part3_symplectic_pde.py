"""Part III Manim scenes (s11 through s15): Splitting & IMEX, MOL Spectra, CFL & Dispersion, Parareal, Atlas & Recap."""

import math
import numpy as np

from scivid.manim_runner import SciVidScene
from ti_solvers import (
    _frame_axes,
    _legend_entry,
    _make_plot_axes,
    _math_legend_entry,
    advection_1d_step,
    bdf_boundary_locus,
    imex_advection_diffusion_1d,
    mol_heat_eigenvalues,
    mol_wave_eigenvalues,
    rk4_boundary_curve,
    run_parareal,
    strang_splitting_error_check,
    von_neumann_factor,
    work_precision_pareto,
)


# ---------------------------------------------------------------------------
# Scene 11: Lie-Trotter vs. Strang Operator Splitting & IMEX (11 beats)
# ---------------------------------------------------------------------------

class SplittingAndImexScene(SciVidScene):
    scene_id = "s11_splitting_and_imex"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Axes, Create, DashedVMobject, DOWN, FadeIn, FadeOut, Indicate,
            LEFT, Line, ManimColor, MathTex, Rectangle, RIGHT, RoundedRectangle,
            Transform, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Symmetric splitting and IMEX decouple mixed physics")
        headline.to_edge(UP, buff=0.36)

        # Left-top: visual Lie vs Strang step blocks
        def make_block(label, w, col):
            box = RoundedRectangle(corner_radius=0.08, width=w, height=0.72, fill_color=col, fill_opacity=0.38, stroke_color=col, stroke_width=2.2)
            txt = MathTex(label, font_size=26, color=self.ink()).move_to(box.get_center())
            return VGroup(box, txt)

        lie_row = VGroup(
            make_block(r"A(\Delta t)", 2.2, self.accent()),
            make_block(r"B(\Delta t)", 2.2, self.highlight()),
        ).arrange(RIGHT, buff=0.14).move_to([-3.25, 1.35, 0.0])
        lie_lbl = self.make_text("Lie-Trotter (order 1)", color=self.accent_alt()).scale(0.76).next_to(lie_row, UP, buff=0.14)

        strang_row = VGroup(
            make_block(r"A(\tfrac{\Delta t}{2})", 1.35, self.accent()),
            make_block(r"B(\Delta t)", 1.95, self.highlight()),
            make_block(r"A(\tfrac{\Delta t}{2})", 1.35, self.accent()),
        ).arrange(RIGHT, buff=0.10).move_to([-3.25, -0.55, 0.0])
        strang_lbl = self.make_text("Strang (order 2)", color=ManimColor("#4ADE80")).scale(0.76).next_to(strang_row, UP, buff=0.14)

        # Right framed plot: real log-log splitting error check from ti_solvers
        sp = strang_splitting_error_check(dts=(0.4, 0.2, 0.1, 0.05), t_end=1.6)
        ldts = np.log10(sp["dts"])
        ax_r = Axes(
            x_range=[-1.45, -0.25, 0.4], y_range=[-4.4, -0.4, 1.0],
            x_length=5.3, y_length=3.5,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([3.20, 0.20, 0.0])
        fr_r = _frame_axes(self, ax_r, (-1.45, -0.25), (-4.4, -0.4), 2.1)
        xr_lab = MathTex(r"\log \Delta t", font_size=30, color=self.ink()).next_to(fr_r, DOWN, buff=0.14)
        yr_lab = MathTex(r"\log \|e\|", font_size=30, color=self.ink()).next_to(fr_r, UP, buff=0.12)
        c_lie = ax_r.plot_line_graph(ldts, np.log10(sp["lie_errs"]), add_vertex_dots=True, line_color=self.accent_alt(), stroke_width=4.0)
        c_str = ax_r.plot_line_graph(ldts, np.log10(sp["strang_errs"]), add_vertex_dots=True, line_color=ManimColor("#4ADE80"), stroke_width=4.2)
        l_lie_t = MathTex(r"\text{Lie } \mathcal{O}(\Delta t)", font_size=26, color=self.accent_alt()).move_to(ax_r.c2p(-0.98, -0.92))
        l_str_t = MathTex(r"\text{Strang } \mathcal{O}(\Delta t^2)", font_size=26, color=ManimColor("#4ADE80")).move_to(ax_r.c2p(-0.88, -3.55))

        eq_bot = MathTex(
            r"e^{\Delta t(A+B)} = e^{\frac{\Delta t}{2}A}\, e^{\Delta t B}\, e^{\frac{\Delta t}{2}A} + \mathcal{O}(\Delta t^3)",
            font_size=34, color=self.ink()).to_edge(DOWN, buff=0.30)

        # IMEX 1D advection-diffusion panel for beats 8-9
        imex_data = imex_advection_diffusion_1d(n_grid=48, c=0.8, nu=0.015, t_end=0.36, dt=0.012)
        ax_im, _, fr_im = _make_plot_axes(
            self, center=(-2.85, 0.15, 0.0), x_len=6.1, y_len=3.5,
            x_range=(0.0, 1.0, 0.25), y_range=(-0.10, 1.15, 0.5))
        u0_pts = [ax_im.c2p(float(x), float(u)) for x, u in zip(imex_data["x"], imex_data["u0"])]
        uim_pts = [ax_im.c2p(float(x), float(u)) for x, u in zip(imex_data["x"], imex_data["u_imex"])]
        p_u0 = DashedVMobject(VMobject(color=self.ink(), stroke_width=2.4).set_points_as_corners(u0_pts), num_dashes=28)
        p_im = VMobject(color=self.accent(), stroke_width=4.2).set_points_as_corners(uim_pts)
        eq_imex = MathTex(r"\dot{y} = f_E(y) + f_I(y)", font_size=38, color=self.highlight()).move_to([3.30, 0.85, 0.0])
        imex_note = MathTex(r"\text{Explicit adv. + Implicit diff.}", font_size=28, color=self.accent()).move_to([3.30, -0.20, 0.0])

        # Beat 0 & 1: Headline + additive split A + B
        eq_ab = MathTex(r"\dot{y} = (A + B) y", font_size=38, color=self.highlight()).move_to([-3.25, 2.20, 0.0])
        self.play_for_beat(0, FadeIn(headline), total_beats=11, frac=1.00)
        self.play_for_beat(1, Write(eq_ab), total_beats=11, frac=1.00)

        # Beat 2 & 3: Lie-Trotter full A then full B
        self.play_for_beat(2, FadeIn(lie_lbl), FadeIn(lie_row), total_beats=11, frac=1.00)
        self.play_for_beat(3, Indicate(lie_row, color=self.accent_alt()), total_beats=11, frac=1.00)

        # Beat 4: Commutator [A, B] = AB - BA
        eq_comm = MathTex(r"[A, B] = AB - BA \neq 0", font_size=30, color=self.accent_alt()).move_to([-3.25, -1.70, 0.0])
        self.play_for_beat(4, Write(eq_comm), total_beats=11, frac=1.00)

        # Beat 5 & 6: Symmetric Strang half-full-half blocks + bottom Strang formula
        self.play_for_beat(5, FadeIn(strang_lbl), FadeIn(strang_row), total_beats=11, frac=1.00)
        self.play_for_beat(6, Write(eq_bot), total_beats=11, frac=1.00)

        # Beat 7: Real log-log convergence check proving Lie slope 1 vs Strang slope 2!
        self.play_for_beat(7, FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), Create(c_lie), FadeIn(l_lie_t), Create(c_str), FadeIn(l_str_t), total_beats=11, frac=1.00)

        # Beat 8 & 9: Swap to IMEX split f_E + f_I and 1D advection-diffusion pulse!
        self.play_for_beat(
            8,
            FadeOut(eq_ab), FadeOut(lie_lbl), FadeOut(lie_row), FadeOut(strang_lbl), FadeOut(strang_row),
            FadeOut(eq_comm), FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab),
            FadeOut(c_lie), FadeOut(l_lie_t), FadeOut(c_str), FadeOut(l_str_t),
            Write(eq_imex), Write(imex_note),
            total_beats=11, frac=1.00)
        self.play_for_beat(9, FadeIn(fr_im), Create(p_u0), Create(p_im), total_beats=11, frac=1.00)

        # Beat 10: Clean handoff into Method of Lines Spectrum (s12)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(eq_bot), FadeOut(eq_imex), FadeOut(imex_note),
            FadeOut(fr_im), FadeOut(p_u0), FadeOut(p_im))


# ---------------------------------------------------------------------------
# Scene 12: Method of Lines Spatial Spectrum Overlaid on RK4 & BDF2 Regions (11 beats)
# ---------------------------------------------------------------------------

class MethodOfLinesSpectrumScene(SciVidScene):
    scene_id = "s12_method_of_lines_spectrum"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Axes, Create, Dot, DOWN, FadeIn, FadeOut, Indicate, LEFT, Line,
            ManimColor, MathTex, Polygon, RIGHT, Transform, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Spatial grid eigenvalues must fit inside stability regions")
        headline.to_edge(UP, buff=0.36)

        # Left framed complex z-plane
        ax = Axes(
            x_range=[-4.8, 1.8, 1.0], y_range=[-3.5, 3.5, 1.0],
            x_length=6.4, y_length=4.1,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([-2.40, 0.12, 0.0])
        fr = _frame_axes(self, ax, (-4.8, 1.8), (-3.5, 3.5), 2.1)
        ax_re = Line(ax.c2p(-4.8, 0.0), ax.c2p(1.8, 0.0), color=self.ink(), stroke_width=1.2, stroke_opacity=0.45)
        ax_im = Line(ax.c2p(0.0, -3.5), ax.c2p(0.0, 3.5), color=self.ink(), stroke_width=1.2, stroke_opacity=0.45)
        re_lbl = MathTex(r"\operatorname{Re}\, z", font_size=30, color=self.ink()).next_to(fr, DOWN, buff=0.14)
        im_lbl = MathTex(r"\operatorname{Im}\, z", font_size=30, color=self.ink()).next_to(fr, LEFT, buff=0.14)

        # Stability boundaries: FE disk, RK4 contour, BDF2 loop
        fe_poly = Polygon(
            *[ax.c2p(-1.0 + math.cos(th), math.sin(th)) for th in np.linspace(0.0, 2.0 * math.pi, 90)],
            fill_color=self.accent_alt(), fill_opacity=0.16, stroke_color=self.accent_alt(), stroke_width=2.2)
        rk4_poly = Polygon(
            *[ax.c2p(px, py) for px, py in rk4_boundary_curve(200)],
            fill_color=ManimColor("#4ADE80"), fill_opacity=0.20, stroke_color=ManimColor("#4ADE80"), stroke_width=3.2)
        fe_lbl = MathTex(r"\text{FE}", font_size=24, color=self.accent_alt()).move_to(ax.c2p(-1.00, -0.52))
        rk4_lbl = MathTex(r"\text{RK4}", font_size=24, color=ManimColor("#4ADE80")).move_to(ax.c2p(-0.95, 1.85))
        _, b2x, b2y = bdf_boundary_locus(2, n_pts=200)
        b2_pts = [ax.c2p(max(-4.75, min(1.75, float(x))), max(-3.45, min(3.45, float(y)))) for x, y in zip(b2x, b2y)]
        bdf2_loop = VMobject(color=self.accent(), stroke_width=3.0).set_points_as_corners(b2_pts)

        # Real computed MOL eigenvalues
        h_re1, h_im1 = mol_heat_eigenvalues(n_grid=16, dx=0.25, alpha=0.04)
        h_re2, h_im2 = mol_heat_eigenvalues(n_grid=16, dx=0.125, alpha=0.04)
        dt_vis = 0.42
        heat_dots_coarse = VGroup(*[Dot(ax.c2p(max(-4.65, dt_vis * float(x)), 0.0), radius=0.068, color=self.highlight()) for x in h_re1])
        heat_dots_fine = VGroup(*[Dot(ax.c2p(max(-4.65, dt_vis * float(x)), 0.0), radius=0.068, color=self.accent_alt()) for x in h_re2])

        w_re, w_im = mol_wave_eigenvalues(n_grid=18, dx=0.12, c=0.65, scheme="central")
        wave_dots = VGroup(*[Dot(ax.c2p(0.0, max(-3.3, min(3.3, dt_vis * float(y)))), radius=0.070, color=ManimColor("#4ADE80")) for y in w_im])

        # Right panel equations & scaling rules
        eq_mol = MathTex(r"\dot{\mathbf{u}} = A_h \mathbf{u}", font_size=38, color=self.ink()).move_to([3.85, 1.75, 0.0])
        eq_zk = MathTex(r"z_k = \Delta t\, \lambda_k(A_h) \in \mathcal{S}", font_size=32, color=self.highlight()).move_to([3.85, 0.85, 0.0])
        eq_diff = MathTex(r"\text{Heat: }\Delta t \propto \Delta x^2", font_size=30, color=self.accent_alt()).move_to([3.85, -0.15, 0.0])
        eq_wave = MathTex(r"\text{Wave: }\Delta t \propto \Delta x", font_size=30, color=ManimColor("#4ADE80")).move_to([3.85, -0.95, 0.0])
        leg_bdf = _legend_entry(self, "BDF2 (stiff heat)", self.accent()).scale(0.80).move_to([3.85, -1.80, 0.0])
        leg_rk4 = _legend_entry(self, "RK4 (waves)", ManimColor("#4ADE80")).scale(0.80).next_to(leg_bdf, DOWN, buff=0.22, aligned_edge=LEFT)

        # Beat 0 & 1: Headline + Method of Lines system u_dot = A_h u
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr), FadeIn(ax_re), FadeIn(ax_im), FadeIn(re_lbl), FadeIn(im_lbl), total_beats=11, frac=1.00)
        self.play_for_beat(1, Write(eq_mol), total_beats=11, frac=1.00)

        # Beat 2, 3 & 4: Scaled grid eigenvalues z_k inside stability region S
        self.play_for_beat(2, Indicate(eq_mol, color=self.accent()), total_beats=11, frac=1.00)
        self.play_for_beat(3, Write(eq_zk), total_beats=11, frac=1.00)
        self.play_for_beat(4, Create(fe_poly), Create(rk4_poly), FadeIn(fe_lbl), FadeIn(rk4_lbl), total_beats=11, frac=1.00)

        # Beat 5 & 6: Heat diffusion eigenvalues on negative real axis shooting 4x left when dx halves!
        self.play_for_beat(5, FadeIn(heat_dots_coarse), Write(eq_diff), total_beats=11, frac=1.00)
        self.play_for_beat(6, Transform(heat_dots_coarse, heat_dots_fine), total_beats=11, frac=1.00)

        # Beat 7: Overlay BDF2 swallowing entire negative real axis
        self.play_for_beat(7, Create(bdf2_loop), FadeIn(leg_bdf), total_beats=11, frac=1.00)

        # Beat 8 & 9: Switch dots to central wave eigenvalues on imaginary axis -> inside RK4!
        self.play_for_beat(8, FadeOut(heat_dots_coarse), FadeIn(wave_dots), Write(eq_wave), total_beats=11, frac=1.00)
        self.play_for_beat(9, FadeIn(leg_rk4), Indicate(rk4_poly, color=ManimColor("#4ADE80")), total_beats=11, frac=1.00)

        # Beat 10: Clean handoff into Von Neumann CFL & Dispersion (s13)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr), FadeOut(ax_re), FadeOut(ax_im), FadeOut(re_lbl), FadeOut(im_lbl),
            FadeOut(fe_poly), FadeOut(rk4_poly), FadeOut(fe_lbl), FadeOut(rk4_lbl), FadeOut(bdf2_loop), FadeOut(wave_dots),
            FadeOut(eq_mol), FadeOut(eq_zk), FadeOut(eq_diff), FadeOut(eq_wave), FadeOut(leg_bdf), FadeOut(leg_rk4))


# ---------------------------------------------------------------------------
# Scene 13: Von Neumann |G(xi)|, CFL Wave Bound & Numerical Dispersion (12 beats)
# ---------------------------------------------------------------------------

class CflWaveDispersionScene(SciVidScene):
    scene_id = "s13_cfl_and_wave_dispersion"
    default_duration_s = 86.0

    def construct(self):
        from manim import (
            Axes, Circle, Create, DashedVMobject, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, Line, ManimColor, MathTex, RIGHT, Transform, UP,
            VGroup, VMobject, Write,
        )

        headline = self.make_text("Waves stay inside one stencil per step")
        headline.to_edge(UP, buff=0.36)

        # Left framed polar plot: G(xi) vs unit circle |G| = 1
        ax_g = Axes(
            x_range=[-1.55, 1.55, 0.5], y_range=[-1.55, 1.55, 0.5],
            x_length=4.5, y_length=4.1,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([-3.35, 0.15, 0.0])
        fr_g = _frame_axes(self, ax_g, (-1.55, 1.55), (-1.55, 1.55), 2.1)
        g_hdr = MathTex(r"\text{Von Neumann } G(\xi)", font_size=30, color=self.ink()).next_to(fr_g, UP, buff=0.12)
        unit_c = VMobject(color=self.highlight(), stroke_width=2.6).set_points_as_corners(
            [ax_g.c2p(math.cos(th), math.sin(th)) for th in np.linspace(0.0, 2.0 * math.pi, 120)])

        xis = np.linspace(0.0, 2.0 * math.pi, 160)
        g_up_ok, _, _ = von_neumann_factor("upwind", xis, cfl=0.65)
        g_up_bad, _, _ = von_neumann_factor("upwind", xis, cfl=1.22)
        g_lw_ok, _, _ = von_neumann_factor("lax_wendroff", xis, cfl=0.65)

        def g_loop(g_arr, col, sw=3.6):
            pts = [ax_g.c2p(max(-1.50, min(1.50, float(v.real))), max(-1.50, min(1.50, float(v.imag)))) for v in g_arr]
            return VMobject(color=col, stroke_width=sw).set_points_as_corners(pts)

        lp_up_ok = g_loop(g_up_ok, self.accent(), 3.8)
        lp_up_bad = g_loop(g_up_bad, self.accent_alt(), 3.8)
        lp_lw = g_loop(g_lw_ok, ManimColor("#4ADE80"), 3.8)

        # Right framed 1D wave pulse comparison from real advection_1d_step!
        n_pts = 96
        x_arr = np.linspace(0.0, 1.0, n_pts, endpoint=False)
        u0 = np.exp(-90.0 * ((x_arr - 0.30) ** 2))
        u_ex = advection_1d_step("exact", u0, cfl=0.65, n_steps=36)
        u_up = advection_1d_step("upwind", u0, cfl=0.65, n_steps=36)
        u_lw = advection_1d_step("lax_wendroff", u0, cfl=0.65, n_steps=36)
        u_bad = advection_1d_step("upwind", u0, cfl=1.22, n_steps=14)

        ax_w, _, fr_w = _make_plot_axes(
            self, center=(2.85, 0.15, 0.0), x_len=6.1, y_len=4.1,
            x_range=(0.0, 1.0, 0.25), y_range=(-0.38, 1.25, 0.5))
        w_hdr = self.make_text("1D Wave Advection", color=self.ink()).scale(0.84).next_to(fr_w, UP, buff=0.12)

        def wave_curve(u_arr, col, sw=3.6, dashed=False):
            pts = [ax_w.c2p(float(x), max(-0.34, min(1.22, float(u)))) for x, u in zip(x_arr, u_arr)]
            vm = VMobject(color=col, stroke_width=sw).set_points_as_corners(pts)
            return DashedVMobject(vm, num_dashes=36) if dashed else vm

        w_ex = wave_curve(u_ex, self.ink(), 2.8, dashed=True)
        w_up = wave_curve(u_up, self.accent(), 4.0)
        w_lw = wave_curve(u_lw, ManimColor("#4ADE80"), 4.0)
        w_bad = wave_curve(u_bad, self.accent_alt(), 3.6)

        eq_cfl = MathTex(r"\nu = \frac{c\,\Delta t}{\Delta x} \le 1, \qquad |G(\xi)| \le 1", font_size=36, color=self.highlight()).to_edge(DOWN, buff=0.30)
        disp_lbl = MathTex(r"\frac{c_{\mathrm{num}}}{c} = -\frac{\arg G(\xi)}{\nu\,\xi}", font_size=30, color=ManimColor("#4ADE80")).move_to(ax_w.c2p(0.28, 1.04))

        # Beat 0 & 1: Headline + Von Neumann polar frame + unit circle |G| = 1
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr_g), FadeIn(g_hdr), Create(unit_c), total_beats=12, frac=1.00)
        self.play_for_beat(1, Create(lp_up_ok), total_beats=12, frac=1.00)

        # Beat 2, 3 & 4: CFL formula + right 1D wave frame + exact pulse
        self.play_for_beat(2, Write(eq_cfl), total_beats=12, frac=1.00)
        self.play_for_beat(3, FadeIn(fr_w), FadeIn(w_hdr), Create(w_ex), total_beats=12, frac=1.00)
        self.play_for_beat(4, Indicate(eq_cfl, color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 5: CFL > 1 pops G(xi) outside unit circle & wave blows up!
        self.play_for_beat(5, Transform(lp_up_ok, lp_up_bad), Create(w_bad), total_beats=12, frac=1.00)

        # Beat 6 & 7: Restore CFL = 0.65 -> Upwind amplitude damping smears peak!
        lp_up_back = g_loop(g_up_ok, self.accent(), 3.8)
        self.play_for_beat(6, FadeOut(w_bad), Transform(lp_up_ok, lp_up_back), total_beats=12, frac=1.00)
        self.play_for_beat(7, Create(w_up), total_beats=12, frac=1.00)

        # Beat 8 & 9: Phase speed dispersion c_num / c -> Lax-Wendroff sharp peak + trailing ripples!
        self.play_for_beat(8, Write(disp_lbl), Create(lp_lw), total_beats=12, frac=1.00)
        self.play_for_beat(9, Create(w_lw), total_beats=12, frac=1.00)

        # Beat 10: Pulse comparison between Upwind damping & Lax-Wendroff dispersion
        self.play_for_beat(10, Indicate(w_up, color=self.accent()), Indicate(w_lw, color=ManimColor("#4ADE80")), total_beats=12, frac=1.00)

        # Beat 11: Clean handoff into Parareal Parallel-in-Time (s14)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_g), FadeOut(g_hdr), FadeOut(unit_c), FadeOut(lp_up_ok), FadeOut(lp_lw),
            FadeOut(fr_w), FadeOut(w_hdr), FadeOut(w_ex), FadeOut(w_up), FadeOut(w_lw),
            FadeOut(disp_lbl), FadeOut(eq_cfl))


# ---------------------------------------------------------------------------
# Scene 14: Parareal Parallel-in-Time Sweeps & Speedup Bound (12 beats)
# ---------------------------------------------------------------------------

class PararealParallelTimeScene(SciVidScene):
    scene_id = "s14_parareal_parallel_time"
    default_duration_s = 84.0

    def construct(self):
        from manim import (
            Create, DashedLine, DashedVMobject, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, Line, ManimColor, MathTex, Rectangle, RIGHT,
            Transform, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Coarse guesses and fine workers match in time")
        headline.to_edge(UP, buff=0.36)

        para = run_parareal(P=8, k_max=4, t_end=6.0, lam=-0.55, omega=1.35, coarse_sub=1, fine_sub=24)
        sl_t = para["slice_t"]

        # Left framed plot: [0, 6] sliced into P = 8 time intervals
        ax, _, fr = _make_plot_axes(
            self, center=(-2.35, 0.12, 0.0), x_len=6.8, y_len=3.7,
            x_range=(0.0, 6.0, 1.5), y_range=(-0.55, 1.15, 0.5))
        x_lab = MathTex(r"t \;\;(P = 8\text{ slices})", font_size=30, color=self.ink()).next_to(fr, DOWN, buff=0.14)
        y_lab = MathTex("U(t)", font_size=32, color=self.ink()).next_to(fr, UP, buff=0.12)

        slice_lines = VGroup(*[
            DashedLine(ax.c2p(float(tv), -0.55), ax.c2p(float(tv), 1.15), color=ManimColor("#4A607D"), stroke_width=1.2)
            for tv in sl_t[1:-1]
        ])

        fine_ref_c = DashedVMobject(
            VMobject(color=self.ink(), stroke_width=2.6).set_points_as_corners(
                [ax.c2p(float(t), float(y)) for t, y in zip(para["fine_t"], para["fine_y"][:, 0])]),
            num_dashes=42)

        def iter_curve(k_idx, col, sw=4.0):
            nodes = para["nodes_by_iter"][k_idx][:, 0]
            segs = VGroup(*[
                Line(ax.c2p(float(sl_t[n]), float(nodes[n])),
                     ax.c2p(float(sl_t[n + 1]), float(nodes[n + 1])),
                     color=col, stroke_width=sw)
                for n in range(para["P"])
            ])
            dots = VGroup(*[Dot(ax.c2p(float(sl_t[n]), float(nodes[n])), radius=0.075, color=col) for n in range(para["P"] + 1)])
            return VGroup(segs, dots)

        k0_grp = iter_curve(0, self.accent_alt(), 3.6)
        k1_grp = iter_curve(1, self.highlight(), 3.8)
        k2_grp = iter_curve(2, self.accent(), 4.0)
        k3_grp = iter_curve(3, ManimColor("#4ADE80"), 4.2)

        # Parallel fine worker curves from k = 0 showing boundary jumps!
        f_slices_k0 = VGroup()
        for ts_seg, ys_seg in para["fine_slices_by_iter"][0]:
            pts = [ax.c2p(float(t), max(-0.52, min(1.12, float(y)))) for t, y in zip(ts_seg, ys_seg[:, 0])]
            f_slices_k0.add(VMobject(color=self.accent(), stroke_width=3.2).set_points_as_corners(pts))

        # Right panel: Error decay per sweep (LaTeX scientific notation) + Speedup bound
        def _fmt_sci_tex(val):
            mant, exp_s = f"{float(val):.2e}".split("e")
            return rf"{mant} \times 10^{{{int(exp_s)}}}"

        err_hdr = self.make_text("Sweep Error", color=self.ink()).scale(0.84).move_to([3.95, 1.80, 0.0])
        err_rows = VGroup()
        cols_e = [self.accent_alt(), self.highlight(), self.accent(), ManimColor("#4ADE80")]
        for idx in range(4):
            ev = float(para["err_by_iter"][idx])
            row = MathTex(rf"k = {idx}:\;\; {_fmt_sci_tex(ev)}", font_size=28, color=cols_e[idx])
            err_rows.add(row)
        err_rows.arrange(DOWN, aligned_edge=LEFT, buff=0.28).move_to([3.95, 0.45, 0.0])

        eq_spd = MathTex(r"S(P, K) < \frac{P}{K}", font_size=34, color=self.highlight()).move_to([3.95, -1.40, 0.0])
        eq_para = MathTex(
            r"U_n^{k+1} = \mathcal{G}(U_{n-1}^{k+1}) + \mathcal{F}(U_{n-1}^k) - \mathcal{G}(U_{n-1}^k)",
            font_size=34, color=self.ink()).to_edge(DOWN, buff=0.30)

        # Beat 0 & 1: Headline + framed P=8 time slices + dashed fine reference
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr), FadeIn(x_lab), FadeIn(y_lab), Create(fine_ref_c), total_beats=12, frac=1.00)
        self.play_for_beat(1, FadeIn(slice_lines), total_beats=12, frac=1.00)

        # Beat 2: Coarse serial initialization k = 0
        self.play_for_beat(2, Create(k0_grp), FadeIn(err_hdr), FadeIn(err_rows[0]), total_beats=12, frac=1.00)

        # Beat 3 & 4: Parallel fine solves F across all 8 slices simultaneously showing jumps!
        self.play_for_beat(3, Create(f_slices_k0), total_beats=12, frac=1.00)
        self.play_for_beat(4, Indicate(f_slices_k0, color=self.accent()), total_beats=12, frac=1.00)

        # Beat 5 & 6: Parareal predictor-corrector equation
        self.play_for_beat(5, Write(eq_para), total_beats=12, frac=1.00)
        self.play_for_beat(6, Indicate(eq_para, color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 7 & 8: Watch sweeps k = 1 -> k = 2 -> k = 3 lock straight onto exact fine curve!
        self.play_for_beat(7, FadeOut(f_slices_k0), Transform(k0_grp, k1_grp), FadeIn(err_rows[1]), total_beats=12, frac=0.50)
        self.play_for_beat(7, Transform(k0_grp, k2_grp), FadeIn(err_rows[2]), total_beats=12, frac=1.00)
        self.play_for_beat(8, Transform(k0_grp, k3_grp), FadeIn(err_rows[3]), total_beats=12, frac=1.00)

        # Beat 9 & 10: Speedup bound S(P, K) < P / K
        self.play_for_beat(9, Write(eq_spd), total_beats=12, frac=1.00)
        self.play_for_beat(10, Indicate(eq_spd, color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 11: Smooth handoff into Work-Precision Atlas & Recap (s15)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr), FadeOut(x_lab), FadeOut(y_lab),
            FadeOut(slice_lines), FadeOut(fine_ref_c), FadeOut(k0_grp),
            FadeOut(err_hdr), FadeOut(err_rows), FadeOut(eq_spd), FadeOut(eq_para))


# ---------------------------------------------------------------------------
# Scene 15: Work-Precision Pareto Front, 6-Stage Roadmap & URL-Free Closing (10 beats)
# ---------------------------------------------------------------------------

class AtlasAndRecapScene(SciVidScene):
    scene_id = "s15_atlas_and_recap"
    default_duration_s = 68.0

    def construct(self):
        from manim import (
            Axes, Create, DOWN, FadeIn, FadeOut, Indicate, LEFT, Line,
            ManimColor, MathTex, RIGHT, RoundedRectangle, UP, VGroup,
        )

        headline = self.make_text("Match your time stepper to the physics regime")
        headline.to_edge(UP, buff=0.36)

        # Part A (Beats 0..2): Real Work-Precision Pareto Front from work_precision_pareto()
        pareto = work_precision_pareto()
        ax = Axes(
            x_range=[0.8, 2.35, 0.5], y_range=[-8.2, -0.4, 2.0],
            x_length=6.6, y_length=3.9,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([-2.05, -0.02, 0.0])
        fr = _frame_axes(self, ax, (0.8, 2.35), (-8.2, -0.4), 2.1)
        x_lab = MathTex(r"\log_{10} W \;\;(\text{work})", font_size=30, color=self.ink()).next_to(fr, DOWN, buff=0.14)
        y_lab = MathTex(r"\log_{10} \|e(T)\|", font_size=30, color=self.ink()).rotate(math.pi / 2.0).next_to(fr, LEFT, buff=0.18)

        p_specs = [
            ("fe", "Forward Euler", self.accent_alt()),
            ("rk2", "Midpoint RK2", self.highlight()),
            ("bdf2", "BDF2 (stiff)", self.accent()),
            ("radau2", "Radau IIA", ManimColor("#C084FC")),
            ("rk4", "Classical RK4", ManimColor("#4ADE80")),
        ]
        p_curves = VGroup()
        p_legs = VGroup()
        for key, label, col in p_specs:
            w_arr, e_arr = pareto[key]
            lx = np.clip(np.log10(w_arr), 0.85, 2.30)
            ly = np.clip(np.log10(e_arr), -8.0, -0.5)
            p_curves.add(ax.plot_line_graph(lx, ly, add_vertex_dots=True, line_color=col, stroke_width=3.8))
            p_legs.add(_legend_entry(self, label, col).scale(0.84))
        p_legs.arrange(DOWN, aligned_edge=LEFT, buff=0.28).move_to([3.95, 0.10, 0.0])

        # Beat 0 & 1: Headline + real Pareto curves
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr), FadeIn(x_lab), FadeIn(y_lab), total_beats=10, frac=1.00)
        self.play_for_beat(1, Create(p_curves), FadeIn(p_legs), total_beats=10, frac=1.00)

        # Beat 2: Highlight RK4 & Radau IIA near bottom-left Pareto frontier
        self.play_for_beat(2, Indicate(p_curves[4], color=ManimColor("#4ADE80")), Indicate(p_curves[3], color=ManimColor("#C084FC")), total_beats=10, frac=1.00)

        # Part B (Beats 3..9): Clean 6-Stage Time Integration Roadmap + URL-Free Closing Card!
        stage_specs = [
            ("1. Error & Stability", self.accent()),
            ("2. Explicit & Adaptive RK", self.highlight()),
            ("3. Stiff & Implicit", self.accent_alt()),
            ("4. Symplectic & Splitting", ManimColor("#4ADE80")),
            ("5. PDEs & Parareal", self.accent()),
            ("6. Method Atlas", self.highlight()),
        ]
        cards = VGroup()
        borders = []
        xs_c = [-4.30, 0.0, 4.30]
        ys_c = [1.45, -0.15]
        for idx, (st_title, col) in enumerate(stage_specs):
            r = idx // 3
            c = idx % 3
            box = RoundedRectangle(
                corner_radius=0.14, width=4.05, height=1.25,
                fill_color=ManimColor("#161D2B"), fill_opacity=0.95,
                stroke_color=ManimColor("#3A4760"), stroke_width=2.0).move_to([xs_c[c], ys_c[r], 0.0])
            txt = self.make_text(st_title, color=col).scale(0.66).move_to(box.get_center())
            borders.append((box, col))
            cards.add(VGroup(box, txt))

        cta_box = RoundedRectangle(
            corner_radius=0.14, width=11.4, height=1.02,
            fill_color=ManimColor("#141E30"), fill_opacity=0.95,
            stroke_color=self.highlight(), stroke_width=2.6).move_to([0.0, -1.78, 0.0])
        cta_txt = self.make_text("Hands-on Time Integration Studio (36 Slides, 17 Labs)", color=self.highlight()).scale(0.88).move_to(cta_box.get_center())
        footer = self.make_text("Hands-on studio and open-source code linked below", color=self.accent()).scale(0.88).move_to([0.0, -2.92, 0.0])

        # Beat 3: Swap Pareto chart -> 6-stage roadmap grid, then highlight Stages 1-2 (split frac avoids parent+child clash)
        self.play_for_beat(
            3,
            FadeOut(fr), FadeOut(x_lab), FadeOut(y_lab), FadeOut(p_curves), FadeOut(p_legs),
            FadeIn(cards),
            total_beats=10, frac=0.50)
        self.play_for_beat(
            3,
            borders[0][0].animate.set_stroke(borders[0][1], width=3.8),
            borders[1][0].animate.set_stroke(borders[1][1], width=3.8),
            total_beats=10, frac=1.00)

        # Beat 4: Highlight Stage 3 (Stiff & Implicit)
        self.play_for_beat(
            4,
            borders[0][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            borders[1][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            borders[2][0].animate.set_stroke(borders[2][1], width=3.8),
            total_beats=10, frac=1.00)

        # Beat 5: Highlight Stage 4 (Symplectic & Splitting)
        self.play_for_beat(
            5,
            borders[2][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            borders[3][0].animate.set_stroke(borders[3][1], width=3.8),
            total_beats=10, frac=1.00)

        # Beat 6: Highlight Stage 5 (PDEs & Parareal)
        self.play_for_beat(
            6,
            borders[3][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            borders[4][0].animate.set_stroke(borders[4][1], width=3.8),
            total_beats=10, frac=1.00)

        # Beat 7: Highlight Stage 6 (Method Atlas) + reveal gold Studio banner
        self.play_for_beat(
            7,
            borders[4][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            borders[5][0].animate.set_stroke(borders[5][1], width=3.8),
            FadeIn(cta_box), FadeIn(cta_txt),
            total_beats=10, frac=1.00)

        # Beat 8: Reset Stage 6 border & reveal clean URL-free footer pointing below
        self.play_for_beat(
            8,
            borders[5][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            FadeIn(footer),
            total_beats=10, frac=1.00)

        # Beat 9: Calm hold through warm sign-off then smooth fade out
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(cards), FadeOut(cta_box), FadeOut(cta_txt), FadeOut(footer))
