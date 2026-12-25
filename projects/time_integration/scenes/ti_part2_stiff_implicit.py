"""Part II Manim scenes (s06 through s10): Stiffness, A vs L Stability, BDF Barrier, Implicit RK & 3D Verlet."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from ti_solvers import (
    BDF_WEDGE_DEG,
    HamiltonianIntegrator,
    _frame_axes,
    _legend_entry,
    _make_cube_wireframe,
    _make_plot_axes,
    _math_legend_entry,
    backward_euler,
    bdf_boundary_locus,
    bdf_zero_stability_roots,
    crank_nicolson,
    curtiss_hirschfelder_system,
    forward_euler,
    stability_function,
    stiff_two_scale_system,
)


# ---------------------------------------------------------------------------
# Scene 06: The Stiffness Problem & Explicit Blow-up (11 beats)
# ---------------------------------------------------------------------------

class StiffnessProblemScene(SciVidScene):
    scene_id = "s06_stiffness_problem"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Create, Dot, DOWN, FadeIn, FadeOut, Indicate, LEFT, Line,
            ManimColor, MathTex, RIGHT, UP, VGroup, Write,
        )

        headline = self.make_text("One fast hidden mode traps explicit solvers")
        headline.to_edge(UP, buff=0.36)

        sys = stiff_two_scale_system(lam_fast=50.0, lam_slow=1.0)
        fe_bad = forward_euler(sys["f"], sys["y0"], 0.0, 0.70, 0.05)
        be_ok = backward_euler(sys["f"], sys["y0"], 0.0, 1.40, 0.20, jac=sys["jac"])

        ax, _, fr = _make_plot_axes(
            self, center=(-2.15, 0.08, 0.0), x_len=6.8, y_len=3.8,
            x_range=(0.0, 1.40, 0.35), y_range=(-1.6, 2.35, 1.0))
        x_lab = MathTex("t", font_size=34, color=self.ink()).next_to(fr, DOWN, buff=0.14)
        y_lab = MathTex("y_1(t)", font_size=34, color=self.ink()).next_to(fr, UP, buff=0.12)

        ex_c = ax.plot(lambda t: float(sys["exact"](t)[0]), x_range=[0.0, 1.40], color=self.ink(), stroke_width=3.6)
        slow_c = ax.plot(lambda t: math.exp(-t), x_range=[0.0, 1.40], color=self.accent(), stroke_width=2.4)

        # Clipped Forward Euler blow-up path
        fe_pts = []
        for tv, yv in zip(fe_bad["t"], fe_bad["y"][:, 0]):
            y_clip = max(-1.55, min(2.30, float(yv)))
            fe_pts.append(ax.c2p(float(tv), y_clip))
            if abs(float(yv)) > 2.4:
                break
        fe_segs = VGroup(*[Line(fe_pts[k], fe_pts[k + 1], color=self.accent_alt(), stroke_width=3.8) for k in range(len(fe_pts) - 1)])

        # Calm Backward Euler path at 4x larger step dt = 0.20
        be_segs = VGroup(*[
            Line(ax.c2p(float(be_ok["t"][k]), float(be_ok["y"][k, 0])),
                 ax.c2p(float(be_ok["t"][k + 1]), float(be_ok["y"][k + 1, 0])),
                 color=ManimColor("#4ADE80"), stroke_width=4.2)
            for k in range(len(be_ok["t"]) - 1)
        ])
        be_dots = VGroup(*[Dot(ax.c2p(float(tv), float(yv)), radius=0.085, color=ManimColor("#4ADE80")) for tv, yv in zip(be_ok["t"], be_ok["y"][:, 0])])

        # Right panel readouts
        eq_lam = MathTex(r"\lambda_{\min} = -1,\quad \lambda_{\max} = -50", font_size=28, color=self.accent()).move_to([3.95, 1.55, 0.0])
        eq_kap = MathTex(r"\kappa_s = \frac{|\lambda_{\max}|}{|\lambda_{\min}|} = 50", font_size=34, color=self.highlight()).move_to([3.95, 0.65, 0.0])
        eq_stab = MathTex(r"\Delta t_{\text{stab}} = \frac{2}{|\lambda_{\max}|} = 0.04", font_size=28, color=self.accent_alt()).move_to([3.95, -0.35, 0.0])
        leg_fe = _legend_entry(self, "FE (dt = 0.05)", self.accent_alt()).scale(0.84).move_to([3.95, -1.25, 0.0])
        leg_be = _legend_entry(self, "BE (dt = 0.20)", ManimColor("#4ADE80")).scale(0.84).next_to(leg_fe, DOWN, buff=0.26, aligned_edge=LEFT)
        eq_bot = MathTex(r"\Delta t_{\text{stab}} \ll \Delta t_{\text{acc}}", font_size=38, color=self.highlight()).to_edge(DOWN, buff=0.32)

        # Beat 0 & 1: Headline + framed plot + two-scale eigenvalues
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr), FadeIn(x_lab), FadeIn(y_lab), total_beats=11, frac=1.00)
        self.play_for_beat(1, Write(eq_lam), total_beats=11, frac=1.00)

        # Beat 2: Stiffness ratio kappa_s
        self.play_for_beat(2, Write(eq_kap), total_beats=11, frac=1.00)

        # Beat 3 & 4: Exact curve with rapid drop + calm slow tail
        self.play_for_beat(3, Create(ex_c), total_beats=11, frac=1.00)
        self.play_for_beat(4, Create(slow_c), total_beats=11, frac=1.00)

        # Beat 5 & 6: Forward Euler at dt = 0.05 (z = -2.5) blows up wildly!
        self.play_for_beat(5, Create(fe_segs), FadeIn(leg_fe), total_beats=11, frac=1.00)
        self.play_for_beat(6, Indicate(fe_segs, color=self.accent_alt()), total_beats=11, frac=1.00)

        # Beat 7 & 8: Stability step limit vs accuracy step limit
        self.play_for_beat(7, Write(eq_stab), total_beats=11, frac=1.00)
        self.play_for_beat(8, Write(eq_bot), total_beats=11, frac=1.00)

        # Beat 9: Implicit Backward Euler glides cleanly at dt = 0.20!
        self.play_for_beat(9, Create(be_segs), FadeIn(be_dots), FadeIn(leg_be), total_beats=11, frac=1.00)

        # Beat 10: Smooth handoff into A-stability vs L-stability (s07)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr), FadeOut(x_lab), FadeOut(y_lab),
            FadeOut(ex_c), FadeOut(slow_c), FadeOut(fe_segs), FadeOut(be_segs), FadeOut(be_dots),
            FadeOut(eq_lam), FadeOut(eq_kap), FadeOut(eq_stab), FadeOut(leg_fe), FadeOut(leg_be), FadeOut(eq_bot))


# ---------------------------------------------------------------------------
# Scene 07: A-Stability (Crank-Nicolson Ringing) vs. L-Stability (Backward Euler) (11 beats)
# ---------------------------------------------------------------------------

class AAndLStabilityScene(SciVidScene):
    scene_id = "s07_a_and_l_stability"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Create, DashedLine, Dot, DOWN, FadeIn, FadeOut, Indicate, LEFT,
            Line, ManimColor, MathTex, RIGHT, UP, VGroup, Write,
        )

        headline = self.make_text("L-stability damps stiff spikes without ringing")
        headline.to_edge(UP, buff=0.36)

        ch = curtiss_hirschfelder_system(lam=40.0)
        dt_ch = 0.24
        cn_sol = crank_nicolson(ch["f"], ch["y0"], 0.0, 2.40, dt_ch, jac=ch["jac"])
        be_sol = backward_euler(ch["f"], ch["y0"], 0.0, 2.40, dt_ch, jac=ch["jac"])

        # Left framed plot: Curtiss-Hirschfelder stiff jump solved by CN vs BE
        ax_l, _, fr_l = _make_plot_axes(
            self, center=(-3.25, 0.12, 0.0), x_len=5.5, y_len=3.6,
            x_range=(0.0, 2.40, 0.6), y_range=(-1.35, 2.25, 1.0))
        xl_lab = MathTex("t", font_size=32, color=self.ink()).next_to(fr_l, DOWN, buff=0.14)
        yl_lab = MathTex("y(t)", font_size=32, color=self.ink()).next_to(fr_l, UP, buff=0.12)
        ex_c = ax_l.plot(ch["exact"], x_range=[0.0, 2.40], color=self.ink(), stroke_width=3.2)

        cn_segs = VGroup(*[
            Line(ax_l.c2p(float(cn_sol["t"][k]), float(cn_sol["y"][k])),
                 ax_l.c2p(float(cn_sol["t"][k + 1]), float(cn_sol["y"][k + 1])),
                 color=self.accent_alt(), stroke_width=3.8)
            for k in range(len(cn_sol["t"]) - 1)
        ])
        cn_dots = VGroup(*[Dot(ax_l.c2p(float(tv), float(yv)), radius=0.068, color=self.accent_alt()) for tv, yv in zip(cn_sol["t"], cn_sol["y"])])

        be_segs = VGroup(*[
            Line(ax_l.c2p(float(be_sol["t"][k]), float(be_sol["y"][k])),
                 ax_l.c2p(float(be_sol["t"][k + 1]), float(be_sol["y"][k + 1])),
                 color=ManimColor("#4ADE80"), stroke_width=4.0)
            for k in range(len(be_sol["t"]) - 1)
        ])
        be_dots = VGroup(*[Dot(ax_l.c2p(float(tv), float(yv)), radius=0.070, color=ManimColor("#4ADE80")) for tv, yv in zip(be_sol["t"], be_sol["y"])])

        # Right framed plot: |R(x)| along negative real axis x in [-20, 0]
        ax_r, _, fr_r = _make_plot_axes(
            self, center=(3.35, 0.12, 0.0), x_len=5.4, y_len=3.6,
            x_range=(-20.0, 0.0, 5.0), y_range=(-0.08, 1.25, 0.5))
        xr_lab = MathTex(r"\operatorname{Re}\, z", font_size=32, color=self.ink()).next_to(fr_r, DOWN, buff=0.14)
        yr_lab = MathTex(r"|R(z)|", font_size=32, color=self.ink()).next_to(fr_r, UP, buff=0.12)
        one_line = DashedLine(ax_r.c2p(-20.0, 1.0), ax_r.c2p(0.0, 1.0), color=self.highlight(), stroke_width=1.8, stroke_opacity=0.65)
        cn_gain = ax_r.plot(lambda x: abs(stability_function("cn", complex(x, 0.0))), x_range=[-20.0, 0.0], color=self.accent_alt(), stroke_width=4.0)
        be_gain = ax_r.plot(lambda x: abs(stability_function("be", complex(x, 0.0))), x_range=[-20.0, 0.0], color=ManimColor("#4ADE80"), stroke_width=4.0)
        cn_lbl = MathTex(r"\text{CN: } R(-\infty) = -1", font_size=26, color=self.accent_alt()).move_to(ax_r.c2p(-11.5, 1.12))
        be_lbl = MathTex(r"\text{BE: } R(-\infty) = 0", font_size=26, color=ManimColor("#4ADE80")).move_to(ax_r.c2p(-11.5, 0.28))

        eq_lstab = MathTex(r"\text{L-stable: A-stable and } \lim_{\operatorname{Re}\,z \to -\infty} R(z) = 0", font_size=34, color=self.highlight()).to_edge(DOWN, buff=0.30)

        # Beat 0 & 1: Headline + both frames + A-stable line |R| = 1
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), Create(one_line), total_beats=11, frac=1.00)
        self.play_for_beat(1, FadeIn(fr_l), FadeIn(xl_lab), FadeIn(yl_lab), Create(ex_c), total_beats=11, frac=1.00)

        # Beat 2 & 3: Crank-Nicolson gain |R(z)| climbs back to 1 as Re(z) -> -inf
        self.play_for_beat(2, Create(cn_gain), total_beats=11, frac=1.00)
        self.play_for_beat(3, FadeIn(cn_lbl), total_beats=11, frac=1.00)

        # Beat 4, 5 & 6: Crank-Nicolson rings with sign-flipping zigzags on stiff spike!
        self.play_for_beat(4, Create(cn_segs), FadeIn(cn_dots), total_beats=11, frac=1.00)
        self.play_for_beat(5, Indicate(cn_segs, color=self.accent_alt()), total_beats=11, frac=1.00)
        self.play_for_beat(6, Indicate(cn_lbl, color=self.accent_alt()), total_beats=11, frac=1.00)

        # Beat 7 & 8: Backward Euler gain drops to 0 -> L-stability definition!
        self.play_for_beat(7, Create(be_gain), FadeIn(be_lbl), total_beats=11, frac=1.00)
        self.play_for_beat(8, Write(eq_lstab), total_beats=11, frac=1.00)

        # Beat 9: Backward Euler damps spike in one step and tracks cos(t) smoothly!
        self.play_for_beat(9, Create(be_segs), FadeIn(be_dots), total_beats=11, frac=1.00)

        # Beat 10: Clean handoff into Linear Multistep & BDF Barrier (s08)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_l), FadeOut(xl_lab), FadeOut(yl_lab),
            FadeOut(ex_c), FadeOut(cn_segs), FadeOut(cn_dots), FadeOut(be_segs), FadeOut(be_dots),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab), FadeOut(one_line),
            FadeOut(cn_gain), FadeOut(be_gain), FadeOut(cn_lbl), FadeOut(be_lbl), FadeOut(eq_lstab))


# ---------------------------------------------------------------------------
# Scene 08: Linear Multistep Root Condition, BDF1-6 Wedges & Dahlquist Barrier (12 beats)
# ---------------------------------------------------------------------------

class MultistepBdfBarrierScene(SciVidScene):
    scene_id = "s08_multistep_bdf_barrier"
    default_duration_s = 86.0

    def construct(self):
        from manim import (
            Axes, Circle, Create, DashedLine, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, Line, ManimColor, MathTex, RIGHT, Transform, UP,
            VGroup, VMobject, Write,
        )

        headline = self.make_text("Multistep stability hits Dahlquist's order-two barrier")
        headline.to_edge(UP, buff=0.36)

        eq_lmm = MathTex(
            r"\sum_{j=0}^{k} \alpha_j y_{n+j} = \Delta t \sum_{j=0}^{k} \beta_j f_{n+j}",
            font_size=36, color=self.ink()).to_edge(DOWN, buff=0.30)

        # Left framed plot A: Unit circle for zero-stability roots rho(zeta) = 0
        ax_z = Axes(
            x_range=[-1.5, 1.5, 0.5], y_range=[-1.5, 1.5, 0.5],
            x_length=4.4, y_length=4.4,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([-3.30, 0.15, 0.0])
        fr_z = _frame_axes(self, ax_z, (-1.5, 1.5), (-1.5, 1.5), 2.0)
        z_unit = Circle(radius=ax_z.x_length / 3.0, color=self.highlight(), stroke_width=2.6).move_to(ax_z.c2p(0.0, 0.0))
        z_lbl = MathTex(r"|\zeta| \le 1", font_size=32, color=self.highlight()).next_to(fr_z, UP, buff=0.12)

        roots_bdf2, _, _ = bdf_zero_stability_roots(2)
        roots_bdf7, _, _ = bdf_zero_stability_roots(7)
        dots_b2 = VGroup(*[Dot(ax_z.c2p(r.real, r.imag), radius=0.095, color=ManimColor("#4ADE80")) for r in roots_bdf2])
        dots_b7 = VGroup(*[
            Dot(ax_z.c2p(max(-1.42, min(1.42, r.real)), max(-1.42, min(1.42, r.imag))),
                radius=0.085, color=self.accent_alt() if abs(r) > 1.001 else self.accent())
            for r in roots_bdf7
        ])

        # Right framed plot: Complex z-plane showing real BDF1-BDF6 stability boundary curves!
        ax_b = Axes(
            x_range=[-5.5, 9.5, 3.0], y_range=[-7.5, 7.5, 3.0],
            x_length=5.8, y_length=4.4,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([2.85, 0.15, 0.0])
        fr_b = _frame_axes(self, ax_b, (-5.5, 9.5), (-7.5, 7.5), 2.1)
        b_re = Line(ax_b.c2p(-5.5, 0.0), ax_b.c2p(9.5, 0.0), color=self.ink(), stroke_width=1.2, stroke_opacity=0.45)
        b_im = Line(ax_b.c2p(0.0, -7.5), ax_b.c2p(0.0, 7.5), color=self.ink(), stroke_width=1.2, stroke_opacity=0.45)
        b_hdr = MathTex(r"\text{BDF1--6 Boundary Curves } z(\theta)", font_size=30, color=self.ink()).next_to(fr_b, UP, buff=0.12)

        bdf_colors = {
            1: ManimColor("#4ADE80"),
            2: self.accent(),
            3: self.highlight(),
            4: ManimColor("#F59E0B"),
            5: ManimColor("#FB7185"),
            6: self.accent_alt(),
        }
        bdf_curves = {}
        for k in range(1, 7):
            _, rx, iy = bdf_boundary_locus(k, n_pts=240)
            pts = [ax_b.c2p(max(-5.45, min(9.45, float(x))), max(-7.45, min(7.45, float(y)))) for x, y in zip(rx, iy)]
            vm = VMobject(color=bdf_colors[k], stroke_width=3.2 if k in (2, 6) else 2.2)
            vm.set_points_as_corners(pts)
            bdf_curves[k] = vm

        # BDF6 A(alpha) wedge rays at alpha = 17.84 deg on left half-plane
        ang6 = math.radians(BDF_WEDGE_DEG[6])
        w_top = DashedLine(ax_b.c2p(0.0, 0.0), ax_b.c2p(-5.4, 5.4 * math.tan(ang6)), color=self.accent_alt(), stroke_width=2.6)
        w_bot = DashedLine(ax_b.c2p(0.0, 0.0), ax_b.c2p(-5.4, -5.4 * math.tan(ang6)), color=self.accent_alt(), stroke_width=2.6)
        barrier_tag = MathTex(r"\text{A-stable LMM} \;\Rightarrow\; p \le 2", font_size=32, color=self.highlight()).move_to([-3.30, -1.78, 0.0])

        # Beat 0 & 1: Headline + LMM equation
        self.play_for_beat(0, FadeIn(headline), Write(eq_lmm), total_beats=12, frac=1.00)
        self.play_for_beat(1, Indicate(eq_lmm, color=self.accent()), total_beats=12, frac=1.00)

        # Beat 2, 3 & 4: Zero-stability unit circle & BDF2 safe roots inside |zeta| <= 1
        self.play_for_beat(2, FadeIn(fr_z), FadeIn(z_lbl), Create(z_unit), total_beats=12, frac=1.00)
        self.play_for_beat(3, FadeIn(dots_b2), total_beats=12, frac=1.00)
        self.play_for_beat(4, Indicate(z_unit, color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 5 & 6: Reveal right complex z-plane + BDF1 & BDF2 exterior stability loops
        self.play_for_beat(5, FadeIn(fr_b), FadeIn(b_re), FadeIn(b_im), FadeIn(b_hdr), total_beats=12, frac=1.00)
        self.play_for_beat(6, Create(bdf_curves[1]), Create(bdf_curves[2]), total_beats=12, frac=1.00)

        # Beat 7: Highlight 90-deg full left half-plane stability of BDF1 & BDF2
        w90_tag = MathTex(r"\text{BDF1--2: }\alpha = 90^\circ", font_size=26, color=self.accent()).move_to(ax_b.c2p(4.6, 6.1))
        self.play_for_beat(7, FadeIn(w90_tag), total_beats=12, frac=1.00)

        # Beat 8: Draw BDF3 through BDF6 bulging into left half-plane & squeezing wedge down to 17.8 deg!
        w6_tag = MathTex(r"\text{BDF6: }\alpha = 17.8^\circ", font_size=26, color=self.accent_alt()).move_to(ax_b.c2p(4.6, -6.1))
        self.play_for_beat(
            8,
            Create(bdf_curves[3]), Create(bdf_curves[4]), Create(bdf_curves[5]), Create(bdf_curves[6]),
            Create(w_top), Create(w_bot), FadeIn(w6_tag),
            total_beats=12, frac=1.00)

        # Beat 9: Show BDF7 ghost root escaping OUTSIDE the unit circle on left!
        bdf7_lbl = MathTex(r"\text{BDF7: }|\zeta| > 1", font_size=28, color=self.accent_alt()).move_to(ax_z.c2p(0.0, -1.25))
        self.play_for_beat(9, FadeOut(dots_b2), FadeIn(dots_b7), FadeIn(bdf7_lbl), total_beats=12, frac=1.00)

        # Beat 10: Dahlquist's second barrier p <= 2
        self.play_for_beat(10, FadeOut(fr_z), FadeOut(z_lbl), FadeOut(z_unit), FadeOut(dots_b7), FadeOut(bdf7_lbl), Write(barrier_tag), total_beats=12, frac=1.00)

        # Beat 11: Smooth handoff into Implicit RK, Radau IIA & SDIRK (s09)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(eq_lmm), FadeOut(barrier_tag),
            FadeOut(fr_b), FadeOut(b_re), FadeOut(b_im), FadeOut(b_hdr),
            FadeOut(w_top), FadeOut(w_bot), FadeOut(w90_tag), FadeOut(w6_tag),
            *[FadeOut(bdf_curves[k]) for k in range(1, 7)])


# ---------------------------------------------------------------------------
# Scene 09: Implicit RK Collocation, Gauss vs. Radau IIA & SDIRK Cost (12 beats)
# ---------------------------------------------------------------------------

class ImplicitRkRadauSdirkScene(SciVidScene):
    scene_id = "s09_implicit_rk_radau_sdirk"
    default_duration_s = 86.0

    def construct(self):
        from manim import (
            Create, DashedLine, DOWN, FadeIn, FadeOut, Indicate, LEFT,
            ManimColor, MathTex, RIGHT, Square, Transform, UP, VGroup, Write,
        )

        headline = self.make_text("Coupled implicit stages break past order two")
        headline.to_edge(UP, buff=0.36)

        # Left framed plot: |R(x)| on negative real axis x in [-20, 0] for Gauss2 vs Radau2 vs SDIRK2
        ax, _, fr = _make_plot_axes(
            self, center=(-2.75, 0.15, 0.0), x_len=6.1, y_len=3.6,
            x_range=(-20.0, 0.0, 5.0), y_range=(-0.08, 1.25, 0.5))
        x_lab = MathTex(r"\operatorname{Re}\, z", font_size=32, color=self.ink()).next_to(fr, DOWN, buff=0.14)
        y_lab = MathTex(r"|R(z)|", font_size=32, color=self.ink()).next_to(fr, UP, buff=0.12)
        line1 = DashedLine(ax.c2p(-20.0, 1.0), ax.c2p(0.0, 1.0), color=self.highlight(), stroke_width=1.6, stroke_opacity=0.6)

        c_gauss = ax.plot(lambda x: abs(stability_function("gauss2", complex(x, 0.0))), x_range=[-20.0, 0.0], color=self.highlight(), stroke_width=4.0)
        c_radau = ax.plot(lambda x: abs(stability_function("radau2", complex(x, 0.0))), x_range=[-20.0, 0.0], color=ManimColor("#4ADE80"), stroke_width=4.2)
        c_sdirk = ax.plot(lambda x: abs(stability_function("sdirk2", complex(x, 0.0))), x_range=[-20.0, 0.0], color=self.accent(), stroke_width=3.8)

        lbl_g = MathTex(r"\text{Gauss2 } (p=4)", font_size=26, color=self.highlight()).move_to(ax.c2p(-13.0, 1.12))
        lbl_r = MathTex(r"\text{Radau IIA } (p=3,\; R(\infty)=0)", font_size=23, color=ManimColor("#4ADE80")).move_to(ax.c2p(-11.4, 0.72))
        lbl_s = MathTex(r"\text{SDIRK2}", font_size=24, color=self.accent()).move_to(ax.c2p(-15.5, 0.34))

        # Right panel: Dense 3x3 Butcher A vs lower-triangular SDIRK with constant diagonal gamma
        def make_butcher_grid(mode):
            cell = 0.72
            gx0, gy0 = 2.65, 1.10
            grp = VGroup()
            for r in range(3):
                for c in range(3):
                    sq = Square(side_length=cell - 0.05).move_to([gx0 + c * cell, gy0 - r * cell, 0.0])
                    if mode == "full":
                        sq.set_fill(self.accent_alt(), opacity=0.40).set_stroke(self.accent_alt(), width=1.8)
                        sym = MathTex(f"a_{{{r+1}{c+1}}}", font_size=24, color=self.ink()).move_to(sq.get_center())
                    else:
                        if c > r:
                            sq.set_fill(ManimColor("#161F30"), opacity=0.90).set_stroke(ManimColor("#475569"), width=1.4)
                            sym = MathTex("0", font_size=26, color=ManimColor("#94A3B8")).move_to(sq.get_center())
                        elif c == r:
                            sq.set_fill(self.accent(), opacity=0.52).set_stroke(self.accent(), width=2.2)
                            sym = MathTex(r"\gamma", font_size=28, color=self.ink()).move_to(sq.get_center())
                        else:
                            sq.set_fill(self.highlight(), opacity=0.32).set_stroke(self.highlight(), width=1.5)
                            sym = MathTex(f"a_{{{r+1}{c+1}}}", font_size=22, color=self.ink()).move_to(sq.get_center())
                    grp.add(sq, sym)
            return grp

        grid_full = make_butcher_grid("full")
        grid_sdirk = make_butcher_grid("sdirk")
        mat_title = self.make_text("Full IRK Matrix A", color=self.accent_alt()).scale(0.84).move_to([3.37, 1.92, 0.0])
        sdirk_title = self.make_text("SDIRK Matrix A", color=self.accent()).scale(0.84).move_to([3.37, 1.92, 0.0])
        cost_full = MathTex(r"(sd \times sd)\text{ coupled solve}", font_size=28, color=self.accent_alt()).move_to([3.37, -1.15, 0.0])
        cost_sdirk = MathTex(r"\text{Reuse 1 LU: }(I - \gamma \Delta t J)", font_size=28, color=self.accent()).move_to([3.37, -1.15, 0.0])

        eq_rat = MathTex(r"R(z) = 1 + z\, b^T (I - z A)^{-1} \mathbf{1}", font_size=36, color=self.ink()).to_edge(DOWN, buff=0.30)

        # Beat 0 & 1: Headline + dense IRK Butcher matrix + rational R(z)
        self.play_for_beat(0, FadeIn(headline), FadeIn(mat_title), FadeIn(grid_full), total_beats=12, frac=1.00)
        self.play_for_beat(1, Write(eq_rat), total_beats=12, frac=1.00)

        # Beat 2: Reveal left |R(z)| axis frame
        self.play_for_beat(2, FadeIn(fr), FadeIn(x_lab), FadeIn(y_lab), Create(line1), total_beats=12, frac=1.00)

        # Beat 3 & 4: 2-stage Gauss-Legendre (p=4, |R(-inf)|=1)
        self.play_for_beat(3, Create(c_gauss), FadeIn(lbl_g), total_beats=12, frac=1.00)
        self.play_for_beat(4, Indicate(c_gauss, color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 5 & 6: 2-stage Radau IIA (p=3, L-stable R(-inf)=0!)
        self.play_for_beat(5, Create(c_radau), FadeIn(lbl_r), total_beats=12, frac=1.00)
        self.play_for_beat(6, Indicate(c_radau, color=ManimColor("#4ADE80")), total_beats=12, frac=1.00)

        # Beat 7: Coupled sd x sd Newton cost warning
        self.play_for_beat(7, Write(cost_full), total_beats=12, frac=1.00)

        # Beat 8, 9 & 10: Transform dense matrix A -> lower-triangular SDIRK with shared diagonal gamma & single LU reuse!
        self.play_for_beat(8, Transform(grid_full, grid_sdirk), Transform(mat_title, sdirk_title), Create(c_sdirk), FadeIn(lbl_s), total_beats=12, frac=1.00)
        self.play_for_beat(9, Indicate(grid_full, color=self.accent()), total_beats=12, frac=1.00)
        self.play_for_beat(10, Transform(cost_full, cost_sdirk), total_beats=12, frac=1.00)

        # Beat 11: Smooth handoff into 3D Hamiltonian Verlet (s10)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr), FadeOut(x_lab), FadeOut(y_lab), FadeOut(line1),
            FadeOut(c_gauss), FadeOut(c_radau), FadeOut(c_sdirk),
            FadeOut(lbl_g), FadeOut(lbl_r), FadeOut(lbl_s),
            FadeOut(mat_title), FadeOut(grid_full), FadeOut(cost_full), FadeOut(eq_rat))


# ---------------------------------------------------------------------------
# Scene 10: 3D Nonlinear Pendulum Phase Shell & Stormer-Verlet (12 beats)
# ---------------------------------------------------------------------------

class HamiltonianVerletScene(SciVid3DScene):
    scene_id = "s10_hamiltonian_verlet_3d"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            Axes, Create, DEGREES, DOWN, FadeIn, FadeOut, Indicate, Line,
            ManimColor, MathTex, OUT, RIGHT, Rotate, UP, VGroup, VMobject, Write,
        )

        self.set_camera_orientation(phi=58 * DEGREES, theta=-54 * DEGREES)

        headline = self.make_text("Symplectic Verlet locks orbits onto shadow energy")
        headline.to_edge(UP, buff=0.36)
        self.add_fixed_in_frame_mobjects(headline)
        headline.set_opacity(0.0)

        cx, cy, cz = -1.65, 0.05, 0.0
        side = 3.05
        half = 0.5 * side
        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.2)

        ham = HamiltonianIntegrator()
        fe_p = ham.integrate_pendulum("fe", q0=1.55, p0=0.0, t_end=18.0, dt=0.22)
        be_p = ham.integrate_pendulum("be", q0=1.55, p0=0.0, t_end=18.0, dt=0.22)
        vl_p = ham.integrate_pendulum("verlet", q0=1.55, p0=0.0, t_end=18.0, dt=0.22)

        def map_pend(qv, pv, hv):
            px = cx + max(-1.0, min(1.0, qv / 2.6)) * (half * 0.88)
            py = cy + max(-1.0, min(1.0, pv / 2.4)) * (half * 0.88)
            pz = cz - half * 0.82 + max(0.0, min(1.0, hv / 2.4)) * (side * 0.80)
            return np.array([px, py, pz])

        def build_orbit(sol, color, sw=4.0):
            pts = [map_pend(float(q), float(p), float(h))
                   for q, p, h in zip(sol["q"], sol["p"], sol["H"])
                   if abs(float(q)) <= 2.6 and float(h) <= 2.38]
            vm = VMobject(color=color, stroke_width=sw)
            vm.set_points_as_corners(pts)
            return vm

        orb_fe = build_orbit(fe_p, self.accent_alt(), 4.2)
        orb_be = build_orbit(be_p, self.accent(), 4.0)
        orb_vl = build_orbit(vl_p, ManimColor("#4ADE80"), 4.4)

        # Fixed-in-frame right energy drift mini-plot (framed 4-spine, >=25% headroom above max FE dH=2.16)
        ax_e = Axes(
            x_range=[0.0, 18.0, 6.0], y_range=[-1.35, 2.75, 1.0],
            x_length=4.6, y_length=2.40,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([3.65, 0.28, 0.0])
        fr_e = _frame_axes(self, ax_e, (0.0, 18.0), (-1.35, 2.75), 1.9)
        e_zero = Line(ax_e.c2p(0.0, 0.0), ax_e.c2p(18.0, 0.0), color=self.ink(), stroke_width=1.1, stroke_opacity=0.45)
        e_hdr = MathTex(r"\Delta H(t) = H_n - H_0", font_size=28, color=self.ink()).next_to(fr_e, UP, buff=0.14)

        def drift_line(sol, col, sw=3.2):
            pts = [ax_e.c2p(float(t), max(-1.32, min(2.72, float(dh))))
                   for t, dh in zip(sol["t"], sol["dH"])]
            vm = VMobject(color=col, stroke_width=sw)
            vm.set_points_as_corners(pts)
            return vm

        d_fe = drift_line(fe_p, self.accent_alt(), 3.2)
        d_be = drift_line(be_p, self.accent(), 3.2)
        d_vl = drift_line(vl_p, ManimColor("#4ADE80"), 3.8)

        lbl_fe = MathTex(r"\text{FE}", font_size=22, color=self.accent_alt()).move_to(ax_e.c2p(6.5, 2.10))
        lbl_vl = MathTex(r"\text{Verlet}", font_size=22, color=ManimColor("#4ADE80")).move_to(ax_e.c2p(14.2, 0.52))
        lbl_be = MathTex(r"\text{BE}", font_size=22, color=self.accent()).move_to(ax_e.c2p(14.5, -0.52))

        eq_ham = MathTex(r"H(q, p) = \tfrac{1}{2}p^2 + (1 - \cos q)", font_size=28, color=self.highlight()).move_to([3.65, 2.55, 0.0])
        eq_det = MathTex(r"\det D\Phi_{\Delta t} = 1", font_size=28, color=ManimColor("#4ADE80")).move_to([3.65, -1.36, 0.0])
        eq_kdk = MathTex(
            r"\begin{aligned}"
            r"p_{n+\frac{1}{2}} &= p_n - \tfrac{\Delta t}{2}\nabla V(q_n), \quad "
            r"q_{n+1} = q_n + \Delta t M^{-1} p_{n+\frac{1}{2}}, \\[4pt]"
            r"p_{n+1} &= p_{n+\frac{1}{2}} - \tfrac{\Delta t}{2}\nabla V(q_{n+1})"
            r"\end{aligned}",
            font_size=28, color=self.ink()).to_edge(DOWN, buff=0.24)
        eq_shad = MathTex(r"\tilde{H} = H + \mathcal{O}(\Delta t^2)", font_size=28, color=self.highlight()).move_to([3.65, -1.92, 0.0])

        stroke_hud = [fr_e, e_zero, d_fe, d_be, d_vl]
        text_hud = [e_hdr, lbl_fe, lbl_vl, lbl_be, eq_ham, eq_det, eq_kdk, eq_shad]
        self.add_fixed_in_frame_mobjects(*stroke_hud, *text_hud)
        for m in stroke_hud:
            m.set_fill(opacity=0.0)
            m.set_stroke(opacity=0.0)
        for m in text_hud:
            m.set_opacity(0.0)

        # Beat 0 & 1: Headline + 3D cube + pendulum Hamiltonian formula
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(cube), total_beats=12, frac=1.00)
        self.play_for_beat(1, eq_ham.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 2: Reveal energy drift frame on right
        self.play_for_beat(2, fr_e.animate.set_stroke(opacity=1.0), e_zero.animate.set_stroke(opacity=0.45), e_hdr.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 3: Forward Euler spirals out & climbs up energy bowl
        self.play_for_beat(3, Create(orb_fe), d_fe.animate.set_stroke(opacity=1.0), lbl_fe.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 4: Backward Euler spirals down to rest at bottom
        self.play_for_beat(4, Create(orb_be), d_be.animate.set_stroke(opacity=1.0), lbl_be.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 5: Symplectic phase-area law det D Phi = 1
        self.play_for_beat(5, eq_det.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 6 & 7: Reveal Kick-Drift-Kick Verlet formula + plot green closed Verlet orbit!
        self.play_for_beat(6, eq_kdk.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(7, Create(orb_vl), total_beats=12, frac=1.00)

        # Beat 8 & 9: Rotate 3D cube cleanly + reveal Verlet's bounded zero-drift energy ripple!
        world_grp = VGroup(cube, orb_fe, orb_be, orb_vl)
        self.play_for_beat(8, Rotate(world_grp, angle=0.45, axis=OUT, about_point=np.array([cx, cy, cz])), total_beats=12, frac=1.00)
        self.play_for_beat(9, d_vl.animate.set_stroke(opacity=1.0), lbl_vl.animate.set_opacity(1.0), Indicate(eq_det, color=ManimColor("#4ADE80")), total_beats=12, frac=1.00)

        # Beat 10: Shadow Hamiltonian formula H_tilde = H + O(dt^2)
        self.play_for_beat(10, eq_shad.animate.set_opacity(1.0), Rotate(world_grp, angle=0.35, axis=OUT, about_point=np.array([cx, cy, cz])), total_beats=12, frac=1.00)

        # Beat 11: Smooth handoff into Part III (Operator Splitting & IMEX)
        self.fade_out_at_end(
            FadeOut(world_grp),
            headline.animate.set_opacity(0.0),
            *[m.animate.set_stroke(opacity=0.0) for m in stroke_hud],
            *[m.animate.set_opacity(0.0) for m in text_hud])
