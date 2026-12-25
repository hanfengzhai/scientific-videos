"""Part III Manim scenes (s11 through s15): Baumgarte, GGL Index-2, BDF Newton, 3D Radau IIA, Practical Checklist & Recap."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from dae_solvers import (
    SphericalPendulumSolver,
    _frame_axes,
    _make_cube_wireframe,
    _make_plot_axes,
    _make_sphere_wireframe,
    _math_legend_entry,
    integrate_planar_pendulum_baumgarte,
    integrate_planar_pendulum_ggl,
    solve_bdf_index1_dae,
)


# ---------------------------------------------------------------------------
# Scene 11: Baumgarte Spring-Damper Stabilization (11 beats)
# ---------------------------------------------------------------------------

class BaumgarteStabilizationScene(SciVidScene):
    scene_id = "s11_baumgarte_stabilization"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Axes, Create, DashedVMobject, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, ManimColor, MathTex, RIGHT, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Spring and damper terms pull drift back")
        headline.to_edge(UP, buff=0.34)

        # Real Baumgarte simulations starting off-circle (dr0 = 0.22)
        sim_raw = integrate_planar_pendulum_baumgarte(alpha=0.0, beta=0.0, dr0=0.22, t_end=7.0, dt=0.025, method="rk4")
        sim_und = integrate_planar_pendulum_baumgarte(alpha=0.9, beta=5.0, dr0=0.22, t_end=7.0, dt=0.025, method="rk4")
        sim_crt = integrate_planar_pendulum_baumgarte(alpha=5.0, beta=5.0, dr0=0.22, t_end=7.0, dt=0.025, method="rk4")

        # Left framed (x, y) orbit pullback plot (exact 1:1 circular aspect with full top clearance)
        ax_l, _, fr_l = _make_plot_axes(
            self, center=(-3.35, 0.22, 0.0), x_len=4.71, y_len=4.16,
            x_range=(-1.50, 1.50, 0.5), y_range=(-1.45, 1.20, 0.5))
        xl_lab = MathTex(r"x", font_size=28, color=self.ink()).next_to(fr_l, DOWN, buff=0.10)
        yl_lab = MathTex(r"y", font_size=28, color=self.ink()).next_to(fr_l, LEFT, buff=0.12)

        th_c = np.linspace(0.0, 2.0 * math.pi, 100)
        circ_exact = DashedVMobject(
            VMobject(color=self.accent(), stroke_width=2.8).set_points_as_corners(
                [ax_l.c2p(math.cos(t), math.sin(t)) for t in th_c]),
            num_dashes=36)
        piv_dot = Dot(ax_l.c2p(0.0, 0.0), radius=0.07, color=self.ink())
        start_dot = Dot(ax_l.c2p(float(sim_crt["x"][0]), float(sim_crt["y"][0])), radius=0.09, color=self.highlight())

        raw_orbit = DashedVMobject(
            VMobject(color=self.highlight(), stroke_width=2.6).set_points_as_corners(
                [ax_l.c2p(float(x), float(y)) for x, y in zip(sim_raw["x"][:160], sim_raw["y"][:160])
                 if abs(float(x)) <= 1.46 and -1.42 <= float(y) <= 1.16]),
            num_dashes=38)
        crt_orbit = VMobject(color=ManimColor("#4ADE80"), stroke_width=3.6).set_points_as_corners(
            [ax_l.c2p(float(x), float(y)) for x, y in zip(sim_crt["x"][:160], sim_crt["y"][:160])
             if abs(float(x)) <= 1.46 and -1.42 <= float(y) <= 1.16])

        # Right framed semi-log constraint violation |g(t)|
        ax_r = Axes(
            x_range=[0.0, 7.0, 1.75], y_range=[-8.4, 0.4, 2.0],
            x_length=5.55, y_length=3.75,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([3.15, 0.25, 0.0])
        fr_r = _frame_axes(self, ax_r, (0.0, 7.0), (-8.4, 0.4), 2.0)
        xr_lab = MathTex(r"t\;\text{[s]}", font_size=28, color=self.ink()).next_to(fr_r, DOWN, buff=0.10)
        yr_lab = MathTex(r"\log_{10} |g(t)|", font_size=28, color=self.ink()).next_to(fr_r, UP, buff=0.10)

        def log_g(sol, col, sw=3.6):
            pts = [
                ax_r.c2p(float(t), float(np.clip(np.log10(max(1e-12, g)), -8.15, 0.3)))
                for t, g in zip(sol["t"], sol["g_err"])
            ]
            return VMobject(color=col, stroke_width=sw).set_points_as_corners(pts)

        c_raw = DashedVMobject(log_g(sim_raw, self.highlight(), 3.0), num_dashes=32)
        c_und = log_g(sim_und, self.accent_alt(), 3.4)
        c_crt = log_g(sim_crt, ManimColor("#4ADE80"), 4.0)

        leg_r = VGroup(
            _math_legend_entry(self, r"\alpha=\beta=0", self.highlight(), font_size=21),
            _math_legend_entry(self, r"\zeta = 0.18\;\text{(rings)}", self.accent_alt(), font_size=21),
            _math_legend_entry(self, r"\zeta = 1.0\;\text{(critical)}", ManimColor("#4ADE80"), font_size=21),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.11)
        leg_r.align_to(fr_r, LEFT).shift(RIGHT * 0.18)
        leg_r.align_to(fr_r, DOWN).shift(UP * 0.20)

        # Bottom equation: Baumgarte ODE -> characteristic roots (swapped cleanly with frac split)
        eq_bg = VGroup(
            MathTex(r"\ddot{g}", font_size=34, color=self.ink()),
            MathTex(r"+ 2\alpha\dot{g}", font_size=34, color=self.accent()),
            MathTex(r"+ \beta^2 g", font_size=34, color=ManimColor("#4ADE80")),
            MathTex(r"= 0 \quad (\alpha > 0,\; \beta > 0)", font_size=34, color=self.ink()),
        ).arrange(RIGHT, buff=0.18).to_edge(DOWN, buff=0.28)

        eq_roots = MathTex(
            r"s = -\alpha \pm \sqrt{\alpha^2 - \beta^2}, \qquad \zeta = \frac{\alpha}{\beta} = 1 \;\; (\text{critical})",
            font_size=31, color=self.highlight()).to_edge(DOWN, buff=0.28)

        # Beat 0 & 1: Headline + Baumgarte spring-damper law
        self.play_for_beat(0, FadeIn(headline), total_beats=11, frac=1.00)
        self.play_for_beat(1, Write(eq_bg), total_beats=11, frac=1.00)

        # Beat 2 & 3: Highlight damping 2 alpha g' and spring beta^2 g
        self.play_for_beat(2, Indicate(eq_bg[1], color=self.accent()), Indicate(eq_bg[2], color=ManimColor("#4ADE80")), total_beats=11, frac=1.00)
        self.play_for_beat(3, FadeIn(fr_l), FadeIn(xl_lab), FadeIn(yl_lab), Create(circ_exact), FadeIn(piv_dot), total_beats=11, frac=1.00)

        # Beat 4: Off-circle initial dot with radial gap dr0 = 0.22
        self.play_for_beat(4, FadeIn(start_dot), total_beats=11, frac=1.00)

        # Beat 5: Compare dashed gold unstabilized vs green Baumgarte pullback onto r = L!
        self.play_for_beat(5, Create(raw_orbit), Create(crt_orbit), total_beats=11, frac=1.00)

        # Beat 6 & 7: Swap bottom equation cleanly -> characteristic roots s & critical damping zeta = 1
        self.play_for_beat(6, FadeOut(eq_bg), total_beats=11, frac=0.35)
        self.play_for_beat(6, Write(eq_roots), total_beats=11, frac=1.00)
        self.play_for_beat(7, FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), Create(c_raw), FadeIn(leg_r[0]), total_beats=11, frac=1.00)

        # Beat 8: Plot underdamped ringing vs critically damped rapid decay
        self.play_for_beat(8, Create(c_und), FadeIn(leg_r[1]), Create(c_crt), FadeIn(leg_r[2]), total_beats=11, frac=1.00)

        # Beat 9: Highlight stiffness caveat (step size h vs large alpha, beta)
        self.play_for_beat(9, Indicate(eq_roots, color=self.highlight()), total_beats=11, frac=1.00)

        # Beat 10: Fade out cleanly into Scene 12 (GGL)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_l), FadeOut(xl_lab), FadeOut(yl_lab),
            FadeOut(circ_exact), FadeOut(piv_dot), FadeOut(start_dot), FadeOut(raw_orbit), FadeOut(crt_orbit),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab),
            FadeOut(c_raw), FadeOut(c_und), FadeOut(c_crt), FadeOut(leg_r), FadeOut(eq_roots))


# ---------------------------------------------------------------------------
# Scene 12: Gear-Gupta-Leimkuhler (GGL) Stabilized Index-2 Mechanics (12 beats)
# ---------------------------------------------------------------------------

class IndexReductionGglScene(SciVidScene):
    scene_id = "s12_index_reduction_ggl"
    default_duration_s = 86.0

    def construct(self):
        from manim import (
            Axes, Create, DashedLine, DashedVMobject, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, ManimColor, MathTex, RIGHT, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Two multipliers hold position and velocity without gains")
        headline.to_edge(UP, buff=0.34)

        # Real GGL vs Naive Index-1 vs Baumgarte at identical coarse step h = 0.045
        ggl = integrate_planar_pendulum_ggl(theta0_deg=95.0, t_end=6.0, dt=0.045)
        naive = integrate_planar_pendulum_baumgarte(alpha=0.0, beta=0.0, dr0=0.0, theta0_rad=math.radians(95.0), t_end=6.0, dt=0.045, method="rk4")
        baum = integrate_planar_pendulum_baumgarte(alpha=5.0, beta=5.0, dr0=0.0, theta0_rad=math.radians(95.0), t_end=6.0, dt=0.045, method="rk4")

        # Left framed semi-log plot: Position & velocity constraint residuals
        ax_l = Axes(
            x_range=[0.0, 6.0, 2.0], y_range=[-15.5, -0.5, 5.0],
            x_length=5.65, y_length=3.65,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([-3.25, 0.28, 0.0])
        fr_l = _frame_axes(self, ax_l, (0.0, 6.0), (-15.5, -0.5), 2.0)
        xl_lab = MathTex(r"t\;\text{[s]}", font_size=28, color=self.ink()).next_to(fr_l, DOWN, buff=0.10)
        yl_lab = MathTex(r"\log_{10}(\text{residual})", font_size=28, color=self.ink()).next_to(fr_l, UP, buff=0.10)

        def log_line(ts_arr, vals, col, sw=3.6):
            pts = [
                ax_l.c2p(float(t), float(np.clip(np.log10(max(1e-15, v)), -15.2, -0.7)))
                for t, v in zip(ts_arr[1:], vals[1:])
            ]
            return VMobject(color=col, stroke_width=sw).set_points_as_corners(pts)

        c_naive = log_line(naive["t"], naive["g_err"], self.accent_alt(), 3.6)
        c_baum = log_line(baum["t"], baum["g_err"], self.highlight(), 3.4)
        c_ggl_g = log_line(ggl["t"], ggl["g_err"], ManimColor("#4ADE80"), 4.0)
        c_ggl_gd = DashedVMobject(log_line(ggl["t"], ggl["gd_err"], self.accent(), 3.4), num_dashes=28)

        leg_l = VGroup(
            _math_legend_entry(self, r"\text{Naive } |g|", self.accent_alt(), font_size=22),
            _math_legend_entry(self, r"\text{Baumgarte } |g|", self.highlight(), font_size=22),
            _math_legend_entry(self, r"\text{GGL } |g| \sim 10^{-14}", ManimColor("#4ADE80"), font_size=22),
            _math_legend_entry(self, r"\text{GGL } |\dot{g}| \sim 10^{-14}", self.accent(), font_size=22),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.11).move_to(ax_l.c2p(4.20, -10.0))

        # Right framed plot: Auxiliary multiplier mu(t) staying tiny around 0 with generous top headroom
        max_mu = max(1e-4, float(np.max(np.abs(ggl["mu"]))))
        mu_lo = -max_mu * 1.20
        mu_hi = max_mu * 1.85
        ax_r, _, fr_r = _make_plot_axes(
            self, center=(3.35, 0.28, 0.0), x_len=5.2, y_len=3.65,
            x_range=(0.0, 6.0, 2.0), y_range=(mu_lo, mu_hi, max_mu))
        xr_lab = MathTex(r"t\;\text{[s]}", font_size=28, color=self.ink()).next_to(fr_r, DOWN, buff=0.10)
        yr_lab = MathTex(r"\mu(t)\;\text{(tiny corrector)}", font_size=27, color=self.highlight()).next_to(fr_r, UP, buff=0.10)
        mu_zero = DashedLine(ax_r.c2p(0.0, 0.0), ax_r.c2p(6.0, 0.0), color=ManimColor("#6A7D9B"), stroke_width=1.8)
        mu_curve = VMobject(color=self.highlight(), stroke_width=3.6).set_points_as_corners(
            [ax_r.c2p(float(t), float(m)) for t, m in zip(ggl["t"], ggl["mu"])])
        exp_mu = int(np.floor(np.log10(max_mu)))
        mant_mu = max_mu / (10.0 ** exp_mu)
        mu_badge = MathTex(
            rf"\max |\mu| \approx {mant_mu:.1f} \times 10^{{{exp_mu}}}",
            font_size=26, color=self.highlight(),
        ).move_to(ax_r.c2p(3.0, max_mu * 1.48))

        # Center-stage 4 GGL equations & exact vanishing derivation (bold \mathbf{q}, \mathbf{v} consistently!)
        ggl_eq_vel = MathTex(
            r"M\dot{\mathbf{v}} = \mathbf{f}(\mathbf{q}) - ",
            r"G(\mathbf{q})^T\lambda",
            font_size=32, color=self.ink())
        ggl_eq_pos = MathTex(
            r"\dot{\mathbf{q}} = \mathbf{v} - ",
            r"G(\mathbf{q})^T",
            r"\mu",
            font_size=32, color=self.ink())
        ggl_eq_pos[2].set_color(self.highlight())
        ggl_eq_g = MathTex(r"g(\mathbf{q}) = 0", font_size=32, color=ManimColor("#4ADE80"))
        ggl_eq_gv = MathTex(r"G(\mathbf{q})", r"\mathbf{v} = 0", font_size=32, color=self.accent())
        VGroup(ggl_eq_vel, ggl_eq_pos, ggl_eq_g, ggl_eq_gv).arrange(DOWN, aligned_edge=LEFT, buff=0.34).move_to([-3.10, 0.30, 0.0])

        ggl_jac = MathTex(
            r"G(\mathbf{q}) = \frac{\partial g}{\partial \mathbf{q}} = \begin{pmatrix} 2x & 2y \end{pmatrix}",
            font_size=29, color=self.accent()).move_to([3.15, 1.15, 0.0])
        ggl_proj = MathTex(
            r"G(\mathbf{q})\,G(\mathbf{q})^T",
            r"\mu",
            r" = G(\mathbf{q})\mathbf{v} - \dot{g} = 0",
            font_size=28, color=self.ink()).move_to([3.15, 0.05, 0.0])
        ggl_proj[1].set_color(self.highlight())
        ggl_zero = MathTex(
            r"\det(G G^T) \neq 0 \;\implies\; \mu_{\mathrm{exact}} = 0",
            font_size=29, color=ManimColor("#4ADE80")).move_to([3.15, -1.05, 0.0])

        # Bottom exact vanishing identity (bold \mathbf{q}, \mathbf{v} consistently!)
        eq_mu0 = MathTex(
            r"G(\mathbf{q}) = \frac{\partial g}{\partial \mathbf{q}} \;\implies\; G(\mathbf{q})\,G(\mathbf{q})^T\mu = G(\mathbf{q})\mathbf{v} - \dot{g} = 0 \;\implies\; \mu_{\mathrm{exact}} = 0",
            font_size=26, color=ManimColor("#4ADE80")).to_edge(DOWN, buff=0.28)

        # Beat 0: Headline + position and velocity constraints cleanly visible mid-screen
        self.play_for_beat(0, FadeIn(headline), Write(ggl_eq_g), Write(ggl_eq_gv), total_beats=12, frac=1.00)

        # Beat 1: Highlight g(q) = 0 and G(q) v = 0 as over-constraint question is asked
        self.play_for_beat(1, Indicate(ggl_eq_g, color=ManimColor("#4ADE80"), scale_factor=1.0), total_beats=12, frac=0.50)
        self.play_for_beat(1, Indicate(ggl_eq_gv, color=self.accent(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 2: Introduce auxiliary multiplier mu in q_dot = v - G(q)^T mu
        self.play_for_beat(2, Write(ggl_eq_pos), total_beats=12, frac=0.55)
        self.play_for_beat(2, Indicate(ggl_eq_pos[2], color=self.highlight(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 3: Introduce momentum equation M v_dot = f(q) - G(q)^T lambda & highlight dual multipliers
        self.play_for_beat(3, Write(ggl_eq_vel), total_beats=12, frac=0.55)
        self.play_for_beat(
            3,
            Indicate(ggl_eq_vel[1], color=self.accent(), scale_factor=1.0),
            Indicate(ggl_eq_pos[2], color=self.highlight(), scale_factor=1.0),
            total_beats=12, frac=1.00)

        # Beat 4: Reveal Jacobian G(q) = dg/dq = (2x, 2y) & highlight G(q)
        self.play_for_beat(4, Write(ggl_jac), total_beats=12, frac=0.55)
        self.play_for_beat(
            4,
            Indicate(ggl_eq_gv[0], color=self.accent(), scale_factor=1.0),
            Indicate(ggl_jac, color=self.accent(), scale_factor=1.0),
            total_beats=12, frac=1.00)

        # Beat 5: Multiply q_dot by G -> G G^T mu = G v - g_dot = 0 & highlight mu
        self.play_for_beat(5, Write(ggl_proj), total_beats=12, frac=0.55)
        self.play_for_beat(5, Indicate(ggl_proj[1], color=self.highlight(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 6: Invertible G G^T implies mu_exact = 0 everywhere on exact trajectory
        self.play_for_beat(6, Write(ggl_zero), total_beats=12, frac=0.55)
        self.play_for_beat(6, Indicate(ggl_zero, color=ManimColor("#4ADE80"), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 7: Transition cleanly from center derivation -> BOTH chart axes + right mu(t) corrector trace
        self.play_for_beat(
            7,
            FadeOut(ggl_eq_vel), FadeOut(ggl_eq_pos), FadeOut(ggl_eq_g), FadeOut(ggl_eq_gv),
            FadeOut(ggl_jac), FadeOut(ggl_proj), FadeOut(ggl_zero),
            FadeIn(eq_mu0),
            total_beats=12, frac=0.28)
        self.play_for_beat(
            7,
            FadeIn(fr_l), FadeIn(xl_lab), FadeIn(yl_lab),
            FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), Create(mu_zero),
            total_beats=12, frac=0.62)
        self.play_for_beat(7, Create(mu_curve), FadeIn(mu_badge), total_beats=12, frac=1.00)

        # Beat 8: Draw Naive, Baumgarte, GGL |g| and GGL |g_dot| on left panel BEFORE 72% hero mark
        self.play_for_beat(
            8, Create(c_naive), FadeIn(leg_l[0]), Create(c_baum), FadeIn(leg_l[1]),
            total_beats=12, frac=0.25)
        self.play_for_beat(
            8, Create(c_ggl_g), FadeIn(leg_l[2]), Create(c_ggl_gd), FadeIn(leg_l[3]),
            total_beats=12, frac=0.50)
        self.play_for_beat(8, Indicate(c_ggl_g, color=ManimColor("#4ADE80"), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 9: Highlight GGL |g| and |g_dot| flat near 1e-14 with zero gains
        self.play_for_beat(
            9, Indicate(c_ggl_g, color=ManimColor("#4ADE80"), scale_factor=1.0),
            Indicate(leg_l[2], color=ManimColor("#4ADE80"), scale_factor=1.0),
            total_beats=12, frac=0.50)
        self.play_for_beat(
            9, Indicate(c_ggl_gd, color=self.accent(), scale_factor=1.0),
            Indicate(leg_l[3], color=self.accent(), scale_factor=1.0),
            total_beats=12, frac=1.00)

        # Beat 10: Emphasize right auxiliary multiplier mu(t) tiny corrector trace
        self.play_for_beat(
            10,
            Indicate(mu_curve, color=self.highlight(), scale_factor=1.0),
            Indicate(mu_badge, color=self.highlight(), scale_factor=1.0),
            total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Scene 13 (BDF for Index-1 DAEs)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_l), FadeOut(xl_lab), FadeOut(yl_lab),
            FadeOut(c_naive), FadeOut(c_baum), FadeOut(c_ggl_g), FadeOut(c_ggl_gd), FadeOut(leg_l),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab), FadeOut(mu_zero), FadeOut(mu_curve), FadeOut(mu_badge),
            FadeOut(eq_mu0))


# ---------------------------------------------------------------------------
# Scene 13: Implicit BDF-1 & BDF-2 Coupled Newton Solver for Index-1 DAEs (12 beats)
# ---------------------------------------------------------------------------

class BdfForDaesScene(SciVidScene):
    scene_id = "s13_bdf_for_daes"
    default_duration_s = 86.0

    def construct(self):
        from manim import (
            Axes, Create, DashedLine, DashedVMobject, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, ManimColor, MathTex, RIGHT, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Implicit BDF solves differential and algebraic equations together")
        headline.to_edge(UP, buff=0.34)

        # Real nonlinear index-1 DAE solved with BDF-1, BDF-2, and fine reference
        ref = solve_bdf_index1_dae(order=2, h=0.005, t_end=5.0, tol=1e-13)
        b1 = solve_bdf_index1_dae(order=1, h=0.16, t_end=5.0, tol=1e-12)
        b2 = solve_bdf_index1_dae(order=2, h=0.16, t_end=5.0, tol=1e-12)

        err1 = np.maximum(1e-14, np.abs(b1["x"] - np.interp(b1["t"], ref["t"], ref["x"])))
        err2 = np.maximum(1e-14, np.abs(b2["x"] - np.interp(b2["t"], ref["t"], ref["x"])))

        # Center-stage equations shown cleanly during Beats 0..7 BEFORE swapping to dual charts!
        eq_bdfk = MathTex(
            r"\sum_{j=0}^{k} \alpha_j\, x_{n+1-j} = h\,\beta_0\, f(x_{n+1}, z_{n+1}), \qquad 0 = g(x_{n+1}, z_{n+1})",
            font_size=31, color=self.ink()).to_edge(DOWN, buff=0.28)

        eq_b12 = VGroup(
            MathTex(r"\text{BDF-1: }\; x_{n+1} - x_n = h\, f_{n+1}", font_size=32, color=self.highlight()),
            MathTex(r"\text{BDF-2: }\; \tfrac{3}{2}x_{n+1} - 2x_n + \tfrac{1}{2}x_{n-1} = h\, f_{n+1}", font_size=32, color=self.accent_alt()),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.28).move_to([-3.25, 0.55, 0.0])

        eq_jac = MathTex(
            r"J = \begin{pmatrix} \alpha_0 I - h\beta_0 f_x & -h\beta_0 f_z \\ g_x & g_z \end{pmatrix}",
            font_size=33, color=self.accent()).move_to([3.35, 0.55, 0.0])
        jac_note = MathTex(r"\det(g_z) \neq 0 \;\Rightarrow\; J\text{ invertible}", font_size=28, color=ManimColor("#4ADE80")).next_to(eq_jac, DOWN, buff=0.35)

        # Dual charts revealed cleanly on Beat 8..10 after fading center formulas out at frac=0.35
        ax_l, _, fr_l = _make_plot_axes(
            self, center=(-3.25, 0.28, 0.0), x_len=5.35, y_len=3.60,
            x_range=(0.0, 5.0, 1.0), y_range=(-1.15, 1.15, 0.55))
        xl_lab = MathTex(r"t", font_size=28, color=self.ink()).next_to(fr_l, DOWN, buff=0.10)
        yl_lab = MathTex(r"x(t),\; z(t)", font_size=28, color=self.ink()).next_to(fr_l, UP, buff=0.10)

        c_ref = DashedVMobject(
            VMobject(color=ManimColor("#8FA4C2"), stroke_width=2.2).set_points_as_corners(
                [ax_l.c2p(float(t), float(x)) for t, x in zip(ref["t"][::8], ref["x"][::8])]),
            num_dashes=30)
        c_x = VMobject(color=self.accent_alt(), stroke_width=3.8).set_points_as_corners(
            [ax_l.c2p(float(t), float(x)) for t, x in zip(b2["t"], b2["x"])])
        c_z = VMobject(color=ManimColor("#4ADE80"), stroke_width=3.6).set_points_as_corners(
            [ax_l.c2p(float(t), float(z)) for t, z in zip(b2["t"], b2["z"])])

        ref_swatch = DashedLine([0.0, 0.0, 0.0], [0.46, 0.0, 0.0], color=ManimColor("#8FA4C2"), stroke_width=3.2)
        ref_entry = VGroup(
            ref_swatch,
            MathTex(r"x^*(t)\;\text{(ref)}", font_size=20, color=ManimColor("#8FA4C2")),
        ).arrange(RIGHT, buff=0.18)
        leg_l = VGroup(
            ref_entry,
            _math_legend_entry(self, r"x(t)\;\text{(BDF-2)}", self.accent_alt(), font_size=20),
            _math_legend_entry(self, r"z(t)\;\text{(alg)}", ManimColor("#4ADE80"), font_size=20),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.09)
        leg_l.align_to(fr_l, RIGHT).shift(LEFT * 0.14)
        leg_l.align_to(fr_l, DOWN).shift(UP * 0.14)

        ax_r = Axes(
            x_range=[0.0, 5.0, 1.0], y_range=[-14.8, -0.5, 4.0],
            x_length=5.35, y_length=3.60,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([3.25, 0.28, 0.0])
        fr_r = _frame_axes(self, ax_r, (0.0, 5.0), (-14.8, -0.5), 2.0)
        xr_lab = MathTex(r"t", font_size=28, color=self.ink()).next_to(fr_r, DOWN, buff=0.10)
        yr_lab = MathTex(r"\log_{10}(\text{error})", font_size=28, color=self.ink()).next_to(fr_r, UP, buff=0.10)

        def err_curve(ts_arr, vals, col, sw=3.6):
            pts = [
                ax_r.c2p(float(t), float(np.clip(np.log10(max(1e-15, v)), -14.5, -0.7)))
                for t, v in zip(ts_arr[1:], vals[1:])
            ]
            return VMobject(color=col, stroke_width=sw).set_points_as_corners(pts)

        ce_b1 = err_curve(b1["t"], err1, self.highlight(), 3.6)
        ce_b2 = err_curve(b2["t"], err2, self.accent_alt(), 3.8)
        ce_g = DashedVMobject(err_curve(b2["t"], b2["g_res"], ManimColor("#4ADE80"), 3.2), num_dashes=28)

        leg_r = VGroup(
            _math_legend_entry(self, r"\text{BDF-1 } |x-x^*|", self.highlight(), font_size=21),
            _math_legend_entry(self, r"\text{BDF-2 } |x-x^*|", self.accent_alt(), font_size=21),
            _math_legend_entry(self, r"\text{Manifold } |g|", ManimColor("#4ADE80"), font_size=21),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to(ax_r.c2p(3.25, -8.5))

        # Beat 0 & 1: Headline + general coupled BDF-k DAE equations at bottom
        self.play_for_beat(0, FadeIn(headline), total_beats=12, frac=1.00)
        self.play_for_beat(1, Write(eq_bdfk), total_beats=12, frac=1.00)

        # Beat 2 & 3: Explicit BDF-1 (Backward Euler) and BDF-2 formulas
        self.play_for_beat(2, Write(eq_b12[0]), total_beats=12, frac=1.00)
        self.play_for_beat(3, Write(eq_b12[1]), total_beats=12, frac=1.00)

        # Beat 4: Emphasize coupled algebraic rule g(x_{n+1}, z_{n+1}) = 0
        self.play_for_beat(4, Indicate(eq_bdfk, color=ManimColor("#4ADE80"), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 5 & 6: Coupled 2x2 block Newton Jacobian J
        self.play_for_beat(5, Write(eq_jac), total_beats=12, frac=1.00)
        self.play_for_beat(6, Indicate(eq_jac, color=self.accent(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 7: Regular index-1 invertibility det(g_z) != 0 => nonsingular J
        self.play_for_beat(7, Write(jac_note), total_beats=12, frac=1.00)

        # Beat 8: Swap center formulas cleanly (fade out at frac=0.35) -> real nonlinear index-1 BDF run!
        self.play_for_beat(8, FadeOut(eq_b12), FadeOut(eq_jac), FadeOut(jac_note), total_beats=12, frac=0.35)
        self.play_for_beat(
            8, FadeIn(fr_l), FadeIn(xl_lab), FadeIn(yl_lab),
            Create(c_ref), Create(c_x), Create(c_z), FadeIn(leg_l),
            total_beats=12, frac=1.00)

        # Beat 9: Right semi-log error chart: BDF-2 >10x better than BDF-1 + |g| near Newton tolerance
        self.play_for_beat(
            9, FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab),
            Create(ce_b1), Create(ce_b2), Create(ce_g), FadeIn(leg_r),
            total_beats=12, frac=1.00)

        # Beat 10: Highlight BDF-2 curve & manifold lock
        self.play_for_beat(
            10, Indicate(ce_b2, color=self.accent_alt(), scale_factor=1.0),
            Indicate(ce_g, color=ManimColor("#4ADE80"), scale_factor=1.0),
            total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Scene 14 (Radau IIA 3D)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_l), FadeOut(xl_lab), FadeOut(yl_lab),
            FadeOut(c_ref), FadeOut(c_x), FadeOut(c_z), FadeOut(leg_l),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab),
            FadeOut(ce_b1), FadeOut(ce_b2), FadeOut(ce_g), FadeOut(leg_r), FadeOut(eq_bdfk))


# ---------------------------------------------------------------------------
# Scene 14: Stiffly Accurate Radau IIA Keeping 3D Pendulum Locked on Sphere (12 beats)
# ---------------------------------------------------------------------------

class RadauIiaHighIndex3DScene(SciVid3DScene):
    scene_id = "s14_radau_iia_high_index_3d"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            Axes, Create, DEGREES, Dot3D, DOWN, FadeIn, FadeOut, Indicate, Line,
            ManimColor, MathTex, OUT, RIGHT, Rotate, UP, VGroup, VMobject,
        )

        self.set_camera_orientation(phi=60 * DEGREES, theta=-50 * DEGREES)

        headline = self.make_text("Stiffly accurate Radau IIA locks orbits onto manifolds")
        headline.to_edge(UP, buff=0.34)

        cx, cy, cz = -1.85, 0.0, 0.0
        side = 3.05
        cube_center = np.array([cx, cy, cz])
        R = 0.88
        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.25)
        sphere = _make_sphere_wireframe(center=(cx, cy, cz), radius=R, color="#4A98B8", stroke_width=1.2, stroke_opacity=0.42)

        def to_world(q_vec):
            return cube_center + np.asarray(q_vec, dtype=float) * R

        # Compute real 3D spherical pendulum Radau IIA (GGL) vs Explicit Drift at same coarse dt = 0.05
        solver = SphericalPendulumSolver(length=1.0, mass=1.0, gravity=9.81)
        exact_init = solver.integrate_exact(theta0=1.05, phi0=-0.4, dtheta0=0.0, dphi0=2.05, t_end=0.1, dt=0.05)
        q0, v0 = exact_init["q"][0], exact_init["v"][0]
        rad_sol = solver.integrate_radau_iia_ggl(q0, v0, t_end=4.5, dt=0.05)
        exp_sol = solver.integrate_explicit_drift(q0, v0, t_end=4.5, dt=0.05, method="euler")

        half_in = 0.48 * side

        def clip_pts(q_arr):
            pts = []
            for qv in q_arr:
                pw = to_world(qv)
                if np.max(np.abs(pw - cube_center)) <= half_in:
                    pts.append(pw)
                elif len(pts) > 3:
                    break
            return pts

        rad_curve = VMobject(color=ManimColor("#4ADE80"), stroke_width=4.4)
        rad_curve.set_points_as_corners(clip_pts(rad_sol["q"]))

        exp_curve = VMobject(color=self.accent_alt(), stroke_width=4.0)
        exp_curve.set_points_as_corners(clip_pts(exp_sol["q"]))

        piv_dot = Dot3D(point=cube_center, radius=0.055, color=self.ink())
        start_dot = Dot3D(point=to_world(q0), radius=0.09, color=self.highlight())

        # Fixed-in-frame right HUD: 2-stage Radau IIA Butcher tableau + stiff accuracy + log residual mini-plot
        butcher = MathTex(
            r"\begin{array}{c|cc}"
            r"\tfrac{1}{3} & \tfrac{5}{12} & -\tfrac{1}{12} \\[2pt]"
            r"1 & \tfrac{3}{4} & \tfrac{1}{4} \\[2pt] \hline"
            r" & \tfrac{3}{4} & \tfrac{1}{4}"
            r"\end{array}",
            font_size=28, color=self.ink()).move_to([3.55, 1.88, 0.0])

        eq_sa = MathTex(r"c_s = 1,\; b^T = e_s^T A \;\Rightarrow\; y_{n+1} = Y_s", font_size=26, color=self.highlight()).move_to([3.55, 0.64, 0.0])

        # Fixed-in-frame semi-log |g(t)| mini-plot (strictly stroked HUD -> set_stroke only!)
        ax_g = Axes(
            x_range=[0.0, 4.5, 1.5], y_range=[-15.5, 1.2, 5.0],
            x_length=4.7, y_length=2.02,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([3.55, -1.38, 0.0])
        fr_g = _frame_axes(self, ax_g, (0.0, 4.5), (-15.5, 1.2), 1.9)
        g_hdr = MathTex(r"\log_{10} |g(t)|:\;\text{Explicit vs. Radau IIA}", font_size=24, color=self.ink()).next_to(fr_g, UP, buff=0.16)

        def res_line(sol, col, sw=3.4):
            pts = [
                ax_g.c2p(float(t), float(np.clip(np.log10(max(1e-15, g)), -15.2, 1.0)))
                for t, g in zip(sol["t"][1:], sol["g_err"][1:])
            ]
            return VMobject(color=col, stroke_width=sw).set_points_as_corners(pts)

        c_exp_g = res_line(exp_sol, self.accent_alt(), 3.4)
        c_rad_g = res_line(rad_sol, ManimColor("#4ADE80"), 3.8)

        eq_irk = MathTex(
            r"M(Y_i - y_n) = h\sum_{j=1}^{s} a_{ij}\, f(t_n + c_j h, Y_j), \qquad y_{n+1} = Y_s",
            font_size=31, color=self.ink()).to_edge(DOWN, buff=0.28)

        stroke_hud = [fr_g, c_exp_g, c_rad_g]
        text_hud = [headline, butcher, eq_sa, g_hdr, eq_irk]
        self.add_fixed_in_frame_mobjects(*stroke_hud, *text_hud)
        for m in stroke_hud:
            m.set_fill(opacity=0.0)
            m.set_stroke(opacity=0.0)
        for m in text_hud:
            m.set_opacity(0.0)

        world_grp = VGroup(cube, sphere, piv_dot, start_dot)

        # Beat 0: Headline + 1:1:1 cube + sphere + starting bob
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(cube), FadeIn(sphere), FadeIn(piv_dot), FadeIn(start_dot), total_beats=12, frac=1.00)

        # Beat 1 & 2: Implicit RK DAE stage equation with singular mass matrix M
        self.play_for_beat(1, eq_irk.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(2, Indicate(eq_irk, color=self.accent(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 3: Show explicit drifting curve peeling off the sphere + mini-plot frame
        self.play_for_beat(
            3, Create(exp_curve),
            fr_g.animate.set_stroke(opacity=1.0), g_hdr.animate.set_opacity(1.0), c_exp_g.animate.set_stroke(opacity=1.0),
            total_beats=12, frac=1.00)
        world_grp.add(exp_curve)

        # Beat 4 & 5: Reveal 2-stage Radau IIA Butcher tableau + stiff accuracy identity
        self.play_for_beat(4, butcher.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(5, Indicate(butcher, color=self.highlight(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 6: Highlight b^T = e_s^T A => y_{n+1} = Y_s (zero extrapolation drift!)
        self.play_for_beat(6, eq_sa.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 7 & 8: Draw genuine green Radau IIA 3D orbit locked on the sphere + residual below 1e-12!
        self.play_for_beat(7, Create(rad_curve), c_rad_g.animate.set_stroke(opacity=1.0), total_beats=12, frac=1.00)
        world_grp.add(rad_curve)
        self.play_for_beat(8, Rotate(world_grp, angle=0.45, axis=OUT, about_point=cube_center), total_beats=12, frac=1.00)

        # Beat 9 & 10: Second smooth 3D rotation & highlight stiff accuracy
        self.play_for_beat(9, Rotate(world_grp, angle=0.45, axis=OUT, about_point=cube_center), Indicate(eq_sa, color=ManimColor("#4ADE80"), scale_factor=1.0), total_beats=12, frac=1.00)
        self.play_for_beat(10, Indicate(eq_irk, color=self.highlight(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Scene 15 (Practical Checklist & Recap)
        self.fade_out_at_end(
            FadeOut(world_grp),
            *[m.animate.set_stroke(opacity=0.0) for m in stroke_hud],
            *[m.animate.set_opacity(0.0) for m in text_hud])


# ---------------------------------------------------------------------------
# Scene 15: Practical DAE Checklist, 4-Stage Roadmap & URL-Free Closing (10 beats)
# ---------------------------------------------------------------------------

class PracticalChecklistRecapScene(SciVidScene):
    scene_id = "s15_practical_checklist_recap"
    default_duration_s = 68.0

    def construct(self):
        from manim import (
            Arrow, DOWN, FadeIn, FadeOut, ManimColor, MathTex, RIGHT,
            RoundedRectangle, UP, VGroup,
        )

        headline = self.make_text("Check index, reduce, initialize, then solve implicitly")
        headline.to_edge(UP, buff=0.34)

        # ---- Part A (Beats 0..4): 4-Step Workflow Chain + 4 Domain Cards ----
        step_specs = [
            ("1. Check Index", r"\nu, \;\mathrm{rank}(M)", self.accent()),
            ("2. Reduce", r"\nu \ge 2 \to \text{GGL}", self.highlight()),
            ("3. Initialize", r"(y_0, \dot{y}_0) \in T\mathcal{M}", ManimColor("#4ADE80")),
            ("4. Solve", r"\text{BDF / Radau}", self.accent_alt()),
        ]
        step_xs = [-4.65, -1.55, 1.55, 4.65]
        step_cards = VGroup()
        step_borders = []
        step_arrows = VGroup()
        for idx, ((st_title, st_math, col), sx) in enumerate(zip(step_specs, step_xs)):
            box = RoundedRectangle(
                corner_radius=0.14, width=2.68, height=1.35,
                fill_color=ManimColor("#161E2E"), fill_opacity=0.95,
                stroke_color=ManimColor("#3A4760"), stroke_width=2.0).move_to([sx, 1.55, 0.0])
            t_m = self.make_text(st_title, color=col).scale(0.62).move_to([sx, 1.88, 0.0])
            m_m = MathTex(st_math, font_size=26, color=self.ink()).move_to([sx, 1.24, 0.0])
            step_borders.append((box, col))
            step_cards.add(VGroup(box, t_m, m_m))
            if idx < 3:
                arr = Arrow(
                    [sx + 1.38, 1.55, 0.0], [step_xs[idx + 1] - 1.38, 1.55, 0.0],
                    buff=0.02, color=self.ink(), stroke_width=2.6, max_tip_length_to_length_ratio=0.45)
                step_arrows.add(arr)

        dom_specs = [
            ("Circuits", r"\nu = 1", "BDF (IDA)", ManimColor("#4ADE80")),
            ("Chemistry", r"\nu = 1", "BDF / Radau", self.accent()),
            ("Navier-Stokes", r"\nu = 2", "Saddle BDF", self.highlight()),
            ("Multibody", r"\nu = 3 \to 2", "GGL + Radau", self.accent_alt()),
        ]
        dom_cards = VGroup()
        for (d_name, d_nu, d_sol, col), sx in zip(dom_specs, step_xs):
            box = RoundedRectangle(
                corner_radius=0.14, width=2.76, height=2.05,
                fill_color=ManimColor("#141C2B"), fill_opacity=0.95,
                stroke_color=col, stroke_width=1.8).move_to([sx, -1.05, 0.0])
            n_m = self.make_text(d_name, color=self.ink()).scale(0.62).move_to([sx, -0.45, 0.0])
            nu_m = MathTex(d_nu, font_size=30, color=col).move_to([sx, -1.05, 0.0])
            s_m = self.make_text(d_sol, color=ManimColor("#B8C7DC")).scale(0.56).move_to([sx, -1.66, 0.0])
            dom_cards.add(VGroup(box, n_m, nu_m, s_m))

        # ---- Part B (Beats 5..9): 4-Stage DAE Roadmap + URL-Free Closing Studio Card ----
        stage_specs = [
            ("1. Structure & Models", self.accent()),
            ("2. Differential Index", self.highlight()),
            ("3. Drift & Stabilization", self.accent_alt()),
            ("4. BDF & Radau IIA", ManimColor("#4ADE80")),
        ]
        road_cards = VGroup()
        road_borders = []
        for (r_title, col), sx in zip(stage_specs, step_xs):
            box = RoundedRectangle(
                corner_radius=0.14, width=2.84, height=1.65,
                fill_color=ManimColor("#161E2E"), fill_opacity=0.95,
                stroke_color=ManimColor("#3A4760"), stroke_width=2.0).move_to([sx, 0.90, 0.0])
            t_m = self.make_text(r_title, color=col).scale(0.56).move_to(box.get_center())
            road_borders.append((box, col))
            road_cards.add(VGroup(box, t_m))

        cta_box = RoundedRectangle(
            corner_radius=0.14, width=11.2, height=1.06,
            fill_color=ManimColor("#141E30"), fill_opacity=0.95,
            stroke_color=self.highlight(), stroke_width=2.6).move_to([0.0, -1.25, 0.0])
        cta_txt = self.make_text("Hands-on DAE Studio (18 Slides, 15 Labs)", color=self.highlight()).scale(0.88).move_to(cta_box.get_center())
        footer = self.make_text("Hands-on studio and open-source code linked below", color=self.accent()).scale(0.88).move_to([0.0, -2.60, 0.0])

        # Beat 0: Headline + 4-step workflow chain
        self.play_for_beat(0, FadeIn(headline), FadeIn(step_cards), FadeIn(step_arrows), total_beats=10, frac=1.00)

        # Beat 1: Highlight Step 1 (Check Index) + reveal 4 real-world domain cards
        self.play_for_beat(1, step_borders[0][0].animate.set_stroke(step_borders[0][1], width=3.8), FadeIn(dom_cards), total_beats=10, frac=1.00)

        # Beat 2: Highlight Step 2 (Reduce if nu >= 2)
        self.play_for_beat(
            2,
            step_borders[0][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            step_borders[1][0].animate.set_stroke(step_borders[1][1], width=3.8),
            total_beats=10, frac=1.00)

        # Beat 3: Highlight Step 3 (Consistent initialization)
        self.play_for_beat(
            3,
            step_borders[1][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            step_borders[2][0].animate.set_stroke(step_borders[2][1], width=3.8),
            total_beats=10, frac=1.00)

        # Beat 4: Highlight Step 4 (BDF / Radau IIA implicit solve)
        self.play_for_beat(
            4,
            step_borders[2][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            step_borders[3][0].animate.set_stroke(step_borders[3][1], width=3.8),
            total_beats=10, frac=1.00)

        # Beat 5: Swap cleanly to 4-stage DAE roadmap (split frac avoids parent+child clash)
        self.play_for_beat(5, FadeOut(step_cards), FadeOut(step_arrows), FadeOut(dom_cards), FadeIn(road_cards), total_beats=10, frac=0.50)
        self.play_for_beat(5, road_borders[0][0].animate.set_stroke(road_borders[0][1], width=3.8), total_beats=10, frac=1.00)

        # Beat 6: Highlight Stage 2 (Differential Index & Hidden Constraints)
        self.play_for_beat(
            6,
            road_borders[0][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            road_borders[1][0].animate.set_stroke(road_borders[1][1], width=3.8),
            total_beats=10, frac=1.00)

        # Beat 7: Highlight Stages 3 & 4 (Stabilization + Implicit Solvers) + reveal gold Studio banner
        self.play_for_beat(
            7,
            road_borders[1][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            road_borders[2][0].animate.set_stroke(road_borders[2][1], width=3.8),
            road_borders[3][0].animate.set_stroke(road_borders[3][1], width=3.8),
            FadeIn(cta_box), FadeIn(cta_txt),
            total_beats=10, frac=1.00)

        # Beat 8: Reset roadmap borders & reveal clean URL-free footer pointing below
        self.play_for_beat(
            8,
            road_borders[2][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            road_borders[3][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            FadeIn(footer),
            total_beats=10, frac=1.00)

        # Beat 9: Warm sign-off hold then smooth fade out
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(road_cards), FadeOut(cta_box), FadeOut(cta_txt), FadeOut(footer))
