"""Part I Manim scenes (s01 through s05): 3D Constrained Motion, ODE vs DAE, Semi-Explicit, Kirchhoff Circuit, Lagrange Pendulum."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from dae_solvers import (
    SphericalPendulumSolver,
    _frame_axes,
    _legend_entry,
    _make_cube_wireframe,
    _make_plot_axes,
    _make_sphere_wireframe,
    _math_legend_entry,
    _vec_arrow3d,
    semi_explicit_manifold,
    simulate_circuit_dae,
    simulate_planar_pendulum_exact,
    simulate_singular_perturbation,
    solve_semi_explicit_z,
)


# ---------------------------------------------------------------------------
# Scene 01: 3D Spherical Pendulum on Constraint Sphere vs. Free Fall & Drift (12 beats)
# ---------------------------------------------------------------------------

class MotionWithHardRulesScene(SciVid3DScene):
    scene_id = "s01_motion_with_hard_rules_3d"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            Create, DEGREES, Dot3D, DOWN, FadeIn, FadeOut, Indicate, Line,
            ManimColor, MathTex, OUT, RIGHT, Rotate, UP, VGroup, VMobject,
        )

        self.set_camera_orientation(phi=60 * DEGREES, theta=-52 * DEGREES)

        headline = self.make_text("Hard rules lock moving parts onto curved surfaces")
        headline.to_edge(UP, buff=0.34)

        # Exact 1:1:1 wireframe cube shifted left so right HUD stays wide open
        cx, cy, cz = -1.75, 0.0, 0.0
        side = 3.05
        cube_center = np.array([cx, cy, cz])
        scale = 0.88  # maps unit sphere L=1 comfortably inside 1:1:1 cube
        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.25)
        sphere = _make_sphere_wireframe(center=(cx, cy, cz), radius=scale, color="#4A98B8", stroke_width=1.2, stroke_opacity=0.42)

        def to_world(q_vec):
            return cube_center + np.asarray(q_vec, dtype=float) * scale

        # Compute genuine 3D orbits from SphericalPendulumSolver
        solver = SphericalPendulumSolver(length=1.0, mass=1.0, gravity=9.81)
        exact_sol = solver.integrate_exact(theta0=1.05, phi0=-0.45, dtheta0=0.0, dphi0=2.05, t_end=4.2, dt=0.015)
        q0 = exact_sol["q"][0]
        v0 = exact_sol["v"][0]
        fall_sol = solver.integrate_free_fall(q0, v0, t_end=0.36, dt=0.01)
        drift_sol = solver.integrate_explicit_drift(q0, v0, t_end=3.4, dt=0.045, method="euler")

        # Clip orbits cleanly inside the 1:1:1 box bounds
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

        exact_curve = VMobject(color=ManimColor("#4ADE80"), stroke_width=4.2)
        exact_curve.set_points_as_corners(clip_pts(exact_sol["q"]))

        fall_curve = VMobject(color=self.highlight(), stroke_width=3.8)
        fall_curve.set_points_as_corners(clip_pts(fall_sol["q"]))

        drift_curve = VMobject(color=self.accent_alt(), stroke_width=4.0)
        drift_curve.set_points_as_corners(clip_pts(drift_sol["q"]))

        # Pivot, rigid rod, bob, gravity vector, and inward constraint force vector (fast _vec_arrow3d)
        q_snap = exact_sol["q"][0]
        p_bob = to_world(q_snap)
        pivot_dot = Dot3D(point=cube_center, radius=0.055, color=self.ink())
        rod_line = Line(cube_center, p_bob, color=self.ink(), stroke_width=3.0)
        bob_dot = Dot3D(point=p_bob, radius=0.095, color=ManimColor("#4ADE80"))

        grav_arr = _vec_arrow3d(p_bob, p_bob + np.array([0.0, 0.0, -0.58]), color=self.accent(), stroke_width=4.2)
        dir_in = (cube_center - p_bob) / max(1e-6, float(np.linalg.norm(cube_center - p_bob)))
        fc_arr = _vec_arrow3d(p_bob, p_bob + dir_in * 0.68, color=self.accent_alt(), stroke_width=4.6)

        # Right fixed-in-frame HUD (strictly split stroked swatches vs filled text/math!)
        man_lbl = MathTex(r"\|\mathbf{q}\|^2 - L^2 = 0", font_size=34, color=self.accent()).move_to([3.65, 2.05, 0.0])
        fc_lbl = MathTex(r"\mathbf{F}_c = -2\lambda\mathbf{q}", font_size=34, color=self.accent_alt()).move_to([3.65, 1.25, 0.0])

        leg_y = [0.35, -0.35, -1.05]
        sw_fall = Line([1.45, leg_y[0], 0.0], [1.95, leg_y[0], 0.0], color=self.highlight(), stroke_width=4.6)
        tx_fall = MathTex(r"\text{Free-fall ODE}", font_size=28, color=self.highlight()).next_to(sw_fall, RIGHT, buff=0.18)

        sw_drift = Line([1.45, leg_y[1], 0.0], [1.95, leg_y[1], 0.0], color=self.accent_alt(), stroke_width=4.6)
        tx_drift = MathTex(r"\text{Explicit drift}", font_size=28, color=self.accent_alt()).next_to(sw_drift, RIGHT, buff=0.18)

        sw_lock = Line([1.45, leg_y[2], 0.0], [1.95, leg_y[2], 0.0], color=ManimColor("#4ADE80"), stroke_width=4.6)
        tx_lock = MathTex(r"\text{Constrained DAE}", font_size=28, color=ManimColor("#4ADE80")).next_to(sw_lock, RIGHT, buff=0.18)

        # Split bottom governing equation
        eq_lhs = MathTex(r"m\ddot{\mathbf{q}}", font_size=36, color=self.accent())
        eq_sgn = MathTex(r"=", font_size=36, color=self.ink())
        eq_rhs = MathTex(r"m\mathbf{g}_0 - 2\lambda\mathbf{q}, \quad \|\mathbf{q}\|^2 - L^2 = 0", font_size=36, color=self.highlight())
        eq_bot = VGroup(eq_lhs, eq_sgn, eq_rhs).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.30)

        stroke_hud = [sw_fall, sw_drift, sw_lock]
        text_hud = [headline, man_lbl, fc_lbl, tx_fall, tx_drift, tx_lock, eq_bot]
        self.add_fixed_in_frame_mobjects(*stroke_hud, *text_hud)
        for m in stroke_hud:
            m.set_fill(opacity=0.0)
            m.set_stroke(opacity=0.0)
        for m in text_hud:
            m.set_opacity(0.0)

        world_grp = VGroup(cube, sphere, pivot_dot, rod_line, bob_dot)

        # Beat 0: Headline + 1:1:1 cube + constraint sphere + bob & rod
        self.play_for_beat(
            0, headline.animate.set_opacity(1.0),
            FadeIn(cube), FadeIn(sphere), FadeIn(pivot_dot), FadeIn(rod_line), FadeIn(bob_dot),
            total_beats=12, frac=1.00)

        # Beat 1: Gravity vector pulling downward + sphere equation on HUD
        self.play_for_beat(1, FadeIn(grav_arr), man_lbl.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        world_grp.add(grav_arr)

        # Beat 2: Unconstrained free-fall ODE drops straight through the sphere
        self.play_for_beat(
            2, Create(fall_curve),
            sw_fall.animate.set_stroke(opacity=1.0), tx_fall.animate.set_opacity(1.0),
            total_beats=12, frac=1.00)
        world_grp.add(fall_curve)

        # Beat 3: Highlight constraint rule ||q||^2 - L^2 = 0
        self.play_for_beat(3, Indicate(man_lbl, color=self.accent()), total_beats=12, frac=1.00)

        # Beat 4: Reveal inward constraint force F_c = -2 lambda q
        self.play_for_beat(4, FadeIn(fc_arr), fc_lbl.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        world_grp.add(fc_arr)

        # Beat 5: Emphasize multiplier tension F_c
        self.play_for_beat(5, Indicate(fc_lbl, color=self.accent_alt()), total_beats=12, frac=1.00)

        # Beat 6 & 7: Explicit unstabilized stepping peels off the sphere
        self.play_for_beat(
            6, Create(drift_curve),
            sw_drift.animate.set_stroke(opacity=1.0), tx_drift.animate.set_opacity(1.0),
            total_beats=12, frac=1.00)
        world_grp.add(drift_curve)
        self.play_for_beat(7, Rotate(world_grp, angle=0.38, axis=OUT, about_point=cube_center), total_beats=12, frac=1.00)

        # Beat 8 & 9: Constrained green orbit glides locked on sphere ||q|| = L
        exact_curve.rotate(0.38, axis=OUT, about_point=cube_center)
        self.play_for_beat(
            8, Create(exact_curve),
            sw_lock.animate.set_stroke(opacity=1.0), tx_lock.animate.set_opacity(1.0),
            total_beats=12, frac=1.00)
        world_grp.add(exact_curve)
        self.play_for_beat(9, Rotate(world_grp, angle=0.42, axis=OUT, about_point=cube_center), total_beats=12, frac=1.00)

        # Beat 10: Reveal full governing DAE equation at bottom
        self.play_for_beat(10, eq_bot.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Scene 02
        self.fade_out_at_end(
            FadeOut(world_grp),
            *[m.animate.set_stroke(opacity=0.0) for m in stroke_hud],
            *[m.animate.set_opacity(0.0) for m in text_hud])


# ---------------------------------------------------------------------------
# Scene 02: Explicit ODE vs. Implicit DAE & Singular Mass Matrix Limit (11 beats)
# ---------------------------------------------------------------------------

class ExplicitOdeVsDaeScene(SciVidScene):
    scene_id = "s02_explicit_ode_vs_dae"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Arrow, Create, DashedVMobject, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, ManimColor, MathTex, RIGHT, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("A singular mass matrix locks fast states instantly")
        headline.to_edge(UP, buff=0.34)

        # Top formula cards (cleanly separated above plots before swapping or sitting on right)
        eq_ode = VGroup(
            MathTex(r"\dot{x}", font_size=34, color=self.accent()),
            MathTex(r"=", font_size=34, color=self.ink()),
            MathTex(r"f(t, x)", font_size=34, color=self.ink()),
        ).arrange(RIGHT, buff=0.22).move_to([-3.75, 2.38, 0.0])

        eq_imp = VGroup(
            MathTex(r"F(t, y, \dot{y})", font_size=34, color=self.highlight()),
            MathTex(r"=", font_size=34, color=self.ink()),
            MathTex(r"0", font_size=34, color=self.ink()),
        ).arrange(RIGHT, buff=0.22).move_to([3.35, 2.38, 0.0])

        eq_desc = MathTex(
            r"M\dot{y} = f(t, y),",
            r"\quad M = \begin{pmatrix} 1 & 0 \\ 0 & \varepsilon \end{pmatrix},",
            r"\quad \varepsilon \dot{z} = g(x, z)",
            font_size=31, color=self.ink(),
        ).to_edge(DOWN, buff=0.28)
        eq_desc[2].set_color(self.accent())

        eq_sing = MathTex(
            r"\varepsilon \dot{z} = g(x, z),",
            r"\quad \varepsilon \to 0 \implies \det M = 0,",
            r"\quad g(x, z) = 0",
            font_size=31,
        ).to_edge(DOWN, buff=0.28)
        eq_sing[0].set_color(self.accent())
        eq_sing[1].set_color(self.accent_alt())
        eq_sing[2].set_color(ManimColor("#4ADE80"))

        # Compute real singular perturbation solutions for eps = 0.5, 0.05, 0.0
        sol_hi = simulate_singular_perturbation(eps=0.45, x0=1.2, z0=-0.35, t_end=3.0, dt=0.01)
        sol_mid = simulate_singular_perturbation(eps=0.05, x0=1.2, z0=-0.35, t_end=3.0, dt=0.01)
        sol_dae = simulate_singular_perturbation(eps=0.0, x0=1.2, z0=-0.35, t_end=3.0, dt=0.01)

        # Left framed plot: Phase plane (x, z)
        ax_l, _, fr_l = _make_plot_axes(
            self, center=(-3.25, -0.08, 0.0), x_len=5.3, y_len=3.35,
            x_range=(-0.5, 1.35, 0.5), y_range=(-0.75, 1.45, 0.5))
        xl_lab = MathTex(r"x", font_size=32, color=self.ink()).next_to(fr_l, DOWN, buff=0.12)
        yl_lab = MathTex(r"z", font_size=32, color=self.ink()).next_to(fr_l, LEFT, buff=0.14)

        xs_m = np.linspace(-0.45, 1.32, 80)
        man_pts = [ax_l.c2p(float(xv), float(xv * xv - 0.55)) for xv in xs_m]
        man_curve = VMobject(color=self.accent(), stroke_width=3.6)
        man_curve.set_points_as_corners(man_pts)
        man_tag = MathTex(r"g(x,z)=0", font_size=26, color=self.accent()).move_to(ax_l.c2p(0.15, -0.10))

        def phase_curve(sol, col, sw=3.6):
            vm = VMobject(color=col, stroke_width=sw)
            vm.set_points_as_corners([ax_l.c2p(float(x), float(z)) for x, z in zip(sol["x"], sol["z"])])
            return vm

        c_hi_l = phase_curve(sol_hi, self.highlight(), 3.4)
        c_mid_l = phase_curve(sol_mid, self.accent_alt(), 3.6)
        c_dae_l = phase_curve(sol_dae, ManimColor("#4ADE80"), 4.0)
        snap_arr = Arrow(
            ax_l.c2p(1.2, -0.35), ax_l.c2p(1.2, 1.2 * 1.2 - 0.55),
            buff=0.04, color=ManimColor("#4ADE80"), stroke_width=4.0)
        dot_start = Dot(ax_l.c2p(1.2, -0.35), radius=0.075, color=self.highlight())

        # Right framed plot: Time trace z(t) showing boundary layer collapse
        ax_r, _, fr_r = _make_plot_axes(
            self, center=(3.30, -0.08, 0.0), x_len=5.3, y_len=3.35,
            x_range=(0.0, 3.0, 1.0), y_range=(-0.75, 1.45, 0.5))
        xr_lab = MathTex(r"t", font_size=32, color=self.ink()).next_to(fr_r, DOWN, buff=0.12)
        yr_lab = MathTex(r"z(t)", font_size=32, color=self.ink()).next_to(fr_r, LEFT, buff=0.14)

        def time_curve(sol, col, sw=3.6):
            vm = VMobject(color=col, stroke_width=sw)
            vm.set_points_as_corners([ax_r.c2p(float(t), float(z)) for t, z in zip(sol["t"], sol["z"])])
            return vm

        c_hi_r = time_curve(sol_hi, self.highlight(), 3.4)
        c_mid_r = time_curve(sol_mid, self.accent_alt(), 3.6)
        c_dae_r = DashedVMobject(time_curve(sol_dae, ManimColor("#4ADE80"), 3.6), num_dashes=26)

        leg_r = VGroup(
            _math_legend_entry(self, r"\varepsilon = 0.45", self.highlight(), font_size=24),
            _math_legend_entry(self, r"\varepsilon = 0.05", self.accent_alt(), font_size=24),
            _math_legend_entry(self, r"\varepsilon = 0\;\text{(DAE)}", ManimColor("#4ADE80"), font_size=24),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to(ax_r.c2p(2.05, 0.92))

        # Beat 0: Headline + explicit ODE x' = f(t, x)
        self.play_for_beat(0, FadeIn(headline), Write(eq_ode), total_beats=11, frac=0.65)
        self.play_for_beat(0, Indicate(eq_ode[0], color=self.accent(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 1: General implicit DAE F(t, y, y') = 0
        self.play_for_beat(1, Write(eq_imp), total_beats=11, frac=0.65)
        self.play_for_beat(1, Indicate(eq_imp[0], color=self.highlight(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 2 & 3: Descriptor matrix M y' = f(t, y) with M = diag(1, eps) & eps z' = g(x, z)
        self.play_for_beat(2, Write(eq_desc[0]), total_beats=11, frac=0.65)
        self.play_for_beat(2, Indicate(eq_desc[0], color=self.accent(), scale_factor=1.0), total_beats=11, frac=1.00)
        self.play_for_beat(3, Write(eq_desc[1]), Write(eq_desc[2]), total_beats=11, frac=0.60)
        self.play_for_beat(3, Indicate(eq_desc[1], color=self.highlight(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 4: Highlight eps z' = g(x, z), then reveal both framed plots + slow manifold g(x, z) = 0
        self.play_for_beat(4, Indicate(eq_desc[2], color=self.accent(), scale_factor=1.0), total_beats=11, frac=0.35)
        self.play_for_beat(
            4, FadeIn(fr_l), FadeIn(xl_lab), FadeIn(yl_lab), Create(man_curve), FadeIn(man_tag),
            FadeIn(dot_start), FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab),
            total_beats=11, frac=1.00)

        # Beat 5 & 6: Smooth ODE eps = 0.45 and eps = 0.05 curve into manifold
        self.play_for_beat(5, Create(c_hi_l), Create(c_hi_r), FadeIn(leg_r[0]), total_beats=11, frac=1.00)
        self.play_for_beat(
            6, Indicate(man_tag, color=self.accent(), scale_factor=1.0),
            Create(c_mid_l), Create(c_mid_r), FadeIn(leg_r[1]),
            total_beats=11, frac=1.00)

        # Beat 7: Steep boundary layer collapse as eps -> 0 (snap arrow + exact DAE)
        self.play_for_beat(
            7, Create(snap_arr), Create(c_dae_l), Create(c_dae_r), FadeIn(leg_r[2]),
            total_beats=11, frac=1.00)

        # Beat 8: Swap bottom equation cleanly -> self-contained eps z' = g(x,z), eps -> 0 => det M = 0, g(x,z) = 0
        self.play_for_beat(8, FadeOut(eq_desc[0]), FadeOut(eq_desc[1]), FadeOut(eq_desc[2]), total_beats=11, frac=0.25)
        self.play_for_beat(8, Write(eq_sing), total_beats=11, frac=0.65)
        self.play_for_beat(8, Indicate(eq_sing[1], color=self.highlight(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 9: Highlight algebraic rule g(x, z) = 0 on both bottom formula and manifold curve
        self.play_for_beat(
            9, Indicate(eq_sing[2], color=ManimColor("#4ADE80"), scale_factor=1.0),
            Indicate(man_tag, color=self.accent(), scale_factor=1.0),
            total_beats=11, frac=1.00)

        # Beat 10: Fade out cleanly into Scene 03
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(eq_ode), FadeOut(eq_imp), FadeOut(eq_sing),
            FadeOut(fr_l), FadeOut(xl_lab), FadeOut(yl_lab), FadeOut(man_curve), FadeOut(man_tag),
            FadeOut(dot_start), FadeOut(c_hi_l), FadeOut(c_mid_l), FadeOut(c_dae_l), FadeOut(snap_arr),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab), FadeOut(c_hi_r), FadeOut(c_mid_r),
            FadeOut(c_dae_r), FadeOut(leg_r))


# ---------------------------------------------------------------------------
# Scene 03: Semi-Explicit DAE Form & Algebraic Jacobian Fold Check (11 beats)
# ---------------------------------------------------------------------------

class SemiExplicitFormScene(SciVidScene):
    scene_id = "s03_semi_explicit_form"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Arrow, Create, DashedLine, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, ManimColor, MathTex, RIGHT, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Differential states move while algebraic states snap")
        headline.to_edge(UP, buff=0.34)

        # Left framed manifold plot: (x, z)
        ax, _, fr = _make_plot_axes(
            self, center=(-2.45, 0.05, 0.0), x_len=6.4, y_len=3.95,
            x_range=(-1.75, 1.75, 0.7), y_range=(-1.65, 1.65, 0.55))
        x_lab = MathTex(r"x(t)\;\text{(differential)}", font_size=30, color=self.accent()).next_to(fr, DOWN, buff=0.14)
        z_lab = MathTex(r"z(t)", font_size=30, color=self.highlight()).next_to(fr, LEFT, buff=0.14)

        # Compute regular monotone branch and singular fold branch from dae_solvers
        mono = semi_explicit_manifold("monotone", n_pts=140)
        fold = semi_explicit_manifold("fold", n_pts=160)

        mono_curve = VMobject(color=self.accent(), stroke_width=4.4)
        mono_curve.set_points_as_corners([ax.c2p(float(x), float(z)) for x, z in zip(mono["x"], mono["z"])])

        fold_pts = [ax.c2p(float(x), float(z)) for x, z in zip(fold["x"], fold["z"]) if abs(float(x)) <= 1.72]
        fold_curve = VMobject(color=self.accent_alt(), stroke_width=4.4)
        fold_curve.set_points_as_corners(fold_pts)

        # Active point sliding on monotone manifold from x = -0.95 -> x = +0.95
        x_a, x_b = -0.95, 0.95
        z_a, gz_a, _ = solve_semi_explicit_z(x_a, "monotone")
        z_b, gz_b, _ = solve_semi_explicit_z(x_b, "monotone")
        pa = ax.c2p(x_a, z_a)
        pb = ax.c2p(x_b, z_b)
        dot_st = Dot(pa, radius=0.095, color=self.highlight())
        guide_x = DashedLine(ax.c2p(x_a, -1.65), pa, color=self.accent(), stroke_width=2.0)
        guide_z = DashedLine(ax.c2p(-1.75, z_a), pa, color=self.highlight(), stroke_width=2.0)

        # Fold markers where g_z = 0
        fold_dots = VGroup()
        fold_tags = VGroup()
        for fx, fz in fold["folds"]:
            fp = ax.c2p(fx, fz)
            fold_dots.add(Dot(fp, radius=0.10, color=self.highlight()))
            side = RIGHT if fx > 0 else LEFT
            fold_tags.add(MathTex(r"g_z = 0", font_size=28, color=self.highlight()).next_to(fp, side, buff=0.16))

        # Right column notes & implicit function theorem
        eq_semi = MathTex(
            r"\dot{x} = f(t, x, z)",
            r",\quad ",
            r"0 = g(t, x, z)",
            font_size=34,
        ).to_edge(DOWN, buff=0.30)
        eq_semi[0].set_color(self.accent())
        eq_semi[1].set_color(self.ink())
        eq_semi[2].set_color(self.highlight())

        eq_branch = MathTex(r"z = \phi(t, x)", font_size=34, color=ManimColor("#4ADE80")).move_to([3.75, 1.55, 0.0])
        eq_gz = MathTex(r"\det\!\left(\frac{\partial g}{\partial z}\right) \neq 0", font_size=34, color=self.accent()).move_to([3.75, 0.50, 0.0])
        eq_ift = MathTex(r"\frac{\partial \phi}{\partial x} = -g_z^{-1} g_x", font_size=34, color=self.highlight()).move_to([3.75, -0.60, 0.0])
        eq_fold_warn = MathTex(r"\det(g_z) = 0 \;\Rightarrow\; \text{fold}", font_size=32, color=self.accent_alt()).move_to([3.75, -1.60, 0.0])

        # Beat 0: Headline + semi-explicit split at bottom
        self.play_for_beat(0, FadeIn(headline), Write(eq_semi), total_beats=11, frac=1.00)

        # Beat 1 & 2: Highlight differential x' = f and algebraic 0 = g
        self.play_for_beat(1, Indicate(eq_semi[0], color=self.accent(), scale_factor=1.0), total_beats=11, frac=1.00)
        self.play_for_beat(2, Indicate(eq_semi[2], color=self.highlight(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 3 & 4: Reveal framed (x, z) plot + monotone manifold + sliding state
        self.play_for_beat(3, FadeIn(fr), FadeIn(x_lab), FadeIn(z_lab), Create(mono_curve), total_beats=11, frac=1.00)
        guide_x2 = DashedLine(ax.c2p(x_b, -1.65), pb, color=self.accent(), stroke_width=2.0)
        guide_z2 = DashedLine(ax.c2p(-1.75, z_b), pb, color=self.highlight(), stroke_width=2.0)
        self.play_for_beat(4, FadeIn(dot_st), FadeIn(guide_x), FadeIn(guide_z), total_beats=11, frac=0.40)
        self.play_for_beat(
            4, dot_st.animate.move_to(pb),
            guide_x.animate.become(guide_x2), guide_z.animate.become(guide_z2),
            total_beats=11, frac=1.00)

        # Beat 5: Unique local branch z = phi(t, x)
        self.play_for_beat(5, Write(eq_branch), total_beats=11, frac=1.00)

        # Beat 6 & 7: Invertible algebraic Jacobian det(g_z) != 0 and IFT slope
        self.play_for_beat(6, Write(eq_gz), total_beats=11, frac=1.00)
        self.play_for_beat(7, Write(eq_ift), total_beats=11, frac=1.00)

        # Beat 8 & 9: Swap monotone curve cleanly to cubic fold curve & reveal g_z = 0 fold dots!
        self.play_for_beat(8, FadeOut(dot_st), FadeOut(guide_x), FadeOut(guide_z), FadeOut(mono_curve), total_beats=11, frac=0.35)
        self.play_for_beat(8, Create(fold_curve), total_beats=11, frac=1.00)
        self.play_for_beat(9, FadeIn(fold_dots), FadeIn(fold_tags), Write(eq_fold_warn), total_beats=11, frac=1.00)

        # Beat 10: Fade out cleanly into Scene 04 (Kirchhoff Circuit)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr), FadeOut(x_lab), FadeOut(z_lab),
            FadeOut(fold_curve), FadeOut(fold_dots), FadeOut(fold_tags),
            FadeOut(eq_semi), FadeOut(eq_branch), FadeOut(eq_gz), FadeOut(eq_ift), FadeOut(eq_fold_warn))


# ---------------------------------------------------------------------------
# Scene 04: Kirchhoff RC / RLC Circuit Index-1 DAE (12 beats)
# ---------------------------------------------------------------------------

class CircuitKirchhoffDaeScene(SciVidScene):
    scene_id = "s04_circuit_kirchhoff_dae"
    default_duration_s = 86.0

    def construct(self):
        from manim import (
            Brace, Circle, Create, DashedVMobject, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, Line, ManimColor, MathTex, Rectangle, RIGHT, UP,
            VGroup, VMobject, Write,
        )

        headline = self.make_text("Circuits mix smooth storage with instant node rules")
        headline.to_edge(UP, buff=0.34)

        # ---- Top-left: Crisp vector RC circuit schematic ----
        y_top, y_bot = 2.02, 0.62
        x_in, x_n1, x_c = -5.45, -2.95, -0.65
        wires = VGroup(
            Line([x_in, y_bot, 0.0], [x_c, y_bot, 0.0], color=self.ink(), stroke_width=2.4),
            Line([x_in, y_top, 0.0], [x_in, 1.56, 0.0], color=self.ink(), stroke_width=2.4),
            Line([x_in, 1.08, 0.0], [x_in, y_bot, 0.0], color=self.ink(), stroke_width=2.4),
            Line([x_in, y_top, 0.0], [x_c, y_top, 0.0], color=self.ink(), stroke_width=2.4),
            Line([x_n1, y_top, 0.0], [x_n1, y_bot, 0.0], color=self.ink(), stroke_width=2.4),
            Line([x_c, y_top, 0.0], [x_c, 1.44, 0.0], color=self.ink(), stroke_width=2.4),
            Line([x_c, 1.20, 0.0], [x_c, y_bot, 0.0], color=self.ink(), stroke_width=2.4),
        )
        src_circ = Circle(radius=0.24, color=self.accent(), fill_color=ManimColor("#101722"), fill_opacity=1.0, stroke_width=2.6).move_to([x_in, 1.32, 0.0])
        src_lbl = MathTex(r"v_{\mathrm{in}}", font_size=26, color=self.accent()).next_to(src_circ, LEFT, buff=0.10)

        def make_res(cx, cy, w_r, h_r):
            return Rectangle(width=w_r, height=h_r, fill_color=ManimColor("#1C2538"), fill_opacity=1.0, stroke_color=self.ink(), stroke_width=2.0).move_to([cx, cy, 0.0])

        r1_box = make_res(-4.20, y_top, 0.72, 0.24)
        r2_box = make_res(-1.80, y_top, 0.72, 0.24)
        r3_box = make_res(x_n1, 1.32, 0.24, 0.62)
        r1_lbl = MathTex(r"R_1", font_size=24, color=self.ink()).next_to(r1_box, UP, buff=0.07)
        r2_lbl = MathTex(r"R_2", font_size=24, color=self.ink()).next_to(r2_box, UP, buff=0.07)
        r3_lbl = MathTex(r"R_3", font_size=24, color=self.ink()).next_to(r3_box, RIGHT, buff=0.08)

        cap_p1 = Line([x_c - 0.26, 1.44, 0.0], [x_c + 0.26, 1.44, 0.0], color=self.accent_alt(), stroke_width=4.0)
        cap_p2 = Line([x_c - 0.26, 1.20, 0.0], [x_c + 0.26, 1.20, 0.0], color=self.accent_alt(), stroke_width=4.0)
        cap_lbl = MathTex(r"C", font_size=26, color=self.accent_alt()).next_to(cap_p1, RIGHT, buff=0.14)

        node_v1 = Dot([x_n1, y_top, 0.0], radius=0.085, color=ManimColor("#4ADE80"))
        lbl_v1 = MathTex(r"v_1", font_size=28, color=ManimColor("#4ADE80")).next_to(node_v1, UP, buff=0.10)
        node_vc = Dot([x_c, y_top, 0.0], radius=0.085, color=self.accent_alt())
        lbl_vc = MathTex(r"v_C", font_size=28, color=self.accent_alt()).next_to(node_vc, UP, buff=0.10)

        circuit_grp = VGroup(
            wires, src_circ, src_lbl, r1_box, r2_box, r3_box,
            r1_lbl, r2_lbl, r3_lbl, cap_p1, cap_p2, cap_lbl,
            node_v1, lbl_v1, node_vc, lbl_vc)

        # ---- Top-right: Governing equations + Singular descriptor matrix M with underbrace ----
        eq_ode_c = MathTex(r"C\dot{v}_C = \frac{v_1 - v_C}{R_2}", font_size=30, color=self.accent_alt()).move_to([3.35, 2.08, 0.0])
        eq_kcl = MathTex(
            r"0 = \frac{v_1 - v_{\mathrm{in}}}{R_1} + \frac{v_1 - v_C}{R_2} + \frac{v_1}{R_3}",
            font_size=28, color=ManimColor("#4ADE80")).move_to([3.35, 1.25, 0.0])

        m_c = MathTex(r"C", font_size=28, color=self.ink()).move_to([-0.24, 0.18, 0.0])
        m_01 = MathTex(r"0", font_size=28, color=self.ink()).move_to([0.24, 0.18, 0.0])
        m_10 = MathTex(r"0", font_size=28, color=self.ink()).move_to([-0.24, -0.18, 0.0])
        m_11 = MathTex(r"0", font_size=28, color=self.ink()).move_to([0.24, -0.18, 0.0])
        m_bot_row = VGroup(m_10, m_11)
        m_lpar = MathTex(
            r"\left(\vphantom{\begin{matrix} C \\ 0 \end{matrix}}\right.",
            font_size=28, color=self.ink()).next_to(VGroup(m_c, m_10), LEFT, buff=0.09)
        m_rpar = MathTex(
            r"\left.\vphantom{\begin{matrix} C \\ 0 \end{matrix}}\right)",
            font_size=28, color=self.ink()).next_to(VGroup(m_01, m_11), RIGHT, buff=0.09)
        m_mat_box = VGroup(m_lpar, m_c, m_01, m_bot_row, m_rpar)
        eq_mat_rhs = MathTex(
            r"\begin{pmatrix} \dot{v}_C \\ \dot{v}_1 \end{pmatrix} = \mathbf{A}\mathbf{v} + \mathbf{b}(t)",
            font_size=28, color=self.ink()).next_to(m_mat_box, RIGHT, buff=0.08)
        eq_mat_line = VGroup(m_mat_box, eq_mat_rhs).move_to([3.35, 1.85, 0.0])
        m_brace = Brace(m_mat_box, DOWN, buff=0.05, color=self.highlight())
        m_lbl = MathTex(r"M", font_size=26, color=self.highlight()).next_to(m_brace, DOWN, buff=0.04)

        eq_gz = MathTex(
            r"\frac{\partial g}{\partial v_1} = ",
            r"G_1 + G_2 + G_3",
            r" > 0 \;\; (\nu = 1)",
            font_size=28, color=self.highlight()).move_to([3.35, 0.45, 0.0])

        # ---- Bottom full-width framed real waveform plot from simulate_circuit_dae ----
        # Keep square-wave switches strictly interior (t = 2.2, 4.4 inside [0, 6.0]) -> flat final plateau
        sim = simulate_circuit_dae(topology="RC", wave="square", cap_c=0.75, r1=1.0, r2=0.8, r3=1.2, t_end=6.0, dt=0.02)
        ax, _, fr = _make_plot_axes(
            self, center=(-1.05, -1.78, 0.0), x_len=8.4, y_len=2.48,
            x_range=(0.0, 6.0, 1.5), y_range=(-0.55, 1.25, 0.45))
        t_lab = MathTex(r"t", font_size=30, color=self.ink()).next_to(fr, DOWN, buff=0.10)
        v_lab = MathTex(r"V(t)", font_size=30, color=self.ink()).next_to(fr, LEFT, buff=0.12)

        def trace(arr, col, sw=3.6):
            vm = VMobject(color=col, stroke_width=sw)
            vm.set_points_as_corners([ax.c2p(float(tv), float(vv)) for tv, vv in zip(sim["t"], arr)])
            return vm

        tr_in = DashedVMobject(trace(sim["v_in"], ManimColor("#8FA4C2"), 2.4), num_dashes=42)
        tr_v1 = trace(sim["v1"], ManimColor("#4ADE80"), 3.8)
        tr_vc = trace(sim["v_c"], self.accent_alt(), 4.2)

        leg_col = VGroup(
            _math_legend_entry(self, r"v_{\mathrm{in}}(t)", ManimColor("#8FA4C2"), font_size=26),
            _math_legend_entry(self, r"v_1(t)\;\text{(jumps)}", ManimColor("#4ADE80"), font_size=26),
            _math_legend_entry(self, r"v_C(t)\;\text{(smooth)}", self.accent_alt(), font_size=26),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([4.95, -1.76, 0.0])

        rlc_tag = MathTex(r"\text{RLC: } L\dot{i}_L = v_1 - v_C - R_2 i_L \;\; (\nu = 1)", font_size=26, color=self.accent()).move_to([3.35, -0.14, 0.0])

        # Beat 0: Headline + circuit schematic + highlight source and resistors as named
        self.play_for_beat(0, FadeIn(headline), FadeIn(circuit_grp), total_beats=12, frac=0.55)
        self.play_for_beat(
            0,
            Indicate(src_circ, color=self.accent(), scale_factor=1.0),
            Indicate(r1_box, color=self.highlight(), scale_factor=1.0),
            Indicate(r2_box, color=self.highlight(), scale_factor=1.0),
            Indicate(r3_box, color=self.highlight(), scale_factor=1.0),
            total_beats=12, frac=1.00)

        # Beat 1: Differential capacitor equation C v_C' = (v_1 - v_C)/R_2
        self.play_for_beat(
            1, Write(eq_ode_c),
            Indicate(cap_p1, color=self.accent_alt(), scale_factor=1.0),
            Indicate(cap_p2, color=self.accent_alt(), scale_factor=1.0),
            Indicate(cap_lbl, color=self.accent_alt(), scale_factor=1.0),
            total_beats=12, frac=1.00)

        # Beat 2 & 3: Algebraic node v_1 & Kirchhoff current balance = 0
        self.play_for_beat(
            2,
            Indicate(node_v1, color=ManimColor("#4ADE80"), scale_factor=1.0),
            Indicate(lbl_v1, color=ManimColor("#4ADE80"), scale_factor=1.0),
            total_beats=12, frac=0.50)
        self.play_for_beat(
            2,
            Indicate(r1_box, color=self.accent(), scale_factor=1.0),
            Indicate(r2_box, color=self.accent(), scale_factor=1.0),
            Indicate(r3_box, color=self.accent(), scale_factor=1.0),
            total_beats=12, frac=1.00)
        self.play_for_beat(3, Write(eq_kcl), total_beats=12, frac=1.00)

        # Beat 4: Swap equations cleanly to singular descriptor matrix M = diag(C, 0) with underbrace M
        self.play_for_beat(4, FadeOut(eq_ode_c), FadeOut(eq_kcl), total_beats=12, frac=0.30)
        self.play_for_beat(4, Write(eq_mat_line), FadeIn(m_brace), FadeIn(m_lbl), total_beats=12, frac=1.00)

        # Beat 5: Highlight C entry + capacitor C, then bottom [0, 0] row + green node v_1
        self.play_for_beat(
            5,
            Indicate(m_c, color=self.accent_alt(), scale_factor=1.0),
            Indicate(cap_p1, color=self.accent_alt(), scale_factor=1.0),
            Indicate(cap_p2, color=self.accent_alt(), scale_factor=1.0),
            Indicate(cap_lbl, color=self.accent_alt(), scale_factor=1.0),
            total_beats=12, frac=0.48)
        self.play_for_beat(
            5,
            Indicate(m_bot_row, color=ManimColor("#4ADE80"), scale_factor=1.0),
            Indicate(node_v1, color=ManimColor("#4ADE80"), scale_factor=1.0),
            Indicate(lbl_v1, color=ManimColor("#4ADE80"), scale_factor=1.0),
            total_beats=12, frac=1.00)

        # Beat 6: Invertible algebraic Jacobian G_1 + G_2 + G_3 > 0 + highlight resistors R_1, R_2, R_3
        self.play_for_beat(6, Write(eq_gz), total_beats=12, frac=0.50)
        self.play_for_beat(
            6,
            Indicate(eq_gz[1], color=self.highlight(), scale_factor=1.0),
            Indicate(r1_box, color=self.highlight(), scale_factor=1.0),
            Indicate(r1_lbl, color=self.highlight(), scale_factor=1.0),
            Indicate(r2_box, color=self.highlight(), scale_factor=1.0),
            Indicate(r2_lbl, color=self.highlight(), scale_factor=1.0),
            Indicate(r3_box, color=self.highlight(), scale_factor=1.0),
            Indicate(r3_lbl, color=self.highlight(), scale_factor=1.0),
            total_beats=12, frac=1.00)

        # Beat 7: Emphasize index-1 block invertibility, then fade in bottom V(t) axes right before waveforms
        self.play_for_beat(7, Indicate(eq_gz[2], color=self.highlight(), scale_factor=1.0), total_beats=12, frac=0.45)
        self.play_for_beat(7, FadeIn(fr), FadeIn(t_lab), FadeIn(v_lab), total_beats=12, frac=1.00)

        # Beat 8: Draw square-wave input v_in(t)
        self.play_for_beat(
            8, Create(tr_in), FadeIn(leg_col[0]),
            Indicate(src_circ, color=self.accent(), scale_factor=1.0),
            total_beats=12, frac=1.00)

        # Beat 9: Plot jumping algebraic node v_1(t) then smooth differential capacitor v_C(t)
        self.play_for_beat(9, Create(tr_v1), FadeIn(leg_col[1]), total_beats=12, frac=0.50)
        self.play_for_beat(9, Create(tr_vc), FadeIn(leg_col[2]), total_beats=12, frac=1.00)

        # Beat 10: RLC extension note stays index 1
        self.play_for_beat(10, Write(rlc_tag), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Scene 05
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(circuit_grp), FadeOut(eq_mat_line), FadeOut(m_brace), FadeOut(m_lbl),
            FadeOut(eq_gz), FadeOut(rlc_tag),
            FadeOut(fr), FadeOut(t_lab), FadeOut(v_lab), FadeOut(tr_in), FadeOut(tr_v1), FadeOut(tr_vc), FadeOut(leg_col))


# ---------------------------------------------------------------------------
# Scene 05: Cartesian Pendulum Lagrange DAE & Tension Multiplier (11 beats)
# ---------------------------------------------------------------------------

class PendulumLagrangeDaeScene(SciVidScene):
    scene_id = "s05_pendulum_lagrange_dae"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Arrow, Circle, Create, DashedLine, DashedVMobject, Dot, DOWN,
            FadeIn, FadeOut, Indicate, LEFT, Line, ManimColor, MathTex, RIGHT,
            Tex, UP, VGroup, VMobject, Write,
        )

        headline = Tex(
            r"Tension locks circular motion without appearing in $g$",
            font_size=self.font_size, color=self.ink(),
        )
        headline.to_edge(UP, buff=0.34)

        # Real high-angle planar pendulum showing positive tension and negative compression!
        sim = simulate_planar_pendulum_exact(theta0_deg=118.0, L=1.0, m=1.0, g0=9.81, t_end=4.4, dt=0.015)

        # ---- Left: Cartesian pendulum diagram ----
        piv = np.array([-3.55, 0.45, 0.0])
        R = 1.65
        circ = DashedVMobject(Circle(radius=R, color=self.accent(), stroke_width=2.4).move_to(piv), num_dashes=38)
        ax_h = Line(piv + [-R - 0.3, 0.0, 0.0], piv + [R + 0.3, 0.0, 0.0], color=ManimColor("#4A5C78"), stroke_width=1.3)
        ax_v = Line(piv + [0.0, -R - 0.3, 0.0], piv + [0.0, R + 0.3, 0.0], color=ManimColor("#4A5C78"), stroke_width=1.3)
        piv_dot = Dot(piv, radius=0.075, color=self.ink())

        # Snapshot near mid-swing (high speed, clear inward tension & tangent velocity)
        idx_snap = 42
        x_s, y_s = float(sim["x"][idx_snap]), float(sim["y"][idx_snap])
        u_s, v_s = float(sim["u"][idx_snap]), float(sim["v"][idx_snap])
        p_bob = piv + np.array([x_s * R, y_s * R, 0.0])
        rod = Line(piv, p_bob, color=self.ink(), stroke_width=3.2)
        bob = Dot(p_bob, radius=0.11, color=self.accent_alt())

        v_vec = np.array([u_s, v_s, 0.0])
        v_dir = v_vec / max(1e-6, float(np.linalg.norm(v_vec)))
        vel_arr = Arrow(p_bob, p_bob + v_dir * 0.92, buff=0.0, color=self.accent(), stroke_width=4.0)
        vel_lbl = MathTex(r"(u, v)", font_size=26, color=self.accent()).next_to(vel_arr, DOWN, buff=0.14)

        in_dir = (piv - p_bob) / max(1e-6, float(np.linalg.norm(piv - p_bob)))
        ten_arr = Arrow(p_bob, p_bob + in_dir * 1.02, buff=0.0, color=self.accent_alt(), stroke_width=4.4)
        ten_lbl = MathTex(r"-2\lambda\mathbf{q}", font_size=26, color=self.accent_alt()).next_to(
            [piv[0], -0.35, 0.0], LEFT, buff=0.18)

        # ---- Right: Framed real lambda(t) waveform plot ----
        ax_r, _, fr_r = _make_plot_axes(
            self, center=(2.85, 0.52, 0.0), x_len=6.1, y_len=3.25,
            x_range=(0.0, 4.4, 1.1), y_range=(-8.2, 26.0, 6.0))
        t_lab = MathTex(r"t\;\text{[s]}", font_size=28, color=self.ink()).next_to(fr_r, DOWN, buff=0.12)
        lam_lab = MathTex(r"\lambda(t)", font_size=30, color=self.accent_alt()).next_to(fr_r, LEFT, buff=0.12)

        zero_line = DashedLine(ax_r.c2p(0.0, 0.0), ax_r.c2p(4.4, 0.0), color=self.highlight(), stroke_width=2.0)
        zero_lbl = MathTex(r"\lambda = 0", font_size=24, color=self.highlight()).next_to(zero_line, RIGHT, buff=0.14)
        lam_curve = VMobject(color=self.accent_alt(), stroke_width=3.8)
        lam_curve.set_points_as_corners([ax_r.c2p(float(t), float(lv)) for t, lv in zip(sim["t"], sim["lam"])])

        peak_idx = int(np.argmax(sim["lam"]))
        min_idx = 40 + int(np.argmin(sim["lam"][40:140]))
        peak_dot = Dot(ax_r.c2p(float(sim["t"][peak_idx]), float(sim["lam"][peak_idx])), radius=0.08, color=ManimColor("#4ADE80"))
        peak_lbl = MathTex(r"\text{Tension } \lambda > 0", font_size=24, color=ManimColor("#4ADE80")).next_to(peak_dot, UP, buff=0.08)
        comp_dot = Dot(ax_r.c2p(float(sim["t"][min_idx]), float(sim["lam"][min_idx])), radius=0.08, color=self.highlight())
        comp_lbl = MathTex(r"\text{Compression } \lambda < 0", font_size=24, color=self.highlight()).next_to(comp_dot, DOWN, buff=0.07)

        # Bottom governing DAE + singular Jacobian reveal
        eq_pend = MathTex(
            r"m\dot{u} = -2\lambda x, \quad m\dot{v} = -mg_0 - 2\lambda y, \quad g(x,y) = x^2 + y^2 - L^2 = 0",
            font_size=30, color=self.ink()).to_edge(DOWN, buff=0.32)
        eq_sing = MathTex(
            r"\frac{\partial g}{\partial \lambda} = 0 \quad \Longrightarrow \quad \text{algebraic Jacobian is singular}",
            font_size=32, color=self.highlight()).to_edge(DOWN, buff=0.32)

        # Beat 0: Headline + Cartesian pendulum circle & pivot
        self.play_for_beat(0, FadeIn(headline), FadeIn(ax_h), FadeIn(ax_v), Create(circ), FadeIn(piv_dot), FadeIn(rod), FadeIn(bob), total_beats=11, frac=1.00)

        # Beat 1 & 2: Reveal full Cartesian Lagrange DAE at bottom
        self.play_for_beat(1, Write(eq_pend), total_beats=11, frac=1.00)
        self.play_for_beat(2, Indicate(eq_pend, color=self.accent(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 3: Show velocity arrow (u, v) and inward tension arrow -2 lambda q
        self.play_for_beat(3, Create(vel_arr), FadeIn(vel_lbl), Create(ten_arr), FadeIn(ten_lbl), total_beats=11, frac=1.00)

        # Beat 4: Reveal right lambda(t) framed chart + zero line & lambda = 0 label + real curve
        self.play_for_beat(4, FadeIn(fr_r), FadeIn(t_lab), FadeIn(lam_lab), Create(zero_line), FadeIn(zero_lbl), Create(lam_curve), total_beats=11, frac=1.00)

        # Beat 5: Highlight bottom-of-swing tension peak (lambda > 0)
        self.play_for_beat(5, FadeIn(peak_dot), FadeIn(peak_lbl), total_beats=11, frac=1.00)

        # Beat 6: Highlight high turnaround compression dip (lambda < 0)
        self.play_for_beat(6, FadeIn(comp_dot), FadeIn(comp_lbl), total_beats=11, frac=1.00)

        # Beat 7 & 8: Contrast g(x, y) = x^2 + y^2 - L^2 against circuit constraint
        self.play_for_beat(7, Indicate(circ, color=self.accent(), scale_factor=1.0), total_beats=11, frac=1.00)
        self.play_for_beat(8, FadeOut(eq_pend), total_beats=11, frac=0.35)
        self.play_for_beat(8, Write(eq_sing), total_beats=11, frac=1.00)

        # Beat 9: Highlight dg / dlambda = 0 singularity motivating differential index
        self.play_for_beat(9, Indicate(eq_sing, color=self.highlight(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 10: Smooth fade out into Part II (Differential Index)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(ax_h), FadeOut(ax_v), FadeOut(circ), FadeOut(piv_dot),
            FadeOut(rod), FadeOut(bob), FadeOut(vel_arr), FadeOut(vel_lbl), FadeOut(ten_arr), FadeOut(ten_lbl),
            FadeOut(fr_r), FadeOut(t_lab), FadeOut(lam_lab), FadeOut(zero_line), FadeOut(zero_lbl), FadeOut(lam_curve),
            FadeOut(peak_dot), FadeOut(peak_lbl), FadeOut(comp_dot), FadeOut(comp_lbl), FadeOut(eq_sing))
