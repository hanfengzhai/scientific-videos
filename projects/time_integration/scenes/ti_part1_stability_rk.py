"""Part I Manim scenes (s01 through s05): Marching in Time 3D, Error Order, Dahlquist 3D, Explicit RK & Adaptive Control."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from ti_solvers import (
    HamiltonianIntegrator,
    _frame_axes,
    _legend_entry,
    _make_cube_wireframe,
    _make_plot_axes,
    _math_legend_entry,
    _stability_hex,
    adaptive_rk23,
    forward_euler,
    local_vs_global_convergence,
    rk4_boundary_curve,
    rk4_stage_slopes,
    sharp_spike_ode,
    smooth_decay_ode,
    stability_surface_grid,
)


# ---------------------------------------------------------------------------
# Scene 01: 3D Phase-Space Orbit (q, p, E) — Forward Euler Spiral vs. Verlet Shell (12 beats)
# ---------------------------------------------------------------------------

class MarchingInTimeScene(SciVid3DScene):
    scene_id = "s01_marching_in_time_3d"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            Create, DEGREES, DOWN, FadeIn, FadeOut, Indicate, Line3D,
            ManimColor, MathTex, OUT, RIGHT, Rotate, UP, VGroup, VMobject, Write,
        )

        self.set_camera_orientation(phi=58 * DEGREES, theta=-55 * DEGREES)

        headline = self.make_text("Discrete time steps can drift off energy shells")
        headline.to_edge(UP, buff=0.36)
        self.add_fixed_in_frame_mobjects(headline)
        headline.set_opacity(0.0)

        # Exact 1:1:1 wireframe cube centered left so right HUD stays clear
        cx, cy, cz = -1.65, 0.0, 0.0
        side = 3.10
        half = 0.5 * side
        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.2)

        def map_qpe(q_val, p_val, e_val):
            # Map q, p in [-1.85, 1.85], E in [0.0, 1.95] cleanly inside 1:1:1 cube
            px = cx + max(-1.0, min(1.0, q_val / 1.95)) * (half * 0.88)
            py = cy + max(-1.0, min(1.0, p_val / 1.95)) * (half * 0.88)
            pz = cz - half * 0.84 + max(0.0, min(1.0, e_val / 1.95)) * (side * 0.82)
            return np.array([px, py, pz])

        # Reference energy paraboloid ribs + exact constant energy circle at E = 0.5
        bowl_ribs = VGroup()
        for r_ring in (0.65, 1.0, 1.45):
            e_r = 0.5 * r_ring * r_ring
            pts_r = [map_qpe(r_ring * math.cos(th), r_ring * math.sin(th), e_r)
                     for th in np.linspace(0.0, 2.0 * math.pi, 64)]
            ring = VMobject(color=ManimColor("#4A607D"), stroke_width=1.2, stroke_opacity=0.55)
            ring.set_points_as_corners(pts_r)
            bowl_ribs.add(ring)

        exact_pts = [map_qpe(math.cos(th), -math.sin(th), 0.5) for th in np.linspace(0.0, 2.0 * math.pi, 96)]
        exact_ring = VMobject(color=self.ink(), stroke_width=3.0)
        exact_ring.set_points_as_corners(exact_pts)

        # Genuine Forward Euler & Stormer-Verlet trajectories from ti_solvers
        ham = HamiltonianIntegrator()
        fe_sol = ham.integrate_harmonic("fe", q0=1.0, p0=0.0, omega=1.0, t_end=15.0, dt=0.22)
        vl_sol = ham.integrate_harmonic("verlet", q0=1.0, p0=0.0, omega=1.0, t_end=15.0, dt=0.22)

        fe_pts = [map_qpe(q, p, e) for q, p, e in zip(fe_sol["q"], fe_sol["p"], fe_sol["E"]) if e <= 1.92]
        fe_curve = VMobject(color=self.accent_alt(), stroke_width=4.4)
        fe_curve.set_points_as_corners(fe_pts)

        vl_pts = [map_qpe(q, p, e) for q, p, e in zip(vl_sol["q"], vl_sol["p"], vl_sol["E"])]
        vl_curve = VMobject(color=ManimColor("#4ADE80"), stroke_width=4.2)
        vl_curve.set_points_as_corners(vl_pts)

        # Axis tags on cube corner (fixed-in-frame right HUD legend & equations)
        ax_hud = MathTex(r"(q,\; p,\; E)", font_size=36, color=self.ink()).move_to([3.70, 2.05, 0.0])
        fe_hud = _math_legend_entry(self, r"\text{Forward Euler: } E_n \uparrow", self.accent_alt(), font_size=30).move_to([3.70, 1.15, 0.0])
        vl_hud = _math_legend_entry(self, r"\text{Verlet: } \Delta E \approx 0", ManimColor("#4ADE80"), font_size=30).move_to([3.70, 0.35, 0.0])

        ode_lhs = MathTex(r"\dot{y}", font_size=38, color=self.accent())
        ode_eq = MathTex(r"=", font_size=38, color=self.ink())
        ode_rhs = MathTex(r"f(t, y), \quad y(t_0) = y_0", font_size=38, color=self.highlight())
        eq_ode = VGroup(ode_lhs, ode_eq, ode_rhs).arrange(RIGHT, buff=0.28).to_edge(DOWN, buff=0.34)

        map_lhs = MathTex(r"y_{n+1}", font_size=36, color=self.accent())
        map_eq = MathTex(r"=", font_size=36, color=self.ink())
        map_rhs = MathTex(r"\Phi_{\Delta t}(y_n)", font_size=36, color=self.highlight())
        eq_map = VGroup(map_lhs, map_eq, map_rhs).arrange(RIGHT, buff=0.22).move_to([3.70, -0.75, 0.0])

        self.add_fixed_in_frame_mobjects(ax_hud, fe_hud, vl_hud, eq_ode, eq_map)
        for m in (ax_hud, fe_hud, vl_hud, eq_ode, eq_map):
            m.set_opacity(0.0)

        # Beat 0: Headline + 1:1:1 cube + energy bowl ribs
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(cube), FadeIn(bowl_ribs), total_beats=12, frac=1.00)

        # Beat 1: (q, p, E) HUD tag + exact energy ring
        self.play_for_beat(1, ax_hud.animate.set_opacity(1.0), Create(exact_ring), total_beats=12, frac=1.00)

        # Beat 2: Gentle 3D turn + highlight pulse on closed constant-energy ring (split frac avoids parent+child clash)
        world_grp = VGroup(cube, bowl_ribs, exact_ring)
        self.play_for_beat(2, Rotate(world_grp, angle=0.32, axis=OUT, about_point=np.array([cx, cy, cz])), total_beats=12, frac=0.55)
        self.play_for_beat(2, Indicate(exact_ring, color=self.highlight(), scale_factor=1.08), total_beats=12, frac=1.00)

        # Beat 3: Forward Euler spirals out and climbs up the energy bowl
        fe_curve.rotate(0.32, axis=OUT, about_point=np.array([cx, cy, cz]))
        vl_curve.rotate(0.32, axis=OUT, about_point=np.array([cx, cy, cz]))
        self.play_for_beat(3, Create(fe_curve), fe_hud.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 4 & 5: Rotate 3D scene so climbing spiral stands out clearly
        world_grp.add(fe_curve)
        self.play_for_beat(4, Rotate(world_grp, angle=0.45, axis=OUT, about_point=np.array([cx, cy, cz])), total_beats=12, frac=1.00)
        self.play_for_beat(5, Indicate(fe_hud, color=self.accent_alt()), total_beats=12, frac=1.00)

        # Beat 6: Geometric Verlet orbit hugs the flat energy shell
        vl_curve.rotate(0.45, axis=OUT, about_point=np.array([cx, cy, cz]))
        self.play_for_beat(6, Create(vl_curve), vl_hud.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        world_grp.add(vl_curve)

        # Beat 7: Rotate softly & indicate Verlet stability
        self.play_for_beat(7, Rotate(world_grp, angle=0.35, axis=OUT, about_point=np.array([cx, cy, cz])), Indicate(vl_hud, color=ManimColor("#4ADE80")), total_beats=12, frac=1.00)

        # Beat 8: Reveal governing ODE y' = f(t, y)
        self.play_for_beat(8, eq_ode.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 9: Highlight state y and rate rule f(t, y)
        self.play_for_beat(9, Indicate(ode_lhs, color=self.accent()), Indicate(ode_rhs, color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 10: Reveal discrete step map y_{n+1} = Phi_{dt}(y_n)
        self.play_for_beat(10, eq_map.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Scene 02 (Local vs Global Error)
        self.fade_out_at_end(
            FadeOut(world_grp),
            headline.animate.set_opacity(0.0), ax_hud.animate.set_opacity(0.0),
            fe_hud.animate.set_opacity(0.0), vl_hud.animate.set_opacity(0.0),
            eq_ode.animate.set_opacity(0.0), eq_map.animate.set_opacity(0.0))


# ---------------------------------------------------------------------------
# Scene 02: Local Truncation Error O(dt^{p+1}) vs. Global Error O(dt^p) (11 beats)
# ---------------------------------------------------------------------------

class LocalVsGlobalErrorScene(SciVidScene):
    scene_id = "s02_local_vs_global_error"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Axes, Create, DashedLine, DashedVMobject, Dot, DOWN, FadeIn,
            FadeOut, Indicate, LEFT, Line, ManimColor, MathTex, RIGHT, UP,
            VGroup, Write,
        )

        headline = self.make_text("Many small local errors build global drift")
        headline.to_edge(UP, buff=0.36)

        prob = smooth_decay_ode()
        f, exact, y0, t_end = prob["f"], prob["exact"], prob["y0"], prob["t_end"]

        # Left framed plot: exact curve vs 1-step local jump and multi-step Forward Euler drift
        ax_l, _, fr_l = _make_plot_axes(
            self, center=(-3.25, 0.15, 0.0), x_len=5.5, y_len=3.6,
            x_range=(0.0, 2.0, 0.5), y_range=(0.38, 1.28, 0.25))
        xl_lab = MathTex("t", font_size=34, color=self.ink()).next_to(fr_l, DOWN, buff=0.14)
        yl_lab = MathTex("y(t)", font_size=34, color=self.ink()).next_to(fr_l, UP, buff=0.12)

        ex_curve = ax_l.plot(exact, x_range=[0.0, 2.0], color=self.ink(), stroke_width=3.6)

        # Single step of dt_single = 0.65 starting at t = 0 so vertical red tau_n gap is clearly legible
        dt_single = 0.65
        dt_demo = 0.50
        y1_fe = y0 + dt_single * f(0.0, y0)
        y1_ex = exact(dt_single)
        step1_line = Line(ax_l.c2p(0.0, y0), ax_l.c2p(dt_single, y1_fe), color=self.highlight(), stroke_width=4.4)
        dot_start = Dot(ax_l.c2p(0.0, y0), radius=0.075, color=self.ink())
        dot_fe1 = Dot(ax_l.c2p(dt_single, y1_fe), radius=0.060, color=self.highlight())
        dot_ex1 = Dot(ax_l.c2p(dt_single, y1_ex), radius=0.060, color=self.ink())
        tau_seg = Line(ax_l.c2p(dt_single, y1_ex), ax_l.c2p(dt_single, y1_fe), color=self.accent_alt(), stroke_width=5.5)
        tau_lbl = MathTex(r"\tau_n", font_size=32, color=self.accent_alt()).move_to(dot_fe1.get_center() + RIGHT * 0.32 + UP * 0.24)

        # Full 4-step Forward Euler path from 0 to 2.0
        fe_demo = forward_euler(f, y0, 0.0, 2.0, dt_demo)
        fe_segs = VGroup(*[
            Line(ax_l.c2p(fe_demo["t"][k], fe_demo["y"][k]),
                 ax_l.c2p(fe_demo["t"][k + 1], fe_demo["y"][k + 1]),
                 color=self.accent_alt(), stroke_width=4.0)
            for k in range(len(fe_demo["t"]) - 1)
        ])
        fe_dots = VGroup(*[Dot(ax_l.c2p(tv, yv), radius=0.075, color=self.accent_alt()) for tv, yv in zip(fe_demo["t"][1:], fe_demo["y"][1:])])
        en_seg = Line(ax_l.c2p(2.0, exact(2.0)), ax_l.c2p(2.0, float(fe_demo["y"][-1])), color=self.highlight(), stroke_width=5.5)
        en_lbl = MathTex(r"e_N", font_size=32, color=self.highlight()).next_to(en_seg, RIGHT, buff=0.14)

        # Right framed log-log convergence plot from real solver data
        conv = local_vs_global_convergence(dts=(0.4, 0.2, 0.1, 0.05))
        ldts = np.log10(conv["dts"])
        ax_r = Axes(
            x_range=[-1.45, -0.25, 0.4], y_range=[-7.6, -0.4, 2.0],
            x_length=5.4, y_length=3.6,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([3.35, 0.15, 0.0])
        fr_r = _frame_axes(self, ax_r, (-1.45, -0.25), (-7.6, -0.4), 2.1)
        xr_lab = MathTex(r"\log \Delta t", font_size=32, color=self.ink()).next_to(fr_r, DOWN, buff=0.14)
        yr_lab = MathTex(r"\log \|e_N\|", font_size=32, color=self.ink()).next_to(fr_r, UP, buff=0.12)

        c_fe = ax_r.plot_line_graph(ldts, np.log10(conv["fe_global"]), add_vertex_dots=True, line_color=self.accent_alt(), stroke_width=4.0)
        c_rk2 = ax_r.plot_line_graph(ldts, np.log10(conv["rk2_global"]), add_vertex_dots=True, line_color=self.highlight(), stroke_width=4.0)
        c_rk4 = ax_r.plot_line_graph(ldts, np.log10(conv["rk4_global"]), add_vertex_dots=True, line_color=ManimColor("#4ADE80"), stroke_width=4.0)

        lbl_fe = MathTex(r"\text{FE } (p=1)", font_size=26, color=self.accent_alt()).move_to(ax_r.c2p(-0.98, -1.05))
        lbl_rk2 = MathTex(r"\text{RK2 } (p=2)", font_size=26, color=self.highlight()).move_to(ax_r.c2p(-0.95, -2.65))
        lbl_rk4 = MathTex(r"\text{RK4 } (p=4)", font_size=26, color=ManimColor("#4ADE80")).move_to(ax_r.c2p(-0.88, -5.85))

        # Split bottom equation
        eq_loc = MathTex(r"\tau_n = \mathcal{O}(\Delta t^{p+1})", font_size=36, color=self.accent_alt())
        eq_arr = MathTex(r"\xrightarrow{N = T/\Delta t}", font_size=34, color=self.ink())
        eq_glb = MathTex(r"\|e_N\| = \mathcal{O}(\Delta t^p)", font_size=36, color=self.highlight())
        eq_bot = VGroup(eq_loc, eq_arr, eq_glb).arrange(RIGHT, buff=0.30).to_edge(DOWN, buff=0.30)

        # Beat 0: Headline + left plot + exact curve + single jump
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr_l), FadeIn(xl_lab), FadeIn(yl_lab), Create(ex_curve), FadeIn(dot_start), Create(step1_line), FadeIn(dot_fe1), total_beats=11, frac=1.00)

        # Beat 1: Local truncation gap tau_n
        self.play_for_beat(1, FadeIn(dot_ex1), Create(tau_seg), FadeIn(tau_lbl), total_beats=11, frac=1.00)

        # Beat 2: Local error scaling tau_n = O(dt^{p+1})
        self.play_for_beat(2, Write(eq_loc), total_beats=11, frac=1.00)

        # Beat 3: Pause & indicate tau_n vs full time horizon
        self.play_for_beat(3, Indicate(tau_seg, color=self.accent_alt()), total_beats=11, frac=1.00)

        # Beat 4 & 5: Chain N = T / dt steps across [0, T]
        self.play_for_beat(4, FadeOut(step1_line), FadeOut(dot_fe1), FadeOut(dot_ex1), FadeOut(tau_seg), FadeOut(tau_lbl), Create(fe_segs), FadeIn(fe_dots), total_beats=11, frac=1.00)
        self.play_for_beat(5, Write(eq_arr), total_beats=11, frac=1.00)

        # Beat 6 & 7: Global error e_N at t_N = T drops by one power to O(dt^p)
        self.play_for_beat(6, Create(en_seg), FadeIn(en_lbl), total_beats=11, frac=1.00)
        self.play_for_beat(7, Write(eq_glb), total_beats=11, frac=1.00)

        # Beat 8: Reveal right log-log global error chart
        self.play_for_beat(8, FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), total_beats=11, frac=1.00)

        # Beat 9: Draw FE (slope 1), RK2 (slope 2), and RK4 (slope 4) convergence lines
        self.play_for_beat(9, Create(c_fe), FadeIn(lbl_fe), Create(c_rk2), FadeIn(lbl_rk2), Create(c_rk4), FadeIn(lbl_rk4), total_beats=11, frac=1.00)

        # Beat 10: Clean handoff into Dahlquist stability 3D scene
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_l), FadeOut(xl_lab), FadeOut(yl_lab),
            FadeOut(ex_curve), FadeOut(dot_start), FadeOut(fe_segs), FadeOut(fe_dots),
            FadeOut(en_seg), FadeOut(en_lbl), FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab),
            FadeOut(c_fe), FadeOut(c_rk2), FadeOut(c_rk4), FadeOut(lbl_fe), FadeOut(lbl_rk2), FadeOut(lbl_rk4),
            FadeOut(eq_bot))


# ---------------------------------------------------------------------------
# Scene 03: Dahlquist Test & 3D |R(z)| Stability Surface in 1:1:1 Cube (12 beats)
# ---------------------------------------------------------------------------

class DahlquistStabilityScene(SciVid3DScene):
    scene_id = "s03_dahlquist_and_stability_3d"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            Circle, Create, DEGREES, DOWN, FadeIn, FadeOut, Indicate, Line,
            ManimColor, MathTex, OUT, Polygon, RIGHT, Rotate, Transform, UP, VGroup, Write,
        )

        self.set_camera_orientation(phi=58 * DEGREES, theta=-58 * DEGREES)

        headline = self.make_text("Stability depends on the complex growth surface")
        headline.to_edge(UP, buff=0.36)
        self.add_fixed_in_frame_mobjects(headline)
        headline.set_opacity(0.0)

        cx, cy, cz = -1.65, 0.0, 0.0
        side = 3.10
        half = 0.5 * side
        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.2)

        re_lim = (-2.6, 1.6)
        im_lim = (-2.1, 2.1)
        cap = 2.0

        def map_z_mag(re_v, im_v, mag_v):
            nx = (re_v - re_lim[0]) / (re_lim[1] - re_lim[0])
            ny = (im_v - im_lim[0]) / (im_lim[1] - im_lim[0])
            nz = max(0.0, min(1.0, mag_v / cap))
            px = cx + (nx - 0.5) * (side * 0.88)
            py = cy + (ny - 0.5) * (side * 0.88)
            pz = cz + (nz - 0.5) * (side * 0.84)
            return np.array([px, py, pz])

        def build_surface(method):
            re_v, im_v, mag = stability_surface_grid(method, re_lim=re_lim, im_lim=im_lim, n_re=18, n_im=18, cap=cap)
            surf = VGroup()
            for j in range(len(im_v) - 1):
                for i in range(len(re_v) - 1):
                    p00 = map_z_mag(re_v[i], im_v[j], mag[j, i])
                    p10 = map_z_mag(re_v[i + 1], im_v[j], mag[j, i + 1])
                    p11 = map_z_mag(re_v[i + 1], im_v[j + 1], mag[j + 1, i + 1])
                    p01 = map_z_mag(re_v[i], im_v[j + 1], mag[j + 1, i])
                    m_avg = 0.25 * (mag[j, i] + mag[j, i + 1] + mag[j + 1, i + 1] + mag[j + 1, i])
                    poly = Polygon(
                        p00, p10, p11, p01,
                        fill_color=ManimColor(_stability_hex(m_avg)),
                        fill_opacity=0.86,
                        stroke_color=ManimColor("#101722"), stroke_width=0.5, stroke_opacity=0.45)
                    poly.set_shade_in_3d(False)
                    surf.add(poly)
            return surf

        surf_fe = build_surface("fe")
        surf_be = build_surface("be")

        # Subdivided 12x12 horizontal grid at |R(z)| = 1 for clean Cairo 3D depth sorting
        n_plane = 12
        p_re = np.linspace(re_lim[0], re_lim[1], n_plane + 1)
        p_im = np.linspace(im_lim[0], im_lim[1], n_plane + 1)
        plane_1 = VGroup()
        for j in range(n_plane):
            for i in range(n_plane):
                tile = Polygon(
                    map_z_mag(p_re[i], p_im[j], 1.0),
                    map_z_mag(p_re[i + 1], p_im[j], 1.0),
                    map_z_mag(p_re[i + 1], p_im[j + 1], 1.0),
                    map_z_mag(p_re[i], p_im[j + 1], 1.0),
                    fill_color=self.highlight(), fill_opacity=0.14,
                    stroke_color=self.highlight(), stroke_width=0.45, stroke_opacity=0.30)
                tile.set_shade_in_3d(False)
                plane_1.add(tile)
        for k in range(n_plane):
            for p_a, p_b in (
                (map_z_mag(p_re[k], im_lim[0], 1.0), map_z_mag(p_re[k + 1], im_lim[0], 1.0)),
                (map_z_mag(p_re[k], im_lim[1], 1.0), map_z_mag(p_re[k + 1], im_lim[1], 1.0)),
                (map_z_mag(re_lim[0], p_im[k], 1.0), map_z_mag(re_lim[0], p_im[k + 1], 1.0)),
                (map_z_mag(re_lim[1], p_im[k], 1.0), map_z_mag(re_lim[1], p_im[k + 1], 1.0)),
            ):
                edge = Line(p_a, p_b, color=self.highlight(), stroke_width=2.0, stroke_opacity=0.85)
                edge.set_shade_in_3d(False)
                plane_1.add(edge)

        # Right HUD equations
        eq_test = MathTex(r"\dot{y} = \lambda y, \quad z = \lambda \Delta t", font_size=34, color=self.ink()).move_to([3.65, 2.05, 0.0])
        eq_gain = MathTex(r"y_{n+1} = R(z)\, y_n, \quad |R(z)| \le 1", font_size=32, color=self.highlight()).move_to([3.65, 1.15, 0.0])
        eq_fe = MathTex(r"R_{\mathrm{FE}}(z) = 1 + z", font_size=34, color=self.accent_alt()).move_to([3.65, 0.15, 0.0])
        eq_be = MathTex(r"R_{\mathrm{BE}}(z) = \frac{1}{1 - z}", font_size=34, color=self.accent()).move_to([3.65, 0.15, 0.0])
        eq_astab = MathTex(r"\text{A-stable: } \mathbb{C}^- \subseteq \mathcal{S}", font_size=32, color=ManimColor("#4ADE80")).move_to([3.65, -0.85, 0.0])
        eq_cn = MathTex(r"R_{\theta}(z) = \frac{1 + (1-\theta)z}{1 - \theta z} \; (\theta = \tfrac{1}{2})", font_size=32, color=self.highlight()).to_edge(DOWN, buff=0.34)

        self.add_fixed_in_frame_mobjects(eq_test, eq_gain, eq_fe, eq_be, eq_astab, eq_cn)
        for m in (eq_test, eq_gain, eq_fe, eq_be, eq_astab, eq_cn):
            m.set_opacity(0.0)

        # Beat 0 & 1: Headline + Dahlquist test ODE y' = lambda y
        self.play_for_beat(0, headline.animate.set_opacity(1.0), eq_test.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(1, Indicate(eq_test, color=self.accent()), total_beats=12, frac=1.00)

        # Beat 2 & 3: z = lambda dt & y_{n+1} = R(z) y_n
        self.play_for_beat(2, eq_gain.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(3, Indicate(eq_gain, color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 4 & 5: Reveal 1:1:1 3D cube and |R(z)| = 1 threshold slice
        self.play_for_beat(4, FadeIn(cube), total_beats=12, frac=1.00)
        self.play_for_beat(5, FadeIn(plane_1), total_beats=12, frac=1.00)

        # Beat 6 & 7: Forward Euler cone |1 + z| dipping inside bounded disk
        self.play_for_beat(6, FadeIn(surf_fe), eq_fe.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(
            7,
            Rotate(VGroup(cube, plane_1, surf_fe), angle=0.35, axis=OUT, about_point=np.array([cx, cy, cz])),
            total_beats=12, frac=1.00)

        # Beat 8 & 9: Swap to Backward Euler surface covering entire left half-plane C^-
        surf_be.rotate(0.35, axis=OUT, about_point=np.array([cx, cy, cz]))
        self.play_for_beat(
            8,
            Transform(surf_fe, surf_be),
            eq_fe.animate.set_opacity(0.0), eq_be.animate.set_opacity(1.0),
            total_beats=12, frac=1.00)
        self.play_for_beat(
            9,
            eq_astab.animate.set_opacity(1.0),
            Rotate(VGroup(cube, plane_1, surf_fe), angle=0.35, axis=OUT, about_point=np.array([cx, cy, cz])),
            total_beats=12, frac=1.00)

        # Beat 10: Reveal theta-method / Crank-Nicolson at bottom
        self.play_for_beat(10, eq_cn.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Scene 04 (Explicit RK & Butcher)
        self.fade_out_at_end(
            FadeOut(cube), FadeOut(plane_1), FadeOut(surf_fe),
            headline.animate.set_opacity(0.0), eq_test.animate.set_opacity(0.0),
            eq_gain.animate.set_opacity(0.0), eq_be.animate.set_opacity(0.0),
            eq_astab.animate.set_opacity(0.0), eq_cn.animate.set_opacity(0.0))


# ---------------------------------------------------------------------------
# Scene 04: Explicit Runge-Kutta Stages, Butcher Tableau & O(dt^4) (12 beats)
# ---------------------------------------------------------------------------

class ExplicitRkButcherScene(SciVidScene):
    scene_id = "s04_explicit_rk_butcher"
    default_duration_s = 84.0

    def construct(self):
        from manim import (
            Arrow, Axes, Create, Dot, DOWN, FadeIn, FadeOut, Indicate,
            LaggedStart, LEFT, Line, ManimColor, MathTex, Polygon, RIGHT,
            SurroundingRectangle, Transform, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Internal slopes lift explicit accuracy to fourth order")
        headline.to_edge(UP, buff=0.36)

        prob = smooth_decay_ode()
        f, exact, y0 = prob["f"], prob["exact"], prob["y0"]
        dt_big = 1.10
        rk_info = rk4_stage_slopes(f, 0.0, y0, dt_big)

        # Left framed plot: single large step [0, 1.1] showing k1, k2, k3, k4 slopes vs exact curve
        ax_l, _, fr_l = _make_plot_axes(
            self, center=(-2.95, 0.15, 0.0), x_len=6.1, y_len=3.7,
            x_range=(0.0, 1.20, 0.3), y_range=(0.76, 1.44, 0.15))
        ex_c = ax_l.plot(exact, x_range=[0.0, 1.15], color=self.ink(), stroke_width=3.6)
        p0 = ax_l.c2p(0.0, y0)
        d0 = Dot(p0, radius=0.085, color=self.ink())

        # Euler tangent slope k1
        fe_end = ax_l.c2p(dt_big, y0 + dt_big * rk_info["k1"])
        k1_line = Line(p0, fe_end, color=self.accent_alt(), stroke_width=3.6)
        k1_tag = MathTex("k_1", font_size=30, color=self.accent_alt()).move_to(
            ax_l.c2p(0.22 * dt_big, y0 + 0.22 * dt_big * rk_info["k1"]) + UP * 0.34 + LEFT * 0.10)

        # Midpoint k2 arrow
        t2, y2 = rk_info["pts"][1]
        p2 = ax_l.c2p(t2, y2)
        d2 = Dot(p2, radius=0.085, color=self.highlight())
        mid_line = Line(p0, ax_l.c2p(dt_big, y0 + dt_big * rk_info["k2"]), color=self.highlight(), stroke_width=3.8)
        k2_tag = MathTex("k_2", font_size=30, color=self.highlight()).move_to(d2.get_center() + UP * 0.44 + RIGHT * 0.16)

        # RK4 stages k3, k4 and combined jump
        t3, y3 = rk_info["pts"][2]
        t4, y4 = rk_info["pts"][3]
        d3 = Dot(ax_l.c2p(t3, y3), radius=0.085, color=self.accent())
        d4 = Dot(ax_l.c2p(t4, y4), radius=0.085, color=ManimColor("#4ADE80"))
        k3_tag = MathTex("k_3", font_size=30, color=self.accent()).move_to(d3.get_center() + DOWN * 0.42)
        k4_tag = MathTex("k_4", font_size=30, color=ManimColor("#4ADE80")).move_to(d4.get_center() + UP * 0.36 + LEFT * 0.38)
        rk4_dot = Dot(ax_l.c2p(dt_big, rk_info["y_next"]), radius=0.105, color=ManimColor("#4ADE80"))

        # Right: Clean RK4 Butcher tableau with generous vertical fraction spacing
        butcher = MathTex(
            r"\begin{array}{c|cccc}"
            r"0 & 0 & 0 & 0 & 0 \\[7pt]"
            r"\tfrac{1}{2} & \tfrac{1}{2} & 0 & 0 & 0 \\[7pt]"
            r"\tfrac{1}{2} & 0 & \tfrac{1}{2} & 0 & 0 \\[7pt]"
            r"1 & 0 & 0 & 1 & 0 \\[6pt] \hline \rule{0pt}{18pt}"
            r" & \tfrac{1}{6} & \tfrac{1}{3} & \tfrac{1}{3} & \tfrac{1}{6}"
            r"\end{array}",
            font_size=30, color=self.ink()).move_to([3.55, 0.30, 0.0])
        butcher_box = SurroundingRectangle(
            butcher, color=self.highlight(), buff=0.18, corner_radius=0.10,
            stroke_width=1.8, stroke_opacity=0.65)
        butcher_hdr = self.make_text("RK4 Butcher Tableau", color=self.highlight()).scale(0.84).next_to(butcher_box, UP, buff=0.20)

        # Bottom RK4 update equation
        eq_rk = MathTex(
            r"y_{n+1} = y_n + \frac{\Delta t}{6}\bigl(k_1 + 2k_2 + 2k_3 + k_4\bigr)",
            font_size=36, color=self.ink()).to_edge(DOWN, buff=0.32)

        # Beat 0 & 1: Headline + exact curve + Euler slope k1 missing the bend
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr_l), Create(ex_c), FadeIn(d0), Create(k1_line), FadeIn(k1_tag), total_beats=12, frac=1.00)
        self.play_for_beat(1, Indicate(k1_line, color=self.accent_alt()), total_beats=12, frac=1.00)

        # Beat 2 & 3: Midpoint slope k2 jumping closer to exact curve
        self.play_for_beat(2, FadeIn(d2), FadeIn(k2_tag), total_beats=12, frac=1.00)
        self.play_for_beat(3, Create(mid_line), total_beats=12, frac=1.00)

        # Beat 4 & 5: Full RK4 stages k3, k4 + synced highlight across all 4 stage locations + Simpson blend
        self.play_for_beat(4, FadeIn(d3), FadeIn(k3_tag), FadeIn(d4), FadeIn(k4_tag), total_beats=12, frac=0.40)
        self.play_for_beat(
            4,
            LaggedStart(
                Indicate(k1_tag, color=self.accent_alt()),
                Indicate(k2_tag, color=self.highlight()),
                Indicate(k3_tag, color=self.accent()),
                Indicate(k4_tag, color=ManimColor("#4ADE80")),
                lag_ratio=0.35),
            total_beats=12, frac=1.00)
        self.play_for_beat(5, Write(eq_rk), FadeIn(rk4_dot), total_beats=12, frac=1.00)

        # Beat 6 & 7: Reveal RK4 Butcher tableau with subtle highlight box & highlight explicit zeros
        self.play_for_beat(6, FadeIn(butcher_hdr), Write(butcher), total_beats=12, frac=0.65)
        self.play_for_beat(6, Create(butcher_box), total_beats=12, frac=1.00)
        zero_note = MathTex(r"a_{ij} = 0 \;\; (j \ge i)", font_size=32, color=self.accent()).next_to(butcher_box, DOWN, buff=0.20)
        self.play_for_beat(7, Write(zero_note), total_beats=12, frac=0.55)
        self.play_for_beat(7, Indicate(zero_note, color=self.accent()), Indicate(butcher_box, color=self.accent()), total_beats=12, frac=1.00)

        # Beat 8 & 9: Swap left panel to real RK4 stability region boundary |R_4(z)| <= 1!
        ax_s = Axes(
            x_range=[-3.4, 1.0, 1.0], y_range=[-3.2, 3.2, 1.0],
            x_length=5.6, y_length=3.7,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([-2.95, 0.15, 0.0])
        fr_s = _frame_axes(self, ax_s, (-3.4, 1.0), (-3.2, 3.2), 2.1)
        ax_re = Line(ax_s.c2p(-3.4, 0.0), ax_s.c2p(1.0, 0.0), color=self.ink(), stroke_width=1.2, stroke_opacity=0.45)
        ax_im = Line(ax_s.c2p(0.0, -3.2), ax_s.c2p(0.0, 3.2), color=self.ink(), stroke_width=1.2, stroke_opacity=0.45)
        rk4_bpts = [ax_s.c2p(px, py) for px, py in rk4_boundary_curve(200)]
        rk4_poly = Polygon(*rk4_bpts, fill_color=ManimColor("#4ADE80"), fill_opacity=0.28, stroke_color=ManimColor("#4ADE80"), stroke_width=3.6)
        fe_bpts = [ax_s.c2p(-1.0 + math.cos(th), math.sin(th)) for th in np.linspace(0.0, 2.0 * math.pi, 90)]
        fe_poly = Polygon(*fe_bpts, fill_color=self.accent_alt(), fill_opacity=0.22, stroke_color=self.accent_alt(), stroke_width=2.4)
        eq_rp = MathTex(r"R_p(z) = \sum_{j=0}^{p} \frac{z^j}{j!}", font_size=36, color=ManimColor("#4ADE80")).to_edge(DOWN, buff=0.30)
        bounds_tag = MathTex(r"[-2.785,\;\pm 2.828i]", font_size=30, color=ManimColor("#4ADE80")).next_to(butcher_box, DOWN, buff=0.22)

        self.play_for_beat(
            8,
            FadeOut(fr_l), FadeOut(ex_c), FadeOut(d0), FadeOut(k1_line), FadeOut(k1_tag),
            FadeOut(d2), FadeOut(k2_tag), FadeOut(mid_line), FadeOut(d3), FadeOut(k3_tag),
            FadeOut(d4), FadeOut(k4_tag), FadeOut(rk4_dot),
            FadeIn(fr_s), FadeIn(ax_re), FadeIn(ax_im), FadeIn(fe_poly), Create(rk4_poly),
            Transform(eq_rk, eq_rp),
            total_beats=12, frac=1.00)

        self.play_for_beat(9, FadeOut(zero_note), Write(bounds_tag), total_beats=12, frac=1.00)

        # Beat 10: Order-4 error drop badge
        ord4_tag = MathTex(r"\text{RK4 Error} = \mathcal{O}(\Delta t^4)", font_size=34, color=self.highlight()).next_to(butcher_box, UP, buff=0.20)
        self.play_for_beat(10, FadeOut(butcher_hdr), Write(ord4_tag), Indicate(rk4_poly, color=ManimColor("#4ADE80")), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Scene 05 (Adaptive Step Control)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_s), FadeOut(ax_re), FadeOut(ax_im),
            FadeOut(fe_poly), FadeOut(rk4_poly), FadeOut(butcher), FadeOut(butcher_box),
            FadeOut(ord4_tag), FadeOut(bounds_tag), FadeOut(eq_rk))


# ---------------------------------------------------------------------------
# Scene 05: Embedded RK Pair & Adaptive Step-Size Control (11 beats)
# ---------------------------------------------------------------------------

class AdaptiveStepControlScene(SciVidScene):
    scene_id = "s05_adaptive_step_control"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Create, Dot, DOWN, FadeIn, FadeOut, Indicate, LEFT, Line,
            ManimColor, MathTex, Rectangle, RIGHT, UP, VGroup, Write,
        )

        headline = self.make_text("Shared stages estimate error and tune step size")
        headline.to_edge(UP, buff=0.36)

        prob = sharp_spike_ode()
        sol = adaptive_rk23(prob["f"], prob["y0"], 0.0, 5.0, dt0=0.22, rtol=2e-3, atol=2e-4)

        # Top-left framed plot: exact sharp-spike signal + adaptive dots
        ax_top, _, fr_top = _make_plot_axes(
            self, center=(-2.75, 1.02, 0.0), x_len=6.7, y_len=2.25,
            x_range=(0.0, 5.0, 1.0), y_range=(-0.05, 1.50, 0.5))
        y_lab = MathTex("y(t)", font_size=30, color=self.ink()).next_to(fr_top, LEFT, buff=0.14)
        ex_c = ax_top.plot(prob["exact"], x_range=[0.0, 5.0], color=self.ink(), stroke_width=3.2)
        step_dots = VGroup(*[
            Dot(ax_top.c2p(float(tv), float(yv)), radius=0.058, color=self.accent())
            for tv, yv in zip(sol["t"], sol["y"])
        ])

        # Bottom-left framed plot: adaptive step size dt(t) bars shrinking at spikes!
        ax_bot, _, fr_bot = _make_plot_axes(
            self, center=(-2.75, -1.55, 0.0), x_len=6.7, y_len=1.75,
            x_range=(0.0, 5.0, 1.0), y_range=(0.0, 0.60, 0.2))
        dt_lab = MathTex(r"\Delta t", font_size=30, color=self.highlight()).next_to(fr_bot, LEFT, buff=0.14)
        dt_bars = VGroup()
        for k in range(len(sol["dts"])):
            t_mid = 0.5 * (float(sol["t"][k]) + float(sol["t"][k + 1]))
            dt_v = min(0.56, float(sol["dts"][k]))
            col = self.accent_alt() if dt_v < 0.14 else ManimColor("#4ADE80")
            stem = Line(ax_bot.c2p(t_mid, 0.0), ax_bot.c2p(t_mid, dt_v), color=col, stroke_width=4.0)
            dt_bars.add(stem)

        # Right HUD formulas
        eq_emb = MathTex(r"b_i,\;\hat{b}_i \;\Rightarrow\; y_{n+1},\;\hat{y}_{n+1}", font_size=30, color=self.accent()).move_to([3.65, 1.65, 0.0])
        eq_err = MathTex(r"e = \|y_{n+1} - \hat{y}_{n+1}\|", font_size=34, color=self.accent_alt()).move_to([3.65, 0.72, 0.0])
        eq_gate = MathTex(r"e \le \mathrm{tol} \;\Rightarrow\; \text{accept}", font_size=30, color=ManimColor("#4ADE80")).move_to([3.65, -0.15, 0.0])
        eq_ctrl = MathTex(
            r"\Delta t_{\text{new}} = 0.9\,\Delta t\left(\frac{\mathrm{tol}}{e}\right)^{\!\frac{1}{\hat{p}+1}}",
            font_size=34, color=self.highlight()).move_to([3.65, -1.35, 0.0])
        phat_tag = MathTex(r"\text{RK23: }\hat{p} = 2", font_size=30, color=self.ink()).move_to([3.65, -2.35, 0.0])

        # Beat 0 & 1: Headline + sharp-spike signal on top frame
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr_top), FadeIn(y_lab), Create(ex_c), total_beats=11, frac=1.00)
        self.play_for_beat(1, Indicate(ex_c, color=self.accent_alt()), total_beats=11, frac=1.00)

        # Beat 2 & 3: Embedded pair sharing stage slopes k_i with rows b and b_hat
        self.play_for_beat(2, Write(eq_emb), total_beats=11, frac=1.00)
        self.play_for_beat(3, Indicate(eq_emb, color=self.accent()), total_beats=11, frac=1.00)

        # Beat 4 & 5: Instant local error estimate e = ||y - y_hat||
        self.play_for_beat(4, Write(eq_err), total_beats=11, frac=1.00)
        self.play_for_beat(5, Indicate(eq_err, color=self.accent_alt()), total_beats=11, frac=1.00)

        # Beat 6: Accept / reject tolerance gate
        self.play_for_beat(6, Write(eq_gate), total_beats=11, frac=1.00)

        # Beat 7 & 8: Step-size update rule & embedded order p_hat
        self.play_for_beat(7, Write(eq_ctrl), total_beats=11, frac=1.00)
        self.play_for_beat(8, Write(phat_tag), total_beats=11, frac=1.00)

        # Beat 9: Real adaptive RK23 dots packing at peaks & widening in valleys + dt bar chart!
        self.play_for_beat(9, FadeIn(step_dots), FadeIn(fr_bot), FadeIn(dt_lab), Create(dt_bars), total_beats=11, frac=1.00)

        # Beat 10: Smooth handoff into Part II (Stiffness Problem)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_top), FadeOut(y_lab), FadeOut(ex_c), FadeOut(step_dots),
            FadeOut(fr_bot), FadeOut(dt_lab), FadeOut(dt_bars),
            FadeOut(eq_emb), FadeOut(eq_err), FadeOut(eq_gate), FadeOut(eq_ctrl), FadeOut(phat_tag))
