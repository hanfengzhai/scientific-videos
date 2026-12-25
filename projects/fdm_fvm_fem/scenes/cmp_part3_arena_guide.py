"""Part III Manim scenes (s09 through s12): Nonlinear Shocks, Convergence Rates, 3D Arena & Decision Guide."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from cmp_solvers import (
    _frame_axes,
    _heat_hex,
    _legend_entry,
    _make_bar_axes,
    _make_cube_wireframe,
    curved_geometry_convergence,
    run_convergence_study,
    solve_2d_arena_comparison,
    solve_burgers_shock,
)


# ---------------------------------------------------------------------------
# Scene 09: Nonlinear Burgers Shock & Conservative vs Non-Conservative Speed (13 beats)
# ---------------------------------------------------------------------------

class ShocksConservationScene(SciVidScene):
    scene_id = "s09_shocks_and_conservation"
    default_duration_s = 90.0

    def construct(self):
        from manim import (
            Arrow, Create, DashedLine, DOWN, FadeIn, FadeOut, Indicate,
            LEFT, Line, ManimColor, MathTex, RIGHT, Transform, UP, VGroup, Write)

        headline = self.make_text("Conservative fluxes capture the true shock speed")
        headline.to_edge(UP, buff=0.38)

        shk = solve_burgers_shock(n_cells=100, n_steps=150, u_l=1.2, u_r=0.2, x0=0.22, cfl=0.50)
        xs = shk["xs"]
        ax, _, fr = _make_bar_axes(self, center=(-2.35, 0.12, 0.0), x_len=6.6, y_len=3.6, y_range=(0.0, 1.45, 0.5))
        x0_l = self.make_math("0", color=self.ink()).scale(0.85).next_to(ax.c2p(0.0, 0.0), DOWN, buff=0.14)
        x1_l = self.make_math("1", color=self.ink()).scale(0.85).next_to(ax.c2p(1.0, 0.0), DOWN, buff=0.14)

        def make_wave_polyline(arr, col, sw=4.0):
            pts = [ax.c2p(float(xs[k]), float(arr[k])) for k in range(0, len(xs), 2)]
            pts.append(ax.c2p(float(xs[-1]), float(arr[-1])))
            return VGroup(*[Line(pts[k], pts[k + 1], color=col, stroke_width=sw) for k in range(len(pts) - 1)])

        def make_exact_front(step_idx):
            t_cur = float(shk["times"][step_idx])
            x_s = min(0.96, shk["x0"] + shk["s_exact"] * t_cur)
            return DashedLine(ax.c2p(x_s, 0.0), ax.c2p(x_s, 1.42), color=self.ink(), stroke_width=2.6)

        fvm_cur = make_wave_polyline(shk["hist_fvm"][0], self.accent(), 4.2)
        nc_cur = make_wave_polyline(shk["hist_nc"][0], self.highlight(), 3.8)
        ex_front = make_exact_front(0)
        ul_tag = MathTex(r"u_L = 1.2", font_size=30, color=self.ink()).move_to(ax.c2p(0.11, 1.32))
        ur_tag = MathTex(r"u_R = 0.2", font_size=30, color=self.ink()).move_to(ax.c2p(0.86, 0.34))

        # Beat 0: Framed initial step wave u_L = 1.2 > u_R = 0.2
        self.play_for_beat(
            0,
            FadeIn(headline), FadeIn(fr), FadeIn(x0_l), FadeIn(x1_l),
            Create(ex_front), Create(fvm_cur), FadeIn(ul_tag), FadeIn(ur_tag),
            total_beats=13, frac=1.00)

        # Beat 1: Burgers nonlinear conservation law at bottom
        eq_bl = MathTex(r"\frac{\partial u}{\partial t} + \frac{\partial}{\partial x}\!\left(\frac{1}{2}u^2\right)", font_size=34, color=self.accent())
        eq_bm = MathTex(r"=", font_size=34, color=self.ink())
        eq_br = MathTex(r"0", font_size=34, color=self.ink())
        eq_burg = VGroup(eq_bl, eq_bm, eq_br).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.32)
        self.play_for_beat(1, Write(eq_burg), total_beats=13, frac=1.00)

        # Beat 2: Direction arrow showing fast u_L catching slow u_R
        push_arr = Arrow(ax.c2p(0.12, 0.80), ax.c2p(0.32, 0.80), buff=0.0, color=self.accent(), stroke_width=4.0)
        self.play_for_beat(2, Create(push_arr), total_beats=13, frac=1.00)

        # Beat 3: Rankine-Hugoniot shock speed s = (u_L + u_R)/2 = 0.70 on right panel
        eq_rh = MathTex(r"s = \frac{F_L - F_R}{u_L - u_R} = \frac{u_L + u_R}{2} = 0.70", font_size=28, color=self.accent()).move_to([3.80, 1.58, 0.0])
        self.play_for_beat(3, FadeOut(push_arr), Write(eq_rh), total_beats=13, frac=1.00)

        # Beat 4: Non-conservative chain-rule form u u_x
        eq_nc = MathTex(r"u\,\frac{\partial u}{\partial x} \approx u_i\frac{u_i - u_{i-1}}{h}", font_size=28, color=self.highlight()).move_to([3.80, 0.65, 0.0])
        leg_col = VGroup(
            _legend_entry(self, "Exact shock", self.ink()),
            _legend_entry(self, "FVM (flux)", self.accent()),
            _legend_entry(self, "Non-cons. FDM", self.highlight()),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([3.65, -0.58, 0.0])
        self.play_for_beat(4, Write(eq_nc), FadeIn(nc_cur), FadeIn(leg_col), total_beats=13, frac=1.00)

        # Beat 5: March BOTH real solvers forward to mid-time step = 75!
        mid_s = 75
        fvm_mid = make_wave_polyline(shk["hist_fvm"][mid_s], self.accent(), 4.2)
        nc_mid = make_wave_polyline(shk["hist_nc"][mid_s], self.highlight(), 3.8)
        ex_mid = make_exact_front(mid_s)
        self.play_for_beat(5, Transform(fvm_cur, fvm_mid), Transform(nc_cur, nc_mid), Transform(ex_front, ex_mid), total_beats=13, frac=1.00)

        # Beat 6: Highlight conservative FVM locked right on top of the dashed exact shock!
        self.play_for_beat(6, Indicate(fvm_cur, color=self.accent()), Indicate(ex_front, color=self.ink()), total_beats=13, frac=1.00)

        # Beat 7: Highlight lagging non-conservative FDM curve trailing behind!
        self.play_for_beat(7, Indicate(nc_cur, color=self.highlight()), total_beats=13, frac=1.00)

        # Beat 8: March to final time step = 150 showing growing position lag!
        end_s = 150
        fvm_end = make_wave_polyline(shk["hist_fvm"][end_s], self.accent(), 4.2)
        nc_end = make_wave_polyline(shk["hist_nc"][end_s], self.highlight(), 3.8)
        ex_end = make_exact_front(end_s)
        self.play_for_beat(8, Transform(fvm_cur, fvm_end), Transform(nc_cur, nc_end), Transform(ex_front, ex_end), total_beats=13, frac=1.00)

        # Beat 9: Real computed mass conservation comparison readout!
        m_fvm_exp = int(math.floor(math.log10(max(1e-16, shk["mass_err_fvm"]))))
        mass_box = VGroup(
            MathTex(rf"\text{{FVM mass err}} \approx 10^{{{m_fvm_exp}}}", font_size=26, color=ManimColor("#4ADE80")),
            MathTex(rf"\text{{FDM mass loss}} = {shk['mass_err_nc']:.3f}", font_size=26, color=self.accent_alt()),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.16).move_to([3.80, -1.85, 0.0])
        self.play_for_beat(9, FadeIn(mass_box), total_beats=13, frac=1.00)

        # Beat 10: Note smooth Galerkin FEM shock wiggles without stabilization
        fem_note = self.make_text("Smooth FEM needs shock stabilization", color=self.accent_alt()).scale(0.62).move_to([3.80, 0.65, 0.0])
        self.play_for_beat(10, FadeOut(eq_nc), total_beats=13, frac=0.35)
        self.play_for_beat(10, FadeIn(fem_note), total_beats=13, frac=1.00)

        # Beat 11: Highlight FVM green conservation victory
        self.play_for_beat(11, Indicate(mass_box[0], color=ManimColor("#4ADE80")), total_beats=13, frac=1.00)

        # Beat 12: Clean handoff into Scene 10 (Log-Log Convergence Rates)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr), FadeOut(x0_l), FadeOut(x1_l),
            FadeOut(ul_tag), FadeOut(ur_tag), FadeOut(ex_front), FadeOut(fvm_cur), FadeOut(nc_cur),
            FadeOut(eq_burg), FadeOut(eq_rh), FadeOut(fem_note), FadeOut(leg_col), FadeOut(mass_box))


# ---------------------------------------------------------------------------
# Scene 10: Log-Log Convergence Rates Across Smooth, Jump & Curved Regimes (13 beats)
# ---------------------------------------------------------------------------

class ConvergenceRatesScene(SciVidScene):
    scene_id = "s10_convergence_rates"
    default_duration_s = 90.0

    def construct(self):
        from manim import (
            Axes, Create, DashedLine, Dot, DOWN, FadeIn, FadeOut, Indicate, LEFT, Line,
            ManimColor, MathTex, ReplacementTransform, RIGHT, UP, VGroup, Write)

        headline = self.make_text("Log-log slopes measure how fast error drops")
        headline.to_edge(UP, buff=0.38)

        smooth = run_convergence_study("smooth", ns=(8, 16, 32, 64))
        unaligned = run_convergence_study("jump", ns=(8, 16, 32, 64), k1=1.0, k2=10.0, x_jump=1.0 / 3.0)
        geo = curved_geometry_convergence(res_list=(8, 12, 16, 24, 32), hole_r=0.48)

        ax = Axes(
            x_range=[-1.95, -0.70, 0.4], y_range=[-6.8, 0.2, 2.0],
            x_length=6.6, y_length=3.8,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([-2.30, 0.12, 0.0])
        fr = _frame_axes(self, ax, (-1.95, -0.70), (-6.8, 0.2), 2.1)
        x_lab = MathTex(r"\log_{10} h", font_size=32, color=self.ink()).next_to(fr, DOWN, buff=0.14)
        y_lab = self.make_text("Error (log)", color=self.ink()).scale(0.84).next_to(fr, UP, buff=0.12)

        eq_pl = MathTex(r"\|u - u_h\|_{L^2}", font_size=36, color=self.accent())
        eq_pm = MathTex(r"=", font_size=36, color=self.ink())
        eq_pr = MathTex(r"C\, h^p", font_size=36, color=self.highlight())
        eq_rate = VGroup(eq_pl, eq_pm, eq_pr).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.30)

        # Beat 0: Framed log-log axes + power-law formula
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr), FadeIn(x_lab), FadeIn(y_lab), Write(eq_rate), total_beats=13, frac=1.00)

        # Beat 1: Highlight error norm and C h^p symbols
        self.play_for_beat(1, Indicate(eq_pl, color=self.accent()), Indicate(eq_pr, color=self.highlight()), total_beats=13, frac=1.00)

        # Beat 2: Explicit log-log slope formula on right panel
        eq_slp = MathTex(r"p = \frac{\log(e_1 / e_2)}{\log(h_1 / h_2)}", font_size=32, color=self.ink()).move_to([3.80, 1.72, 0.0])
        self.play_for_beat(2, Write(eq_slp), total_beats=13, frac=1.00)

        def _math_leg(tex_s, col, dashed=False):
            if dashed:
                sw = DashedLine([0.0, 0.0, 0.0], [0.46, 0.0, 0.0], dash_length=0.10, dashed_ratio=0.58,
                                color=col, stroke_width=4.6)
            else:
                sw = Line([0.0, 0.0, 0.0], [0.46, 0.0, 0.0], color=col, stroke_width=4.6)
            mt = MathTex(tex_s, font_size=28, color=col)
            return VGroup(sw, mt).arrange(RIGHT, buff=0.18)

        lx_s = np.log10(smooth["hs"])
        fdm_pts = [ax.c2p(float(xv), float(yv)) for xv, yv in zip(lx_s, np.log10(smooth["fdm"]))]
        fdm_segs = VGroup(*[
            DashedLine(fdm_pts[k], fdm_pts[k + 1], dash_length=0.14, dashed_ratio=0.55,
                       color=self.highlight(), stroke_width=4.0)
            for k in range(len(fdm_pts) - 1)
        ])
        fdm_dots = VGroup(*[Dot(pt, radius=0.055, color=self.highlight()) for pt in fdm_pts])
        g_fdm_s = VGroup(fdm_segs, fdm_dots).set_z_index(4)
        g_fvm_s = ax.plot_line_graph(lx_s, np.log10(smooth["fvm"]), add_vertex_dots=True, line_color=self.accent(), stroke_width=3.8)
        g_p1_s = ax.plot_line_graph(lx_s, np.log10(smooth["fem_p1"]), add_vertex_dots=True, line_color=self.accent_alt(), stroke_width=3.8)
        g_p2_s = ax.plot_line_graph(lx_s, np.log10(smooth["fem_p2"]), add_vertex_dots=True, line_color=ManimColor("#4ADE80"), stroke_width=4.0)

        leg_smooth = VGroup(
            _math_leg(r"\text{FDM: } p = 2", self.highlight(), dashed=True),
            _math_leg(r"\text{FVM: } p = 2", self.accent()),
            _math_leg(r"P_1\text{ FEM: } p = 2", self.accent_alt()),
            _math_leg(r"P_2\text{ FEM: } p = 3", ManimColor("#4ADE80")),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.26).move_to([3.75, -0.25, 0.0])

        # Beat 3: Plot real smooth p = 2 curves for FDM (dashed), FVM, P1 FEM
        self.play_for_beat(
            3,
            Create(g_fvm_s), Create(g_p1_s), Create(g_fdm_s),
            FadeIn(leg_smooth[0]), FadeIn(leg_smooth[1]), FadeIn(leg_smooth[2]),
            total_beats=13, frac=1.00)

        # Beat 4: Halving h cuts error 4x at p = 2
        four_x = MathTex(r"h \to h/2 \;\Rightarrow\; e \to e/4", font_size=26, color=self.highlight()).move_to([3.80, -1.78, 0.0])
        self.play_for_beat(4, Write(four_x), total_beats=13, frac=1.00)

        # Beat 5: Add quadratic P2 FEM diving at slope p = 3 and transform e/4 callout into green e/8
        eight_x = MathTex(r"h \to h/2 \;\Rightarrow\; e \to e/8", font_size=26, color=ManimColor("#4ADE80")).move_to([3.80, -1.78, 0.0])
        self.play_for_beat(
            5,
            Create(g_p2_s), FadeIn(leg_smooth[3]), ReplacementTransform(four_x, eight_x),
            total_beats=13, frac=1.00)

        # Beat 6: Pulse green P2 FEM curve
        self.play_for_beat(6, Indicate(g_p2_s, color=ManimColor("#4ADE80")), total_beats=13, frac=1.00)

        # Beat 7: Clear smooth curves slightly (dim to reference) and prepare hard-case curves!
        lx_u = np.log10(unaligned["hs"])
        g_naive_j = ax.plot_line_graph(lx_u, np.log10(np.maximum(1e-6, unaligned["fdm"])), add_vertex_dots=True, line_color=self.highlight(), stroke_width=4.0)
        g_unalign_fem = ax.plot_line_graph(lx_u, np.log10(np.maximum(1e-6, unaligned["fem_p1"])), add_vertex_dots=True, line_color=self.accent_alt(), stroke_width=4.0)
        lx_g = np.log10(geo["hs"])
        # Clamp geo h into x_range [-1.95, -0.70] cleanly
        mask_g = (lx_g >= -1.92) & (lx_g <= -0.72)
        g_stair = ax.plot_line_graph(lx_g[mask_g], np.log10(np.maximum(1e-6, geo["fdm"][mask_g])), add_vertex_dots=True, line_color=self.accent(), stroke_width=3.8)

        leg_hard = VGroup(
            _math_leg(r"\text{Naive FDM jump: } p \approx 0", self.highlight()),
            _math_leg(r"\text{Staircase hole: } p \approx 1", self.accent()),
            _math_leg(r"\text{Unaligned jump: } p \approx 1", self.accent_alt()),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.28).move_to([3.85, 0.15, 0.0])
        leg_p2_restored = _math_leg(r"\text{Aligned } P_2\text{ FEM: } p = 3", ManimColor("#4ADE80")).next_to(leg_hard, DOWN, buff=0.32, aligned_edge=LEFT)

        self.play_for_beat(
            7,
            FadeOut(g_fdm_s), FadeOut(g_fvm_s), FadeOut(g_p1_s), FadeOut(eight_x),
            FadeOut(leg_smooth),
            g_p2_s.animate.set_opacity(0.32),
            total_beats=13, frac=0.35)
        self.play_for_beat(7, total_beats=13, frac=1.00)

        # Beat 8: Plot unaligned jump + curved-hole staircase dropping to p = 1!
        self.play_for_beat(8, Create(g_stair), Create(g_unalign_fem), FadeIn(leg_hard[1]), FadeIn(leg_hard[2]), total_beats=13, frac=1.00)

        # Beat 9: Plot naive non-conservative FDM stalling flat near p = 0!
        self.play_for_beat(9, Create(g_naive_j), FadeIn(leg_hard[0]), total_beats=13, frac=1.00)

        # Beat 10: Re-illuminate steep green P2/aligned reference proving aligned meshes restore full order!
        self.play_for_beat(10, g_p2_s.animate.set_opacity(1.0), FadeIn(leg_p2_restored), total_beats=13, frac=1.00)

        # Beat 11: Highlight both regimes before moving to the 2D -> 3D arena
        self.play_for_beat(11, Indicate(g_naive_j, color=self.highlight()), Indicate(g_p2_s, color=ManimColor("#4ADE80")), total_beats=13, frac=1.00)

        # Beat 12: Clean handoff into Scene 11 (3D Side-by-Side Arena)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr), FadeOut(x_lab), FadeOut(y_lab),
            FadeOut(eq_rate), FadeOut(eq_slp),
            FadeOut(g_p2_s), FadeOut(g_stair), FadeOut(g_unalign_fem), FadeOut(g_naive_j),
            FadeOut(leg_hard), FadeOut(leg_p2_restored))


# ---------------------------------------------------------------------------
# Scene 11: Dead-Level Side-by-Side 3D Solution Cubes Arena (13 beats)
# ---------------------------------------------------------------------------

class SideBySideArena3DScene(SciVid3DScene):
    scene_id = "s11_side_by_side_arena_3d"
    default_duration_s = 94.0

    def construct(self):
        from manim import (
            DEGREES, DOWN, FadeIn, FadeOut, Indicate, ManimColor,
            MathTex, OUT, Polygon, Rotate, Transform, UP, VGroup)

        # Dead-level horizontal camera orientation matching 1:1:1 side-by-side 3D cubes
        self.set_camera_orientation(phi=62 * DEGREES, theta=-90 * DEGREES)

        headline = self.make_text("Three solvers face one two-dimensional material jump")
        headline.to_edge(UP, buff=0.36)
        self.add_fixed_in_frame_mobjects(headline)
        headline.set_opacity(0.0)

        arena = solve_2d_arena_comparison(n=10, k1=1.0, k2=8.0, source_amp=18.0)
        n_g = arena["n"]
        peak_ref = max(arena["peak_fdm"], arena["peak_fvm"], arena["peak_fem"], 1e-6)

        cube_s = 2.30
        centers = [(-4.25, 0.0, 0.05), (0.0, 0.0, 0.05), (4.25, 0.0, 0.05)]
        cubes = [_make_cube_wireframe(center=c, side=cube_s, color="#8FA4C2", stroke_width=1.15) for c in centers]
        xy_span = 0.86 * cube_s
        z_floor = 0.05 - 0.5 * cube_s + 0.12
        z_span = 0.78 * cube_s

        def map_pt(cx, cy, x01, y01, u_val, z_mult):
            return np.array([
                cx + (x01 - 0.5) * xy_span,
                cy + (y01 - 0.5) * xy_span,
                z_floor + z_mult * (u_val / peak_ref) * z_span,
            ])

        def build_fdm_surface(z_mult=1.0):
            cx, cy, _ = centers[0]
            grp = VGroup()
            xs, ys, U = arena["xs_n"], arena["ys_n"], arena["u_fdm"]
            for j in range(n_g):
                for i in range(n_g):
                    u00, u10 = float(U[j, i]), float(U[j, i + 1])
                    u11, u01 = float(U[j + 1, i + 1]), float(U[j + 1, i])
                    vm = 0.25 * (u00 + u10 + u11 + u01) / peak_ref
                    p00 = map_pt(cx, cy, xs[i], ys[j], u00, z_mult)
                    p10 = map_pt(cx, cy, xs[i + 1], ys[j], u10, z_mult)
                    p11 = map_pt(cx, cy, xs[i + 1], ys[j + 1], u11, z_mult)
                    p01 = map_pt(cx, cy, xs[i], ys[j + 1], u01, z_mult)
                    poly = Polygon(
                        p00, p10, p11, p01,
                        fill_color=ManimColor(_heat_hex(vm)), fill_opacity=0.90,
                        stroke_color=ManimColor("#FFF3D1"), stroke_width=0.65, stroke_opacity=0.45)
                    poly.set_shade_in_3d(False)
                    grp.add(poly)
            return grp

        def build_fvm_surface(z_mult=1.0):
            cx, cy, _ = centers[1]
            grp = VGroup()
            h = arena["h"]
            U = arena["u_fvm"]
            for j in range(n_g):
                for i in range(n_g):
                    u_c = float(U[j, i])
                    vn = u_c / peak_ref
                    x0, x1 = i * h + 0.04 * h, (i + 1) * h - 0.04 * h
                    y0, y1 = j * h + 0.04 * h, (j + 1) * h - 0.04 * h
                    p00 = map_pt(cx, cy, x0, y0, u_c, z_mult)
                    p10 = map_pt(cx, cy, x1, y0, u_c, z_mult)
                    p11 = map_pt(cx, cy, x1, y1, u_c, z_mult)
                    p01 = map_pt(cx, cy, x0, y1, u_c, z_mult)
                    poly = Polygon(
                        p00, p10, p11, p01,
                        fill_color=ManimColor(_heat_hex(vn)), fill_opacity=0.92,
                        stroke_color=ManimColor("#D8F3FA"), stroke_width=0.80, stroke_opacity=0.60)
                    poly.set_shade_in_3d(False)
                    grp.add(poly)
            return grp

        def build_fem_surface(z_mult=1.0):
            cx, cy, _ = centers[2]
            grp = VGroup()
            xs, ys, U = arena["xs_n"], arena["ys_n"], arena["u_fem"]
            for j in range(n_g):
                for i in range(n_g):
                    u00, u10 = float(U[j, i]), float(U[j, i + 1])
                    u11, u01 = float(U[j + 1, i + 1]), float(U[j + 1, i])
                    p00 = map_pt(cx, cy, xs[i], ys[j], u00, z_mult)
                    p10 = map_pt(cx, cy, xs[i + 1], ys[j], u10, z_mult)
                    p11 = map_pt(cx, cy, xs[i + 1], ys[j + 1], u11, z_mult)
                    p01 = map_pt(cx, cy, xs[i], ys[j + 1], u01, z_mult)
                    for verts, vals in (((p00, p10, p11), (u00, u10, u11)), ((p00, p11, p01), (u00, u11, u01))):
                        vm = sum(vals) / (3.0 * peak_ref)
                        poly = Polygon(
                            verts[0], verts[1], verts[2],
                            fill_color=ManimColor(_heat_hex(vm)), fill_opacity=0.92,
                            stroke_color=ManimColor("#FFE4E0"), stroke_width=0.60, stroke_opacity=0.45)
                        poly.set_shade_in_3d(False)
                        grp.add(poly)
            return grp

        fdm_flat, fdm_dome = build_fdm_surface(0.0), build_fdm_surface(1.0)
        fvm_flat, fvm_dome = build_fvm_surface(0.0), build_fvm_surface(1.0)
        fem_flat, fem_dome = build_fem_surface(0.0), build_fem_surface(1.0)

        # Gentle 22-deg yaw on all three cubes equally so depth reads clearly while staying dead-level
        yaw = 22 * DEGREES
        for cub, fl, dm, c in zip(
            cubes, (fdm_flat, fvm_flat, fem_flat), (fdm_dome, fvm_dome, fem_dome), centers
        ):
            pt = np.array(c)
            cub.rotate(yaw, axis=OUT, about_point=pt)
            fl.rotate(yaw, axis=OUT, about_point=pt)
            dm.rotate(yaw, axis=OUT, about_point=pt)

        lbls = [
            self.make_text("FDM (naive)", color=self.highlight()).scale(0.84).move_to([-4.25, 2.38, 0.0]),
            self.make_text("FVM (harmonic)", color=self.accent()).scale(0.84).move_to([0.0, 2.38, 0.0]),
            self.make_text("FEM (aligned)", color=self.accent_alt()).scale(0.84).move_to([4.25, 2.38, 0.0]),
        ]
        fvm_exp = int(math.floor(math.log10(max(1e-16, arena["fvm_flux_err"]))))
        stats = [
            MathTex(rf"\text{{Rel. err}} = {100.0 * arena['fdm_rel_err']:.1f}\%", font_size=28, color=self.accent_alt()).move_to([-4.25, -2.18, 0.0]),
            MathTex(rf"\text{{Flux err}} \approx 10^{{{fvm_exp}}}", font_size=28, color=ManimColor("#4ADE80")).move_to([0.0, -2.18, 0.0]),
            MathTex(rf"u_{{\max}} = {arena['peak_fem']:.2f}\;\;(\text{{exact seam}})", font_size=26, color=self.accent()).move_to([4.25, -2.18, 0.0]),
        ]
        eq_2d = MathTex(r"-\nabla \cdot \bigl(k(x,y)\,\nabla u\bigr) = f(x,y), \quad k_1 = 1,\; k_2 = 8", font_size=34, color=self.ink()).to_edge(DOWN, buff=0.28)

        self.add_fixed_in_frame_mobjects(*lbls, *stats, eq_2d)
        for m in (*lbls, *stats, eq_2d):
            m.set_opacity(0.0)

        # Beat 0: Headline + three dead-level 1:1:1 wireframe cubes with flat floor meshes
        self.play_for_beat(
            0,
            headline.animate.set_opacity(1.0),
            FadeIn(cubes[0]), FadeIn(cubes[1]), FadeIn(cubes[2]),
            FadeIn(fdm_flat), FadeIn(fvm_flat), FadeIn(fem_flat),
            total_beats=13, frac=1.00)

        # Beat 1: Reveal shared 2D material-jump PDE at bottom
        self.play_for_beat(1, eq_2d.animate.set_opacity(1.0), total_beats=13, frac=1.00)

        # Beat 2 & 3: Highlight jump parameters and reveal method headers
        self.play_for_beat(2, Indicate(eq_2d, color=self.highlight()), total_beats=13, frac=1.00)
        self.play_for_beat(3, lbls[0].animate.set_opacity(1.0), lbls[1].animate.set_opacity(1.0), lbls[2].animate.set_opacity(1.0), total_beats=13, frac=1.00)

        # Beat 4: Lift Left 3D surface - naive 2D FDM dome!
        self.play_for_beat(4, Transform(fdm_flat, fdm_dome), total_beats=13, frac=1.00)

        # Beat 5: Show FDM large relative error readout under left cube
        self.play_for_beat(5, stats[0].animate.set_opacity(1.0), total_beats=13, frac=1.00)

        # Beat 6: Lift Middle 3D surface - harmonic 2D FVM cell dome capturing the crisp asymmetric peak!
        self.play_for_beat(6, Transform(fvm_flat, fvm_dome), total_beats=13, frac=1.00)

        # Beat 7: Show FVM machine-zero flux conservation error underneath
        self.play_for_beat(7, stats[1].animate.set_opacity(1.0), total_beats=13, frac=1.00)

        # Beat 8: Lift Right 3D surface - aligned 2D P1 FEM triangular dome matching the kink!
        self.play_for_beat(8, Transform(fem_flat, fem_dome), total_beats=13, frac=1.00)

        # Beat 9: Show FEM aligned-seam peak readout underneath
        self.play_for_beat(9, stats[2].animate.set_opacity(1.0), total_beats=13, frac=1.00)

        # Beat 10: Synchronized 3D rotation of all three solution cubes in unison!
        self.play_for_beat(
            10,
            Rotate(VGroup(cubes[0], fdm_flat), angle=0.48, axis=OUT, about_point=np.array(centers[0])),
            Rotate(VGroup(cubes[1], fvm_flat), angle=0.48, axis=OUT, about_point=np.array(centers[1])),
            Rotate(VGroup(cubes[2], fem_flat), angle=0.48, axis=OUT, about_point=np.array(centers[2])),
            total_beats=13, frac=1.00)

        # Beat 11: Pulse all three metric tags summing up the arena tradeoff
        self.play_for_beat(
            11,
            Indicate(stats[0], color=self.accent_alt()),
            Indicate(stats[1], color=ManimColor("#4ADE80")),
            Indicate(stats[2], color=self.accent()),
            total_beats=13, frac=1.00)

        # Beat 12: Clean handoff into Scene 12 (Choosing Method Decision Matrix & Closing)
        self.fade_out_at_end(
            FadeOut(cubes[0]), FadeOut(cubes[1]), FadeOut(cubes[2]),
            FadeOut(fdm_flat), FadeOut(fvm_flat), FadeOut(fem_flat),
            headline.animate.set_opacity(0.0), eq_2d.animate.set_opacity(0.0),
            *[m.animate.set_opacity(0.0) for m in (*lbls, *stats)])


# ---------------------------------------------------------------------------
# Scene 12: Decision Matrix & URL-Free Closing Studio Card (11 beats)
# ---------------------------------------------------------------------------

class ChoosingMethodRecapScene(SciVidScene):
    scene_id = "s12_choosing_method_recap"
    default_duration_s = 78.0

    def construct(self):
        from manim import (
            DOWN, FadeIn, FadeOut, Line, ManimColor,
            RoundedRectangle, UP, VGroup)

        headline = self.make_text("Match the method to your physics and geometry")
        headline.to_edge(UP, buff=0.38)

        # Clean 4-row x 4-column decision matrix (Criterion | FDM | FVM | FEM)
        col_xs = [-4.25, -1.10, 1.85, 4.80]
        headers = [
            ("Criterion", self.ink()),
            ("FDM", self.highlight()),
            ("FVM", self.accent()),
            ("FEM", self.accent_alt()),
        ]
        rows_data = [
            ("Simple boxes", ("Fastest", "#4ADE80"), ("Good", "#58C4DD"), ("Good", "#58C4DD")),
            ("Flux balance", ("Not built-in", "#FC6255"), ("Exact walls", "#4ADE80"), ("Global weak", "#F7C948")),
            ("Curved shapes", ("Stair-step", "#FC6255"), ("Cut-cell", "#58C4DD"), ("Body-fitted", "#4ADE80")),
            ("Material jumps", ("Naive fails", "#FC6255"), ("Harmonic k", "#4ADE80"), ("Natural int.", "#4ADE80")),
        ]

        table_y_top = 2.15
        row_h = 0.86
        header_grp = VGroup()
        for cx, (htxt, hcol) in zip(col_xs, headers):
            header_grp.add(self.make_text(htxt, color=hcol).scale(0.78).move_to([cx, table_y_top, 0.0]))
        top_rule = Line([-5.95, table_y_top - 0.36, 0.0], [6.30, table_y_top - 0.36, 0.0], color=self.ink(), stroke_width=2.0)

        row_groups = []
        row_boxes = []
        for r_idx, (crit, c1, c2, c3) in enumerate(rows_data):
            ry = table_y_top - 0.88 - r_idx * row_h
            bg = RoundedRectangle(
                corner_radius=0.08, width=12.25, height=row_h - 0.10,
                fill_color=ManimColor("#161D2B"), fill_opacity=0.92,
                stroke_color=ManimColor("#2E3A52"), stroke_width=1.6).move_to([0.18, ry, 0.0])
            c_txt = self.make_text(crit, color=self.ink()).scale(0.72).move_to([col_xs[0], ry, 0.0])
            v1 = self.make_text(c1[0], color=ManimColor(c1[1])).scale(0.70).move_to([col_xs[1], ry, 0.0])
            v2 = self.make_text(c2[0], color=ManimColor(c2[1])).scale(0.70).move_to([col_xs[2], ry, 0.0])
            v3 = self.make_text(c3[0], color=ManimColor(c3[1])).scale(0.70).move_to([col_xs[3], ry, 0.0])
            row_boxes.append(bg)
            row_groups.append(VGroup(bg, c_txt, v1, v2, v3))

        all_table = VGroup(header_grp, top_rule, *row_groups)

        # Beat 0: Headline + full clean decision matrix table
        self.play_for_beat(0, FadeIn(headline), FadeIn(all_table), total_beats=11, frac=1.00)

        # Beats 1..4: Highlight each row cleanly via crisp border glow (zero overlap!)
        row_glow_cols = [self.highlight(), self.accent(), self.accent_alt(), ManimColor("#4ADE80")]
        for idx in range(4):
            anims = [row_boxes[idx].animate.set_stroke(row_glow_cols[idx], width=3.4)]
            if idx > 0:
                anims.append(row_boxes[idx - 1].animate.set_stroke(ManimColor("#2E3A52"), width=1.6))
            self.play_for_beat(idx + 1, *anims, total_beats=11, frac=1.00)

        # Beat 5: Reset last row border + display concise 3-part rule summary banner below table
        rule_box = RoundedRectangle(
            corner_radius=0.12, width=12.25, height=0.88,
            fill_color=ManimColor("#141E30"), fill_opacity=0.96,
            stroke_color=self.highlight(), stroke_width=2.4).move_to([0.18, -2.85, 0.0])
        rule_txt = self.make_text("Boxes: FDM,  Shocks and Flux: FVM,  Curves and Solids: FEM", color=self.highlight()).scale(0.72).move_to(rule_box.get_center())
        self.play_for_beat(
            5,
            row_boxes[3].animate.set_stroke(ManimColor("#2E3A52"), width=1.6),
            FadeIn(rule_box), FadeIn(rule_txt),
            total_beats=11, frac=1.00)

        # Beat 6: Pulse rule banner recalling smooth-grid tridiagonal unity
        self.play_for_beat(6, rule_box.animate.set_stroke(ManimColor("#4ADE80"), width=3.2), total_beats=11, frac=1.00)

        # Beat 7: Clean transition to URL-free closing studio card (ZERO URLs on screen!)
        cta_box = RoundedRectangle(
            corner_radius=0.14, width=11.4, height=1.55,
            fill_color=ManimColor("#141E30"), fill_opacity=0.96,
            stroke_color=self.highlight(), stroke_width=2.8).move_to([0.0, 0.45, 0.0])
        cta_t1 = self.make_text("Hands-On FDM, FVM, and FEM Studio", color=self.highlight()).scale(0.96).move_to([0.0, 0.78, 0.0])
        cta_t2 = self.make_text("10 Slides, 9 Visual Labs, Side-by-Side Arena", color=self.ink()).scale(0.78).move_to([0.0, 0.08, 0.0])
        cta_card = VGroup(cta_box, cta_t1, cta_t2)

        sub_note = self.make_text("Adjust Peclet layers, curved holes, and material jumps", color=self.accent()).scale(0.82).move_to([0.0, -1.05, 0.0])
        footer = self.make_text("Hands-on studio and open-source code linked below", color=ManimColor("#4ADE80")).scale(0.88).move_to([0.0, -2.25, 0.0])

        self.play_for_beat(7, FadeOut(all_table), FadeOut(rule_box), FadeOut(rule_txt), FadeIn(cta_card), total_beats=11, frac=1.00)

        # Beat 8: Reveal hands-on exploration note
        self.play_for_beat(8, FadeIn(sub_note), total_beats=11, frac=1.00)

        # Beat 9: Reveal URL-free footer pointing to video description below
        self.play_for_beat(9, FadeIn(footer), total_beats=11, frac=1.00)

        # Beat 10: Warm two-person sign-off and smooth closing fadeout
        self.fade_out_at_end(FadeOut(headline), FadeOut(cta_card), FadeOut(sub_note), FadeOut(footer))
