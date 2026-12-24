"""Part II Manim scenes (s07 through s10): 1D Poisson Matrix, BCs, 2D 3D Plate & 4th Order."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from fdm_solvers import (
    _bvp_wall_solutions,
    _frame_axes,
    _heat_hex,
    _legend_entry,
    _make_bridge_chain,
    _relax_2d_poisson_states,
    _rod_bvp_4node_solution,
    _stencil_convergence_curves,
)


# ---------------------------------------------------------------------------
# Scene 07: 1D Poisson Sparse Tridiagonal Matrix & Genuine Thomas Solve (12 beats)
# ---------------------------------------------------------------------------

class Poisson1dMatrixScene(SciVidScene):
    scene_id = "s07_poisson_1d"
    default_duration_s = 76.0

    def construct(self):
        from manim import (
            Create, Dot, DOWN, FadeIn, FadeOut, GrowFromEdge, Indicate, LEFT,
            Line, ManimColor, MathTex, Rectangle, RIGHT, Square, Transform,
            UP, VGroup, Write)

        headline = self.make_text("Three-point rules build a fast tridiagonal matrix")
        headline.to_edge(UP, buff=0.40)

        chain_y = -0.35
        xs = [-5.45 + k * 0.90 for k in range(6)]
        wire, node_dots, bracket = _make_bridge_chain(self, xs, y_pos=chain_y, bracket_center_idx=1)
        node_labs = VGroup()
        for k, xv in enumerate(xs):
            col = ManimColor("#8A96A8") if k in (0, 5) else self.ink()
            lab = MathTex(rf"u_{k}", font_size=36, color=col).next_to([xv, chain_y, 0.0], DOWN, buff=0.42)
            node_labs.add(lab)
        wall_l = MathTex("0", font_size=34, color=ManimColor("#8A96A8")).next_to(node_labs[0], DOWN, buff=0.14)
        wall_r = MathTex("0", font_size=34, color=ManimColor("#8A96A8")).next_to(node_labs[5], DOWN, buff=0.14)

        # Beat 0: Reveal 1D metal bar with N=4 interior nodes between cold zero walls
        self.play_for_beat(0, FadeIn(headline), Create(wire), FadeIn(node_dots), FadeIn(node_labs), FadeIn(wall_l), FadeIn(wall_r), frac=1.00)

        # Beat 1: Steady heat law -alpha u''(x) = q(x)
        eq = MathTex(r"-\alpha\,u''(x) = q(x)", font_size=self.font_size, color=self.ink()).to_edge(DOWN, buff=0.36)
        self.play_for_beat(1, Write(eq), frac=1.00)

        # Beat 2: Divide by alpha -> -u''(x) = f(x) = q(x) / alpha
        eq_f = MathTex(r"-u''(x) = f(x) = \frac{q(x)}{\alpha}", font_size=self.font_size, color=self.ink()).to_edge(DOWN, buff=0.36)
        self.play_for_beat(2, Transform(eq, eq_f), frac=1.00)

        # Beat 3: Sign flip turns [1, -2, 1]/h^2 into [-1, 2, -1]/h^2
        weights_tag = MathTex(r"\frac{1}{h^2}\,[-1,\;+2,\;-1]", font_size=40, color=self.highlight()).move_to([-3.20, 1.45, 0.0])
        self.play_for_beat(3, FadeIn(bracket), Write(weights_tag), frac=1.00)

        # Prepare framed 4x4 matrix A on right half
        mat_cx, mat_cy, cell = 2.55, 0.15, 0.80
        grid_cells = VGroup()
        for r_i in range(4):
            for c_i in range(4):
                sq = Square(side_length=cell * 0.94, stroke_color=self.ink(), stroke_width=0.9, stroke_opacity=0.28)
                sq.set_fill(color=self.accent() if abs(r_i - c_i) <= 1 else ManimColor("#141C29"),
                            opacity=0.14 if abs(r_i - c_i) <= 1 else 0.05)
                sq.move_to([mat_cx + (c_i - 1.5) * cell, mat_cy + (1.5 - r_i) * cell, 0.0])
                grid_cells.add(sq)
        bw, bh = 4 * cell + 0.16, 4 * cell + 0.16
        bl = VGroup(
            Line([mat_cx - bw / 2, mat_cy - bh / 2, 0], [mat_cx - bw / 2, mat_cy + bh / 2, 0], color=self.ink(), stroke_width=2.6),
            Line([mat_cx - bw / 2, mat_cy + bh / 2, 0], [mat_cx - bw / 2 + 0.16, mat_cy + bh / 2, 0], color=self.ink(), stroke_width=2.6),
            Line([mat_cx - bw / 2, mat_cy - bh / 2, 0], [mat_cx - bw / 2 + 0.16, mat_cy - bh / 2, 0], color=self.ink(), stroke_width=2.6),
        )
        br = VGroup(
            Line([mat_cx + bw / 2, mat_cy - bh / 2, 0], [mat_cx + bw / 2, mat_cy + bh / 2, 0], color=self.ink(), stroke_width=2.6),
            Line([mat_cx + bw / 2 - 0.16, mat_cy + bh / 2, 0], [mat_cx + bw / 2, mat_cy + bh / 2, 0], color=self.ink(), stroke_width=2.6),
            Line([mat_cx + bw / 2 - 0.16, mat_cy - bh / 2, 0], [mat_cx + bw / 2, mat_cy - bh / 2, 0], color=self.ink(), stroke_width=2.6),
        )
        brackets = VGroup(bl, br)
        prefactor = MathTex(r"\frac{1}{h^2}", font_size=40, color=self.highlight()).next_to(bl, LEFT, buff=0.22)

        row_groups = []
        diag_vals = []
        sub_vals = []
        zero_entries = VGroup()
        for r_i in range(4):
            rg = VGroup()
            for c_i in range(4):
                pos = [mat_cx + (c_i - 1.5) * cell, mat_cy + (1.5 - r_i) * cell, 0.0]
                if r_i == c_i:
                    val = MathTex("2", font_size=36, color=self.accent()).move_to(pos)
                    diag_vals.append(val)
                    rg.add(val)
                elif abs(r_i - c_i) == 1:
                    val = MathTex("-1", font_size=34, color=self.highlight()).move_to(pos)
                    if r_i == c_i + 1:
                        sub_vals.append(val)
                    rg.add(val)
                else:
                    zero_entries.add(MathTex("0", font_size=32, color=ManimColor("#556275")).move_to(pos))
            row_groups.append(rg)

        # Beat 4: Slide bracket onto u_1, left wall u_0 = 0 drops out
        self.play_for_beat(4, Indicate(node_dots[0], color=ManimColor("#8A96A8")), Indicate(node_dots[1], color=self.highlight()), FadeIn(grid_cells), FadeIn(brackets), frac=1.00)

        # Beat 5: Row 1 links only u_1 and u_2 to f_1
        self.play_for_beat(5, FadeIn(prefactor), FadeIn(row_groups[0]), frac=1.00)

        # Beat 6: Slide bracket smoothly to u_2, u_3, u_4 populating rows 2, 3, 4!
        for idx_k in (2, 3, 4):
            self.play_for_beat(
                6,
                bracket.animate.move_to([xs[idx_k], chain_y, 0.0]),
                FadeIn(row_groups[idx_k - 1]),
                frac=0.33 * (idx_k - 1))

        # Beat 7: Pack into A u = f
        sys_eq = MathTex(r"A\,\mathbf{u} = \mathbf{f}", font_size=self.font_size, color=self.ink()).to_edge(DOWN, buff=0.36)
        u_vec = MathTex(r"\mathbf{u} = \mathbf{f}", font_size=40, color=self.ink()).next_to(br, RIGHT, buff=0.22)
        self.play_for_beat(7, Transform(eq, sys_eq), FadeIn(u_vec), frac=1.00)

        # Beat 8: Highlight 1/h^2 prefactor, 3 nonzero center diagonals, zeros everywhere else
        self.play_for_beat(8, FadeIn(zero_entries), Indicate(prefactor, color=self.highlight()), frac=1.00)

        # Beat 9: Tridiagonal structure solves fast
        self.play_for_beat(9, Indicate(VGroup(*diag_vals), color=self.accent()), frac=1.00)

        # Beat 10: Genuine Thomas forward sweep (pivots 2, 3/2, 4/3, 5/4) & upward back-substitution!
        _, _, u_sol, _ = _rod_bvp_4node_solution(alpha=1.0)
        u_peak = float(np.max(u_sol))
        pivot_texs = [r"2", r"\frac{3}{2}", r"\frac{4}{3}", r"\frac{5}{4}"]
        sweep_bar = Rectangle(width=4 * cell + 0.08, height=cell * 0.90, color=self.highlight(), stroke_width=3.0)
        sweep_bar.set_fill(self.highlight(), opacity=0.10)
        sweep_bar.move_to([mat_cx, mat_cy + 1.5 * cell, 0.0])
        self.play_for_beat(10, FadeIn(sweep_bar), FadeOut(weights_tag), FadeOut(bracket), frac=0.14)

        new_pivots = []
        for idx in range(3):
            target_y = mat_cy + (1.5 - (idx + 1)) * cell
            npiv = MathTex(pivot_texs[idx + 1], font_size=30, color=self.highlight()).move_to(diag_vals[idx + 1].get_center())
            new_pivots.append(npiv)
            self.play_for_beat(
                10,
                sweep_bar.animate.move_to([mat_cx, target_y, 0.0]),
                FadeOut(sub_vals[idx]),
                Transform(diag_vals[idx + 1], npiv),
                frac=0.26 + 0.10 * idx)
            row_groups[idx + 1].remove(sub_vals[idx])

        solved_bars = VGroup()
        top_pts = [[xs[0], chain_y, 0.0]]
        for k in range(4):
            bh_k = 0.35 + 1.85 * (float(u_sol[k]) / u_peak)
            bar = Rectangle(width=0.30, height=bh_k, stroke_width=0.0)
            bar.set_fill(ManimColor(_heat_hex(float(u_sol[k]) / u_peak)), opacity=0.90)
            bar.move_to([xs[k + 1], chain_y + 0.12 + 0.5 * bh_k, 0.0])
            solved_bars.add(bar)
            top_pts.append([xs[k + 1], chain_y + 0.12 + bh_k, 0.0])
        top_pts.append([xs[-1], chain_y, 0.0])
        for rev_i, k in enumerate((3, 2, 1, 0)):
            target_y = mat_cy + (1.5 - k) * cell
            self.play_for_beat(
                10,
                sweep_bar.animate.set_color(self.accent()).move_to([mat_cx, target_y, 0.0]),
                GrowFromEdge(solved_bars[k], DOWN),
                frac=0.62 + 0.08 * rev_i)
        profile = VGroup(*[
            Line(top_pts[i], top_pts[i + 1], color=self.highlight(), stroke_width=3.2)
            for i in range(len(top_pts) - 1)
        ])
        self.play_for_beat(10, Create(profile), frac=1.00)

        # Beat 11: Clean fade bridge to Scene 08 boundary rules
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(eq), FadeOut(wire), FadeOut(node_dots), FadeOut(node_labs),
            FadeOut(wall_l), FadeOut(wall_r), FadeOut(grid_cells), FadeOut(brackets), FadeOut(prefactor),
            FadeOut(u_vec), FadeOut(zero_entries), FadeOut(sweep_bar), FadeOut(solved_bars), FadeOut(profile),
            *[FadeOut(rg) for rg in row_groups])


# ---------------------------------------------------------------------------
# Scene 08: Dirichlet, Neumann Ghost Point, and Robin Wall Rules (12 beats)
# ---------------------------------------------------------------------------

class BoundaryConditionsScene(SciVidScene):
    scene_id = "s08_boundary_conditions"
    default_duration_s = 74.0

    def construct(self):
        from manim import (
            Arrow, Axes, Create, DashedLine, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, Line, ManimColor, MathTex, RIGHT, Transform,
            UP, VGroup, Write)

        headline = self.make_text("Ghost points keep wall rules second order")
        headline.to_edge(UP, buff=0.40)

        xs_bvp, u_dir, u_neu, u_rob = _bvp_wall_solutions(n_intervals=24, g_d=0.65, g_n=1.10, beta=2.0, g_r=-0.50)
        h_vis = 0.10

        ax = Axes(
            x_range=[-0.16, 0.72, 0.16], y_range=[-0.10, 1.35, 0.40],
            x_length=7.4, y_length=4.0,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False})
        ax.move_to([-1.65, 0.20, 0.0])
        frame = _frame_axes(self, ax, (-0.16, 0.72), (-0.10, 1.35), stroke_width=2.2)
        wall_line = DashedLine(ax.c2p(0.0, -0.10), ax.c2p(0.0, 1.35), color=self.ink(), stroke_width=2.6, dash_length=0.11)
        wall_tag = MathTex(r"x = 0", font_size=34, color=self.ink()).next_to(ax.c2p(0.0, -0.10), DOWN, buff=0.14)
        out_tag = self.make_text("Outside", color=ManimColor("#7A8699")).scale(0.68).move_to(ax.c2p(-0.08, 1.22))
        in_tag = self.make_text("Inside bar", color=self.ink()).scale(0.68).move_to(ax.c2p(0.36, 1.22))

        # Beat 0: Show left wall domain x = 0
        self.play_for_beat(0, FadeIn(headline), FadeIn(frame), Create(wall_line), FadeIn(wall_tag), FadeIn(out_tag), FadeIn(in_tag), frac=1.00)

        # Beat 1: Dirichlet wall u(0) = g_D (real curve u_dir on x in [0, 0.70])
        mask = xs_bvp <= 0.70
        dir_curve = ax.plot_line_graph(x_values=xs_bvp[mask], y_values=u_dir[mask], add_vertex_dots=False, line_color=self.accent(), stroke_width=4.2)
        dir_dot = Dot(ax.c2p(0.0, float(u_dir[0])), radius=0.095, color=self.accent())
        dir_lab = MathTex(r"u_0 = g_D", font_size=38, color=self.accent()).move_to([4.20, 1.45, 0.0])
        self.play_for_beat(1, Create(dir_curve), FadeIn(dir_dot), Write(dir_lab), frac=1.00)

        # Beat 2: Known u_0 shifts to RHS f, matrix A stays unchanged
        rhs_note = MathTex(r"f_1 \leftarrow f_1 + \frac{g_D}{h^2}", font_size=36, color=self.ink()).move_to([4.20, 0.45, 0.0])
        self.play_for_beat(2, Write(rhs_note), Indicate(dir_dot, color=self.highlight()), frac=1.00)

        # Beat 3: Insulated or heated left wall (heat flux arrows)
        flux_arr = Arrow(ax.c2p(-0.14, 0.60), ax.c2p(-0.01, 0.60), buff=0.0, color=self.accent_alt(), stroke_width=4.4)
        self.play_for_beat(3, FadeOut(dir_curve), FadeOut(dir_dot), FadeOut(dir_lab), FadeOut(rhs_note), Create(flux_arr), frac=1.00)

        # Beat 4: Neumann wall slope u'(0) = g_N (real curve u_neu!)
        neu_curve = ax.plot_line_graph(x_values=xs_bvp[mask], y_values=u_neu[mask], add_vertex_dots=False, line_color=self.accent(), stroke_width=4.2)
        u0_n = float(u_neu[0])
        g_n = 1.10
        u1_n = float(np.interp(h_vis, xs_bvp, u_neu))
        u_ghost = u1_n - 2.0 * h_vis * g_n
        d_u0 = Dot(ax.c2p(0.0, u0_n), radius=0.092, color=self.highlight())
        d_u1 = Dot(ax.c2p(h_vis, u1_n), radius=0.088, color=self.accent())
        tan_wall = DashedLine(
            ax.c2p(-0.12, u0_n - 0.12 * g_n),
            ax.c2p(+0.14, u0_n + 0.14 * g_n),
            color=self.highlight(), stroke_width=3.2, dash_length=0.09)
        neu_lab = MathTex(r"u'(0) = g_N", font_size=38, color=self.highlight()).move_to([4.20, 1.45, 0.0])
        self.play_for_beat(4, Create(neu_curve), FadeIn(d_u0), FadeIn(d_u1), Create(tan_wall), Write(neu_lab), frac=1.00)

        # Beat 5: One-sided slope chord tilts off gold tangent -> first order O(h)
        one_chord = Line(ax.c2p(0.0, u0_n), ax.c2p(h_vis, u1_n), color=self.accent_alt(), stroke_width=4.2)
        oh_tag = MathTex(r"\text{One-sided: }\mathcal{O}(h)", font_size=34, color=self.accent_alt()).move_to([4.20, 0.55, 0.0])
        self.play_for_beat(5, Create(one_chord), Write(oh_tag), frac=1.00)

        # Beat 6: Place dashed glowing ghost point u_{-1} at x = -h (label strictly inside frame!)
        d_ghost = Dot(ax.c2p(-h_vis, u_ghost), radius=0.095, color=self.accent_alt())
        g_drop = DashedLine(ax.c2p(-h_vis, -0.10), ax.c2p(-h_vis, u_ghost), color=self.accent_alt(), stroke_width=1.8)
        g_lab = MathTex(r"u_{-1}", font_size=36, color=self.accent_alt()).next_to(d_ghost, UP, buff=0.14)
        mh_tag = MathTex(r"-h", font_size=34, color=self.accent_alt()).next_to(ax.c2p(-h_vis, -0.10), DOWN, buff=0.14)
        self.play_for_beat(6, FadeOut(one_chord), FadeOut(oh_tag), FadeOut(flux_arr), FadeIn(d_ghost), Create(g_drop), FadeIn(g_lab), FadeIn(mh_tag), frac=1.00)

        # Beat 7: Balanced central slope across the wall
        cen_chord = Line(ax.c2p(-h_vis, u_ghost), ax.c2p(h_vis, u1_n), color=self.accent(), stroke_width=4.6)
        eq_ghost = MathTex(
            r"\frac{u_1 - u_{-1}}{2h} = g_N", r"\;\Rightarrow\;", r"u_{-1} = u_1 - 2h g_N",
            font_size=40, color=self.ink()).to_edge(DOWN, buff=0.34)
        eq_ghost[0].set_color(self.accent())
        eq_ghost[2].set_color(self.highlight())
        self.play_for_beat(7, Create(cen_chord), Write(eq_ghost[0]), frac=1.00)

        # Beat 8: Solve for u_{-1} = u_1 - 2 h g_N
        self.play_for_beat(8, Write(eq_ghost[1]), Write(eq_ghost[2]), Indicate(eq_ghost[2], color=self.highlight()), frac=1.00)

        # Beat 9: Eliminate ghost point into row 0 of matrix A!
        row0_eq = MathTex(r"\frac{2u_0 - 2u_1}{h^2} = f_0 - \frac{2g_N}{h}", font_size=34, color=self.accent()).move_to([4.20, -0.35, 0.0])
        self.play_for_beat(9, d_ghost.animate.set_opacity(0.35), g_drop.animate.set_opacity(0.30), Write(row0_eq), frac=1.00)

        # Beat 10: Robin mixed air-cooling condition!
        rob_curve = ax.plot_line_graph(x_values=xs_bvp[mask], y_values=u_rob[mask], add_vertex_dots=False, line_color=self.highlight(), stroke_width=4.2)
        rob_lab = MathTex(r"\beta u_0 - u'(0) = g_R", font_size=34, color=self.highlight()).move_to([4.20, -1.25, 0.0])
        self.play_for_beat(10, Create(rob_curve), Write(rob_lab), frac=1.00)

        # Beat 11: Clean bridge fade out into Scene 09 (2D metal plate)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(frame), FadeOut(wall_line), FadeOut(wall_tag), FadeOut(out_tag), FadeOut(in_tag),
            FadeOut(neu_curve), FadeOut(rob_curve), FadeOut(d_u0), FadeOut(d_u1), FadeOut(tan_wall),
            FadeOut(d_ghost), FadeOut(g_drop), FadeOut(g_lab), FadeOut(mh_tag), FadeOut(cen_chord),
            FadeOut(neu_lab), FadeOut(row0_eq), FadeOut(rob_lab), FadeOut(eq_ghost))


# ---------------------------------------------------------------------------
# Scene 09: 2D Square Plate, 5-Point Compass Stencil & 3D Thermal Mountain (13 beats)
# ---------------------------------------------------------------------------

class Laplacian2dScene(SciVid3DScene):
    scene_id = "s09_laplacian_2d"
    default_duration_s = 82.0

    def construct(self):
        from manim import (
            Circle, Create, Cube, DEGREES, DOWN, FadeIn, FadeOut, Indicate,
            Line, ManimColor, MathTex, OUT, Rotate, Square, Surface, Tex,
            Transform, UP, VGroup, Write)

        self.set_camera_orientation(phi=0 * DEGREES, theta=-90 * DEGREES)

        c_3d = np.array([-2.25, 0.25, 0.0])
        side = 2.95
        n6 = 6
        cell = side / n6

        headline = self.make_text("Four neighbors balance every point on a plate")
        headline.to_edge(UP, buff=0.40)
        headline.set_opacity(0.0)
        self.add_fixed_in_frame_mobjects(headline)

        # 1D starting bar stretching cleanly into 6x6 square metal plate
        xs_1d = [c_3d[0] + (k - 2.5) * (side / 5.0) for k in range(6)]
        wire_in, dots_in, _ = _make_bridge_chain(self, xs_1d, y_pos=c_3d[1], bracket_center_idx=2)

        grid_sq = VGroup()
        centers = [[None] * n6 for _ in range(n6)]
        for i in range(n6):
            for j in range(n6):
                cx = c_3d[0] + (j - 2.5) * cell
                cy = c_3d[1] + (2.5 - i) * cell
                centers[i][j] = np.array([cx, cy, 0.0])
                sq = Square(side_length=cell * 0.94, stroke_color=self.ink(), stroke_width=1.1, stroke_opacity=0.75)
                sq.set_fill(ManimColor(_heat_hex(0.02)), opacity=0.85)
                sq.move_to(centers[i][j])
                grid_sq.add(sq)
        edge_border = Square(side_length=side, color=self.accent(), stroke_width=3.2).move_to(c_3d)

        # Beat 0: Stretch 1D bar into flat 2D square plate with cool zero edges
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(wire_in), FadeIn(dots_in), frac=0.35)
        self.play_for_beat(0, FadeOut(wire_in), FadeOut(dots_in), FadeIn(grid_sq), Create(edge_border), frac=1.00)

        # Beat 1: Row index i and column index j with spacing h
        i_lab = self.make_math("i", color=self.highlight()).move_to([c_3d[0] - side / 2.0 - 0.36, c_3d[1], 0.0])
        j_lab = self.make_math("j", color=self.accent()).move_to([c_3d[0], c_3d[1] + side / 2.0 + 0.36, 0.0])
        i_lab.set_opacity(0.0)
        j_lab.set_opacity(0.0)
        self.add_fixed_in_frame_mobjects(i_lab, j_lab)
        self.play_for_beat(1, FadeOut(edge_border), i_lab.animate.set_opacity(1.0), j_lab.animate.set_opacity(1.0), frac=1.00)

        # Beat 2: Horizontal & vertical 1D stencils intersecting at (i, j)
        ci, cj = 2, 2
        p_c = centers[ci][cj]
        row_bar = Line(centers[ci][cj - 1], centers[ci][cj + 1], color=self.accent(), stroke_width=5.0)
        col_bar = Line(centers[ci - 1][cj], centers[ci + 1][cj], color=self.highlight(), stroke_width=5.0)
        self.play_for_beat(2, Create(row_bar), Create(col_bar), frac=1.00)

        # Mini right-side compass glyph + Center: +4 / Neighbors: -1
        mini_s = 0.36
        mini_plus = VGroup()
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            msq = Square(side_length=mini_s * 0.90, color=self.highlight(), stroke_width=2.2)
            msq.set_fill(self.highlight(), opacity=0.22)
            msq.move_to([dj * mini_s, -di * mini_s, 0.0])
            mini_plus.add(msq)
        mc = Square(side_length=mini_s * 0.90, color=self.accent_alt(), stroke_width=2.6)
        mc.set_fill(self.accent_alt(), opacity=0.35)
        mini_plus.add(mc)
        note1 = Tex(r"Center: $+4$", font_size=self.font_size, color=self.accent_alt())
        note2 = Tex(r"Neighbors: $-1$", font_size=self.font_size, color=self.highlight())
        right_panel = VGroup(mini_plus, note1, note2).arrange(DOWN, buff=0.38).move_to([3.45, 0.35, 0.0])
        right_panel.set_opacity(0.0)
        self.add_fixed_in_frame_mobjects(right_panel)

        # Beat 3: Center weight +4
        c_sq = Square(side_length=cell * 0.94, color=self.accent_alt(), stroke_width=4.6).move_to(p_c)
        self.play_for_beat(3, FadeIn(c_sq), mini_plus.animate.set_opacity(1.0), note1.animate.set_opacity(1.0), frac=1.00)

        # Beat 4: Four compass neighbors -1
        nb_sqs = VGroup(*[
            Square(side_length=cell * 0.94, color=self.highlight(), stroke_width=3.6).move_to(centers[ci + di][cj + dj])
            for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1))
        ])
        self.play_for_beat(4, FadeIn(nb_sqs), note2.animate.set_opacity(1.0), frac=1.00)

        # Beat 5 & 6: Full grid Laplacian equation = f_{i,j}
        lap_eq = MathTex(
            r"-\nabla_h^2 u_{i,j} = \frac{4u_{i,j}-u_{i-1,j}-u_{i+1,j}-u_{i,j-1}-u_{i,j+1}}{h^2}",
            r"= f_{i,j}",
            font_size=36, color=self.ink()).to_edge(DOWN, buff=0.34)
        lap_eq[1].set_color(self.accent_alt())
        self.add_fixed_in_frame_mobjects(lap_eq)
        self.play_for_beat(5, Write(lap_eq[0]), frac=1.00)
        self.play_for_beat(6, Write(lap_eq[1]), Indicate(lap_eq[1], color=self.accent_alt()), frac=1.00)

        # Beat 7 & 8: Rearrange into four-neighbor average + (1/4) h^2 f_{i,j}
        avg_eq = MathTex(
            r"u_{i,j}", r"=", r"\frac{1}{4}\bigl(",
            r"u_{i-1,j}+u_{i+1,j}+u_{i,j-1}+u_{i,j+1}",
            r"+", r"h^2 f_{i,j}", r"\bigr)",
            font_size=40, color=self.ink()).to_edge(DOWN, buff=0.36)
        avg_eq[0].set_color(self.accent())
        avg_eq[3].set_color(self.highlight())
        avg_eq[5].set_color(self.accent_alt())
        self.play_for_beat(7, lap_eq.animate.set_opacity(0.0), frac=0.35)
        self.remove(lap_eq)
        avg_eq.set_opacity(0.0)
        self.add_fixed_in_frame_mobjects(avg_eq)
        self.play_for_beat(7, avg_eq.animate.set_opacity(1.0), frac=1.00)
        self.play_for_beat(8, Indicate(avg_eq[3], color=self.highlight()), Indicate(avg_eq[5], color=self.accent_alt()), frac=1.00)

        # Beat 9: Pitch smoothly into exact 1:1:1 3D Cube with flat plate & central heat glow!
        xs_p, ys_p, _, raw_states, g_peak = _relax_2d_poisson_states(n=13, n_iters=220)
        z_bot = -side / 2.0
        cube = Cube(side_length=side).set_fill(opacity=0.0).set_stroke(color=self.ink(), width=1.6, opacity=0.68)
        cube.move_to(c_3d).rotate(34 * DEGREES, axis=OUT, about_point=c_3d)
        base_glow = Circle(radius=0.55, stroke_width=0.0).set_fill(self.accent_alt(), opacity=0.32)
        base_glow.move_to([c_3d[0], c_3d[1], z_bot + 0.04])

        def build_plate_surface(state_2d, yaw_deg=34.0):
            def func(u_par, v_par):
                jx = u_par * (len(ys_p) - 1)
                iy = v_par * (len(xs_p) - 1)
                j0 = min(len(ys_p) - 2, int(jx))
                i0 = min(len(xs_p) - 2, int(iy))
                fj, fi = jx - j0, iy - i0
                val = (
                    (1 - fi) * (1 - fj) * state_2d[i0, j0]
                    + fi * (1 - fj) * state_2d[i0 + 1, j0]
                    + (1 - fi) * fj * state_2d[i0, j0 + 1]
                    + fi * fj * state_2d[i0 + 1, j0 + 1]
                )
                norm = max(0.0, min(1.0, val / g_peak))
                return np.array([
                    c_3d[0] + (u_par - 0.5) * side,
                    c_3d[1] + (0.5 - v_par) * side,
                    z_bot + 0.10 + norm * (side * 0.85),
                ])

            surf = Surface(
                func, u_range=[1.0, 0.0], v_range=[0.0, 1.0],
                resolution=(14, 14), fill_opacity=0.92, stroke_width=0.45,
                stroke_color=ManimColor("#0D131D"), stroke_opacity=0.42)
            surf.set_shade_in_3d(False)
            state_scale = max(0.0, min(1.0, float(np.max(state_2d)) / g_peak))
            z_vals = [m.get_center()[2] for m in surf]
            z_lo, z_hi = min(z_vals), max(z_vals)
            for mob, pz in zip(surf, z_vals):
                rel = (pz - z_lo) / max(1e-6, z_hi - z_lo) if z_hi > z_lo + 1e-4 else 0.0
                mob.set_fill(ManimColor(_heat_hex(rel * state_scale)), opacity=0.92)
            surf.rotate(yaw_deg * DEGREES, axis=OUT, about_point=c_3d)
            return surf

        surf = build_plate_surface(raw_states[0], yaw_deg=34.0)
        b9_s, _ = self.beat_window(9)
        self.play_to(b9_s + 0.35, FadeOut(grid_sq), FadeOut(row_bar), FadeOut(col_bar), FadeOut(c_sq), FadeOut(nb_sqs), FadeOut(i_lab), FadeOut(j_lab))
        self.move_camera(
            phi=58 * DEGREES, theta=-90 * DEGREES, run_time=0.80,
            added_anims=[FadeIn(cube), FadeIn(base_glow), FadeIn(surf)])
        self._used_s += 0.80
        self.play_for_beat(9, Transform(surf, build_plate_surface(raw_states[1], yaw_deg=38.0)),
                           Rotate(cube, angle=4 * DEGREES, axis=OUT, about_point=c_3d), frac=1.00)

        # Beat 10: Sweep after sweep lifts the 3D surface smoothly
        self.play_for_beat(
            10, Transform(surf, build_plate_surface(raw_states[2], yaw_deg=48.0)),
            Rotate(cube, angle=10 * DEGREES, axis=OUT, about_point=c_3d), frac=1.00, max_anim_s=2.2)

        # Beat 11: Over-relaxation omega in (1, 2) note while rising briskly
        omega_note = MathTex(r"\text{SOR: }1 < \omega < 2", font_size=38, color=self.highlight()).move_to([3.45, -1.25, 0.0])
        omega_note.set_opacity(0.0)
        self.add_fixed_in_frame_mobjects(omega_note)
        self.play_for_beat(
            11, omega_note.animate.set_opacity(1.0),
            Transform(surf, build_plate_surface(raw_states[3], yaw_deg=58.0)),
            Rotate(cube, angle=10 * DEGREES, axis=OUT, about_point=c_3d), frac=1.00, max_anim_s=2.2)

        # Beat 12: Smooth final rise to steady mountain glow, then clean fade out to Scene 10!
        self.play_for_beat(
            12, Transform(surf, build_plate_surface(raw_states[-1], yaw_deg=68.0)),
            Rotate(cube, angle=10 * DEGREES, axis=OUT, about_point=c_3d), frac=0.68, max_anim_s=2.0)
        self.fade_out_at_end(
            headline.animate.set_opacity(0.0), avg_eq.animate.set_opacity(0.0),
            right_panel.animate.set_opacity(0.0), omega_note.animate.set_opacity(0.0),
            FadeOut(cube), FadeOut(base_glow), FadeOut(surf))


# ---------------------------------------------------------------------------
# Scene 10: Five-Point Fourth-Order Stencil & Matrix Bandwidth Cost (11 beats)
# ---------------------------------------------------------------------------

class HigherOrderScene(SciVidScene):
    scene_id = "s10_higher_order"
    default_duration_s = 70.0

    def construct(self):
        from manim import (
            Axes, Create, Dot, DOWN, FadeIn, FadeOut, Indicate, LEFT, Line,
            ManimColor, MathTex, Rectangle, Square, Transform, UP, VGroup, Write)

        headline = self.make_text("Five points reach fourth-order accuracy")
        headline.to_edge(UP, buff=0.40)

        # Top horizontal 5-point stencil line
        y_st = 1.65
        xs_st = [-3.6 + k * 1.8 for k in range(5)]
        st_wire = Line([xs_st[0] - 0.6, y_st, 0.0], [xs_st[-1] + 0.6, y_st, 0.0], color=self.ink(), stroke_width=2.6)
        st_dots = VGroup(*[
            Dot([xv, y_st, 0.0], radius=0.10 if k == 2 else 0.088,
                color=self.highlight() if k == 2 else (self.accent() if k in (1, 3) else self.accent_alt()))
            for k, xv in enumerate(xs_st)
        ])
        st_labs = VGroup(*[
            MathTex(lbl, font_size=34, color=self.ink()).next_to([xs_st[k], y_st, 0.0], DOWN, buff=0.20)
            for k, lbl in enumerate((r"i-2", r"i-1", r"i", r"i+1", r"i+2"))
        ])
        b3 = Rectangle(width=2.3 * 1.8, height=0.66, color=self.accent(), stroke_width=3.0).move_to([0.0, y_st, 0.0])
        b5 = Rectangle(width=4.3 * 1.8, height=0.74, color=self.highlight(), stroke_width=3.2).move_to([0.0, y_st, 0.0])

        # Beat 0 & 1: Start from 3-point O(h^2) stencil
        self.play_for_beat(0, FadeIn(headline), Create(st_wire), FadeIn(st_dots[1:4]), FadeIn(st_labs[1:4]), FadeIn(b3), frac=1.00)
        self.play_for_beat(1, Indicate(b3, color=self.accent()), frac=1.00)

        # Beat 2: Reach one step further out to i-2 and i+2!
        self.play_for_beat(2, FadeIn(st_dots[0]), FadeIn(st_dots[4]), FadeIn(st_labs[0]), FadeIn(st_labs[4]), Transform(b3, b5), frac=1.00)

        # Beat 3 & 4: Full 5-point formula + weights [-1, +16, -30, +16, -1] above nodes
        eq = MathTex(
            r"D_4^2 u_i", r"=", r"\frac{-u_{i-2}+16u_{i-1}-30u_i+16u_{i+1}-u_{i+2}}{12h^2}",
            r"= u''(x_i) + \mathcal{O}(h^4)",
            font_size=38, color=self.ink()).to_edge(DOWN, buff=0.34)
        if eq.width > 12.6:
            eq.scale_to_fit_width(12.6)
        eq[0].set_color(self.highlight())
        eq[2].set_color(self.accent())
        w_tags = VGroup(*[
            MathTex(w, font_size=34, color=self.highlight() if k == 2 else self.accent()).next_to([xs_st[k], y_st, 0.0], UP, buff=0.18)
            for k, w in enumerate((r"-1", r"+16", r"-30", r"+16", r"-1"))
        ])
        self.play_for_beat(3, Write(eq[0]), Write(eq[1]), frac=1.00)
        self.play_for_beat(4, Write(eq[2]), Write(eq[3]), FadeIn(w_tags), frac=1.00)

        # Beat 5 & 6: Real log-log convergence chart (_stencil_convergence_curves: 4x vs 16x drop!)
        hs, err2, err4 = _stencil_convergence_curves(x0=0.35)
        lx = np.log10(hs)
        ly2 = np.log10(err2)
        ly4 = np.log10(err4)
        c_ax = Axes(
            x_range=[-2.15, -0.65, 0.5], y_range=[-7.2, 0.8, 2.0],
            x_length=6.6, y_length=3.8,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False})
        c_ax.move_to([-1.85, 0.20, 0.0])
        c_fr = _frame_axes(self, c_ax, (-2.15, -0.65), (-7.2, 0.8), stroke_width=2.2)
        c_x = self.make_math(r"\log h", color=self.ink()).next_to(c_fr, DOWN, buff=0.14)
        c_y = self.make_text("Error", color=self.ink()).next_to(c_ax.c2p(-2.15, 0.8), UP, buff=0.12).align_to(c_fr, LEFT)
        line2 = c_ax.plot_line_graph(x_values=lx, y_values=ly2, add_vertex_dots=False, line_color=self.accent_alt(), stroke_width=4.0)
        line4 = c_ax.plot_line_graph(x_values=lx, y_values=ly4, add_vertex_dots=False, line_color=self.accent(), stroke_width=4.4)
        leg = VGroup(
            _legend_entry(self, "3-point: 4x drop", self.accent_alt()),
            _legend_entry(self, "5-point: 16x drop", self.accent()),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.32).move_to([3.85, 0.45, 0.0])

        self.play_for_beat(
            5, FadeOut(st_wire), FadeOut(st_dots), FadeOut(st_labs), FadeOut(b3), FadeOut(w_tags),
            FadeIn(c_fr), FadeIn(c_x), FadeIn(c_y), frac=1.00)
        self.play_for_beat(6, Create(line2), Create(line4), FadeIn(leg), frac=1.00)

        # Beat 7 & 8: Matrix bandwidth cost — 3 diagonals vs 5 diagonals side by side!
        def make_band_matrix(cx, cy, half_bw, color, title_txt):
            n_m = 7
            cs = 0.42
            grp = VGroup()
            for r_i in range(n_m):
                for c_i in range(n_m):
                    sq = Square(side_length=cs * 0.90, stroke_width=0.6, stroke_color=self.ink(), stroke_opacity=0.25)
                    active = abs(r_i - c_i) <= half_bw
                    sq.set_fill(color if active else ManimColor("#141C29"), opacity=0.88 if active else 0.35)
                    sq.move_to([cx + (c_i - 3.0) * cs, cy + (3.0 - r_i) * cs, 0.0])
                    grp.add(sq)
            ttl = self.make_text(title_txt, color=color).scale(0.86).next_to(grp, UP, buff=0.24)
            return VGroup(grp, ttl)

        mat3 = make_band_matrix(-2.65, 0.05, 1, self.accent(), "3 diagonals")
        mat5 = make_band_matrix(+2.65, 0.05, 2, self.highlight(), "5 diagonals")
        self.play_for_beat(7, FadeOut(c_fr), FadeOut(c_x), FadeOut(c_y), FadeOut(line2), FadeOut(line4), FadeOut(leg), frac=1.00)
        self.play_for_beat(8, FadeIn(mat3), FadeIn(mat5), frac=1.00)

        # Beat 9: Boundary-adjacent rows need one-sided stencils
        top_row_hi = Rectangle(width=7 * 0.42 + 0.10, height=0.46, color=self.accent_alt(), stroke_width=3.2)
        top_row_hi.move_to([+2.65, 0.05 + 3.0 * 0.42, 0.0])
        bot_row_hi = Rectangle(width=7 * 0.42 + 0.10, height=0.46, color=self.accent_alt(), stroke_width=3.2)
        bot_row_hi.move_to([+2.65, 0.05 - 3.0 * 0.42, 0.0])
        wall_note = self.make_text("One-sided near walls", color=self.accent_alt()).scale(0.82).next_to(mat5[0], DOWN, buff=0.20)
        self.play_for_beat(9, FadeIn(top_row_hi), FadeIn(bot_row_hi), FadeIn(wall_note), frac=1.00)

        # Beat 10: Clean Part II -> Part III bridge fade out
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(eq), FadeOut(mat3), FadeOut(mat5),
            FadeOut(top_row_hi), FadeOut(bot_row_hi), FadeOut(wall_note))
