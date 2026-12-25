"""Part II Manim scenes (s05 through s08): FEM Weak Hats, Smooth-Grid Matrix Tie, 3D Curved Holes & Material Jumps."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from cmp_solvers import (
    _frame_axes,
    _legend_entry,
    _make_bar_axes,
    _make_cube_wireframe,
    curved_hole_geometry_comparison,
    eval_exact_1d,
    eval_hat_basis,
    harmonic_mean_k,
    same_matrix_comparison,
    solve_fdm_1d,
    solve_fem_1d,
    solve_fvm_1d,
)


# ---------------------------------------------------------------------------
# Scene 05: FEM Weak Energy Form, Hat Functions & Stiffness Matrix K (13 beats)
# ---------------------------------------------------------------------------

class FemWeakHatsScene(SciVidScene):
    scene_id = "s05_fem_weak_hats"
    default_duration_s = 90.0

    def construct(self):
        from manim import (
            Create, DashedVMobject, Dot, DOWN, FadeIn, FadeOut, Indicate,
            LEFT, Line, ManimColor, MathTex, Rectangle, RIGHT, Square, UP, VGroup, Write)

        headline = self.make_text("Hat shapes turn weak energy into a matrix")
        headline.to_edge(UP, buff=0.38)

        n_el = 6
        fem = solve_fem_1d("smooth", n_el, order=1)
        xs = fem["nodes"]
        ax, _, framed_ax = _make_bar_axes(self, center=(-2.45, 0.10, 0.0), x_len=6.4, y_len=3.5, y_range=(-0.10, 1.32, 0.5))
        node_dots = VGroup(*[Dot(ax.c2p(x, 0.0), radius=0.070, color=self.ink()) for x in xs])

        eq_weak_l = MathTex(r"\int_0^L k\, u'\, v'\, dx", font_size=34, color=self.accent_alt())
        eq_weak_m = MathTex(r"=", font_size=34, color=self.ink())
        eq_weak_r = MathTex(r"\int_0^L f\, v\, dx", font_size=34, color=self.highlight())
        eq_weak = VGroup(eq_weak_l, eq_weak_m, eq_weak_r).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.34)

        # Beat 0: Framed bar with nodes + weak energy form after integration by parts
        self.play_for_beat(0, FadeIn(headline), FadeIn(framed_ax), FadeIn(node_dots), Write(eq_weak), total_beats=13, frac=1.00)

        # Beat 1: Highlight shared first derivatives u' and v'
        self.play_for_beat(1, Indicate(eq_weak_l, color=self.accent_alt()), total_beats=13, frac=1.00)

        def make_hat(idx, weight=1.0, col=None, sw=4.0):
            pts = [ax.c2p(xv, weight * eval_hat_basis(idx, n_el, xv)) for xv in xs]
            return VGroup(*[Line(pts[k], pts[k + 1], color=col, stroke_width=sw) for k in range(len(pts) - 1)])

        # Beat 2: Draw one linear hat N_j rising to 1 at node j=3
        hat_j = make_hat(3, 1.0, self.accent_alt(), 4.5)
        hat_lab = MathTex(r"N_j(x)", font_size=34, color=self.accent_alt()).move_to(ax.c2p(xs[3] + 0.14, 1.08))
        self.play_for_beat(2, Create(hat_j), FadeIn(hat_lab), total_beats=13, frac=1.00)

        # Beat 3: Highlight flat zero tails outside two touching elements
        tail_l = Line(ax.c2p(0.0, 0.0), ax.c2p(xs[2], 0.0), color=self.highlight(), stroke_width=5.0)
        tail_r = Line(ax.c2p(xs[4], 0.0), ax.c2p(1.0, 0.0), color=self.highlight(), stroke_width=5.0)
        self.play_for_beat(3, FadeIn(tail_l), FadeIn(tail_r), total_beats=13, frac=0.50)
        self.play_for_beat(3, FadeOut(tail_l), FadeOut(tail_r), total_beats=13, frac=1.00)

        # Beat 4: Scale all interior hats by real FEM weights U_j and sum into u_h(x)
        scaled_hats = VGroup(*[make_hat(j, fem["u"][j], self.highlight(), 2.2) for j in range(1, n_el)])
        ex_c = DashedVMobject(
            ax.plot(lambda x: eval_exact_1d("smooth", x)["u"], x_range=[0.0, 1.0], color=self.ink(), stroke_width=2.4),
            num_dashes=30)
        uh_segs = VGroup(*[Line(ax.c2p(xs[k], fem["u"][k]), ax.c2p(xs[k + 1], fem["u"][k + 1]), color=self.accent_alt(), stroke_width=4.4) for k in range(n_el)])
        eq_sum = MathTex(r"u_h(x) = \sum_{j=1}^{M} U_j\, N_j(x)", font_size=32, color=self.ink()).move_to([3.75, 2.22, 0.0])
        self.play_for_beat(4, FadeOut(hat_j), FadeOut(hat_lab), FadeIn(scaled_hats), Create(ex_c), Create(uh_segs), Write(eq_sum), total_beats=13, frac=1.00)

        # Beat 5: Galerkin choice u_h, v_h in V_h
        gal_tag = MathTex(r"u_h,\; v_h \in V_h", font_size=34, color=self.accent()).move_to([3.75, 1.05, 0.0])
        self.play_for_beat(5, Write(gal_tag), total_beats=13, frac=1.00)

        # Beat 6: Stiffness matrix entry K_ij and system K U = f
        kij_tag = MathTex(r"K_{ij} = \int_0^L k\, N_i'\, N_j'\, dx", font_size=28, color=self.accent_alt()).move_to([3.75, 0.05, 0.0])
        self.play_for_beat(6, Write(kij_tag), total_beats=13, frac=1.00)

        # Beat 7: Reveal crisp 5x5 tridiagonal stiffness grid on right panel!
        mat_grp = VGroup()
        m_n = n_el - 1
        cell_s = 0.44
        mat_cx, mat_cy = 3.75, -0.35
        diag_cells = VGroup()
        off_cells = VGroup()
        for r in range(m_n):
            for c in range(m_n):
                sq = Square(side_length=cell_s - 0.03).move_to([mat_cx + (c - 2.0) * cell_s, mat_cy + (2.0 - r) * cell_s, 0.0])
                if r == c:
                    sq.set_fill(self.accent_alt(), opacity=0.35)
                    sq.set_stroke(self.ink(), width=1.1)
                    lbl = MathTex("2", font_size=22, color=self.ink()).move_to(sq.get_center())
                    diag_cells.add(VGroup(sq, lbl))
                elif abs(r - c) == 1:
                    sq.set_fill(self.accent(), opacity=0.35)
                    sq.set_stroke(self.ink(), width=0.9)
                    lbl = MathTex("-1", font_size=20, color=self.ink()).move_to(sq.get_center())
                    off_cells.add(VGroup(sq, lbl))
                else:
                    sq.set_fill(ManimColor("#1A2233"), opacity=0.85)
                    sq.set_stroke(ManimColor("#313E55"), width=0.6)
                    mat_grp.add(sq)
        mat_all = VGroup(mat_grp, diag_cells, off_cells)
        ku_tag = MathTex(r"\mathbf{K}\mathbf{U} = \mathbf{f}", font_size=34, color=self.highlight()).next_to(mat_all, UP, buff=0.48)
        self.play_for_beat(7, FadeOut(gal_tag), FadeOut(kij_tag), total_beats=13, frac=0.35)
        self.play_for_beat(7, FadeIn(mat_all), Write(ku_tag), total_beats=13, frac=1.00)

        # Beat 8: Highlight symmetry K^T = K on off-diagonals
        sym_tag = MathTex(r"K_{ij} = K_{ji}", font_size=30, color=self.accent()).next_to(mat_all, DOWN, buff=0.20)
        self.play_for_beat(8, Write(sym_tag), Indicate(off_cells, color=self.accent()), total_beats=13, frac=1.00)

        # Beat 9: Galerkin orthogonality a(u - u_h, v_h) = 0
        orth_tag = MathTex(r"a(u - u_h,\, v_h) = 0", font_size=30, color=ManimColor("#4ADE80")).move_to([3.75, 2.15, 0.0])
        self.play_for_beat(9, FadeOut(eq_sum), total_beats=13, frac=0.35)
        self.play_for_beat(9, Write(orth_tag), total_beats=13, frac=1.00)

        # Beat 10 & 11: Spotlight the [-1, 2, -1] tridiagonal band -> tease the surprise tie!
        self.play_for_beat(10, Indicate(diag_cells, color=self.highlight(), scale_factor=1.08), total_beats=13, frac=1.00)
        self.play_for_beat(11, Indicate(mat_all, color=self.highlight(), scale_factor=1.04), total_beats=13, frac=1.00)

        # Beat 12: Clean handoff into Scene 06 (Same Matrix on Smooth Uniform Grids)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(framed_ax), FadeOut(node_dots),
            FadeOut(scaled_hats), FadeOut(ex_c), FadeOut(uh_segs),
            FadeOut(mat_all), FadeOut(ku_tag), FadeOut(sym_tag), FadeOut(orth_tag), FadeOut(eq_weak))


# ---------------------------------------------------------------------------
# Scene 06: Surprise Equivalence on Smooth Uniform Grids (12 beats)
# ---------------------------------------------------------------------------

class SameMatrixSmoothScene(SciVidScene):
    scene_id = "s06_same_matrix_smooth"
    default_duration_s = 82.0

    def construct(self):
        from manim import (
            Create, DashedVMobject, Dot, DOWN, FadeIn, FadeOut, Indicate,
            LEFT, Line, ManimColor, MathTex, Rectangle, RIGHT, RoundedRectangle,
            UP, VGroup, Write)

        headline = self.make_text("All three give the same smooth matrix")
        headline.to_edge(UP, buff=0.38)

        cmp = same_matrix_comparison(n_int=5)
        assert cmp["max_diff_fdm_fem"] < 1e-12

        # 3 clean side-by-side method columns at y = 0.75
        col_xs = [-4.45, 0.0, 4.45]
        specs = [
            ("FDM (scaled)", r"\frac{1}{h}\bigl(-u_{i-1} + 2u_i - u_{i+1}\bigr)", self.highlight()),
            ("FVM (vertex)", r"\frac{1}{h}\bigl(-u_{i-1} + 2u_i - u_{i+1}\bigr)", self.accent()),
            ("FEM (P1)", r"\frac{1}{h}\bigl(-U_{i-1} + 2U_i - U_{i+1}\bigr)", self.accent_alt()),
        ]
        cards = VGroup()
        for cx, (title_s, eq_s, col) in zip(col_xs, specs):
            box = RoundedRectangle(
                corner_radius=0.12, width=4.05, height=1.82,
                fill_color=ManimColor("#161D2B"), fill_opacity=0.95,
                stroke_color=col, stroke_width=2.3).move_to([cx, 1.25, 0.0])
            hdr = self.make_text(title_s, color=col).scale(0.76).move_to([cx, 1.78, 0.0])
            eq = MathTex(eq_s, font_size=24, color=self.ink()).move_to([cx, 0.92, 0.0])
            cards.add(VGroup(box, hdr, eq))

        setup_tag = MathTex(r"k = 1, \quad a = 0, \quad \text{uniform } h", font_size=32, color=self.ink()).move_to([0.0, 2.52, 0.0])

        # Beat 0: Headline + uniform k=1, a=0 tag
        self.play_for_beat(0, FadeIn(headline), Write(setup_tag), total_beats=12, frac=1.00)

        # Beats 1, 2, 3: Reveal FDM, FVM, and FEM cards cleanly one by one
        self.play_for_beat(1, FadeIn(cards[0]), total_beats=12, frac=1.00)
        self.play_for_beat(2, FadeIn(cards[1]), total_beats=12, frac=1.00)
        self.play_for_beat(3, FadeIn(cards[2]), total_beats=12, frac=1.00)

        # Beat 4: Reveal ONE unified shared tridiagonal matrix below the 3 cards!
        eq_mat = MathTex(
            r"\mathbf{A}_{\mathrm{FDM}} = \mathbf{A}_{\mathrm{FVM}} = \mathbf{K}_{\mathrm{FEM}} = \frac{1}{h}"
            r"\begin{bmatrix} 2 & -1 & 0 & 0 \\ -1 & 2 & -1 & 0 \\ 0 & -1 & 2 & -1 \\ 0 & 0 & -1 & 2 \end{bmatrix}",
            font_size=30, color=ManimColor("#4ADE80")).move_to([0.0, -1.35, 0.0])
        self.play_for_beat(4, Write(eq_mat), total_beats=12, frac=1.00)

        # Beat 5: Right-hand load vector comparison line at bottom
        rhs_tag = MathTex(
            r"\text{RHS:}\quad h f(x_i)\;\;\text{(FDM)} \quad\text{vs.}\quad \int f\,dx\;\;\text{(FVM)} \quad\text{vs.}\quad \int f N_i\,dx\;\;\text{(FEM)}",
            font_size=26, color=self.ink()).to_edge(DOWN, buff=0.30)
        self.play_for_beat(5, Write(rhs_tag), total_beats=12, frac=1.00)

        # Beat 6: Swap bottom matrix to one framed smooth-benchmark plot overlaying all 3 real solvers!
        ax, _, fr = _make_bar_axes(self, center=(-1.85, -0.45, 0.0), x_len=6.8, y_len=3.3, y_range=(-0.10, 1.25, 0.5))
        n_cmp = 8
        r_fdm = solve_fdm_1d("smooth", n_cmp)
        r_fvm = solve_fvm_1d("smooth", n_cmp)
        r_fem = solve_fem_1d("smooth", n_cmp, order=1)
        ex_c = DashedVMobject(ax.plot(lambda x: eval_exact_1d("smooth", x)["u"], x_range=[0.0, 1.0], color=self.ink(), stroke_width=2.4), num_dashes=32)
        fvm_bars = VGroup()
        for i in range(n_cmp):
            p0 = ax.c2p(r_fvm["faces"][i], 0.0)
            p1 = ax.c2p(r_fvm["faces"][i + 1], r_fvm["u"][i])
            b = Rectangle(width=max(0.05, p1[0] - p0[0] - 0.03), height=max(0.04, p1[1] - p0[1]),
                          fill_color=self.accent(), fill_opacity=0.22, stroke_color=self.accent(), stroke_width=1.4)
            b.move_to([0.5 * (p0[0] + p1[0]), p0[1] + 0.5 * (p1[1] - p0[1]), 0.0])
            fvm_bars.add(b)
        fem_segs = VGroup(*[Line(ax.c2p(r_fem["nodes"][k], r_fem["u"][k]), ax.c2p(r_fem["nodes"][k + 1], r_fem["u"][k + 1]), color=self.accent_alt(), stroke_width=3.6) for k in range(n_cmp)])
        fdm_dots = VGroup(*[Dot(ax.c2p(x, u), radius=0.072, color=self.highlight()) for x, u in zip(r_fdm["xs"], r_fdm["u"])])
        leg = VGroup(
            _legend_entry(self, "Exact", self.ink()),
            _legend_entry(self, "FDM dots", self.highlight()),
            _legend_entry(self, "FVM bars", self.accent()),
            _legend_entry(self, "FEM hats", self.accent_alt()),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.24).move_to([3.85, -0.35, 0.0])
        self.play_for_beat(
            6,
            FadeOut(cards), FadeOut(eq_mat), FadeOut(setup_tag), FadeOut(rhs_tag),
            FadeIn(fr), Create(ex_c), FadeIn(fvm_bars), Create(fem_segs), FadeIn(fdm_dots), FadeIn(leg),
            total_beats=12, frac=1.00)

        # Beat 7: Highlight tight agreement across all three on smooth uniform bar
        tie_tag = self.make_text("Close match on smooth uniform grids", color=ManimColor("#4ADE80")).scale(0.84).move_to([0.0, 2.05, 0.0])
        self.play_for_beat(7, FadeIn(tie_tag), total_beats=12, frac=1.00)

        # Beat 8: Emphasize smooth-grid condition limit
        self.play_for_beat(8, Indicate(tie_tag, color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 9 & 10: Reveal the 3 stress tests that break the tie wide open!
        t_cards = VGroup()
        t_specs = [("1. Curved holes", self.highlight()), ("2. Material jumps", self.accent()), ("3. Nonlinear shocks", self.accent_alt())]
        for tx, (ts, col) in zip([-4.25, 0.0, 4.25], t_specs):
            b = RoundedRectangle(corner_radius=0.10, width=3.80, height=0.86, fill_color=ManimColor("#161D2B"), fill_opacity=0.95, stroke_color=col, stroke_width=2.1).move_to([tx, -2.95, 0.0])
            lb = self.make_text(ts, color=col).scale(0.72).move_to(b.get_center())
            t_cards.add(VGroup(b, lb))
        self.play_for_beat(9, FadeIn(t_cards), total_beats=12, frac=1.00)
        self.play_for_beat(10, Indicate(t_cards[0], color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 11: Smooth handoff to Scene 07 (3D Curved Geometry & Meshes)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(tie_tag), FadeOut(fr), FadeOut(ex_c),
            FadeOut(fvm_bars), FadeOut(fem_segs), FadeOut(fdm_dots), FadeOut(leg), FadeOut(t_cards))


# ---------------------------------------------------------------------------
# Scene 07: 3D Curved Hole Mesh Comparison Inside Three 1:1:1 Cubes (13 beats)
# ---------------------------------------------------------------------------

class GeometryMeshes3DScene(SciVid3DScene):
    scene_id = "s07_geometry_meshes_3d"
    default_duration_s = 90.0

    def construct(self):
        from manim import (
            Circle, Create, DEGREES, DOWN, FadeIn, FadeOut, Indicate,
            ManimColor, MathTex, OUT, Polygon, Rotate, UP, VGroup)

        self.set_camera_orientation(phi=58 * DEGREES, theta=-90 * DEGREES)

        headline = self.make_text("Curved walls show Cartesian stair-step errors")
        headline.to_edge(UP, buff=0.36)
        self.add_fixed_in_frame_mobjects(headline)
        headline.set_opacity(0.0)

        comp = curved_hole_geometry_comparison(res=10, hole_r=0.48)
        cube_s = 2.30
        centers = [(-4.25, 0.0, 0.05), (0.0, 0.0, 0.05), (4.25, 0.0, 0.05)]
        cubes = [
            _make_cube_wireframe(center=c, side=cube_s, color="#8FA4C2", stroke_width=1.1)
            for c in centers
        ]
        sc = 0.43 * cube_s
        z_bot = -0.22
        z_top = 0.22

        def extrude_poly_slab(verts, cx, cy, fill_col, stroke_col, opacity=0.86, with_base=True):
            p_top = [np.array([cx + x * sc, cy + y * sc, z_top]) for x, y in verts]
            top = Polygon(*p_top, fill_color=fill_col, fill_opacity=opacity, stroke_color=stroke_col, stroke_width=0.9)
            top.set_shade_in_3d(False)
            if not with_base:
                return top
            p_bot = [np.array([cx + x * sc, cy + y * sc, z_bot]) for x, y in verts]
            bot = Polygon(*p_bot, fill_color=fill_col, fill_opacity=opacity * 0.45, stroke_color=stroke_col, stroke_width=0.5, stroke_opacity=0.45)
            bot.set_shade_in_3d(False)
            return VGroup(bot, top)

        def outer_slab_walls(cx, cy, fill_col):
            walls = VGroup()
            corners_2d = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
            for k in range(4):
                x0, y0 = corners_2d[k]
                x1, y1 = corners_2d[(k + 1) % 4]
                w = Polygon(
                    np.array([cx + x0 * sc, cy + y0 * sc, z_bot]),
                    np.array([cx + x1 * sc, cy + y1 * sc, z_bot]),
                    np.array([cx + x1 * sc, cy + y1 * sc, z_top]),
                    np.array([cx + x0 * sc, cy + y0 * sc, z_top]),
                    fill_color=fill_col, fill_opacity=0.55,
                    stroke_color=ManimColor("#101722"), stroke_width=0.6)
                w.set_shade_in_3d(False)
                walls.add(w)
            return walls

        # Left cube: FDM Cartesian staircase slab + true circular rim
        fdm_grp = VGroup(outer_slab_walls(centers[0][0], centers[0][1], ManimColor("#8B6520")))
        cx0, cy0, cz0 = centers[0]
        for cell in comp["fdm"]["cells"]:
            col = ManimColor("#FC6255") if cell["is_boundary"] else ManimColor("#D49B38")
            fdm_grp.add(extrude_poly_slab(cell["verts"], cx0, cy0, col, ManimColor("#FFF3D1"), opacity=0.84 if cell["is_boundary"] else 0.64))
        ring0 = Circle(radius=0.48 * sc, color=self.ink(), stroke_width=2.8).move_to([cx0, cy0, z_top + 0.04])
        fdm_grp.add(ring0)

        # Middle cube: FVM cut-cell polygons slab + true circular rim
        fvm_grp = VGroup(outer_slab_walls(centers[1][0], centers[1][1], ManimColor("#24586B")))
        cx1, cy1, cz1 = centers[1]
        for poly in comp["fvm"]["polys"]:
            col = ManimColor("#58C4DD") if poly["is_cut"] else ManimColor("#2C6E85")
            fvm_grp.add(extrude_poly_slab(poly["verts"], cx1, cy1, col, ManimColor("#E0F7FA"), opacity=0.90 if poly["is_cut"] else 0.65))
        ring1 = Circle(radius=0.48 * sc, color=self.highlight(), stroke_width=2.6).move_to([cx1, cy1, z_top + 0.04])
        fvm_grp.add(ring1)

        # Right cube: FEM conforming radial triangles slab
        fem_grp = VGroup(outer_slab_walls(centers[2][0], centers[2][1], ManimColor("#9B3A33")))
        cx2, cy2, cz2 = centers[2]
        nodes = comp["fem"]["nodes"]
        for tri in comp["fem"]["tris"]:
            verts = [nodes[nid] for nid in tri]
            fem_grp.add(extrude_poly_slab(verts, cx2, cy2, ManimColor("#FC6255"), ManimColor("#FFE4E0"), opacity=0.76, with_base=False))
        ring2 = Circle(radius=0.48 * sc, color=self.highlight(), stroke_width=2.6).move_to([cx2, cy2, z_top + 0.04])
        fem_grp.add(ring2)

        # Initial subtle yaw so 3D depth of all 3 cubes pops cleanly while staying dead-level
        for cub, grp, c in zip(cubes, (fdm_grp, fvm_grp, fem_grp), centers):
            cub.rotate(18 * DEGREES, axis=OUT, about_point=np.array(c))
            grp.rotate(18 * DEGREES, axis=OUT, about_point=np.array(c))

        # Fixed HUD titles aligned along their exact top baseline so 'g' in Triangles stays level
        h_fdm = self.make_text("FDM Staircase", color=self.highlight()).scale(0.84).move_to([-4.25, 2.38, 0.0])
        h_fvm = self.make_text("FVM Cut-Cell", color=self.accent()).scale(0.84).move_to([0.0, 2.38, 0.0]).align_to(h_fdm, UP)
        h_fem = self.make_text("FEM Triangles", color=self.accent_alt()).scale(0.84).move_to([4.25, 2.38, 0.0]).align_to(h_fdm, UP)
        lbls = [h_fdm, h_fvm, h_fem]
        errs = [
            MathTex(rf"E_\Omega = {100.0 * comp['fdm']['rel_area_err']:.2f}\%\;\;(\mathcal{{O}}(h))", font_size=28, color=self.highlight()).move_to([-4.25, -2.18, 0.0]),
            MathTex(rf"E_\Omega = {100.0 * comp['fvm']['rel_area_err']:.2f}\%\;\;(\mathcal{{O}}(h^2))", font_size=28, color=self.accent()).move_to([0.0, -2.18, 0.0]),
            MathTex(rf"E_\Omega = {100.0 * comp['fem']['rel_area_err']:.2f}\%\;\;(\mathcal{{O}}(h^2))", font_size=28, color=self.accent_alt()).move_to([4.25, -2.18, 0.0]),
        ]
        eq_area = MathTex(r"E_\Omega = \frac{|\,|\Omega_h| - |\Omega|\,|}{|\Omega|}", font_size=36, color=self.ink()).to_edge(DOWN, buff=0.26)
        perim_note = MathTex(r"P_{\mathrm{stair}} \to 8R \neq 2\pi R", font_size=28, color=self.accent_alt()).move_to([-4.25, -2.68, 0.0])

        self.add_fixed_in_frame_mobjects(*lbls, *errs, eq_area, perim_note)
        for m in (*lbls, *errs, eq_area, perim_note):
            m.set_opacity(0.0)

        # Beat 0: Headline + three dead-level 1:1:1 wireframe cubes
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(cubes[0]), FadeIn(cubes[1]), FadeIn(cubes[2]), total_beats=13, frac=1.00)

        # Beat 1: Show E_Omega relative area error definition
        self.play_for_beat(1, eq_area.animate.set_opacity(1.0), total_beats=13, frac=1.00)

        # Beat 2: Left cube - FDM Cartesian staircase mesh
        self.play_for_beat(2, FadeIn(fdm_grp), lbls[0].animate.set_opacity(1.0), total_beats=13, frac=1.00)

        # Beat 3: Show computed FDM area error O(h)
        self.play_for_beat(3, errs[0].animate.set_opacity(1.0), total_beats=13, frac=1.00)

        # Beat 4: Staircase perimeter paradox (8R != 2 pi R)
        self.play_for_beat(4, perim_note.animate.set_opacity(1.0), total_beats=13, frac=1.00)

        # Beat 5: Middle cube - FVM cut-cell polygons
        self.play_for_beat(5, FadeIn(fvm_grp), lbls[1].animate.set_opacity(1.0), perim_note.animate.set_opacity(0.0), total_beats=13, frac=1.00)

        # Beat 6: Show computed FVM cut-cell area error O(h^2)
        self.play_for_beat(6, errs[1].animate.set_opacity(1.0), total_beats=13, frac=1.00)

        # Beat 7: Right cube - FEM body-fitted radial triangles
        self.play_for_beat(7, FadeIn(fem_grp), lbls[2].animate.set_opacity(1.0), total_beats=13, frac=1.00)

        # Beat 8: Show computed FEM triangle area error O(h^2)
        self.play_for_beat(8, errs[2].animate.set_opacity(1.0), total_beats=13, frac=1.00)

        # Beat 9: Synchronized 3D rotation of all three cubes together!
        self.play_for_beat(
            9,
            Rotate(VGroup(cubes[0], fdm_grp), angle=0.50, axis=OUT, about_point=np.array(centers[0])),
            Rotate(VGroup(cubes[1], fvm_grp), angle=0.50, axis=OUT, about_point=np.array(centers[1])),
            Rotate(VGroup(cubes[2], fem_grp), angle=0.50, axis=OUT, about_point=np.array(centers[2])),
            total_beats=13, frac=1.00)

        # Beat 10: Pulse all three error readouts to compare FDM >> FVM ~ FEM
        self.play_for_beat(10, Indicate(errs[0], color=self.highlight()), Indicate(errs[1], color=self.accent()), Indicate(errs[2], color=self.accent_alt()), total_beats=13, frac=1.00)

        # Beat 11: Gentle return rotation teasing material jump on flat bar
        self.play_for_beat(
            11,
            Rotate(VGroup(cubes[0], fdm_grp), angle=-0.25, axis=OUT, about_point=np.array(centers[0])),
            Rotate(VGroup(cubes[1], fvm_grp), angle=-0.25, axis=OUT, about_point=np.array(centers[1])),
            Rotate(VGroup(cubes[2], fem_grp), angle=-0.25, axis=OUT, about_point=np.array(centers[2])),
            total_beats=13, frac=1.00)

        # Beat 12: Clean handoff into Scene 08 (Material Jump k1 != k2)
        self.fade_out_at_end(
            FadeOut(cubes[0]), FadeOut(cubes[1]), FadeOut(cubes[2]),
            FadeOut(fdm_grp), FadeOut(fvm_grp), FadeOut(fem_grp),
            headline.animate.set_opacity(0.0), eq_area.animate.set_opacity(0.0),
            *[m.animate.set_opacity(0.0) for m in (*lbls, *errs)])


# ---------------------------------------------------------------------------
# Scene 08: Sharp Material Jump k_1 != k_2 & Harmonic Mean vs Integral (13 beats)
# ---------------------------------------------------------------------------

class MaterialJumpScene(SciVidScene):
    scene_id = "s08_material_jump_k1_k2"
    default_duration_s = 90.0

    def construct(self):
        from manim import (
            Create, DashedLine, DashedVMobject, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, Line, ManimColor, MathTex, Rectangle, RIGHT, UP, VGroup, Write)

        headline = self.make_text("Harmonic averages and integrals keep flux continuous")
        headline.to_edge(UP, buff=0.38)

        k1_v, k2_v = 1.0, 10.0
        n_m = 10
        r_fdm = solve_fdm_1d("jump", n_m, k1=k1_v, k2=k2_v, x_jump=0.5, form="naive")
        r_fvm = solve_fvm_1d("jump", n_m, k1=k1_v, k2=k2_v, x_jump=0.5)
        r_fem = solve_fem_1d("jump", n_m, order=1, k1=k1_v, k2=k2_v, x_jump=0.5)

        ax, _, fr = _make_bar_axes(self, center=(-2.40, 0.10, 0.0), x_len=6.5, y_len=3.6, y_range=(-0.08, 1.16, 0.5))
        # Subtle two-material shaded halves separated at x* = 0.5
        p00 = ax.c2p(0.0, -0.08)
        pm0 = ax.c2p(0.5, -0.08)
        p10 = ax.c2p(1.0, -0.08)
        pm1 = ax.c2p(0.5, 1.16)
        h_box = pm1[1] - pm0[1]
        left_bg = Rectangle(width=pm0[0] - p00[0], height=h_box, fill_color=ManimColor("#1E3A5F"), fill_opacity=0.22, stroke_width=0.0).move_to([0.5 * (p00[0] + pm0[0]), 0.5 * (pm0[1] + pm1[1]), 0.0])
        right_bg = Rectangle(width=p10[0] - pm0[0], height=h_box, fill_color=ManimColor("#3A2538"), fill_opacity=0.20, stroke_width=0.0).move_to([0.5 * (pm0[0] + p10[0]), 0.5 * (pm0[1] + pm1[1]), 0.0])
        seam = DashedLine(pm0, pm1, color=self.ink(), stroke_width=2.0, stroke_opacity=0.75)
        k1_tag = MathTex(r"k_1 = 1", font_size=30, color=self.accent()).move_to(ax.c2p(0.24, 1.04))
        k2_tag = MathTex(r"k_2 = 10", font_size=30, color=self.accent_alt()).move_to(ax.c2p(0.76, 0.22))
        xstar_lab = MathTex(r"x_* = 1/2", font_size=28, color=self.ink()).next_to(pm0, DOWN, buff=0.14)

        # Beat 0: Two-material composite bar with seam x* = 1/2
        self.play_for_beat(0, FadeIn(headline), FadeIn(left_bg), FadeIn(right_bg), FadeIn(fr), Create(seam), FadeIn(k1_tag), FadeIn(k2_tag), FadeIn(xstar_lab), total_beats=13, frac=1.00)

        # Beat 1: Exact piecewise linear profile with crisp slope kink at x* = 1/2!
        u_mid_ex = eval_exact_1d("jump", 0.5, k1=k1_v, k2=k2_v, x_jump=0.5)["u"]
        ex_l = Line(ax.c2p(0.0, 0.0), ax.c2p(0.5, u_mid_ex), color=self.ink(), stroke_width=3.6)
        ex_r = Line(ax.c2p(0.5, u_mid_ex), ax.c2p(1.0, 1.0), color=self.ink(), stroke_width=3.6)
        ex_kink = Dot(ax.c2p(0.5, u_mid_ex), radius=0.085, color=self.ink())
        self.play_for_beat(1, Create(ex_l), Create(ex_r), FadeIn(ex_kink), total_beats=13, frac=1.00)

        # Beat 2: Two jump interface conditions [[u]] = 0, [[k u']] = 0
        eq_jmp = MathTex(r"[\![u]\!] = 0, \quad [\![k\,u']\!] = 0", font_size=32, color=self.ink()).move_to([3.80, 1.58, 0.0])
        self.play_for_beat(2, Write(eq_jmp), total_beats=13, frac=1.00)

        # Beat 3: Slope ratio u'_+ / u'_- = k_1 / k_2
        eq_slp = MathTex(r"\frac{u'_+}{u'_-} = \frac{k_1}{k_2} = \frac{1}{10}", font_size=32, color=self.highlight()).move_to([3.80, 0.65, 0.0])
        self.play_for_beat(3, Write(eq_slp), Indicate(ex_kink, color=self.highlight()), total_beats=13, frac=1.00)

        # Beat 4: Naive pointwise FDM formula cancels k_i!
        naive_tag = MathTex(r"k_i(u_{i-1}-2u_i+u_{i+1}) = 0", font_size=26, color=self.highlight()).move_to([3.80, -0.35, 0.0])
        self.play_for_beat(4, Write(naive_tag), total_beats=13, frac=1.00)

        # Beat 5: Plot naive FDM straight line missing the kink badly!
        fdm_line = VGroup(*[
            Line(ax.c2p(r_fdm["xs"][k], r_fdm["u"][k]), ax.c2p(r_fdm["xs"][k + 1], r_fdm["u"][k + 1]), color=self.highlight(), stroke_width=3.6)
            for k in range(n_m)
        ])
        fdm_dots = VGroup(*[Dot(ax.c2p(x, u), radius=0.062, color=self.highlight()) for x, u in zip(r_fdm["xs"], r_fdm["u"])])
        leg_fdm = _legend_entry(self, "Naive FDM", self.highlight()).move_to([3.55, -1.18, 0.0])
        self.play_for_beat(5, Create(fdm_line), FadeIn(fdm_dots), FadeIn(leg_fdm), total_beats=13, frac=1.00)

        # Beat 6: Harmonic mean formula at bottom
        kh_val = harmonic_mean_k(k1_v, k2_v)
        eq_hl = MathTex(r"k^{\mathrm{harm}}", font_size=36, color=self.accent())
        eq_hm = MathTex(r"=", font_size=36, color=self.ink())
        eq_hr = MathTex(rf"\frac{{2 k_1 k_2}}{{k_1 + k_2}} \approx {kh_val:.2f}", font_size=36, color=self.accent())
        eq_harm = VGroup(eq_hl, eq_hm, eq_hr).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.30)
        self.play_for_beat(6, FadeOut(naive_tag), Write(eq_harm), total_beats=13, frac=1.00)

        # Beat 7: Insulator limit k1 -> 0 => k_harm -> 0
        ins_tag = MathTex(r"k_1 \to 0 \;\Rightarrow\; k^{\mathrm{harm}} \to 0", font_size=28, color=self.accent()).move_to([3.80, -0.25, 0.0])
        self.play_for_beat(7, Write(ins_tag), total_beats=13, frac=1.00)

        # Beat 8: Overlay real FVM harmonic cell bars hugging the exact kink!
        fvm_bars = VGroup()
        for i in range(n_m):
            p0 = ax.c2p(r_fvm["faces"][i], 0.0)
            p1 = ax.c2p(r_fvm["faces"][i + 1], r_fvm["u"][i])
            b = Rectangle(width=max(0.05, p1[0] - p0[0] - 0.03), height=max(0.03, p1[1] - p0[1]),
                          fill_color=self.accent(), fill_opacity=0.26, stroke_color=self.accent(), stroke_width=1.6)
            b.move_to([0.5 * (p0[0] + p1[0]), p0[1] + 0.5 * (p1[1] - p0[1]), 0.0])
            fvm_bars.add(b)
        leg_fvm = _legend_entry(self, "Harmonic FVM", self.accent()).next_to(leg_fdm, DOWN, buff=0.22, aligned_edge=LEFT)
        self.play_for_beat(8, FadeIn(fvm_bars), FadeIn(leg_fvm), total_beats=13, frac=1.00)

        # Beat 9: Overlay real interface-aligned FEM hitting the exact kink to machine precision!
        fem_segs = VGroup(*[
            Line(ax.c2p(r_fem["nodes"][k], r_fem["u"][k]), ax.c2p(r_fem["nodes"][k + 1], r_fem["u"][k + 1]), color=self.accent_alt(), stroke_width=4.2)
            for k in range(n_m)
        ])
        leg_fem = _legend_entry(self, "Aligned FEM", self.accent_alt()).next_to(leg_fvm, DOWN, buff=0.22, aligned_edge=LEFT)
        self.play_for_beat(9, Create(fem_segs), FadeIn(leg_fem), total_beats=13, frac=1.00)

        # Beat 10: Show split piecewise energy integral on right panel
        eq_split = MathTex(r"\int_0^{1/2} k_1 u'v'\,dx + \int_{1/2}^1 k_2 u'v'\,dx", font_size=24, color=self.accent_alt()).move_to([3.80, -0.25, 0.0])
        self.play_for_beat(10, FadeOut(ins_tag), total_beats=13, frac=0.35)
        self.play_for_beat(10, Write(eq_split), total_beats=13, frac=1.00)

        # Beat 11: Pulse both FVM bars and FEM curve winning the jump test
        self.play_for_beat(11, Indicate(fvm_bars, color=self.accent()), Indicate(fem_segs, color=self.accent_alt()), total_beats=13, frac=1.00)

        # Beat 12: Clean handoff into Scene 09 (Nonlinear Shocks & Conservation)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(left_bg), FadeOut(right_bg), FadeOut(fr),
            FadeOut(seam), FadeOut(k1_tag), FadeOut(k2_tag), FadeOut(xstar_lab),
            FadeOut(ex_l), FadeOut(ex_r), FadeOut(ex_kink),
            FadeOut(fdm_line), FadeOut(fdm_dots), FadeOut(fvm_bars), FadeOut(fem_segs),
            FadeOut(leg_fdm), FadeOut(leg_fvm), FadeOut(leg_fem),
            FadeOut(eq_jmp), FadeOut(eq_slp), FadeOut(eq_split), FadeOut(eq_harm))
