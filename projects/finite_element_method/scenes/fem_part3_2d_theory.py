"""Part III Manim scenes (s11 through s15): 3D Linear Triangles, Curved Q8, 3D Heat & Elasticity, Cea & h/p, Recap."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from fem_solvers import (
    _cool_hex,
    _frame_axes,
    _heat_hex,
    _legend_entry,
    _make_bar_axes,
    _make_cube_wireframe,
    compute_hp_convergence,
    curved_arc_q8_nodes,
    q8_shape_and_jac,
    solve_2d_elastic_beam,
    solve_2d_heat_lshape,
    solve_cea_variable_k,
)


# ---------------------------------------------------------------------------
# Scene 11: 3D Linear Triangle Pyramidal Tent N_a(x, y) & Sliver Warning (12 beats)
# ---------------------------------------------------------------------------

class LinearTrianglesScene(SciVid3DScene):
    scene_id = "s11_linear_triangles"
    default_duration_s = 84.0

    def construct(self):
        from manim import (
            Arrow, Create, DEGREES, Dot, DOWN, FadeIn, FadeOut, Indicate,
            LEFT, Line, ManimColor, MathTex, Polygon, RIGHT, Transform, UP, VGroup, Write)

        self.set_camera_orientation(phi=62 * DEGREES, theta=-54 * DEGREES)

        headline = self.make_text("Area ratios build three-dimensional triangle tents")
        headline.to_edge(UP, buff=0.38)
        self.add_fixed_in_frame_mobjects(headline)
        headline.set_opacity(0.0)

        # Exact 1:1:1 wireframe cube shifted slightly left in world coordinates
        cx, cy, cz = -1.35, -0.15, 0.0
        side = 3.10
        z_floor = cz - 0.5 * side + 0.15
        z_top = cz + 0.35 * side
        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.2)

        # 6-triangle patch around center vertex a on the floor of the 1:1:1 box
        r_ring = 1.28
        ring_angles = [0.15, 1.15, 2.25, 3.25, 4.30, 5.30]
        ring_pts = [np.array([cx + r_ring * math.cos(th), cy + r_ring * math.sin(th), z_floor]) for th in ring_angles]
        center_flat = np.array([cx, cy, z_floor])
        center_peak = np.array([cx, cy, z_top])

        def make_tent(apex, highlight_idx=0):
            grp = VGroup()
            for k in range(6):
                p1 = ring_pts[k]
                p2 = ring_pts[(k + 1) % 6]
                is_hi = (k == highlight_idx)
                col = ManimColor("#F7C948") if is_hi else ManimColor("#43A6C6")
                poly = Polygon(
                    apex, p1, p2,
                    fill_color=col, fill_opacity=0.82 if is_hi else 0.58,
                    stroke_color=ManimColor("#ECF2F8"), stroke_width=1.8 if is_hi else 1.2)
                poly.set_shade_in_3d(False)
                grp.add(poly)
            return grp

        mesh_flat = make_tent(center_flat, highlight_idx=0)
        mesh_tent = make_tent(center_peak, highlight_idx=0)

        # Beat 0: 1:1:1 cube + flat 2D triangle patch on floor
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(cube), FadeIn(mesh_flat), frac=1.00)

        # Beat 1: Lift vertex a up to height 1 -> crisp 3D pyramid tent!
        self.play_for_beat(1, Transform(mesh_flat, mesh_tent), frac=1.00)

        # Beat 2: Label vertex a = 1 and opposite edge bc = 0 on fixed right HUD
        eq_tent = MathTex(r"N_a(x, y) = \frac{A_a(x, y)}{A}", font_size=40, color=self.highlight()).move_to([3.55, 1.35, 0.0])
        self.add_fixed_in_frame_mobjects(eq_tent)
        eq_tent.set_opacity(0.0)
        self.play_for_beat(2, eq_tent.animate.set_opacity(1.0), frac=1.00)

        # Beat 3 & 4: Draw clean 2D sub-triangle area diagram on right panel showing A_a opposite corner a!
        pa = np.array([2.55, -0.75, 0.0])
        pb = np.array([5.15, -0.95, 0.0])
        pc = np.array([3.65, 0.45, 0.0])
        pxy = np.array([3.68, -0.40, 0.0])
        tri_sub_a = Polygon(pxy, pb, pc, fill_color=self.highlight(), fill_opacity=0.42, stroke_color=self.ink(), stroke_width=1.8)
        tri_sub_b = Polygon(pxy, pc, pa, fill_color=self.accent(), fill_opacity=0.22, stroke_color=self.ink(), stroke_width=1.4)
        tri_sub_c = Polygon(pxy, pa, pb, fill_color=self.accent(), fill_opacity=0.22, stroke_color=self.ink(), stroke_width=1.4)
        la = self.make_math("a", color=self.highlight()).next_to(pa, LEFT, buff=0.10)
        lb = self.make_math("b", color=self.ink()).next_to(pb, RIGHT, buff=0.10)
        lc = self.make_math("c", color=self.ink()).next_to(pc, UP, buff=0.08)
        laa = MathTex("A_a", font_size=30, color=ManimColor("#0F131B")).move_to((pxy + pb + pc) / 3.0)
        sub_grp = VGroup(tri_sub_b, tri_sub_c, tri_sub_a, la, lb, lc, laa)
        self.add_fixed_in_frame_mobjects(sub_grp)
        sub_grp.set_opacity(0.0)
        self.play_for_beat(3, sub_grp.animate.set_opacity(1.0), frac=1.00)
        self.play_for_beat(4, Indicate(tri_sub_a, color=self.highlight()), frac=1.00)

        # Beat 5: Check corners (a -> 1, edge bc -> 0)
        self.play_for_beat(5, Indicate(la, color=self.highlight()), Indicate(lb, color=self.accent()), Indicate(lc, color=self.accent()), frac=1.00)

        # Beat 6 & 7: Constant gradient formula nabla N_a = (1/2A)[y_b - y_c, x_c - x_b]^T
        eq_grad = MathTex(
            r"\nabla N_a = \frac{1}{2A}\begin{bmatrix} y_b - y_c \\ x_c - x_b \end{bmatrix}",
            font_size=38, color=self.accent()).to_edge(DOWN, buff=0.30)
        self.add_fixed_in_frame_mobjects(eq_grad)
        eq_grad.set_opacity(0.0)
        self.play_for_beat(6, eq_grad.animate.set_opacity(1.0), frac=1.00)
        self.play_for_beat(7, Indicate(eq_grad, color=self.accent()), frac=1.00)

        # Beat 8: Local 3x3 element stiffness K^e_ab = k_e A (grad N_a . grad N_b)
        eq_ke2d = MathTex(
            r"K^e_{ab} = k_e A\, (\nabla N_a \cdot \nabla N_b)",
            font_size=34, color=self.ink()).move_to([3.75, -1.65, 0.0])
        self.add_fixed_in_frame_mobjects(eq_ke2d)
        eq_ke2d.set_opacity(0.0)
        self.play_for_beat(8, eq_ke2d.animate.set_opacity(1.0), frac=1.00)

        # Beat 9 & 10: Sliver triangle warning! Flatten triangle -> A -> 0, grad blows up!
        sliver = Polygon(
            [2.45, -0.55, 0.0], [5.25, -0.55, 0.0], [3.85, -0.32, 0.0],
            fill_color=self.accent_alt(), fill_opacity=0.65, stroke_color=self.accent_alt(), stroke_width=2.6)
        sliv_txt = MathTex(r"A \to 0 \;\Rightarrow\; \|\nabla N_a\| \to \infty", font_size=30, color=self.accent_alt()).move_to([3.85, 0.20, 0.0])
        self.add_fixed_in_frame_mobjects(sliver, sliv_txt)
        sliver.set_opacity(0.0)
        sliv_txt.set_opacity(0.0)
        self.play_for_beat(9, sub_grp.animate.set_opacity(0.0), sliver.animate.set_opacity(1.0), frac=1.00)
        self.play_for_beat(10, sliv_txt.animate.set_opacity(1.0), Indicate(sliver, color=self.accent_alt()), frac=1.00)

        # Beat 11: Clean handoff into Curved Isoparametric Maps (s12)
        self.fade_out_at_end(
            FadeOut(cube), FadeOut(mesh_flat),
            headline.animate.set_opacity(0.0), eq_tent.animate.set_opacity(0.0),
            eq_grad.animate.set_opacity(0.0), eq_ke2d.animate.set_opacity(0.0),
            sliver.animate.set_opacity(0.0), sliv_txt.animate.set_opacity(0.0))


# ---------------------------------------------------------------------------
# Scene 12: Quadratic & Curved Q8 Isoparametric Maps + det(J) > 0 Guard (12 beats)
# ---------------------------------------------------------------------------

class CurvedElementsScene(SciVidScene):
    scene_id = "s12_curved_elements"
    default_duration_s = 78.0

    def construct(self):
        from manim import (
            Arrow, Create, Dot, DOWN, FadeIn, FadeOut, Indicate, LEFT, Line,
            ManimColor, MathTex, Polygon, RIGHT, Square, Transform, UP, VGroup, Write)

        headline = self.make_text("Curved maps bend squares onto arcs safely")
        headline.to_edge(UP, buff=0.38)

        # Left: Clean parent square [-1, 1]^2 with 8 Q8 nodes
        sq_center = np.array([-3.45, 0.15, 0.0])
        sq_half = 1.45
        p_sq = Square(side_length=2.0 * sq_half, color=self.accent(), stroke_width=2.8).move_to(sq_center)
        p_grid = VGroup()
        for t in (-0.5, 0.0, 0.5):
            p_grid.add(Line(sq_center + [t * sq_half, -sq_half, 0.0], sq_center + [t * sq_half, sq_half, 0.0], color=self.accent(), stroke_width=1.0, stroke_opacity=0.45))
            p_grid.add(Line(sq_center + [-sq_half, t * sq_half, 0.0], sq_center + [sq_half, t * sq_half, 0.0], color=self.accent(), stroke_width=1.0, stroke_opacity=0.45))
        q8_ref = [(-1, -1), (1, -1), (1, 1), (-1, 1), (0, -1), (1, 0), (0, 1), (-1, 0)]
        p_dots = VGroup(*[
            Dot(sq_center + [r * sq_half, s * sq_half, 0.0], radius=0.088, color=self.highlight() if k < 4 else ManimColor("#4ADE80"))
            for k, (r, s) in enumerate(q8_ref)
        ])
        xi_l = MathTex(r"\xi \in [-1, 1]", font_size=30, color=self.accent()).next_to(p_sq, DOWN, buff=0.16)
        eta_l = MathTex(r"\eta", font_size=30, color=self.accent()).next_to(p_sq, LEFT, buff=0.16)

        # Helper to render real Q8 curved element colored by exact det(J) from fem_solvers.py!
        def make_q8_mesh(mid_shift=0.0):
            ctrl = curved_arc_q8_nodes(mid_shift=mid_shift)
            offset = np.array([1.75, -1.55, 0.0])
            scale = 2.40
            n_sub = 8
            rs = np.linspace(-1.0, 1.0, n_sub + 1)
            cells = VGroup()
            min_det = 1e9
            for i in range(n_sub):
                for j in range(n_sub):
                    corners = []
                    for dr, ds in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        xy, _ = q8_shape_and_jac(rs[i + dr], rs[j + ds], ctrl)
                        corners.append(offset + np.array([xy[0] * scale, xy[1] * scale, 0.0]))
                    _, dj = q8_shape_and_jac(0.5 * (rs[i] + rs[i + 1]), 0.5 * (rs[j] + rs[j + 1]), ctrl)
                    min_det = min(min_det, dj)
                    if dj <= 0.0:
                        col = ManimColor("#FC6255")
                        op = 0.85
                    else:
                        t_c = min(1.0, max(0.0, dj / 0.45))
                        col = ManimColor(_cool_hex(t_c))
                        op = 0.72
                    cells.add(Polygon(*corners, fill_color=col, fill_opacity=op, stroke_color=ManimColor("#ECF2F8"), stroke_width=0.9, stroke_opacity=0.6))
            ndots = VGroup(*[
                Dot(offset + np.array([pt[0] * scale, pt[1] * scale, 0.0]), radius=0.088,
                    color=self.accent_alt() if (k == 7 and mid_shift > 0.25) else (self.highlight() if k < 4 else ManimColor("#4ADE80")))
                for k, pt in enumerate(ctrl)
            ])
            return VGroup(cells, ndots), min_det

        q8_good, det_good = make_q8_mesh(mid_shift=0.0)
        q8_fold, det_fold = make_q8_mesh(mid_shift=0.39)
        map_arrow = Arrow([-1.55, 0.15, 0.0], [0.55, 0.15, 0.0], color=self.highlight(), stroke_width=4.0)
        map_lbl = MathTex(r"\mathbf{x}(\xi, \eta)", font_size=34, color=self.highlight()).next_to(map_arrow, UP, buff=0.12)

        # Beat 0 & 1: Parent square [-1, 1]^2 with xi, eta axes
        self.play_for_beat(0, FadeIn(headline), Create(p_sq), FadeIn(p_grid), frac=1.00)
        self.play_for_beat(1, FadeIn(xi_l), FadeIn(eta_l), frac=1.00)

        # Beat 2: Place 4 corner + 4 mid-side Q8 nodes (n_en = 8)
        q8_tag = MathTex(r"Q_8:\; n_{\text{en}} = 8", font_size=32, color=ManimColor("#4ADE80")).next_to(p_sq, UP, buff=0.14)
        self.play_for_beat(2, FadeIn(p_dots), FadeIn(q8_tag), frac=1.00)

        # Beat 3 & 4: Isoparametric formula at bottom
        eq_iso = MathTex(
            r"\mathbf{x}(\xi, \eta) = \sum_{a=1}^{n_{\text{en}}} N_a(\xi, \eta)\, \mathbf{x}_a",
            font_size=38, color=self.ink()).to_edge(DOWN, buff=0.32)
        self.play_for_beat(3, Write(eq_iso), frac=1.00)
        self.play_for_beat(4, Create(map_arrow), FadeIn(map_lbl), frac=1.00)

        # Beat 5: Reveal smooth curved circular-arc Q8 element!
        self.play_for_beat(5, FadeIn(q8_good), frac=1.00)

        # Beat 6 & 7: 2x2 Jacobian J and det(J) area scaling
        det_ok = MathTex(rf"\det \mathbf{{J}} > 0\;\;(\min = +{det_good:.2f})", font_size=32, color=ManimColor("#4ADE80")).move_to([3.30, 2.28, 0.0])
        self.play_for_beat(6, Write(det_ok), frac=1.00)
        self.play_for_beat(7, Indicate(det_ok, color=ManimColor("#4ADE80")), frac=1.00)

        # Beat 8: Emphasize positivity guard at every Gauss point
        self.play_for_beat(8, Indicate(q8_good[0], color=self.accent(), scale_factor=1.03), frac=1.00)

        # Beat 9 & 10: Slide mid-side node past quarter-point -> element folds red with det(J) <= 0!
        det_bad = MathTex(rf"\det \mathbf{{J}} \le 0\;\;(\min = {det_fold:.2f},\;\text{{FOLD!}})", font_size=32, color=self.accent_alt()).move_to([3.30, 2.28, 0.0])
        self.play_for_beat(9, Transform(q8_good, q8_fold), frac=1.00)
        self.play_for_beat(10, Transform(det_ok, det_bad), Indicate(q8_good[1][7], color=self.accent_alt(), scale_factor=1.6), frac=1.00)

        # Beat 11: Restore clean valid element & hand off to live 2D/3D Heat & Elasticity (s13)
        q8_back, _ = make_q8_mesh(mid_shift=0.0)
        self.fade_out_at_end(
            Transform(q8_good, q8_back),
            FadeOut(headline), FadeOut(p_sq), FadeOut(p_grid), FadeOut(p_dots),
            FadeOut(xi_l), FadeOut(eta_l), FadeOut(q8_tag), FadeOut(map_arrow), FadeOut(map_lbl),
            FadeOut(eq_iso), FadeOut(det_ok), FadeOut(q8_good))


# ---------------------------------------------------------------------------
# Scene 13: 3D Solved L-Shape Heat Dome & 3D Deforming Elastic Cantilever Beam (12 beats)
# ---------------------------------------------------------------------------

class HeatAndElasticityScene(SciVid3DScene):
    scene_id = "s13_2d_heat_elasticity"
    default_duration_s = 86.0

    def construct(self):
        from manim import (
            Arrow, Create, DEGREES, DOWN, FadeIn, FadeOut, Indicate,
            LEFT, Line3D, ManimColor, MathTex, OUT, Polygon, RIGHT, Rotate, Transform, UP, VGroup, Write)

        self.set_camera_orientation(phi=62 * DEGREES, theta=-90 * DEGREES)

        headline = self.make_text("One assembly engine solves heat and elasticity")
        headline.to_edge(UP, buff=0.36)
        self.add_fixed_in_frame_mobjects(headline)
        headline.set_opacity(0.0)

        # ---- LEFT: Genuine 2D P1 L-Shape Heat Dome in a 1:1:1 3D Cube ----
        l_cx, l_cy, l_cz = -3.25, 0.0, 0.05
        cube_s = 2.35
        cube_l = _make_cube_wireframe(center=(l_cx, l_cy, l_cz), side=cube_s, color="#8FA4C2", stroke_width=1.2)
        h_nodes, h_tris, h_T = solve_2d_heat_lshape(m=8, source_f=24.0)
        t_max = max(1e-6, float(np.max(h_T)))

        def build_heat_surface(z_mult=1.0):
            grp = VGroup()
            z0 = l_cz - 0.5 * cube_s + 0.10
            h_scale = 0.78 * cube_s
            for tri in h_tris:
                verts = []
                avg_v = 0.0
                for nid in tri:
                    x, y = h_nodes[nid]
                    vn = float(h_T[nid]) / t_max
                    avg_v += vn / 3.0
                    px = l_cx + (x - 0.5) * (cube_s * 0.86)
                    py = l_cy + (y - 0.5) * (cube_s * 0.86)
                    pz = z0 + z_mult * vn * h_scale
                    verts.append(np.array([px, py, pz]))
                poly = Polygon(
                    verts[0], verts[1], verts[2],
                    fill_color=ManimColor(_heat_hex(avg_v)), fill_opacity=0.92,
                    stroke_color=ManimColor("#101722"), stroke_width=0.65, stroke_opacity=0.45)
                poly.set_shade_in_3d(False)
                grp.add(poly)
            grp.rotate(26 * DEGREES, axis=OUT, about_point=np.array([l_cx, l_cy, l_cz]))
            return grp

        cube_l.rotate(26 * DEGREES, axis=OUT, about_point=np.array([l_cx, l_cy, l_cz]))
        heat_flat = build_heat_surface(z_mult=0.0)
        heat_dome = build_heat_surface(z_mult=1.0)

        # ---- RIGHT: Genuine 2D Plane-Stress CST Elastic Cantilever Beam in 3D Cube ----
        r_cx, r_cy, r_cz = 3.25, 0.0, 0.05
        cube_r = _make_cube_wireframe(center=(r_cx, r_cy, r_cz), side=cube_s, color="#8FA4C2", stroke_width=1.2)
        cube_r.rotate(-22 * DEGREES, axis=OUT, about_point=np.array([r_cx, r_cy, r_cz]))
        b_nodes, b_tris, b_U, b_vm = solve_2d_elastic_beam(nx=8, ny=4, L=2.0, H=0.52, E=1000.0, nu=0.30, load_scale=1.0)
        vm_max = max(1e-6, float(np.max(b_vm)))

        def build_beam_3d(def_scale=0.0):
            grp = VGroup()
            sx = 0.96
            sz = 1.18
            u_vis = 2.25 * float(def_scale)
            x_off = r_cx - 0.96
            z_off = r_cz - 0.02
            y_front = r_cy - 0.28
            y_back = r_cy + 0.28
            for y_plane, is_front in ((y_back, False), (y_front, True)):
                for tidx, tri in enumerate(b_tris):
                    verts = []
                    for nid in tri:
                        x0, y0 = b_nodes[nid]
                        ux, uy = b_U[2 * nid], b_U[2 * nid + 1]
                        px = x_off + (x0 + u_vis * ux) * sx
                        pz = z_off + (y0 + u_vis * uy) * sz
                        verts.append(np.array([px, y_plane, pz]))
                    v_norm = (float(b_vm[tidx]) / vm_max) if def_scale > 0.05 else 0.10
                    poly = Polygon(
                        verts[0], verts[1], verts[2],
                        fill_color=ManimColor(_heat_hex(v_norm)),
                        fill_opacity=0.93 if is_front else 0.72,
                        stroke_color=ManimColor("#ECF2F8") if is_front else ManimColor("#101722"),
                        stroke_width=0.75 if is_front else 0.4,
                        stroke_opacity=0.50 if is_front else 0.30)
                    poly.set_shade_in_3d(False)
                    grp.add(poly)
            stride = 9
            for row_j in (0, 4):
                for i in range(8):
                    n0 = row_j * stride + i
                    n1 = n0 + 1
                    pts = []
                    for nid, yp in ((n0, y_front), (n1, y_front), (n1, y_back), (n0, y_back)):
                        x0, y0 = b_nodes[nid]
                        ux, uy = b_U[2 * nid], b_U[2 * nid + 1]
                        pts.append(np.array([x_off + (x0 + u_vis * ux) * sx, yp, z_off + (y0 + u_vis * uy) * sz]))
                    s_est = max(0.10, (1.0 - i / 8.0) * (0.95 if def_scale > 0.05 else 0.12))
                    strip = Polygon(
                        *pts, fill_color=ManimColor(_heat_hex(s_est)), fill_opacity=0.88,
                        stroke_color=ManimColor("#101722"), stroke_width=0.5)
                    strip.set_shade_in_3d(False)
                    grp.add(strip)
            grp.rotate(-22 * DEGREES, axis=OUT, about_point=np.array([r_cx, r_cy, r_cz]))
            return grp

        beam_undef = build_beam_3d(def_scale=0.0)
        beam_bent = build_beam_3d(def_scale=1.0)

        lbl_heat = self.make_text("2D Heat (1 DOF/node)", color=self.accent()).scale(0.92).move_to([-3.35, 2.38, 0.0])
        lbl_beam = self.make_text("2D Elasticity (2 DOFs/node)", color=self.highlight()).scale(0.92).move_to([3.35, 2.38, 0.0])
        eq_heat = MathTex(r"\int_\Omega k\,\nabla u \cdot \nabla v\, d\Omega = \int_\Omega f\, v\, d\Omega", font_size=34, color=self.accent()).to_edge(DOWN, buff=0.28)
        eq_elas = MathTex(
            r"\int_\Omega \boldsymbol{\varepsilon}(\mathbf{v}) : \mathbf{C} : \boldsymbol{\varepsilon}(\mathbf{u})\, d\Omega = \int_{\Gamma_t} \mathbf{t} \cdot \mathbf{v}\, d\Gamma",
            font_size=32, color=self.highlight()).to_edge(DOWN, buff=0.28)
        eq_ke_el = MathTex(r"\mathbf{K}^e = t A\, \mathbf{B}^T \mathbf{C} \mathbf{B}", font_size=34, color=self.accent_alt()).move_to([3.35, -2.28, 0.0])

        self.add_fixed_in_frame_mobjects(lbl_heat, lbl_beam, eq_heat, eq_elas, eq_ke_el)
        for m in (lbl_heat, lbl_beam, eq_heat, eq_elas, eq_ke_el):
            m.set_opacity(0.0)

        # Beat 0: Headline + both 1:1:1 wireframe cubes
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(cube_l), FadeIn(cube_r), frac=1.00)

        # Beat 1: Left triangle mesh for 2D heat
        self.play_for_beat(1, FadeIn(heat_flat), lbl_heat.animate.set_opacity(1.0), frac=1.00)

        # Beat 2: Rise into smooth 3D glowing temperature dome + scalar heat weak form
        self.play_for_beat(2, Transform(heat_flat, heat_dome), eq_heat.animate.set_opacity(1.0), frac=1.00)

        # Beat 3 & 4: Right undeformed 3D elastic cantilever beam + tip traction + elasticity weak form
        tip_arr = Arrow([r_cx + 0.96, r_cy - 0.28, r_cz + 1.02], [r_cx + 0.96, r_cy - 0.28, r_cz + 0.56], buff=0.0, color=self.accent_alt(), stroke_width=4.6)
        tip_arr.rotate(-22 * DEGREES, axis=OUT, about_point=np.array([r_cx, r_cy, r_cz]))
        self.play_for_beat(3, FadeIn(beam_undef), lbl_beam.animate.set_opacity(1.0), frac=1.00)
        self.play_for_beat(4, Create(tip_arr), eq_heat.animate.set_opacity(0.0), eq_elas.animate.set_opacity(1.0), frac=1.00)

        # Beat 5, 6 & 7: 2 DOFs/node, strain epsilon & C(E, nu), and K^e = t A B^T C B
        self.play_for_beat(5, Indicate(lbl_beam, color=self.highlight()), frac=1.00)
        self.play_for_beat(6, Indicate(eq_elas, color=self.highlight()), frac=1.00)
        self.play_for_beat(7, eq_ke_el.animate.set_opacity(1.0), frac=1.00)

        # Beat 8: LIVE 3D ELASTIC BENDING! Beam bends down smoothly + von Mises stress glows at clamped root!
        self.play_for_beat(8, Transform(beam_undef, beam_bent), tip_arr.animate.shift([0.0, 0.0, -0.45]), frac=1.00)

        # Beat 9 & 10: Gentle 3D rotation of both 1:1:1 cubes showcasing the heat dome & bent cantilever!
        self.play_for_beat(
            9,
            Rotate(VGroup(cube_l, heat_flat), angle=0.35, axis=OUT, about_point=np.array([l_cx, l_cy, l_cz])),
            Rotate(VGroup(cube_r, beam_undef, tip_arr), angle=0.35, axis=OUT, about_point=np.array([r_cx, r_cy, r_cz])),
            Indicate(eq_ke_el, color=self.accent_alt()),
            frac=1.00)
        self.play_for_beat(10, Indicate(eq_elas, color=self.highlight()), frac=1.00)

        # Beat 11: Clean handoff into Cea's Lemma & h/p Convergence (s14)
        self.fade_out_at_end(
            FadeOut(cube_l), FadeOut(cube_r), FadeOut(heat_flat), FadeOut(beam_undef), FadeOut(tip_arr),
            headline.animate.set_opacity(0.0), lbl_heat.animate.set_opacity(0.0),
            lbl_beam.animate.set_opacity(0.0), eq_elas.animate.set_opacity(0.0), eq_ke_el.animate.set_opacity(0.0))


# ---------------------------------------------------------------------------
# Scene 14: Cea's Lemma (Energy Optimality) & h vs. p Convergence (15 beats)
# ---------------------------------------------------------------------------

class CeaAndConvergenceScene(SciVidScene):
    scene_id = "s14_cea_and_hp_convergence"
    default_duration_s = 90.0

    def construct(self):
        from manim import (
            Axes, Create, DashedVMobject, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, Line, ManimColor, MathTex, Rectangle, RIGHT,
            Transform, UP, VGroup, Write)

        headline = self.make_text("Energy optimality sets exact convergence rates")
        headline.to_edge(UP, buff=0.38)

        # ---- PART A (Beats 0..6): Real varying-k(x) Cea's Lemma comparison ----
        cea = solve_cea_variable_k(n_elem=4, beta=6.0, perturb=0.18)
        xs = cea["xs"]
        ax1, _, fr1 = _make_bar_axes(self, center=(-2.45, 0.05, 0.0), x_len=6.4, y_len=3.6, y_range=(-0.15, 1.45, 0.5))
        c_ex = DashedVMobject(ax1.plot(cea["u_ex_fn"], x_range=[0.0, 1.0], color=self.ink(), stroke_width=2.6), num_dashes=32)
        c_fem = VGroup(*[Line(ax1.c2p(xs[k], cea["u_fem"][k]), ax1.c2p(xs[k + 1], cea["u_fem"][k + 1]), color=self.accent(), stroke_width=4.6) for k in range(len(xs) - 1)])
        c_int = VGroup(*[Line(ax1.c2p(xs[k], cea["u_interp"][k]), ax1.c2p(xs[k + 1], cea["u_interp"][k + 1]), color=self.highlight(), stroke_width=3.2) for k in range(len(xs) - 1)])
        c_prt = VGroup(*[Line(ax1.c2p(xs[k], cea["u_pert"][k]), ax1.c2p(xs[k + 1], cea["u_pert"][k + 1]), color=self.accent_alt(), stroke_width=3.0) for k in range(len(xs) - 1)])
        int_dots = VGroup(*[Dot(ax1.c2p(xs[k], cea["u_interp"][k]), radius=0.075, color=self.highlight()) for k in range(len(xs))])

        # Right: Energy error bar chart showing ||u - u_h||_E < ||u - I_h u||_E < ||u - v_h||_E
        bar_vals = [cea["err_fem"], cea["err_interp"], cea["err_pert"]]
        bar_cols = [self.accent(), self.highlight(), self.accent_alt()]
        bar_lbls = [r"u_h", r"I_h u", r"v_h"]
        b_max = max(bar_vals) * 1.15
        bar_base_y = -1.35
        bar_h_max = 2.75
        bar_xs = [2.35, 3.80, 5.25]
        bars_grp = VGroup()
        bar_title = self.make_text("Energy error", color=self.ink()).move_to([3.80, 1.90, 0.0])
        for bx, bv, bc, bl in zip(bar_xs, bar_vals, bar_cols, bar_lbls):
            bh = (bv / b_max) * bar_h_max
            rect = Rectangle(width=0.92, height=bh, fill_color=bc, fill_opacity=0.82, stroke_color=self.ink(), stroke_width=1.4)
            rect.move_to([bx, bar_base_y + 0.5 * bh, 0.0])
            num = MathTex(f"{bv:.2f}", font_size=28, color=bc).next_to(rect, UP, buff=0.10)
            lab = MathTex(bl, font_size=32, color=bc).next_to(rect, DOWN, buff=0.14)
            bars_grp.add(rect, num, lab)

        eq_cea = MathTex(r"\|u - u_h\|_E = \min_{v_h \in V_h} \|u - v_h\|_E \le \|u - I_h u\|_E", font_size=36, color=self.ink()).to_edge(DOWN, buff=0.32)

        # Beat 0 & 1: Headline + Cea equation + exact u & FEM u_h
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr1), Create(c_ex), Create(c_fem), frac=1.00)
        self.play_for_beat(1, Write(eq_cea), frac=1.00)

        # Beat 2 & 3: Competing perturbed curve v_h + Pythagoras energy bars
        self.play_for_beat(2, Create(c_prt), frac=1.00)
        self.play_for_beat(3, FadeIn(bar_title), FadeIn(bars_grp[0:3]), FadeIn(bars_grp[6:9]), frac=1.00)

        # Beat 4: FEM u_h achieves minimum energy error!
        self.play_for_beat(4, Indicate(bars_grp[0], color=self.accent()), frac=1.00)

        # Beat 5 & 6: Nodal interpolant I_h u connects exact dots yet has higher energy error when k(x) varies!
        self.play_for_beat(5, Create(c_int), FadeIn(int_dots), FadeIn(bars_grp[3:6]), frac=1.00)
        self.play_for_beat(6, Indicate(c_fem, color=self.accent()), Indicate(bars_grp[3], color=self.highlight()), frac=1.00)

        # ---- PART B (Beats 7..14): Real Log-Log h vs p & L-Corner (s = 2/3) Convergence ----
        hp = compute_hp_convergence()
        lx = np.log10(hp["hs"])  # [-0.60, -0.90, -1.20, -1.51]
        ax2 = Axes(
            x_range=[-1.65, -0.45, 0.4], y_range=[-4.4, 0.4, 1.5],
            x_length=6.6, y_length=3.7,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([-2.15, 0.05, 0.0])
        fr2 = _frame_axes(self, ax2, (-1.65, -0.45), (-4.4, 0.4), 2.1)
        x_lab = MathTex(r"\log h", font_size=34, color=self.ink()).next_to(fr2, DOWN, buff=0.14)
        y_lab = self.make_text("Error (log)", color=self.ink()).next_to(fr2, UP, buff=0.12)

        l_p1h1 = ax2.plot_line_graph(lx, np.log10(hp["p1_h1"]), add_vertex_dots=True, line_color=self.highlight(), stroke_width=4.0)
        l_p1l2 = ax2.plot_line_graph(lx, np.log10(hp["p1_l2"]), add_vertex_dots=True, line_color=self.accent(), stroke_width=4.0)
        l_p2h1 = ax2.plot_line_graph(lx, np.log10(hp["p2_h1"]), add_vertex_dots=True, line_color=ManimColor("#4ADE80"), stroke_width=4.0)
        l_sing = ax2.plot_line_graph(lx, np.log10(hp["sing_h1"]), add_vertex_dots=True, line_color=self.accent_alt(), stroke_width=4.0)

        # Clean right-side legend column using genuine LaTeX MathTex (ZERO escaped carets!)
        def _math_legend(tex, col):
            sw = Line([0.0, 0.0, 0.0], [0.50, 0.0, 0.0], color=col, stroke_width=4.8)
            mt = MathTex(tex, font_size=32, color=col)
            return VGroup(sw, mt).arrange(RIGHT, buff=0.20)

        leg_col = VGroup(
            _math_legend(r"\text{Corner } s = 2/3", self.accent_alt()),
            _math_legend(r"P_1\; H^1:\; \mathcal{O}(h)", self.highlight()),
            _math_legend(r"P_1\; L^2:\; \mathcal{O}(h^2)", self.accent()),
            _math_legend(r"P_2\; H^1:\; \mathcal{O}(h^2)", ManimColor("#4ADE80")),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.30).move_to([3.78, 0.15, 0.0])

        eq_hp = MathTex(
            r"\|u - u_h\|_{H^1} \le C\, h^{\min(p,s)} \|u\|_{H^{s+1}}, \quad \|u - u_h\|_{L^2} \le C\, h^{p+1}",
            font_size=32, color=self.ink()).to_edge(DOWN, buff=0.32)

        # Beat 7: Transition smoothly from Cea bars to log-log convergence axes
        self.play_for_beat(
            7,
            FadeOut(fr1), FadeOut(c_ex), FadeOut(c_fem), FadeOut(c_int), FadeOut(c_prt), FadeOut(int_dots),
            FadeOut(bar_title), FadeOut(bars_grp),
            FadeIn(fr2), FadeIn(x_lab), FadeIn(y_lab),
            Transform(eq_cea, eq_hp),
            frac=1.00)

        # Beat 8 & 9: Plot H^1 (O(h)) and L^2 (O(h^2)) rates cleanly
        self.play_for_beat(8, Create(l_p1h1), FadeIn(leg_col[1]), frac=1.00)
        self.play_for_beat(9, Create(l_p1l2), FadeIn(leg_col[2]), frac=1.00)

        # Beat 10: Add quadratic P2 curve steepening the slope
        self.play_for_beat(10, Create(l_p2h1), FadeIn(leg_col[3]), frac=1.00)

        # Beat 11: p-refinement note on smooth problems (exponential drop!)
        p_note = MathTex(r"p\text{-FEM: exponential drop}", font_size=30, color=ManimColor("#4ADE80")).move_to([3.75, -1.65, 0.0])
        self.play_for_beat(11, Write(p_note), frac=1.00)

        # Beat 12 & 13: Sharp inside L-corner singularity caps uniform convergence at s = 2/3!
        self.play_for_beat(12, Create(l_sing), FadeIn(leg_col[0]), frac=1.00)
        self.play_for_beat(13, Indicate(l_sing, color=self.accent_alt()), frac=1.00)

        # Beat 14: Graded hp-FEM restores fast accuracy -> clean bridge to Scene 15 recap!
        hp_note = MathTex(r"hp\text{-FEM restores fast rate}", font_size=30, color=self.highlight()).move_to([3.75, -1.65, 0.0])
        self.play_for_beat(14, Transform(p_note, hp_note), frac=0.65)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr2), FadeOut(x_lab), FadeOut(y_lab),
            FadeOut(l_p1h1), FadeOut(l_p1l2), FadeOut(l_p2h1), FadeOut(l_sing),
            FadeOut(leg_col), FadeOut(p_note), FadeOut(eq_cea))


# ---------------------------------------------------------------------------
# Scene 15: Full FEM Pipeline Recap & URL-Free Closing Studio Card (8 beats)
# ---------------------------------------------------------------------------

class FemRecapCtaScene(SciVidScene):
    scene_id = "s15_recap_cta"
    default_duration_s = 52.0

    def construct(self):
        from manim import (
            Create, Dot, DOWN, FadeIn, FadeOut, Line, ManimColor,
            Polygon, RoundedRectangle, Square, UP, VGroup)

        headline = self.make_text("Explore the full eighteen-slide finite element studio")
        headline.to_edge(UP, buff=0.40)

        # 4 clean pipeline cards matching our FDM closing aesthetic (ZERO URLs!)
        card_specs = [
            ("Weak Form", self.accent()),
            ("Assembly", self.highlight()),
            ("2D & Beams", self.accent_alt()),
            ("Energy & Rates", ManimColor("#4ADE80")),
        ]
        card_xs = [-4.65, -1.55, 1.55, 4.65]
        cards = VGroup()
        borders = []
        for idx, ((title_txt, col), cx) in enumerate(zip(card_specs, card_xs)):
            box = RoundedRectangle(
                corner_radius=0.14, width=2.82, height=2.45,
                fill_color=ManimColor("#161D2B"), fill_opacity=0.95,
                stroke_color=ManimColor("#3A4760"), stroke_width=2.0)
            box.move_to([cx, 0.62, 0.0])
            # Clean mini diagram inside top half of each card
            cy_fig = 0.96
            if idx == 0:
                # Piecewise hat tent icon
                mini = VGroup(
                    Line([cx - 0.95, cy_fig - 0.45, 0.0], [cx + 0.95, cy_fig - 0.45, 0.0], color=self.ink(), stroke_width=1.4),
                    Line([cx - 0.80, cy_fig - 0.45, 0.0], [cx - 0.15, cy_fig + 0.35, 0.0], color=col, stroke_width=3.2),
                    Line([cx - 0.15, cy_fig + 0.35, 0.0], [cx + 0.50, cy_fig - 0.45, 0.0], color=col, stroke_width=3.2),
                    Line([cx - 0.15, cy_fig - 0.45, 0.0], [cx + 0.45, cy_fig + 0.22, 0.0], color=self.highlight(), stroke_width=2.4),
                    Line([cx + 0.45, cy_fig + 0.22, 0.0], [cx + 0.90, cy_fig - 0.45, 0.0], color=self.highlight(), stroke_width=2.4),
                )
            elif idx == 1:
                # 4x4 sparse tridiagonal matrix icon
                mini = VGroup()
                cs = 0.24
                for r in range(4):
                    for c in range(4):
                        sq = Square(side_length=cs - 0.02).move_to([cx + (c - 1.5) * cs, cy_fig + (1.5 - r) * cs, 0.0])
                        on_band = abs(r - c) <= 1
                        sq.set_fill(col if r == c else (self.accent() if on_band else ManimColor("#1E283B")), opacity=0.90)
                        sq.set_stroke(ManimColor("#3A4760"), width=0.6)
                        mini.add(sq)
            elif idx == 2:
                # 2D triangulated bent cantilever beam icon
                mini = VGroup(
                    Polygon([cx - 0.92, cy_fig + 0.28, 0.0], [cx, cy_fig + 0.18, 0.0], [cx - 0.92, cy_fig - 0.22, 0.0],
                            fill_color=self.accent_alt(), fill_opacity=0.80, stroke_color=self.ink(), stroke_width=1.0),
                    Polygon([cx - 0.92, cy_fig - 0.22, 0.0], [cx, cy_fig + 0.18, 0.0], [cx, cy_fig - 0.28, 0.0],
                            fill_color=self.highlight(), fill_opacity=0.80, stroke_color=self.ink(), stroke_width=1.0),
                    Polygon([cx, cy_fig + 0.18, 0.0], [cx + 0.92, cy_fig - 0.05, 0.0], [cx, cy_fig - 0.28, 0.0],
                            fill_color=self.accent(), fill_opacity=0.80, stroke_color=self.ink(), stroke_width=1.0),
                    Polygon([cx, cy_fig - 0.28, 0.0], [cx + 0.92, cy_fig - 0.05, 0.0], [cx + 0.92, cy_fig - 0.45, 0.0],
                            fill_color=self.accent(), fill_opacity=0.68, stroke_color=self.ink(), stroke_width=1.0),
                )
            else:
                # Log-log convergence slope lines icon
                mini = VGroup(
                    Line([cx - 0.85, cy_fig - 0.42, 0.0], [cx + 0.85, cy_fig - 0.42, 0.0], color=self.ink(), stroke_width=1.4),
                    Line([cx - 0.85, cy_fig - 0.42, 0.0], [cx - 0.85, cy_fig + 0.42, 0.0], color=self.ink(), stroke_width=1.4),
                    Line([cx - 0.72, cy_fig + 0.05, 0.0], [cx + 0.75, cy_fig + 0.34, 0.0], color=self.accent_alt(), stroke_width=2.6),
                    Line([cx - 0.72, cy_fig - 0.32, 0.0], [cx + 0.75, cy_fig + 0.24, 0.0], color=col, stroke_width=3.2),
                )
            lbl = self.make_text(title_txt, color=self.ink()).scale(0.76).move_to([cx, -0.22, 0.0])
            borders.append((box, col))
            cards.add(VGroup(box, mini, lbl))

        cta_box = RoundedRectangle(
            corner_radius=0.14, width=10.8, height=1.10,
            fill_color=ManimColor("#141E30"), fill_opacity=0.95,
            stroke_color=self.highlight(), stroke_width=2.8).move_to([0.0, -1.78, 0.0])
        cta_txt = self.make_text("Live Finite Element Studio (18 Slides, 16 Labs)", color=self.highlight()).scale(0.92).move_to(cta_box.get_center())
        footer = self.make_text("Live studio and open-source code linked below", color=self.accent()).scale(0.92).move_to([0.0, -2.92, 0.0])

        # Beat 0: Headline + 4 pipeline cards
        self.play_for_beat(0, FadeIn(headline), FadeIn(cards), frac=1.00)

        # Beats 1..4: Highlight each stage card cleanly via crisp border glow (keeps text 100% crisp!)
        for idx in range(4):
            box, col = borders[idx]
            anims = [box.animate.set_stroke(col, width=4.0)]
            if idx > 0:
                pbox, _ = borders[idx - 1]
                anims.append(pbox.animate.set_stroke(ManimColor("#3A4760"), width=2.0))
            self.play_for_beat(idx + 1, *anims, frac=1.00)

        # Beat 5: Reset card 4 border & reveal gold studio CTA box
        self.play_for_beat(5, borders[3][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0), FadeIn(cta_box), FadeIn(cta_txt), frac=1.00)

        # Beat 6: Reveal clean URL-free footer pointing to description below
        self.play_for_beat(6, FadeIn(footer), frac=1.00)

        # Beat 7: Calm hold through warm two-person sign-off
        self.play_for_beat(7, cta_box.animate.set_stroke(self.highlight(), width=3.4), frac=1.00)
