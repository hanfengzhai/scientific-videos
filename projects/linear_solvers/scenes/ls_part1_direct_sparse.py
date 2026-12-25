"""Part I Manim scenes (s01 through s05): 3D Energy Bowl, 3D SVD Ellipsoid,
LU/Cholesky/QR Factorizations, Sparse Storage & Fill-In, and Reorderings."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from ls_solvers import (
    _frame_axes,
    _heat_hex,
    _legend_entry,
    _make_cube_wireframe,
    _make_plot_axes,
    _make_sparsity_grid,
    _vec_arrow3d,
    arrow_matrix,
    bowl_2d_paths,
    dense_to_csr,
    half_bandwidth,
    nested_dissection_2d_ordering,
    permute_matrix,
    poisson_2d_matrix,
    qr_orthogonality_benchmark,
    rcm_ordering,
    svd_conditioning_3d,
    symbolic_lu_fillin,
    tridiag_matrix,
)


# ---------------------------------------------------------------------------
# Scene 01: 3D Quadratic Energy Bowl phi(x) in 1:1:1 Cube (12 beats)
# ---------------------------------------------------------------------------

class SolvingAxBScene(SciVid3DScene):
    scene_id = "s01_solving_ax_b_3d"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            Create, DEGREES, DOWN, FadeIn, FadeOut, Indicate, Line,
            ManimColor, MathTex, OUT, Polygon, RIGHT, UP, VGroup, VMobject,
        )

        self.set_camera_orientation(phi=58 * DEGREES, theta=-54 * DEGREES)

        headline = self.make_text("Giant systems need the right linear solver")
        headline.to_edge(UP, buff=0.36)

        screen_shift = 2.00
        rot0 = self.camera.generate_rotation_matrix()
        center_v = rot0.T @ np.array([-screen_shift, 0.0, 0.0])
        cx, cy, cz = float(center_v[0]), float(center_v[1]), float(center_v[2])
        side = 3.05
        half = 0.5 * side

        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.4)
        cube.set_shade_in_3d(False)
        cube.set_z_index(0)

        bowl = bowl_2d_paths(kappa=7.0)
        A = bowl["A"]
        energy = bowl["energy"]
        e_max = max(float(bowl["sd_energies"][0]) * 1.15, 1.0)
        eigvals, eigvecs = np.linalg.eigh(A)
        a_max = math.sqrt(2.0 * e_max / float(eigvals[0]))
        b_max = math.sqrt(2.0 * e_max / float(eigvals[1]))
        xy_scale = (half * 0.88) / a_max
        z_min = cz - half * 0.68
        z_span = side * 0.72

        def map_bowl(x1, x2, e_val, dz=0.0):
            px = cx + float(x1) * xy_scale
            py = cy + float(x2) * xy_scale
            pz = z_min + max(0.0, min(1.0, float(e_val) / e_max)) * z_span + float(dz)
            return np.array([px, py, pz])

        def polar_pt(r_norm, th, dz=0.0):
            u_loc = np.array([float(r_norm) * a_max * math.cos(th), float(r_norm) * b_max * math.sin(th)])
            xy = eigvecs @ u_loc
            return map_bowl(xy[0], xy[1], e_max * float(r_norm) * float(r_norm), dz=dz)

        # Smooth elliptical polar paraboloid aligned to eigenvectors of A (zero jagged rim!)
        n_r = 12
        n_th = 40
        rs = np.linspace(0.0, 1.0, n_r + 1)
        ths = np.linspace(0.0, 2.0 * math.pi, n_th + 1)
        surf = VGroup()
        p_apex = polar_pt(0.0, 0.0)
        for ir in range(n_r):
            r0, r1 = float(rs[ir]), float(rs[ir + 1])
            e_frac = 0.5 * (r0 * r0 + r1 * r1)
            fill_col = ManimColor(_heat_hex(e_frac))
            for it in range(n_th):
                th0, th1 = float(ths[it]), float(ths[it + 1])
                if ir == 0:
                    poly = Polygon(
                        p_apex, polar_pt(r1, th0), polar_pt(r1, th1),
                        fill_color=fill_col, fill_opacity=0.64,
                        stroke_color=ManimColor("#1C2738"), stroke_width=0.5, stroke_opacity=0.45,
                    )
                else:
                    poly = Polygon(
                        polar_pt(r0, th0), polar_pt(r1, th0), polar_pt(r1, th1), polar_pt(r0, th1),
                        fill_color=fill_col, fill_opacity=0.64,
                        stroke_color=ManimColor("#1C2738"), stroke_width=0.5, stroke_opacity=0.45,
                    )
                poly.set_shade_in_3d(False)
                poly.set_z_index(1)
                surf.add(poly)

        # Closed flush elliptical level-set contour rings + smooth closed upper rim (zero mid-air chords!)
        rings = VGroup()
        ring_ths = np.linspace(0.0, 2.0 * math.pi, 73)
        for lev, sw, op in ((0.16, 1.5, 0.62), (0.40, 1.5, 0.62), (0.70, 1.5, 0.62), (1.00, 1.8, 0.72)):
            r_lev = math.sqrt(float(lev))
            pts_r = [polar_pt(r_lev, float(th), dz=0.012) for th in ring_ths]
            ring = VMobject(color=self.ink(), stroke_width=sw, stroke_opacity=op)
            ring.set_points_as_corners(pts_r)
            ring.set_shade_in_3d(False)
            ring.set_z_index(3)
            rings.add(ring)

        # Lifted 3D Steepest Descent zigzag path vs Conjugate Gradient 2-step path (vividly visible above bowl)
        def _build_lifted_path(pts_2d, dz, col, sw, z_ord, substeps=6):
            pts_3d = []
            for k in range(len(pts_2d) - 1):
                p_a = np.asarray(pts_2d[k], dtype=float)
                p_b = np.asarray(pts_2d[k + 1], dtype=float)
                n_s = substeps if k < len(pts_2d) - 2 else substeps + 1
                for s_i in range(n_s):
                    t = float(s_i) / float(substeps)
                    xy = (1.0 - t) * p_a + t * p_b
                    pts_3d.append(map_bowl(xy[0], xy[1], energy(xy), dz=dz))
            curve = VMobject(color=col, stroke_width=sw)
            curve.set_points_as_corners(pts_3d)
            curve.set_shade_in_3d(False)
            curve.set_z_index(z_ord)
            return curve

        sd_col = ManimColor("#FF6B5B")
        cg_col = ManimColor("#4ADE80")
        sd_curve = _build_lifted_path(bowl["sd_pts"], dz=0.06, col=sd_col, sw=5.4, z_ord=6, substeps=6)
        cg_curve = _build_lifted_path(bowl["cg_pts"], dz=0.085, col=cg_col, sw=4.8, z_ord=7, substeps=10)

        # Fast vector 3D arrow pointing straight down to the minimum x* + explicit x* label clear of lines
        min_pt = map_bowl(0.0, 0.0, 0.0)
        min_arr = _vec_arrow3d(
            min_pt + np.array([0.0, 0.0, 0.80]), min_pt + np.array([0.0, 0.0, 0.05]),
            color=self.highlight(), stroke_width=4.4, tip_len=0.18, tip_r=0.068,
        )
        for seg in min_arr:
            seg.set_shade_in_3d(False)
            seg.set_z_index(8)

        # Fixed-in-frame right HUD (strict separation: stroke_hud vs text_hud!)
        eq_ax = MathTex("A", "x", "=", "b", font_size=42, color=self.ink()).move_to([3.65, 2.05, 0.0])
        eq_ax[0].set_color(self.accent())
        eq_ax[1].set_color(ManimColor("#7DD3FC"))
        eq_ax[3].set_color(self.highlight())

        eq_phi = VGroup(
            MathTex(r"\phi(x)", font_size=34, color=self.accent()),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex(r"\tfrac{1}{2}x^T A x - b^T x", font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.34)

        eq_grad = MathTex(r"\nabla \phi(x^*) = Ax^* - b = 0", font_size=30, color=self.ink()).move_to([3.65, 1.15, 0.0])

        sd_sw = Line([2.05, 0.25, 0.0], [2.52, 0.25, 0.0], color=sd_col, stroke_width=4.8)
        sd_txt = MathTex(r"\text{Steepest Descent (zigzags)}", font_size=26, color=sd_col).next_to(sd_sw, RIGHT, buff=0.16)

        cg_sw = Line([2.05, -0.45, 0.0], [2.52, -0.45, 0.0], color=cg_col, stroke_width=4.8)
        cg_txt = MathTex(r"\text{Conjugate Gradient (2 steps)}", font_size=26, color=cg_col).next_to(cg_sw, RIGHT, buff=0.16)

        scale_tag = MathTex(r"n,\;\mathrm{nnz} \;\sim\; 10^6\text{--}10^9", font_size=30, color=self.highlight()).move_to([3.65, -1.30, 0.0])
        x_star_lbl = MathTex(r"x^*", font_size=32, color=self.highlight()).move_to([-screen_shift * 0.973, -1.26, 0.0])

        stroke_hud = [sd_sw, cg_sw]
        text_hud = [headline, eq_ax, eq_phi, eq_grad, sd_txt, cg_txt, scale_tag, x_star_lbl]
        self.add_fixed_in_frame_mobjects(*stroke_hud, *text_hud)
        for m in stroke_hud:
            m.set_fill(opacity=0.0)
            m.set_stroke(opacity=0.0)
        for m in text_hud:
            m.set_opacity(0.0)

        # Start gentle continuous 3D orbit around cube's own vertical axis (camera.frame_center stays [0,0,0]!)
        spin_objs = [cube, surf, rings, min_arr, sd_curve, cg_curve]
        spin_active = [True]

        def _spin_3d(dt):
            if spin_active[0] and dt > 0.0:
                ang = -0.045 * dt
                for mobj in spin_objs:
                    mobj.rotate(ang, axis=OUT, about_point=center_v)

        self.add_updater(_spin_3d)
        self._ambient_active = True

        # Beat 0: Headline + Ax = b + 1:1:1 cube + smooth elliptical bowl immediately (zero empty frozen cube!)
        self.play_for_beat(
            0, headline.animate.set_opacity(1.0), eq_ax.animate.set_opacity(1.0),
            FadeIn(cube), FadeIn(surf), total_beats=12, frac=1.00,
        )

        # Beat 1: Clean Indicate highlights on A, x, and b right as each symbol is explained
        self.play_for_beat(1, Indicate(eq_ax[0], color=self.highlight(), scale_factor=1.28), total_beats=12, frac=0.52)
        self.play_for_beat(1, Indicate(eq_ax[1], color=cg_col, scale_factor=1.28), total_beats=12, frac=0.76)
        self.play_for_beat(1, Indicate(eq_ax[3], color=self.highlight(), scale_factor=1.28), total_beats=12, frac=1.00)

        # Beat 2 & 3: Reveal flush elliptical level-set contour rings + quadratic energy phi(x) equation
        self.play_for_beat(2, FadeIn(rings), total_beats=12, frac=1.00)
        self.play_for_beat(3, eq_phi.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 4: Minimum x* arrow + explicit x* label + gradient = 0
        self.play_for_beat(
            4, FadeIn(min_arr), x_star_lbl.animate.set_opacity(1.0),
            eq_grad.animate.set_opacity(1.0), total_beats=12, frac=1.00,
        )

        # Beat 5: Highlight narrow elliptical valley contours while ambient orbit shows steep walls
        self.play_for_beat(5, Indicate(rings, color=self.highlight(), scale_factor=1.00), total_beats=12, frac=1.00)

        # Beat 6: Vivid coral-red Steepest Descent zigzag path + bright legend
        spin_active[0] = False
        self.play_for_beat(
            6, Create(sd_curve), sd_sw.animate.set_stroke(opacity=1.0),
            sd_txt.animate.set_opacity(1.0), total_beats=12, frac=0.72, max_anim_s=2.6,
        )
        spin_active[0] = True
        self.play_for_beat(6, total_beats=12, frac=1.00)

        # Beat 7: Vivid green Conjugate Gradient 2-step glide straight to bottom x*
        spin_active[0] = False
        self.play_for_beat(
            7, Create(cg_curve), cg_sw.animate.set_stroke(opacity=1.0),
            cg_txt.animate.set_opacity(1.0), total_beats=12, frac=0.72, max_anim_s=2.2,
        )
        spin_active[0] = True
        self.play_for_beat(7, total_beats=12, frac=1.00)

        # Beat 8: Highlight green CG label + minimum x* while both paths stay vividly visible in orbit
        self.play_for_beat(
            8, Indicate(cg_txt, color=cg_col), Indicate(x_star_lbl, color=self.highlight()),
            total_beats=12, frac=1.00,
        )

        # Beat 9: Reveal n, nnz large-scale tag
        self.play_for_beat(9, scale_tag.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 10: Indicate large-scale tag while ambient 3D orbit continues smoothly
        self.play_for_beat(10, Indicate(scale_tag, color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 11: Smooth ambient hold through narration, stop orbit cleanly before final fade out
        hold_until = self.cue_seconds() - 0.87
        if hold_until > self._used_s + 0.05:
            self.play_to(hold_until)
        spin_active[0] = False
        self.remove_updater(_spin_3d)
        self._ambient_active = False
        self.fade_out_at_end(
            FadeOut(cube), FadeOut(surf), FadeOut(rings), FadeOut(min_arr),
            FadeOut(sd_curve), FadeOut(cg_curve),
            *[m.animate.set_stroke(opacity=0.0) for m in stroke_hud],
            *[m.animate.set_opacity(0.0) for m in text_hud],
        )


# ---------------------------------------------------------------------------
# Scene 02: 3D Unit Sphere Stretched into Ellipsoid (SVD & Conditioning) (12 beats)
# ---------------------------------------------------------------------------

class SvdConditioningScene(SciVid3DScene):
    scene_id = "s02_svd_and_conditioning_3d"
    default_duration_s = 90.0

    def construct(self):
        from manim import (
            DEGREES, DOWN, FadeIn, FadeOut, Indicate, Line,
            ManimColor, MathTex, OUT, RIGHT, Transform, UP, VGroup, VMobject,
        )

        self.set_camera_orientation(phi=60 * DEGREES, theta=-50 * DEGREES)

        headline = self.make_text("Singular values measure how errors grow")
        headline.to_edge(UP, buff=0.36)

        screen_shift = 2.00
        rot0 = self.camera.generate_rotation_matrix()
        center_v = rot0.T @ np.array([-screen_shift, 0.0, 0.0])
        cx, cy, cz = float(center_v[0]), float(center_v[1]), float(center_v[2])
        side = 3.05

        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.4)
        cube.set_shade_in_3d(False)
        cube.set_z_index(0)

        svd = svd_conditioning_3d(sigmas=(1.60, 0.88, 0.28))
        A = svd["A"]
        U = svd["U"]
        s = svd["sigmas"]
        scale_3d = 0.78

        def build_wire_surface(mat, col, sw=1.8):
            grp = VGroup()
            c_m = ManimColor(col)
            # Latitude rings
            for phi_v in np.linspace(-0.42 * math.pi, 0.42 * math.pi, 7):
                pts = []
                for th in np.linspace(0.0, 2.0 * math.pi, 48):
                    v = np.array([math.cos(phi_v) * math.cos(th), math.cos(phi_v) * math.sin(th), math.sin(phi_v)])
                    w = mat @ v
                    pts.append(np.array([cx, cy, cz]) + scale_3d * w)
                ring = VMobject(color=c_m, stroke_width=sw, stroke_opacity=0.82)
                ring.set_points_as_corners(pts)
                ring.set_shade_in_3d(False)
                ring.set_z_index(2)
                grp.add(ring)
            # Longitude ribs
            for th in np.linspace(0.0, math.pi, 6, endpoint=False):
                pts = []
                for phi_v in np.linspace(0.0, 2.0 * math.pi, 48):
                    v = np.array([math.cos(phi_v) * math.cos(th), math.cos(phi_v) * math.sin(th), math.sin(phi_v)])
                    w = mat @ v
                    pts.append(np.array([cx, cy, cz]) + scale_3d * w)
                rib = VMobject(color=c_m, stroke_width=sw * 0.85, stroke_opacity=0.70)
                rib.set_points_as_corners(pts)
                rib.set_shade_in_3d(False)
                rib.set_z_index(2)
                grp.add(rib)
            return grp

        sphere_wire = build_wire_surface(np.eye(3), "#58C4DD", sw=1.7)
        ellip_wire = build_wire_surface(A, "#F7C948", sw=1.9)

        # Semi-axes sigma_1 u_1, sigma_2 u_2, sigma_3 u_3 via fast vector 3D arrows
        s1_col = ManimColor("#FF6B5B")
        s3_col = ManimColor("#4ADE80")
        center_v = np.array([cx, cy, cz])
        arr_s1 = _vec_arrow3d(center_v, center_v + scale_3d * s[0] * U[:, 0], color=s1_col, stroke_width=5.2)
        arr_s2 = _vec_arrow3d(center_v, center_v + scale_3d * s[1] * U[:, 1], color=self.accent(), stroke_width=4.6)
        arr_s3 = _vec_arrow3d(center_v, center_v + scale_3d * s[2] * U[:, 2], color=s3_col, stroke_width=4.8)
        axes_3d = VGroup(arr_s1, arr_s2, arr_s3)
        for arr in axes_3d:
            for seg in arr:
                seg.set_shade_in_3d(False)
                seg.set_z_index(5)

        # Fixed-in-frame HUD (strict separation: stroke_hud vs text_hud)
        eq_svd = MathTex("A", "=", "U", r"\Sigma", "V^T", font_size=40, color=self.ink()).move_to([3.65, 2.05, 0.0])
        eq_svd[0].set_color(self.accent())
        eq_svd[2].set_color(self.highlight())
        eq_svd[3].set_color(self.highlight())
        eq_svd[4].set_color(self.highlight())

        s1_sw = Line([2.15, 1.15, 0.0], [2.60, 1.15, 0.0], color=s1_col, stroke_width=4.8)
        s1_tx = MathTex(r"\sigma_1 = 1.60\;\;(\text{max stretch})", font_size=26, color=s1_col).next_to(s1_sw, RIGHT, buff=0.14)
        s2_sw = Line([2.15, 0.55, 0.0], [2.60, 0.55, 0.0], color=self.accent(), stroke_width=4.6)
        s2_tx = MathTex(r"\sigma_2 = 0.88", font_size=26, color=self.accent()).next_to(s2_sw, RIGHT, buff=0.14)
        s3_sw = Line([2.15, -0.05, 0.0], [2.60, -0.05, 0.0], color=s3_col, stroke_width=4.6)
        s3_tx = MathTex(r"\sigma_3 = 0.28\;\;(\text{squashed})", font_size=26, color=s3_col).next_to(s3_sw, RIGHT, buff=0.14)

        eq_kap = VGroup(
            MathTex(r"\kappa_2(A)", font_size=36, color=self.highlight()),
            MathTex("=", font_size=36, color=self.ink()),
            MathTex(r"\frac{\sigma_1}{\sigma_n}", font_size=36, color=s1_col),
        ).arrange(RIGHT, buff=0.24).move_to([3.65, -0.95, 0.0])

        eq_bound = MathTex(
            r"\frac{\|\delta x\|_2}{\|x\|_2} \le \kappa_2(A)\frac{\|\delta b\|_2}{\|b\|_2}",
            font_size=34, color=self.ink(),
        ).to_edge(DOWN, buff=0.30)

        eq_tikh = MathTex(
            r"x_\lambda = \sum_{i=1}^{n}\frac{\sigma_i}{\sigma_i^2 + \lambda^2}(u_i^T b)\,v_i",
            font_size=32, color=s3_col,
        ).to_edge(DOWN, buff=0.30)

        stroke_hud = [s1_sw, s2_sw, s3_sw]
        text_hud = [headline, eq_svd, s1_tx, s2_tx, s3_tx, eq_kap, eq_bound, eq_tikh]
        self.add_fixed_in_frame_mobjects(*stroke_hud, *text_hud)
        for m in stroke_hud:
            m.set_fill(opacity=0.0)
            m.set_stroke(opacity=0.0)
        for m in text_hud:
            m.set_opacity(0.0)

        # Start gentle continuous 3D orbit around cube's own vertical axis (camera.frame_center stays [0,0,0]!)
        spin_objs = [cube, sphere_wire, ellip_wire, axes_3d]
        spin_active = [True]

        def _spin_3d(dt):
            if spin_active[0] and dt > 0.0:
                ang = -0.045 * dt
                for mobj in spin_objs:
                    mobj.rotate(ang, axis=OUT, about_point=center_v)

        self.add_updater(_spin_3d)
        self._ambient_active = True

        # Beat 0: Headline + 1:1:1 cube + 3D unit sphere immediately (zero frozen empty cube!)
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(cube), FadeIn(sphere_wire), total_beats=12, frac=1.00)

        # Beat 1: Reveal A = U Sigma V^T and highlight U, Sigma, V^T as spoken
        self.play_for_beat(1, eq_svd.animate.set_opacity(1.0), total_beats=12, frac=0.45)
        self.play_for_beat(1, Indicate(eq_svd[2], color=self.accent(), scale_factor=1.24), total_beats=12, frac=0.64)
        self.play_for_beat(1, Indicate(eq_svd[3], color=s1_col, scale_factor=1.24), total_beats=12, frac=0.82)
        self.play_for_beat(1, Indicate(eq_svd[4], color=s3_col, scale_factor=1.24), total_beats=12, frac=1.00)

        # Beat 2: Spotlight rotating unit sphere inside the 1:1:1 cube
        self.play_for_beat(2, Indicate(sphere_wire, color=self.highlight(), scale_factor=1.00), total_beats=12, frac=1.00)

        # Beat 3: Highlight V^T -> Sigma -> U in exact spoken order
        self.play_for_beat(3, Indicate(eq_svd[4], color=self.accent(), scale_factor=1.28), total_beats=12, frac=0.26)
        self.play_for_beat(3, Indicate(eq_svd[3], color=s1_col, scale_factor=1.28), total_beats=12, frac=0.68)
        self.play_for_beat(3, Indicate(eq_svd[2], color=s3_col, scale_factor=1.28), total_beats=12, frac=1.00)

        # Beat 4: Transform unit sphere -> stretched 3D ellipsoid under A!
        spin_active[0] = False
        self.play_for_beat(4, Transform(sphere_wire, ellip_wire), total_beats=12, frac=0.72, max_anim_s=2.2)
        spin_objs.remove(ellip_wire)
        spin_active[0] = True
        self.play_for_beat(4, total_beats=12, frac=1.00)

        # Beat 5: Draw semi-axis arrows sigma_1, sigma_2, sigma_3 + bright HUD lines
        self.play_for_beat(
            5, FadeIn(axes_3d),
            s1_sw.animate.set_stroke(opacity=1.0), s1_tx.animate.set_opacity(1.0),
            s2_sw.animate.set_stroke(opacity=1.0), s2_tx.animate.set_opacity(1.0),
            s3_sw.animate.set_stroke(opacity=1.0), s3_tx.animate.set_opacity(1.0),
            total_beats=12, frac=1.00,
        )

        # Beat 6 & 7: Condition number kappa_2 = sigma_1 / sigma_n + short-axis highlight
        self.play_for_beat(6, eq_kap.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(7, Indicate(arr_s3, color=s3_col), Indicate(eq_kap, color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 8 & 9: Relative error amplification bound
        self.play_for_beat(8, eq_bound.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(9, Indicate(eq_bound, color=s1_col), total_beats=12, frac=1.00)

        # Beat 10: Fade out bound at frac=0.35 BEFORE showing Tikhonov formula at frac=1.00 (no same-y crossfade!)
        self.play_for_beat(10, eq_bound.animate.set_opacity(0.0), total_beats=12, frac=0.35)
        self.play_for_beat(10, eq_tikh.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 11: Smooth ambient hold through narration, stop orbit cleanly before final fade out
        hold_until = self.cue_seconds() - 0.87
        if hold_until > self._used_s + 0.05:
            self.play_to(hold_until)
        spin_active[0] = False
        self.remove_updater(_spin_3d)
        self._ambient_active = False
        self.fade_out_at_end(
            FadeOut(cube), FadeOut(sphere_wire), FadeOut(axes_3d),
            *[m.animate.set_stroke(opacity=0.0) for m in stroke_hud],
            *[m.animate.set_opacity(0.0) for m in text_hud],
        )


# ---------------------------------------------------------------------------
# Scene 03: Direct Factorizations PA = LU, A = L L^T Cholesky & A = Q R (12 beats)
# ---------------------------------------------------------------------------

class LuCholeskyQrScene(SciVidScene):
    scene_id = "s03_lu_cholesky_qr"
    default_duration_s = 86.0

    def construct(self):
        from manim import (
            Axes, Create, DOWN, FadeIn, FadeOut, Indicate, ManimColor,
            MathTex, Polygon, RIGHT, Square, UP, VGroup, Write,
        )

        headline = self.make_text("Direct factors split dense matrices fast")
        headline.to_edge(UP, buff=0.36)

        # Helper to draw clean triangular / square matrix factor tiles
        def factor_tile(kind, label, col, pos, sz=1.18):
            box = Square(side_length=sz, stroke_color=self.ink(), stroke_width=1.8, fill_color=ManimColor("#141B27"), fill_opacity=0.90).move_to(pos)
            c = box.get_center()
            h = 0.5 * sz - 0.05
            if kind == "full":
                shape = Square(side_length=sz - 0.10, fill_color=col, fill_opacity=0.36, stroke_width=0.0).move_to(c)
            elif kind == "lower":
                shape = Polygon(c + [-h, h, 0], c + [-h, -h, 0], c + [h, -h, 0], fill_color=col, fill_opacity=0.45, stroke_width=0.0)
            else:
                shape = Polygon(c + [-h, h, 0], c + [h, h, 0], c + [h, -h, 0], fill_color=col, fill_opacity=0.45, stroke_width=0.0)
            txt = MathTex(label, font_size=34, color=self.ink()).move_to(c)
            return VGroup(box, shape, txt)

        # Row 1: PA = L U
        lu_row = VGroup(
            factor_tile("full", "PA", self.accent(), [0, 0, 0]),
            MathTex("=", font_size=36, color=self.ink()),
            factor_tile("lower", "L", self.highlight(), [0, 0, 0]),
            factor_tile("upper", "U", self.accent_alt(), [0, 0, 0]),
        ).arrange(RIGHT, buff=0.22).move_to([-2.95, 1.40, 0.0])
        lu_cost = MathTex(r"\tfrac{2}{3}n^3\text{ flops},\;\; \rho_n = \mathcal{O}(1)", font_size=26, color=self.accent()).next_to(lu_row, DOWN, buff=0.16)

        # Row 2: A = L L^T (SPD Cholesky)
        ch_row = VGroup(
            factor_tile("full", "A", ManimColor("#4ADE80"), [0, 0, 0]),
            MathTex("=", font_size=36, color=self.ink()),
            factor_tile("lower", "L", ManimColor("#4ADE80"), [0, 0, 0]),
            factor_tile("upper", "L^T", ManimColor("#4ADE80"), [0, 0, 0]),
        ).arrange(RIGHT, buff=0.22).move_to([-2.95, -0.82, 0.0])
        ch_cost = MathTex(r"\tfrac{1}{3}n^3\text{ flops (SPD, no swaps)}", font_size=26, color=ManimColor("#4ADE80")).next_to(ch_row, DOWN, buff=0.16)

        # Right panel: Real QR orthogonality loss ||Q^T Q - I||_F across condition numbers!
        qr_bench = qr_orthogonality_benchmark(kappas=(1e1, 1e3, 1e5, 1e7))
        lk = np.log10(qr_bench["kappas"])
        ax_r = Axes(
            x_range=[0.6, 7.4, 2.0], y_range=[-16.8, 0.6, 4.0],
            x_length=5.2, y_length=3.5,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False},
        ).move_to([3.45, 0.25, 0.0])
        fr_r = _frame_axes(self, ax_r, (0.6, 7.4), (-16.8, 0.6), 2.1)
        xr_lab = MathTex(r"\log_{10}\kappa_2(A)", font_size=28, color=self.ink()).next_to(fr_r, DOWN, buff=0.14)
        yr_lab = MathTex(r"\log_{10}\|Q^T Q - I\|_F", font_size=28, color=self.ink()).next_to(fr_r, UP, buff=0.12)

        c_cgs = ax_r.plot_line_graph(lk, np.clip(np.log10(qr_bench["cgs"]), -16.5, 0.4), add_vertex_dots=True, line_color=self.accent_alt(), stroke_width=3.8)
        c_mgs = ax_r.plot_line_graph(lk, np.clip(np.log10(qr_bench["mgs"]), -16.5, 0.4), add_vertex_dots=True, line_color=self.highlight(), stroke_width=3.8)
        c_hh = ax_r.plot_line_graph(lk, np.clip(np.log10(qr_bench["householder"]), -16.5, 0.4), add_vertex_dots=True, line_color=ManimColor("#4ADE80"), stroke_width=4.2)

        lbl_cgs = MathTex(r"\text{CGS } (\kappa^2 \varepsilon)", font_size=24, color=self.accent_alt()).move_to(ax_r.c2p(5.1, -2.0))
        lbl_mgs = MathTex(r"\text{MGS } (\kappa \varepsilon)", font_size=24, color=self.highlight()).move_to(ax_r.c2p(5.2, -9.2))
        lbl_hh = MathTex(r"\text{Householder } (\varepsilon)", font_size=24, color=ManimColor("#4ADE80")).move_to(ax_r.c2p(4.4, -14.2))

        eq_lu = VGroup(
            MathTex("PA", font_size=36, color=self.accent()),
            MathTex("=", font_size=36, color=self.ink()),
            MathTex(r"LU, \quad |L_{ij}| \le 1", font_size=36, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.30)

        eq_qr = VGroup(
            MathTex("A", font_size=36, color=self.accent()),
            MathTex("=", font_size=36, color=self.ink()),
            MathTex(r"QR, \quad H = I - 2\frac{vv^T}{v^T v}", font_size=36, color=ManimColor("#4ADE80")),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.30)

        # Beat 0 & 1: Headline + PA = LU tiles + cost
        self.play_for_beat(0, FadeIn(headline), total_beats=12, frac=1.00)
        self.play_for_beat(1, FadeIn(lu_row), Write(lu_cost), total_beats=12, frac=1.00)

        # Beat 2 & 3: Growth factor warning on pivot
        self.play_for_beat(2, Indicate(lu_row[0], color=self.accent_alt()), total_beats=12, frac=1.00)
        self.play_for_beat(3, Indicate(lu_cost, color=self.accent_alt()), total_beats=12, frac=1.00)

        # Beat 4 & 5: Partial pivoting equation PA = LU, |L_ij| <= 1
        self.play_for_beat(4, Write(eq_lu), total_beats=12, frac=1.00)
        self.play_for_beat(5, Indicate(eq_lu, color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 6, 7 & 8: SPD Cholesky A = L L^T at half cost + LDL^T note
        self.play_for_beat(6, FadeIn(ch_row), total_beats=12, frac=1.00)
        self.play_for_beat(7, Write(ch_cost), total_beats=12, frac=1.00)
        self.play_for_beat(8, Indicate(ch_row, color=ManimColor("#4ADE80")), total_beats=12, frac=1.00)

        # Beat 9: Swap bottom equation cleanly (fade out eq_lu at frac=0.35, write eq_qr at frac=1.00) + reveal QR frame
        self.play_for_beat(9, FadeOut(eq_lu), FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), total_beats=12, frac=0.35)
        self.play_for_beat(9, Write(eq_qr), total_beats=12, frac=1.00)

        # Beat 10: Plot real Householder vs MGS vs CGS orthogonality loss curves!
        self.play_for_beat(
            10,
            Create(c_cgs), FadeIn(lbl_cgs),
            Create(c_mgs), FadeIn(lbl_mgs),
            Create(c_hh), FadeIn(lbl_hh),
            total_beats=12, frac=1.00,
        )

        # Beat 11: Smooth fade out into Scene 04 (Sparse Storage & Fill-In)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(lu_row), FadeOut(lu_cost),
            FadeOut(ch_row), FadeOut(ch_cost),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab),
            FadeOut(c_cgs), FadeOut(c_mgs), FadeOut(c_hh),
            FadeOut(lbl_cgs), FadeOut(lbl_mgs), FadeOut(lbl_hh),
            FadeOut(eq_qr),
        )


# ---------------------------------------------------------------------------
# Scene 04: Sparse Storage (CSR/CSC) & Elimination Fill-In Clique Rule (11 beats)
# ---------------------------------------------------------------------------

class SparseFormatsFillinScene(SciVidScene):
    scene_id = "s04_sparse_formats_fillin"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            DOWN, FadeIn, FadeOut, Indicate, LEFT, ManimColor,
            MathTex, Rectangle, RIGHT, Square, UP, VGroup, Write,
        )

        headline = self.make_text("Sparse storage avoids zeros but fill grows")
        headline.to_edge(UP, buff=0.36)

        # Exact small 4x4 symmetric tridiagonal matrix (nnz = 10) for mathematically exact CSR arrays
        A_demo = tridiag_matrix(n=4, diag=4.0, offdiag=-1.0)
        csr_demo = dense_to_csr(A_demo)

        # Real 8x8 arrow matrix (hub-first vs leaf-first) for elimination fill-in beats 7..10
        A_hub = arrow_matrix(n=8, hub_first=True)
        A_leaf = arrow_matrix(n=8, hub_first=False)
        fill_hub = symbolic_lu_fillin(A_hub)
        fill_leaf = symbolic_lu_fillin(A_leaf)

        def _fmt_entry(v):
            vf = float(v)
            if abs(vf - round(vf)) < 1e-9:
                return str(int(round(vf)))
            return f"{vf:.1f}"

        # Left side: Vertically column-aligned CSR flat arrays derived directly from csr_demo
        x_start = -4.60
        cell_w = 0.50
        cell_h = 0.48
        cell_gap = 0.04
        step_x = cell_w + cell_gap

        def make_aligned_strip(name, vals, col, y_pos):
            lbl = MathTex(name, font_size=24, color=col)
            lbl.move_to([x_start - 0.22, y_pos, 0.0], aligned_edge=RIGHT)
            cells = VGroup()
            for k, v in enumerate(vals):
                cx_k = x_start + 0.5 * cell_w + k * step_x
                r = Rectangle(
                    width=cell_w, height=cell_h, stroke_color=col, stroke_width=1.6,
                    fill_color=ManimColor("#141B27"), fill_opacity=0.92,
                ).move_to([cx_k, y_pos, 0.0])
                t = MathTex(str(v), font_size=22, color=self.ink()).move_to(r.get_center())
                cells.add(VGroup(r, t))
            return VGroup(lbl, cells)

        val_strs = [_fmt_entry(v) for v in csr_demo["val"]]
        col_strs = [str(int(c)) for c in csr_demo["col_idx"]]
        ptr_strs = [str(int(p)) for p in csr_demo["row_ptr"]]

        csr_val = make_aligned_strip(r"\texttt{val}", val_strs, self.accent(), 1.35)
        csr_col = make_aligned_strip(r"\texttt{col\_idx}", col_strs, self.highlight(), 0.52)
        csr_ptr = make_aligned_strip(r"\texttt{row\_ptr}", ptr_strs, ManimColor("#4ADE80"), -0.31)
        csr_box = VGroup(csr_val, csr_col, csr_ptr)

        eq_mem = MathTex(
            r"\text{Dense: }\mathcal{O}(n^2) \;\longrightarrow\; \text{CSR: }\mathcal{O}(\mathrm{nnz} + n)",
            font_size=27, color=self.ink(),
        ).move_to([-2.35, -1.35, 0.0])
        eq_int = MathTex(
            r"I_{\mathrm{SpMV}} \le \frac{2\,\mathrm{nnz}}{12\,\mathrm{nnz} + 20 n} < 0.17\;\frac{\text{flop}}{\text{byte}}",
            font_size=28, color=self.highlight(),
        ).to_edge(DOWN, buff=0.30)

        # Right side (Beats 0..6): Exact 4x4 sparse matrix grid matching csr_demo entry for entry!
        n_demo = A_demo.shape[0]
        mat_cx, mat_cy = 3.95, 0.30
        mat_side = 3.32
        sq_step = mat_side / float(n_demo)
        mat_border = Rectangle(
            width=mat_side + 0.10, height=mat_side + 0.10,
            color=self.ink(), stroke_width=2.0, fill_color=ManimColor("#101622"), fill_opacity=0.94,
        ).move_to([mat_cx, mat_cy, 0.0])
        mat_hdr = MathTex(r"4\times 4\text{ Sparse Matrix }A", font_size=28, color=self.accent()).next_to(mat_border, UP, buff=0.14)
        mat_stat = MathTex(
            rf"n = {n_demo}, \quad \mathrm{{nnz}} = {csr_demo['nnz']}",
            font_size=26, color=self.highlight(),
        ).next_to(mat_border, DOWN, buff=0.14)

        mat_cells = VGroup()
        row_nz = [VGroup() for _ in range(n_demo)]
        col_nz = [VGroup() for _ in range(n_demo)]
        all_nz = VGroup()
        zero_cells = VGroup()
        x0_m = mat_cx - 0.5 * mat_side + 0.5 * sq_step
        y0_m = mat_cy + 0.5 * mat_side - 0.5 * sq_step
        for i in range(n_demo):
            for j in range(n_demo):
                pos = [x0_m + j * sq_step, y0_m - i * sq_step, 0.0]
                v = float(A_demo[i, j])
                is_nz = abs(v) > 1e-12
                if is_nz:
                    sq = Square(
                        side_length=sq_step - 0.08,
                        fill_color=self.accent(), fill_opacity=0.28,
                        stroke_color=self.accent(), stroke_width=1.6,
                    ).move_to(pos)
                    tx = MathTex(_fmt_entry(v), font_size=26, color=self.ink()).move_to(pos)
                    cell_m = VGroup(sq, tx)
                    row_nz[i].add(cell_m)
                    col_nz[j].add(cell_m)
                    all_nz.add(cell_m)
                else:
                    sq = Square(
                        side_length=sq_step - 0.08,
                        fill_color=ManimColor("#141B27"), fill_opacity=0.92,
                        stroke_color=ManimColor("#2B364A"), stroke_width=1.0,
                    ).move_to(pos)
                    tx = MathTex("0", font_size=24, color=ManimColor("#55637A")).move_to(pos)
                    cell_m = VGroup(sq, tx)
                    zero_cells.add(cell_m)
                mat_cells.add(cell_m)

        demo_mat_grp = VGroup(mat_border, mat_cells, mat_hdr, mat_stat)

        # Right side (Beats 7..10): Hub-first arrow matrix showing dense fill-in explosion!
        b_hub, orig_hub, new_hub = _make_sparsity_grid(
            self, fill_hub["orig"], fill_hub["new_fill"], center=(3.65, 0.25, 0.0), box_side=3.35,
            col_orig="#58C4DD", col_fill="#FF6B5B",
        )
        hub_hdr = self.make_text("Hub First: Heavy Fill", color=ManimColor("#FF6B5B")).scale(0.76).next_to(b_hub, UP, buff=0.14)
        hub_stat = MathTex(
            rf"\mathrm{{Fill}} = \frac{{{fill_hub['nnz_total']}}}{{{fill_hub['nnz_orig']}}} = {fill_hub['fill_ratio']:.2f}\times",
            font_size=28, color=ManimColor("#FF6B5B"),
        ).next_to(b_hub, DOWN, buff=0.14)

        # Leaf-first arrow matrix on left (replaces CSR strip on beat 10 to show 1.00x zero fill!)
        b_leaf, orig_leaf, _ = _make_sparsity_grid(
            self, fill_leaf["orig"], fill_leaf["new_fill"], center=(-2.95, 0.25, 0.0), box_side=3.35,
            col_orig="#4ADE80", col_fill="#FF6B5B",
        )
        leaf_hdr = self.make_text("Leaves First: Zero Fill", color=ManimColor("#4ADE80")).scale(0.76).next_to(b_leaf, UP, buff=0.14)
        leaf_stat = MathTex(
            rf"\mathrm{{Fill}} = \frac{{{fill_leaf['nnz_total']}}}{{{fill_leaf['nnz_orig']}}} = 1.00\times",
            font_size=28, color=ManimColor("#4ADE80"),
        ).next_to(b_leaf, DOWN, buff=0.14)

        eq_fill = VGroup(
            MathTex(r"\mathrm{Fill}", font_size=34, color=ManimColor("#FF6B5B")),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex(r"\frac{\mathrm{nnz}(L+U)}{\mathrm{nnz}(A)}", font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.30)

        # Beat 0 & 1: Headline + exact 4x4 sparse matrix on right + dense vs CSR memory scaling
        self.play_for_beat(0, FadeIn(headline), FadeIn(demo_mat_grp), total_beats=11, frac=1.00)
        self.play_for_beat(1, Write(eq_mem), Indicate(zero_cells, color=ManimColor("#FF6B5B")), total_beats=11, frac=1.00)

        # Beat 2: Build CSR val array while highlighting all nonzeros in the 4x4 matrix
        self.play_for_beat(2, FadeIn(csr_val), Indicate(all_nz, color=self.accent()), total_beats=11, frac=1.00)

        # Beat 3: Build column-aligned col_idx & row_ptr arrays while highlighting Row 0 and Row 1 nonzeros!
        self.play_for_beat(3, FadeIn(csr_col), FadeIn(csr_ptr), Indicate(row_nz[0], color=self.highlight()), total_beats=11, frac=0.58)
        self.play_for_beat(3, Indicate(row_nz[1], color=ManimColor("#4ADE80")), Indicate(csr_ptr[1][1], color=ManimColor("#4ADE80")), total_beats=11, frac=1.00)

        # Beat 4: Highlight O(nnz + n) drop & Row 2 (CSR), then Column 1 sweep for CSC!
        self.play_for_beat(4, Indicate(eq_mem, color=ManimColor("#4ADE80")), Indicate(row_nz[2], color=self.accent()), total_beats=11, frac=0.52)
        self.play_for_beat(4, Indicate(col_nz[1], color=self.highlight()), total_beats=11, frac=1.00)

        # Beat 5 & 6: Exact SpMV arithmetic intensity I_SpMV <= 2 nnz / (12 nnz + 20 n) < 0.17 + Row 3 highlight
        self.play_for_beat(5, Write(eq_int), Indicate(row_nz[3], color=self.highlight()), total_beats=11, frac=1.00)
        self.play_for_beat(6, Indicate(eq_int, color=self.highlight()), Indicate(csr_box, color=self.accent(), scale_factor=1.02), total_beats=11, frac=1.00)

        # Beat 7: Swap right 4x4 demo matrix cleanly -> 8x8 hub-first arrow matrix
        self.play_for_beat(7, FadeOut(demo_mat_grp), total_beats=11, frac=0.35)
        self.play_for_beat(7, FadeIn(b_hub), FadeIn(orig_hub), FadeIn(hub_hdr), total_beats=11, frac=1.00)

        # Beat 8: Swap bottom equation cleanly -> clique rule fill-in equation
        self.play_for_beat(8, FadeOut(eq_int), total_beats=11, frac=0.35)
        self.play_for_beat(8, Write(eq_fill), Indicate(orig_hub, color=self.accent(), scale_factor=1.02), total_beats=11, frac=1.00)

        # Beat 9: Hub elimination floods coral fill-in squares
        self.play_for_beat(9, FadeIn(new_hub), Write(hub_stat), total_beats=11, frac=1.00)

        # Beat 10: Swap left CSR -> leaf-first zero-fill comparison, then smooth fade out into Reordering (s05)
        self.play_for_beat(10, FadeOut(csr_box), FadeOut(eq_mem), total_beats=11, frac=0.18)
        self.play_for_beat(
            10,
            FadeIn(b_leaf), FadeIn(orig_leaf), FadeIn(leaf_hdr), Write(leaf_stat),
            total_beats=11, frac=0.58,
        )
        self.fade_out_at_end(
            FadeOut(headline),
            FadeOut(b_leaf), FadeOut(orig_leaf), FadeOut(leaf_hdr), FadeOut(leaf_stat),
            FadeOut(b_hub), FadeOut(orig_hub), FadeOut(new_hub), FadeOut(hub_hdr), FadeOut(hub_stat),
            FadeOut(eq_fill),
        )


# ---------------------------------------------------------------------------
# Scene 05: Fill-Reducing Reorderings (Natural vs RCM vs Nested Dissection) (11 beats)
# ---------------------------------------------------------------------------

class FillReducingReorderingScene(SciVidScene):
    scene_id = "s05_fill_reducing_reordering"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            DOWN, FadeIn, FadeOut, Indicate, ManimColor, MathTex, RIGHT, UP, VGroup, Write,
        )

        headline = self.make_text("Graph orderings shrink sparse elimination fill")
        headline.to_edge(UP, buff=0.36)

        # Real 7x4 2D Poisson mesh (n = 28): Natural vs RCM vs Nested Dissection
        A_nat = poisson_2d_matrix(7, 4)
        p_rcm = rcm_ordering(A_nat)
        p_nd = nested_dissection_2d_ordering(7, 4)
        A_rcm = permute_matrix(A_nat, p_rcm)
        A_nd = permute_matrix(A_nat, p_nd)

        f_nat = symbolic_lu_fillin(A_nat)
        f_rcm = symbolic_lu_fillin(A_rcm)
        f_nd = symbolic_lu_fillin(A_nd)

        bw_nat = half_bandwidth(A_nat)
        bw_rcm = half_bandwidth(A_rcm)

        # Three side-by-side sparsity-plus-fill panels
        b1, o1, n1 = _make_sparsity_grid(self, f_nat["orig"], f_nat["new_fill"], center=(-4.35, 0.25, 0.0), box_side=3.15)
        t1 = self.make_text("Natural Order", color=self.accent_alt()).scale(0.76).next_to(b1, UP, buff=0.14)
        s1 = MathTex(rf"\beta={bw_nat},\;\mathrm{{nnz}}={f_nat['nnz_total']}", font_size=24, color=self.accent_alt()).next_to(b1, DOWN, buff=0.14)

        b2, o2, n2 = _make_sparsity_grid(self, f_rcm["orig"], f_rcm["new_fill"], center=(0.0, 0.25, 0.0), box_side=3.15, col_orig="#58C4DD", col_fill="#F7C948")
        t2 = self.make_text("RCM Order", color=self.highlight()).scale(0.76).next_to(b2, UP, buff=0.14)
        s2 = MathTex(rf"\beta={bw_rcm},\;\mathrm{{nnz}}={f_rcm['nnz_total']}", font_size=24, color=self.highlight()).next_to(b2, DOWN, buff=0.14)

        b3, o3, n3 = _make_sparsity_grid(self, f_nd["orig"], f_nd["new_fill"], center=(4.35, 0.25, 0.0), box_side=3.15, col_orig="#4ADE80", col_fill="#58C4DD")
        t3 = self.make_text("Nested Dissection", color=ManimColor("#4ADE80")).scale(0.76).next_to(b3, UP, buff=0.14)
        s3 = MathTex(rf"\mathrm{{nnz}}={f_nd['nnz_total']}\;(\text{{lowest}})", font_size=24, color=ManimColor("#4ADE80")).next_to(b3, DOWN, buff=0.14)

        eq_perm = VGroup(
            MathTex(r"(P A P^T)(P x)", font_size=34, color=self.accent()),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex(r"P b", font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.30)

        eq_3d = MathTex(
            r"\text{2D: }\mathcal{O}(n\log n)\text{ nnz} \quad\text{vs.}\quad \text{3D: }\mathcal{O}(n^{4/3})\text{ nnz},\;\mathcal{O}(n^2)\text{ flops}",
            font_size=28, color=self.accent_alt(),
        ).to_edge(DOWN, buff=0.30)

        # Beat 0 & 1: Headline + symmetric permutation equation
        self.play_for_beat(0, FadeIn(headline), total_beats=11, frac=1.00)
        self.play_for_beat(1, Write(eq_perm), total_beats=11, frac=1.00)

        # Beat 2: Show natural ordering original pattern
        self.play_for_beat(2, FadeIn(b1), FadeIn(o1), FadeIn(t1), total_beats=11, frac=1.00)

        # Beat 3 & 4: Flood fill-in inside natural band + bandwidth beta readout
        self.play_for_beat(3, FadeIn(n1), Write(s1), total_beats=11, frac=1.00)
        self.play_for_beat(4, Indicate(s1, color=self.accent_alt()), total_beats=11, frac=1.00)

        # Beat 5 & 6: RCM ordering narrowing band toward diagonal
        self.play_for_beat(5, FadeIn(b2), FadeIn(o2), FadeIn(t2), total_beats=11, frac=1.00)
        self.play_for_beat(6, FadeIn(n2), Write(s2), total_beats=11, frac=1.00)

        # Beat 7 & 8: Nested Dissection recursive separator tree ordering with lowest fill!
        self.play_for_beat(7, FadeIn(b3), FadeIn(o3), FadeIn(t3), total_beats=11, frac=1.00)
        self.play_for_beat(8, FadeIn(n3), Write(s3), total_beats=11, frac=1.00)

        # Beat 9: Swap bottom equation cleanly (fade out eq_perm at frac=0.35, write 2D vs 3D scaling at frac=1.00)
        self.play_for_beat(9, FadeOut(eq_perm), total_beats=11, frac=0.35)
        self.play_for_beat(9, Write(eq_3d), total_beats=11, frac=1.00)

        # Beat 10: Smooth handoff into Part II (Stationary Smoothers)
        self.fade_out_at_end(
            FadeOut(headline),
            FadeOut(b1), FadeOut(o1), FadeOut(n1), FadeOut(t1), FadeOut(s1),
            FadeOut(b2), FadeOut(o2), FadeOut(n2), FadeOut(t2), FadeOut(s2),
            FadeOut(b3), FadeOut(o3), FadeOut(n3), FadeOut(t3), FadeOut(s3),
            FadeOut(eq_3d),
        )
