"""Part III Manim scenes (s11 through s15): ILU/ICC, 3D Multigrid V-Cycle,
Additive Schwarz Domain Decomposition, PETSc Composer, and 4-Stage Roadmap."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from ls_solvers import (
    _frame_axes,
    _legend_entry,
    _make_cube_wireframe,
    _make_plot_axes,
    _make_sparsity_grid,
    _math_legend_entry,
    _vec_arrow3d,
    additive_schwarz_solve,
    gmres_arnoldi,
    ilu0_factor,
    ilu_apply,
    iluk_pattern,
    make_advection_diffusion_2d,
    multigrid_scaling_study,
    petsc_benchmark_suite,
    poisson_2d_matrix,
)


# ---------------------------------------------------------------------------
# Scene 11: Incomplete LU ILU(0)/ILU(k) & Incomplete Cholesky ICC (11 beats)
# ---------------------------------------------------------------------------

class IluAndIccScene(SciVidScene):
    scene_id = "s11_ilu_and_icc"
    default_duration_s = 84.0

    def construct(self):
        from manim import (
            Axes, Create, DOWN, FadeIn, FadeOut, Indicate, LEFT, ManimColor,
            MathTex, RIGHT, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Incomplete factors keep sparsity and slash steps")
        headline.to_edge(UP, buff=0.36)

        # Real 4x4 Poisson sparsity (n = 16) for crisp ILU(0) vs ILU(1) fill patterns
        A_pat = poisson_2d_matrix(4, 4)
        p0 = iluk_pattern(A_pat, level_cap=0)
        p1 = iluk_pattern(A_pat, level_cap=1)
        extra_1 = p1 & (~p0)

        b_p0, o_p0, _ = _make_sparsity_grid(self, p0, None, center=(-4.35, 0.30, 0.0), box_side=2.85, col_orig="#58C4DD")
        t_p0 = self.make_text("A and ILU(0)", color=self.accent()).scale(0.74).next_to(b_p0, UP, buff=0.14)

        b_p1, o_p1, f_p1 = _make_sparsity_grid(self, p0, extra_1, center=(-1.05, 0.30, 0.0), box_side=2.85, col_orig="#58C4DD", col_fill="#F7C948")
        t_p1 = self.make_text("ILU(1) Level-1 Fill", color=self.highlight()).scale(0.74).next_to(b_p1, UP, buff=0.14)

        # Right framed plot: Real GMRES convergence on 2D advection-diffusion (Bare vs Jacobi vs ILU(0))
        A_ad = make_advection_diffusion_2d(7, 7, peclet=4.5)
        rng = np.random.default_rng(21)
        b_ad = rng.standard_normal(A_ad.shape[0])
        diag_inv = 1.0 / np.diag(A_ad)
        ilu = ilu0_factor(A_ad)
        g_bare = gmres_arnoldi(A_ad, b_ad, restart=20, tol=1e-9, max_iter=45)
        g_jac = gmres_arnoldi(A_ad, b_ad, restart=20, M_inv=lambda v: diag_inv * v, side="right", tol=1e-9, max_iter=45)
        g_ilu = gmres_arnoldi(A_ad, b_ad, restart=20, M_inv=lambda v: ilu_apply(ilu, v), side="right", tol=1e-9, max_iter=45)

        ax = Axes(
            x_range=[0.0, 42.0, 10.0], y_range=[-10.0, 0.8, 2.0],
            x_length=5.1, y_length=3.3,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False},
        ).move_to([3.55, 0.30, 0.0])
        fr = _frame_axes(self, ax, (0.0, 42.0), (-10.0, 0.8), 2.1)
        x_lab = MathTex(r"\text{GMRES iter } k", font_size=26, color=self.ink()).next_to(fr, DOWN, buff=0.14)
        y_lab = MathTex(r"\log_{10}\|r_k\|/\|b\|", font_size=26, color=self.ink()).next_to(fr, UP, buff=0.12)

        def log_curve(arr, col, sw=4.0):
            pts = [ax.c2p(float(k), max(-9.8, min(0.6, math.log10(max(float(v), 1e-11)))))
                   for k, v in enumerate(arr[:43])]
            return VMobject(color=col, stroke_width=sw).set_points_as_corners(pts)

        c_bare = log_curve(g_bare["rel_res"], self.accent_alt(), 3.6)
        c_jac = log_curve(g_jac["rel_res"], self.highlight(), 3.6)
        c_ilu = log_curve(g_ilu["rel_res"], ManimColor("#4ADE80"), 4.4)

        lbl_bare = MathTex(r"\text{None}", font_size=23, color=self.accent_alt()).move_to(ax.c2p(35.0, -1.6))
        lbl_jac = MathTex(r"\text{Jacobi}", font_size=23, color=self.highlight()).move_to(ax.c2p(32.0, -4.4))
        lbl_ilu = MathTex(r"\text{ILU(0)}", font_size=24, color=ManimColor("#4ADE80")).move_to(ax.c2p(14.0, -7.8))

        eq_ilu = VGroup(
            MathTex("A", font_size=34, color=self.accent()),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex(r"\tilde{L}\tilde{U} + R, \quad \ell(i,j) \le k", font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.30)

        eq_lev = MathTex(
            r"\ell(i,j) \leftarrow \min\!\bigl(\ell(i,j),\;\ell(i,m)+\ell(m,j)+1\bigr)",
            font_size=30, color=self.accent(),
        ).to_edge(DOWN, buff=0.30)

        # Beat 0 & 1: Headline + ILU split A = L_tilde U_tilde + R
        self.play_for_beat(0, FadeIn(headline), total_beats=11, frac=1.00)
        self.play_for_beat(1, Write(eq_ilu), total_beats=11, frac=1.00)

        # Beat 2: Zero-fill ILU(0) preserving exact sparsity of A
        self.play_for_beat(2, FadeIn(b_p0), FadeIn(o_p0), FadeIn(t_p0), total_beats=11, frac=1.00)

        # Beat 3 & 4: Swap bottom equation cleanly -> level-of-fill update rule + ILU(1) extra band
        self.play_for_beat(3, FadeOut(eq_ilu), total_beats=11, frac=0.35)
        self.play_for_beat(3, Write(eq_lev), total_beats=11, frac=1.00)
        self.play_for_beat(4, FadeIn(b_p1), FadeIn(o_p1), FadeIn(f_p1), FadeIn(t_p1), total_beats=11, frac=1.00)

        # Beat 5: Highlight gold level-1 fill band
        self.play_for_beat(5, Indicate(f_p1, color=self.highlight()), total_beats=11, frac=1.00)

        # Beat 6: ICC(0) symmetric positive definite note + reveal right GMRES plot frame
        icc_tag = MathTex(r"\text{SPD: ICC(0) } \tilde{L}\tilde{L}^T", font_size=26, color=ManimColor("#4ADE80")).move_to([-2.70, -1.65, 0.0])
        self.play_for_beat(6, Write(icc_tag), FadeIn(fr), FadeIn(x_lab), FadeIn(y_lab), total_beats=11, frac=1.00)

        # Beat 7 & 8: Plot Bare GMRES, Jacobi GMRES, and ILU(0) slashing iterations!
        self.play_for_beat(7, Create(c_bare), FadeIn(lbl_bare), Create(c_jac), FadeIn(lbl_jac), total_beats=11, frac=1.00)
        self.play_for_beat(8, Create(c_ilu), FadeIn(lbl_ilu), total_beats=11, frac=1.00)

        # Beat 9: Highlight ILU(0) speed win while noting mesh-size limit
        self.play_for_beat(9, Indicate(c_ilu, color=ManimColor("#4ADE80"), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 10: Smooth handoff into 3D Multigrid V-Cycle (s12)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(b_p0), FadeOut(o_p0), FadeOut(t_p0),
            FadeOut(b_p1), FadeOut(o_p1), FadeOut(f_p1), FadeOut(t_p1),
            FadeOut(icc_tag), FadeOut(fr), FadeOut(x_lab), FadeOut(y_lab),
            FadeOut(c_bare), FadeOut(c_jac), FadeOut(c_ilu),
            FadeOut(lbl_bare), FadeOut(lbl_jac), FadeOut(lbl_ilu),
            FadeOut(eq_lev),
        )


# ---------------------------------------------------------------------------
# Scene 12: 3D Multigrid V-Cycle Hierarchy in 1:1:1 Cube (12 beats)
# ---------------------------------------------------------------------------

class MultigridVcycleScene(SciVid3DScene):
    scene_id = "s12_multigrid_vcycle_3d"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            Axes, Create, DEGREES, DOWN, FadeIn, FadeOut, Indicate, Line,
            ManimColor, MathTex, OUT, RIGHT, Rotate, UP, VGroup, VMobject,
        )

        self.set_camera_orientation(phi=62 * DEGREES, theta=-48 * DEGREES)

        headline = self.make_text("Multigrid mixes fine and coarse grid solves")
        headline.to_edge(UP, buff=0.36)

        cx, cy, cz = -1.75, 0.0, 0.0
        side = 3.10
        half = 0.5 * side
        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.4)

        def make_grid_layer(n_cells, z_level, col, sw=1.8):
            grp = VGroup()
            c_m = ManimColor(col)
            span = side * 0.78
            x0, y0 = cx - 0.5 * span, cy - 0.5 * span
            step = span / float(n_cells)
            for i in range(n_cells + 1):
                u = i * step
                grp.add(Line([x0 + u, y0, z_level], [x0 + u, y0 + span, z_level], color=c_m, stroke_width=sw))
                grp.add(Line([x0, y0 + u, z_level], [x0 + span, y0 + u, z_level], color=c_m, stroke_width=sw))
            return grp

        z_fine = cz - half * 0.68
        z_mid = cz
        z_coarse = cz + half * 0.68

        g_fine = make_grid_layer(8, z_fine, "#58C4DD", sw=1.5)
        g_mid = make_grid_layer(4, z_mid, "#F7C948", sw=2.1)
        g_coarse = make_grid_layer(2, z_coarse, "#4ADE80", sw=2.8)

        # Restriction arrows R (fine -> mid -> coarse, left edge) via fast vector 3D arrows!
        arr_r1 = _vec_arrow3d([cx - 0.88, cy - 0.82, z_fine + 0.08], [cx - 0.88, cy - 0.82, z_mid - 0.08], color=self.accent_alt(), stroke_width=4.4)
        arr_r2 = _vec_arrow3d([cx - 0.88, cy - 0.82, z_mid + 0.08], [cx - 0.88, cy - 0.82, z_coarse - 0.08], color=self.accent_alt(), stroke_width=4.4)
        rest_arrows = VGroup(arr_r1, arr_r2)

        # Prolongation arrows P (coarse -> mid -> fine, right edge) via fast vector 3D arrows!
        arr_p1 = _vec_arrow3d([cx + 0.88, cy + 0.82, z_coarse - 0.08], [cx + 0.88, cy + 0.82, z_mid + 0.08], color=ManimColor("#4ADE80"), stroke_width=4.4)
        arr_p2 = _vec_arrow3d([cx + 0.88, cy + 0.82, z_mid - 0.08], [cx + 0.88, cy + 0.82, z_fine + 0.08], color=ManimColor("#4ADE80"), stroke_width=4.4)
        prol_arrows = VGroup(arr_p1, arr_p2)

        # Right fixed-in-frame scaling plot from real multigrid_scaling_study!
        study = multigrid_scaling_study(sizes=(15, 31, 63, 127, 255), tol=1e-8)
        ln = np.log2(study["sizes"] + 1)  # 4, 5, 6, 7, 8
        y_top = max(float(np.max(study["cg_iters"])) * 1.12, 40.0)
        ax_r = Axes(
            x_range=[3.6, 8.4, 1.0], y_range=[0.0, y_top, 20.0],
            x_length=4.7, y_length=2.35,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False},
        ).move_to([3.65, 0.25, 0.0])
        fr_r = _frame_axes(self, ax_r, (3.6, 8.4), (0.0, y_top), 1.9)
        c_cg = VMobject(color=self.accent_alt(), stroke_width=3.8).set_points_as_corners(
            [ax_r.c2p(float(x), float(y)) for x, y in zip(ln, study["cg_iters"])]
        )
        c_mg = VMobject(color=ManimColor("#4ADE80"), stroke_width=4.2).set_points_as_corners(
            [ax_r.c2p(float(x), float(y)) for x, y in zip(ln, study["mg_iters"])]
        )
        r_hdr = MathTex(r"\text{Iterations vs. Grid Size } n", font_size=26, color=self.ink()).next_to(fr_r, UP, buff=0.10)
        cg_tag = MathTex(r"\text{CG: }\mathcal{O}(\sqrt{\kappa})", font_size=24, color=self.accent_alt()).move_to(ax_r.c2p(6.4, y_top * 0.78))
        mg_tag = MathTex(r"\text{V-Cycle: }\mathcal{O}(1)\text{ iters}", font_size=24, color=ManimColor("#4ADE80")).move_to(ax_r.c2p(6.2, y_top * 0.24))

        eq_gal = VGroup(
            MathTex("A_c", font_size=32, color=self.highlight()),
            MathTex("=", font_size=32, color=self.ink()),
            MathTex("R A P", font_size=32, color=self.accent()),
        ).arrange(RIGHT, buff=0.22).move_to([3.65, 2.10, 0.0])

        eq_work = MathTex(r"W_{\mathrm{V}} \le \frac{W_0}{1 - c} = \mathcal{O}(n)", font_size=30, color=ManimColor("#4ADE80")).move_to([3.65, -1.50, 0.0])
        eq_vc = MathTex(r"r_c = R(b - Ax), \quad A_c e_c = r_c, \quad x \leftarrow x + P e_c", font_size=32, color=self.ink()).to_edge(DOWN, buff=0.30)

        # Strict 3D HUD stroke vs text separation!
        stroke_hud = [fr_r, c_cg, c_mg]
        text_hud = [headline, r_hdr, cg_tag, mg_tag, eq_gal, eq_work, eq_vc]
        self.add_fixed_in_frame_mobjects(*stroke_hud, *text_hud)
        for m in stroke_hud:
            m.set_fill(opacity=0.0)
            m.set_stroke(opacity=0.0)
        for m in text_hud:
            m.set_opacity(0.0)

        # Beat 0 & 1: Headline + 1:1:1 cube + fine grid layer
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(cube), total_beats=12, frac=1.00)
        self.play_for_beat(1, Create(g_fine), total_beats=12, frac=1.00)

        # Beat 2 & 3: Add medium & coarse grid levels + gentle 3D turn
        self.play_for_beat(2, Create(g_mid), Create(g_coarse), total_beats=12, frac=1.00)
        world_grp = VGroup(cube, g_fine, g_mid, g_coarse)
        self.play_for_beat(3, Rotate(world_grp, angle=0.32, axis=OUT, about_point=np.array([cx, cy, cz])), total_beats=12, frac=1.00)

        # Beat 4: Restriction arrows R upward + V-cycle bottom equation
        rest_arrows.rotate(0.32, axis=OUT, about_point=np.array([cx, cy, cz]))
        prol_arrows.rotate(0.32, axis=OUT, about_point=np.array([cx, cy, cz]))
        self.play_for_beat(4, FadeIn(rest_arrows), eq_vc.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        world_grp.add(rest_arrows)

        # Beat 5 & 6: Galerkin coarse matrix A_c = R A P + coarse solve highlight
        self.play_for_beat(5, eq_gal.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(6, Indicate(g_coarse, color=ManimColor("#4ADE80")), total_beats=12, frac=1.00)

        # Beat 7 & 8: Prolongation arrows P back down + rotate 3D V-cycle cube
        self.play_for_beat(7, FadeIn(prol_arrows), total_beats=12, frac=1.00)
        world_grp.add(prol_arrows)
        self.play_for_beat(8, Rotate(world_grp, angle=0.45, axis=OUT, about_point=np.array([cx, cy, cz])), total_beats=12, frac=1.00)

        # Beat 9: Work bound W_V = O(n)
        self.play_for_beat(9, eq_work.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 10: Reveal right scaling chart proving flat mesh-independent V-cycle iterations!
        self.play_for_beat(
            10,
            fr_r.animate.set_stroke(opacity=1.0),
            c_cg.animate.set_stroke(opacity=1.0),
            c_mg.animate.set_stroke(opacity=1.0),
            r_hdr.animate.set_opacity(1.0),
            cg_tag.animate.set_opacity(1.0),
            mg_tag.animate.set_opacity(1.0),
            total_beats=12, frac=1.00,
        )

        # Beat 11: Smooth fade out into Additive Schwarz (s13)
        self.fade_out_at_end(
            FadeOut(world_grp),
            *[m.animate.set_stroke(opacity=0.0) for m in stroke_hud],
            *[m.animate.set_opacity(0.0) for m in text_hud],
        )


# ---------------------------------------------------------------------------
# Scene 13: Additive Schwarz (ASM) Overlapping Subdomains & Coarse Coupling (11 beats)
# ---------------------------------------------------------------------------

class AdditiveSchwarzScene(SciVidScene):
    scene_id = "s13_additive_schwarz_domain"
    default_duration_s = 86.0

    def construct(self):
        from manim import (
            Axes, Create, DashedVMobject, DOWN, FadeIn, FadeOut, Indicate, LEFT,
            ManimColor, MathTex, Rectangle, RIGHT, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Overlapping blocks scale across parallel processors")
        headline.to_edge(UP, buff=0.36)

        # Real 2D Additive Schwarz comparison: Block Jacobi (overlap=0) vs ASM (overlap=2) vs 2-Level ASM
        res_bj = additive_schwarz_solve(nx=15, ny=15, px=4, py=4, overlap=0, coarse=False, tol=1e-8)
        res_ov = additive_schwarz_solve(nx=15, ny=15, px=4, py=4, overlap=2, coarse=False, tol=1e-8)
        res_2l = additive_schwarz_solve(nx=15, ny=15, px=4, py=4, overlap=2, coarse=True, tol=1e-8)

        # Left-top: 2x2 overlapping subdomain boxes Omega_1..Omega_4
        base_w, base_h = 2.35, 1.50
        ov_pad = 0.24
        centers_2x2 = [(-3.80, 1.10, 0.0), (-1.45, 1.10, 0.0), (-3.80, -0.40, 0.0), (-1.45, -0.40, 0.0)]
        cols_s = [self.accent(), self.highlight(), ManimColor("#4ADE80"), self.accent_alt()]
        base_boxes = VGroup()
        ov_boxes = VGroup()
        sub_lbls = VGroup()
        for idx, (pos, col) in enumerate(zip(centers_2x2, cols_s)):
            b = Rectangle(width=base_w - 0.06, height=base_h - 0.06, stroke_color=col, stroke_width=2.2, fill_color=col, fill_opacity=0.16).move_to(pos)
            ov = DashedVMobject(
                Rectangle(width=base_w + 2 * ov_pad, height=base_h + 2 * ov_pad, stroke_color=col, stroke_width=2.4, fill_opacity=0.0).move_to(pos),
                num_dashes=28,
            )
            lbl = MathTex(rf"\Omega_{idx+1}", font_size=30, color=col).move_to(pos)
            base_boxes.add(b)
            ov_boxes.add(ov)
            sub_lbls.add(lbl)

        halo_tag = MathTex(r"\text{Width } H, \quad \text{Halo } \delta", font_size=26, color=self.highlight()).move_to([-2.62, -1.68, 0.0])

        # Right framed plot: Real convergence curves (Block Jacobi vs ASM vs 2-Level ASM)!
        ax = Axes(
            x_range=[0.0, 32.0, 8.0], y_range=[-9.2, 0.6, 2.0],
            x_length=5.3, y_length=3.5,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False},
        ).move_to([3.35, 0.30, 0.0])
        fr = _frame_axes(self, ax, (0.0, 32.0), (-9.2, 0.6), 2.1)
        x_lab = MathTex(r"\text{PCG iter } k", font_size=28, color=self.ink()).next_to(fr, DOWN, buff=0.14)
        y_lab = MathTex(r"\log_{10}\|r_k\|/\|b\|", font_size=26, color=self.ink()).next_to(fr, UP, buff=0.12)

        def log_curve(arr, col, sw=4.0):
            pts = [ax.c2p(float(k), max(-9.0, min(0.4, math.log10(max(float(v), 1e-10)))))
                   for k, v in enumerate(arr[:33])]
            return VMobject(color=col, stroke_width=sw).set_points_as_corners(pts)

        c_bj = log_curve(res_bj["rel_res"], self.accent_alt(), 3.6)
        c_ov = log_curve(res_ov["rel_res"], self.highlight(), 3.8)
        c_2l = log_curve(res_2l["rel_res"], ManimColor("#4ADE80"), 4.4)

        l_bj = MathTex(r"\delta=0\text{ (BJacobi)}", font_size=22, color=self.accent_alt()).move_to(ax.c2p(23.5, -1.6))
        l_ov = MathTex(r"\delta>0\text{ (1-lvl ASM)}", font_size=22, color=self.highlight()).move_to(ax.c2p(22.0, -4.6))
        l_2l = MathTex(r"\text{2-lvl ASM}", font_size=23, color=ManimColor("#4ADE80")).move_to(ax.c2p(12.5, -7.8))

        eq_asm = VGroup(
            MathTex(r"M_{\mathrm{ASM}}^{-1}", font_size=34, color=self.accent()),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex(r"\sum_{s=1}^{P} R_s^T A_s^{-1} R_s", font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.28)

        eq_kap = MathTex(
            r"\kappa\bigl(M_{\mathrm{ASM},2}^{-1}A\bigr) \le C\left(1 + \frac{H}{\delta}\right)",
            font_size=34, color=ManimColor("#4ADE80"),
        ).to_edge(DOWN, buff=0.28)

        # Beat 0 & 1: Headline + 4 disjoint subdomains (Block Jacobi)
        self.play_for_beat(0, FadeIn(headline), FadeIn(base_boxes), FadeIn(sub_lbls), total_beats=11, frac=1.00)
        self.play_for_beat(1, FadeIn(fr), FadeIn(x_lab), FadeIn(y_lab), Create(c_bj), FadeIn(l_bj), total_beats=11, frac=1.00)

        # Beat 2: Expand dashed overlap halos delta across seams!
        self.play_for_beat(2, Create(ov_boxes), FadeIn(halo_tag), total_beats=11, frac=1.00)

        # Beat 3, 4 & 5: Local restriction R_s, parallel solves A_s^{-1}, global ASM sum
        self.play_for_beat(3, Indicate(ov_boxes[0], color=self.accent()), total_beats=11, frac=1.00)
        self.play_for_beat(4, Indicate(base_boxes, color=self.highlight()), total_beats=11, frac=1.00)
        self.play_for_beat(5, Write(eq_asm), total_beats=11, frac=1.00)

        # Beat 6: Plot 1-level overlapping ASM curve beating Block Jacobi!
        self.play_for_beat(6, Create(c_ov), FadeIn(l_ov), total_beats=11, frac=1.00)

        # Beat 7 & 8: Add coarse space -> plot 2-level ASM curve + swap bottom equation cleanly!
        self.play_for_beat(7, Create(c_2l), FadeIn(l_2l), total_beats=11, frac=1.00)
        self.play_for_beat(8, FadeOut(eq_asm), total_beats=11, frac=0.35)
        self.play_for_beat(8, Write(eq_kap), total_beats=11, frac=1.00)

        # Beat 9: Highlight two-level mesh/processor scaling bound
        self.play_for_beat(9, Indicate(eq_kap, color=ManimColor("#4ADE80")), total_beats=11, frac=1.00)

        # Beat 10: Smooth handoff into PETSc Composer (s14)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(base_boxes), FadeOut(ov_boxes), FadeOut(sub_lbls), FadeOut(halo_tag),
            FadeOut(fr), FadeOut(x_lab), FadeOut(y_lab),
            FadeOut(c_bj), FadeOut(c_ov), FadeOut(c_2l), FadeOut(l_bj), FadeOut(l_ov), FadeOut(l_2l),
            FadeOut(eq_kap),
        )


# ---------------------------------------------------------------------------
# Scene 14: PETSc Composer (Mat + KSP + PC) & Benchmark Iteration Bars (11 beats)
# ---------------------------------------------------------------------------

class PetscComposerTradeoffsScene(SciVidScene):
    scene_id = "s14_petsc_composer_tradeoffs"
    default_duration_s = 82.0

    def construct(self):
        from manim import (
            Axes, DOWN, FadeIn, FadeOut, Indicate, LEFT, ManimColor, MathTex,
            Rectangle, RIGHT, RoundedRectangle, UP, VGroup, Write,
        )

        headline = self.make_text("Match outer Krylov methods to inner preconditioners")
        headline.to_edge(UP, buff=0.36)

        # Top architecture boxes: Mat -> KSP -> PC
        def pill(title, sub, col, x_pos):
            box = RoundedRectangle(
                corner_radius=0.12, width=3.15, height=1.12,
                fill_color=ManimColor("#141C2B"), fill_opacity=0.95,
                stroke_color=col, stroke_width=2.4,
            ).move_to([x_pos, 1.85, 0.0])
            t1 = MathTex(title, font_size=30, color=col).move_to([x_pos, 2.04, 0.0])
            t2 = self.make_text(sub, color=self.ink()).scale(0.58).move_to([x_pos, 1.56, 0.0])
            return VGroup(box, t1, t2)

        p_mat = pill(r"\texttt{Mat}", "Matrix Structure", self.accent(), -4.10)
        p_ksp = pill(r"\texttt{KSP}", "Outer Krylov Loop", self.highlight(), 0.0)
        p_pc = pill(r"\texttt{PC}", "Inner Preconditioner", ManimColor("#4ADE80"), 4.10)
        arr_1 = MathTex(r"\longrightarrow", font_size=34, color=self.ink()).move_to([-2.05, 1.85, 0.0])
        arr_2 = MathTex(r"\longrightarrow", font_size=34, color=self.ink()).move_to([2.05, 1.85, 0.0])

        # Real computed iteration counts across all 3 PDE classes!
        bench = petsc_benchmark_suite()
        y_cap = max(bench["spd_bare"], bench["saddle_bare"], bench["nonsym_bare"]) * 1.18

        ax = Axes(
            x_range=[0.0, 3.0, 1.0], y_range=[0.0, y_cap, 10.0],
            x_length=5.8, y_length=3.10,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False},
        ).move_to([-2.05, -0.82, 0.0])
        fr = _frame_axes(self, ax, (0.0, 3.0), (0.0, y_cap), 2.1)
        y_lab = MathTex(r"\text{Iterations}", font_size=26, color=self.ink()).next_to(fr, UP, buff=0.08)

        def make_bar_pair(slot_x, v_bare, v_pc, lbl_txt):
            w_bar = 0.56
            b_y0 = ax.c2p(slot_x, 0.0)[1]
            h_bare = max(0.08, ax.c2p(slot_x, float(v_bare))[1] - b_y0)
            h_pc = max(0.08, ax.c2p(slot_x, float(v_pc))[1] - b_y0)
            x_c = ax.c2p(slot_x, 0.0)[0]
            r_bare = Rectangle(width=w_bar, height=h_bare, fill_color=self.accent_alt(), fill_opacity=0.82, stroke_color=self.ink(), stroke_width=1.2).move_to([x_c - 0.34, b_y0 + 0.5 * h_bare, 0.0])
            r_pc = Rectangle(width=w_bar, height=h_pc, fill_color=ManimColor("#4ADE80"), fill_opacity=0.88, stroke_color=self.ink(), stroke_width=1.2).move_to([x_c + 0.34, b_y0 + 0.5 * h_pc, 0.0])
            n_bare = MathTex(str(int(v_bare)), font_size=22, color=self.accent_alt()).next_to(r_bare, UP, buff=0.06)
            n_pc = MathTex(str(int(v_pc)), font_size=22, color=ManimColor("#4ADE80")).next_to(r_pc, UP, buff=0.06)
            cap = self.make_text(lbl_txt, color=self.ink()).scale(0.60).move_to([x_c, b_y0 - 0.28, 0.0])
            return VGroup(r_bare, n_bare, r_pc, n_pc, cap)

        bars_spd = make_bar_pair(0.55, bench["spd_bare"], bench["spd_pc"], "SPD")
        bars_sad = make_bar_pair(1.50, bench["saddle_bare"], bench["saddle_pc"], "Saddle")
        bars_ns = make_bar_pair(2.45, bench["nonsym_bare"], bench["nonsym_pc"], "Nonsym")

        # Right-bottom recipe cards for the 3 matrix classes
        rec_spd = MathTex(r"\text{SPD: }\texttt{cg} + \texttt{icc / gamg}", font_size=26, color=ManimColor("#4ADE80")).move_to([3.70, 0.10, 0.0])
        rec_sad = MathTex(r"\text{Saddle: }\texttt{minres} + \text{SPD }\texttt{pc}", font_size=26, color=self.accent()).move_to([3.70, -0.68, 0.0])
        rec_ns = MathTex(r"\text{Nonsym: }\texttt{gmres} + \texttt{ilu / asm}", font_size=26, color=self.highlight()).move_to([3.70, -1.46, 0.0])

        leg_bare = _legend_entry(self, "Bare Krylov", self.accent_alt()).scale(0.70).move_to([3.70, -2.30, 0.0])
        leg_pc = _legend_entry(self, "Preconditioned", ManimColor("#4ADE80")).scale(0.70).next_to(leg_bare, DOWN, buff=0.14, aligned_edge=LEFT)

        # Beat 0 & 1: Headline + Mat -> KSP -> PC architecture
        self.play_for_beat(0, FadeIn(headline), FadeIn(p_mat), FadeIn(arr_1), FadeIn(p_ksp), FadeIn(arr_2), FadeIn(p_pc), total_beats=11, frac=1.00)
        self.play_for_beat(1, Indicate(p_ksp, color=self.highlight()), Indicate(p_pc, color=ManimColor("#4ADE80")), total_beats=11, frac=1.00)

        # Beat 2: Reveal benchmark frame
        self.play_for_beat(2, FadeIn(fr), FadeIn(y_lab), FadeIn(leg_bare), FadeIn(leg_pc), total_beats=11, frac=1.00)

        # Beat 3 & 4: SPD Poisson recipe + real CG vs CG+ICC bars!
        self.play_for_beat(3, Write(rec_spd), total_beats=11, frac=1.00)
        self.play_for_beat(4, FadeIn(bars_spd), total_beats=11, frac=1.00)

        # Beat 5 & 6: Saddle-point recipe + real MINRES bars!
        self.play_for_beat(5, Write(rec_sad), total_beats=11, frac=1.00)
        self.play_for_beat(6, FadeIn(bars_sad), total_beats=11, frac=1.00)

        # Beat 7 & 8: Nonsymmetric recipe + real GMRES vs GMRES+ILU bars!
        self.play_for_beat(7, Write(rec_ns), total_beats=11, frac=1.00)
        self.play_for_beat(8, FadeIn(bars_ns), total_beats=11, frac=1.00)

        # Beat 9: Indicate Mat -> recipe mapping
        self.play_for_beat(9, Indicate(p_mat, color=self.accent()), total_beats=11, frac=1.00)

        # Beat 10: Smooth handoff into 4-Stage Roadmap & Closing (s15)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(p_mat), FadeOut(p_ksp), FadeOut(p_pc), FadeOut(arr_1), FadeOut(arr_2),
            FadeOut(fr), FadeOut(y_lab), FadeOut(bars_spd), FadeOut(bars_sad), FadeOut(bars_ns),
            FadeOut(rec_spd), FadeOut(rec_sad), FadeOut(rec_ns), FadeOut(leg_bare), FadeOut(leg_pc),
        )


# ---------------------------------------------------------------------------
# Scene 15: Scaling Chart, 4-Stage Linear Solvers Roadmap & URL-Free Closing (10 beats)
# ---------------------------------------------------------------------------

class SolverRoadmapRecapScene(SciVidScene):
    scene_id = "s15_solver_roadmap_recap"
    default_duration_s = 74.0

    def construct(self):
        from manim import (
            Axes, Create, DOWN, FadeIn, FadeOut, Indicate, LEFT, ManimColor,
            MathTex, RoundedRectangle, UP, VGroup, VMobject,
        )

        headline = self.make_text("Four stages guide every linear solver choice")
        headline.to_edge(UP, buff=0.36)

        # Part A (Beats 0..1): Log-log asymptotic work scaling chart O(n^3) vs O(n^2) vs O(n^{4/3}) vs O(n)
        ax = Axes(
            x_range=[1.0, 6.0, 1.0], y_range=[1.0, 14.0, 3.0],
            x_length=6.6, y_length=3.8,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False},
        ).move_to([-2.05, -0.02, 0.0])
        fr = _frame_axes(self, ax, (1.0, 6.0), (1.0, 14.0), 2.1)
        x_lab = MathTex(r"\log_{10} n\;\;(\text{unknowns})", font_size=28, color=self.ink()).next_to(fr, DOWN, buff=0.14)
        y_lab = MathTex(r"\log_{10}\text{Flops}", font_size=28, color=self.ink()).next_to(fr, UP, buff=0.12)

        ns_log = np.linspace(1.0, 6.0, 40)

        def scale_curve(slope, offset, col, sw=4.0):
            pts = [ax.c2p(float(x), float(slope * x + offset)) for x in ns_log if 1.0 <= slope * x + offset <= 13.8]
            return VMobject(color=col, stroke_width=sw).set_points_as_corners(pts)

        c_dense = scale_curve(3.0, -0.2, self.accent_alt(), 4.0)
        c_sp3d = scale_curve(2.0, 0.3, self.highlight(), 3.8)
        c_kry = scale_curve(1.33, 0.8, self.accent(), 3.8)
        c_mg = scale_curve(1.0, 1.1, ManimColor("#4ADE80"), 4.4)

        legs = VGroup(
            _math_legend_entry(self, r"\text{Dense Direct }\mathcal{O}(n^3)", self.accent_alt(), font_size=26),
            _math_legend_entry(self, r"\text{Sparse 3D Direct }\mathcal{O}(n^2)", self.highlight(), font_size=26),
            _math_legend_entry(self, r"\text{Krylov }\mathcal{O}(n^{4/3})", self.accent(), font_size=26),
            _math_legend_entry(self, r"\text{Multigrid }\mathcal{O}(n)", ManimColor("#4ADE80"), font_size=26),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.30).move_to([3.95, 0.10, 0.0])

        # Beat 0 & 1: Headline + log-log scaling chart
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr), FadeIn(x_lab), FadeIn(y_lab), total_beats=10, frac=1.00)
        self.play_for_beat(1, Create(c_dense), Create(c_sp3d), Create(c_kry), Create(c_mg), FadeIn(legs), total_beats=10, frac=1.00)

        # Part B (Beats 2..9): Clean 4-Stage Linear Solvers Roadmap + URL-free closing card!
        stage_specs = [
            ("1. Conditioning & Direct", self.accent()),
            ("2. Sparse & Reordering", self.highlight()),
            ("3. Iterative & Krylov", self.accent_alt()),
            ("4. Precond. & PETSc", ManimColor("#4ADE80")),
        ]
        cards = VGroup()
        borders = []
        xs_c = [-3.15, 3.15]
        ys_c = [1.42, -0.18]
        for idx, (st_title, col) in enumerate(stage_specs):
            r = idx // 2
            c = idx % 2
            box = RoundedRectangle(
                corner_radius=0.14, width=5.80, height=1.26,
                fill_color=ManimColor("#161D2B"), fill_opacity=0.95,
                stroke_color=ManimColor("#3A4760"), stroke_width=2.0,
            ).move_to([xs_c[c], ys_c[r], 0.0])
            txt = self.make_text(st_title, color=col).scale(0.84).move_to(box.get_center())
            borders.append((box, col))
            cards.add(VGroup(box, txt))

        cta_box = RoundedRectangle(
            corner_radius=0.14, width=11.4, height=1.02,
            fill_color=ManimColor("#141E30"), fill_opacity=0.95,
            stroke_color=self.highlight(), stroke_width=2.6,
        ).move_to([0.0, -1.80, 0.0])
        cta_txt = self.make_text("Hands-on Linear Solvers Studio (20 Slides)", color=self.highlight()).scale(0.88).move_to(cta_box.get_center())
        footer = self.make_text("Hands-on studio and open-source code linked below", color=self.accent()).scale(0.88).move_to([0.0, -2.92, 0.0])

        # Beat 2: Swap chart -> 4-stage roadmap grid cleanly
        self.play_for_beat(
            2,
            FadeOut(fr), FadeOut(x_lab), FadeOut(y_lab),
            FadeOut(c_dense), FadeOut(c_sp3d), FadeOut(c_kry), FadeOut(c_mg), FadeOut(legs),
            FadeIn(cards),
            total_beats=10, frac=1.00,
        )

        # Beat 3: Highlight Stage 1
        self.play_for_beat(3, borders[0][0].animate.set_stroke(borders[0][1], width=3.8), total_beats=10, frac=1.00)

        # Beat 4: Highlight Stage 2
        self.play_for_beat(
            4,
            borders[0][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            borders[1][0].animate.set_stroke(borders[1][1], width=3.8),
            total_beats=10, frac=1.00,
        )

        # Beat 5: Highlight Stage 3
        self.play_for_beat(
            5,
            borders[1][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            borders[2][0].animate.set_stroke(borders[2][1], width=3.8),
            total_beats=10, frac=1.00,
        )

        # Beat 6: Highlight Stage 4
        self.play_for_beat(
            6,
            borders[2][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            borders[3][0].animate.set_stroke(borders[3][1], width=3.8),
            total_beats=10, frac=1.00,
        )

        # Beat 7: Reset Stage 4 & reveal gold Studio banner
        self.play_for_beat(
            7,
            borders[3][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            FadeIn(cta_box), FadeIn(cta_txt),
            total_beats=10, frac=1.00,
        )

        # Beat 8: Reveal clean URL-free footer pointing to links below
        self.play_for_beat(8, FadeIn(footer), total_beats=10, frac=1.00)

        # Beat 9: Calm hold through warm sign-off then smooth fade out
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(cards), FadeOut(cta_box), FadeOut(cta_txt), FadeOut(footer),
        )
