"""Part III Manim scenes (s11 through s15): FMM Quadtree & FFT Scaling, Stiff
Dipole Integration & Topological Zipping, 3D Free-Surface Image Forces & DDD-FEM,
Taylor/Orowan/Kocks-Mecking/Link-Length/Kroner-Nye Upscaling, and Multiscale Recap."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from ddd_solvers import (
    _frame_axes,
    _make_cube_wireframe,
    _make_plot_axes,
    _math_legend_entry,
    _vec_arrow3d,
    fmm_and_fft_scaling,
    fmm_quadtree_mac_demo,
    free_surface_and_dddfem,
    gliding_loop_3d,
    kocks_mecking_evolution,
    link_length_distributions,
    nye_gnd_ssd_cancellation,
    stiff_dipole_integration,
    taylor_and_orowan,
)


# ---------------------------------------------------------------------------
# Scene 11: Fast Multipole Quadtree (O(N)) vs. Direct O(N^2) & FFT (11 beats)
# ---------------------------------------------------------------------------

class FastMultipoleFftScene(SciVidScene):
    scene_id = "s11_fast_multipole_and_fft"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Arrow, Create, DashedVMobject, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, Line, ManimColor, MathTex, RIGHT, Square, UP,
            VGroup, VMobject, Write,
        )

        headline = self.make_text("Fast multipoles cut stress cost to linear time")
        headline.to_edge(UP, buff=0.34)

        # Left panel: 4x4 Quadtree MAC near/far partition computed by fmm_quadtree_mac_demo
        mac = fmm_quadtree_mac_demo(n_grid=4, target_cell=(1, 1), theta_mac=0.65)
        ng = mac["n_grid"]
        box_side = 3.55
        cell_w = box_side / ng
        cx0, cy0 = -3.45, 0.30
        x_lo = cx0 - 0.5 * box_side + 0.5 * cell_w
        y_lo = cy0 - 0.5 * box_side + 0.5 * cell_w

        grid_base = VGroup()
        near_grp = VGroup()
        far_grp = VGroup()
        tgt_box = None
        for ix in range(ng):
            for iy in range(ng):
                pos = [x_lo + ix * cell_w, y_lo + iy * cell_w, 0.0]
                base_sq = Square(side_length=cell_w, color=ManimColor("#4A5C78"), stroke_width=1.4, fill_opacity=0.0).move_to(pos)
                grid_base.add(base_sq)
                if (ix, iy) == mac["target"]:
                    tgt_box = Square(side_length=cell_w * 0.92, color=self.highlight(), stroke_width=3.2,
                                     fill_color=self.highlight(), fill_opacity=0.35).move_to(pos)
                elif (ix, iy) in mac["near_cells"]:
                    near_grp.add(Square(side_length=cell_w * 0.92, color=self.accent_alt(), stroke_width=1.8,
                                        fill_color=self.accent_alt(), fill_opacity=0.28).move_to(pos))
                else:
                    far_grp.add(Square(side_length=cell_w * 0.92, color=ManimColor("#4ADE80"), stroke_width=1.8,
                                       fill_color=ManimColor("#4ADE80"), fill_opacity=0.22).move_to(pos))

        qt_frame = Square(side_length=box_side + 0.04, color=self.ink(), stroke_width=2.1, fill_opacity=0.0).move_to([cx0, cy0, 0.0])
        qt_title = self.make_text("Quadtree Near / Far Split", color=self.ink()).scale(0.66).next_to(qt_frame, UP, buff=0.14)
        mac_lbl = MathTex(r"\text{Far cell: }\;s / r < \theta_{\mathrm{MAC}}", font_size=26, color=ManimColor("#4ADE80")).next_to(qt_frame, DOWN, buff=0.12)

        # Far-field multipole arrow from top-right far box to gold target box
        p_far = [x_lo + 3 * cell_w, y_lo + 3 * cell_w, 0.0]
        p_tgt = [x_lo + 1 * cell_w, y_lo + 1 * cell_w, 0.0]
        mp_arr = Arrow(p_far, p_tgt, buff=0.22, color=ManimColor("#4ADE80"), stroke_width=3.8)
        mp_dot = Dot(p_far, radius=0.09, color=ManimColor("#4ADE80"))

        # Right panel: Framed log10(ops) vs log10(N) scaling chart
        sc = fmm_and_fft_scaling()
        lN = np.log10(sc["N"])
        l_dir = np.log10(sc["direct_ops"])
        l_fmm = np.log10(sc["fmm_ops"])
        l_fft = np.log10(sc["fft_ops"])

        ax_r, _, fr_r = _make_plot_axes(
            self, center=(3.15, 0.30, 0.0), x_len=5.55, y_len=3.55,
            x_range=(1.8, 5.2, 1.0), y_range=(2.0, 8.6, 2.0),
        )
        xr_lab = MathTex(r"\log_{10} N\;\text{(segments)}", font_size=26, color=self.ink()).next_to(fr_r, DOWN, buff=0.10)
        yr_lab = MathTex(r"\log_{10}(\text{work})", font_size=26, color=self.ink()).next_to(fr_r, UP, buff=0.12)

        c_dir = VMobject(color=self.accent_alt(), stroke_width=4.0).set_points_as_corners(
            [ax_r.c2p(float(x), float(np.clip(y, 2.1, 8.45))) for x, y in zip(lN, l_dir)]
        )
        c_fmm = VMobject(color=ManimColor("#4ADE80"), stroke_width=4.2).set_points_as_corners(
            [ax_r.c2p(float(x), float(np.clip(y, 2.1, 8.45))) for x, y in zip(lN, l_fmm)]
        )
        c_fft = DashedVMobject(
            VMobject(color=self.accent(), stroke_width=3.6).set_points_as_corners(
                [ax_r.c2p(float(x), float(np.clip(y, 2.1, 8.45))) for x, y in zip(lN, l_fft)]
            ),
            num_dashes=26,
        )

        leg_r = VGroup(
            _math_legend_entry(self, r"\text{Direct }\mathcal{O}(N^2)", self.accent_alt(), font_size=26),
            _math_legend_entry(self, r"\text{FMM }\mathcal{O}(N)", ManimColor("#4ADE80"), font_size=26),
            _math_legend_entry(self, r"\text{FFT }\mathcal{O}(M\log M)", self.accent(), font_size=26),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to(ax_r.c2p(4.25, 3.45))

        # Bottom split equation (Near/Far decomposition -> Complexity summary)
        eq_fmm = VGroup(
            MathTex(r"\boldsymbol{\sigma}(\mathbf{x})", font_size=32, color=self.highlight()),
            MathTex(r"=", font_size=32, color=self.ink()),
            MathTex(r"\boldsymbol{\sigma}^{\mathrm{ext}} + \sum_{\text{near}}\boldsymbol{\sigma}_j^{\mathrm{ns}} + \sum_{\text{far}}\boldsymbol{\sigma}_{\text{cell}}^{\mathrm{MP}}", font_size=31, color=ManimColor("#4ADE80")),
        ).arrange(RIGHT, buff=0.20).to_edge(DOWN, buff=0.26)

        eq_fft = MathTex(
            r"\text{Direct: }\mathcal{O}(N^2) \;\to\; \text{FMM: }\mathcal{O}(N), \qquad \text{Periodic FFT: }\mathcal{O}(M\log M)",
            font_size=29, color=self.accent(),
        ).to_edge(DOWN, buff=0.26)

        # Beat 0 & 1: Headline + empty quadtree grid + O(N^2) direct curve
        self.play_for_beat(0, FadeIn(headline), FadeIn(qt_frame), FadeIn(grid_base), FadeIn(qt_title), total_beats=11, frac=1.00)
        self.play_for_beat(1, FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), Create(c_dir), FadeIn(leg_r[0]), total_beats=11, frac=1.00)

        # Beat 2 & 3: Highlight gold target cell and exact coral near-field cells
        self.play_for_beat(2, FadeIn(tgt_box), total_beats=11, frac=1.00)
        self.play_for_beat(3, FadeIn(near_grp), Write(eq_fmm), total_beats=11, frac=1.00)

        # Beat 4 & 5: Classify far green cells via s/r < theta_MAC and send multipole arrow!
        self.play_for_beat(4, FadeIn(far_grp), FadeIn(mac_lbl), total_beats=11, frac=1.00)
        self.play_for_beat(5, FadeIn(mp_dot), Create(mp_arr), total_beats=11, frac=1.00)

        # Beat 6 & 7: Plot linear O(N) FMM curve slashing cost by orders of magnitude!
        self.play_for_beat(6, Create(c_fmm), FadeIn(leg_r[1]), total_beats=11, frac=1.00)
        self.play_for_beat(7, Indicate(c_fmm, color=ManimColor("#4ADE80"), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 8: Swap bottom equation cleanly -> periodic FFT O(M log M) curve!
        self.play_for_beat(8, FadeOut(eq_fmm), total_beats=11, frac=0.35)
        self.play_for_beat(8, Write(eq_fft), Create(c_fft), FadeIn(leg_r[2]), total_beats=11, frac=1.00)

        # Beat 9: Highlight fast stress scaling
        self.play_for_beat(9, Indicate(eq_fft, color=self.accent()), total_beats=11, frac=1.00)

        # Beat 10: Fade out into Scene 12 (Stiff Time & Topology)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(qt_frame), FadeOut(grid_base), FadeOut(qt_title),
            FadeOut(tgt_box), FadeOut(near_grp), FadeOut(far_grp), FadeOut(mac_lbl), FadeOut(mp_dot), FadeOut(mp_arr),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab),
            FadeOut(c_dir), FadeOut(c_fmm), FadeOut(c_fft), FadeOut(leg_r),
            FadeOut(eq_fft),
        )


# ---------------------------------------------------------------------------
# Scene 12: Stiff Short-Range Time Stepping & Topological Collisions (11 beats)
# ---------------------------------------------------------------------------

class StiffTimeTopologyScene(SciVidScene):
    scene_id = "s12_stiff_time_and_topology"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Arrow, Circle, Create, DashedLine, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, Line, ManimColor, MathTex, Rectangle, RIGHT, UP,
            VGroup, VMobject, Write,
        )

        headline = self.make_text("Implicit steps tame stiff cores before topological zipping")
        headline.to_edge(UP, buff=0.34)

        # Left framed chart: Real stiff dipole approach (Forward Euler wiggles vs Implicit Trapezoid smooth!)
        sim = stiff_dipole_integration(dt=0.22, n_steps=34, y_sep=0.35, a=0.22, x0=1.35, mu_b=1.2)
        t_end = float(sim["t"][-1])
        ax_l, _, fr_l = _make_plot_axes(
            self, center=(-3.30, 0.30, 0.0), x_len=5.55, y_len=3.55,
            x_range=(0.0, t_end, 2.5), y_range=(-0.95, 1.55, 0.5),
        )
        xl_lab = MathTex(r"t\;\text{(time)}", font_size=26, color=self.ink()).next_to(fr_l, DOWN, buff=0.10)
        yl_lab = MathTex(r"\Delta x / b\;\text{(dipole gap)}", font_size=26, color=self.ink()).next_to(fr_l, UP, buff=0.12)

        eq_line = DashedLine(ax_l.c2p(0.0, sim["x_eq"]), ax_l.c2p(t_end, sim["x_eq"]), color=ManimColor("#6A7D9B"), stroke_width=1.8)
        c_euler = VMobject(color=self.accent_alt(), stroke_width=3.6).set_points_as_corners(
            [ax_l.c2p(float(t), float(np.clip(x, -0.90, 1.50))) for t, x in zip(sim["t"], sim["x_euler"])]
        )
        c_trap = VMobject(color=ManimColor("#4ADE80"), stroke_width=4.2).set_points_as_corners(
            [ax_l.c2p(float(t), float(np.clip(x, -0.90, 1.50))) for t, x in zip(sim["t"], sim["x_trap"])]
        )

        leg_l = VGroup(
            _math_legend_entry(self, r"\text{Forward Euler}", self.accent_alt(), font_size=26),
            _math_legend_entry(self, r"\text{Implicit Trapezoid}", ManimColor("#4ADE80"), font_size=26),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to(ax_l.c2p(4.70, 1.22))

        # Right panel: 3-stage topological collision box (Approach < r_ann -> Zip junction -> Split/Unzip)
        box_r = Rectangle(width=5.45, height=3.55, color=self.ink(), stroke_width=2.0, fill_color=ManimColor("#141B27"), fill_opacity=0.90).move_to([3.25, 0.30, 0.0])
        hdr_r = self.make_text("Topological Collisions & Splits", color=self.highlight()).scale(0.66).next_to(box_r, UP, buff=0.12)

        # Row 1: Approach within r_ann
        s1_y = 1.38
        l1a = Line([1.15, s1_y + 0.30, 0.0], [3.35, s1_y + 0.14, 0.0], color=self.accent(), stroke_width=3.8)
        l1b = Line([1.15, s1_y - 0.30, 0.0], [3.35, s1_y - 0.14, 0.0], color=self.accent_alt(), stroke_width=3.8)
        cap_circ = Circle(radius=0.34, color=self.highlight(), stroke_width=2.0, fill_opacity=0.10).move_to([2.95, s1_y, 0.0])
        s1_txt = MathTex(r"1.\;d < r_{\mathrm{ann}}", font_size=26, color=self.highlight()).move_to([4.65, s1_y, 0.0])
        row1 = VGroup(l1a, l1b, cap_circ, s1_txt)

        # Row 2: Zip junction
        s2_y = 0.25
        z_l = np.array([1.92, s2_y, 0.0])
        z_r = np.array([2.98, s2_y, 0.0])
        z_arms = VGroup(
            Line([1.15, s2_y + 0.36, 0.0], z_l, color=self.accent(), stroke_width=3.6),
            Line([1.15, s2_y - 0.36, 0.0], z_l, color=self.accent_alt(), stroke_width=3.6),
            Line(z_r, [3.65, s2_y + 0.36, 0.0], color=self.accent_alt(), stroke_width=3.6),
            Line(z_r, [3.65, s2_y - 0.36, 0.0], color=self.accent(), stroke_width=3.6),
            Line(z_l, z_r, color=ManimColor("#4ADE80"), stroke_width=5.8),
            Dot(z_l, radius=0.07, color=self.highlight()),
            Dot(z_r, radius=0.07, color=self.highlight()),
        )
        s2_txt = MathTex(r"2.\;\text{Zip junction}", font_size=26, color=ManimColor("#4ADE80")).move_to([4.78, s2_y, 0.0])
        row2 = VGroup(z_arms, s2_txt)

        # Row 3: Unzip / Split under high stress
        s3_y = -0.88
        u_top = VMobject(color=self.accent(), stroke_width=3.8).set_points_as_corners([[1.15, s3_y + 0.32, 0.0], [2.45, s3_y + 0.18, 0.0], [3.65, s3_y + 0.32, 0.0]])
        u_bot = VMobject(color=self.accent_alt(), stroke_width=3.8).set_points_as_corners([[1.15, s3_y - 0.32, 0.0], [2.45, s3_y - 0.18, 0.0], [3.65, s3_y - 0.32, 0.0]])
        u_arr = Arrow([2.45, s3_y - 0.12, 0.0], [2.45, s3_y + 0.14, 0.0], buff=0.0, color=self.highlight(), stroke_width=2.6)
        s3_txt = MathTex(r"3.\;\text{Node split}", font_size=26, color=self.accent()).move_to([4.78, s3_y, 0.0])
        row3 = VGroup(u_top, u_bot, u_arr, s3_txt)

        # Bottom split equations (Implicit Trapezoid -> Adaptive step ceiling)
        eq_trap = VGroup(
            MathTex(r"\mathbf{r}_i^{n+1}", font_size=33, color=ManimColor("#4ADE80")),
            MathTex(r"=", font_size=33, color=self.ink()),
            MathTex(r"\mathbf{r}_i^n + \frac{\Delta t}{2}\bigl(\mathbf{v}_i^n + \mathbf{v}_i^{n+1}\bigr)", font_size=33, color=self.accent()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.26)

        eq_dt = MathTex(
            r"\Delta t \le \min\!\left(\frac{\Delta r_{\max}}{v_{\max}},\;\Delta t_{\mathrm{coll}}\right)",
            font_size=32, color=self.highlight(),
        ).to_edge(DOWN, buff=0.26)

        # Beat 0 & 1: Headline + left dipole integration frame + unstable coral Forward Euler
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr_l), FadeIn(xl_lab), FadeIn(yl_lab), Create(eq_line), total_beats=11, frac=1.00)
        self.play_for_beat(1, Create(c_euler), FadeIn(leg_l[0]), total_beats=11, frac=1.00)

        # Beat 2: Emphasize wild Euler overshoots
        self.play_for_beat(2, Indicate(c_euler, color=self.accent_alt(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 3 & 4: Implicit Trapezoidal formula + smooth green curve!
        self.play_for_beat(3, Write(eq_trap), total_beats=11, frac=1.00)
        self.play_for_beat(4, Create(c_trap), FadeIn(leg_l[1]), total_beats=11, frac=1.00)

        # Beat 5: Swap bottom equation cleanly -> adaptive displacement + collision step cap
        self.play_for_beat(5, FadeOut(eq_trap), total_beats=11, frac=0.35)
        self.play_for_beat(5, Write(eq_dt), total_beats=11, frac=1.00)

        # Beat 6: Reveal right topological box + Row 1 approach within capture radius r_ann
        self.play_for_beat(6, FadeIn(box_r), FadeIn(hdr_r), FadeIn(row1), total_beats=11, frac=1.00)

        # Beat 7: Row 2 collision zipping into a shared junction
        self.play_for_beat(7, FadeIn(row2), total_beats=11, frac=1.00)

        # Beat 8: Row 3 stress-driven multi-arm node splitting / unzipping
        self.play_for_beat(8, FadeIn(row3), total_beats=11, frac=1.00)

        # Beat 9: Highlight bulk periodic box summary before finite micro-pillars
        self.play_for_beat(9, Indicate(eq_dt, color=self.highlight()), total_beats=11, frac=1.00)

        # Beat 10: Fade out into 3D Free Surfaces & DDD-FEM (Scene 13)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_l), FadeOut(xl_lab), FadeOut(yl_lab),
            FadeOut(eq_line), FadeOut(c_euler), FadeOut(c_trap), FadeOut(leg_l),
            FadeOut(box_r), FadeOut(hdr_r), FadeOut(row1), FadeOut(row2), FadeOut(row3),
            FadeOut(eq_dt),
        )


# ---------------------------------------------------------------------------
# Scene 13: 3D Finite Micro-Pillar Free-Surface Image Pull & DDD-FEM (12 beats)
# ---------------------------------------------------------------------------

class FreeSurfacesDddFem3DScene(SciVid3DScene):
    scene_id = "s13_free_surfaces_and_dddfem_3d"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            Create, DashedVMobject, DEGREES, DOWN, FadeIn, FadeOut, Indicate,
            Line, ManimColor, MathTex, OUT, Polygon, RIGHT, Transform,
            UP, VGroup, VMobject,
        )

        # Static oblique orientation keeping +x free wall and mirror image loop cleanly on the right of the cube
        self.set_camera_orientation(phi=60 * DEGREES, theta=-58 * DEGREES)

        headline = self.make_text("Free surfaces pull loops out via DDD-FEM superposition")
        headline.to_edge(UP, buff=0.34)

        # Verify physics numbers from solver
        _ = free_surface_and_dddfem(mu1_GPa=48.0, mu2_GPa=0.0)
        _ = free_surface_and_dddfem(mu1_GPa=48.0, mu2_GPa=144.0)

        screen_shift = 3.05
        screen_y = 0.06
        rot0 = self.camera.generate_rotation_matrix()
        center_v = rot0.T @ np.array([-screen_shift, screen_y, 0.0])
        cx, cy, cz = float(center_v[0]), float(center_v[1]), float(center_v[2])
        side = 2.85
        half = 0.5 * side
        cube_center = center_v.copy()
        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.40)
        cube.set_shade_in_3d(False)

        # Highlighted traction-free right wall of the finite micro-pillar (x = cx + half)
        wx = cx + half
        free_wall = Polygon(
            np.array([wx, cy - half, cz - half]),
            np.array([wx, cy + half, cz - half]),
            np.array([wx, cy + half, cz + half]),
            np.array([wx, cy - half, cz + half]),
            fill_color=self.accent(), fill_opacity=0.18,
            stroke_color=self.accent(), stroke_width=2.2,
        )
        free_wall.set_shade_in_3d(False)

        # Stiff outer ceramic coating slab shown on Beat 6+ (x > wx)
        coat_wall = Polygon(
            np.array([wx + 0.16, cy - half, cz - half]),
            np.array([wx + 0.16, cy + half, cz - half]),
            np.array([wx + 0.16, cy + half, cz + half]),
            np.array([wx + 0.16, cy - half, cz + half]),
            fill_color=self.highlight(), fill_opacity=0.28,
            stroke_color=self.highlight(), stroke_width=2.6,
        )
        coat_wall.set_shade_in_3d(False)

        # Real 3D dislocation loop inside pillar approaching free wall + dashed mirror image loop outside!
        lp_in = gliding_loop_3d(radius=0.50, center=(cx + 0.34, cy, cz), plane_tilt_rad=0.26, aspect=1.08)
        lp_exit = gliding_loop_3d(radius=0.60, center=(cx + 0.88, cy, cz), plane_tilt_rad=0.26, aspect=1.08)
        lp_recoil = gliding_loop_3d(radius=0.50, center=(cx - 0.16, cy, cz), plane_tilt_rad=0.26, aspect=1.08)
        img_pts = lp_in["pts"].copy()
        img_pts[:, 0] = 2.0 * wx - img_pts[:, 0]

        loop_mob = VMobject(color=ManimColor("#4ADE80"), stroke_width=5.4)
        loop_mob.set_points_as_corners([np.asarray(p, dtype=float) for p in lp_in["pts"]])
        loop_approach_mob = VMobject(color=ManimColor("#4ADE80"), stroke_width=5.4)
        loop_approach_mob.set_points_as_corners([np.asarray(p, dtype=float) for p in lp_in["pts"]])
        loop_recoil_mob = VMobject(color=ManimColor("#4ADE80"), stroke_width=5.4)
        loop_recoil_mob.set_points_as_corners([np.asarray(p, dtype=float) for p in lp_recoil["pts"]])

        exit_pts = lp_exit["pts"].copy()
        exit_pts[:, 0] = np.minimum(exit_pts[:, 0], wx + 0.02)
        loop_exit_mob = VMobject(color=ManimColor("#4ADE80"), stroke_width=5.4)
        loop_exit_mob.set_points_as_corners([np.asarray(p, dtype=float) for p in exit_pts])

        img_mob = DashedVMobject(
            VMobject(color=self.accent_alt(), stroke_width=3.6).set_points_as_corners(
                [np.asarray(p, dtype=float) for p in img_pts]
            ),
            num_dashes=26,
        )

        # Attractive outward image force arrow (free surface) vs repulsive inward arrow (stiff coating)
        f_pull = _vec_arrow3d(
            np.array([cx + 0.42, cy, cz + 0.10]),
            np.array([wx - 0.08, cy, cz + 0.10]),
            color=self.accent_alt(), stroke_width=5.4,
        )
        f_push = _vec_arrow3d(
            np.array([wx - 0.18, cy, cz + 0.10]),
            np.array([cx + 0.14, cy, cz + 0.10]),
            color=self.highlight(), stroke_width=5.4,
        )
        step_scar = Line(
            np.array([wx + 0.02, cy - 0.60, cz - 0.16]),
            np.array([wx + 0.02, cy + 0.60, cz + 0.16]),
            color=ManimColor("#4ADE80"), stroke_width=6.0,
        )
        for m in (loop_mob, loop_approach_mob, loop_recoil_mob, loop_exit_mob, img_mob, step_scar):
            m.set_shade_in_3d(False)
        for arr in (f_pull, f_push):
            for seg in arr:
                seg.set_shade_in_3d(False)

        # Right fixed-in-frame HUD (strict separation: stroke_hud vs text_hud)
        eq_img = VGroup(
            MathTex(r"f_{\mathrm{img}}^{\mathrm{screw}}", font_size=33, color=self.accent_alt()),
            MathTex(r"=", font_size=33, color=self.ink()),
            MathTex(r"-\frac{\mu b^2}{4\pi d}", font_size=33, color=self.highlight()),
        ).arrange(RIGHT, buff=0.20).move_to([3.55, 2.02, 0.0])

        eq_kmu = VGroup(
            MathTex(r"K_\mu", font_size=33, color=self.highlight()),
            MathTex(r"=", font_size=33, color=self.ink()),
            MathTex(r"\frac{\mu_2 - \mu_1}{\mu_2 + \mu_1}", font_size=33, color=self.accent()),
        ).arrange(RIGHT, buff=0.20).move_to([3.55, 0.92, 0.0])

        sw_free = Line([1.68, -0.05, 0.0], [2.18, -0.05, 0.0], color=self.accent_alt(), stroke_width=4.6)
        tx_free = MathTex(r"\text{Free wall }(K_\mu=-1)\text{: pull out}", font_size=26, color=self.accent_alt()).next_to(sw_free, RIGHT, buff=0.14)

        sw_stiff = Line([1.68, -0.78, 0.0], [2.18, -0.78, 0.0], color=self.highlight(), stroke_width=4.6)
        tx_stiff = MathTex(r"\text{Stiff coat }(K_\mu>0)\text{: push in}", font_size=26, color=self.highlight()).next_to(sw_stiff, RIGHT, buff=0.14)

        eq_fem = VGroup(
            MathTex(r"\boldsymbol{\sigma}", font_size=36, color=self.ink()),
            MathTex(r"=", font_size=36, color=self.ink()),
            MathTex(r"\boldsymbol{\sigma}^{\infty} + \hat{\boldsymbol{\sigma}}^{\mathrm{FEM}}", font_size=36, color=ManimColor("#4ADE80")),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.30)

        stroke_hud = [sw_free, sw_stiff]
        text_hud = [headline, eq_img, eq_kmu, tx_free, tx_stiff, eq_fem]
        self.add_fixed_in_frame_mobjects(*stroke_hud, *text_hud)
        for m in stroke_hud:
            m.set_fill(opacity=0.0)
            m.set_stroke(opacity=0.0)
        for m in text_hud:
            m.set_opacity(0.0)

        spin_objs = [
            cube, free_wall, coat_wall, loop_mob, loop_approach_mob,
            loop_exit_mob, loop_recoil_mob, img_mob, f_pull, f_push, step_scar,
        ]
        spin_active = [True]

        def _spin_3d(dt):
            if spin_active[0] and dt > 0.0:
                ang = 0.016 * dt
                for mobj in spin_objs:
                    mobj.rotate(ang, axis=OUT, about_point=center_v)

        self.add_updater(_spin_3d)
        self._ambient_active = True

        # Beat 0 & 1: Headline + finite 1:1:1 micro-pillar cube + traction-free face + interior loop
        spin_active[0] = False
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(cube), FadeIn(free_wall), total_beats=12, frac=0.45, max_anim_s=1.2)
        spin_active[0] = True
        self.play_for_beat(0, total_beats=12, frac=1.00)

        spin_active[0] = False
        self.play_for_beat(1, Create(loop_mob), total_beats=12, frac=0.50, max_anim_s=1.2)
        spin_active[0] = True
        self.play_for_beat(1, total_beats=12, frac=1.00)

        # Beat 2 & 3: Dashed mirror image loop outside + attractive image force arrow & formula!
        spin_active[0] = False
        self.play_for_beat(2, Create(img_mob), total_beats=12, frac=0.50, max_anim_s=1.2)
        spin_active[0] = True
        self.play_for_beat(2, total_beats=12, frac=1.00)

        spin_active[0] = False
        self.play_for_beat(
            3, FadeIn(f_pull), eq_img.animate.set_opacity(1.0),
            sw_free.animate.set_stroke(opacity=1.0), tx_free.animate.set_opacity(1.0),
            total_beats=12, frac=0.45, max_anim_s=1.1,
        )
        spin_active[0] = True
        self.play_for_beat(3, total_beats=12, frac=1.00)

        # Beat 4 & 5: Loop bows straight out to free wall, carving glowing surface slip step (starvation!)
        spin_active[0] = False
        self.play_for_beat(4, Transform(loop_mob, loop_exit_mob), FadeIn(step_scar), total_beats=12, frac=0.55, max_anim_s=1.2)
        spin_active[0] = True
        self.play_for_beat(4, total_beats=12, frac=1.00)
        self.play_for_beat(5, Indicate(tx_free, color=self.accent_alt()), total_beats=12, frac=1.00)

        # Beat 6 & 7: Introduce stiff ceramic coating (fade out free-wall scar & reset approaching loop) + K_mu
        spin_active[0] = False
        self.play_for_beat(
            6, FadeOut(img_mob), FadeOut(step_scar), FadeIn(coat_wall),
            Transform(loop_mob, loop_approach_mob),
            total_beats=12, frac=0.55, max_anim_s=1.2,
        )
        spin_active[0] = True
        self.play_for_beat(6, total_beats=12, frac=1.00)
        self.play_for_beat(7, eq_kmu.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 8: Force arrow reverses and pulls loop inward away from the stiff coating!
        spin_active[0] = False
        self.play_for_beat(
            8, Transform(f_pull, f_push), Transform(loop_mob, loop_recoil_mob),
            sw_stiff.animate.set_stroke(opacity=1.0), tx_stiff.animate.set_opacity(1.0),
            total_beats=12, frac=0.55, max_anim_s=1.2,
        )
        spin_active[0] = True
        self.play_for_beat(8, total_beats=12, frac=1.00)

        # Beat 9 & 10: Reveal bottom DDD-FEM superposition equation while continuous 3D orbit continues
        self.play_for_beat(9, eq_fem.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(10, Indicate(eq_fem, color=ManimColor("#4ADE80")), total_beats=12, frac=1.00)

        # Beat 11: Keep 3D orbit running cleanly until fade-out
        hold_until = self.cue_seconds() - 0.87
        if hold_until > self._used_s + 0.05:
            self.play_to(hold_until)
        spin_active[0] = False
        self.remove_updater(_spin_3d)
        self._ambient_active = False
        self.fade_out_at_end(
            FadeOut(cube), FadeOut(free_wall), FadeOut(coat_wall), FadeOut(loop_mob), FadeOut(f_pull),
            *[m.animate.set_stroke(opacity=0.0) for m in stroke_hud],
            *[m.animate.set_opacity(0.0) for m in text_hud],
        )


# ---------------------------------------------------------------------------
# Scene 14: Taylor, Orowan, Kocks-Mecking, Link PDF & Kroner-Nye GND/SSD (12 beats)
# ---------------------------------------------------------------------------

class TaylorOrowanLinkNyeScene(SciVidScene):
    scene_id = "s14_taylor_orowan_link_nye"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            Create, DashedLine, DashedVMobject, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, ManimColor, MathTex, RIGHT, UP, VGroup, VMobject,
            Write,
        )

        headline = self.make_text("Density, links, and Nye tensor scale up plasticity")
        headline.to_edge(UP, buff=0.34)

        _ = taylor_and_orowan(np.array([1e12, 1e14]))
        km = kocks_mecking_evolution(gamma_max=0.30, n_pts=100)
        lk = link_length_distributions(l_max=3.8, n_pts=100)
        ny = nye_gnd_ssd_cancellation(n_pts=61)

        # Top-left framed plot: Kocks-Mecking hardening curve tau(gamma) approaching tau_sat
        ax_km, _, fr_km = _make_plot_axes(
            self, center=(-3.30, 1.32, 0.0), x_len=5.35, y_len=1.82,
            x_range=(0.0, 0.30, 0.10), y_range=(0.0, 75.0, 25.0),
        )
        km_xl = MathTex(r"\gamma", font_size=26, color=self.ink()).next_to(fr_km, DOWN, buff=0.06)
        km_yl = MathTex(r"\tau(\gamma)\;\text{[MPa]}", font_size=26, color=self.accent()).next_to(fr_km, UP, buff=0.07)
        c_km = VMobject(color=self.accent(), stroke_width=3.8).set_points_as_corners(
            [ax_km.c2p(float(g), float(min(73.0, t))) for g, t in zip(km["gamma"], km["tau_MPa"])]
        )
        sat_y = min(72.0, float(km["tau_sat_MPa"]))
        sat_line = DashedLine(ax_km.c2p(0.0, sat_y), ax_km.c2p(0.30, sat_y), color=self.highlight(), stroke_width=1.8)
        sat_lbl = MathTex(r"\tau_{\mathrm{sat}}", font_size=26, color=self.highlight()).move_to(ax_km.c2p(0.25, sat_y + 7.5))

        # Bottom-left framed plot: Inactive single-exp vs active double-exp Link-Length PDF P(l)
        ax_lk, _, fr_lk = _make_plot_axes(
            self, center=(-3.30, -0.95, 0.0), x_len=5.35, y_len=1.82,
            x_range=(0.0, 3.8, 1.2), y_range=(0.0, 2.35, 1.0),
        )
        lk_xl = MathTex(r"\ell\;\text{(link length)}", font_size=26, color=self.ink()).next_to(fr_lk, DOWN, buff=0.06)
        lk_yl = MathTex(r"P(\ell)", font_size=26, color=ManimColor("#4ADE80")).next_to(fr_lk, LEFT, buff=0.10)
        c_pin = DashedVMobject(
            VMobject(color=self.highlight(), stroke_width=3.2).set_points_as_corners(
                [ax_lk.c2p(float(x), float(min(2.28, y))) for x, y in zip(lk["l"], lk["p_in"])]
            ),
            num_dashes=24,
        )
        c_pact = VMobject(color=ManimColor("#4ADE80"), stroke_width=3.8).set_points_as_corners(
            [ax_lk.c2p(float(x), float(min(2.28, y))) for x, y in zip(lk["l"], lk["p_act"])]
        )
        leg_lk = VGroup(
            _math_legend_entry(self, r"\text{Inactive (1-exp)}", self.highlight(), font_size=25, dashed=True),
            _math_legend_entry(self, r"\text{Active (2-exp)}", ManimColor("#4ADE80"), font_size=25, dashed=False),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.09).move_to(ax_lk.c2p(2.42, 1.66))

        # Right framed plot: Kroner-Nye GND vs SSD cancellation split with frameless legend ABOVE plot box (zero overlap!)
        ax_ny, frame_ny, fr_ny = _make_plot_axes(
            self, center=(3.35, 0.05, 0.0), x_len=5.15, y_len=3.15,
            x_range=(0.0, 1.0, 0.5), y_range=(0.0, 1.12, 0.5),
            x_ticks=[(0, "0"), (0.5, "0.5"), (1, "1")],
            y_ticks=[(0, "0"), (0.5, "0.5"), (1, "1")],
        )
        ny_xl = MathTex(r"f_{\mathrm{SSD}}\;\text{(opposite-pair share)}", font_size=25, color=self.ink()).next_to(fr_ny, DOWN, buff=0.07).set_x(frame_ny.get_center()[0])

        leg_ny = VGroup(
            _math_legend_entry(self, r"\rho_{\mathrm{SSD}}\;\text{(cancels)}", self.accent_alt(), font_size=23),
            _math_legend_entry(self, r"\rho_{\mathrm{GND}}=\|\boldsymbol{\alpha}\|/b", self.accent(), font_size=23),
        ).arrange(RIGHT, buff=0.28).next_to(frame_ny, UP, buff=0.12).set_x(frame_ny.get_center()[0])
        ny_yl = MathTex(r"\text{Density / }\rho_{\mathrm{tot}}", font_size=25, color=self.ink()).next_to(leg_ny, UP, buff=0.10).set_x(frame_ny.get_center()[0])

        c_tot = DashedLine(ax_ny.c2p(0.0, 1.0), ax_ny.c2p(1.0, 1.0), color=ManimColor("#8FA4C2"), stroke_width=2.4)
        c_gnd = VMobject(color=self.accent(), stroke_width=4.2).set_points_as_corners(
            [ax_ny.c2p(float(f), float(g)) for f, g in zip(ny["f_ssd"], ny["rho_gnd"])]
        )
        c_ssd = VMobject(color=self.accent_alt(), stroke_width=4.2).set_points_as_corners(
            [ax_ny.c2p(float(f), float(s)) for f, s in zip(ny["f_ssd"], ny["rho_ssd"])]
        )

        # Bottom equations: Taylor & Orowan -> Kroner-Nye tensor & divergence-free law
        eq_to = MathTex(
            r"\tau_f = \alpha_T\mu b\sqrt{\rho}, \qquad \dot{\gamma}_p = \rho_m b\bar{v}, \qquad \frac{\mathrm{d}\rho}{\mathrm{d}\gamma} = k_1\sqrt{\rho} - k_2\rho",
            font_size=28, color=self.ink(),
        ).to_edge(DOWN, buff=0.24)

        eq_nye = MathTex(
            r"\boldsymbol{\alpha} = -\nabla\times\boldsymbol{\beta}^p, \qquad \nabla\cdot\boldsymbol{\alpha} = \mathbf{0}, \qquad \rho_{\mathrm{tot}} = \rho_{\mathrm{SSD}} + \rho_{\mathrm{GND}}",
            font_size=28, color=self.accent(),
        ).to_edge(DOWN, buff=0.24)

        # Beat 0 & 1: Headline + Taylor/Orowan/KM equation
        self.play_for_beat(0, FadeIn(headline), total_beats=12, frac=1.00)
        self.play_for_beat(1, Write(eq_to), total_beats=12, frac=1.00, max_anim_s=1.2)

        # Beat 2 & 3: Highlight Taylor & Orowan formulas
        self.play_for_beat(2, Indicate(eq_to, color=self.accent()), total_beats=12, frac=1.00)
        self.play_for_beat(3, FadeIn(fr_km), FadeIn(km_xl), FadeIn(km_yl), total_beats=12, frac=1.00)

        # Beat 4 & 5: Draw Kocks-Mecking hardening curve bending toward saturation plateau tau_sat
        self.play_for_beat(4, Create(c_km), total_beats=12, frac=1.00, max_anim_s=1.2)
        self.play_for_beat(5, Create(sat_line), FadeIn(sat_lbl), total_beats=12, frac=1.00)

        # Beat 6 & 7: Bottom-left link-length PDF (inactive 1-exp vs active 2-exp)
        self.play_for_beat(6, FadeIn(fr_lk), FadeIn(lk_xl), FadeIn(lk_yl), Create(c_pin), FadeIn(leg_lk[0]), total_beats=12, frac=1.00, max_anim_s=1.2)
        self.play_for_beat(7, Create(c_pact), FadeIn(leg_lk[1]), total_beats=12, frac=1.00, max_anim_s=1.2)

        # Beat 8: Swap bottom equation cleanly -> Kroner-Nye tensor + div(alpha) = 0 + right frame
        self.play_for_beat(8, FadeOut(eq_to), total_beats=12, frac=0.25, max_anim_s=0.6)
        self.play_for_beat(8, Write(eq_nye), FadeIn(fr_ny), FadeIn(ny_xl), FadeIn(ny_yl), Create(c_tot), total_beats=12, frac=0.90, max_anim_s=1.1)
        self.play_for_beat(8, total_beats=12, frac=1.00)

        # Beat 9: Draw BOTH diagonal curves (c_gnd & c_ssd) + top legend cleanly BEFORE hero capture!
        self.play_for_beat(
            9, Indicate(eq_nye, color=self.accent()),
            Create(c_gnd), Create(c_ssd), FadeIn(leg_ny),
            total_beats=12, frac=0.65, max_anim_s=1.1,
        )
        self.play_for_beat(9, total_beats=12, frac=1.00)

        # Beat 10: Spotlight SSD cancellation vs GND lattice curvature directly matching Beat 10 narration!
        self.play_for_beat(10, Indicate(c_ssd, color=self.accent_alt(), scale_factor=1.0), Indicate(leg_ny[0], color=self.accent_alt()), total_beats=12, frac=0.50, max_anim_s=1.1)
        self.play_for_beat(10, Indicate(c_gnd, color=self.accent(), scale_factor=1.0), Indicate(leg_ny[1], color=self.accent()), total_beats=12, frac=1.00, max_anim_s=1.1)

        # Beat 11: Smooth fade out into Scene 15 (Multiscale Recap)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_km), FadeOut(km_xl), FadeOut(km_yl),
            FadeOut(c_km), FadeOut(sat_line), FadeOut(sat_lbl),
            FadeOut(fr_lk), FadeOut(lk_xl), FadeOut(lk_yl), FadeOut(c_pin), FadeOut(c_pact), FadeOut(leg_lk),
            FadeOut(fr_ny), FadeOut(ny_xl), FadeOut(ny_yl), FadeOut(c_tot), FadeOut(c_gnd), FadeOut(c_ssd), FadeOut(leg_ny),
            FadeOut(eq_nye),
        )


# ---------------------------------------------------------------------------
# Scene 15: 4-Stage Multiscale DDD Pipeline Recap & URL-Free Closing (10 beats)
# ---------------------------------------------------------------------------

class DddMultiscaleRecapScene(SciVidScene):
    scene_id = "s15_ddd_multiscale_recap"
    default_duration_s = 68.0

    def construct(self):
        from manim import (
            Arrow, DOWN, FadeIn, FadeOut, ManimColor, MathTex, RIGHT,
            RoundedRectangle, UP, VGroup,
        )

        headline = self.make_text("Four multiscale stages connect atoms to engineering plasticity")
        headline.to_edge(UP, buff=0.34)

        # ---- Part A (Beats 0..4): 4-Stage DDD Pipeline + 4 Multiscale Bridge Cards ----
        stage_xs = [-4.65, -1.55, 1.55, 4.65]
        pipe_specs = [
            ("1. Lines & Stress", r"\mathbf{b},\;a,\;\mathbf{f}_{\mathrm{PK}}", self.accent()),
            ("2. Motion", r"v,\;\tau_c,\;\text{kinks}", self.highlight()),
            ("3. 3D Networks", r"\text{FMM},\;\text{DDD-FEM}", self.accent_alt()),
            ("4. Continuum", r"\tau(\gamma),\;\boldsymbol{\alpha}", ManimColor("#4ADE80")),
        ]
        pipe_cards = VGroup()
        pipe_borders = []
        pipe_arrows = VGroup()
        for idx, ((st_title, st_math, col), sx) in enumerate(zip(pipe_specs, stage_xs)):
            box = RoundedRectangle(
                corner_radius=0.14, width=2.68, height=1.35,
                fill_color=ManimColor("#161E2E"), fill_opacity=0.95,
                stroke_color=ManimColor("#3A4760"), stroke_width=2.0,
            ).move_to([sx, 1.55, 0.0])
            t_m = self.make_text(st_title, color=col).scale(0.60).move_to([sx, 1.88, 0.0])
            m_m = MathTex(st_math, font_size=26, color=self.ink()).move_to([sx, 1.24, 0.0])
            pipe_borders.append((box, col))
            pipe_cards.add(VGroup(box, t_m, m_m))
            if idx < 3:
                arr = Arrow(
                    [sx + 1.38, 1.55, 0.0], [stage_xs[idx + 1] - 1.38, 1.55, 0.0],
                    buff=0.02, color=self.ink(), stroke_width=2.6, max_tip_length_to_length_ratio=0.45,
                )
                pipe_arrows.add(arr)

        scale_specs = [
            ("DFT / MD", r"\sim 1\;\mathrm{nm}", "Core & Moduli", self.accent()),
            ("Single Line", r"\sim 100\;\mathrm{nm}", "Mobility & Sources", self.highlight()),
            ("3D DDD", r"\sim 10\;\mu\mathrm{m}", "Network Tangling", self.accent_alt()),
            ("CPFEM", r"\sim 1\;\mathrm{cm}", "Engineering Parts", ManimColor("#4ADE80")),
        ]
        scale_cards = VGroup()
        scale_borders = []
        for (d_name, d_sz, d_role, col), sx in zip(scale_specs, stage_xs):
            box = RoundedRectangle(
                corner_radius=0.14, width=2.76, height=2.05,
                fill_color=ManimColor("#141C2B"), fill_opacity=0.95,
                stroke_color=col, stroke_width=1.8,
            ).move_to([sx, -1.05, 0.0])
            n_m = self.make_text(d_name, color=self.ink()).scale(0.62).move_to([sx, -0.45, 0.0])
            sz_m = MathTex(d_sz, font_size=28, color=col).move_to([sx, -1.05, 0.0])
            r_m = self.make_text(d_role, color=ManimColor("#B8C7DC")).scale(0.54).move_to([sx, -1.66, 0.0])
            scale_borders.append((box, col))
            scale_cards.add(VGroup(box, n_m, sz_m, r_m))

        # ---- Part B (Beats 5..9): 4-Stage Summary + URL-Free Closing Studio Card ----
        road_specs = [
            ("1. Lines & Cores", self.accent()),
            ("2. Glide & Sources", self.highlight()),
            ("3. 3D DDD Solvers", self.accent_alt()),
            ("4. Hardening & Nye", ManimColor("#4ADE80")),
        ]
        road_cards = VGroup()
        road_borders = []
        for (r_title, col), sx in zip(road_specs, stage_xs):
            box = RoundedRectangle(
                corner_radius=0.14, width=2.84, height=1.65,
                fill_color=ManimColor("#161E2E"), fill_opacity=0.95,
                stroke_color=ManimColor("#3A4760"), stroke_width=2.0,
            ).move_to([sx, 0.90, 0.0])
            t_m = self.make_text(r_title, color=col).scale(0.56).move_to(box.get_center())
            road_borders.append((box, col))
            road_cards.add(VGroup(box, t_m))

        cta_box = RoundedRectangle(
            corner_radius=0.14, width=11.4, height=1.06,
            fill_color=ManimColor("#141E30"), fill_opacity=0.95,
            stroke_color=self.highlight(), stroke_width=2.6,
        ).move_to([0.0, -1.25, 0.0])
        cta_txt = self.make_text("Hands-on Dislocation Dynamics Studio (37 Slides)", color=self.highlight()).scale(0.84).move_to(cta_box.get_center())
        footer = self.make_text("Hands-on studio and open-source code linked below", color=self.accent()).scale(0.86).move_to([0.0, -2.60, 0.0])

        # Beat 0: Headline + 4-stage pipeline chain + 4 multiscale bridge cards
        self.play_for_beat(0, FadeIn(headline), FadeIn(pipe_cards), FadeIn(pipe_arrows), FadeIn(scale_cards), total_beats=10, frac=1.00)

        # Beat 1: Highlight Stage 1 (Lines & Stress)
        self.play_for_beat(1, pipe_borders[0][0].animate.set_stroke(pipe_borders[0][1], width=3.8), total_beats=10, frac=1.00)

        # Beat 2: Highlight Stage 2 (Motion & Reactions)
        self.play_for_beat(
            2,
            pipe_borders[0][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            pipe_borders[1][0].animate.set_stroke(pipe_borders[1][1], width=3.8),
            total_beats=10, frac=1.00,
        )

        # Beat 3: Highlight Stage 3 (3D Networks)
        self.play_for_beat(
            3,
            pipe_borders[1][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            pipe_borders[2][0].animate.set_stroke(pipe_borders[2][1], width=3.8),
            total_beats=10, frac=1.00,
        )

        # Beat 4: Highlight Stage 4 (Continuum Hardening)
        self.play_for_beat(
            4,
            pipe_borders[2][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            pipe_borders[3][0].animate.set_stroke(pipe_borders[3][1], width=3.8),
            total_beats=10, frac=1.00,
        )

        # Beat 5: Keep scale_cards visible and spotlight the atomistic -> DDD -> CPFEM bridge!
        self.play_for_beat(
            5,
            pipe_borders[3][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            *[b.animate.set_stroke(col, width=3.6) for b, col in scale_borders],
            total_beats=10, frac=1.00,
        )

        # Beat 6: Swap cleanly from pipeline/scale cards to 4-stage summary cards (split frac avoids clash)
        self.play_for_beat(6, FadeOut(pipe_cards), FadeOut(pipe_arrows), FadeOut(scale_cards), FadeIn(road_cards), total_beats=10, frac=0.50)
        self.play_for_beat(
            6,
            *[b.animate.set_stroke(col, width=3.8) for b, col in road_borders],
            total_beats=10, frac=1.00,
        )

        # Beat 7: Reveal gold Studio banner (zero URLs inside video!)
        self.play_for_beat(7, FadeIn(cta_box), FadeIn(cta_txt), total_beats=10, frac=1.00)

        # Beat 8: Reset roadmap borders & reveal clean URL-free footer pointing to links below
        self.play_for_beat(
            8,
            *[b.animate.set_stroke(ManimColor("#3A4760"), width=2.0) for b, _ in road_borders],
            FadeIn(footer),
            total_beats=10, frac=1.00,
        )

        # Beat 9: Warm sign-off hold then smooth fade out
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(road_cards), FadeOut(cta_box), FadeOut(cta_txt), FadeOut(footer),
        )
