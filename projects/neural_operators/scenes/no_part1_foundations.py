"""Part I Manim scenes (s01 through s05): 3D PDE Solution Families, Vectors vs Functions,
Operator Learning Setup, Resolution Invariance, and Kernel Integral Layers."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from no_solvers import (
    _add_axis_ticks,
    _apply_opacity_scale,
    _capture_opacity_targets,
    _clamped_curve,
    _cool_hex,
    _fade_3d_overlay,
    _frame_axes,
    _heat_hex,
    _make_cube_wireframe,
    _make_plot_axes,
    _math_legend_entry,
    _vec_arrow3d,
    amortized_query_times,
    darcy_dataset_training_curves,
    fixed_stencil_vs_integral_1d,
    green_kernel_quadrature_1d,
    resolution_invariance_benchmark,
    solve_darcy_2d,
)


# ---------------------------------------------------------------------------
# Scene 01: 3D PDE Solution Family Mapping a(x,y) -> u(x,y) in 1:1:1 Cube (12 beats)
# ---------------------------------------------------------------------------

class PdeFamilies3DScene(SciVid3DScene):
    scene_id = "s01_pde_families_3d"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            DEGREES, DOWN, FadeIn, FadeOut, Indicate, Line, ManimColor,
            MathTex, Polygon, Rectangle, RIGHT, UP, VGroup,
        )

        self.set_camera_orientation(phi=60 * DEGREES, theta=-52 * DEGREES)

        headline = self.make_text("One learned operator solves whole PDE families")
        headline.to_edge(UP, buff=0.34)

        cx, cy, cz = 0.0, 0.0, 0.0
        side = 3.05
        half = 0.5 * side
        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.35)

        darcy = solve_darcy_2d(nx=15, ny=15, freq_x=2.0, freq_y=1.0, contrast=0.75)
        X, Y, a_fld, u_fld = darcy["X"], darcy["Y"], darcy["a"], darcy["u"]
        a_min, a_max = float(np.min(a_fld)), float(np.max(a_fld))
        u_max = max(1e-6, float(np.max(u_fld)))

        # Strictly disjoint vertical z-bands inside the 1:1:1 cube prevent comb depth-sorting artifacts
        def map_a(xv, yv, av):
            px = cx + (2.0 * float(xv) - 1.0) * (half * 0.84)
            py = cy + (2.0 * float(yv) - 1.0) * (half * 0.84)
            an = (float(av) - a_min) / max(1e-6, a_max - a_min)
            pz = cz - half * 0.88 + an * (side * 0.20)
            return np.array([px, py, pz])

        def map_u(xv, yv, uv):
            px = cx + (2.0 * float(xv) - 1.0) * (half * 0.84)
            py = cy + (2.0 * float(yv) - 1.0) * (half * 0.84)
            un = float(uv) / u_max
            pz = cz + half * 0.14 + un * (side * 0.36)
            return np.array([px, py, pz])

        ny_g, nx_g = X.shape
        surf_a = VGroup()
        surf_u = VGroup()
        for j in range(ny_g - 1):
            for i in range(nx_g - 1):
                a_avg = 0.25 * (a_fld[j, i] + a_fld[j, i + 1] + a_fld[j + 1, i + 1] + a_fld[j + 1, i])
                an = (a_avg - a_min) / max(1e-6, a_max - a_min)
                pa = Polygon(
                    map_a(X[j, i], Y[j, i], a_fld[j, i]),
                    map_a(X[j, i + 1], Y[j, i + 1], a_fld[j, i + 1]),
                    map_a(X[j + 1, i + 1], Y[j + 1, i + 1], a_fld[j + 1, i + 1]),
                    map_a(X[j + 1, i], Y[j + 1, i], a_fld[j + 1, i]),
                    fill_color=ManimColor(_cool_hex(an)), fill_opacity=0.92,
                    stroke_color=ManimColor("#162333"), stroke_width=0.50, stroke_opacity=0.65,
                )
                pa.set_shade_in_3d(False)
                surf_a.add(pa)

                u_avg = 0.25 * (u_fld[j, i] + u_fld[j, i + 1] + u_fld[j + 1, i + 1] + u_fld[j + 1, i])
                un = u_avg / u_max
                pu = Polygon(
                    map_u(X[j, i], Y[j, i], u_fld[j, i]),
                    map_u(X[j, i + 1], Y[j, i + 1], u_fld[j, i + 1]),
                    map_u(X[j + 1, i + 1], Y[j + 1, i + 1], u_fld[j + 1, i + 1]),
                    map_u(X[j + 1, i], Y[j + 1, i], u_fld[j + 1, i]),
                    fill_color=ManimColor(_heat_hex(un)), fill_opacity=0.96,
                    stroke_color=ManimColor("#1A2232"), stroke_width=0.50, stroke_opacity=0.65,
                )
                pu.set_shade_in_3d(False)
                surf_u.add(pu)

        # 4 staggered pure-vector 3D lift arrows off the x = y symmetry diagonal
        lift_arrows = VGroup()
        for j_idx, i_idx in ((2, 5), (5, 12), (9, 2), (12, 9)):
            p_lo = map_a(X[j_idx, i_idx], Y[j_idx, i_idx], a_fld[j_idx, i_idx]) + np.array([0.0, 0.0, 0.04])
            p_hi = map_u(X[j_idx, i_idx], Y[j_idx, i_idx], u_fld[j_idx, i_idx]) - np.array([0.0, 0.0, 0.05])
            lift_arrows.add(_vec_arrow3d(p_lo, p_hi, color=self.highlight(), stroke_width=4.0, tip_len=0.16, tip_r=0.055))
        lift_targets = _capture_opacity_targets(lift_arrows)

        # Keep 3D cube pinned to pure screen-left while ambient camera rotates continuously
        s_left = 1.85
        th0 = float(self.camera.get_theta())
        cur_offset = [np.array([s_left * math.sin(th0), -s_left * math.cos(th0), 0.0])]
        for mobj in (cube, surf_a, surf_u):
            mobj.shift(cur_offset[0])
        tracked_3d = [cube, surf_a, surf_u]

        def sync_screen_left(_dt):
            th = float(self.camera.get_theta())
            target = np.array([s_left * math.sin(th), -s_left * math.cos(th), 0.0])
            delta = target - cur_offset[0]
            if float(np.linalg.norm(delta)) > 1e-9:
                for mobj in tracked_3d:
                    mobj.shift(delta)
                cur_offset[0] = target

        # Fixed-in-frame right HUD (strict separation: stroke_hud, fill_hud, text_hud)
        eq_op = VGroup(
            MathTex(r"\mathcal{G}^{\dagger}", font_size=38, color=self.highlight()),
            MathTex(":", font_size=38, color=self.ink()),
            MathTex(r"\mathcal{A} \to \mathcal{U}", font_size=36, color=self.accent()),
        ).arrange(RIGHT, buff=0.20).move_to([3.55, 2.05, 0.0])

        eq_pde = VGroup(
            MathTex(r"\mathcal{L}_a(u)", font_size=34, color=self.accent()),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex("f", font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).move_to([3.55, 1.25, 0.0])

        a_sw = Line([1.65, 0.48, 0.0], [2.12, 0.48, 0.0], color=self.accent(), stroke_width=4.8)
        a_tx = MathTex(r"a(x,y)\;\text{input field}", font_size=24, color=self.accent()).next_to(a_sw, RIGHT, buff=0.14)
        u_sw = Line([1.65, -0.08, 0.0], [2.12, -0.08, 0.0], color=self.accent_alt(), stroke_width=4.8)
        u_tx = MathTex(r"u(x,y)\;\text{PDE solution}", font_size=24, color=self.accent_alt()).next_to(u_sw, RIGHT, buff=0.14)

        # Amortized wall-time bar chart for M = 200 queries (exact rounding parity: 9.0 / 1.68 = 5.4x)
        cost = amortized_query_times(query_counts=(200,))
        t_cl = float(cost["t_classical"][0])
        t_no = float(cost["t_operator"][0])
        bar_hdr = MathTex(r"\text{Compute for } M = 200\text{ queries}", font_size=24, color=self.ink()).move_to([3.35, -0.82, 0.0])
        bar_max_w = 2.60
        bar_cl = Rectangle(width=bar_max_w, height=0.34, fill_color=self.accent_alt(), fill_opacity=0.0, stroke_width=0.0)
        bar_cl.move_to([1.65 + 0.5 * bar_max_w, -1.36, 0.0])
        lbl_cl = MathTex(rf"\text{{Solver: }}{t_cl:.1f}\,\text{{s}}", font_size=22, color=self.accent_alt()).next_to(bar_cl, RIGHT, buff=0.14)
        no_w = max(0.30, bar_max_w * (t_no / max(1e-6, t_cl)))
        bar_no = Rectangle(width=no_w, height=0.34, fill_color=ManimColor("#4ADE80"), fill_opacity=0.0, stroke_width=0.0)
        bar_no.move_to([1.65 + 0.5 * no_w, -1.90, 0.0])
        lbl_no = MathTex(rf"\mathcal{{G}}_\theta\text{{: }}{t_no:.2f}\,\text{{s}}\;({t_cl / t_no:.1f}\times)", font_size=22, color=ManimColor("#4ADE80")).next_to(bar_no, RIGHT, buff=0.14)
        break_even_tag = MathTex(rf"\text{{Break-even: }} M \approx {cost['break_even']}", font_size=21, color=self.highlight()).move_to([3.35, -2.38, 0.0])

        eq_bot = VGroup(
            MathTex(r"\mathcal{G}_\theta", font_size=36, color=ManimColor("#4ADE80")),
            MathTex(r"\approx", font_size=36, color=self.ink()),
            MathTex(r"\mathcal{G}^{\dagger} : a \longmapsto u", font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.28)

        stroke_hud = [a_sw, u_sw]
        fill_hud = [bar_cl, bar_no]
        text_hud = [headline, eq_op, eq_pde, a_tx, u_tx, bar_hdr, lbl_cl, lbl_no, break_even_tag, eq_bot]
        self.add_fixed_in_frame_mobjects(*stroke_hud, *fill_hud, *text_hud)
        for m in stroke_hud:
            m.set_fill(opacity=0.0)
            m.set_stroke(opacity=0.0)
        for m in fill_hud:
            m.set_fill(opacity=0.0)
            m.set_stroke(opacity=0.0)
        for m in text_hud:
            m.set_opacity(0.0)

        # Beat 0: Headline + 1:1:1 cube + 3D surfaces immediately, then continuous camera glide
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(cube), FadeIn(surf_a), FadeIn(surf_u), total_beats=12, frac=0.45)
        for mobj in (cube, surf_a, surf_u, lift_arrows):
            mobj.add_updater(lambda _m: None)
        self.begin_ambient_camera_rotation(rate=0.045)
        self.add_updater(sync_screen_left)
        self.play_for_beat(0, total_beats=12, frac=1.00)

        # Beat 1: Input conductivity sheet a(x, y) legend
        self.play_for_beat(1, a_sw.animate.set_stroke(opacity=1.0), a_tx.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 2 & 3: Solution surface u(x, y) legend + governing PDE L_a(u) = f
        self.play_for_beat(2, u_sw.animate.set_stroke(opacity=1.0), u_tx.animate.set_opacity(1.0), eq_pde.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(3, Indicate(eq_pde[0], color=self.ink()), total_beats=12, frac=0.50)
        self.play_for_beat(3, Indicate(eq_pde[2], color=self.ink()), total_beats=12, frac=1.00)

        # Beat 4 & 5: Classical repeated solve burden + solver bar
        self.play_for_beat(4, Indicate(eq_pde, color=self.accent_alt()), total_beats=12, frac=1.00)
        self.play_for_beat(5, bar_hdr.animate.set_opacity(1.0), bar_cl.animate.set_fill(opacity=0.88), lbl_cl.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 6 & 7: Reveal G^dagger operator map + 4 staggered gold lift arrows while box glides smoothly
        self.play_for_beat(6, eq_op.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        _apply_opacity_scale(lift_targets, 0.0)
        lift_arrows.shift(cur_offset[0])
        self.add(lift_arrows)
        tracked_3d.append(lift_arrows)
        self.play_for_beat(7, _fade_3d_overlay(lift_arrows, lift_targets, 0.0, 1.0), total_beats=12, frac=1.00)

        # Beat 8: Introduce surrogate G_theta -> reveal full bottom equation BEFORE hero capture (~78%)
        self.play_for_beat(8, eq_bot.animate.set_opacity(1.0), Indicate(eq_op, color=ManimColor("#4ADE80")), total_beats=12, frac=1.00)

        # Beat 9: Sync bar_no & break-even cleanly to Beat 9 (completes before hero capture)
        self.play_for_beat(
            9, bar_no.animate.set_fill(opacity=0.90), lbl_no.animate.set_opacity(1.0),
            break_even_tag.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 10: Emphasize function-space map summary equation
        self.play_for_beat(10, Indicate(eq_bot, color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 11: Stop ambient rotation cleanly before fade out into Scene 02
        hold_until = self.cue_seconds() - 0.87
        if hold_until > self._used_s + 0.05:
            self.play_to(hold_until)
        self.stop_ambient_camera_rotation()
        self.remove_updater(sync_screen_left)
        for mobj in tracked_3d:
            mobj.clear_updaters()
        self.fade_out_at_end(
            FadeOut(cube), FadeOut(surf_a), FadeOut(surf_u), FadeOut(lift_arrows),
            *[m.animate.set_stroke(opacity=0.0) for m in stroke_hud],
            *[m.animate.set_fill(opacity=0.0) for m in fill_hud],
            *[m.animate.set_opacity(0.0) for m in text_hud],
        )


# ---------------------------------------------------------------------------
# Scene 02: Finite Vectors vs Continuous Functions (11 beats)
# ---------------------------------------------------------------------------

class VectorsVsFunctionsScene(SciVidScene):
    scene_id = "s02_vectors_vs_functions"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Create, DashedVMobject, Dot, DOWN, FadeIn, FadeOut, Indicate,
            LEFT, Line, ManimColor, MathTex, RIGHT, Transform, UP, VGroup, Write,
        )

        headline = self.make_text("Fixed stencils shrink when the mesh refines")
        headline.to_edge(UP, buff=0.34)

        study = fixed_stencil_vs_integral_1d(grid_sizes=(16, 32, 64, 128), sigma=0.085)
        sigma = study["sigma"]
        cnn_w = study["cnn_w"]

        # Left framed panel: Physical kernel support centered at x = 0.5 (+18% top headroom)
        ax_l, _, fr_l = _make_plot_axes(
            self, center=(-3.32, 0.28, 0.0), x_len=5.20, y_len=3.55,
            x_range=(0.0, 1.0, 0.25), y_range=(0.0, 1.42, 0.5),
            include_minor_x_ticks=False)
        ticks_l, xt_l, _ = _add_axis_ticks(
            self, ax_l,
            x_ticks=[(0.0, "0"), (0.5, "0.5"), (1.0, "1")],
            y_ticks=[(0.0, "0"), (0.5, "0.5"), (1.0, "1")],
            x_range=(0.0, 1.0), y_range=(0.0, 1.42), font_size=18)
        xl_lab = MathTex(r"x\;\text{(physical space)}", font_size=24, color=self.ink()).next_to(xt_l, DOWN, buff=0.13)
        yl_lab = MathTex(r"\text{Kernel support}", font_size=25, color=self.ink()).next_to(fr_l, UP, buff=0.12)

        # Discrete N = 16 mesh nodes shown immediately on Beat 0 to eliminate blank center void
        mesh_dots_16 = VGroup(*[
            Dot(ax_l.c2p(float(i) / 16.0, 0.03), radius=0.036, color=ManimColor("#94A3B8"))
            for i in range(17)
        ])

        def make_cnn_stems(n_grid):
            grp = VGroup()
            peak_w = float(cnn_w[2])
            for idx, d in enumerate((-2, -1, 0, 1, 2)):
                xv = 0.5 + float(d) / float(n_grid)
                hv = float(cnn_w[idx]) / peak_w
                p0 = ax_l.c2p(xv, 0.0)
                p1 = ax_l.c2p(xv, hv)
                grp.add(Line(p0, p1, color=self.accent_alt(), stroke_width=4.0))
                grp.add(Dot(p1, radius=0.055, color=self.accent_alt()))
            return grp

        stems_16 = make_cnn_stems(16)
        stems_64 = make_cnn_stems(64)
        stems_128 = make_cnn_stems(128)
        span_tag = MathTex(r"N=16,\; L_{\mathrm{CNN}} = 0.25", font_size=21, color=self.accent_alt()).move_to(ax_l.c2p(0.28, 1.28))
        span_tag_128 = MathTex(r"N=128,\; L_{\mathrm{CNN}} = 0.031", font_size=21, color=self.accent_alt()).move_to(ax_l.c2p(0.29, 1.28))

        k_xs = np.linspace(0.0, 1.0, 129)
        k_gauss = np.exp(-0.5 * ((k_xs - 0.5) / sigma) ** 2)
        curve_k = _clamped_curve(ax_l, k_xs, k_gauss, (0.0, 1.0), (0.0, 1.40), self.accent(), stroke_width=4.0)

        leg_l = VGroup(
            _math_legend_entry(self, r"\kappa(x, y)", self.accent(), font_size=19),
            _math_legend_entry(self, r"\text{5-tap CNN}", self.accent_alt(), font_size=19),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.09).move_to(ax_l.c2p(0.80, 1.20))

        # Right framed panel: Predicted u(x) on N = 128 (periodic closure to x = 1.0)
        d128 = study["by_n"][128]
        x128 = np.append(d128["x"], 1.0)
        u_true_128 = np.append(d128["u_true"], d128["u_true"][0])
        u_cnn_128 = np.append(d128["u_cnn"], d128["u_cnn"][0])
        u_no_128 = np.append(d128["u_no"], d128["u_no"][0])

        ax_r, _, fr_r = _make_plot_axes(
            self, center=(3.42, 0.28, 0.0), x_len=5.20, y_len=3.55,
            x_range=(0.0, 1.0, 0.25), y_range=(-1.80, 2.35, 1.0),
            include_minor_x_ticks=False)
        ticks_r, xt_r, _ = _add_axis_ticks(
            self, ax_r,
            x_ticks=[(0.0, "0"), (0.5, "0.5"), (1.0, "1")],
            y_ticks=[(-1.0, "-1"), (0.0, "0"), (1.0, "1"), (2.0, "2")],
            x_range=(0.0, 1.0), y_range=(-1.80, 2.35), font_size=18)
        xr_lab = MathTex(r"x", font_size=24, color=self.ink()).next_to(xt_r, DOWN, buff=0.13)
        yr_lab = MathTex(r"u(x)\;\text{at } N=128", font_size=25, color=self.ink()).next_to(fr_r, UP, buff=0.12)

        c_true = DashedVMobject(
            _clamped_curve(ax_r, x128, u_true_128, (0.0, 1.0), (-1.75, 2.30), self.ink(), 3.0),
            num_dashes=34)
        c_true.set_z_index(10)
        c_cnn = _clamped_curve(ax_r, x128, u_cnn_128, (0.0, 1.0), (-1.75, 2.30), self.accent_alt(), 3.6)
        c_no = _clamped_curve(ax_r, x128, u_no_128, (0.0, 1.0), (-1.75, 2.30), ManimColor("#4ADE80"), 4.0)

        leg_r = VGroup(
            _math_legend_entry(self, r"\text{Exact } u(x)", self.ink(), font_size=20, dashed=True),
            _math_legend_entry(self, r"\text{5-tap CNN}", self.accent_alt(), font_size=20),
            _math_legend_entry(self, r"\text{Integral Op}", ManimColor("#4ADE80"), font_size=20),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.09).move_to(ax_r.c2p(0.73, 1.72))

        eq_vec = MathTex(
            r"f_\theta : \mathbb{R}^{N} \to \mathbb{R}^{N} \quad \text{vs.} \quad \mathcal{G}_\theta : \mathcal{A}(D) \to \mathcal{U}(D)",
            font_size=32, color=self.ink()).to_edge(DOWN, buff=0.24)
        eq_stencil = MathTex(
            r"L_{\mathrm{CNN}} = \frac{k - 1}{N} \longrightarrow 0",
            font_size=32, color=self.accent_alt()).to_edge(DOWN, buff=0.24)
        eq_kernel = MathTex(
            r"(\mathcal{G}a)(x) = \int_{D}\kappa(x,y)\,a(y)\,dy",
            font_size=32, color=self.accent()).to_edge(DOWN, buff=0.24)

        # Beat 0: Headline + vector/operator map + BOTH framed axes + N-point discrete mesh immediately
        self.play_for_beat(
            0, FadeIn(headline), Write(eq_vec),
            FadeIn(fr_l), FadeIn(ticks_l), FadeIn(xl_lab), FadeIn(yl_lab), FadeIn(mesh_dots_16),
            FadeIn(fr_r), FadeIn(ticks_r), FadeIn(xr_lab), FadeIn(yr_lab),
            total_beats=11, frac=1.00)

        # Beat 1: Reveal discrete N = 16 5-tap CNN stencil right as N grid points are explained
        self.play_for_beat(
            1, FadeIn(stems_16), FadeIn(span_tag), FadeIn(leg_l[1]),
            Indicate(eq_vec, color=self.accent_alt()), total_beats=11, frac=1.00)

        # Beat 2: Reveal continuous target function u(x) on right axes as function spaces are introduced
        self.play_for_beat(
            2, Create(c_true), FadeIn(leg_r[0]),
            Indicate(eq_vec, color=self.accent()), total_beats=11, frac=1.00)

        # Beat 3: Highlight left 5-tap stencil before mesh refinement
        self.play_for_beat(3, Indicate(stems_16, color=self.highlight(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 4: Swap bottom equation cleanly (frac=0.35 -> 1.00) to stencil width L_CNN = (k-1)/N
        self.play_for_beat(4, FadeOut(eq_vec), total_beats=11, frac=0.35)
        self.play_for_beat(4, Write(eq_stencil), total_beats=11, frac=1.00)

        # Beat 5: Shrink CNN stems N = 16 -> 64 -> 128!
        self.play_for_beat(5, Transform(stems_16, stems_64), FadeOut(mesh_dots_16), total_beats=11, frac=0.45)
        self.play_for_beat(5, Transform(stems_16, stems_128), Transform(span_tag, span_tag_128), total_beats=11, frac=1.00)

        # Beat 6: Reveal drifting coral 5-tap CNN prediction on right plot
        self.play_for_beat(6, Create(c_cnn), FadeIn(leg_r[1]), total_beats=11, frac=1.00)

        # Beat 7 & 8: Swap to continuous integral kernel equation + reveal teal bell curve kappa(x, y),
        # then draw green continuous integral operator locking onto exact u(x) cleanly before hero capture (~78%)
        self.play_for_beat(7, FadeOut(eq_stencil), total_beats=11, frac=0.35)
        self.play_for_beat(7, Write(eq_kernel), Create(curve_k), FadeIn(leg_l[0]), total_beats=11, frac=1.00)
        self.play_for_beat(
            8, Indicate(curve_k, color=self.highlight(), scale_factor=1.0),
            Create(c_no), FadeIn(leg_r[2]), total_beats=11, frac=0.55)
        self.play_for_beat(8, total_beats=11, frac=1.00)

        # Beat 9: Highlight green continuous integral operator tracking dashed Exact u(x) tightly
        self.play_for_beat(
            9, Indicate(c_no, color=ManimColor("#4ADE80"), scale_factor=1.0),
            Indicate(leg_r[2], color=ManimColor("#4ADE80")), total_beats=11, frac=1.00)

        # Beat 10: Fade out into Scene 03
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_l), FadeOut(ticks_l), FadeOut(xl_lab), FadeOut(yl_lab),
            FadeOut(stems_16), FadeOut(span_tag), FadeOut(curve_k), FadeOut(leg_l),
            FadeOut(fr_r), FadeOut(ticks_r), FadeOut(xr_lab), FadeOut(yr_lab),
            FadeOut(c_true), FadeOut(c_cnn), FadeOut(c_no), FadeOut(leg_r), FadeOut(eq_kernel))


# ---------------------------------------------------------------------------
# Scene 03: Formal Operator Learning Setup & Datasets (11 beats)
# ---------------------------------------------------------------------------

class OperatorLearningSetupScene(SciVidScene):
    scene_id = "s03_operator_learning_setup"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Axes, Create, DashedVMobject, DOWN, FadeIn, FadeOut, Indicate,
            LEFT, ManimColor, MathTex, RIGHT, Transform, UP, VGroup, Write,
        )

        headline = self.make_text("Paired functions train one shared operator map")
        headline.to_edge(UP, buff=0.34)

        ds = darcy_dataset_training_curves(n_grid=96)
        xs = ds["x"]
        p0, p2 = ds["pairs"][0], ds["pairs"][2]

        # Top-Left panel: Input field a^(j)(x) with crisp LaTeX numeric ticks and x label
        ax_a, _, fr_a = _make_plot_axes(
            self, center=(-3.32, 1.72, 0.0), x_len=5.05, y_len=1.72,
            x_range=(0.0, 1.0, 0.25), y_range=(0.0, 2.40, 1.0),
            include_minor_x_ticks=False)
        ticks_a, xt_a, _ = _add_axis_ticks(
            self, ax_a,
            x_ticks=[(0.0, "0"), (0.5, "0.5"), (1.0, "1")],
            y_ticks=[(0.0, "0"), (1.0, "1"), (2.0, "2")],
            x_range=(0.0, 1.0), y_range=(0.0, 2.40), font_size=17)
        a_hdr = MathTex(r"\text{Input } a^{(j)}(x) \sim \mu", font_size=23, color=self.accent()).next_to(fr_a, UP, buff=0.08)
        xa_lab = MathTex(r"x", font_size=21, color=self.ink()).next_to(xt_a, DOWN, buff=0.05)
        c_a0 = _clamped_curve(ax_a, xs, p0["a"], (0.0, 1.0), (0.05, 2.35), self.accent(), 3.6)
        c_a2 = _clamped_curve(ax_a, xs, p2["a"], (0.0, 1.0), (0.05, 2.35), self.accent(), 3.6)

        # Top-Right panel: Target u^(j)(x) vs G_theta(a^(j)) with numeric ticks, x label, and legend
        u_hi = 0.85
        ax_u, _, fr_u = _make_plot_axes(
            self, center=(3.42, 1.72, 0.0), x_len=5.05, y_len=1.72,
            x_range=(0.0, 1.0, 0.25), y_range=(-0.05, u_hi, 0.4),
            include_minor_x_ticks=False)
        ticks_u, xt_u, _ = _add_axis_ticks(
            self, ax_u,
            x_ticks=[(0.0, "0"), (0.5, "0.5"), (1.0, "1")],
            y_ticks=[(0.0, "0"), (0.4, "0.4"), (0.8, "0.8")],
            x_range=(0.0, 1.0), y_range=(-0.05, u_hi), font_size=17)
        u_hdr = MathTex(r"\text{Target } u^{(j)}(x)\text{ vs. }\mathcal{G}_\theta(a^{(j)})", font_size=23, color=self.ink()).next_to(fr_u, UP, buff=0.08)
        xu_lab = MathTex(r"x", font_size=21, color=self.ink()).next_to(xt_u, DOWN, buff=0.05)

        c_u0 = DashedVMobject(_clamped_curve(ax_u, xs, p0["u"], (0.0, 1.0), (-0.03, u_hi * 0.96), self.ink(), 2.8), num_dashes=28)
        c_u2 = DashedVMobject(_clamped_curve(ax_u, xs, p2["u"], (0.0, 1.0), (-0.03, u_hi * 0.96), self.ink(), 2.8), num_dashes=28)
        c_u0.set_z_index(10)
        c_u2.set_z_index(10)
        c_p0_early = _clamped_curve(ax_u, xs, ds["pred_j0_ep10"], (0.0, 1.0), (-0.03, u_hi * 0.96), self.accent_alt(), 3.6)
        c_p0_late = _clamped_curve(ax_u, xs, ds["pred_j0_ep90"], (0.0, 1.0), (-0.03, u_hi * 0.96), ManimColor("#4ADE80"), 3.8)

        leg_u = VGroup(
            _math_legend_entry(self, r"\text{Exact}", self.ink(), font_size=18, dashed=True),
            _math_legend_entry(self, r"\mathcal{G}_\theta", ManimColor("#4ADE80"), font_size=18),
        ).arrange(RIGHT, buff=0.22).move_to(ax_u.c2p(0.27, 0.72))

        # Bottom-center semi-log loss plot: +10% top headroom clears top-left border cleanly
        ax_l = Axes(
            x_range=[0.0, 100.0, 20.0], y_range=[-3.15, 0.45, 1.0],
            x_length=8.80, y_length=1.76,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False},
        ).move_to([0.25, -1.02, 0.0])
        fr_l = _frame_axes(self, ax_l, (0.0, 100.0), (-3.15, 0.45), 2.0)
        ticks_l, xt_l, yt_l = _add_axis_ticks(
            self, ax_l,
            x_ticks=[(0.0, "0"), (20.0, "20"), (40.0, "40"), (60.0, "60"), (80.0, "80"), (100.0, "100")],
            y_ticks=[(-3.0, "-3"), (-2.0, "-2"), (-1.0, "-1"), (0.0, "0")],
            x_range=(0.0, 100.0), y_range=(-3.15, 0.45), font_size=17)
        xl_lab = MathTex(r"\text{Training Epoch}", font_size=22, color=self.ink()).next_to(xt_l, DOWN, buff=0.06)
        yl_lab = MathTex(r"\log_{10}(\text{Rel. }L^2)", font_size=22, color=self.ink()).next_to(yt_l, LEFT, buff=0.14)

        c_tr = _clamped_curve(ax_l, ds["epochs"], np.log10(ds["train_l2"]), (0.0, 100.0), (-3.05, 0.35), ManimColor("#4ADE80"), 3.8)
        c_te = DashedVMobject(_clamped_curve(ax_l, ds["epochs"], np.log10(ds["test_l2"]), (0.0, 100.0), (-3.05, 0.35), self.accent_alt(), 3.4), num_dashes=28)
        leg_l = VGroup(
            _math_legend_entry(self, r"\text{Train } L^2", ManimColor("#4ADE80"), font_size=20),
            _math_legend_entry(self, r"\text{Unseen Test } L^2", self.accent_alt(), font_size=20, dashed=True),
        ).arrange(RIGHT, buff=0.45).move_to(ax_l.c2p(68.0, -0.45))

        eq_loss = MathTex(
            r"\min_{\theta}\;\frac{1}{M}\sum_{j=1}^{M}\frac{\|\mathcal{G}_\theta(a^{(j)}) - u^{(j)}\|_{L^2(D)}}{\|u^{(j)}\|_{L^2(D)}}",
            font_size=30, color=self.ink()).to_edge(DOWN, buff=0.14)
        eq_quad = MathTex(
            r"\|v\|_{L^2(D)} = \left(\int_D |v(x)|^2\,dx\right)^{1/2} \approx \left(\sum_{i=1}^{N} w_i |v(x_i)|^2\right)^{1/2}",
            font_size=27, color=self.highlight()).to_edge(DOWN, buff=0.16)

        # Beat 0 & 1: Headline + top frames with ticks & x labels + first Darcy pair (a^(1), u^(1))
        self.play_for_beat(
            0, FadeIn(headline),
            FadeIn(fr_a), FadeIn(ticks_a), FadeIn(a_hdr), FadeIn(xa_lab),
            FadeIn(fr_u), FadeIn(ticks_u), FadeIn(u_hdr), FadeIn(xu_lab),
            total_beats=11, frac=1.00)
        self.play_for_beat(1, Create(c_a0), Create(c_u0), FadeIn(leg_u[0]), total_beats=11, frac=1.00)

        # Beat 2: Cycle to jump Darcy pair j=3 then back to j=1 showing diverse family
        c_a0_copy = c_a0.copy()
        c_u0_copy = c_u0.copy()
        c_u0_copy.set_z_index(10)
        self.play_for_beat(2, Transform(c_a0, c_a2), Transform(c_u0, c_u2), total_beats=11, frac=0.50)
        self.play_for_beat(2, Transform(c_a0, c_a0_copy), Transform(c_u0, c_u0_copy), total_beats=11, frac=1.00)

        # Beat 3 & 4: Relative L2 loss objective + highlight denominator scaling
        self.play_for_beat(3, Write(eq_loss), Create(c_p0_early), total_beats=11, frac=1.00)
        self.play_for_beat(4, Indicate(eq_loss, color=self.highlight()), total_beats=11, frac=1.00)

        # Beat 5 & 6: Highlight scaling denominator on Beat 5, then swap cleanly to quadrature norm on Beat 6
        self.play_for_beat(5, Indicate(eq_loss, color=self.accent_alt()), total_beats=11, frac=1.00)
        self.play_for_beat(6, FadeOut(eq_loss), total_beats=11, frac=0.35)
        self.play_for_beat(6, Write(eq_quad), total_beats=11, frac=1.00)

        # Beat 7: Reveal lower semi-log training/test convergence curves with numeric ticks
        self.play_for_beat(
            7, FadeIn(fr_l), FadeIn(ticks_l), FadeIn(xl_lab), FadeIn(yl_lab),
            Create(c_tr), Create(c_te), FadeIn(leg_l), total_beats=11, frac=1.00)

        # Beat 8: Early coral prediction converges smoothly onto dashed truth in green!
        self.play_for_beat(8, Transform(c_p0_early, c_p0_late), FadeIn(leg_u[1]), total_beats=11, frac=1.00)

        # Beat 9: Highlight training curve settling cleanly in contrasting gold
        self.play_for_beat(9, Indicate(c_tr, color=self.highlight(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 10: Fade out into Scene 04
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_a), FadeOut(ticks_a), FadeOut(a_hdr), FadeOut(xa_lab), FadeOut(c_a0),
            FadeOut(fr_u), FadeOut(ticks_u), FadeOut(u_hdr), FadeOut(xu_lab), FadeOut(c_u0), FadeOut(c_p0_early), FadeOut(leg_u),
            FadeOut(fr_l), FadeOut(ticks_l), FadeOut(xl_lab), FadeOut(yl_lab), FadeOut(c_tr), FadeOut(c_te), FadeOut(leg_l),
            FadeOut(eq_quad))


# ---------------------------------------------------------------------------
# Scene 04: Zero-Shot Resolution Invariance Across Grids (11 beats)
# ---------------------------------------------------------------------------

class ResolutionInvarianceScene(SciVidScene):
    scene_id = "s04_resolution_invariance"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Axes, Create, DashedVMobject, Dot, DOWN, FadeIn, FadeOut, Indicate,
            Line, ManimColor, MathTex, RIGHT, Transform, UP, VGroup, Write,
        )

        headline = self.make_text("Train coarse and test fine without retraining")
        headline.to_edge(UP, buff=0.34)

        bench = resolution_invariance_benchmark(grid_sizes=(16, 32, 64, 128), alpha_op=0.015)

        def wrap_periodic(d_entry, key):
            return np.append(d_entry["x"], 1.0), np.append(d_entry[key], d_entry[key][0])

        # Left framed plot: Solution waveforms stepping N = 16 -> 32 -> 64 -> 128 all the way to x = 1.0
        ax_l, _, fr_l = _make_plot_axes(
            self, center=(-3.32, 0.28, 0.0), x_len=5.20, y_len=3.55,
            x_range=(0.0, 1.0, 0.25), y_range=(-1.28, 1.52, 0.5),
            include_minor_x_ticks=False)
        ticks_l, xt_l, _ = _add_axis_ticks(
            self, ax_l,
            x_ticks=[(0.0, "0"), (0.5, "0.5"), (1.0, "1")],
            y_ticks=[(-1.0, "-1"), (0.0, "0"), (1.0, "1")],
            x_range=(0.0, 1.0), y_range=(-1.28, 1.52), font_size=18)
        xl_lab = MathTex(r"x", font_size=24, color=self.ink()).next_to(xt_l, DOWN, buff=0.07)

        hdrs = {
            16: MathTex(r"\text{Grid } N = 16\;\text{(train)}", font_size=25, color=self.highlight()).next_to(fr_l, UP, buff=0.12),
            32: MathTex(r"\text{Grid } N = 32\;\text{(zero-shot)}", font_size=25, color=ManimColor("#4ADE80")).next_to(fr_l, UP, buff=0.12),
            64: MathTex(r"\text{Grid } N = 64\;\text{(zero-shot)}", font_size=25, color=ManimColor("#4ADE80")).next_to(fr_l, UP, buff=0.12),
            128: MathTex(r"\text{Grid } N = 128\;\text{(zero-shot)}", font_size=25, color=ManimColor("#4ADE80")).next_to(fr_l, UP, buff=0.12),
        }

        c_tr, c_no, c_cn = {}, {}, {}
        for n_val in (16, 32, 64, 128):
            entry = bench["by_n"][n_val]
            xw, yt = wrap_periodic(entry, "u_true")
            _, yn = wrap_periodic(entry, "u_no")
            _, yc = wrap_periodic(entry, "u_cnn")
            tr_m = DashedVMobject(_clamped_curve(ax_l, xw, yt, (0.0, 1.0), (-1.22, 1.46), self.ink(), 2.8), num_dashes=32)
            tr_m.set_z_index(10)
            c_tr[n_val] = tr_m
            c_no[n_val] = _clamped_curve(ax_l, xw, yn, (0.0, 1.0), (-1.22, 1.46), ManimColor("#4ADE80"), 3.8)
            c_cn[n_val] = _clamped_curve(ax_l, xw, yc, (0.0, 1.0), (-1.22, 1.46), self.accent_alt(), 3.4)

        leg_l = VGroup(
            _math_legend_entry(self, r"\text{Exact}", self.ink(), font_size=20, dashed=True),
            _math_legend_entry(self, r"\text{Neural Op}", ManimColor("#4ADE80"), font_size=20),
            _math_legend_entry(self, r"\text{Fixed CNN}", self.accent_alt(), font_size=20),
        ).arrange(RIGHT, buff=0.18).move_to(ax_l.c2p(0.50, 1.32))

        # Right framed plot: Relative L2 Error across N = 16, 32, 64, 128 with numeric ticks
        ax_r = Axes(
            x_range=[0.65, 4.35, 1.0], y_range=[-3.00, 0.35, 1.0],
            x_length=5.20, y_length=3.55,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False},
        ).move_to([3.42, 0.28, 0.0])
        fr_r = _frame_axes(self, ax_r, (0.65, 4.35), (-3.00, 0.35), 2.1)
        ticks_r, xt_r, _ = _add_axis_ticks(
            self, ax_r,
            x_ticks=[(1.0, "16"), (2.0, "32"), (3.0, "64"), (4.0, "128")],
            y_ticks=[(-3.0, "-3"), (-2.0, "-2"), (-1.0, "-1"), (0.0, "0")],
            x_range=(0.65, 4.35), y_range=(-3.00, 0.35), font_size=18)
        xr_lab = MathTex(r"\text{Test Grid } N", font_size=24, color=self.ink()).next_to(xt_r, DOWN, buff=0.07)
        yr_lab = MathTex(r"\log_{10}(\text{Rel. }L^2\text{ error})", font_size=24, color=self.ink()).next_to(fr_r, UP, buff=0.12)

        idx_x = np.array([1.0, 2.0, 3.0, 4.0], dtype=float)
        y_no = np.log10(bench["err_no"])
        y_cn = np.log10(bench["err_cnn"])
        dots_no = VGroup(*[Dot(ax_r.c2p(xv, yv), radius=0.068, color=ManimColor("#4ADE80")) for xv, yv in zip(idx_x, y_no)])
        dots_cn = VGroup(*[Dot(ax_r.c2p(xv, yv), radius=0.068, color=self.accent_alt()) for xv, yv in zip(idx_x, y_cn)])
        segs_no = VGroup(*[
            Line(ax_r.c2p(idx_x[i], y_no[i]), ax_r.c2p(idx_x[i + 1], y_no[i + 1]), color=ManimColor("#4ADE80"), stroke_width=4.0)
            for i in range(3)
        ])
        segs_cn = VGroup(*[
            Line(ax_r.c2p(idx_x[i], y_cn[i]), ax_r.c2p(idx_x[i + 1], y_cn[i + 1]), color=self.accent_alt(), stroke_width=3.8)
            for i in range(3)
        ])

        lbl_cn_err = MathTex(
            rf"\text{{CNN: }}{bench['err_cnn'][0] * 100:.1f}\% \to {bench['err_cnn'][-1] * 100:.0f}\%",
            font_size=21, color=self.accent_alt()).move_to(ax_r.c2p(3.05, -1.08))
        lbl_no_err = MathTex(
            rf"\text{{Neural Op flat: }}{bench['err_no'][-1] * 100:.1f}\%",
            font_size=21, color=ManimColor("#4ADE80")).move_to(ax_r.c2p(2.60, -2.55))

        eq_lim = MathTex(
            r"\lim_{N \to \infty}\left\|\mathcal{G}_\theta^{(N)}(a_N) - \mathcal{G}_\theta(a)\right\|_{L^2(D)} = 0",
            font_size=32, color=self.ink()).to_edge(DOWN, buff=0.24)
        eq_dim = MathTex(
            r"\dim(\theta)\text{ is independent of mesh size } N \quad (N_{\mathrm{train}}=16 \to N_{\mathrm{test}}=128)",
            font_size=27, color=self.highlight()).to_edge(DOWN, buff=0.24)

        yl_hdr = hdrs[16]
        cur_tr = c_tr[16]
        cur_no = c_no[16]
        cur_cn = c_cn[16]

        # Beat 0 & 1: Headline + limit equation + left frame with exact N=16 wave
        self.play_for_beat(0, FadeIn(headline), Write(eq_lim), total_beats=11, frac=1.00)
        self.play_for_beat(
            1, FadeIn(fr_l), FadeIn(ticks_l), FadeIn(xl_lab), FadeIn(yl_hdr),
            Create(cur_tr), FadeIn(leg_l), Indicate(eq_lim, color=self.accent()),
            total_beats=11, frac=1.00)

        # Beat 2 & 3: Reveal right error-scaling axes frame + swap to dim(theta) equation
        self.play_for_beat(
            2, FadeIn(fr_r), FadeIn(ticks_r), FadeIn(xr_lab), FadeIn(yr_lab),
            Indicate(eq_lim, color=ManimColor("#4ADE80")), total_beats=11, frac=1.00)
        self.play_for_beat(3, FadeOut(eq_lim), total_beats=11, frac=0.35)
        self.play_for_beat(3, Write(eq_dim), total_beats=11, frac=1.00)

        # Beat 4 & 5: Show BOTH Neural Op AND Fixed CNN cleanly at N = 16 (train) + initial dots on right chart
        self.play_for_beat(
            4, Create(cur_cn), Create(cur_no), FadeIn(dots_cn[0]), FadeIn(dots_no[0]),
            total_beats=11, frac=1.00)
        self.play_for_beat(
            5, Indicate(dots_no[0], color=self.highlight()), Indicate(dots_cn[0], color=self.highlight()),
            total_beats=11, frac=1.00)

        # Beat 6: Step smoothly N = 32 -> 64 -> 128 synced to spoken numbers, building right error curves!
        self.play_for_beat(
            6, Transform(yl_hdr, hdrs[32]), Transform(cur_tr, c_tr[32]),
            Transform(cur_no, c_no[32]), Transform(cur_cn, c_cn[32]),
            Create(segs_no[0]), FadeIn(dots_no[1]), Create(segs_cn[0]), FadeIn(dots_cn[1]),
            total_beats=11, frac=0.35, max_anim_s=1.20)
        self.play_for_beat(
            6, Transform(yl_hdr, hdrs[64]), Transform(cur_tr, c_tr[64]),
            Transform(cur_no, c_no[64]), Transform(cur_cn, c_cn[64]),
            Create(segs_no[1]), FadeIn(dots_no[2]), Create(segs_cn[1]), FadeIn(dots_cn[2]),
            total_beats=11, frac=0.68, max_anim_s=1.20)
        self.play_for_beat(
            6, Transform(yl_hdr, hdrs[128]), Transform(cur_tr, c_tr[128]),
            Transform(cur_no, c_no[128]), Transform(cur_cn, c_cn[128]),
            Create(segs_no[2]), FadeIn(dots_no[3]), Create(segs_cn[2]), FadeIn(dots_cn[3]),
            total_beats=11, frac=1.00, max_anim_s=1.20)

        # Beat 7: Highlight flat green Neural Op at N = 128 + reveal Neural Op badge
        self.play_for_beat(
            7, Indicate(cur_no, color=self.highlight(), scale_factor=1.0), FadeIn(lbl_no_err),
            total_beats=11, frac=1.00)

        # Beat 8: Highlight coral Fixed CNN blowup at N = 128 + reveal CNN error badge BEFORE hero capture (~78%)
        self.play_for_beat(
            8, Indicate(cur_cn, color=self.highlight(), scale_factor=1.0), FadeIn(lbl_cn_err),
            total_beats=11, frac=1.00)

        # Beat 9: Emphasize completed right log error curves as host quotes 60% vs 1%
        self.play_for_beat(
            9, Indicate(segs_cn, color=self.highlight(), scale_factor=1.0),
            Indicate(segs_no, color=self.highlight(), scale_factor=1.0),
            total_beats=11, frac=1.00)

        # Beat 10: Fade out into Scene 05
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_l), FadeOut(ticks_l), FadeOut(xl_lab), FadeOut(yl_hdr),
            FadeOut(cur_tr), FadeOut(cur_no), FadeOut(cur_cn), FadeOut(leg_l),
            FadeOut(fr_r), FadeOut(ticks_r), FadeOut(xr_lab), FadeOut(yr_lab),
            FadeOut(segs_cn), FadeOut(dots_cn), FadeOut(lbl_cn_err),
            FadeOut(segs_no), FadeOut(dots_no), FadeOut(lbl_no_err), FadeOut(eq_dim))


# ---------------------------------------------------------------------------
# Scene 05: Kernel Integral Layers & Green's Function Bridge (12 beats)
# ---------------------------------------------------------------------------

class KernelIntegralLayersScene(SciVidScene):
    scene_id = "s05_kernel_integral_layers"
    default_duration_s = 86.0

    def construct(self):
        from manim import (
            Create, DashedLine, Dot, DOWN, FadeIn, FadeOut, Indicate,
            ManimColor, MathTex, Polygon, RIGHT, Transform, UP, VGroup, Write,
        )

        headline = self.make_text("Integral layers couple every point globally")
        headline.to_edge(UP, buff=0.34)

        gq1 = green_kernel_quadrature_1d(n_grid=129, query_x=0.42, kernel="green")
        gq2 = green_kernel_quadrature_1d(n_grid=129, query_x=0.68, kernel="green")
        ys = gq1["y"]

        # Left panel: Source v(y), Green tent 4*G(x*, y), and shaded integrand product
        ax_l, _, fr_l = _make_plot_axes(
            self, center=(-3.32, 0.22, 0.0), x_len=5.20, y_len=3.50,
            x_range=(0.0, 1.0, 0.25), y_range=(-1.02, 1.62, 0.5),
            include_minor_x_ticks=False)
        ticks_l, xt_l, _ = _add_axis_ticks(
            self, ax_l,
            x_ticks=[(0.0, "0"), (0.5, "0.5"), (1.0, "1")],
            y_ticks=[(-1.0, "-1"), (0.0, "0"), (1.0, "1")],
            x_range=(0.0, 1.0), y_range=(-1.02, 1.62), font_size=18)
        xl_lab = MathTex(r"y \in D = [0, 1]", font_size=24, color=self.ink()).next_to(xt_l, DOWN, buff=0.07)
        yl_lab = MathTex(r"\text{Integrand at } x^*", font_size=25, color=self.ink()).next_to(fr_l, UP, buff=0.18)

        c_v = _clamped_curve(ax_l, ys, gq1["v"], (0.0, 1.0), (-0.98, 1.56), self.accent(), 3.4)
        c_g1 = _clamped_curve(ax_l, ys, 4.0 * gq1["k_slice"], (0.0, 1.0), (-0.98, 1.56), self.accent_alt(), 3.8)
        c_g2 = _clamped_curve(ax_l, ys, 4.0 * gq2["k_slice"], (0.0, 1.0), (-0.98, 1.56), self.accent_alt(), 3.8)

        def shade_poly(prod_vals):
            pts = [ax_l.c2p(0.0, 0.0)]
            for yv, pv in zip(ys, 4.0 * prod_vals):
                pts.append(ax_l.c2p(float(yv), max(-0.98, min(1.56, float(pv)))))
            pts.append(ax_l.c2p(1.0, 0.0))
            return Polygon(*pts, fill_color=self.highlight(), fill_opacity=0.35, stroke_width=0.0)

        area_1 = shade_poly(gq1["integrand"])
        area_2 = shade_poly(gq2["integrand"])
        # Stop vertical red dashed query line strictly BELOW the top legend row (y = 1.12 vs legend y = 1.44)
        vline_1 = DashedLine(ax_l.c2p(0.42, -1.02), ax_l.c2p(0.42, 1.12), color=self.accent_alt(), stroke_width=2.0)
        vline_2 = DashedLine(ax_l.c2p(0.68, -1.02), ax_l.c2p(0.68, 1.12), color=self.accent_alt(), stroke_width=2.0)

        leg_l = VGroup(
            _math_legend_entry(self, r"v(y)", self.accent(), font_size=20),
            _math_legend_entry(self, r"4G(x^*, y)", self.accent_alt(), font_size=20),
            _math_legend_entry(self, r"G \cdot v\text{ area}", self.highlight(), font_size=20),
        ).arrange(RIGHT, buff=0.16).move_to(ax_l.c2p(0.50, 1.44))

        # Right panel: Resulting smooth global integral output (Kv)(x) with y=0 reference line & clean title buff
        out_lo, out_hi = -0.012, 0.032
        ax_r, _, fr_r = _make_plot_axes(
            self, center=(3.42, 0.22, 0.0), x_len=5.20, y_len=3.50,
            x_range=(0.0, 1.0, 0.25), y_range=(out_lo, out_hi, 0.01),
            include_minor_x_ticks=False)
        ticks_r, xt_r, _ = _add_axis_ticks(
            self, ax_r,
            x_ticks=[(0.0, "0"), (0.5, "0.5"), (1.0, "1")],
            y_ticks=[(-0.01, "-0.01"), (0.0, "0"), (0.01, "0.01"), (0.02, "0.02")],
            x_range=(0.0, 1.0), y_range=(out_lo, out_hi), font_size=17)
        xr_lab = MathTex(r"x \in D = [0, 1]", font_size=24, color=self.ink()).next_to(xt_r, DOWN, buff=0.07)
        yr_lab = MathTex(r"(\mathcal{K}v)(x) = \int_D G(x,y)\,v(y)\,dy", font_size=23, color=ManimColor("#4ADE80")).next_to(fr_r, UP, buff=0.26)

        zero_line_r = DashedLine(
            ax_r.c2p(0.0, 0.0), ax_r.c2p(1.0, 0.0),
            color=ManimColor("#7A8CA8"), stroke_width=1.6, dash_length=0.10)
        c_out = _clamped_curve(ax_r, ys, gq1["out"], (0.0, 1.0), (out_lo, out_hi), ManimColor("#4ADE80"), 4.2)
        dot_q1 = Dot(ax_r.c2p(0.42, gq1["val_at_x"]), radius=0.09, color=self.highlight())
        dot_q2 = Dot(ax_r.c2p(0.68, gq2["val_at_x"]), radius=0.09, color=self.highlight())

        eq_green = MathTex(
            r"G(x, y) = \min(x, y)\bigl(1 - \max(x, y)\bigr) \quad \text{for } -u'' = f",
            font_size=30, color=self.accent_alt()).to_edge(DOWN, buff=0.22)
        eq_layer = VGroup(
            MathTex(r"v_{\ell+1}(x)", font_size=32, color=ManimColor("#4ADE80")),
            MathTex("=", font_size=32, color=self.ink()),
            MathTex(r"\sigma\!\left(W v_\ell(x) + \int_{D}\kappa_\phi(x, y)\,v_\ell(y)\,dy\right)", font_size=32, color=self.accent()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.20)
        cost_badge = MathTex(r"\text{Direct quadrature cost: }\mathcal{O}(N^2)", font_size=22, color=self.accent_alt()).move_to(ax_r.c2p(0.66, 0.0265))

        # Beat 0 & 1: Headline + left frame with numeric ticks + source field v(y)
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr_l), FadeIn(ticks_l), FadeIn(xl_lab), FadeIn(yl_lab), total_beats=12, frac=1.00)
        self.play_for_beat(1, Create(c_v), FadeIn(leg_l[0]), total_beats=12, frac=1.00)

        # Beat 2 & 3: Write Green's function formula + draw coral tent G(x*, y)
        self.play_for_beat(2, Write(eq_green), total_beats=12, frac=1.00)
        self.play_for_beat(3, Create(c_g1), Create(vline_1), FadeIn(leg_l[1]), total_beats=12, frac=1.00)

        # Beat 4 & 5: Shade gold integrand area + reveal right panel with zero line and output dot
        self.play_for_beat(4, FadeIn(area_1), FadeIn(leg_l[2]), total_beats=12, frac=1.00)
        self.play_for_beat(
            5, FadeIn(fr_r), FadeIn(ticks_r), FadeIn(xr_lab), FadeIn(yr_lab),
            Create(zero_line_r), FadeIn(dot_q1), total_beats=12, frac=1.00)

        # Beat 6: Swap bottom equation cleanly (frac=0.35 -> 1.00) to neural kernel layer!
        self.play_for_beat(6, FadeOut(eq_green), total_beats=12, frac=0.35)
        self.play_for_beat(6, Write(eq_layer), total_beats=12, frac=1.00)

        # Beat 7 & 8: Highlight pointwise map W + integral + activation sigma
        self.play_for_beat(7, Indicate(eq_layer[2], color=self.highlight()), total_beats=12, frac=1.00)
        self.play_for_beat(8, Indicate(eq_layer[0], color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 9: Trace full integral output curve (Kv)(x) and sweep query x* across domain!
        self.play_for_beat(
            9, Create(c_out), Transform(c_g1, c_g2), Transform(area_1, area_2),
            Transform(vline_1, vline_2), Transform(dot_q1, dot_q2),
            total_beats=12, frac=1.00)

        # Beat 10: Reveal O(N^2) direct summation cost bottleneck
        self.play_for_beat(10, Write(cost_badge), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Part II (DeepONet)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_l), FadeOut(ticks_l), FadeOut(xl_lab), FadeOut(yl_lab),
            FadeOut(c_v), FadeOut(c_g1), FadeOut(area_1), FadeOut(vline_1), FadeOut(leg_l),
            FadeOut(fr_r), FadeOut(ticks_r), FadeOut(xr_lab), FadeOut(yr_lab),
            FadeOut(zero_line_r), FadeOut(c_out), FadeOut(dot_q1), FadeOut(cost_badge),
            FadeOut(eq_layer))
