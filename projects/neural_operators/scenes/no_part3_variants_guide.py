"""Part III Manim scenes (s11 through s15): 3D Geo-FNO & GNO Geometry Mapping,
Physics-Informed PINO Residual Loss, Wavelet & Laplace Operators, Aliasing & CNO
Anti-Aliasing, and Operator Selection Guide & Recap."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from no_solvers import (
    _apply_opacity_scale,
    _capture_opacity_targets,
    _clamped_curve,
    _fade_3d_overlay,
    _frame_axes,
    _heat_hex,
    _make_cube_wireframe,
    _make_plot_axes,
    _math_legend_entry,
    aliasing_nyquist_demo,
    geofno_diffeomorphism_3d,
    pino_residual_study,
    wavelet_vs_fourier_localization,
)


# ---------------------------------------------------------------------------
# Scene 11: 3D Geo-FNO Deformed Domain Morphing to Uniform Cube & GNO Ball (12 beats)
# ---------------------------------------------------------------------------

class GnoGeoFno3DScene(SciVid3DScene):
    scene_id = "s11_gno_geofno_geometry_3d"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            DEGREES, Dot3D, DOWN, FadeIn, FadeOut, Indicate, Line,
            ManimColor, MathTex, RIGHT, UP, UpdateFromAlphaFunc, VGroup, VMobject, interpolate_color,
        )

        self.set_camera_orientation(phi=60 * DEGREES, theta=-48 * DEGREES)

        headline = self.make_text("Coordinate warps bend curved shapes onto cubes")
        headline.to_edge(UP, buff=0.34)

        cx, cy, cz = 0.0, 0.0, 0.0
        side = 3.05
        half = 0.5 * side
        cube_center = np.array([cx, cy, cz])
        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.35)

        geo = geofno_diffeomorphism_3d(nx=5, ny=5, nz=4, radius=0.72)
        phys_g = geo["phys_grid"]
        lat_g = geo["lat_grid"]
        pres = geo["pressure"]
        p_min, p_max = float(np.min(pres)), float(np.max(pres))
        scale_3d = half * 0.80

        def build_3d_lattice(grid_arr, line_col, line_op=0.68):
            nx_i, ny_i, nz_i, _ = grid_arr.shape
            grp = VGroup()
            l_col = ManimColor(line_col)
            for j in range(ny_i):
                for k in range(nz_i):
                    pts = [cube_center + grid_arr[i, j, k] * scale_3d for i in range(nx_i)]
                    vm = VMobject(color=l_col, stroke_width=1.9, stroke_opacity=line_op)
                    vm.set_points_as_corners(pts)
                    grp.add(vm)
            for i in range(nx_i):
                for k in range(nz_i):
                    pts = [cube_center + grid_arr[i, j, k] * scale_3d for j in range(ny_i)]
                    vm = VMobject(color=l_col, stroke_width=1.6, stroke_opacity=line_op * 0.88)
                    vm.set_points_as_corners(pts)
                    grp.add(vm)
            for i in (0, nx_i // 2, nx_i - 1):
                for j in (0, ny_i // 2, ny_i - 1):
                    pts = [cube_center + grid_arr[i, j, k] * scale_3d for k in range(nz_i)]
                    vm = VMobject(color=l_col, stroke_width=1.6, stroke_opacity=line_op * 0.85)
                    vm.set_points_as_corners(pts)
                    grp.add(vm)
            return grp

        phys_mesh = build_3d_lattice(phys_g, "#58C4DD", line_op=0.80)
        lat_mesh = build_3d_lattice(lat_g, "#4ADE80", line_op=0.84)
        phys_pts_0 = [m.points.copy() for m in phys_mesh]
        lat_pts_0 = [m.points.copy() for m in lat_mesh]

        # Colored pressure vertices on curved physical surface (fast low-poly unshaded Dot3D)
        node_dots = VGroup()
        for i in range(phys_g.shape[0]):
            for j in range(phys_g.shape[1]):
                for k in (0, phys_g.shape[2] - 1):
                    pn = (float(pres[i, j, k]) - p_min) / max(1e-6, p_max - p_min)
                    pt = cube_center + phys_g[i, j, k] * scale_3d
                    node_dots.add(Dot3D(
                        point=pt, radius=0.048, resolution=(3, 4),
                        color=ManimColor(_heat_hex(pn)),
                    ).set_shade_in_3d(False))
        node_targets = _capture_opacity_targets(node_dots)

        # 3D GNO neighbor ball B_r(x_q) + message-passing edges on physical points
        q_w = cube_center + geo["q_pt"] * scale_3d
        r_w = geo["radius"] * scale_3d
        gno_grp = VGroup()
        ths = np.linspace(0.0, 2.0 * math.pi, 49)
        for plane in ("xy", "xz", "yz"):
            if plane == "xy":
                pts = [q_w + np.array([r_w * math.cos(t), r_w * math.sin(t), 0.0]) for t in ths]
            elif plane == "xz":
                pts = [q_w + np.array([r_w * math.cos(t), 0.0, r_w * math.sin(t)]) for t in ths]
            else:
                pts = [q_w + np.array([0.0, r_w * math.cos(t), r_w * math.sin(t)]) for t in ths]
            ring = VMobject(color=self.accent(), stroke_width=2.6, stroke_opacity=0.85)
            ring.set_points_as_corners(pts)
            gno_grp.add(ring)
        for nb in geo["nbr_pts"]:
            nb_w = cube_center + nb * scale_3d
            gno_grp.add(Line(q_w, nb_w, color=self.accent_alt(), stroke_width=3.2))
            gno_grp.add(Dot3D(point=nb_w, radius=0.055, resolution=(3, 4), color=self.highlight()).set_shade_in_3d(False))
        gno_grp.add(Dot3D(point=q_w, radius=0.085, resolution=(3, 4), color=self.accent_alt()).set_shade_in_3d(False))
        gno_targets = _capture_opacity_targets(gno_grp)

        # Keep 3D cube pinned to pure screen-left while ambient camera rotates smoothly
        s_left = 1.85
        th0 = float(self.camera.get_theta())
        cur_offset = [np.array([s_left * math.sin(th0), -s_left * math.cos(th0), 0.0])]
        for mobj in (cube, phys_mesh, node_dots):
            mobj.shift(cur_offset[0])
        tracked_3d = [cube, phys_mesh, node_dots]

        def sync_screen_left(_dt):
            th = float(self.camera.get_theta())
            target = np.array([s_left * math.sin(th), -s_left * math.cos(th), 0.0])
            delta = target - cur_offset[0]
            if float(np.linalg.norm(delta)) > 1e-9:
                for mobj in tracked_3d:
                    mobj.shift(delta)
                cur_offset[0] = target

        def make_morph_anim(pts_from, pts_to, col_from, col_to):
            c0 = ManimColor(col_from)
            c1 = ManimColor(col_to)

            def _upd(grp, alpha):
                off = cur_offset[0]
                col = interpolate_color(c0, c1, alpha)
                for sub, p0, p1 in zip(grp, pts_from, pts_to):
                    sub.set_points(p0 * (1.0 - alpha) + p1 * alpha + off)
                    sub.set_stroke(color=col)

            return UpdateFromAlphaFunc(phys_mesh, _upd, suspend_mobject_updating=False)

        # Fixed-in-frame right HUD (strict stroke vs text separation)
        eq_geo = VGroup(
            MathTex(r"\phi", font_size=36, color=self.highlight()),
            MathTex(":", font_size=36, color=self.ink()),
            MathTex(r"D_{\mathrm{phys}} \longrightarrow [0, 1]^3", font_size=34, color=ManimColor("#4ADE80")),
        ).arrange(RIGHT, buff=0.20).move_to([3.55, 1.95, 0.0])

        jac_tag = MathTex(rf"\det(J_\phi) = {geo['det_jac']:.2f} > 0\;\text{{(invertible)}}", font_size=24, color=ManimColor("#4ADE80")).move_to([3.55, 1.15, 0.0])

        g_sw = Line([1.82, 0.25, 0.0], [2.28, 0.25, 0.0], color=self.accent(), stroke_width=4.8)
        g_tx = MathTex(r"\text{GNO ball } B_r(x)", font_size=25, color=self.accent()).next_to(g_sw, RIGHT, buff=0.14)
        h_sw = Line([1.82, -0.45, 0.0], [2.28, -0.45, 0.0], color=self.highlight(), stroke_width=4.8)
        h_tx = MathTex(r"\text{GINO: GNO} + \text{FNO}", font_size=25, color=self.highlight()).next_to(h_sw, RIGHT, buff=0.14)

        eq_gno = MathTex(
            r"(\mathcal{K}_{\mathrm{GNO}} v)(x) = \sum_{y \in B_r(x)} \kappa_\theta(x, y)\,v(y)\,w_y",
            font_size=31, color=self.ink()).to_edge(DOWN, buff=0.26)

        stroke_hud = [g_sw, h_sw]
        text_hud = [headline, eq_geo, jac_tag, g_tx, h_tx, eq_gno]
        self.add_fixed_in_frame_mobjects(*stroke_hud, *text_hud)
        for m in stroke_hud:
            m.set_fill(opacity=0.0)
            m.set_stroke(opacity=0.0)
        for m in text_hud:
            m.set_opacity(0.0)

        # Beat 0 & 1: Headline + cube, then curved 3D physical mesh + start smooth ambient rotation on Beat 1!
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(cube), total_beats=12, frac=1.00)
        self.play_for_beat(1, FadeIn(phys_mesh), FadeIn(node_dots), total_beats=12, frac=0.45)
        for mobj in (cube, phys_mesh, node_dots, gno_grp):
            mobj.add_updater(lambda _m: None)
        self.begin_ambient_camera_rotation(rate=0.045)
        self.add_updater(sync_screen_left)
        self.play_for_beat(1, total_beats=12, frac=1.00)

        # Beat 2 & 3: Geo-FNO map phi: D_phys -> [0,1]^3 + smooth 3D morph to uniform cube while orbiting!
        self.play_for_beat(2, eq_geo.animate.set_opacity(1.0), _fade_3d_overlay(node_dots, node_targets, 1.0, 0.0), total_beats=12, frac=1.00)
        tracked_3d.remove(node_dots)
        self.remove(node_dots)
        self.play_for_beat(3, make_morph_anim(phys_pts_0, lat_pts_0, "#58C4DD", "#4ADE80"), total_beats=12, frac=1.00)

        # Beat 4 & 5: Positive forward Jacobian determinant tag + morph back to physical curved domain
        self.play_for_beat(4, jac_tag.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(5, make_morph_anim(lat_pts_0, phys_pts_0, "#4ADE80", "#58C4DD"), total_beats=12, frac=1.00)

        # Beat 6 & 7: Reveal GNO neighbor sphere B_r(x) + message-passing edges in 3D!
        self.play_for_beat(6, g_sw.animate.set_stroke(opacity=1.0), g_tx.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        _apply_opacity_scale(gno_targets, 0.0)
        gno_grp.shift(cur_offset[0])
        self.add(gno_grp)
        tracked_3d.append(gno_grp)
        self.play_for_beat(7, _fade_3d_overlay(gno_grp, gno_targets, 0.0, 1.0), total_beats=12, frac=1.00)

        # Beat 8 & 9: Bottom GNO integral equation + hybrid GINO callout while box glides continuously
        self.play_for_beat(8, eq_gno.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(9, h_sw.animate.set_stroke(opacity=1.0), h_tx.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 10: Final highlight bridging into scarce-data PINO
        self.play_for_beat(10, Indicate(eq_gno, color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 11: Stop ambient rotation cleanly before fade out into Scene 12
        hold_until = self.cue_seconds() - 0.87
        if hold_until > self._used_s + 0.05:
            self.play_to(hold_until)
        self.stop_ambient_camera_rotation()
        self.remove_updater(sync_screen_left)
        for mobj in tracked_3d:
            mobj.clear_updaters()
        self.fade_out_at_end(
            FadeOut(cube), FadeOut(phys_mesh), FadeOut(gno_grp),
            *[m.animate.set_stroke(opacity=0.0) for m in stroke_hud],
            *[m.animate.set_opacity(0.0) for m in text_hud])


# ---------------------------------------------------------------------------
# Scene 12: Physics-Informed Neural Operator (PINO) PDE Residual Loss (11 beats)
# ---------------------------------------------------------------------------

class PinoPhysicsResidualScene(SciVidScene):
    scene_id = "s12_pino_physics_residual"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Axes, Create, DashedVMobject, DOWN, FadeIn, FadeOut, Indicate,
            LEFT, ManimColor, MathTex, RIGHT, UP, VGroup, Write,
        )

        headline = self.make_text("PDE residual penalties guide unseen out-of-distribution inputs")
        headline.to_edge(UP, buff=0.34)

        pino = pino_residual_study(budget_m=15, regime="ood")
        xs = pino["x"]
        y_lo = min(float(np.min(pino["u_true"])), float(np.min(pino["u_data"]))) - 0.14
        y_hi = max(float(np.max(pino["u_true"])), float(np.max(pino["u_data"]))) + 0.24

        # Left panel: OOD test reaction-diffusion solution (Exact vs Data-only vs PINO)
        ax_l, _, fr_l = _make_plot_axes(
            self, center=(-3.25, 0.25, 0.0), x_len=5.35, y_len=3.60,
            x_range=(0.0, 1.0, 0.25), y_range=(y_lo, y_hi, 0.4))
        xl_lab = MathTex(r"x \in [0, 1]", font_size=26, color=self.ink()).next_to(fr_l, DOWN, buff=0.10)
        yl_lab = MathTex(r"\text{Unseen OOD test } (M=15)", font_size=25, color=self.ink()).next_to(fr_l, UP, buff=0.10)

        c_true = DashedVMobject(_clamped_curve(ax_l, xs, pino["u_true"], (0.0, 1.0), (y_lo, y_hi), self.ink(), 2.8), num_dashes=32)
        c_true.set_z_index(10)
        c_data = _clamped_curve(ax_l, xs, pino["u_data"], (0.0, 1.0), (y_lo, y_hi), self.highlight(), 3.6)
        c_pino = _clamped_curve(ax_l, xs, pino["u_pino"], (0.0, 1.0), (y_lo, y_hi), ManimColor("#4ADE80"), 4.2)

        leg_l = VGroup(
            _math_legend_entry(self, r"\text{Exact}", self.ink(), font_size=19, dashed=True),
            _math_legend_entry(self, r"\text{Data }(\lambda=0)", self.highlight(), font_size=19),
            _math_legend_entry(self, r"\text{PINO }(\lambda=1.5)", ManimColor("#4ADE80"), font_size=19),
        ).arrange(RIGHT, buff=0.12).move_to(ax_l.c2p(0.50, y_hi - 0.09 * (y_hi - y_lo)) + LEFT * 0.18)

        # Right panel: Semi-log Solution L2 error & PDE residual vs physics weight lambda_PDE
        ax_r = Axes(
            x_range=[0.0, 5.0, 1.0], y_range=[-3.6, 0.2, 1.0],
            x_length=5.35, y_length=3.60,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False},
        ).move_to([3.25, 0.25, 0.0])
        fr_r = _frame_axes(self, ax_r, (0.0, 5.0), (-3.6, 0.2), 2.0)
        xr_lab = MathTex(r"\text{Physics weight } \lambda_{\mathrm{PDE}}", font_size=26, color=self.ink()).next_to(fr_r, DOWN, buff=0.10)
        yr_lab = MathTex(r"\log_{10}(\text{Error \& residual})", font_size=25, color=self.ink()).next_to(fr_r, UP, buff=0.10)

        lams = pino["lam_grid"]
        c_l2 = _clamped_curve(ax_r, lams, np.log10(pino["l2_curve"]), (0.0, 5.0), (-3.5, 0.1), ManimColor("#4ADE80"), 4.0)
        c_res = DashedVMobject(_clamped_curve(ax_r, lams, np.log10(pino["res_curve"]), (0.0, 5.0), (-3.5, 0.1), self.accent_alt(), 3.6), num_dashes=28)

        leg_r = VGroup(
            _math_legend_entry(self, r"\text{Solution } L^2", ManimColor("#4ADE80"), font_size=21),
            _math_legend_entry(self, r"\text{PDE residual}", self.accent_alt(), font_size=21, dashed=True),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to(ax_r.c2p(3.45, -0.65))

        eq_pino = VGroup(
            MathTex(r"\mathcal{L}(\theta)", font_size=32, color=self.ink()),
            MathTex("=", font_size=32, color=self.ink()),
            MathTex(r"\mathcal{L}_{\mathrm{data}}(\theta)", font_size=32, color=self.highlight()),
            MathTex("+", font_size=32, color=self.ink()),
            MathTex(r"\lambda_{\mathrm{PDE}}\,\|\mathcal{N}(a, \mathcal{G}_\theta(a))\|_{L^2(D)}^2", font_size=32, color=ManimColor("#4ADE80")),
        ).arrange(RIGHT, buff=0.18).to_edge(DOWN, buff=0.26)

        # Beat 0 & 1: Headline + PINO composite loss equation
        self.play_for_beat(0, FadeIn(headline), total_beats=11, frac=1.00)
        self.play_for_beat(1, Write(eq_pino), total_beats=11, frac=1.00)

        # Beat 2, 3 & 4: Highlight data term & PDE residual term N(a, G_theta(a)) (no 8s empty-plot hold!)
        self.play_for_beat(2, Indicate(eq_pino[2], color=self.ink(), scale_factor=1.0), total_beats=11, frac=1.00)
        self.play_for_beat(3, Indicate(eq_pino[4], color=self.highlight(), scale_factor=1.0), total_beats=11, frac=1.00)
        self.play_for_beat(4, Indicate(eq_pino[4], color=self.accent(), scale_factor=1.0), total_beats=11, frac=0.50)
        self.play_for_beat(4, Indicate(eq_pino[4], color=self.highlight(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 5 & 6: Fade in left axes WITH exact OOD curve right away, then gold Data-only FNO drifting!
        self.play_for_beat(5, FadeIn(fr_l), FadeIn(xl_lab), FadeIn(yl_lab), Create(c_true), FadeIn(leg_l[0]), total_beats=11, frac=1.00)
        self.play_for_beat(6, Create(c_data), FadeIn(leg_l[1]), total_beats=11, frac=1.00)

        # Beat 7: Turn on lambda_PDE = 1.5 -> green PINO curve locks onto dashed truth!
        self.play_for_beat(7, Create(c_pino), FadeIn(leg_l[2]), total_beats=11, frac=1.00)

        # Beat 8 & 9: Right semi-log convergence curve vs lambda_PDE + contrasting gold highlight
        self.play_for_beat(8, FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), Create(c_l2), Create(c_res), FadeIn(leg_r), total_beats=11, frac=1.00)
        self.play_for_beat(9, Indicate(c_l2, color=self.highlight(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 10: Fade out into Scene 13 (Wavelet & Laplace)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_l), FadeOut(xl_lab), FadeOut(yl_lab),
            FadeOut(c_true), FadeOut(c_data), FadeOut(c_pino), FadeOut(leg_l),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab), FadeOut(c_l2), FadeOut(c_res), FadeOut(leg_r),
            FadeOut(eq_pino))


# ---------------------------------------------------------------------------
# Scene 13: Wavelet & Laplace Neural Operators (11 beats)
# ---------------------------------------------------------------------------

class WaveletLaplaceOperatorsScene(SciVidScene):
    scene_id = "s13_wavelet_laplace_operators"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Create, DashedVMobject, DOWN, FadeIn, FadeOut, Indicate, LEFT,
            ManimColor, MathTex, RIGHT, UP, VGroup, Write,
        )

        headline = self.make_text("Localized wavelets and damped poles stop ringing")
        headline.to_edge(UP, buff=0.34)

        wl = wavelet_vs_fourier_localization(n_grid=128, budget_k=10)
        xs = wl["x"]

        # Left panel: Sharp step front (K = 10 coeffs): Fourier Gibbs ringing vs crisp Haar wavelet
        ax_l, _, fr_l = _make_plot_axes(
            self, center=(-3.25, 0.25, 0.0), x_len=5.35, y_len=3.60,
            x_range=(0.0, 1.0, 0.25), y_range=(-0.65, 1.55, 0.5))
        xl_lab = MathTex(r"x \in [0, 1]", font_size=26, color=self.ink()).next_to(fr_l, DOWN, buff=0.10)
        yl_lab = MathTex(r"\text{Sharp jump }(K=10\text{ coeffs})", font_size=24, color=self.ink()).next_to(fr_l, UP, buff=0.10)

        c_st_ex = DashedVMobject(_clamped_curve(ax_l, xs, wl["u_step"], (0.0, 1.0), (-0.60, 1.50), self.ink(), 2.8), num_dashes=32)
        c_st_fo = _clamped_curve(ax_l, xs, wl["u_step_fourier"], (0.0, 1.0), (-0.60, 1.50), self.accent_alt(), 3.4)
        c_st_ha = _clamped_curve(ax_l, xs, wl["u_step_haar"], (0.0, 1.0), (-0.60, 1.50), ManimColor("#4ADE80"), 4.0)

        leg_l = VGroup(
            _math_legend_entry(self, r"\text{Exact}", self.ink(), font_size=20),
            _math_legend_entry(self, r"\text{Fourier (Gibbs)}", self.accent_alt(), font_size=20),
            _math_legend_entry(self, r"\text{Haar WNO}", ManimColor("#4ADE80"), font_size=20),
        ).arrange(RIGHT, buff=0.14).move_to(ax_l.c2p(0.50, 1.40))

        # Right panel: Non-periodic damped transient e^{-4.2 t} sin(10 pi t): Laplace poles vs Fourier
        ax_r, _, fr_r = _make_plot_axes(
            self, center=(3.25, 0.25, 0.0), x_len=5.35, y_len=3.60,
            x_range=(0.0, 1.0, 0.25), y_range=(-0.95, 1.15, 0.5))
        xr_lab = MathTex(r"t \ge 0", font_size=26, color=self.ink()).next_to(fr_r, DOWN, buff=0.10)
        yr_lab = MathTex(r"\text{Damped transient } e^{-4.2 t}\sin(10\pi t)", font_size=23, color=self.ink()).next_to(fr_r, UP, buff=0.10)

        c_tr_ex = DashedVMobject(_clamped_curve(ax_r, xs, wl["u_trans"], (0.0, 1.0), (-0.90, 1.10), self.ink(), 2.8), num_dashes=32)
        c_tr_fo = _clamped_curve(ax_r, xs, wl["u_trans_fourier"], (0.0, 1.0), (-0.90, 1.10), self.accent_alt(), 3.2)
        c_tr_la = _clamped_curve(ax_r, xs, wl["u_trans_laplace"], (0.0, 1.0), (-0.90, 1.10), self.accent(), 4.0)

        leg_r = VGroup(
            _math_legend_entry(self, r"\text{Exact}", self.ink(), font_size=20),
            _math_legend_entry(self, r"\text{Fourier}", self.accent_alt(), font_size=20),
            _math_legend_entry(self, r"\text{Laplace } e^{s_k t}", self.accent(), font_size=20),
        ).arrange(RIGHT, buff=0.16).move_to(ax_r.c2p(0.50, 0.96))

        eq_wno = VGroup(
            MathTex(r"(\mathcal{K}_{\mathrm{WNO}} v)(x)", font_size=28, color=ManimColor("#4ADE80")),
            MathTex("=", font_size=28, color=self.ink()),
            MathTex(r"\mathcal{W}^{-1}\!\bigl(R_\phi \cdot \mathcal{W}(v)\bigr)(x)", font_size=28, color=self.highlight()),
        ).arrange(RIGHT, buff=0.16)
        eq_psi = MathTex(
            r"\psi_{j, n}(x) = 2^{j/2}\psi(2^j x - n)",
            font_size=27, color=self.accent())
        VGroup(eq_wno, eq_psi).arrange(RIGHT, buff=0.52).to_edge(DOWN, buff=0.26)

        eq_lap = MathTex(
            r"\mathcal{L}\{v\}(s) = \int_0^\infty e^{-s t}\,v(t)\,dt, \qquad s_k \in \mathbb{C}",
            font_size=31, color=self.accent()).to_edge(DOWN, buff=0.26)

        # Beat 0 & 1: Headline + WNO transform equation
        self.play_for_beat(0, FadeIn(headline), total_beats=11, frac=1.00)
        self.play_for_beat(1, Write(eq_wno), total_beats=11, frac=1.00)

        # Beat 2 & 3: Reveal wavelet atoms psi_{j,n} right on Beat 2, then highlight R_phi + left frame on Beat 3
        self.play_for_beat(2, Write(eq_psi), total_beats=11, frac=1.00)
        self.play_for_beat(3, Indicate(eq_wno[2], color=self.ink()), FadeIn(fr_l), FadeIn(xl_lab), FadeIn(yl_lab), Create(c_st_ex), FadeIn(leg_l[0]), total_beats=11, frac=1.00)

        # Beat 4 & 5: Compare global Fourier Gibbs ringing vs crisp green Haar wavelet!
        self.play_for_beat(4, Create(c_st_fo), FadeIn(leg_l[1]), total_beats=11, frac=1.00)
        self.play_for_beat(5, Create(c_st_ha), FadeIn(leg_l[2]), total_beats=11, frac=1.00)

        # Beat 6: Reveal right decaying transient + periodic Fourier wrap-around right on Beat 6!
        self.play_for_beat(6, FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), Create(c_tr_ex), FadeIn(leg_r[0]), Create(c_tr_fo), FadeIn(leg_r[1]), total_beats=11, frac=1.00)

        # Beat 7: Swap bottom equation cleanly (frac=0.35 -> 1.00) to Laplace transform on Beat 7!
        self.play_for_beat(7, FadeOut(eq_wno), FadeOut(eq_psi), total_beats=11, frac=0.35)
        self.play_for_beat(7, Write(eq_lap), total_beats=11, frac=1.00)

        # Beat 8 & 9: Draw damped Laplace poles tracking non-periodic transient + contrasting gold highlight!
        self.play_for_beat(8, Create(c_tr_la), FadeIn(leg_r[2]), total_beats=11, frac=1.00)
        self.play_for_beat(9, Indicate(c_tr_la, color=self.highlight(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 10: Fade out into Scene 14 (Aliasing & CNO)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_l), FadeOut(xl_lab), FadeOut(yl_lab),
            FadeOut(c_st_ex), FadeOut(c_st_fo), FadeOut(c_st_ha), FadeOut(leg_l),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab),
            FadeOut(c_tr_ex), FadeOut(c_tr_fo), FadeOut(c_tr_la), FadeOut(leg_r),
            FadeOut(eq_lap))


# ---------------------------------------------------------------------------
# Scene 14: Aliasing, Nyquist Limits & CNO Anti-Aliasing (11 beats)
# ---------------------------------------------------------------------------

class AliasingNyquistCnoScene(SciVidScene):
    scene_id = "s14_aliasing_nyquist_cno"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Axes, Create, DashedVMobject, DOWN, FadeIn, FadeOut, Indicate,
            LEFT, ManimColor, MathTex, Rectangle, RIGHT, Transform, UP, VGroup, Write,
        )

        headline = self.make_text("Oversampled filtering stops nonlinear frequencies from folding")
        headline.to_edge(UP, buff=0.34)

        al = aliasing_nyquist_demo(grid_n=16, mode_k0=5, act="sq")
        x_ref = al["x_ref"]
        y_lo = min(float(np.min(al["y_true_band"])), float(np.min(al["y_1x_recon"]))) - 0.25
        y_hi = max(float(np.max(al["y_true_band"])), float(np.max(al["y_1x_recon"]))) + 0.45

        # Left panel: Spatial bandlimited true curve vs aliased 1x vs CNO 2x!
        ax_l, _, fr_l = _make_plot_axes(
            self, center=(-3.25, 0.25, 0.0), x_len=5.35, y_len=3.60,
            x_range=(0.0, 1.0, 0.25), y_range=(y_lo, y_hi, 0.5))
        xl_lab = MathTex(r"x \in [0, 1]\;(N=16,\; k_0=5)", font_size=24, color=self.ink()).next_to(fr_l, DOWN, buff=0.10)
        yl_lab = MathTex(r"\sigma(v) = v^2\;\text{output}", font_size=25, color=self.ink()).next_to(fr_l, UP, buff=0.10)

        c_true = DashedVMobject(_clamped_curve(ax_l, x_ref, al["y_true_band"], (0.0, 1.0), (y_lo, y_hi), self.ink(), 2.8), num_dashes=32)
        c_1x = _clamped_curve(ax_l, x_ref, al["y_1x_recon"], (0.0, 1.0), (y_lo, y_hi), self.accent_alt(), 3.6)
        c_cno = _clamped_curve(ax_l, x_ref, al["y_cno_recon"], (0.0, 1.0), (y_lo, y_hi), ManimColor("#4ADE80"), 4.0)

        leg_l = VGroup(
            _math_legend_entry(self, r"\text{True band}", self.ink(), font_size=20),
            _math_legend_entry(self, r"\text{Aliased 1x}", self.accent_alt(), font_size=20),
            _math_legend_entry(self, r"\text{CNO 2x}", ManimColor("#4ADE80"), font_size=20),
        ).arrange(RIGHT, buff=0.14).move_to(ax_l.c2p(0.50, y_hi - 0.09 * (y_hi - y_lo)))

        # Right panel: Discrete spectrum k = 0..8 exposing coral aliased spike at k = 6!
        s_max = max(float(np.max(al["mag_true"])), float(np.max(al["mag_1x"]))) * 1.38
        ax_r = Axes(
            x_range=[-0.6, 8.6, 2.0], y_range=[0.0, s_max, 0.25],
            x_length=5.35, y_length=3.60,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False},
        ).move_to([3.25, 0.25, 0.0])
        fr_r = _frame_axes(self, ax_r, (-0.6, 8.6), (0.0, s_max), 2.0)
        xr_lab = MathTex(r"\text{Mode } k \le k_{\mathrm{Nyq}} = 8", font_size=25, color=self.ink()).next_to(fr_r, DOWN, buff=0.10)
        yr_lab = MathTex(r"\text{Spectrum below Nyquist}", font_size=25, color=self.ink()).next_to(fr_r, UP, buff=0.10)

        def build_spec_bars(vals, ref_vals, clean_mode=False):
            grp = VGroup()
            bw = 0.20
            for k in range(len(vals)):
                # True blue bar on left
                p0 = ax_r.c2p(float(k) - 0.14, 0.0)
                p1 = ax_r.c2p(float(k) - 0.14, float(ref_vals[k]))
                bh_t = max(0.03, p1[1] - p0[1])
                bt = Rectangle(width=bw, height=bh_t, fill_color=self.accent(), fill_opacity=0.86, stroke_width=0.0)
                bt.move_to([p0[0], p0[1] + 0.5 * bh_t, 0.0])
                grp.add(bt)

                # Computed bar on right (coral if aliased, green if clean)
                q0 = ax_r.c2p(float(k) + 0.14, 0.0)
                q1 = ax_r.c2p(float(k) + 0.14, float(vals[k]))
                bh_c = max(0.03, q1[1] - q0[1])
                is_alias = (not clean_mode) and abs(float(vals[k]) - float(ref_vals[k])) > 0.03
                col_c = self.accent_alt() if is_alias else ManimColor("#4ADE80")
                bc = Rectangle(width=bw, height=bh_c, fill_color=col_c, fill_opacity=0.90, stroke_width=0.0)
                bc.move_to([q0[0], q0[1] + 0.5 * bh_c, 0.0])
                grp.add(bc)
            return grp

        bars_1x = build_spec_bars(al["mag_1x"], al["mag_true"], clean_mode=False)
        bars_cno = build_spec_bars(al["mag_cno"], al["mag_true"], clean_mode=True)
        spike_tag = MathTex(r"k_{\mathrm{alias}} = |16 - 10| = 6", font_size=23, color=self.accent_alt()).move_to(ax_r.c2p(5.8, s_max * 0.84))
        clean_tag = MathTex(r"\text{CNO 2x: zero alias}", font_size=23, color=ManimColor("#4ADE80")).move_to(ax_r.c2p(5.8, s_max * 0.84))

        eq_fold = MathTex(
            r"k_{\mathrm{Nyq}} = \frac{N}{2} = 8, \qquad k_{\mathrm{alias}} = \bigl|N - 2 k_0\bigr| = |16 - 10| = 6",
            font_size=30, color=self.accent_alt()).to_edge(DOWN, buff=0.28)
        eq_cno = VGroup(
            MathTex(r"\sigma_{\mathrm{CNO}}(v)", font_size=33, color=ManimColor("#4ADE80")),
            MathTex("=", font_size=33, color=self.ink()),
            MathTex(r"\mathcal{D}_s \circ \mathcal{P}_{|k| < N/2} \circ \sigma \circ \mathcal{U}_s(v)", font_size=33, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.26)

        # Beat 0 & 1: Headline + Nyquist folding equation
        self.play_for_beat(0, FadeIn(headline), total_beats=11, frac=1.00)
        self.play_for_beat(1, Write(eq_fold), total_beats=11, frac=1.00)

        # Beat 2 & 3: Highlight harmonic 2*k0 = 10 > 8 folding back to k_alias = 6
        self.play_for_beat(2, Indicate(eq_fold, color=self.highlight()), total_beats=11, frac=1.00)
        self.play_for_beat(3, FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), total_beats=11, frac=1.00)

        # Beat 4: Reveal spectrum bars exposing the false coral spike at k = 6!
        self.play_for_beat(4, FadeIn(bars_1x), FadeIn(spike_tag), total_beats=11, frac=1.00)

        # Beat 5 & 6: Show left spatial plot with true dashed curve vs distorted 1x aliased curve
        self.play_for_beat(5, FadeIn(fr_l), FadeIn(xl_lab), FadeIn(yl_lab), Create(c_true), Create(c_1x), FadeIn(leg_l[0]), FadeIn(leg_l[1]), total_beats=11, frac=1.00)
        self.play_for_beat(6, Indicate(c_1x, color=self.highlight(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 7 & 8: Swap bottom equation cleanly (frac=0.35 -> 1.00) to CNO 4-step filter chain
        self.play_for_beat(7, FadeOut(eq_fold), total_beats=11, frac=0.35)
        self.play_for_beat(7, Write(eq_cno), total_beats=11, frac=1.00)
        self.play_for_beat(8, Indicate(eq_cno[2], color=self.ink()), total_beats=11, frac=1.00)

        # Beat 9: Activate CNO 2x! Aliased spike vanishes and green curve locks onto dashed truth!
        self.play_for_beat(9, Transform(bars_1x, bars_cno), Transform(spike_tag, clean_tag), Create(c_cno), FadeIn(leg_l[2]), total_beats=11, frac=1.00)

        # Beat 10: Fade out into Scene 15 (Decision Guide & Recap)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_l), FadeOut(xl_lab), FadeOut(yl_lab),
            FadeOut(c_true), FadeOut(c_1x), FadeOut(c_cno), FadeOut(leg_l),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab), FadeOut(bars_1x), FadeOut(spike_tag),
            FadeOut(eq_cno))


# ---------------------------------------------------------------------------
# Scene 15: Choosing the Right Neural Operator & Full Recap (10 beats)
# ---------------------------------------------------------------------------

class ChoosingOperatorRecapScene(SciVidScene):
    scene_id = "s15_choosing_operator_recap"
    default_duration_s = 68.0

    def construct(self):
        from manim import (
            FadeIn, FadeOut, ManimColor, MathTex, RoundedRectangle, UP, VGroup,
        )

        headline = self.make_text("Match geometry, data size, and smoothness to operators")
        headline.to_edge(UP, buff=0.34)

        # ---- Part A (Beats 0..4): 4 Practical Selection Cards ----
        card_xs = [-4.65, -1.55, 1.55, 4.65]
        pick_specs = [
            ("Uniform Box", r"\text{FNO}", "Fast smooth FFT", self.accent()),
            ("Scarce / OOD", r"\text{PINO}", "PDE residual loss", ManimColor("#4ADE80")),
            ("Curved Mesh", r"\text{Geo-FNO / GNO}", "Warps & sensors", self.highlight()),
            ("Sharp Fronts", r"\text{WNO / CNO}", "Wavelets & 2x filter", self.accent_alt()),
        ]
        pick_cards = VGroup()
        pick_borders = []
        for (p_regime, p_op, p_note, col), sx in zip(pick_specs, card_xs):
            box = RoundedRectangle(
                corner_radius=0.14, width=2.80, height=2.55,
                fill_color=ManimColor("#161E2E"), fill_opacity=0.95,
                stroke_color=ManimColor("#3A4760"), stroke_width=2.0).move_to([sx, 0.45, 0.0])
            r_m = self.make_text(p_regime, color=self.ink()).scale(0.62).move_to([sx, 1.22, 0.0])
            o_m = MathTex(p_op, font_size=28, color=col).move_to([sx, 0.45, 0.0])
            n_m = self.make_text(p_note, color=ManimColor("#B8C7DC")).scale(0.54).move_to([sx, -0.35, 0.0])
            pick_borders.append((box, col))
            pick_cards.add(VGroup(box, r_m, o_m, n_m))

        eq_pick = MathTex(
            r"\text{Geometry} + \text{Data Budget} + \text{Smoothness} \;\longrightarrow\; \mathcal{G}_\theta",
            font_size=31, color=self.highlight()).move_to([0.0, -2.05, 0.0])

        # ---- Part B (Beats 5..9): 3-Part Journey Cards + URL-Free Closing Studio Card ----
        road_xs = [-4.10, 0.0, 4.10]
        road_specs = [
            ("Part 1: Function Spaces", self.accent()),
            ("Part 2: DeepONet & FNO", self.highlight()),
            ("Part 3: Variants & CNO", ManimColor("#4ADE80")),
        ]
        road_cards = VGroup()
        road_borders = []
        for (r_title, col), sx in zip(road_specs, road_xs):
            box = RoundedRectangle(
                corner_radius=0.14, width=3.65, height=1.65,
                fill_color=ManimColor("#161E2E"), fill_opacity=0.95,
                stroke_color=ManimColor("#3A4760"), stroke_width=2.0).move_to([sx, 0.90, 0.0])
            t_m = self.make_text(r_title, color=col).scale(0.62).move_to(box.get_center())
            road_borders.append((box, col))
            road_cards.add(VGroup(box, t_m))

        cta_box = RoundedRectangle(
            corner_radius=0.14, width=11.4, height=1.06,
            fill_color=ManimColor("#141E30"), fill_opacity=0.95,
            stroke_color=self.highlight(), stroke_width=2.6).move_to([0.0, -1.25, 0.0])
        cta_txt = self.make_text("Hands-on Neural Operators Studio (18 Slides, 15 Labs)", color=self.highlight()).scale(0.84).move_to(cta_box.get_center())
        footer = self.make_text("Hands-on studio and open-source code linked below", color=self.accent()).scale(0.88).move_to([0.0, -2.60, 0.0])

        # Beat 0: Headline + 4 decision cards + formula
        self.play_for_beat(0, FadeIn(headline), FadeIn(pick_cards), FadeIn(eq_pick), total_beats=10, frac=1.00)

        # Beat 1: Highlight Uniform Box -> FNO
        self.play_for_beat(1, pick_borders[0][0].animate.set_stroke(pick_borders[0][1], width=3.8), total_beats=10, frac=1.00)

        # Beat 2: Highlight Scarce / OOD -> PINO
        self.play_for_beat(
            2,
            pick_borders[0][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            pick_borders[1][0].animate.set_stroke(pick_borders[1][1], width=3.8),
            total_beats=10, frac=1.00)

        # Beat 3: Highlight Curved Mesh -> Geo-FNO / GNO / DeepONet
        self.play_for_beat(
            3,
            pick_borders[1][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            pick_borders[2][0].animate.set_stroke(pick_borders[2][1], width=3.8),
            total_beats=10, frac=1.00)

        # Beat 4: Highlight Sharp Fronts -> WNO / Laplace / CNO
        self.play_for_beat(
            4,
            pick_borders[2][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            pick_borders[3][0].animate.set_stroke(pick_borders[3][1], width=3.8),
            total_beats=10, frac=1.00)

        # Beat 5: Swap cleanly to 3-part journey cards (split frac avoids parent+child clash)
        self.play_for_beat(5, FadeOut(pick_cards), FadeOut(eq_pick), FadeIn(road_cards), total_beats=10, frac=0.50)
        self.play_for_beat(5, road_borders[0][0].animate.set_stroke(road_borders[0][1], width=3.8), total_beats=10, frac=1.00)

        # Beat 6: Highlight Part 2 (DeepONet & FNO)
        self.play_for_beat(
            6,
            road_borders[0][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            road_borders[1][0].animate.set_stroke(road_borders[1][1], width=3.8),
            total_beats=10, frac=1.00)

        # Beat 7: Highlight Part 3 (Variants & CNO) + reveal Studio banner
        self.play_for_beat(
            7,
            road_borders[1][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            road_borders[2][0].animate.set_stroke(road_borders[2][1], width=3.8),
            FadeIn(cta_box), FadeIn(cta_txt),
            total_beats=10, frac=1.00)

        # Beat 8: Reset roadmap borders & reveal URL-free footer pointing below
        self.play_for_beat(
            8,
            road_borders[2][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            FadeIn(footer),
            total_beats=10, frac=1.00)

        # Beat 9: Warm sign-off hold then smooth fade out
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(road_cards), FadeOut(cta_box), FadeOut(cta_txt), FadeOut(footer))
