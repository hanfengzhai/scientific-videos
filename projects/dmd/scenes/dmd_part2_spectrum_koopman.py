"""Part II Manim scenes (s06 through s10): Spectral Forecast & Optimal Amplitudes, 2D Wake 3D, Koopman Operator, EDMD & Ridge, Hankel & Lorenz HAVOK 3D."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from dmd_solvers import (
    _frame_axes,
    _legend_entry,
    _make_cube_wireframe,
    _make_plot_axes,
    _math_legend_entry,
    _rdbu_hex,
    _vec_arrow3d,
    cylinder_wake_snapshots,
    duffing_oscillator_snapshots,
    edmd_fit,
    exact_koopman_closure,
    forecast_amplitude_comparison,
    lorenz_havok_analysis,
    make_poly_lift,
    make_rbf_lift,
)


# ---------------------------------------------------------------------------
# Scene 06: Direct Modal Forecast & Optimal Vandermonde Amplitudes (11 beats)
# ---------------------------------------------------------------------------

class SpectralForecastAmplitudesScene(SciVidScene):
    scene_id = "s06_spectral_forecast_amplitudes"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Create, DashedLine, DashedVMobject, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, ManimColor, MathTex, RIGHT, UP, VGroup,
            VMobject, Write,
        )

        headline = self.make_text("Optimal all-frame weights keep future forecasts accurate")
        headline.to_edge(UP, buff=0.34)

        fc = forecast_amplitude_comparison(n_x=28, n_train=36, n_total=64, dt=0.10, frame1_noise=0.28, seed=11)
        t_all = fc["t"]
        t_split = float(t_all[fc["n_train"] - 1])
        t_hi = float(t_all[-1])
        probe = 10
        dmd = fc["dmd"]

        # Exact probe errors computed directly from the plotted probe trace (1-to-1 curve-to-readout parity)
        y_true_disc = fc["X_true"][probe]
        y_init_disc = fc["pred_init"][probe]
        y_opt_disc = fc["pred_opt"][probe]
        fut = slice(fc["n_train"], len(t_all))
        probe_err_init = float(np.linalg.norm(y_true_disc[fut] - y_init_disc[fut])) / max(1e-12, float(np.linalg.norm(y_true_disc[fut])))
        probe_err_opt = float(np.linalg.norm(y_true_disc[fut] - y_opt_disc[fut])) / max(1e-12, float(np.linalg.norm(y_true_disc[fut])))

        # Smooth 320-point modal traces for clean curves
        t_dense = np.linspace(0.0, t_hi, 320)
        exps_d = np.exp(np.outer(dmd["omega"], t_dense))
        b_true = np.linalg.lstsq(dmd["Phi"], fc["X_true"][:, 0].astype(np.complex128), rcond=None)[0]
        y_true = np.real(dmd["Phi"][probe] @ (b_true[:, np.newaxis] * exps_d))
        y_init = np.real(dmd["Phi"][probe] @ (fc["b_init_noisy"][:, np.newaxis] * exps_d))
        y_opt = np.real(dmd["Phi"][probe] @ (fc["b_opt"][:, np.newaxis] * exps_d))

        y_peak = max(float(np.max(np.abs(y_true))), float(np.max(np.abs(y_init))), float(np.max(np.abs(y_opt))))
        y_m = max(1e-6, y_peak) * 1.42

        # Expanded left x-margin (-0.38) keeps t=0 glitch anchor strictly inside the white axes frame (>= 45 px)
        ax, _, fr = _make_plot_axes(
            self, center=(-1.85, 0.22, 0.0), x_len=7.4, y_len=3.75,
            x_range=(-0.38, t_hi + 0.16, 1.5), y_range=(-y_m, y_m, round(y_m, 1)))
        x_lab = MathTex(r"t\;[\mathrm{s}]", font_size=30, color=self.ink()).next_to(fr, DOWN, buff=0.12)
        y_lab = MathTex(r"u(x_0, t)", font_size=30, color=self.ink()).next_to(fr, UP, buff=0.12).align_to(fr, LEFT)

        split_line = DashedLine(ax.c2p(t_split, -y_m), ax.c2p(t_split, y_m), color=self.highlight(), stroke_width=2.4)
        train_tag = self.make_text("Measured", color=self.ink()).scale(0.66).move_to(ax.c2p(0.45 * t_split, 0.86 * y_m))
        fut_tag = self.make_text("Unseen future", color=self.highlight()).scale(0.66).move_to(ax.c2p(0.5 * (t_split + t_hi), 0.86 * y_m))

        def make_curve(arr, col, sw=3.6, dashed=False):
            pts = [ax.c2p(float(tv), float(yv)) for tv, yv in zip(t_dense, arr)]
            vm = VMobject(color=col, stroke_width=sw).set_points_as_corners(pts)
            return DashedVMobject(vm, num_dashes=48) if dashed else vm

        c_true = make_curve(y_true, self.ink(), 3.0, dashed=True).set_z_index(10)
        c_init = make_curve(y_init, self.accent_alt(), 3.8).set_z_index(4)
        c_opt = make_curve(y_opt, ManimColor("#4ADE80"), 4.2).set_z_index(6)
        # Anchor glitch dot strictly on the start of the coral curve at t=0 well inside all borders
        glitch_dot = Dot(ax.c2p(0.0, float(y_init[0])), radius=0.095, color=self.accent_alt())

        # Right panel legends (0-indexed x_0) and exact plotted-probe error readouts
        leg_true = _legend_entry(self, "True field", self.ink()).scale(0.78).move_to([4.15, 1.55, 0.0])
        leg_init = _math_legend_entry(self, r"\mathbf{b}_0 = \boldsymbol{\Phi}^+\mathbf{x}_0", self.accent_alt(), font_size=28).next_to(leg_true, DOWN, buff=0.32, aligned_edge=LEFT)
        leg_opt = _math_legend_entry(self, r"\mathbf{b}_{\mathrm{opt}}\text{ (all frames)}", ManimColor("#4ADE80"), font_size=28).next_to(leg_init, DOWN, buff=0.32, aligned_edge=LEFT)
        err_init_t = MathTex(rf"\text{{Err}}(\mathbf{{b}}_0) = {100.0 * probe_err_init:.1f}\%", font_size=28, color=self.accent_alt()).next_to(leg_opt, DOWN, buff=0.45, aligned_edge=LEFT)
        err_opt_t = MathTex(rf"\text{{Err}}(\mathbf{{b}}_{{\mathrm{{opt}}}}) = {100.0 * probe_err_opt:.1f}\%", font_size=28, color=ManimColor("#4ADE80")).next_to(err_init_t, DOWN, buff=0.28, aligned_edge=LEFT)

        # Staged bottom equations
        eq_sum = VGroup(
            MathTex(r"\mathbf{x}(t)", font_size=36, color=self.accent()),
            MathTex(r"\approx", font_size=36, color=self.ink()),
            MathTex(r"\sum_{j=1}^{r} \boldsymbol{\phi}_j\, e^{\omega_j t}\, b_j", font_size=36, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.30)

        eq_opt = MathTex(
            r"\min_{\mathbf{b}}\;\bigl\|\mathbf{X} - \boldsymbol{\Phi}\,\mathrm{diag}(\mathbf{b})\,\mathbf{V}_{\mathrm{and}}\bigr\|_F^2",
            font_size=36, color=ManimColor("#4ADE80")).to_edge(DOWN, buff=0.30)

        # Beat 0 & 1: Headline + framed plot + modal rollout sum
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr), FadeIn(x_lab), FadeIn(y_lab), Write(eq_sum), total_beats=11, frac=1.00)
        self.play_for_beat(1, Create(c_true), FadeIn(leg_true), total_beats=11, frac=1.00)

        # Beat 2 & 3: Train vs unseen future split line
        self.play_for_beat(2, Create(split_line), FadeIn(train_tag), FadeIn(fut_tag), total_beats=11, frac=1.00)
        self.play_for_beat(3, Indicate(eq_sum[2], color=self.highlight(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 4 & 5: Frame-0 projection b_0 and anchored sensor glitch dot at t=0
        self.play_for_beat(4, FadeIn(leg_init), total_beats=11, frac=1.00)
        self.play_for_beat(5, FadeIn(glitch_dot), Indicate(glitch_dot, color=self.accent_alt(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 6: Draw coral drifted forecast from noisy b_0
        self.play_for_beat(6, Create(c_init), FadeIn(err_init_t), total_beats=11, frac=1.00)

        # Beat 7: Swap bottom equation cleanly -> global Vandermonde fit AND draw green b_opt curve + legend + Err(b_opt) BEFORE 72% hero mark!
        self.play_for_beat(7, FadeOut(eq_sum), total_beats=11, frac=0.25)
        self.play_for_beat(7, Write(eq_opt), total_beats=11, frac=0.55)
        self.play_for_beat(7, Create(c_opt), FadeIn(leg_opt), FadeIn(err_opt_t), total_beats=11, frac=1.00)

        # Beat 8: Highlight Vandermonde objective as spoken
        self.play_for_beat(8, Indicate(eq_opt, color=ManimColor("#4ADE80"), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 9: Highlight green optimal forecast and Err(b_opt)
        self.play_for_beat(
            9,
            Indicate(c_opt, color=ManimColor("#4ADE80"), scale_factor=1.0),
            Indicate(err_opt_t, color=ManimColor("#4ADE80"), scale_factor=1.0),
            total_beats=11, frac=1.00)

        # Beat 10: Smooth fade out into Scene 07 (3D Wake)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr), FadeOut(x_lab), FadeOut(y_lab), FadeOut(split_line),
            FadeOut(train_tag), FadeOut(fut_tag), FadeOut(c_true), FadeOut(c_init), FadeOut(c_opt),
            FadeOut(glitch_dot), FadeOut(leg_true), FadeOut(leg_init), FadeOut(leg_opt),
            FadeOut(err_init_t), FadeOut(err_opt_t), FadeOut(eq_opt))


# ---------------------------------------------------------------------------
# Scene 07: 3D Rotating Coherent 2D Cylinder-Wake Harmonic Surfaces (12 beats)
# ---------------------------------------------------------------------------

class CoherentWake3DScene(SciVid3DScene):
    scene_id = "s07_2d_coherent_wake_3d"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            Axes, DEGREES, Dot, DOWN, FadeIn, FadeOut, Line,
            ManimColor, MathTex, OUT, Polygon, Transform, UP, VGroup, VMobject,
        )

        self.set_camera_orientation(phi=58 * DEGREES, theta=-52 * DEGREES)

        headline = self.make_text("Flattening two-dimensional wakes separates steady and shedding modes")
        headline.scale(0.84)
        headline.to_edge(UP, buff=0.34)

        rot0 = self.camera.generate_rotation_matrix()
        center_v = rot0.T @ np.array([-2.15, 0.06, 0.0])
        cx, cy, cz = float(center_v[0]), float(center_v[1]), float(center_v[2])
        side = 2.95
        half = 0.5 * side
        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.4)

        # Genuine 2D alternating-vortex Karman wake street behind a round cylinder
        wake = cylinder_wake_snapshots(nx=27, ny=19, n_t=36, dt=0.10, f_st=0.50)
        x_g, y_g = wake["x"], wake["y"]
        x_lo, x_hi = float(x_g[0]), float(x_g[-1])
        y_lo, y_hi = float(y_g[0]), float(y_g[-1])

        def map_xy(xv, yv):
            px = cx + ((xv - x_lo) / max(1e-9, x_hi - x_lo) - 0.5) * (side * 0.88)
            py = cy + ((yv - y_lo) / max(1e-9, y_hi - y_lo) - 0.5) * (side * 0.86)
            return px, py

        # Lightweight crisp cylinder marker at (0, 0) inside the cube showing obstacle location
        cyl_x0, cyl_y0 = map_xy(0.0, 0.0)
        cyl_rx = 0.46 / max(1e-9, x_hi - x_lo) * (side * 0.88)
        cyl_ry = 0.46 / max(1e-9, y_hi - y_lo) * (side * 0.86)
        cyl_ths = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
        cyl_top_pts = [np.array([cyl_x0 + cyl_rx * math.cos(th), cyl_y0 + cyl_ry * math.sin(th), cz + 0.36]) for th in cyl_ths]
        cyl_bot_pts = [np.array([cyl_x0 + cyl_rx * math.cos(th), cyl_y0 + cyl_ry * math.sin(th), cz - 0.36]) for th in cyl_ths]
        cyl_cap_t = Polygon(*cyl_top_pts, fill_color=ManimColor("#94A3B8"), fill_opacity=0.88, stroke_color=ManimColor("#E2E8F0"), stroke_width=1.4)
        cyl_cap_b = Polygon(*cyl_bot_pts, fill_color=ManimColor("#475569"), fill_opacity=0.82, stroke_color=ManimColor("#94A3B8"), stroke_width=1.2)
        cyl_cap_t.set_shade_in_3d(False)
        cyl_cap_b.set_shade_in_3d(False)
        cyl_ribs = VGroup(*[Line(cyl_bot_pts[k], cyl_top_pts[k], color=ManimColor("#CBD5E1"), stroke_width=1.3) for k in range(0, 24, 4)])
        cyl_stub = VGroup(cyl_cap_b, cyl_ribs, cyl_cap_t)

        def build_wake_surface(grid_2d, z_amp=0.66):
            ny_n, nx_n = grid_2d.shape
            v_scale = max(1e-6, float(np.max(np.abs(grid_2d))))
            surf = VGroup()
            for j in range(ny_n - 1):
                for i in range(nx_n - 1):
                    vals = [
                        float(grid_2d[j, i]), float(grid_2d[j, i + 1]),
                        float(grid_2d[j + 1, i + 1]), float(grid_2d[j + 1, i]),
                    ]
                    pts = []
                    for (jj, ii), vv in zip([(j, i), (j, i + 1), (j + 1, i + 1), (j + 1, i)], vals):
                        px, py = map_xy(x_g[ii], y_g[jj])
                        pz = cz + max(-1.0, min(1.0, vv / v_scale)) * z_amp
                        pts.append(np.array([px, py, pz]))
                    v_avg = 0.25 * sum(vals) / v_scale
                    poly = Polygon(
                        *pts,
                        fill_color=ManimColor(_rdbu_hex(v_avg)), fill_opacity=0.88,
                        stroke_color=ManimColor("#101722"), stroke_width=0.42, stroke_opacity=0.38)
                    poly.set_shade_in_3d(False)
                    surf.add(poly)
            return surf

        surf_live = build_wake_surface(wake["frames"][4], z_amp=0.66)
        surf_mean = build_wake_surface(wake["mode_mean"], z_amp=0.60)
        surf_h1 = build_wake_surface(np.real(wake["mode_h1"]), z_amp=0.66)
        surf_h2 = build_wake_surface(np.real(wake["mode_h2"]), z_amp=0.62)

        # Screen-space (x, y, zeta) labels pinned strictly OUTSIDE rotated 3D cube silhouette (zero occlusion)
        x_edge = MathTex("x", font_size=34, color=self.ink()).move_to([-3.45, -2.30, 0.0])
        y_edge = MathTex("y", font_size=34, color=self.highlight()).move_to([-0.75, -2.30, 0.0])
        z_edge = MathTex(r"\zeta", font_size=34, color=self.accent()).move_to([-4.60, 0.12, 0.0])
        edge_lbls = [x_edge, y_edge, z_edge]

        # Fixed-in-frame right HUD: unit-circle pole plot with h = 1, 2, 3 harmonics
        ax_u = Axes(
            x_range=[-1.45, 1.45, 0.5], y_range=[-1.45, 1.45, 0.5],
            x_length=3.4, y_length=3.4,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([3.70, 0.55, 0.0])
        fr_u = _frame_axes(self, ax_u, (-1.45, 1.45), (-1.45, 1.45), 1.9)
        u_circ = VMobject(color=self.highlight(), stroke_width=2.2).set_points_as_corners(
            [ax_u.c2p(math.cos(th), math.sin(th)) for th in np.linspace(0.0, 2.0 * math.pi, 128)])
        u_re = Line(ax_u.c2p(-1.45, 0.0), ax_u.c2p(1.45, 0.0), color=self.ink(), stroke_width=1.0)
        u_im = Line(ax_u.c2p(0.0, -1.45), ax_u.c2p(0.0, 1.45), color=self.ink(), stroke_width=1.0)

        mu_arr = wake["dmd"]["mu"]
        dot_m0 = Dot(ax_u.c2p(float(mu_arr[wake["idx_mean"]].real), float(mu_arr[wake["idx_mean"]].imag)), radius=0.09, color=self.highlight())
        h1_mu = mu_arr[wake["idx_h1"]]
        h2_mu = mu_arr[wake["idx_h2"]]
        h3_mu = mu_arr[wake["idx_h3"]]
        dots_h1 = VGroup(
            Dot(ax_u.c2p(float(h1_mu.real), float(h1_mu.imag)), radius=0.09, color=self.accent()),
            Dot(ax_u.c2p(float(h1_mu.real), -float(h1_mu.imag)), radius=0.09, color=self.accent()),
        )
        dots_h2 = VGroup(
            Dot(ax_u.c2p(float(h2_mu.real), float(h2_mu.imag)), radius=0.085, color=self.accent_alt()),
            Dot(ax_u.c2p(float(h2_mu.real), -float(h2_mu.imag)), radius=0.085, color=self.accent_alt()),
        )
        dots_h3 = VGroup(
            Dot(ax_u.c2p(float(h3_mu.real), float(h3_mu.imag)), radius=0.082, color=ManimColor("#C084FC")),
            Dot(ax_u.c2p(float(h3_mu.real), -float(h3_mu.imag)), radius=0.082, color=ManimColor("#C084FC")),
        )
        # Compact harmonic labels positioned cleanly inside [-1.45, 1.45] outside unit circle
        lbl_h1 = MathTex(r"h{=}1", font_size=19, color=self.accent()).move_to(ax_u.c2p(1.22, 0.42))
        lbl_h2 = MathTex(r"h{=}2", font_size=19, color=self.accent_alt()).move_to(ax_u.c2p(1.06, 0.86))
        lbl_h3 = MathTex(r"h{=}3", font_size=19, color=ManimColor("#C084FC")).move_to(ax_u.c2p(0.68, 1.20))

        # Scalar-vs-vector consistent zeta vorticity notation + crisp \colon spacing
        tag_vec = MathTex(r"\mathbf{x}_k = \operatorname{vec}(\zeta(\cdot, t_k))", font_size=30, color=self.accent()).move_to([3.70, 2.48, 0.0])
        tag_mode = MathTex(r"\mu_0 = 1\colon\;\text{Mean wake }\phi_0(\mathbf{r})", font_size=25, color=self.highlight()).move_to([3.70, -1.50, 0.0])
        tag_h1 = MathTex(r"f_{\mathrm{St}}\colon\;\text{Primary shedding }\phi_1(\mathbf{r})", font_size=25, color=self.accent()).move_to([3.70, -1.50, 0.0])
        tag_h2 = MathTex(r"2f_{\mathrm{St}},\,3f_{\mathrm{St}}\colon\;\text{Harmonics }\phi_2,\phi_3", font_size=24, color=self.accent_alt()).move_to([3.70, -1.50, 0.0])
        eq_harm = MathTex(
            r"\zeta(\mathbf{r}, t) \approx \phi_0(\mathbf{r}) + 2\operatorname{Re}\sum_{h=1}^{H} b_h\,\phi_h(\mathbf{r})\,e^{i\,2\pi h f_{\mathrm{St}} t}",
            font_size=33, color=self.ink()).to_edge(DOWN, buff=0.30)

        stroke_hud = [fr_u, u_circ, u_re, u_im]
        text_hud = [
            headline, tag_vec, dot_m0, dots_h1, dots_h2, dots_h3,
            lbl_h1, lbl_h2, lbl_h3, tag_mode, tag_h1, tag_h2, eq_harm,
        ]
        self.add_fixed_in_frame_mobjects(*stroke_hud, *text_hud, *edge_lbls)
        for m in stroke_hud:
            m.set_fill(opacity=0.0)
            m.set_stroke(opacity=0.0)
        for m in text_hud + edge_lbls:
            m.set_opacity(0.0)

        # Smooth continuous 3D orbit around cube's own vertical axis (camera.frame_center stays [0,0,0]!)
        spin_objs = [cube, cyl_stub, surf_live, surf_mean, surf_h1, surf_h2]
        spin_active = [True]

        def _spin_3d(dt):
            if spin_active[0] and dt > 0.0:
                ang = -0.045 * dt
                for mobj in spin_objs:
                    mobj.rotate(ang, axis=OUT, about_point=center_v)

        self.add_updater(_spin_3d)
        self._ambient_active = True

        # Beat 0 & 1: Headline + 1:1:1 cube + cylinder + full 2D alternating Karman wake surface
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(cube), FadeIn(cyl_stub), FadeIn(surf_live), total_beats=12, frac=1.00)
        self.play_for_beat(1, *[lbl.animate.set_opacity(1.0) for lbl in edge_lbls], total_beats=12, frac=1.00)

        # Beat 2 & 3: Show vec(zeta) flattening formula + framed unit-circle spectrum HUD
        self.play_for_beat(2, tag_vec.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(
            3,
            fr_u.animate.set_stroke(opacity=1.0), u_circ.animate.set_stroke(opacity=1.0),
            u_re.animate.set_stroke(opacity=0.45), u_im.animate.set_stroke(opacity=0.45),
            total_beats=12, frac=1.00)

        # Beat 4: Continuous ambient 3D rotation of shedding alternating vortices
        self.play_for_beat(4, total_beats=12, frac=1.00)

        # Beat 5 & 6: Isolate steady mean wake mode phi_0 at mu_0 = 1
        self.play_for_beat(5, dot_m0.animate.set_opacity(1.0), tag_mode.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        spin_active[0] = False
        self.play_for_beat(6, Transform(surf_live, surf_mean), total_beats=12, frac=0.68)
        spin_objs.remove(surf_mean)
        spin_active[0] = True
        self.play_for_beat(6, total_beats=12, frac=1.00)

        # Beat 7: Morph surface to primary staggered Karman shedding mode phi_1
        self.play_for_beat(7, tag_mode.animate.set_opacity(0.0), total_beats=12, frac=0.32)
        spin_active[0] = False
        self.play_for_beat(
            7, Transform(surf_live, surf_h1),
            dots_h1.animate.set_opacity(1.0), lbl_h1.animate.set_opacity(1.0), tag_h1.animate.set_opacity(1.0),
            total_beats=12, frac=0.80)
        spin_objs.remove(surf_h1)
        spin_active[0] = True
        self.play_for_beat(7, total_beats=12, frac=1.00)

        # Beat 8: Reveal harmonic expansion formula + harmonic poles h=2, h=3 (visible before 72% hero mark!)
        self.play_for_beat(
            8, eq_harm.animate.set_opacity(1.0),
            dots_h2.animate.set_opacity(1.0), dots_h3.animate.set_opacity(1.0),
            lbl_h2.animate.set_opacity(1.0), lbl_h3.animate.set_opacity(1.0),
            total_beats=12, frac=0.72)
        self.play_for_beat(8, total_beats=12, frac=1.00)

        # Beat 9: Continuous rotation inspecting downstream convective phase of staggered vortices
        self.play_for_beat(9, total_beats=12, frac=1.00)

        # Beat 10: Morph to higher harmonic shear-layer mode phi_2
        self.play_for_beat(10, tag_h1.animate.set_opacity(0.0), total_beats=12, frac=0.32)
        spin_active[0] = False
        self.play_for_beat(10, Transform(surf_live, surf_h2), tag_h2.animate.set_opacity(1.0), total_beats=12, frac=0.80)
        spin_objs.remove(surf_h2)
        spin_active[0] = True
        self.play_for_beat(10, total_beats=12, frac=1.00)

        # Beat 11: Stop orbit cleanly before smooth fade out into Scene 08
        spin_active[0] = False
        self.remove_updater(_spin_3d)
        self._ambient_active = False
        self.fade_out_at_end(
            FadeOut(cube), FadeOut(cyl_stub), FadeOut(surf_live),
            *[lbl.animate.set_opacity(0.0) for lbl in edge_lbls],
            *[m.animate.set_stroke(opacity=0.0) for m in stroke_hud],
            *[m.animate.set_opacity(0.0) for m in text_hud])


# ---------------------------------------------------------------------------
# Scene 08: Koopman Operator & Exact Finite Polynomial Closure (12 beats)
# ---------------------------------------------------------------------------

class KoopmanOperatorScene(SciVidScene):
    scene_id = "s08_koopman_operator"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            Create, DashedVMobject, DOWN, FadeIn, FadeOut, Indicate, LEFT,
            Line, ManimColor, MathTex, RIGHT, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Lifting states into observables turns nonlinear motion linear")
        headline.to_edge(UP, buff=0.34)

        # Left framed plot: Curved nonlinear state orbits in (x1, x2) converging onto slow parabola x2 = b x1^2
        y_l_max = 2.30
        ax_l, _, fr_l = _make_plot_axes(
            self, center=(-3.25, 0.18, 0.0), x_len=5.3, y_len=3.6,
            x_range=(-1.5, 1.5, 0.5), y_range=(-0.4, y_l_max, 0.5))
        l_hdr = self.make_text("State Space", color=self.ink()).scale(0.76).next_to(fr_l, UP, buff=0.12)
        xl_lab = MathTex("x_1", font_size=30, color=self.ink()).next_to(fr_l, DOWN, buff=0.12)
        yl_lab = MathTex("x_2", font_size=30, color=self.ink()).next_to(fr_l, LEFT, buff=0.16)

        # Right framed plot: Straightened linear orbits in Koopman eigenfunction plane (phi_1, phi_2)
        ax_r, _, fr_r = _make_plot_axes(
            self, center=(3.35, 0.18, 0.0), x_len=5.3, y_len=3.6,
            x_range=(-1.5, 1.5, 0.5), y_range=(-1.65, 1.45, 0.5))
        xr_lab = MathTex(r"\varphi_1 = x_1", font_size=28, color=self.accent()).next_to(fr_r, DOWN, buff=0.12)
        yr_hdr = MathTex(r"\varphi_2 = x_2 - b x_1^2", font_size=28, color=ManimColor("#4ADE80")).next_to(fr_r, UP, buff=0.12)
        yr_lab = MathTex(r"\varphi_2", font_size=28, color=ManimColor("#4ADE80")).next_to(fr_r, LEFT, buff=0.14)

        # All initial states remain strictly inside both plot interiors with ZERO clamping
        inits = [(-1.10, 1.95), (-0.92, 0.15), (1.10, 1.95), (0.92, 0.15), (0.75, 2.05)]
        colors = [self.accent(), self.accent_alt(), self.highlight(), ManimColor("#4ADE80"), ManimColor("#C084FC")]

        curved_orbits = VGroup()
        straight_orbits = VGroup()
        b_val = None
        for x0, col in zip(inits, colors):
            cl = exact_koopman_closure(lam1=-0.25, lam2=-1.20, dt=0.025, n_steps=200, x0=x0)
            b_val = cl["b"]
            pts_l = [ax_l.c2p(float(a), float(c)) for a, c in zip(cl["x1"], cl["x2"])]
            pts_r = [ax_r.c2p(float(a), float(c)) for a, c in zip(cl["phi1"], cl["phi2"])]
            curved_orbits.add(VMobject(color=col, stroke_width=3.6).set_points_as_corners(pts_l))
            straight_orbits.add(VMobject(color=col, stroke_width=3.6).set_points_as_corners(pts_r))

        # Plot parabola strictly over interior domain [-sqrt((y_max - eps)/b), +sqrt((y_max - eps)/b)] with ZERO clamping
        x_par_max = math.sqrt((y_l_max - 0.14) / max(1e-6, b_val))
        xs_p = np.linspace(-x_par_max, x_par_max, 300)
        parab_pts = [ax_l.c2p(float(xv), b_val * float(xv * xv)) for xv in xs_p]
        parabola = DashedVMobject(VMobject(color=self.ink(), stroke_width=2.5).set_points_as_corners(parab_pts), num_dashes=32)
        phi2_zero = DashedVMobject(Line(ax_r.c2p(-1.45, 0.0), ax_r.c2p(1.45, 0.0), color=self.ink(), stroke_width=2.2), num_dashes=24)

        # Staged bottom equations
        eq_koop = VGroup(
            MathTex(r"(\mathcal{K}g)(\mathbf{x})", font_size=36, color=self.accent()),
            MathTex(r"=", font_size=36, color=self.ink()),
            MathTex(r"g(\mathbf{F}(\mathbf{x})), \quad \mathbf{x}_{k+1} = \mathbf{F}(\mathbf{x}_k)", font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.30)

        eq_mat = MathTex(
            r"\frac{\mathrm{d}}{\mathrm{d}t}\!\begin{bmatrix}x_1\\x_2\\x_1^2\end{bmatrix} = \begin{bmatrix}\lambda_1 & 0 & 0\\ 0 & \lambda_2 & -\lambda_2\\ 0 & 0 & 2\lambda_1\end{bmatrix}\!\begin{bmatrix}x_1\\x_2\\x_1^2\end{bmatrix}",
            font_size=28, color=ManimColor("#4ADE80")).move_to([3.35, 0.18, 0.0])

        # Beat 0 & 1: Headline + Koopman composition formula
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr_l), FadeIn(l_hdr), FadeIn(xl_lab), FadeIn(yl_lab), total_beats=12, frac=1.00)
        self.play_for_beat(1, Write(eq_koop), total_beats=12, frac=1.00)

        # Beat 2, 3, 4: Highlight Koopman operator K and linearity on observables
        self.play_for_beat(2, Indicate(eq_koop[0], color=self.accent(), scale_factor=1.0), total_beats=12, frac=1.00)
        self.play_for_beat(3, Indicate(eq_koop[2], color=self.highlight(), scale_factor=1.0), total_beats=12, frac=1.00)
        self.play_for_beat(4, Create(parabola), total_beats=12, frac=1.00)

        # Beat 5, 6, 7: Draw curved nonlinear state paths + color-only pulse on parabola (never bursts outside border!)
        self.play_for_beat(5, Create(curved_orbits[:2]), total_beats=12, frac=1.00)
        self.play_for_beat(6, Create(curved_orbits[2:]), total_beats=12, frac=1.00)
        self.play_for_beat(7, Indicate(parabola, color=self.highlight(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 8 & 9: Reveal exact 3x3 closed linear generator matrix on right
        self.play_for_beat(8, Write(eq_mat), total_beats=12, frac=1.00)
        self.play_for_beat(9, Indicate(eq_mat, color=ManimColor("#4ADE80"), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 10: Swap right 3x3 matrix -> straightened eigenfunction plane (phi_1, phi_2)!
        self.play_for_beat(10, FadeOut(eq_mat), total_beats=12, frac=0.35)
        self.play_for_beat(10, FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_hdr), FadeIn(yr_lab), Create(phi2_zero), Create(straight_orbits), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Scene 09 (EDMD & Ridge)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_l), FadeOut(l_hdr), FadeOut(xl_lab), FadeOut(yl_lab),
            FadeOut(parabola), FadeOut(curved_orbits),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_hdr), FadeOut(yr_lab), FadeOut(phi2_zero), FadeOut(straight_orbits),
            FadeOut(eq_koop))


# ---------------------------------------------------------------------------
# Scene 09: Extended DMD Feature Dictionaries & Ridge Regularization (11 beats)
# ---------------------------------------------------------------------------

class EdmdAndRidgeScene(SciVidScene):
    scene_id = "s09_edmd_and_ridge"
    default_duration_s = 84.0

    def construct(self):
        from manim import (
            Axes, Create, DashedVMobject, Dot, DOWN, FadeIn, FadeOut, Indicate,
            LEFT, ManimColor, MathTex, RIGHT, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Feature dictionaries and ridge damping stabilize nonlinear models")
        headline.to_edge(UP, buff=0.34)

        duff = duffing_oscillator_snapshots(n_cases=16, n_steps=34, dt=0.08, delta=0.22, beta=1.35, seed=5)
        X, Xp, true_p = duff["X"], duff["Xp"], duff["test_path"]

        # Fit Linear DMD, Cubic Poly EDMD, Unregularized RBF EDMD, and Ridge-damped RBF EDMD
        lin_res = edmd_fit(X, Xp, lift_fn=lambda s: np.array([s[0], s[1]]), reg=0.0)
        poly_res = edmd_fit(X, Xp, lift_fn=make_poly_lift(3), reg=1e-4)
        rbf_lift = make_rbf_lift(n_centers=26, gamma_rbf=1.5, seed=19)
        rbf_raw = edmd_fit(X, Xp, lift_fn=rbf_lift, reg=0.0)
        rbf_reg = edmd_fit(X, Xp, lift_fn=rbf_lift, reg=0.35)

        x0 = true_p[:, 0]
        p_lin = lin_res["predict"](x0, 64)
        p_poly = poly_res["predict"](x0, 64)
        p_reg = rbf_reg["predict"](x0, 64)

        # Left framed plot: Duffing phase portrait (x, v) with v on LEFT axis + open top headroom for compact in-axes legend
        ax_l, _, fr_l = _make_plot_axes(
            self, center=(-3.25, 0.20, 0.0), x_len=5.4, y_len=3.65,
            x_range=(-1.55, 1.55, 0.8), y_range=(-1.95, 2.25, 1.0))
        l_hdr = self.make_text("Duffing Phase Portrait", color=self.ink()).scale(0.72).next_to(fr_l, UP, buff=0.12)
        xl_lab = MathTex("x", font_size=30, color=self.ink()).next_to(fr_l, DOWN, buff=0.12)
        yl_lab = MathTex("v", font_size=30, color=self.ink()).next_to(fr_l, LEFT, buff=0.16)

        def phase_curve(arr, col, sw=3.6, dashed=False):
            pts = []
            for k in range(arr.shape[1]):
                xv, vv = float(arr[0, k]), float(arr[1, k])
                if not (math.isfinite(xv) and math.isfinite(vv)):
                    break
                pts.append(ax_l.c2p(max(-1.50, min(1.50, xv)), max(-1.90, min(2.20, vv))))
            vm = VMobject(color=col, stroke_width=sw).set_points_as_corners(pts)
            return DashedVMobject(vm, num_dashes=36) if dashed else vm

        c_true = phase_curve(true_p, self.ink(), 3.0, dashed=True)
        c_lin = phase_curve(p_lin, self.accent_alt(), 3.4)
        c_poly = phase_curve(p_poly, self.accent(), 4.0)
        c_reg = phase_curve(p_reg, ManimColor("#4ADE80"), 3.8)

        # Clean compact 2x2 in-axes legend sitting strictly in open whitespace (v in [+1.55, +2.10], all curves <= +1.22)
        leg_t = _legend_entry(self, "True", self.ink()).scale(0.56).move_to(ax_l.c2p(-0.82, 1.98))
        leg_l = _legend_entry(self, "Linear", self.accent_alt()).scale(0.56).move_to(ax_l.c2p(0.68, 1.98))
        leg_p = _legend_entry(self, "Poly-3", self.accent()).scale(0.56).move_to(ax_l.c2p(-0.82, 1.62))
        leg_r = _legend_entry(self, "Ridge RBF", ManimColor("#4ADE80")).scale(0.56).move_to(ax_l.c2p(0.68, 1.62))

        # Right framed plot: Unit circle showing spurious unstable poles (alpha=0) pulled inside by ridge (alpha>0)
        ax_r = Axes(
            x_range=[-1.45, 1.45, 0.5], y_range=[-1.45, 1.45, 0.5],
            x_length=4.3, y_length=3.65,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([3.15, 0.20, 0.0])
        fr_r = _frame_axes(self, ax_r, (-1.45, 1.45), (-1.45, 1.45), 2.1)
        r_hdr = MathTex(r"\text{EDMD Poles } \mu_j", font_size=30, color=self.ink()).next_to(fr_r, UP, buff=0.12)
        unit_c = VMobject(color=self.highlight(), stroke_width=2.6).set_points_as_corners(
            [ax_r.c2p(math.cos(th), math.sin(th)) for th in np.linspace(0.0, 2.0 * math.pi, 110)])

        def pole_dots(mu_arr, col, rad=0.068):
            grp = VGroup()
            for mv in mu_arr[:14]:
                re = max(-1.40, min(1.40, float(mv.real)))
                im = max(-1.40, min(1.40, float(mv.imag)))
                grp.add(Dot(ax_r.c2p(re, im), radius=rad, color=col))
            return grp

        dots_raw = pole_dots(rbf_raw["mu"], self.accent_alt(), 0.070)
        dots_reg = pole_dots(rbf_reg["mu"], ManimColor("#4ADE80"), 0.072)

        # Staged bottom equations
        eq_edmd = VGroup(
            MathTex(r"\mathbf{K}", font_size=36, color=self.accent()),
            MathTex(r"=", font_size=36, color=self.ink()),
            MathTex(r"\boldsymbol{\Psi}_{\mathbf{X}'}\boldsymbol{\Psi}_{\mathbf{X}}^+, \quad \boldsymbol{\psi}(\mathbf{x}) \in \mathbb{R}^p", font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.30)

        eq_ridge = VGroup(
            MathTex(r"\mathbf{K}_\alpha", font_size=36, color=ManimColor("#4ADE80")),
            MathTex(r"=", font_size=36, color=self.ink()),
            MathTex(r"\boldsymbol{\Psi}_{\mathbf{X}'}\boldsymbol{\Psi}_{\mathbf{X}}^*\bigl(\boldsymbol{\Psi}_{\mathbf{X}}\boldsymbol{\Psi}_{\mathbf{X}}^* + \alpha \mathbf{I}\bigr)^{-1}", font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.30)

        # Beat 0 & 1: Headline + dictionary lifting equation
        self.play_for_beat(0, FadeIn(headline), Write(eq_edmd), total_beats=11, frac=1.00)
        self.play_for_beat(1, Indicate(eq_edmd[2], color=self.highlight(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 2 & 3: Reveal left Duffing phase portrait frame + true nonlinear spiral
        self.play_for_beat(2, FadeIn(fr_l), FadeIn(l_hdr), FadeIn(xl_lab), FadeIn(yl_lab), total_beats=11, frac=1.00)
        self.play_for_beat(3, Create(c_true), FadeIn(leg_t), total_beats=11, frac=1.00)

        # Beat 4 & 5: Linear DMD misses the cubic spring bend
        self.play_for_beat(4, Create(c_lin), FadeIn(leg_l), total_beats=11, frac=1.00)
        self.play_for_beat(5, Indicate(c_lin, color=self.accent_alt(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 6: Cubic polynomial EDMD tracks the nonlinear spiral closely!
        self.play_for_beat(6, Create(c_poly), FadeIn(leg_p), total_beats=11, frac=1.00)

        # Beat 7 & 8: Reveal right unit circle + ill-conditioned unregularized RBF poles
        self.play_for_beat(7, FadeIn(fr_r), FadeIn(r_hdr), Create(unit_c), total_beats=11, frac=1.00)
        self.play_for_beat(8, FadeIn(dots_raw), total_beats=11, frac=1.00)

        # Beat 9: Swap to ridge-regularized EDMD equation & pull poles safely inside the unit disk!
        self.play_for_beat(9, FadeOut(eq_edmd), FadeOut(dots_raw), total_beats=11, frac=0.35)
        self.play_for_beat(9, Write(eq_ridge), FadeIn(dots_reg), Create(c_reg), FadeIn(leg_r), total_beats=11, frac=1.00)

        # Beat 10: Smooth fade out into Scene 10 (3D Lorenz HAVOK)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_l), FadeOut(l_hdr), FadeOut(xl_lab), FadeOut(yl_lab),
            FadeOut(c_true), FadeOut(c_lin), FadeOut(c_poly), FadeOut(c_reg),
            FadeOut(leg_t), FadeOut(leg_l), FadeOut(leg_p), FadeOut(leg_r),
            FadeOut(fr_r), FadeOut(r_hdr), FadeOut(unit_c), FadeOut(dots_reg), FadeOut(eq_ridge))


# ---------------------------------------------------------------------------
# Scene 10: 3D Lorenz Attractor, Hankel Delay & HAVOK Forcing Bursts (12 beats)
# ---------------------------------------------------------------------------

class HankelAndHavokScene(SciVid3DScene):
    scene_id = "s10_hankel_and_havok_3d"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            Axes, Create, DashedLine, DEGREES, DOWN, FadeIn, FadeOut, Indicate,
            Line, ManimColor, MathTex, OUT, RIGHT, Rotate, UP, VGroup, VMobject,
        )

        self.set_camera_orientation(phi=62 * DEGREES, theta=-50 * DEGREES)

        headline = self.make_text("Time delays unfold hidden states and chaotic bursts")
        headline.to_edge(UP, buff=0.34)

        cx, cy, cz = -1.75, 0.05, 0.0
        side = 3.05
        half = 0.5 * side
        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.4)

        hav = lorenz_havok_analysis(n_steps=2100, dt=0.015, delays=40, rank=5, burn=400)
        xyz = hav["xyz"][::3]
        burst = hav["burst_mask"][::3]
        vf = hav["v_force"][::3]
        t_v = hav["t"][::3]

        x_c = xyz[:, 0] / 21.0
        y_c = xyz[:, 1] / 26.0
        z_c = (xyz[:, 2] - 25.0) / 21.0

        def map_lor(xv, yv, zv):
            return np.array([
                cx + max(-1.0, min(1.0, float(xv))) * (half * 0.88),
                cy + max(-1.0, min(1.0, float(yv))) * (half * 0.88),
                cz + max(-1.0, min(1.0, float(zv))) * (half * 0.88),
            ])

        # Build calm cyan butterfly wings and gold burst switch arcs in 3D
        all_pts = [map_lor(a, b, c) for a, b, c in zip(x_c, y_c, z_c)]
        lor_base = VMobject(color=self.accent(), stroke_width=2.6)
        lor_base.set_points_as_corners(all_pts)

        burst_arcs = VGroup()
        cur_seg = []
        for idx, is_b in enumerate(burst):
            if is_b:
                cur_seg.append(all_pts[idx])
            else:
                if len(cur_seg) >= 2:
                    vm = VMobject(color=self.highlight(), stroke_width=4.6)
                    vm.set_points_as_corners(cur_seg)
                    burst_arcs.add(vm)
                cur_seg = []
        if len(cur_seg) >= 2:
            vm = VMobject(color=self.highlight(), stroke_width=4.6)
            vm.set_points_as_corners(cur_seg)
            burst_arcs.add(vm)

        # Fixed-in-frame right HUD: Hankel matrix tag + HAVOK ODE + framed 4-spine v_r(t) forcing trace!
        eq_hank = MathTex(
            r"\mathbf{H} = \begin{bmatrix}x_1 & \cdots & x_{m-q+1}\\ \vdots & \ddots & \vdots\\ x_q & \cdots & x_m\end{bmatrix} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^*",
            font_size=26, color=self.accent()).move_to([3.65, 1.95, 0.0])

        eq_havok = VGroup(
            MathTex(r"\frac{\mathrm{d}}{\mathrm{d}t}\mathbf{v}_{1:r-1}", font_size=32, color=self.accent()),
            MathTex(r"\approx", font_size=32, color=self.ink()),
            MathTex(r"\mathbf{A}_{\mathrm{H}}\,\mathbf{v}_{1:r-1} + \mathbf{b}_{\mathrm{H}}\,v_r(t)", font_size=32, color=self.highlight()),
        ).arrange(RIGHT, buff=0.20).to_edge(DOWN, buff=0.30)

        vf_lim = max(1e-6, float(np.max(np.abs(vf)))) * 1.15
        t_hi = float(t_v[-1])
        ax_f = Axes(
            x_range=[0.0, t_hi, max(1.0, round(t_hi / 3.0))], y_range=[-vf_lim, vf_lim, vf_lim],
            x_length=4.7, y_length=2.15,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([3.65, -0.55, 0.0])
        fr_f = _frame_axes(self, ax_f, (0.0, t_hi), (-vf_lim, vf_lim), 1.9)
        f_zero = Line(ax_f.c2p(0.0, 0.0), ax_f.c2p(t_hi, 0.0), color=self.ink(), stroke_width=1.0)
        f_top = Line(ax_f.c2p(0.0, hav["thresh"]), ax_f.c2p(t_hi, hav["thresh"]), color=self.accent_alt(), stroke_width=1.4)
        f_bot = Line(ax_f.c2p(0.0, -hav["thresh"]), ax_f.c2p(t_hi, -hav["thresh"]), color=self.accent_alt(), stroke_width=1.4)
        vf_curve = VMobject(color=self.highlight(), stroke_width=2.6).set_points_as_corners(
            [ax_f.c2p(float(tv), max(-0.96 * vf_lim, min(0.96 * vf_lim, float(vv)))) for tv, vv in zip(t_v, vf)])
        f_hdr = MathTex(r"\text{Forcing } v_r(t)", font_size=28, color=self.highlight()).next_to(fr_f, UP, buff=0.10)

        stroke_hud = [fr_f, f_zero, f_top, f_bot, vf_curve]
        text_hud = [headline, eq_hank, eq_havok, f_hdr]
        self.add_fixed_in_frame_mobjects(*stroke_hud, *text_hud)
        for m in stroke_hud:
            m.set_fill(opacity=0.0)
            m.set_stroke(opacity=0.0)
        for m in text_hud:
            m.set_opacity(0.0)

        # Beat 0 & 1: Headline + 1:1:1 cube
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(cube), total_beats=12, frac=1.00)
        self.play_for_beat(1, eq_hank.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 2 & 3: Highlight Hankel delay matrix H unfolding hidden states
        self.play_for_beat(2, Indicate(eq_hank, color=self.accent()), total_beats=12, frac=1.00)
        self.play_for_beat(3, Create(lor_base), total_beats=12, frac=1.00)

        # Beat 4 & 5: Rotate 3D Lorenz butterfly attractor inside 1:1:1 cube
        world_grp = VGroup(cube, lor_base)
        self.play_for_beat(4, Rotate(world_grp, angle=0.40, axis=OUT, about_point=np.array([cx, cy, cz])), total_beats=12, frac=1.00)
        self.play_for_beat(5, Rotate(world_grp, angle=0.35, axis=OUT, about_point=np.array([cx, cy, cz])), total_beats=12, frac=1.00)

        # Beat 6 & 7: Reveal HAVOK ODE splitting linear core A_H from sparse forcing b_H v_r(t)
        self.play_for_beat(6, eq_havok.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(7, Indicate(eq_havok[0], color=self.accent()), total_beats=12, frac=1.00)

        # Beat 8 & 9: Reveal framed v_r(t) forcing trace (strictly stroke_hud!) showing calm stretches & threshold lines
        self.play_for_beat(
            8,
            fr_f.animate.set_stroke(opacity=1.0), f_zero.animate.set_stroke(opacity=0.40),
            f_hdr.animate.set_opacity(1.0),
            total_beats=12, frac=1.00)
        self.play_for_beat(
            9,
            vf_curve.animate.set_stroke(opacity=1.0),
            f_top.animate.set_stroke(opacity=0.65), f_bot.animate.set_stroke(opacity=0.65),
            total_beats=12, frac=1.00)

        # Beat 10: Light up exact gold forcing-burst lobe-switch arcs on the 3D Lorenz butterfly!
        burst_arcs.rotate(0.75, axis=OUT, about_point=np.array([cx, cy, cz]))
        self.play_for_beat(10, FadeIn(burst_arcs), total_beats=12, frac=0.45)
        world_grp.add(burst_arcs)
        self.play_for_beat(10, Rotate(world_grp, angle=0.32, axis=OUT, about_point=np.array([cx, cy, cz])), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Part III (Scene 11: DMDc)
        self.fade_out_at_end(
            FadeOut(world_grp),
            *[m.animate.set_stroke(opacity=0.0) for m in stroke_hud],
            *[m.animate.set_opacity(0.0) for m in text_hud])
