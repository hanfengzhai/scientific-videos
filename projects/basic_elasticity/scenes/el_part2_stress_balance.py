"""Part II Manim scenes (s06 through s10): 3D Cauchy Tetrahedron & Traction,
Stress Tensor Symmetry, Principal Stress & Mohr's Circle, Force Equilibrium PDE,
and Linear Isotropic Hooke's Law & Lamé Constants."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from el_solvers import (
    _frame_axes,
    _make_cube_wireframe,
    _make_plot_axes,
    _math_legend_entry,
    _vec_arrow3d,
    cauchy_traction_3d,
    hanging_bar_equilibrium,
    isotropic_moduli,
    mohr_circle_2d,
    stress_symmetry_torque,
)


# ---------------------------------------------------------------------------
# Scene 06: 3D Cauchy Tetrahedron & Traction Vector t(n) = sigma n (12 beats)
# ---------------------------------------------------------------------------

class CauchyTraction3DScene(SciVid3DScene):
    scene_id = "s06_cauchy_traction_3d"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            DEGREES, DOWN, FadeIn, FadeOut, Indicate, Line, ManimColor,
            MathTex, OUT, Polygon, RIGHT, Rotate, Transform, UP, VGroup,
        )

        self.set_camera_orientation(phi=60 * DEGREES, theta=-48 * DEGREES)

        headline = self.make_text("Stress tensor maps every cut normal to traction")
        headline.to_edge(UP, buff=0.34)

        rot0 = self.camera.generate_rotation_matrix()
        center_v = rot0.T @ np.array([-2.05, -0.05, 0.0])
        cx, cy, cz = float(center_v[0]), float(center_v[1]), float(center_v[2])
        side = 3.10
        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.35)

        sigma = np.array([
            [1.05, 0.36, 0.16],
            [0.36, 0.48, 0.12],
            [0.16, 0.12, 0.34],
        ], dtype=float)

        def build_tetra_state(ax_len, ay_len, az_len):
            # Back corner tucked toward (-x, -y, -z) inside 1:1:1 cube
            v0 = center_v + np.array([-0.82, -0.82, -0.78])
            vx = v0 + np.array([ax_len, 0.0, 0.0])
            vy = v0 + np.array([0.0, ay_len, 0.0])
            vz = v0 + np.array([0.0, 0.0, az_len])
            # Outward normal to slant face (vx, vy, vz)
            n_raw = np.cross(vy - vx, vz - vx)
            if np.dot(n_raw, np.array([1.0, 1.0, 1.0])) < 0:
                n_raw = -n_raw
            res = cauchy_traction_3d(sigma, n_raw)

            back_xy = Polygon(v0, vx, vy, fill_color=ManimColor("#1E3A5F"), fill_opacity=0.62, stroke_color=ManimColor("#8FA4C2"), stroke_width=1.2)
            back_xz = Polygon(v0, vx, vz, fill_color=ManimColor("#22486E"), fill_opacity=0.62, stroke_color=ManimColor("#8FA4C2"), stroke_width=1.2)
            back_yz = Polygon(v0, vy, vz, fill_color=ManimColor("#27567D"), fill_opacity=0.62, stroke_color=ManimColor("#8FA4C2"), stroke_width=1.2)
            slant = Polygon(vx, vy, vz, fill_color=ManimColor("#3A88A8"), fill_opacity=0.72, stroke_color=self.ink(), stroke_width=2.0)
            for face in (back_xy, back_xz, back_yz, slant):
                face.set_shade_in_3d(False)

            origin = (vx + vy + vz) / 3.0
            scale_t = 1.02
            n_arr = _vec_arrow3d(origin, origin + 0.88 * res["n"], color=self.ink(), stroke_width=4.2, tip_len=0.16, tip_r=0.055)
            t_arr = _vec_arrow3d(origin, origin + scale_t * res["t"], color=self.accent_alt(), stroke_width=5.0, tip_len=0.18, tip_r=0.068)
            sn_tip = origin + scale_t * res["t_normal"]
            sh_tip = origin + scale_t * res["t_shear"]
            t_tip = origin + scale_t * res["t"]
            sn_arr = _vec_arrow3d(origin, sn_tip, color=self.accent(), stroke_width=4.4, tip_len=0.16, tip_r=0.055)
            sh_arr = _vec_arrow3d(origin, sh_tip, color=self.highlight(), stroke_width=4.4, tip_len=0.16, tip_r=0.055)
            proj1 = Line(sn_tip, t_tip, color=ManimColor("#9BB2D0"), stroke_width=1.8)
            proj2 = Line(sh_tip, t_tip, color=ManimColor("#9BB2D0"), stroke_width=1.8)
            return {
                "tetra": VGroup(back_xy, back_xz, back_yz, slant),
                "n_arr": n_arr, "t_arr": t_arr,
                "sn_arr": sn_arr, "sh_arr": sh_arr,
                "proj": VGroup(proj1, proj2), "res": res,
            }

        st1 = build_tetra_state(1.62, 1.56, 1.50)
        st2 = build_tetra_state(1.25, 1.75, 1.72)

        # Fixed-in-frame right HUD (strict stroke_hud vs text_hud separation!)
        mat_sig = MathTex(
            r"\boldsymbol{\sigma} = \begin{bmatrix} \sigma_{xx} & \sigma_{xy} & \sigma_{xz} \\ \sigma_{yx} & \sigma_{yy} & \sigma_{yz} \\ \sigma_{zx} & \sigma_{zy} & \sigma_{zz} \end{bmatrix}",
            font_size=28, color=self.ink(),
        ).move_to([3.55, 1.60, 0.0])

        sw_n = Line([2.10, 0.28, 0.0], [2.56, 0.28, 0.0], color=self.ink(), stroke_width=4.4)
        tx_n = MathTex(r"\mathbf{n}\;\;(\text{unit cut normal})", font_size=25, color=self.ink()).next_to(sw_n, RIGHT, buff=0.14)

        sw_t = Line([2.10, -0.34, 0.0], [2.56, -0.34, 0.0], color=self.accent_alt(), stroke_width=4.8)
        tx_t = MathTex(r"\mathbf{t}(\mathbf{n}) = \boldsymbol{\sigma}\mathbf{n}\;\;(\text{traction})", font_size=25, color=self.accent_alt()).next_to(sw_t, RIGHT, buff=0.14)

        sw_sn = Line([2.10, -0.96, 0.0], [2.56, -0.96, 0.0], color=self.accent(), stroke_width=4.4)
        tx_sn = MathTex(r"\sigma_n = \mathbf{n}\cdot\mathbf{t}\;\;(\text{normal})", font_size=25, color=self.accent()).next_to(sw_sn, RIGHT, buff=0.14)

        sw_tn = Line([2.10, -1.58, 0.0], [2.56, -1.58, 0.0], color=self.highlight(), stroke_width=4.4)
        tx_tn = MathTex(r"\tau_n = \|\mathbf{t} - \sigma_n\mathbf{n}\|\;\;(\text{shear})", font_size=25, color=self.highlight()).next_to(sw_tn, RIGHT, buff=0.14)

        eq_bot = MathTex(
            r"\mathbf{t}(\mathbf{n}) = \boldsymbol{\sigma}\mathbf{n}, \qquad \sigma_n = \mathbf{n}\cdot\mathbf{t}, \qquad \tau_n = \|\mathbf{t} - \sigma_n\mathbf{n}\|",
            font_size=31, color=self.ink(),
        ).to_edge(DOWN, buff=0.28)

        stroke_hud = [sw_n, sw_t, sw_sn, sw_tn]
        text_hud = [headline, mat_sig, tx_n, tx_t, tx_sn, tx_tn, eq_bot]
        self.add_fixed_in_frame_mobjects(*stroke_hud, *text_hud)
        for m in stroke_hud:
            m.set_fill(opacity=0.0)
            m.set_stroke(opacity=0.0)
        for m in text_hud:
            m.set_opacity(0.0)

        # Safe local-axis continuous 3D orbit around fixed center_v (zero HUD drift, zero frozen holds!)
        spin_objs = [
            cube,
            st1["tetra"], st1["n_arr"], st1["t_arr"],
            st2["tetra"], st2["n_arr"], st2["t_arr"],
            st2["sn_arr"], st2["sh_arr"], st2["proj"],
        ]
        yaw0 = -10.0 * DEGREES
        for mobj in spin_objs:
            mobj.rotate(yaw0, axis=OUT, about_point=center_v)

        spin_active = [True]
        omega_rate = [-0.025]

        def _spin_3d(dt):
            if spin_active[0] and dt > 0.0:
                ang = omega_rate[0] * dt
                for mobj in spin_objs:
                    mobj.rotate(ang, axis=OUT, about_point=center_v)

        self.add_updater(_spin_3d)
        self._ambient_active = True

        # Beat 0 & 1: Headline + 1:1:1 cube + 3D Cauchy tetrahedron
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(cube), total_beats=12, frac=1.00)
        self.play_for_beat(1, FadeIn(st1["tetra"]), total_beats=12, frac=1.00)

        # Beat 2 & 3: Unit normal arrow n + coral traction arrow t(n)
        self.play_for_beat(2, FadeIn(st1["n_arr"]), sw_n.animate.set_stroke(opacity=1.0), tx_n.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(3, FadeIn(st1["t_arr"]), sw_t.animate.set_stroke(opacity=1.0), tx_t.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 4: Tilt cut face to second angle showing traction vector swinging with normal n!
        spin_active[0] = False
        self.play_for_beat(
            4,
            Transform(st1["tetra"], st2["tetra"]),
            Transform(st1["n_arr"], st2["n_arr"]),
            Transform(st1["t_arr"], st2["t_arr"]),
            total_beats=12, frac=0.22, max_anim_s=None,
        )
        for target_m in (st2["tetra"], st2["n_arr"], st2["t_arr"]):
            spin_objs.remove(target_m)
        spin_active[0] = True
        self.play_for_beat(4, total_beats=12, frac=1.00)

        # Beat 5 & 6: Cauchy theorem bottom equation + 3x3 stress tensor sigma
        self.play_for_beat(5, eq_bot.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(6, mat_sig.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 7: Highlight 3x3 stress tensor sigma
        self.play_for_beat(7, Indicate(mat_sig, color=self.accent()), total_beats=12, frac=1.00)

        # Beat 8 & 9: Decompose traction t into normal stress sigma_n and shear tau_n on active cut
        self.play_for_beat(8, FadeIn(st2["sn_arr"]), sw_sn.animate.set_stroke(opacity=1.0), tx_sn.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(9, FadeIn(st2["sh_arr"]), FadeIn(st2["proj"]), sw_tn.animate.set_stroke(opacity=1.0), tx_tn.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 10: Faster showcase 3D orbit highlighting right triangle (t, sigma_n n, tau_n)
        omega_rate[0] = -0.045
        self.play_for_beat(10, total_beats=12, frac=1.00)

        # Beat 11: Keep 3D orbit active continuously through fade_out_at_end into Scene 07
        omega_rate[0] = -0.025
        self.fade_out_at_end(
            FadeOut(cube), FadeOut(st1["tetra"]), FadeOut(st1["n_arr"]), FadeOut(st1["t_arr"]),
            FadeOut(st2["sn_arr"]), FadeOut(st2["sh_arr"]), FadeOut(st2["proj"]),
            *[m.animate.set_stroke(opacity=0.0) for m in stroke_hud],
            *[m.animate.set_opacity(0.0) for m in text_hud],
        )
        spin_active[0] = False
        self.remove_updater(_spin_3d)
        self._ambient_active = False


# ---------------------------------------------------------------------------
# Scene 07: Stress Tensor Symmetry via Moment Balance (11 beats)
# ---------------------------------------------------------------------------

class StressSymmetryScene(SciVidScene):
    scene_id = "s07_stress_symmetry"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Arc, Arrow, Axes, Create, DEGREES, DOWN, FadeIn, FadeOut, Indicate,
            LEFT, Line, ManimColor, MathTex, RIGHT, Square, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Moment balance forces matching shear stresses on faces")
        headline.to_edge(UP, buff=0.34)

        # Left: Differential stress element dx x dy with complementary shears sigma_xy & sigma_yx
        ec = np.array([-3.65, 0.30, 0.0])
        h = 1.15
        elem = Square(side_length=2.0 * h, color=self.ink(), stroke_width=2.6, fill_color=self.accent(), fill_opacity=0.14).move_to(ec)
        dim_lbl = MathTex(r"dx \times dy", font_size=28, color=self.ink()).move_to(ec)

        # Vertical x-faces: sigma_yx (CCW couple, coral)
        off = 0.24
        arr_r = Arrow(ec + [h + off, -0.78, 0], ec + [h + off, 0.78, 0], buff=0.0, color=self.accent_alt(), stroke_width=4.6)
        arr_l = Arrow(ec + [-h - off, 0.78, 0], ec + [-h - off, -0.78, 0], buff=0.0, color=self.accent_alt(), stroke_width=4.6)
        lbl_yx = MathTex(r"\sigma_{yx}", font_size=30, color=self.accent_alt()).next_to(arr_r, RIGHT, buff=0.14)
        grp_yx = VGroup(arr_r, arr_l, lbl_yx)

        # Horizontal y-faces: sigma_xy (CW couple, bright cyan/blue)
        arr_t = Arrow(ec + [-0.78, h + off, 0], ec + [0.78, h + off, 0], buff=0.0, color=self.accent(), stroke_width=4.6)
        arr_b = Arrow(ec + [0.78, -h - off, 0], ec + [-0.78, -h - off, 0], buff=0.0, color=self.accent(), stroke_width=4.6)
        lbl_xy = MathTex(r"\sigma_{xy}", font_size=30, color=self.accent()).next_to(arr_t, UP, buff=0.12)
        grp_xy = VGroup(arr_t, arr_b, lbl_xy)

        # Unbalanced CCW torque curved arrow inside element with clear arrowhead!
        spin_arc = Arc(radius=0.72, start_angle=-0.35, angle=1.45 * math.pi, arc_center=ec, color=self.highlight(), stroke_width=4.2)
        spin_arc.add_tip(tip_length=0.22)
        spin_lbl = MathTex(r"\alpha_z \to \infty", font_size=25, color=self.highlight()).move_to(ec)

        # Right framed log-log plot with clean integer LaTeX ticks & slope = -2 callout!
        dxs = np.geomspace(1.0, 1e-6, 49)
        alphas = [abs(stress_symmetry_torque(20e6, 55e6, dx=d, dy=d, dz=d)["alpha_z"]) for d in dxs]
        lx = np.log10(dxs)
        la = np.log10(alphas)
        ax = Axes(
            x_range=[-6.3, 0.3, 2.0], y_range=[3.5, 17.5, 4.0],
            x_length=5.05, y_length=3.50,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False},
        ).move_to([3.45, 0.34, 0.0])
        fr = _frame_axes(self, ax, (-6.3, 0.3), (3.5, 17.5), 2.1)

        x_ticks = VGroup()
        x_tick_lbls = VGroup()
        for xv in (-6, -4, -2, 0):
            pt = ax.c2p(float(xv), 3.5)
            tk = Line(pt, pt + DOWN * 0.09, color=self.ink(), stroke_width=1.6)
            lb = MathTex(str(xv), font_size=22, color=self.ink()).next_to(tk, DOWN, buff=0.08)
            x_ticks.add(tk)
            x_tick_lbls.add(lb)

        y_ticks = VGroup()
        y_tick_lbls = VGroup()
        for yv in (4, 8, 12, 16):
            pt = ax.c2p(-6.3, float(yv))
            tk = Line(pt, pt + LEFT * 0.09, color=self.ink(), stroke_width=1.6)
            lb = MathTex(str(yv), font_size=22, color=self.ink()).next_to(tk, LEFT, buff=0.10)
            y_ticks.add(tk)
            y_tick_lbls.add(lb)

        xr_lab = MathTex(r"\log_{10}(dx\;[\mathrm{m}])", font_size=25, color=self.ink()).next_to(x_tick_lbls, DOWN, buff=0.14)
        yr_lab = MathTex(r"\log_{10}(|\alpha_z|\;[\mathrm{rad/s}^2])", font_size=24, color=self.ink()).rotate(90 * DEGREES).next_to(y_tick_lbls, LEFT, buff=0.16)

        c_alpha = VMobject(color=self.accent_alt(), stroke_width=4.2).set_points_as_corners(
            [ax.c2p(float(x), float(np.clip(y, 3.7, 17.3))) for x, y in zip(lx, la)]
        )
        slope_tag = MathTex(r"\alpha_z \sim \frac{\sigma_{yx} - \sigma_{xy}}{\rho\,dx^2}", font_size=25, color=self.highlight()).move_to(ax.c2p(-1.95, 14.8))
        slope_m2 = MathTex(r"\text{slope} = -2", font_size=24, color=self.accent_alt()).move_to(ax.c2p(-4.35, 8.8))

        sym_badge = MathTex(r"9 \longrightarrow 6\;\text{entries in 3D}", font_size=28, color=ManimColor("#4ADE80")).move_to([-3.65, -1.98, 0.0])

        eq_mom = MathTex(
            r"\sum M_z = (\sigma_{yx} - \sigma_{xy})\,dx\,dy\,dz = 0 \;\implies\; \boldsymbol{\sigma} = \boldsymbol{\sigma}^T",
            font_size=32, color=self.ink(),
        ).to_edge(DOWN, buff=0.28)

        # Beat 0: Headline + differential block dx x dy
        self.play_for_beat(0, FadeIn(headline), FadeIn(elem), FadeIn(dim_lbl), total_beats=11, frac=1.00)

        # Beat 1 & 2: Vertical x-face coral shear sigma_yx (CCW couple)
        self.play_for_beat(1, FadeIn(grp_yx), total_beats=11, frac=1.00)
        self.play_for_beat(2, Indicate(grp_yx, color=self.accent_alt()), total_beats=11, frac=1.00)

        # Beat 3 & 4: Horizontal y-face blue shear sigma_xy (CW couple) + moment sum equation
        self.play_for_beat(3, FadeIn(grp_xy), total_beats=11, frac=1.00)
        self.play_for_beat(4, Write(eq_mom), total_beats=11, frac=1.00)

        # Beat 5: Unbalanced CCW torque curved arrow showing mismatch spins the tiny cube
        self.play_for_beat(5, FadeOut(dim_lbl), FadeIn(spin_arc), FadeIn(spin_lbl), total_beats=11, frac=1.00)

        # Beat 6, 7 & 8: Reveal right log-log axes with integer ticks & alpha_z ~ 1/dx^2 curve + slope = -2!
        self.play_for_beat(
            6,
            FadeIn(fr), FadeIn(x_ticks), FadeIn(x_tick_lbls),
            FadeIn(y_ticks), FadeIn(y_tick_lbls), FadeIn(xr_lab), FadeIn(yr_lab),
            total_beats=11, frac=1.00,
        )
        self.play_for_beat(7, Write(slope_tag), total_beats=11, frac=1.00)
        self.play_for_beat(8, Create(c_alpha), FadeIn(slope_m2), total_beats=11, frac=1.00)

        # Beat 9: Lock symmetry -> clear runaway spin, green symmetry badge (9 -> 6 entries)
        self.play_for_beat(9, FadeOut(spin_arc), FadeOut(spin_lbl), FadeIn(dim_lbl), elem.animate.set_fill(ManimColor("#4ADE80"), opacity=0.20), Write(sym_badge), total_beats=11, frac=1.00)

        # Beat 10: Smooth fade out into Scene 08 (Principal Stress & Mohr's Circle)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(elem), FadeOut(dim_lbl), FadeOut(grp_xy), FadeOut(grp_yx),
            FadeOut(fr), FadeOut(x_ticks), FadeOut(x_tick_lbls), FadeOut(y_ticks), FadeOut(y_tick_lbls),
            FadeOut(xr_lab), FadeOut(yr_lab), FadeOut(c_alpha), FadeOut(slope_tag), FadeOut(slope_m2),
            FadeOut(sym_badge), FadeOut(eq_mom),
        )


# ---------------------------------------------------------------------------
# Scene 08: Principal Stress & Mohr's Circle Construction (12 beats)
# ---------------------------------------------------------------------------

class PrincipalStressMohrScene(SciVidScene):
    scene_id = "s08_principal_stress_mohr"
    default_duration_s = 86.0

    def construct(self):
        from manim import (
            Arrow, Create, DashedLine, DEGREES, Dot, DOWN, FadeIn, FadeOut, Indicate,
            LEFT, Line, ManimColor, MathTex, RIGHT, Rotate, Square, Transform,
            UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Rotating the element shows shear-free principal stresses")
        headline.to_edge(UP, buff=0.34)

        mc = mohr_circle_2d(sxx=90.0, syy=20.0, txy=40.0)
        th_p = mc["theta_p_rad"]
        th_sh = th_p + 0.25 * math.pi

        # Left 1:1 square framed Mohr's circle axes (true geometric circle!)
        ax, _, fr = _make_plot_axes(
            self, center=(-3.10, 0.30, 0.0), x_len=4.40, y_len=4.40,
            x_range=(-40.0, 150.0, 50.0), y_range=(-95.0, 95.0, 50.0),
            include_ticks=False,
        )
        sig_axis = Line(ax.c2p(-40.0, 0.0), ax.c2p(150.0, 0.0), color=ManimColor("#6E82A0"), stroke_width=1.4)
        tau_axis = Line(ax.c2p(0.0, -95.0), ax.c2p(0.0, 95.0), color=ManimColor("#6E82A0"), stroke_width=1.4)
        xl = MathTex(r"\sigma\;[\mathrm{MPa}]", font_size=26, color=self.ink()).next_to(fr, DOWN, buff=0.10)
        yl = MathTex(r"\tau\;[\mathrm{MPa}]", font_size=26, color=self.ink()).rotate(90 * DEGREES).next_to(fr, LEFT, buff=0.14)

        circ_pts = [ax.c2p(float(s), float(t)) for s, t in zip(mc["circ_s"], mc["circ_t"])]
        mohr_circ = VMobject(color=self.accent(), stroke_width=3.6).set_points_as_corners(circ_pts)
        dot_avg = Dot(ax.c2p(mc["s_avg"], 0.0), radius=0.07, color=self.ink())
        dot_s1 = Dot(ax.c2p(mc["s1"], 0.0), radius=0.09, color=self.accent_alt())
        dot_s2 = Dot(ax.c2p(mc["s2"], 0.0), radius=0.09, color=ManimColor("#4ADE80"))
        lbl_s1 = MathTex(r"\sigma_1", font_size=26, color=self.accent_alt()).next_to(dot_s1, DOWN + RIGHT, buff=0.06)
        lbl_s2 = MathTex(r"\sigma_2", font_size=26, color=ManimColor("#4ADE80")).next_to(dot_s2, DOWN + LEFT, buff=0.06)

        dot_tmax = Dot(ax.c2p(mc["s_avg"], mc["tau_max"]), radius=0.08, color=self.highlight())
        lbl_tmax = MathTex(r"\tau_{\max} = R", font_size=24, color=self.highlight()).next_to(dot_tmax, UP, buff=0.08)

        def make_diameter(theta_val, col):
            sxp, syp, txyp = mc["transform"](theta_val)
            pA = ax.c2p(sxp, txyp)
            pB = ax.c2p(syp, -txyp)
            ln = Line(pA, pB, color=col, stroke_width=3.4)
            dA = Dot(pA, radius=0.085, color=col)
            return VGroup(ln, dA)

        diam_ref = DashedLine(ax.c2p(90.0, 40.0), ax.c2p(20.0, -40.0), color=ManimColor("#7A8FA8"), stroke_width=1.8)
        diam_act = make_diameter(0.0, self.highlight())
        diam_mid = make_diameter(0.5 * th_p, self.highlight())
        diam_princ = make_diameter(th_p, self.accent_alt())
        diam_shear = make_diameter(th_sh, self.highlight())

        # Right: Physical stress element rotating in sync!
        rc = np.array([3.30, 0.50, 0.0])

        def build_stress_elem(theta_val, fill_col=None):
            sxp, syp, txyp = mc["transform"](theta_val)
            h = 0.86
            c = fill_col if fill_col is not None else self.accent()
            sq = Square(side_length=2.0 * h, color=self.ink(), stroke_width=2.4, fill_color=c, fill_opacity=0.18)
            norm_grp = VGroup(sq)
            sc = 0.0085
            lx = max(0.22, min(0.95, abs(sxp) * sc))
            ly = max(0.16, min(0.95, abs(syp) * sc))
            norm_grp.add(Arrow([h + 0.04, 0, 0], [h + 0.04 + lx, 0, 0], buff=0.0, color=self.accent_alt(), stroke_width=4.0))
            norm_grp.add(Arrow([-h - 0.04, 0, 0], [-h - 0.04 - lx, 0, 0], buff=0.0, color=self.accent_alt(), stroke_width=4.0))
            norm_grp.add(Arrow([0, h + 0.04, 0], [0, h + 0.04 + ly, 0], buff=0.0, color=ManimColor("#4ADE80"), stroke_width=3.6))
            norm_grp.add(Arrow([0, -h - 0.04, 0], [0, -h - 0.04 - ly, 0], buff=0.0, color=ManimColor("#4ADE80"), stroke_width=3.6))
            norm_grp.rotate(theta_val, about_point=[0.0, 0.0, 0.0])
            norm_grp.move_to(rc)

            shear_grp = VGroup()
            if abs(txyp) > 2.0:
                lt = max(0.25, min(0.90, abs(txyp) * sc * 1.15))
                sgn = 1.0 if txyp >= 0 else -1.0
                shear_grp.add(Arrow([h + 0.16, -sgn * lt * 0.5, 0], [h + 0.16, sgn * lt * 0.5, 0], buff=0.0, color=self.highlight(), stroke_width=3.6))
                shear_grp.add(Arrow([-h - 0.16, sgn * lt * 0.5, 0], [-h - 0.16, -sgn * lt * 0.5, 0], buff=0.0, color=self.highlight(), stroke_width=3.6))
                shear_grp.add(Arrow([-sgn * lt * 0.5, h + 0.16, 0], [sgn * lt * 0.5, h + 0.16, 0], buff=0.0, color=self.highlight(), stroke_width=3.6))
                shear_grp.add(Arrow([sgn * lt * 0.5, -h - 0.16, 0], [-sgn * lt * 0.5, -h - 0.16, 0], buff=0.0, color=self.highlight(), stroke_width=3.6))
                shear_grp.rotate(theta_val, about_point=[0.0, 0.0, 0.0])
                shear_grp.move_to(rc)
            return norm_grp, shear_grp

        elem_0, sh_0 = build_stress_elem(0.0, fill_col=self.accent())
        elem_mid, sh_mid = build_stress_elem(0.5 * th_p, fill_col=self.accent())
        elem_p, _ = build_stress_elem(th_p, fill_col=self.accent_alt())
        elem_s, sh_s = build_stress_elem(th_sh, fill_col=self.highlight())

        elem_hdr = MathTex(r"\theta = 0^\circ", font_size=28, color=self.ink()).move_to([3.30, 2.25, 0.0])
        elem_hdr_mid = MathTex(rf"\theta = {0.5 * mc['theta_p_deg']:.1f}^\circ", font_size=28, color=self.highlight()).move_to([3.30, 2.25, 0.0])
        elem_hdr_p = MathTex(rf"\theta_p = {mc['theta_p_deg']:.1f}^\circ \;(\tau = 0)", font_size=28, color=self.accent_alt()).move_to([3.30, 2.25, 0.0])
        elem_hdr_s = MathTex(r"\theta_p + 45^\circ \;(\tau_{\max})", font_size=28, color=self.highlight()).move_to([3.30, 2.25, 0.0])

        tan_note = MathTex(r"\tan 2\theta_p = \frac{2\tau_{xy}}{\sigma_{xx} - \sigma_{yy}}", font_size=27, color=self.accent()).move_to([3.30, -1.55, 0.0])

        eq_princ = MathTex(
            r"\sigma_{1,2} = \frac{\sigma_{xx} + \sigma_{yy}}{2} \pm \sqrt{\left(\frac{\sigma_{xx} - \sigma_{yy}}{2}\right)^2 + \tau_{xy}^2}",
            font_size=31, color=self.ink(),
        ).to_edge(DOWN, buff=0.26)

        # Beat 0 & 1: Headline + initial stress element on right
        self.play_for_beat(0, FadeIn(headline), FadeIn(elem_0), FadeIn(sh_0), FadeIn(elem_hdr), total_beats=12, frac=1.00)
        self.play_for_beat(1, Rotate(elem_0, angle=0.22, about_point=rc), Rotate(sh_0, angle=0.22, about_point=rc), total_beats=12, frac=1.00)

        # Beat 2 & 3: Reset element smoothly + draw Mohr's circle frame & teal circle!
        self.play_for_beat(2, Rotate(elem_0, angle=-0.22, about_point=rc), Rotate(sh_0, angle=-0.22, about_point=rc), FadeIn(fr), FadeIn(sig_axis), FadeIn(tau_axis), FadeIn(xl), FadeIn(yl), total_beats=12, frac=1.00)
        self.play_for_beat(3, Create(mohr_circ), total_beats=12, frac=1.00)

        # Beat 4 & 5: Center sigma_avg + radius R + principal stress formula
        self.play_for_beat(4, FadeIn(dot_avg), FadeIn(diam_ref), FadeIn(diam_act), total_beats=12, frac=1.00)
        self.play_for_beat(5, Write(eq_princ), total_beats=12, frac=1.00)

        # Beat 6: Turn stress square and gold diameter partway together (theta vs 2*theta)
        self.play_for_beat(6, FadeOut(elem_hdr), total_beats=12, frac=0.35)
        self.play_for_beat(
            6,
            Transform(elem_0, elem_mid),
            Transform(sh_0, sh_mid),
            Transform(diam_act, diam_mid),
            FadeIn(elem_hdr_mid),
            total_beats=12, frac=1.00,
        )

        # Beat 7: Write tan(2 theta_p) and finish turning to principal angle theta_p
        self.play_for_beat(7, FadeOut(elem_hdr_mid), total_beats=12, frac=0.35)
        self.play_for_beat(
            7,
            Write(tan_note),
            Transform(elem_0, elem_p),
            Rotate(sh_0, angle=0.5 * th_p, about_point=rc),
            Transform(diam_act, diam_princ),
            FadeIn(elem_hdr_p),
            total_beats=12, frac=1.00,
        )

        # Beat 8: Yellow shear arrows vanish to zero and expose principal stresses sigma_1, sigma_2
        self.play_for_beat(8, FadeOut(sh_0), FadeIn(dot_s1), FadeIn(lbl_s1), FadeIn(dot_s2), FadeIn(lbl_s2), total_beats=12, frac=1.00)

        # Beat 9: Rotate 45 deg more -> vertical diameter hitting peak shear tau_max = R!
        self.play_for_beat(9, FadeOut(elem_hdr_p), total_beats=12, frac=0.35)
        self.play_for_beat(
            9,
            Transform(elem_0, elem_s),
            FadeIn(sh_s),
            Transform(diam_act, diam_shear),
            FadeIn(elem_hdr_s),
            FadeIn(dot_tmax), FadeIn(lbl_tmax),
            total_beats=12, frac=1.00,
        )

        # Beat 10: Highlight principal equation
        self.play_for_beat(10, Indicate(eq_princ, color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Scene 09 (Force Equilibrium PDE)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr), FadeOut(sig_axis), FadeOut(tau_axis), FadeOut(xl), FadeOut(yl),
            FadeOut(mohr_circ), FadeOut(dot_avg), FadeOut(diam_ref), FadeOut(diam_act),
            FadeOut(dot_s1), FadeOut(lbl_s1), FadeOut(dot_s2), FadeOut(lbl_s2),
            FadeOut(dot_tmax), FadeOut(lbl_tmax),
            FadeOut(elem_0), FadeOut(sh_s), FadeOut(elem_hdr_s), FadeOut(tan_note), FadeOut(eq_princ),
        )


# ---------------------------------------------------------------------------
# Scene 09: Static Force Equilibrium PDE div(sigma) + b = 0 (11 beats)
# ---------------------------------------------------------------------------

class ForceEquilibriumPdeScene(SciVidScene):
    scene_id = "s09_force_equilibrium_pde"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Arrow, Create, DOWN, FadeIn, FadeOut, Indicate, ManimColor,
            MathTex, RIGHT, Square, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Spatial stress gradients balance distributed body forces")
        headline.to_edge(UP, buff=0.34)

        # Left: Differential element with varying normal & shear stresses + body force b
        ec = np.array([-3.35, 0.35, 0.0])
        h = 1.12
        box = Square(side_length=2.0 * h, color=self.ink(), stroke_width=2.5, fill_color=self.accent(), fill_opacity=0.14).move_to(ec)

        # Left & right normal stresses sigma_xx vs sigma_xx + d(sigma_xx)
        a_left = Arrow(ec + [-h - 0.06, 0, 0], ec + [-h - 0.88, 0, 0], buff=0.0, color=self.accent(), stroke_width=4.4)
        a_right = Arrow(ec + [h + 0.06, 0, 0], ec + [h + 1.24, 0, 0], buff=0.0, color=self.accent_alt(), stroke_width=4.8)
        t_left = MathTex(r"\sigma_{xx}", font_size=26, color=self.accent()).next_to(a_left, UP, buff=0.10)
        t_right = MathTex(r"\sigma_{xx} + \frac{\partial\sigma_{xx}}{\partial x}dx", font_size=24, color=self.accent_alt()).next_to(a_right, UP, buff=0.12).shift([0.34, 0.0, 0.0])

        # Top & bottom shear stresses sigma_xy vs sigma_xy + d(sigma_xy)
        a_bot = Arrow(ec + [0.46, -h - 0.22, 0], ec + [-0.46, -h - 0.22, 0], buff=0.0, color=self.highlight(), stroke_width=3.8)
        a_top = Arrow(ec + [-0.62, h + 0.22, 0], ec + [0.62, h + 0.22, 0], buff=0.0, color=self.highlight(), stroke_width=4.4)
        t_top = MathTex(r"\sigma_{xy} + \frac{\partial\sigma_{xy}}{\partial y}dy", font_size=24, color=self.highlight()).next_to(a_top, UP, buff=0.08)
        t_bot = MathTex(r"\sigma_{xy}", font_size=24, color=self.highlight()).next_to(a_bot, DOWN, buff=0.08)

        # Interior body force b
        a_body = Arrow(ec + [-0.45, 0, 0], ec + [0.55, 0, 0], buff=0.0, color=ManimColor("#4ADE80"), stroke_width=5.0)
        t_body = MathTex(r"\mathbf{b}", font_size=30, color=ManimColor("#4ADE80")).next_to(a_body, UP, buff=0.08)

        # Right framed plot: Real hanging bar under gravity (sigma_yy(y) = rho * g * y)
        hb = hanging_bar_equilibrium(L=2.0, rho=7850.0, g=9.81, n_pts=41)
        s_kpa = hb["syy"] / 1000.0
        s_top = float(np.max(s_kpa)) * 1.15
        ax, _, fr = _make_plot_axes(
            self, center=(3.35, 0.30, 0.0), x_len=4.9, y_len=3.6,
            x_range=(0.0, 2.0, 0.5), y_range=(0.0, s_top, 50.0),
        )
        xr_lab = MathTex(r"y\;\text{[m]}", font_size=26, color=self.ink()).next_to(fr, DOWN, buff=0.10)
        yr_lab = MathTex(r"\sigma_{yy}(y)\;\text{[kPa]}", font_size=26, color=self.accent()).next_to(fr, UP, buff=0.10)
        c_hang = VMobject(color=self.accent(), stroke_width=4.4).set_points_as_corners(
            [ax.c2p(float(y), float(s)) for y, s in zip(hb["y"], s_kpa)]
        )
        hang_eq = MathTex(r"\sigma_{yy}(y) = \rho g y", font_size=28, color=self.highlight()).move_to(ax.c2p(1.05, s_top * 0.78))
        slope_note = MathTex(r"\frac{d\sigma_{yy}}{dy} - \rho g = 0", font_size=25, color=ManimColor("#4ADE80")).move_to(ax.c2p(1.25, s_top * 0.25))

        # Bottom equations: component PDE -> compact vector PDE (swapped cleanly at frac=0.35!)
        eq_comp = MathTex(
            r"\frac{\partial \sigma_{xx}}{\partial x} + \frac{\partial \sigma_{xy}}{\partial y} + b_x = 0",
            font_size=33, color=self.ink(),
        ).to_edge(DOWN, buff=0.28)
        eq_vec = VGroup(
            MathTex(r"\nabla \cdot \boldsymbol{\sigma} + \mathbf{b}", font_size=38, color=self.accent()),
            MathTex("=", font_size=38, color=self.ink()),
            MathTex(r"\mathbf{0}", font_size=38, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.28)

        # Beat 0 & 1: Headline + differential block + varying normal stress sigma_xx
        self.play_for_beat(0, FadeIn(headline), FadeIn(box), FadeIn(a_left), FadeIn(t_left), total_beats=11, frac=1.00)
        self.play_for_beat(1, FadeIn(a_right), FadeIn(t_right), total_beats=11, frac=1.00)

        # Beat 2: Varying top & bottom shear stress sigma_xy
        self.play_for_beat(2, FadeIn(a_bot), FadeIn(t_bot), FadeIn(a_top), FadeIn(t_top), total_beats=11, frac=1.00)

        # Beat 3 & 4: Distributed interior body force b + highlight balance
        self.play_for_beat(3, FadeIn(a_body), FadeIn(t_body), total_beats=11, frac=1.00)
        self.play_for_beat(4, Indicate(box, color=ManimColor("#4ADE80")), total_beats=11, frac=1.00)

        # Beat 5: Write horizontal pointwise PDE
        self.play_for_beat(5, Write(eq_comp), total_beats=11, frac=1.00)

        # Beat 6: Swap cleanly to compact vector form div(sigma) + b = 0
        self.play_for_beat(6, FadeOut(eq_comp), total_beats=11, frac=0.35)
        self.play_for_beat(6, Write(eq_vec), total_beats=11, frac=1.00)

        # Beat 7 & 8: Reveal right hanging-bar gravity equilibrium plot sigma_yy(y) = rho g y!
        self.play_for_beat(7, FadeIn(fr), FadeIn(xr_lab), FadeIn(yr_lab), total_beats=11, frac=1.00)
        self.play_for_beat(8, Create(c_hang), Write(hang_eq), Write(slope_note), total_beats=11, frac=1.00)

        # Beat 9: Highlight universal vector PDE (3 equations vs 6 stress unknowns)
        self.play_for_beat(9, Indicate(eq_vec, color=self.highlight()), total_beats=11, frac=1.00)

        # Beat 10: Smooth fade out into Scene 10 (Hooke's Law & Lamé Constants)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(box),
            FadeOut(a_left), FadeOut(t_left), FadeOut(a_right), FadeOut(t_right),
            FadeOut(a_bot), FadeOut(t_bot), FadeOut(a_top), FadeOut(t_top),
            FadeOut(a_body), FadeOut(t_body),
            FadeOut(fr), FadeOut(xr_lab), FadeOut(yr_lab), FadeOut(c_hang), FadeOut(hang_eq), FadeOut(slope_note),
            FadeOut(eq_vec),
        )


# ---------------------------------------------------------------------------
# Scene 10: Linear Isotropic Hooke's Law & Lamé Moduli (12 beats)
# ---------------------------------------------------------------------------

class HookesLawAndLameScene(SciVidScene):
    scene_id = "s10_hookes_law_and_lame"
    default_duration_s = 86.0

    def construct(self):
        from manim import (
            Arrow, Axes, Create, DashedLine, DashedVMobject, DOWN, FadeIn,
            FadeOut, Indicate, LEFT, Line, ManimColor, MathTex, Rectangle, RIGHT,
            Transform, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Two isotropic constants link stress and strain")
        headline.to_edge(UP, buff=0.34)

        # Left: Uniaxial tensile bar morphing across Steel (nu=0.30), Rubber (nu=0.48), Auxetic (nu=-0.30)
        bc = np.array([-3.35, 0.45, 0.0])
        L0, H0 = 2.90, 1.18
        ref_bar = DashedVMobject(Rectangle(width=L0, height=H0, color=ManimColor("#7A8FA8"), stroke_width=1.8, fill_opacity=0.0).move_to(bc), num_dashes=34)

        def make_bar(ax_stretch, nu_val, col):
            Ld = L0 * (1.0 + ax_stretch)
            Hd = H0 * (1.0 - nu_val * ax_stretch * 1.45)
            bar = Rectangle(width=Ld, height=Hd, color=col, stroke_width=3.0, fill_color=col, fill_opacity=0.22).move_to(bc)
            al = Arrow(bc + [-0.5 * Ld - 0.06, 0, 0], bc + [-0.5 * Ld - 0.68, 0, 0], buff=0.0, color=self.accent_alt(), stroke_width=4.4)
            ar = Arrow(bc + [0.5 * Ld + 0.06, 0, 0], bc + [0.5 * Ld + 0.68, 0, 0], buff=0.0, color=self.accent_alt(), stroke_width=4.4)
            if nu_val >= 0.0:
                at = Arrow(bc + [0, 0.5 * H0 + 0.48, 0], bc + [0, 0.5 * Hd + 0.06, 0], buff=0.0, color=self.accent(), stroke_width=3.6)
                ab = Arrow(bc + [0, -0.5 * H0 - 0.48, 0], bc + [0, -0.5 * Hd - 0.06, 0], buff=0.0, color=self.accent(), stroke_width=3.6)
            else:
                at = Arrow(bc + [0, 0.5 * Hd + 0.04, 0], bc + [0, 0.5 * Hd + 0.52, 0], buff=0.0, color=self.highlight(), stroke_width=3.6)
                ab = Arrow(bc + [0, -0.5 * Hd - 0.04, 0], bc + [0, -0.5 * Hd - 0.52, 0], buff=0.0, color=self.highlight(), stroke_width=3.6)
            return VGroup(bar, al, ar, at, ab)

        bar_steel = make_bar(0.24, 0.30, self.accent())
        bar_rubber = make_bar(0.32, 0.48, ManimColor("#4ADE80"))
        bar_aux = make_bar(0.26, -0.30, self.highlight())

        mat_lbl = MathTex(r"\text{Steel } (\nu = 0.30)", font_size=30, color=self.accent()).move_to([-3.35, 1.92, 0.0])
        mat_rub = MathTex(r"\text{Rubber } (\nu = 0.48)", font_size=30, color=ManimColor("#4ADE80")).move_to([-3.35, 1.92, 0.0])
        mat_aux = MathTex(r"\text{Auxetic } (\nu = -0.30)", font_size=30, color=self.highlight()).move_to([-3.35, 1.92, 0.0])

        nu_rule = MathTex(r"\varepsilon_{xx} = \frac{\sigma_{xx}}{E}, \quad \varepsilon_{yy} = -\nu\,\varepsilon_{xx}", font_size=26, color=self.ink()).move_to([-3.35, -1.25, 0.0])

        # Right framed plot: Moduli G/E, K/E, lambda/E vs Poisson's ratio nu in [-0.6, 0.46]!
        nus = np.linspace(-0.60, 0.46, 120)
        g_rat = [isotropic_moduli(1.0, v)["G"] for v in nus]
        k_rat = [isotropic_moduli(1.0, v)["K"] for v in nus]
        l_rat = [isotropic_moduli(1.0, v)["lam"] for v in nus]

        ax = Axes(
            x_range=[-0.65, 0.55, 0.25], y_range=[-1.0, 5.2, 1.0],
            x_length=5.3, y_length=3.65,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False},
        ).move_to([3.20, 0.32, 0.0])
        fr = _frame_axes(self, ax, (-0.65, 0.55), (-1.0, 5.2), 2.1)
        zero_v = DashedLine(ax.c2p(0.0, -1.0), ax.c2p(0.0, 5.2), color=ManimColor("#7A8FA8"), stroke_width=1.6, dash_length=0.10)
        zero_h = DashedLine(ax.c2p(-0.65, 0.0), ax.c2p(0.55, 0.0), color=ManimColor("#55657D"), stroke_width=1.2, dash_length=0.10)
        nu0_tick = Line(ax.c2p(0.0, -1.0), ax.c2p(0.0, -1.0) + DOWN * 0.09, color=self.ink(), stroke_width=1.6)
        nu0_lbl = MathTex(r"\nu = 0", font_size=22, color=self.ink()).next_to(nu0_tick, DOWN, buff=0.06)
        xr_lab = MathTex(r"\text{Poisson's ratio }\nu", font_size=26, color=self.ink()).next_to(fr, DOWN, buff=0.46)
        yr_lab = MathTex(r"\text{Modulus} / E", font_size=26, color=self.ink()).next_to(fr, UP, buff=0.10)

        lim_line = DashedLine(ax.c2p(0.50, -1.0), ax.c2p(0.50, 5.2), color=self.accent_alt(), stroke_width=2.0)
        lim_lbl = MathTex(r"\nu = 0.5", font_size=22, color=self.accent_alt()).move_to(ax.c2p(0.36, 4.75))

        def clamped_curve(xs_a, ys_a, col, sw=3.8):
            pts = [ax.c2p(float(x), float(y)) for x, y in zip(xs_a, ys_a) if -0.95 <= float(y) <= 5.05]
            return VMobject(color=col, stroke_width=sw).set_points_as_corners(pts)

        c_G = clamped_curve(nus, g_rat, ManimColor("#4ADE80"), 3.8)
        c_K = clamped_curve(nus, k_rat, self.accent(), 4.0)
        c_L = clamped_curve(nus, l_rat, self.highlight(), 3.8)

        leg = VGroup(
            _math_legend_entry(self, r"G/E = \frac{1}{2(1+\nu)}", ManimColor("#4ADE80"), font_size=22),
            _math_legend_entry(self, r"K/E = \frac{1}{3(1-2\nu)}", self.accent(), font_size=22),
            _math_legend_entry(self, r"\lambda/E", self.highlight(), font_size=22),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to(ax.c2p(-0.34, 3.65)).align_to(ax.c2p(-0.60, 3.65), LEFT)

        eq_hooke = VGroup(
            MathTex(r"\boldsymbol{\sigma}", font_size=36, color=self.accent_alt()),
            MathTex("=", font_size=36, color=self.ink()),
            MathTex(r"2\mu\,\boldsymbol{\varepsilon} + \lambda\,\mathrm{tr}(\boldsymbol{\varepsilon})\,\mathbf{I}", font_size=36, color=self.accent()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.28)

        eq_stab = MathTex(r"E > 0, \qquad -1 < \nu < 0.5", font_size=30, color=ManimColor("#4ADE80")).move_to([-3.35, -1.95, 0.0])

        # Beat 0 & 1: Headline + isotropic Hooke's law at bottom
        self.play_for_beat(0, FadeIn(headline), total_beats=12, frac=1.00)
        self.play_for_beat(1, Write(eq_hooke), total_beats=12, frac=1.00)

        # Beat 2 & 3: Steel tensile bar stretching axially & pinching laterally
        self.play_for_beat(2, FadeIn(ref_bar), FadeIn(bar_steel), FadeIn(mat_lbl), total_beats=12, frac=1.00)
        self.play_for_beat(3, Write(nu_rule), total_beats=12, frac=1.00)

        # Beat 4: Rubber (nu = 0.48) strong lateral pinch (clean label swap at frac=0.35!)
        self.play_for_beat(4, FadeOut(mat_lbl), total_beats=12, frac=0.35)
        self.play_for_beat(4, Transform(bar_steel, bar_rubber), FadeIn(mat_rub), total_beats=12, frac=1.00)

        # Beat 5: Auxetic foam (nu = -0.30) widening outward!
        self.play_for_beat(5, FadeOut(mat_rub), total_beats=12, frac=0.35)
        self.play_for_beat(5, Transform(bar_steel, bar_aux), FadeIn(mat_aux), total_beats=12, frac=1.00)

        # Beat 6, 7 & 8: Reveal right plot frame with nu=0 reference line + G/E, K/E, lambda/E curves!
        self.play_for_beat(
            6,
            FadeIn(fr), FadeIn(zero_v), FadeIn(zero_h), FadeIn(nu0_tick), FadeIn(nu0_lbl),
            FadeIn(xr_lab), FadeIn(yr_lab), Create(c_G), FadeIn(leg[0]),
            total_beats=12, frac=1.00,
        )
        self.play_for_beat(7, Create(c_K), FadeIn(leg[1]), total_beats=12, frac=1.00)
        self.play_for_beat(8, Create(c_L), FadeIn(leg[2]), total_beats=12, frac=1.00)

        # Beat 9: Incompressibility asymptote nu -> 0.5-
        self.play_for_beat(9, Create(lim_line), FadeIn(lim_lbl), Indicate(c_K, color=self.accent(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 10: Thermodynamic stability window E > 0, -1 < nu < 0.5
        self.play_for_beat(10, Write(eq_stab), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Part III Scene 11 (Strain Energy Density)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(ref_bar), FadeOut(bar_steel), FadeOut(mat_aux), FadeOut(nu_rule),
            FadeOut(eq_stab), FadeOut(fr), FadeOut(zero_v), FadeOut(zero_h), FadeOut(nu0_tick), FadeOut(nu0_lbl),
            FadeOut(xr_lab), FadeOut(yr_lab),
            FadeOut(c_G), FadeOut(c_K), FadeOut(c_L), FadeOut(leg), FadeOut(lim_line), FadeOut(lim_lbl),
            FadeOut(eq_hooke),
        )
