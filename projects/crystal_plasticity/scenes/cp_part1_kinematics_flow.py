"""Part I Manim scenes (s01 through s05): 3D Crystal Yield, 3D Multiplicative Split,
Plastic Velocity Gradient L^p, Schmid Law & 12 FCC Slip Systems, and Viscoplastic Rate Laws."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from cp_solvers import (
    _frame_axes,
    _make_cube_wireframe,
    _make_plot_axes,
    _make_transformed_box,
    _math_legend_entry,
    _vec_arrow3d,
    fcc_slip_systems,
    multiplicative_split_3d,
    plastic_velocity_gradient_2d,
    schmid_angle_curve,
    schmid_factor_uniaxial,
    viscoplastic_power_law,
    viscoplastic_yield_contour,
)


# ---------------------------------------------------------------------------
# Scene 01: 3D FCC Crystal Shearing on Glowing {111} Slip Plane (12 beats)
# ---------------------------------------------------------------------------

class CrystalYield3DScene(SciVid3DScene):
    scene_id = "s01_crystal_yield_3d"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            Create, DEGREES, Dot3D, DOWN, FadeIn, FadeOut, Indicate, Line,
            ManimColor, MathTex, OUT, Polygon, RIGHT, Rotate, Transform, UP, VGroup,
        )

        self.set_camera_orientation(phi=60 * DEGREES, theta=-48 * DEGREES)

        headline = self.make_text("Atomic slip planes control when crystals yield")
        headline.to_edge(UP, buff=0.34)

        side = 3.05
        # Place cube cleanly at fixed screen-left coordinates so local-axis 3D orbit never drifts onto HUD
        rot0 = self.camera.generate_rotation_matrix()
        ctr = rot0.T @ np.array([-2.55, -0.05, 0.0], dtype=float)
        cx, cy, cz = float(ctr[0]), float(ctr[1]), float(ctr[2])
        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.25)

        # Compute real FCC [123] (soft) vs [111] (stiff) Schmid factors
        systems = fcc_slip_systems()
        s_soft = schmid_factor_uniaxial([1.0, 2.0, 3.0], systems)
        s_stiff = schmid_factor_uniaxial([1.0, 1.0, 1.0], systems)

        # Build 3D FCC crystal block inside 1:1:1 cube split by an inclined {111} slip plane
        hs = 0.68
        # Unsheared crystal and top-slipped crystal along [-1, 0, 1]/sqrt(2) on (111)
        # True FCC (111) plane cuts cube edges at 6 hexagonal vertices:
        hex_local = [
            np.array([hs, -hs, 0.0]),
            np.array([hs, 0.0, -hs]),
            np.array([0.0, hs, -hs]),
            np.array([-hs, hs, 0.0]),
            np.array([-hs, 0.0, hs]),
            np.array([0.0, -hs, hs]),
        ]
        slip_plane = Polygon(
            *[ctr + p for p in hex_local],
            fill_color=self.highlight(), fill_opacity=0.38,
            stroke_color=self.highlight(), stroke_width=2.6,
        )
        slip_plane.set_shade_in_3d(False)

        # Reference FCC crystal block (before slip) + sheared crystal block (u . s_110 > 0, tau > 0)
        m_111 = np.array([1.0, 1.0, 1.0], dtype=float) / math.sqrt(3.0)
        s_110 = np.array([-1.0, 0.0, 1.0], dtype=float) / math.sqrt(2.0)

        def build_fcc_block(shear_amp=0.0):
            F_sh = np.eye(3, dtype=float) + float(shear_amp) * np.outer(s_110, m_111)
            blk = _make_transformed_box(
                F_sh, center=ctr, half_ext=(hs, hs, hs),
                fill_color="#58C4DD", fill_opacity=0.18,
                edge_color="#DCE7F5", stroke_width=2.1,
            )
            # Add authentic FCC corner & face-center atomic dots transformed by F_sh (fast unshaded low-poly)
            atoms = VGroup()
            for sx in (-hs, hs):
                for sy in (-hs, hs):
                    for sz in (-hs, hs):
                        pt = ctr + F_sh @ np.array([sx, sy, sz], dtype=float)
                        d = Dot3D(point=pt, radius=0.044, color=self.accent(), resolution=(3, 4))
                        d.set_shade_in_3d(False)
                        atoms.add(d)
            face_centers = [
                (hs, 0, 0), (-hs, 0, 0), (0, hs, 0), (0, -hs, 0), (0, 0, hs), (0, 0, -hs),
            ]
            for fx, fy, fz in face_centers:
                pt = ctr + F_sh @ np.array([fx, fy, fz], dtype=float)
                d = Dot3D(point=pt, radius=0.050, color=self.highlight(), resolution=(3, 4))
                d.set_shade_in_3d(False)
                atoms.add(d)
            return VGroup(blk, atoms)

        crys_ref = build_fcc_block(0.0)
        crys_sheared = build_fcc_block(0.42)

        # Pure-vector 3D arrows: vertical load u, plane normal m, slip direction s
        arr_load_top = _vec_arrow3d(ctr + np.array([0.0, 0.0, hs + 0.12]), ctr + np.array([0.0, 0.0, hs + 0.62]),
                                    color=self.accent_alt(), stroke_width=4.6)
        arr_load_bot = _vec_arrow3d(ctr + np.array([0.0, 0.0, -hs - 0.12]), ctr + np.array([0.0, 0.0, -hs - 0.62]),
                                    color=self.accent_alt(), stroke_width=4.6)
        arr_m = _vec_arrow3d(ctr, ctr + m_111 * 0.88, color=self.highlight(), stroke_width=4.4)
        arr_s = _vec_arrow3d(ctr, ctr + s_110 * 0.90, color=ManimColor("#4ADE80"), stroke_width=4.6)

        # Right fixed-in-frame HUD (strict separation: stroke_hud vs text_hud!)
        hud_plane = MathTex(r"\{111\}\langle 110\rangle\;\text{FCC slip}", font_size=30, color=self.highlight()).move_to([3.55, 2.08, 0.0])

        sw_u = Line([1.45, 1.32, 0.0], [1.95, 1.32, 0.0], color=self.accent_alt(), stroke_width=4.6)
        tx_u = MathTex(r"\sigma\;\text{(tensile axis }\mathbf{u}\text{)}", font_size=25, color=self.accent_alt()).next_to(sw_u, RIGHT, buff=0.16)

        sw_m = Line([1.45, 0.72, 0.0], [1.95, 0.72, 0.0], color=self.highlight(), stroke_width=4.6)
        tx_m = MathTex(r"\mathbf{m}\;\text{(normal, angle }\phi\text{)}", font_size=25, color=self.highlight()).next_to(sw_m, RIGHT, buff=0.16)

        sw_s = Line([1.45, 0.12, 0.0], [1.95, 0.12, 0.0], color=ManimColor("#4ADE80"), stroke_width=4.6)
        tx_s = MathTex(r"\mathbf{s}\;\text{(slip direction, angle }\lambda\text{)}", font_size=25, color=ManimColor("#4ADE80")).next_to(sw_s, RIGHT, buff=0.16)

        soft_tag = MathTex(
            rf"\text{{Soft }} [123]:\; m = {s_soft['max_m']:.3f}",
            font_size=28, color=ManimColor("#4ADE80"),
        ).move_to([3.55, -0.78, 0.0])

        stiff_tag = MathTex(
            rf"\text{{Stiff }} [111]:\; m = {s_stiff['max_m']:.3f}",
            font_size=28, color=self.accent_alt(),
        ).move_to([3.55, -1.45, 0.0])

        eq_bot = VGroup(
            MathTex(r"\tau^\alpha", font_size=36, color=self.accent()),
            MathTex("=", font_size=36, color=self.ink()),
            MathTex(r"\sigma \cos\phi \cos\lambda, \qquad |\tau^\alpha| \ge g^\alpha", font_size=36, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.28)

        stroke_hud = [sw_u, sw_m, sw_s]
        text_hud = [headline, hud_plane, tx_u, tx_m, tx_s, soft_tag, stiff_tag, eq_bot]
        self.add_fixed_in_frame_mobjects(*stroke_hud, *text_hud)
        for m in stroke_hud:
            m.set_fill(opacity=0.0)
            m.set_stroke(opacity=0.0)
        for m in text_hud:
            m.set_opacity(0.0)

        world_grp = VGroup(cube, crys_ref, arr_load_top, arr_load_bot)
        extra_3d = [slip_plane, arr_m, arr_s, crys_sheared]
        spin_active = [True]

        def _spin_3d(dt):
            if not spin_active[0]:
                return
            ang = 0.045 * dt
            world_grp.rotate(ang, axis=OUT, about_point=ctr)
            for m in extra_3d:
                if m not in world_grp.submobjects:
                    m.rotate(ang, axis=OUT, about_point=ctr)

        self.add_updater(_spin_3d)
        self._ambient_active = True

        # Beat 0 & 1: Headline + 1:1:1 cube + FCC 3D crystal + vertical load arrows immediately on Beat 0
        spin_active[0] = False
        self.play_for_beat(
            0, headline.animate.set_opacity(1.0), FadeIn(cube), FadeIn(crys_ref),
            FadeIn(arr_load_top), FadeIn(arr_load_bot),
            sw_u.animate.set_stroke(opacity=1.0), tx_u.animate.set_opacity(1.0),
            total_beats=12, frac=0.18, max_anim_s=None)
        spin_active[0] = True
        self.play_for_beat(0, total_beats=12, frac=1.00)

        spin_active[0] = False
        self.play_for_beat(1, Indicate(crys_ref[1], color=self.highlight(), scale_factor=1.12), total_beats=12, frac=0.18, max_anim_s=None)
        spin_active[0] = True
        self.play_for_beat(1, total_beats=12, frac=1.00)

        # Beat 2: Highlight glowing {111} close-packed octahedral slip plane
        spin_active[0] = False
        self.play_for_beat(2, FadeIn(slip_plane), hud_plane.animate.set_opacity(1.0), total_beats=12, frac=0.18, max_anim_s=None)
        world_grp.add(slip_plane)
        spin_active[0] = True
        self.play_for_beat(2, total_beats=12, frac=1.00)

        # Beat 3: Show plane normal m (angle phi) and slip direction s (angle lambda)
        spin_active[0] = False
        self.play_for_beat(
            3, FadeIn(arr_m), FadeIn(arr_s),
            sw_m.animate.set_stroke(opacity=1.0), tx_m.animate.set_opacity(1.0),
            sw_s.animate.set_stroke(opacity=1.0), tx_s.animate.set_opacity(1.0),
            total_beats=12, frac=0.18, max_anim_s=None)
        world_grp.add(arr_m, arr_s)
        spin_active[0] = True
        self.play_for_beat(3, total_beats=12, frac=1.00)

        # Beat 4 & 5: Resolved shear equation tau = sigma cos(phi) cos(lambda) & yield threshold g^alpha
        self.play_for_beat(4, eq_bot.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(5, Indicate(eq_bot, color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 6: Permanently shear the 3D crystal along slip direction s on the {111} plane (vertical elongation)!
        spin_active[0] = False
        self.play_for_beat(6, Transform(crys_ref, crys_sheared), total_beats=12, frac=0.18, max_anim_s=None)
        spin_active[0] = True
        self.play_for_beat(6, total_beats=12, frac=1.00)

        # Beat 7: Smooth 3D rotation showing permanent sheared shape & slip plane geometry
        spin_active[0] = False
        self.play_for_beat(7, Rotate(world_grp, angle=0.45, axis=OUT, about_point=ctr), total_beats=12, frac=1.00, max_anim_s=None)
        spin_active[0] = True

        # Beat 8 & 9: Compare soft [123] (m = 0.467) vs stiff [111] (m = 0.272) orientations
        self.play_for_beat(8, soft_tag.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(9, stiff_tag.animate.set_opacity(1.0), total_beats=12, frac=0.22)
        spin_active[0] = False
        self.play_for_beat(9, Rotate(world_grp, angle=0.35, axis=OUT, about_point=ctr), total_beats=12, frac=1.00, max_anim_s=None)
        spin_active[0] = True

        # Beat 10: Emphasize orientation control across grains (keep smooth local 3D orbit running!)
        self.play_for_beat(10, Indicate(soft_tag, color=ManimColor("#4ADE80")), Indicate(stiff_tag, color=self.accent_alt()), total_beats=12, frac=1.00)

        # Beat 11: Keep _spin_3d and _ambient_active running continuously through Beat 11 hold and FadeOut
        self.fade_out_at_end(
            FadeOut(world_grp),
            *[m.animate.set_stroke(opacity=0.0) for m in stroke_hud],
            *[m.animate.set_opacity(0.0) for m in text_hud],
        )


# ---------------------------------------------------------------------------
# Scene 02: 3D Multiplicative Split F = F^e F^p (12 beats)
# ---------------------------------------------------------------------------

class MultiplicativeSplit3DScene(SciVid3DScene):
    scene_id = "s02_multiplicative_split_3d"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            DEGREES, DOWN, FadeIn, FadeOut, Indicate, Line, ManimColor,
            MathTex, OUT, RIGHT, Rotate, Transform, UP, VGroup,
        )

        self.set_camera_orientation(phi=62 * DEGREES, theta=-50 * DEGREES)

        headline = self.make_text("Slip reshapes crystal while elastic stretch spins lattice")
        headline.to_edge(UP, buff=0.34)

        side = 3.05
        # Place cube cleanly at fixed screen-left coordinates so local-axis 3D orbit never drifts onto HUD
        rot0 = self.camera.generate_rotation_matrix()
        ctr = rot0.T @ np.array([-2.55, -0.05, 0.0], dtype=float)
        cx, cy, cz = float(ctr[0]), float(ctr[1]), float(ctr[2])
        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.25)

        split = multiplicative_split_3d(gamma=0.45, stretch=1.12, spin_deg=18.0, nu=0.30)
        I3 = np.eye(3, dtype=float)
        Fp = split["Fp"]
        Fe = split["Fe"]
        F = split["F"]

        hs = 0.62

        def build_lattice_grid(F_lat, color="#F7C948"):
            grp = VGroup()
            col = ManimColor(color)
            vals = (-0.34, 0.0, 0.34)
            # Internal 3D atomic grid bars transformed ONLY by lattice map F_lat (I in B0 and B*, Fe in B)
            for a in vals:
                for b in vals:
                    p0 = ctr + F_lat @ np.array([-0.38, a, b])
                    p1 = ctr + F_lat @ np.array([0.38, a, b])
                    grp.add(Line(p0, p1, color=col, stroke_width=1.5, stroke_opacity=0.80))
                    q0 = ctr + F_lat @ np.array([a, b, -0.38])
                    q1 = ctr + F_lat @ np.array([a, b, 0.38])
                    grp.add(Line(q0, q1, color=col, stroke_width=1.5, stroke_opacity=0.80))
            return grp

        def build_basis_arrows(F_lat):
            a1 = _vec_arrow3d(ctr, ctr + F_lat @ np.array([0.58, 0.0, 0.0]), color=ManimColor("#4ADE80"), stroke_width=4.2)
            a3 = _vec_arrow3d(ctr, ctr + F_lat @ np.array([0.0, 0.0, 0.58]), color=self.highlight(), stroke_width=4.2)
            return VGroup(a1, a3)

        shell_ref = _make_transformed_box(I3, center=ctr, half_ext=(hs, hs, hs), fill_color="#58C4DD", fill_opacity=0.18, edge_color="#58C4DD", stroke_width=2.2)
        shell_int = _make_transformed_box(Fp, center=ctr, half_ext=(hs, hs, hs), fill_color="#4ADE80", fill_opacity=0.20, edge_color="#4ADE80", stroke_width=2.2)
        shell_cur = _make_transformed_box(F, center=ctr, half_ext=(hs, hs, hs), fill_color="#FC6255", fill_opacity=0.22, edge_color="#FC6255", stroke_width=2.2)

        lat_ref = build_lattice_grid(I3, "#F7C948")
        lat_cur = build_lattice_grid(Fe, "#F7C948")
        arrows_ref = build_basis_arrows(I3)
        arrows_cur = build_basis_arrows(Fe)

        # Right fixed-in-frame HUD (strict separation: stroke_hud vs text_hud!)
        st_b0 = MathTex(r"\mathcal{B}_0:\;\text{Reference (unstressed)}", font_size=26, color=self.accent()).move_to([3.55, 2.00, 0.0])
        st_bs = MathTex(r"\mathcal{B}^*:\;\mathbf{F}^p\text{ slip (lattice fixed)}", font_size=26, color=ManimColor("#4ADE80")).move_to([3.55, 1.25, 0.0])
        st_bc = MathTex(r"\mathcal{B}:\;\mathbf{F}^e\text{ stretch \& spin}", font_size=26, color=self.accent_alt()).move_to([3.55, 0.50, 0.0])

        det_fp = MathTex(rf"\det\mathbf{{F}}^p = {split['det_Fp']:.3f}\;\;(\text{{constant volume}})", font_size=27, color=ManimColor("#4ADE80")).move_to([3.55, -0.45, 0.0])
        det_fe = MathTex(rf"\det\mathbf{{F}}^e = {split['det_Fe']:.3f},\;\; \theta_e = {split['spin_deg']:.0f}^\circ", font_size=27, color=self.highlight()).move_to([3.55, -1.15, 0.0])
        ee_eq = MathTex(r"\mathbf{E}^e = \tfrac{1}{2}((\mathbf{F}^e)^T\mathbf{F}^e - \mathbf{I})", font_size=26, color=self.ink()).move_to([3.55, -1.85, 0.0])

        eq_bot = VGroup(
            MathTex(r"\mathbf{F}", font_size=38, color=self.accent()),
            MathTex("=", font_size=38, color=self.ink()),
            MathTex(r"\mathbf{F}^e \mathbf{F}^p, \qquad \det\mathbf{F}^p = 1", font_size=38, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.28)

        text_hud = [headline, st_b0, st_bs, st_bc, det_fp, det_fe, ee_eq, eq_bot]
        self.add_fixed_in_frame_mobjects(*text_hud)
        for m in text_hud:
            m.set_opacity(0.0)

        world_grp = VGroup(cube, shell_ref)
        extra_3d = [lat_ref, arrows_ref, shell_int, shell_cur, lat_cur, arrows_cur]
        spin_active = [True]

        def _spin_3d(dt):
            if not spin_active[0]:
                return
            ang = 0.04 * dt
            world_grp.rotate(ang, axis=OUT, about_point=ctr)
            for m in extra_3d:
                if m not in world_grp.submobjects:
                    m.rotate(ang, axis=OUT, about_point=ctr)

        self.add_updater(_spin_3d)
        self._ambient_active = True

        # Beat 0 & 1: Headline + 1:1:1 cube + crystal shell on Beat 0, F = F^e F^p + atomic grid on Beat 1
        spin_active[0] = False
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(cube), FadeIn(shell_ref), total_beats=12, frac=0.18, max_anim_s=None)
        spin_active[0] = True
        self.play_for_beat(0, total_beats=12, frac=1.00)

        spin_active[0] = False
        self.play_for_beat(1, eq_bot.animate.set_opacity(1.0), FadeIn(lat_ref), total_beats=12, frac=0.18, max_anim_s=None)
        world_grp.add(lat_ref)
        spin_active[0] = True
        self.play_for_beat(1, total_beats=12, frac=1.00)

        # Beat 2: Highlight unstressed reference crystal B_0 with straight internal atomic lattice & basis arrows
        spin_active[0] = False
        self.play_for_beat(2, FadeIn(arrows_ref), st_b0.animate.set_opacity(1.0), Indicate(lat_ref, color=self.highlight(), scale_factor=1.03), total_beats=12, frac=0.18, max_anim_s=None)
        world_grp.add(arrows_ref)
        spin_active[0] = True
        self.play_for_beat(2, total_beats=12, frac=1.00)

        # Beat 3: Transform ONLY outer shell by F^p -> intermediate sheared crystal B* (lattice stays fixed!)
        spin_active[0] = False
        self.play_for_beat(3, Transform(shell_ref, shell_int), st_bs.animate.set_opacity(1.0), total_beats=12, frac=0.18, max_anim_s=None)
        spin_active[0] = True
        self.play_for_beat(3, total_beats=12, frac=1.00)

        # Beat 4: Highlight unrotated internal lattice inside B*
        self.play_for_beat(4, Indicate(st_bs, color=ManimColor("#4ADE80")), total_beats=12, frac=1.00)

        # Beat 5 & 6: Constant plastic volume det(F^p) = 1.000 + smooth 3D turn
        self.play_for_beat(5, det_fp.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        spin_active[0] = False
        self.play_for_beat(6, Rotate(world_grp, angle=0.35, axis=OUT, about_point=ctr), total_beats=12, frac=1.00, max_anim_s=None)
        shell_cur.rotate(0.35, axis=OUT, about_point=ctr)
        lat_cur.rotate(0.35, axis=OUT, about_point=ctr)
        arrows_cur.rotate(0.35, axis=OUT, about_point=ctr)
        spin_active[0] = True

        # Beat 7 & 8: Apply elastic stretch and lattice spin F^e to BOTH shell and atomic lattice!
        self.play_for_beat(7, st_bc.animate.set_opacity(1.0), det_fe.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        spin_active[0] = False
        self.play_for_beat(8, Transform(shell_ref, shell_cur), Transform(lat_ref, lat_cur), Transform(arrows_ref, arrows_cur), total_beats=12, frac=0.18, max_anim_s=None)
        spin_active[0] = True
        self.play_for_beat(8, total_beats=12, frac=1.00)

        # Beat 9: Elastic Green-Lagrange strain E^e carrying stress
        self.play_for_beat(9, ee_eq.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 10: Rotate final crystal B showing tilted lattice planes (texture evolution)
        spin_active[0] = False
        self.play_for_beat(10, Rotate(world_grp, angle=0.45, axis=OUT, about_point=ctr), total_beats=12, frac=1.00, max_anim_s=None)
        spin_active[0] = True

        # Beat 11: Keep _spin_3d and _ambient_active running continuously through Beat 11 hold and FadeOut
        self.fade_out_at_end(
            FadeOut(world_grp),
            *[m.animate.set_opacity(0.0) for m in text_hud],
        )


# ---------------------------------------------------------------------------
# Scene 03: Plastic Velocity Gradient L^p = D^p + W^p (11 beats)
# ---------------------------------------------------------------------------

class PlasticVelocityGradientScene(SciVidScene):
    scene_id = "s03_plastic_velocity_gradient"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Arrow, Circle, Create, DashedLine, DOWN, FadeIn, FadeOut, Indicate,
            ManimColor, MathTex, Rectangle, RIGHT, Transform, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Slip rates sum into stretch and plastic spin")
        headline.to_edge(UP, buff=0.34)

        res_s = plastic_velocity_gradient_2d(phi_deg=30.0, gamma_dot=1.0, mode="single")
        res_d = plastic_velocity_gradient_2d(phi_deg=30.0, gamma_dot=1.0, mode="double")

        # Left circular material element + velocity field v^p = L^p x
        ctr = np.array([-3.20, 0.35, 0.0])
        R = 1.60
        ref_circ = Circle(radius=R, color=self.ink(), stroke_width=2.0, fill_color=self.accent(), fill_opacity=0.10).move_to(ctr)

        def build_vel_visual(res, double_slip=False):
            grp = VGroup()
            s1, m1 = res["s1"], res["m1"]
            plane1 = DashedLine(
                ctr - np.array([s1[0], s1[1], 0.0]) * (R * 1.28),
                ctr + np.array([s1[0], s1[1], 0.0]) * (R * 1.28),
                color=self.accent(), stroke_width=2.0,
            )
            grp.add(plane1)
            if double_slip:
                s2 = res["s2"]
                plane2 = DashedLine(
                    ctr - np.array([s2[0], s2[1], 0.0]) * (R * 1.28),
                    ctr + np.array([s2[0], s2[1], 0.0]) * (R * 1.28),
                    color=self.accent(), stroke_width=1.6,
                )
                grp.add(plane2)

            # Displaced contour x + dt * L^p x
            Lp = res["Lp"]
            angs = np.linspace(0.0, 2.0 * math.pi, 65)
            d_pts = []
            for a in angs:
                xv = np.array([math.cos(a), math.sin(a)])
                vv = Lp @ xv
                pt = ctr + np.array([(xv[0] + 0.24 * vv[0]) * R, (xv[1] + 0.24 * vv[1]) * R, 0.0])
                d_pts.append(pt)
            def_loop = VMobject(color=self.accent_alt(), stroke_width=2.8)
            def_loop.set_points_as_corners(d_pts)
            grp.add(def_loop)

            # Perimeter velocity arrows
            for k in range(12):
                a = 2.0 * math.pi * k / 12.0
                xv = np.array([math.cos(a), math.sin(a)])
                vv = Lp @ xv
                if float(np.linalg.norm(vv)) > 0.12:
                    p0 = ctr + np.array([xv[0] * R, xv[1] * R, 0.0])
                    p1 = p0 + np.array([vv[0] * 0.42, vv[1] * 0.42, 0.0])
                    grp.add(Arrow(p0, p1, buff=0.0, color=self.accent_alt(), stroke_width=3.0, max_tip_length_to_length_ratio=0.35))

            # Slip direction s and normal m arrows (offset s perpendicularly off plane1 into clean interior)
            arr_s = Arrow(ctr, ctr + np.array([s1[0], s1[1], 0.0]) * (R * 0.62), buff=0.0, color=ManimColor("#4ADE80"), stroke_width=4.2)
            arr_m = Arrow(ctr, ctr + np.array([m1[0], m1[1], 0.0]) * (R * 0.62), buff=0.0, color=self.highlight(), stroke_width=4.2)
            lbl_s = MathTex(r"\mathbf{s}", font_size=28, color=ManimColor("#4ADE80")).move_to(
                ctr + np.array([s1[0], s1[1], 0.0]) * (R * 0.62) - np.array([m1[0], m1[1], 0.0]) * 0.30
            )
            lbl_m = MathTex(r"\mathbf{m}", font_size=28, color=self.highlight()).move_to(ctr + np.array([m1[0], m1[1], 0.0]) * (R * 0.80))
            grp.add(arr_s, arr_m, lbl_s, lbl_m)
            return grp

        vel_single = build_vel_visual(res_s, double_slip=False)
        vel_double = build_vel_visual(res_d, double_slip=True)
        mode_lbl_s = self.make_text("Single Slip (Shear and Spin)", color=self.highlight()).scale(0.66).move_to([-3.20, 2.38, 0.0])
        mode_lbl_d = self.make_text("Symmetric Double Slip (Zero Spin)", color=ManimColor("#4ADE80")).scale(0.66).move_to([-3.20, 2.38, 0.0])

        # Right side: Real computed 2x2 matrices L^p, D^p, W^p
        def _clean_val(v):
            return 0.0 if abs(float(v)) < 1e-12 else float(v)

        def make_mat_card(sym_tex, role_txt, mat, col, y_pos):
            box = Rectangle(width=5.45, height=1.22, stroke_color=col, stroke_width=2.0,
                            fill_color=ManimColor("#161E2E"), fill_opacity=0.95).move_to([3.15, y_pos, 0.0])
            sym = MathTex(sym_tex, font_size=32, color=col).move_to([1.10, y_pos + 0.16, 0.0])
            rol = self.make_text(role_txt, color=ManimColor("#B8C7DC")).scale(0.50).move_to([1.10, y_pos - 0.28, 0.0])
            m00, m01 = _clean_val(mat[0, 0]), _clean_val(mat[0, 1])
            m10, m11 = _clean_val(mat[1, 0]), _clean_val(mat[1, 1])
            m_tex = MathTex(
                rf"\begin{{pmatrix}} {m00:+.2f} & {m01:+.2f} \\ {m10:+.2f} & {m11:+.2f} \end{{pmatrix}}",
                font_size=28, color=self.ink(),
            ).move_to([3.95, y_pos, 0.0])
            return VGroup(box, sym, rol, m_tex)

        c_lp_s = make_mat_card(r"\mathbf{L}^p", "Total", res_s["Lp"], self.accent_alt(), 1.62)
        c_dp_s = make_mat_card(r"\mathbf{D}^p", "Stretch", res_s["Dp"], self.accent(), 0.20)
        c_wp_s = make_mat_card(r"\mathbf{W}^p", "Spin", res_s["Wp"], self.highlight(), -1.22)

        c_lp_d = make_mat_card(r"\mathbf{L}^p", "Total", res_d["Lp"], self.accent_alt(), 1.62)
        c_dp_d = make_mat_card(r"\mathbf{D}^p", "Stretch", res_d["Dp"], self.accent(), 0.20)
        c_wp_d = make_mat_card(r"\mathbf{W}^p", "Zero Spin", res_d["Wp"], ManimColor("#4ADE80"), -1.22)

        tr_badge = MathTex(r"\mathbf{s}^\alpha \cdot \mathbf{m}^\alpha = 0 \;\implies\; \operatorname{tr}(\mathbf{L}^p) = 0",
                           font_size=25, color=ManimColor("#4ADE80")).move_to([-3.20, -1.68, 0.0])

        eq_bot = MathTex(
            r"\mathbf{L}^p", r"=",
            r"\dot{\mathbf{F}}^p(\mathbf{F}^p)^{-1} = \sum_{\alpha} \dot{\gamma}^\alpha\,\mathbf{s}^\alpha \otimes \mathbf{m}^\alpha",
            font_size=34,
        ).to_edge(DOWN, buff=0.26)
        eq_bot[0].set_color(self.accent())
        eq_bot[1].set_color(self.ink())
        eq_bot[2].set_color(self.highlight())

        # Beat 0 & 1: Headline + governing L^p sum equation immediately on Beat 0
        self.play_for_beat(0, FadeIn(headline), Write(eq_bot), total_beats=11, frac=1.00)
        self.play_for_beat(1, Indicate(eq_bot[2], color=self.highlight()), total_beats=11, frac=1.00)

        # Beat 2 & 3: Orthogonality s . m = 0 -> tr(L^p) = 0 + reference circular patch
        self.play_for_beat(2, FadeIn(ref_circ), FadeIn(mode_lbl_s), total_beats=11, frac=1.00)
        self.play_for_beat(3, Write(tr_badge), total_beats=11, frac=1.00)

        # Beat 4: Single-slip velocity field v^p = L^p x + total L^p card
        self.play_for_beat(4, FadeIn(vel_single), FadeIn(c_lp_s), total_beats=11, frac=1.00)

        # Beat 5: Symmetric D^p and antisymmetric spin W^p cards
        self.play_for_beat(5, FadeIn(c_dp_s), FadeIn(c_wp_s), total_beats=11, frac=1.00)

        # Beat 6 & 7: Highlight nonzero spin W_12 driving elastic lattice rotation
        self.play_for_beat(6, Indicate(c_wp_s[3], color=self.highlight()), total_beats=11, frac=1.00)
        self.play_for_beat(7, Indicate(c_wp_s[3], color=self.highlight()), total_beats=11, frac=1.00)

        # Beat 8: Switch left patch AND matrices simultaneously to symmetric double slip (Zero Spin!)
        self.play_for_beat(
            8,
            FadeOut(vel_single), FadeIn(vel_double),
            Transform(mode_lbl_s, mode_lbl_d),
            Transform(c_lp_s, c_lp_d),
            Transform(c_dp_s, c_dp_d),
            Transform(c_wp_s, c_wp_d),
            total_beats=11, frac=1.00)

        # Beat 9: Highlight W^p = 0 (green) while symmetric stretching D^p stays active
        self.play_for_beat(
            9,
            Indicate(c_wp_s, color=ManimColor("#4ADE80"), scale_factor=1.0),
            Indicate(c_dp_s, color=self.accent(), scale_factor=1.0),
            total_beats=11, frac=1.00)

        # Beat 10: Smooth fade out into Scene 04 (Schmid Law & 12 FCC Systems)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(ref_circ), FadeOut(vel_double), FadeOut(mode_lbl_s),
            FadeOut(tr_badge), FadeOut(c_lp_s), FadeOut(c_dp_s), FadeOut(c_wp_s), FadeOut(eq_bot),
        )


# ---------------------------------------------------------------------------
# Scene 04: Schmid Law & 12 FCC {111}<110> Slip Systems (12 beats)
# ---------------------------------------------------------------------------

class SchmidLawSlipSystemsScene(SciVidScene):
    scene_id = "s04_schmid_law_slip_systems"
    default_duration_s = 86.0

    def construct(self):
        from manim import (
            Create, DashedLine, Dot, DOWN, FadeIn, FadeOut, Indicate, LEFT,
            ManimColor, MathTex, Rectangle, RIGHT, Transform, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Resolved shear picks the active FCC slip planes")
        headline.to_edge(UP, buff=0.34)

        curve_data = schmid_angle_curve(n_pts=91)
        systems = fcc_slip_systems()
        s_soft = schmid_factor_uniaxial([1.0, 2.0, 3.0], systems)
        s_stiff = schmid_factor_uniaxial([1.0, 1.0, 1.0], systems)

        # Left 4-spine framed Schmid curve m(phi) = cos(phi) sin(phi)
        ax_l, box_l, fr_l = _make_plot_axes(
            self, center=(-3.35, 0.35, 0.0), x_len=5.20, y_len=3.60,
            x_range=(0.0, 90.0, 30.0), y_range=(0.0, 0.62, 0.25),
            x_ticks=(0, 45, 90), y_ticks=(0, 0.25, 0.5),
        )
        xl_lab = MathTex(r"\phi\;[\mathrm{deg}]", font_size=26, color=self.ink()).next_to(fr_l, DOWN, buff=0.10).set_x(box_l.get_center()[0])
        yl_lab = MathTex(r"m = \cos\phi\cos\lambda", font_size=26, color=self.ink()).next_to(box_l, UP, buff=0.10)

        m_pts = [ax_l.c2p(float(p), float(np.clip(m, 0.0, 0.60))) for p, m in zip(curve_data["phi_deg"], curve_data["m"])]
        m_curve = VMobject(color=self.accent(), stroke_width=4.0)
        m_curve.set_points_as_corners(m_pts)

        peak_pt = ax_l.c2p(45.0, 0.50)
        peak_v = DashedLine(ax_l.c2p(45.0, 0.0), peak_pt, color=self.highlight(), stroke_width=2.0)
        peak_h = DashedLine(ax_l.c2p(0.0, 0.50), peak_pt, color=self.highlight(), stroke_width=2.0)
        peak_dot = Dot(peak_pt, radius=0.095, color=self.highlight())
        peak_lbl = MathTex(r"45^\circ:\; m_{\max} = 0.50", font_size=22, color=self.highlight()).move_to(ax_l.c2p(68.0, 0.558))

        # Right bar panel: Top 6 of 12 FCC slip systems for [123] vs [111]
        panel_r = Rectangle(
            width=6.05, height=3.85, stroke_color=self.ink(), stroke_width=2.0,
            fill_color=ManimColor("#141B27"), fill_opacity=0.92,
        ).move_to([3.25, 0.35, 0.0])
        hdr_soft = self.make_text("Top 6 of 12 FCC Systems: Soft [123]", color=ManimColor("#4ADE80")).scale(0.56).next_to(panel_r, UP, buff=0.10)
        hdr_stiff = self.make_text("Top 6 of 12 FCC Systems: Stiff [111]", color=self.accent_alt()).scale(0.56).next_to(panel_r, UP, buff=0.10)

        def build_bar_group(ranked_list, accent_col):
            grp = VGroup()
            top6 = ranked_list[:6]
            y_top = 1.72
            dy = 0.56
            bar_x0 = 2.35
            bar_max_w = 2.60
            for idx, item in enumerate(top6):
                ry = y_top - idx * dy
                lbl = MathTex(item["tex_label"], font_size=22, color=self.ink()).move_to([1.25, ry, 0.0])
                w_bar = max(0.08, (float(item["m"]) / 0.50) * bar_max_w)
                col = accent_col if (idx == 0 or abs(item["m"] - top6[0]["m"]) < 1e-4) else self.accent()
                bar = Rectangle(
                    width=w_bar, height=0.28, stroke_width=0.0,
                    fill_color=col, fill_opacity=0.88,
                ).move_to([bar_x0 + 0.5 * w_bar, ry, 0.0])
                val = MathTex(rf"{item['m']:.3f}", font_size=22, color=col).move_to([5.50, ry, 0.0])
                grp.add(VGroup(lbl, bar, val))
            return grp

        bars_soft = build_bar_group(s_soft["ranked"], ManimColor("#4ADE80"))
        bars_stiff = build_bar_group(s_stiff["ranked"], self.accent_alt())

        eq_bot = VGroup(
            MathTex(r"\tau^\alpha", font_size=34, color=self.accent()),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex(r"\mathbf{M} : (\mathbf{s}^\alpha \otimes \mathbf{m}^\alpha), \qquad \tau^\alpha_{\mathrm{uni}} = \sigma \cos\phi \cos\lambda",
                    font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.26)

        # Beat 0 & 1: Headline + Mandel stress Schmid equation
        self.play_for_beat(0, FadeIn(headline), total_beats=12, frac=1.00)
        self.play_for_beat(1, Write(eq_bot), total_beats=12, frac=1.00)

        # Beat 2 & 3: Highlight contraction & uniaxial simplification
        self.play_for_beat(2, Indicate(eq_bot[0], color=self.accent()), total_beats=12, frac=1.00)
        self.play_for_beat(3, Indicate(eq_bot[2], color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 4 & 5: Left 4-spine plot + Schmid curve m(phi) vanishing at 0 and 90 deg
        self.play_for_beat(4, FadeIn(fr_l), FadeIn(xl_lab), FadeIn(yl_lab), Create(m_curve), total_beats=12, frac=1.00)
        self.play_for_beat(5, Indicate(m_curve, color=self.highlight(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 6: Peak m = 0.50 at 45 deg
        self.play_for_beat(6, Create(peak_v), Create(peak_h), FadeIn(peak_dot), Write(peak_lbl), total_beats=12, frac=1.00)

        # Beat 7 & 8: Reveal right FCC 12-system panel
        self.play_for_beat(7, FadeIn(panel_r), FadeIn(hdr_soft), total_beats=12, frac=1.00)
        self.play_for_beat(8, FadeIn(bars_soft), total_beats=12, frac=1.00)

        # Beat 9: Highlight single leading system on soft [123] (0.467)
        self.play_for_beat(9, Indicate(bars_soft[0], color=self.highlight(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 10: Transform to stiff [111] showing 6 tied systems at 0.272!
        self.play_for_beat(10, Transform(hdr_soft, hdr_stiff), Transform(bars_soft, bars_stiff), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Scene 05 (Viscoplastic Rate Laws)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_l), FadeOut(xl_lab), FadeOut(yl_lab),
            FadeOut(m_curve), FadeOut(peak_v), FadeOut(peak_h), FadeOut(peak_dot), FadeOut(peak_lbl),
            FadeOut(panel_r), FadeOut(hdr_soft), FadeOut(bars_soft), FadeOut(eq_bot),
        )


# ---------------------------------------------------------------------------
# Scene 05: Rate-Independent Yield Vertices vs. Viscoplastic Power Law (11 beats)
# ---------------------------------------------------------------------------

class ViscoplasticRateLawsScene(SciVidScene):
    scene_id = "s05_viscoplastic_rate_laws"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Arrow, Create, DashedLine, DashedVMobject, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, Line, ManimColor, MathTex, RIGHT, Sector, Transform, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Smooth power laws solve sharp yield vertex ambiguity")
        headline.to_edge(UP, buff=0.34)

        # Left 4-spine 2D yield surface (tau1/g, tau2/g)
        ax_l, box_l, fr_l = _make_plot_axes(
            self, center=(-3.30, 0.42, 0.0), x_len=3.95, y_len=3.95,
            x_range=(-1.42, 1.42, 0.71), y_range=(-1.42, 1.42, 0.71),
            x_ticks=(-1, 0, 1), y_ticks=(-1, 0, 1),
        )
        xl_lab = MathTex(r"\tau_1 / g", font_size=26, color=self.ink()).next_to(fr_l, DOWN, buff=0.10).set_x(box_l.get_center()[0])
        yl_lab = MathTex(r"\tau_2 / g", font_size=26, color=self.ink()).next_to(fr_l, LEFT, buff=0.12).set_y(box_l.get_center()[1])

        # Rate-independent sharp square |tau1/g|<=1, |tau2/g|<=1
        sq_pts = [ax_l.c2p(1, 1), ax_l.c2p(-1, 1), ax_l.c2p(-1, -1), ax_l.c2p(1, -1), ax_l.c2p(1, 1)]
        sq_curve = DashedVMobject(VMobject(color=self.accent(), stroke_width=3.2).set_points_as_corners(sq_pts), num_dashes=32)

        # Ambiguity fan wedge at corner (1, 1)
        corner_pt = ax_l.c2p(1.0, 1.0)
        fan = Sector(
            radius=0.55, start_angle=0.0, angle=0.5 * math.pi,
            fill_color=self.highlight(), fill_opacity=0.38, stroke_color=self.highlight(), stroke_width=2.0,
        ).move_arc_center_to(corner_pt)
        corner_dot = Dot(corner_pt, radius=0.08, color=self.highlight())

        # Smooth viscoplastic equipotentials (m = 0.14 -> m = 0.04)
        c14 = viscoplastic_yield_contour(m=0.14, n_pts=180)
        c04 = viscoplastic_yield_contour(m=0.04, n_pts=180)
        v14 = VMobject(color=ManimColor("#4ADE80"), stroke_width=3.8).set_points_as_corners(
            [ax_l.c2p(float(x), float(y)) for x, y in zip(c14["t1"], c14["t2"])])
        v04 = VMobject(color=ManimColor("#4ADE80"), stroke_width=3.8).set_points_as_corners(
            [ax_l.c2p(float(x), float(y)) for x, y in zip(c04["t1"], c04["t2"])])

        # Compact non-overlapping legend centered cleanly inside open interior of [-1, 1]^2
        leg_l_ri = VGroup(
            DashedLine([0.0, 0.0, 0.0], [0.42, 0.0, 0.0], color=self.accent(), stroke_width=3.6, dash_length=0.09),
            MathTex(r"\text{Rate-indep.}", font_size=21, color=self.accent()),
        ).arrange(RIGHT, buff=0.14)
        leg_l_vp = VGroup(
            Line([0.0, 0.0, 0.0], [0.42, 0.0, 0.0], color=ManimColor("#4ADE80"), stroke_width=4.0),
            MathTex(r"\text{Viscoplastic}", font_size=21, color=ManimColor("#4ADE80")),
        ).arrange(RIGHT, buff=0.14)
        leg_l = VGroup(leg_l_ri, leg_l_vp).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to(ax_l.c2p(0.0, 0.0))

        # Unique smooth normal arrow at exact 45 deg point on smooth contour
        r45 = 2.0 ** (-1.0 / (1.0 + 1.0 / 0.04))
        p45 = ax_l.c2p(r45, r45)
        norm_arr = Arrow(p45, p45 + np.array([0.46, 0.46, 0.0]), buff=0.0, color=self.accent_alt(), stroke_width=4.2)

        # Right 4-spine power-law flow curves |gamma_dot / gamma_dot_0| vs |tau/g|
        ax_r, box_r, fr_r = _make_plot_axes(
            self, center=(3.10, 0.42, 0.0), x_len=5.35, y_len=3.75,
            x_range=(0.0, 1.25, 0.25), y_range=(0.0, 3.0, 1.0),
            x_ticks=(0, 0.5, 1), y_ticks=(0, 1, 2),
        )
        xr_lab = MathTex(r"|\tau^\alpha / g^\alpha|", font_size=26, color=self.ink()).next_to(fr_r, DOWN, buff=0.10).set_x(box_r.get_center()[0])
        yr_lab = MathTex(r"|\dot{\gamma}^\alpha / \dot{\gamma}_0|", font_size=26, color=self.ink()).next_to(box_r, UP, buff=0.10)

        step_line = DashedLine(ax_r.c2p(1.0, 0.0), ax_r.c2p(1.0, 3.0), color=self.accent(), stroke_width=2.6)
        ratios = np.linspace(0.0, 1.22, 160)

        def flow_curve(m_val, col, sw=3.6):
            ys = np.clip(viscoplastic_power_law(ratios, m=m_val, gamma_dot_0=1.0), 0.0, 2.96)
            pts = [ax_r.c2p(float(r), float(y)) for r, y in zip(ratios, ys) if y <= 2.95]
            return VMobject(color=col, stroke_width=sw).set_points_as_corners(pts)

        cf_20 = flow_curve(0.20, self.highlight(), 3.2)
        cf_08 = flow_curve(0.08, ManimColor("#4ADE80"), 3.6)
        cf_03 = flow_curve(0.03, self.accent_alt(), 4.0)

        leg_r = VGroup(
            _math_legend_entry(self, r"m = 0.20", self.highlight(), font_size=22),
            _math_legend_entry(self, r"m = 0.08", ManimColor("#4ADE80"), font_size=22),
            _math_legend_entry(self, r"m = 0.03", self.accent_alt(), font_size=22),
            _math_legend_entry(self, r"m \to 0\;\text{(step)}", self.accent(), font_size=22),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to(ax_r.c2p(0.44, 2.05))

        eq_ri = MathTex(
            r"|\tau^\alpha| \le g^\alpha, \qquad (|\tau^\alpha| - g^\alpha)\,\dot{\gamma}^\alpha = 0",
            font_size=32, color=self.accent(),
        ).to_edge(DOWN, buff=0.28)
        eq_vp = VGroup(
            MathTex(r"\dot{\gamma}^\alpha", font_size=34, color=self.accent()),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex(r"\dot{\gamma}_0 \left|\frac{\tau^\alpha}{g^\alpha}\right|^{1/m} \operatorname{sgn}(\tau^\alpha)", font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.24)

        # Beat 0 & 1: Headline + rate-independent complementarity & sharp square yield surface
        self.play_for_beat(0, FadeIn(headline), Write(eq_ri), total_beats=11, frac=1.00)
        self.play_for_beat(1, FadeIn(fr_l), FadeIn(xl_lab), FadeIn(yl_lab), Create(sq_curve), FadeIn(leg_l[0]), total_beats=11, frac=1.00)

        # Beat 2 & 3: Flat faces vs gold vertex ambiguity wedge at (1, 1)
        self.play_for_beat(2, Indicate(sq_curve, color=self.accent(), scale_factor=1.0), total_beats=11, frac=1.00)
        self.play_for_beat(3, FadeIn(fan), FadeIn(corner_dot), total_beats=11, frac=1.00)

        # Beat 4: Highlight corner tie ambiguity & introduce right power-law axes with sharp step threshold
        self.play_for_beat(
            4, Indicate(fan, color=self.highlight()),
            FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), Create(step_line), FadeIn(leg_r[3]),
            total_beats=11, frac=1.00)

        # Beat 5: Swap bottom equation -> smooth viscoplastic power law + draw m = 0.20 flow curve
        self.play_for_beat(5, FadeOut(eq_ri), total_beats=11, frac=0.35)
        self.play_for_beat(5, Write(eq_vp), Create(cf_20), FadeIn(leg_r[0]), total_beats=11, frac=1.00)

        # Beat 6 & 7: Smooth green equipotential contour & steeper m = 0.08 -> m = 0.03 curves (complete before hero!)
        self.play_for_beat(6, Create(v14), FadeIn(leg_l[1]), Create(cf_08), FadeIn(leg_r[1]), total_beats=11, frac=1.00)
        self.play_for_beat(7, Transform(v14, v04), Create(cf_03), FadeIn(leg_r[2]), total_beats=11, frac=1.00)

        # Beat 8: Unique flow normal vector on smooth contour
        self.play_for_beat(8, FadeOut(fan), Create(norm_arr), total_beats=11, frac=1.00)

        # Beat 9: Highlight steep power-law rise for small m mimicking the sharp limit smoothly
        self.play_for_beat(
            9,
            Indicate(cf_03, color=self.highlight(), scale_factor=1.0),
            Indicate(cf_08, color=ManimColor("#4ADE80"), scale_factor=1.0),
            total_beats=11, frac=1.00)

        # Beat 10: Smooth fade out into Part II (Phenomenological Hardening)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_l), FadeOut(xl_lab), FadeOut(yl_lab),
            FadeOut(sq_curve), FadeOut(corner_dot), FadeOut(v14), FadeOut(norm_arr), FadeOut(leg_l),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab), FadeOut(step_line),
            FadeOut(cf_20), FadeOut(cf_08), FadeOut(cf_03), FadeOut(leg_r), FadeOut(eq_vp),
        )
