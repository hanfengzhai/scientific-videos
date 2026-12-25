"""Part I Manim scenes (s01 through s05): 3D Loaded Elastic Beam, Displacement Field,
Normal & Shear Strain, Strain vs. Rigid Rotation, and Saint-Venant Strain Compatibility."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from el_solvers import (
    _heat_hex,
    _make_cube_wireframe,
    _make_plot_axes,
    _vec_arrow3d,
    cantilever_3d_beam_mesh,
    compatibility_patch_check,
    decompose_displacement_gradient,
    displacement_field_grid,
    euler_bernoulli_beam,
    unit_square_strain,
)


# ---------------------------------------------------------------------------
# Scene 01: Why Structures Hold Load — 3D Deforming Elastic Beam in 1:1:1 Cube (12 beats)
# ---------------------------------------------------------------------------

class WhyStructuresHold3DScene(SciVid3DScene):
    scene_id = "s01_why_structures_hold_3d"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            DEGREES, DOWN, FadeIn, FadeOut, Indicate, LEFT, ManimColor,
            MathTex, OUT, Polygon, Rectangle, Rotate, Transform, UP, VGroup,
        )

        self.set_camera_orientation(phi=64 * DEGREES, theta=-90 * DEGREES)

        headline = self.make_text("Safe structures keep stress and deflection below limits")
        headline.to_edge(UP, buff=0.34)

        rot0 = self.camera.generate_rotation_matrix()
        center_v = rot0.T @ np.array([-2.05, -0.08, 0.0])
        cx, cy, cz = float(center_v[0]), float(center_v[1]), float(center_v[2])
        side = 3.10
        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.35)

        beam = cantilever_3d_beam_mesh(length=2.10, width=0.58, height=0.50, tip_defl=0.46, nu=0.30, nx=10, nz=4)
        xs = beam["xs"]
        zs = beam["zs"]
        hw = beam["half_w"]
        hh = beam["half_h"]
        def_pt = beam["deform_pt"]
        s_norm = beam["stress_norm"]

        def build_beam_3d(load_frac=1.0, show_stress=True):
            grp = VGroup()
            # Front (-y) and back (+y) side faces showing von Mises stress magnitude (warm coral top & bottom root, cool blue neutral middle)
            for y_face in (-hw, hw):
                for ix in range(len(xs) - 1):
                    for iz in range(len(zs) - 1):
                        xm = 0.5 * (xs[ix] + xs[ix + 1])
                        zm = 0.5 * (zs[iz] + zs[iz + 1])
                        col = ManimColor(_heat_hex(abs(s_norm(xm, zm)))) if show_stress else ManimColor("#4A98B8")
                        p00 = center_v + def_pt(xs[ix], y_face, zs[iz], scale=load_frac)
                        p10 = center_v + def_pt(xs[ix + 1], y_face, zs[iz], scale=load_frac)
                        p11 = center_v + def_pt(xs[ix + 1], y_face, zs[iz + 1], scale=load_frac)
                        p01 = center_v + def_pt(xs[ix], y_face, zs[iz + 1], scale=load_frac)
                        poly = Polygon(
                            p00, p10, p11, p01,
                            fill_color=col, fill_opacity=0.88,
                            stroke_color=ManimColor("#101722"), stroke_width=0.65, stroke_opacity=0.60,
                        )
                        poly.set_shade_in_3d(False)
                        grp.add(poly)
            # Top (+z) and bottom (-z) faces both glowing warm coral at the high-stress clamped root
            for z_face in (-hh, hh):
                for ix in range(len(xs) - 1):
                    xm = 0.5 * (xs[ix] + xs[ix + 1])
                    col = ManimColor(_heat_hex(abs(s_norm(xm, z_face)))) if show_stress else ManimColor("#58C4DD")
                    p00 = center_v + def_pt(xs[ix], -hw, z_face, scale=load_frac)
                    p10 = center_v + def_pt(xs[ix + 1], -hw, z_face, scale=load_frac)
                    p11 = center_v + def_pt(xs[ix + 1], hw, z_face, scale=load_frac)
                    p01 = center_v + def_pt(xs[ix], hw, z_face, scale=load_frac)
                    poly = Polygon(
                        p00, p10, p11, p01,
                        fill_color=col, fill_opacity=0.92,
                        stroke_color=ManimColor("#101722"), stroke_width=0.65, stroke_opacity=0.60,
                    )
                    poly.set_shade_in_3d(False)
                    grp.add(poly)
            # Free right tip cap
            x_end = xs[-1]
            cap = Polygon(
                center_v + def_pt(x_end, -hw, -hh, scale=load_frac),
                center_v + def_pt(x_end, hw, -hh, scale=load_frac),
                center_v + def_pt(x_end, hw, hh, scale=load_frac),
                center_v + def_pt(x_end, -hw, hh, scale=load_frac),
                fill_color=ManimColor("#3A5270"), fill_opacity=0.90,
                stroke_color=self.ink(), stroke_width=0.9,
            )
            cap.set_shade_in_3d(False)
            grp.add(cap)
            return grp

        # Clamped left anchor plate at x = 0 inside cube
        x_wall = cx - 0.5 * beam["length"] - 0.03
        wall = Polygon(
            np.array([x_wall, cy - hw * 1.65, cz - hh * 1.95]),
            np.array([x_wall, cy + hw * 1.65, cz - hh * 1.95]),
            np.array([x_wall, cy + hw * 1.65, cz + hh * 1.95]),
            np.array([x_wall, cy - hw * 1.65, cz + hh * 1.95]),
            fill_color=ManimColor("#2A3950"), fill_opacity=0.72,
            stroke_color=ManimColor("#9BB2D0"), stroke_width=1.4,
        )
        wall.set_shade_in_3d(False)

        beam_flat = build_beam_3d(load_frac=0.0, show_stress=False)
        beam_bent = build_beam_3d(load_frac=1.0, show_stress=True)

        # Pure-vector 3D downward load arrow P on bent free tip + deflection arrow w_max
        tip_top = center_v + def_pt(xs[-1], 0.0, hh, scale=1.0)
        load_arr = _vec_arrow3d(
            tip_top + np.array([0.0, 0.0, 0.72]), tip_top + np.array([0.0, 0.0, 0.05]),
            color=self.accent_alt(), stroke_width=4.8, tip_len=0.18, tip_r=0.07,
        )
        tip_ref = center_v + def_pt(xs[-1], 0.0, -hh, scale=0.0)
        tip_def = center_v + def_pt(xs[-1], 0.0, -hh, scale=1.0)
        defl_arr = _vec_arrow3d(
            tip_ref + np.array([0.16, 0.0, 0.0]), tip_def + np.array([0.16, 0.0, 0.0]),
            color=self.highlight(), stroke_width=4.0, tip_len=0.14, tip_r=0.055,
        )

        # Real beam safety numbers from Euler-Bernoulli solver
        eb = euler_bernoulli_beam(mode="cantilever", P=55e3, L=2.2, b=0.09, h=0.20, E=200e9)
        sigma_y = 250.0
        fs_val = sigma_y / max(eb["max_stress_mpa"], 1e-6)

        # Right fixed-in-frame HUD (strict separation: stroke_hud vs fill_hud vs text_hud)
        eq_safe = MathTex(
            r"\sigma_{\mathrm{vM}}(\mathbf{x}) \le \frac{\sigma_Y}{\mathrm{FS}}, \qquad |w_{\max}| \le w_{\mathrm{allow}}",
            font_size=34, color=self.ink(),
        ).to_edge(DOWN, buff=0.28)

        lbl_load = MathTex(r"\downarrow\,P = 55\;\mathrm{kN}", font_size=28, color=self.accent_alt()).move_to([3.55, 2.38, 0.0])
        lbl_wmax = MathTex(
            rf"\downarrow\,w_{{\max}} = {eb['max_defl_mm']:.1f}\;\mathrm{{mm}}",
            font_size=28, color=self.highlight(),
        ).move_to([3.55, 1.82, 0.0])
        lbl_vm = MathTex(
            rf"\max\,\sigma_{{\mathrm{{vM}}}} = {eb['max_stress_mpa']:.0f}\;\mathrm{{MPa}}",
            font_size=28, color=ManimColor("#FB923C"),
        ).move_to([3.55, 1.24, 0.0])
        lbl_fs = MathTex(
            rf"\mathrm{{FS}} = \frac{{\sigma_Y}}{{\max\,\sigma_{{\mathrm{{vM}}}}}} = {fs_val:.2f}\times",
            font_size=28, color=ManimColor("#4ADE80"),
        ).move_to([3.55, 0.50, 0.0])

        # Safety utilization gauge bar (separate stroked outline + pure fill bar aligned cleanly inside!)
        bar_w = 4.20
        bar_h = 0.34
        bar_c = np.array([3.55, -0.56, 0.0])
        bar_frame = Rectangle(width=bar_w, height=bar_h, stroke_color=self.ink(), stroke_width=1.8, fill_opacity=0.0).move_to(bar_c)
        util_frac = min(0.95, eb["max_stress_mpa"] / sigma_y)
        bar_fill = Rectangle(
            width=max(0.05, bar_w * util_frac - 0.06), height=bar_h - 0.06,
            fill_color=self.highlight(), fill_opacity=0.86, stroke_width=0.0,
        ).move_to(bar_c).align_to(bar_frame, LEFT).shift([0.03, 0.0, 0.0])
        bar_cap = self.make_text("Stress vs. Yield Limit", color=self.ink()).scale(0.60).next_to(bar_frame, UP, buff=0.14)

        pillars = VGroup(
            self.make_text("1. Kinematics & Strain", color=self.accent()).scale(0.62),
            self.make_text("2. Stress & Balance", color=self.highlight()).scale(0.62),
            self.make_text("3. Laws & Solutions", color=ManimColor("#4ADE80")).scale(0.62),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([3.55, -1.68, 0.0])

        stroke_hud = [bar_frame]
        fill_hud = [bar_fill]
        text_hud = [headline, eq_safe, lbl_load, lbl_wmax, lbl_vm, lbl_fs, bar_cap, *pillars]
        self.add_fixed_in_frame_mobjects(*stroke_hud, *fill_hud, *text_hud)
        for m in stroke_hud:
            m.set_fill(opacity=0.0)
            m.set_stroke(opacity=0.0)
        for m in fill_hud:
            m.set_stroke(opacity=0.0)
            m.set_fill(opacity=0.0)
        for m in text_hud:
            m.set_opacity(0.0)

        # Initial 3/4 yaw so clamped root stays on LEFT-BACK and downward bend reads cleanly at both opening and hero!
        spin_objs = [cube, wall, beam_flat, beam_bent, load_arr, defl_arr]
        yaw0 = -38.0 * DEGREES
        for mobj in spin_objs:
            mobj.rotate(yaw0, axis=OUT, about_point=center_v)

        # Smooth continuous 3D orbit around cube's own vertical axis (peak ~0.037 rad/s, never end-on, never frozen!)
        spin_active = [True]
        spin_t = [0.0]
        cur_rel_yaw = [0.0]
        amp_yaw = 24.0 * DEGREES
        omega_sway = 0.088

        def _spin_3d(dt):
            if spin_active[0] and dt > 0.0:
                spin_t[0] += dt
                target_yaw = amp_yaw * math.sin(omega_sway * spin_t[0])
                d_ang = target_yaw - cur_rel_yaw[0]
                cur_rel_yaw[0] = target_yaw
                for mobj in spin_objs:
                    mobj.rotate(d_ang, axis=OUT, about_point=center_v)

        self.add_updater(_spin_3d)
        self._ambient_active = True

        # Beat 0: Headline + 1:1:1 cube + anchor wall + undeformed 3D beam
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(cube), FadeIn(wall), FadeIn(beam_flat), total_beats=12, frac=1.00)

        # Beat 1: Apply tip load P -> smoothly bend & glow 3D elastic beam, then resume orbit immediately!
        spin_active[0] = False
        self.play_for_beat(1, Transform(beam_flat, beam_bent), FadeIn(load_arr), lbl_load.animate.set_opacity(1.0), total_beats=12, frac=0.28, max_anim_s=None)
        spin_objs.remove(beam_bent)
        spin_active[0] = True
        self.play_for_beat(1, total_beats=12, frac=1.00)

        # Beat 2: Continuous 3D orbit showing glowing coral top/bottom root & blue neutral core
        self.play_for_beat(2, total_beats=12, frac=1.00)

        # Beat 3 & 4: Show safe design equation, then yellow deflection arrow w_max + HUD readout
        self.play_for_beat(3, eq_safe.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(4, FadeIn(defl_arr), lbl_wmax.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 5 & 6: Show peak von Mises stress readout and yield bar
        self.play_for_beat(5, lbl_vm.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(6, bar_frame.animate.set_stroke(opacity=1.0), bar_fill.animate.set_fill(opacity=0.86), bar_cap.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 7: Show factor of safety FS
        self.play_for_beat(7, lbl_fs.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 8 & 9: Continuous 3D orbit + highlight FS
        self.play_for_beat(8, total_beats=12, frac=1.00)
        self.play_for_beat(9, Indicate(lbl_fs, color=ManimColor("#4ADE80")), total_beats=12, frac=1.00)

        # Beat 10: Reveal the 3 pillars of basic elasticity
        self.play_for_beat(10, *[p.animate.set_opacity(1.0) for p in pillars], total_beats=12, frac=1.00)

        # Beat 11: Keep 3D orbit active continuously all the way through fade_out_at_end (no frozen tail!)
        self.fade_out_at_end(
            FadeOut(cube), FadeOut(wall), FadeOut(beam_flat), FadeOut(load_arr), FadeOut(defl_arr),
            *[m.animate.set_stroke(opacity=0.0) for m in stroke_hud],
            *[m.animate.set_fill(opacity=0.0) for m in fill_hud],
            *[m.animate.set_opacity(0.0) for m in text_hud],
        )
        spin_active[0] = False
        self.remove_updater(_spin_3d)
        self._ambient_active = False


# ---------------------------------------------------------------------------
# Scene 02: Displacement Field x(X) = X + u(X) (11 beats)
# ---------------------------------------------------------------------------

class DisplacementFieldScene(SciVidScene):
    scene_id = "s02_displacement_field"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Arrow, Create, DashedLine, Dot, DOWN, FadeIn, FadeOut, Indicate,
            LEFT, ManimColor, MathTex, RIGHT, Transform, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Displacement maps every reference point to deformed space")
        headline.to_edge(UP, buff=0.34)

        ax, _, fr = _make_plot_axes(
            self, center=(-2.15, 0.20, 0.0), x_len=6.4, y_len=4.1,
            x_range=(-1.60, 1.60, 0.80), y_range=(-1.10, 1.10, 0.55),
            include_ticks=False,
        )
        x_lab = MathTex("X_1", font_size=26, color=self.ink()).next_to(fr, DOWN, buff=0.10)
        y_lab = MathTex("X_2", font_size=26, color=self.ink()).next_to(fr, LEFT, buff=0.12)

        g_st = displacement_field_grid("stretch", amp=0.80, nx=6, ny=4)
        g_sh = displacement_field_grid("shear", amp=0.85, nx=6, ny=4)
        X, Y = g_st["X"], g_st["Y"]

        def build_grid_lines(x_mat, y_mat, col, sw=2.4, dashed=False):
            grp = VGroup()
            ny_p, nx_p = x_mat.shape
            for j in range(ny_p):
                pts = [ax.c2p(float(x_mat[j, i]), float(y_mat[j, i])) for i in range(nx_p)]
                if dashed:
                    for i in range(nx_p - 1):
                        grp.add(DashedLine(pts[i], pts[i + 1], color=col, stroke_width=sw, dash_length=0.09))
                else:
                    grp.add(VMobject(color=col, stroke_width=sw).set_points_as_corners(pts))
            for i in range(nx_p):
                pts = [ax.c2p(float(x_mat[j, i]), float(y_mat[j, i])) for j in range(ny_p)]
                if dashed:
                    for j in range(ny_p - 1):
                        grp.add(DashedLine(pts[j], pts[j + 1], color=col, stroke_width=sw, dash_length=0.09))
                else:
                    grp.add(VMobject(color=col, stroke_width=sw).set_points_as_corners(pts))
            return grp

        ref_grid = build_grid_lines(X, Y, ManimColor("#6E82A0"), sw=1.4, dashed=True)
        rigid_grid = build_grid_lines(X + 0.30, Y + 0.14, self.accent(), sw=2.6, dashed=False)
        stretch_grid = build_grid_lines(g_st["x"], g_st["y"], self.accent(), sw=2.6, dashed=False)
        shear_grid = build_grid_lines(g_sh["x"], g_sh["y"], ManimColor("#4ADE80"), sw=2.6, dashed=False)

        # Sample displacement arrows u(X) on stretch grid
        u_arrows = VGroup()
        for j in (0, 2, 4):
            for i in (0, 2, 4, 6):
                p0 = ax.c2p(float(X[j, i]), float(Y[j, i]))
                p1 = ax.c2p(float(g_st["x"][j, i]), float(g_st["y"][j, i]))
                if float(np.linalg.norm(p1 - p0)) > 0.12:
                    u_arrows.add(Arrow(p0, p1, buff=0.0, color=self.accent_alt(), stroke_width=2.6, max_tip_length_to_length_ratio=0.35))

        # Highlighted tracked material point (i=5, j=4) on stretch & shear grids
        pi, pj = 5, 4
        p_ref = ax.c2p(float(X[pj, pi]), float(Y[pj, pi]))
        p_def = ax.c2p(float(g_st["x"][pj, pi]), float(g_st["y"][pj, pi]))
        dot_X = Dot(p_ref, radius=0.09, color=self.accent())
        dot_x = Dot(p_def, radius=0.09, color=self.accent_alt())
        arr_u = Arrow(p_ref, p_def, buff=0.08, color=self.accent_alt(), stroke_width=4.4, max_tip_length_to_length_ratio=0.32)
        lbl_X = MathTex(r"\mathbf{X}", font_size=26, color=self.accent()).next_to(dot_X, LEFT, buff=0.10).shift(UP * 0.22)
        lbl_x = MathTex(r"\mathbf{x}", font_size=26, color=self.accent_alt()).next_to(dot_x, RIGHT, buff=0.10).shift(UP * 0.22)
        lbl_u = MathTex(r"\mathbf{u}(\mathbf{X})", font_size=24, color=self.accent_alt()).next_to(arr_u, UP, buff=0.16)

        # Sheared position of tracked point X -> x and displacement arrow u for hero completeness
        p_def_sh = ax.c2p(float(g_sh["x"][pj, pi]), float(g_sh["y"][pj, pi]))
        dot_x_sh = Dot(p_def_sh, radius=0.09, color=self.accent_alt())
        arr_u_sh = Arrow(p_ref, p_def_sh, buff=0.08, color=self.accent_alt(), stroke_width=4.6, max_tip_length_to_length_ratio=0.35)
        lbl_x_sh = MathTex(r"\mathbf{x}", font_size=26, color=self.accent_alt()).next_to(dot_x_sh, RIGHT, buff=0.10).shift(UP * 0.22)
        lbl_u_sh = MathTex(r"\mathbf{u}", font_size=24, color=self.accent_alt()).next_to(arr_u_sh, UP, buff=0.16)

        # Clean tangent segment pair dX -> dx = F dX on left boundary where u(-1, 0) = 0
        p_tan0 = ax.c2p(float(X[2, 0]), float(Y[2, 0]))
        p_dX_tip = ax.c2p(float(X[4, 0]), float(Y[4, 0]))
        p_dx_tip = ax.c2p(float(g_sh["x"][4, 0]), float(g_sh["y"][4, 0]))
        arr_dX = Arrow(p_tan0, p_dX_tip, buff=0.0, color=self.accent(), stroke_width=4.2, max_tip_length_to_length_ratio=0.22)
        arr_dx = Arrow(p_tan0, p_dx_tip, buff=0.0, color=self.highlight(), stroke_width=4.2, max_tip_length_to_length_ratio=0.22)
        lbl_dX = MathTex(r"d\mathbf{X}", font_size=24, color=self.accent()).next_to(arr_dX, LEFT, buff=0.10)
        lbl_dx = MathTex(r"d\mathbf{x}", font_size=24, color=self.highlight()).next_to(p_dx_tip, UP, buff=0.14)

        # Right panel: Displacement gradient, deformation gradient & small-strain notes
        eq_grad = MathTex(r"\nabla\mathbf{u} = \frac{\partial\mathbf{u}}{\partial\mathbf{X}}", font_size=32, color=self.highlight()).move_to([3.70, 1.85, 0.0])
        eq_F = VGroup(
            MathTex(r"\mathbf{F}", font_size=34, color=self.accent()),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex(r"\mathbf{I} + \nabla\mathbf{u}", font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).move_to([3.70, 0.85, 0.0])
        eq_dx = MathTex(r"d\mathbf{x} = \mathbf{F}\,d\mathbf{X}", font_size=30, color=self.ink()).move_to([3.70, -0.05, 0.0])
        eq_small = MathTex(r"\|\nabla\mathbf{u}\| \ll 1", font_size=30, color=ManimColor("#4ADE80")).move_to([3.70, -0.95, 0.0])
        note_shift = self.make_text("Uniform shift: zero stretch", color=self.highlight()).scale(0.62).move_to([3.70, -1.35, 0.0])

        eq_main = VGroup(
            MathTex(r"\mathbf{x}(\mathbf{X})", font_size=36, color=self.accent_alt()),
            MathTex("=", font_size=36, color=self.ink()),
            MathTex(r"\mathbf{X} + \mathbf{u}(\mathbf{X})", font_size=36, color=self.accent()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.28)

        # Beat 0: Headline + framed coordinate view + dashed reference grid X
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr), FadeIn(x_lab), FadeIn(y_lab), FadeIn(ref_grid), FadeIn(dot_X), FadeIn(lbl_X), total_beats=11, frac=1.00)

        # Beat 1: Deformed stretch grid & tracked point x
        self.play_for_beat(1, Create(stretch_grid), FadeIn(dot_x), FadeIn(lbl_x), total_beats=11, frac=1.00)

        # Beat 2 & 3: Coral displacement arrow u(X) + bottom mapping equation x(X) = X + u(X)
        self.play_for_beat(2, Create(arr_u), FadeIn(lbl_u), FadeIn(u_arrows), total_beats=11, frac=1.00)
        self.play_for_beat(3, Write(eq_main), total_beats=11, frac=1.00)

        # Beat 4 & 5: Uniform rigid translation demo (zero stretch!)
        self.play_for_beat(4, FadeOut(u_arrows), FadeOut(dot_x), FadeOut(lbl_x), FadeOut(arr_u), FadeOut(lbl_u), Transform(stretch_grid, rigid_grid), total_beats=11, frac=1.00)
        self.play_for_beat(5, FadeIn(note_shift), total_beats=11, frac=1.00)

        # Beat 6: Clear uniform-shift note, switch to sheared grid, and restore tracked x & arrow u!
        self.play_for_beat(
            6,
            FadeOut(note_shift),
            Transform(stretch_grid, shear_grid),
            FadeIn(dot_x_sh), FadeIn(lbl_x_sh), Create(arr_u_sh), FadeIn(lbl_u_sh),
            total_beats=11, frac=1.00,
        )

        # Beat 7 & 8: Displacement gradient nabla u, then F = I + nabla u & tangent pair dX -> dx = F dX
        self.play_for_beat(7, Write(eq_grad), total_beats=11, frac=1.00)
        self.play_for_beat(
            8,
            Write(eq_F), Write(eq_dx),
            Create(arr_dX), FadeIn(lbl_dX), Create(arr_dx), FadeIn(lbl_dx),
            total_beats=11, frac=1.00,
        )

        # Beat 9: Small-deformation regime ||nabla u|| << 1
        self.play_for_beat(9, Write(eq_small), total_beats=11, frac=1.00)

        # Beat 10: Smooth fade out into Scene 03 (Normal & Shear Strain)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr), FadeOut(x_lab), FadeOut(y_lab),
            FadeOut(ref_grid), FadeOut(stretch_grid), FadeOut(dot_X), FadeOut(lbl_X),
            FadeOut(dot_x_sh), FadeOut(lbl_x_sh), FadeOut(arr_u_sh), FadeOut(lbl_u_sh),
            FadeOut(arr_dX), FadeOut(lbl_dX), FadeOut(arr_dx), FadeOut(lbl_dx),
            FadeOut(eq_grad), FadeOut(eq_F), FadeOut(eq_dx), FadeOut(eq_small), FadeOut(eq_main),
        )


# ---------------------------------------------------------------------------
# Scene 03: Normal & Shear Strain on a Deforming Unit Square (11 beats)
# ---------------------------------------------------------------------------

class NormalShearStrainScene(SciVidScene):
    scene_id = "s03_normal_shear_strain"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Arc, Create, DashedLine, DashedVMobject, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, ManimColor, MathTex, Polygon, RIGHT,
            Transform, UP, VGroup, Write,
        )

        headline = self.make_text("Normal strain stretches edges while shear tilts corners")
        headline.to_edge(UP, buff=0.34)

        ax, _, fr = _make_plot_axes(
            self, center=(-2.45, 0.25, 0.0), x_len=5.2, y_len=4.1,
            x_range=(-0.20, 1.55, 0.50), y_range=(-0.20, 1.35, 0.50),
            include_ticks=False,
        )
        x_lab = MathTex("x", font_size=28, color=self.ink()).next_to(fr, DOWN, buff=0.10)
        y_lab = MathTex("y", font_size=28, color=self.ink()).next_to(fr, LEFT, buff=0.12)

        st_norm = unit_square_strain(eps_xx=0.24, eps_yy=-0.10, gamma_xy=0.0)
        st_full = unit_square_strain(eps_xx=0.24, eps_yy=-0.10, gamma_xy=0.28)

        ref_pts = [ax.c2p(float(p[0]), float(p[1])) for p in st_norm["ref_corners"]]
        norm_pts = [ax.c2p(float(p[0]), float(p[1])) for p in st_norm["def_corners"]]
        full_pts = [ax.c2p(float(p[0]), float(p[1])) for p in st_full["def_corners"]]

        ref_sq = DashedVMobject(Polygon(*ref_pts, color=ManimColor("#8FA4C2"), stroke_width=2.0, fill_opacity=0.0), num_dashes=32)
        def_sq = Polygon(*norm_pts, color=self.accent(), stroke_width=3.2, fill_color=self.accent(), fill_opacity=0.22)
        full_sq = Polygon(*full_pts, color=self.accent(), stroke_width=3.2, fill_color=self.accent(), fill_opacity=0.22)

        # Diagonal line on fully sheared & stretched square
        diag_line = DashedLine(full_pts[0], full_pts[2], color=self.accent_alt(), stroke_width=3.0)

        # Corner angle arc showing right angle decrease gamma_xy
        e1 = full_pts[1] - full_pts[0]
        e2 = full_pts[3] - full_pts[0]
        a1 = math.atan2(float(e1[1]), float(e1[0]))
        a2 = math.atan2(float(e2[1]), float(e2[0]))
        corner_arc = Arc(radius=0.58, start_angle=a1, angle=(a2 - a1), arc_center=full_pts[0], color=self.highlight(), stroke_width=3.6)
        a_lbl = a1 + 0.62 * (a2 - a1)
        ang_lbl = MathTex(rf"{st_full['corner_deg']:.1f}^\circ", font_size=24, color=self.highlight()).move_to(
            full_pts[0] + np.array([1.14 * math.cos(a_lbl), 1.14 * math.sin(a_lbl), 0.0])
        )

        # Right side clean strain component equations
        eq_exx = VGroup(
            MathTex(r"\varepsilon_{xx}", font_size=34, color=self.accent()),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex(r"\frac{\partial u_x}{\partial x}", font_size=34, color=self.accent()),
        ).arrange(RIGHT, buff=0.24).move_to([3.45, 1.70, 0.0])

        eq_eyy = VGroup(
            MathTex(r"\varepsilon_{yy}", font_size=34, color=self.accent()),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex(r"\frac{\partial u_y}{\partial y}", font_size=34, color=self.accent()),
        ).arrange(RIGHT, buff=0.24).move_to([3.45, 0.65, 0.0])

        eq_gam = VGroup(
            MathTex(r"\gamma_{xy}", font_size=34, color=self.highlight()),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex(r"\frac{\partial u_x}{\partial y} + \frac{\partial u_y}{\partial x} = 2\varepsilon_{xy}", font_size=32, color=self.highlight()),
        ).arrange(RIGHT, buff=0.20).move_to([3.45, -0.45, 0.0])

        eq_vol = MathTex(r"\varepsilon_v = \varepsilon_{xx} + \varepsilon_{yy} + \varepsilon_{zz} = \frac{\Delta V}{V_0}", font_size=32, color=ManimColor("#4ADE80")).move_to([3.45, -1.45, 0.0])

        eq_bot = MathTex(
            r"\varepsilon_{ij} = \frac{1}{2}\left(\frac{\partial u_i}{\partial x_j} + \frac{\partial u_j}{\partial x_i}\right)",
            font_size=34, color=self.ink(),
        ).to_edge(DOWN, buff=0.28)

        # Beat 0: Headline + framed coordinate plane + dashed unit square
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr), FadeIn(x_lab), FadeIn(y_lab), Create(ref_sq), total_beats=11, frac=1.00)

        # Beat 1 & 2: Normal stretch eps_xx and vertical thinning eps_yy
        self.play_for_beat(1, FadeIn(def_sq), Write(eq_exx), total_beats=11, frac=1.00)
        self.play_for_beat(2, Write(eq_eyy), total_beats=11, frac=1.00)

        # Beat 3: Highlight dimensionless stretch ratios
        self.play_for_beat(3, Indicate(eq_exx, color=self.accent()), Indicate(eq_eyy, color=self.accent()), total_beats=11, frac=1.00)

        # Beat 4 & 5: Tilt edges into sheared diamond + corner arc + gamma_xy equation
        self.play_for_beat(4, Transform(def_sq, full_sq), Create(corner_arc), FadeIn(ang_lbl), total_beats=11, frac=1.00)
        self.play_for_beat(5, Write(eq_gam), total_beats=11, frac=1.00)

        # Beat 6: Highlight tensor entry eps_xy = gamma_xy / 2 + bottom tensor definition
        self.play_for_beat(6, Write(eq_bot), total_beats=11, frac=1.00)

        # Beat 7: Show stretched red diagonal d'/d0
        self.play_for_beat(7, Create(diag_line), total_beats=11, frac=1.00)

        # Beat 8: 3D volumetric strain trace eps_v
        self.play_for_beat(8, Write(eq_vol), total_beats=11, frac=1.00)

        # Beat 9: Pose rigid-rotation teaser while highlighting symmetric tensor formula
        self.play_for_beat(9, Indicate(eq_bot, color=self.highlight()), total_beats=11, frac=1.00)

        # Beat 10: Smooth fade out into Scene 04 (Strain vs. Rigid Rotation)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr), FadeOut(x_lab), FadeOut(y_lab),
            FadeOut(ref_sq), FadeOut(def_sq), FadeOut(diag_line), FadeOut(corner_arc), FadeOut(ang_lbl),
            FadeOut(eq_exx), FadeOut(eq_eyy), FadeOut(eq_gam), FadeOut(eq_vol), FadeOut(eq_bot),
        )


# ---------------------------------------------------------------------------
# Scene 04: Strain vs. Rigid Rotation Split grad(u) = eps + omega (11 beats)
# ---------------------------------------------------------------------------

class StrainVsRotationScene(SciVidScene):
    scene_id = "s04_strain_vs_rotation"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            config, DashedVMobject, DOWN, FadeIn, FadeOut, Indicate, ManimColor,
            MathTex, Polygon, RIGHT, Rotate, smooth, Square, Transform, UP, VGroup, Write,
        )

        headline = self.make_text("Displacement gradients split into symmetric strain and spin")
        headline.to_edge(UP, buff=0.34)

        H_rot = np.array([[0.0, -0.32], [0.32, 0.0]], dtype=float)
        H_sh = np.array([[0.0, 0.36], [0.0, 0.0]], dtype=float)
        d_rot = decompose_displacement_gradient(H_rot)
        d_sh = decompose_displacement_gradient(H_sh)

        def make_panel_box(cx, cy, H_mat, col, half=0.82):
            ref_c = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
            def_pts = []
            for x0, y0 in ref_c:
                dx = x0 + H_mat[0, 0] * x0 + H_mat[0, 1] * y0
                dy = y0 + H_mat[1, 0] * x0 + H_mat[1, 1] * y0
                def_pts.append(np.array([cx + dx * half, cy + dy * half, 0.0]))
            return Polygon(*def_pts, color=col, stroke_width=3.0, fill_color=col, fill_opacity=0.22)

        def make_mat_tex(H_mat, col, pos):
            return MathTex(
                rf"\begin{{bmatrix}} {H_mat[0,0]:+.2f} & {H_mat[0,1]:+.2f} \\ {H_mat[1,0]:+.2f} & {H_mat[1,1]:+.2f} \end{{bmatrix}}",
                font_size=26, color=col,
            ).move_to(pos)

        xs_p = [-4.35, 0.0, 4.35]
        cy_p = 0.65
        ref_squares = VGroup(*[
            DashedVMobject(Square(side_length=1.64, color=ManimColor("#6E82A0"), stroke_width=1.5, fill_opacity=0.0).move_to([px, cy_p, 0.0]), num_dashes=28)
            for px in xs_p
        ])
        bm_tpl = config.tex_template.copy()
        bm_tpl.add_to_preamble("\\usepackage{bm}\n")
        hdr_strain = MathTex(r"\text{Strain }", r"\bm{\varepsilon}", font_size=30, color=self.accent_alt(), tex_template=bm_tpl).move_to([xs_p[1], 2.10, 0.0])
        hdr_strain[1].set_stroke(self.accent_alt(), width=0.8)
        hdrs = VGroup(
            MathTex(r"\text{Total }\nabla\mathbf{u}", font_size=30, color=self.ink()).move_to([xs_p[0], 2.10, 0.0]),
            hdr_strain,
            MathTex(r"\text{Spin }\bm{\omega}", font_size=30, color=self.accent(), tex_template=bm_tpl).move_to([xs_p[2], 2.10, 0.0]),
        )
        eq_sgn = MathTex("=", font_size=40, color=self.ink()).move_to([-2.18, cy_p, 0.0])
        pl_sgn = MathTex("+", font_size=40, color=self.ink()).move_to([2.18, cy_p, 0.0])

        # Pure rotation shapes & matrices
        box_rot_H = make_panel_box(xs_p[0], cy_p, d_rot["H"], self.ink())
        box_rot_e = make_panel_box(xs_p[1], cy_p, d_rot["eps"], self.accent_alt())
        box_rot_w = make_panel_box(xs_p[2], cy_p, d_rot["omega"], self.accent())

        mat_rot = VGroup(
            make_mat_tex(d_rot["H"], self.ink(), [xs_p[0], -1.05, 0.0]),
            make_mat_tex(d_rot["eps"], self.accent_alt(), [xs_p[1], -1.05, 0.0]),
            make_mat_tex(d_rot["omega"], self.accent(), [xs_p[2], -1.05, 0.0]),
        )

        # Simple shear shapes & matrices
        box_sh_H = make_panel_box(xs_p[0], cy_p, d_sh["H"], self.ink())
        box_sh_e = make_panel_box(xs_p[1], cy_p, d_sh["eps"], self.accent_alt())
        box_sh_w = make_panel_box(xs_p[2], cy_p, d_sh["omega"], self.accent())

        mat_sh = VGroup(
            make_mat_tex(d_sh["H"], self.ink(), [xs_p[0], -1.05, 0.0]),
            make_mat_tex(d_sh["eps"], self.accent_alt(), [xs_p[1], -1.05, 0.0]),
            make_mat_tex(d_sh["omega"], self.accent(), [xs_p[2], -1.05, 0.0]),
        )

        tag_rot = self.make_text("Pure Rotation: Zero Strain", color=ManimColor("#4ADE80")).scale(0.68).move_to([0.0, -1.92, 0.0])
        tag_sh = self.make_text("Simple Shear = Half Strain + Half Spin", color=self.highlight()).scale(0.68).move_to([0.0, -1.92, 0.0])

        eq_split = VGroup(
            MathTex(r"\nabla\mathbf{u}", font_size=32, color=self.ink()),
            MathTex("=", font_size=32, color=self.ink()),
            MathTex(r"\tfrac{1}{2}(\nabla\mathbf{u}+\nabla\mathbf{u}^T)", font_size=32, color=self.accent_alt()),
            MathTex("+", font_size=32, color=self.ink()),
            MathTex(r"\tfrac{1}{2}(\nabla\mathbf{u}-\nabla\mathbf{u}^T)", font_size=32, color=self.accent()),
        ).arrange(RIGHT, buff=0.18).to_edge(DOWN, buff=0.26)

        # Beat 0 & 1: Headline + symmetric strain + skew spin decomposition equation
        self.play_for_beat(0, FadeIn(headline), Write(eq_split[:3]), total_beats=11, frac=1.00)
        self.play_for_beat(1, Write(eq_split[3:]), total_beats=11, frac=1.00)

        # Beat 2 & 3: Reveal 3 reference boxes & pure rigid rotation matrices
        self.play_for_beat(2, FadeIn(ref_squares), FadeIn(hdrs), FadeIn(eq_sgn), FadeIn(pl_sgn), total_beats=11, frac=1.00)
        self.play_for_beat(3, FadeIn(box_rot_H), FadeIn(mat_rot[0]), total_beats=11, frac=1.00)

        # Beat 4 & 5: Show spin box & gently animate counterclockwise spin back-and-forth (no 8s static hold!)
        self.play_for_beat(4, FadeIn(box_rot_w), FadeIn(mat_rot[2]), total_beats=11, frac=0.22, max_anim_s=1.40)
        self.play_for_beat(
            4,
            Rotate(box_rot_H, angle=0.18, about_point=[xs_p[0], cy_p, 0.0], rate_func=smooth),
            Rotate(box_rot_w, angle=0.18, about_point=[xs_p[2], cy_p, 0.0], rate_func=smooth),
            total_beats=11, frac=0.62, max_anim_s=None,
        )
        self.play_for_beat(
            4,
            Rotate(box_rot_H, angle=-0.18, about_point=[xs_p[0], cy_p, 0.0], rate_func=smooth),
            Rotate(box_rot_w, angle=-0.18, about_point=[xs_p[2], cy_p, 0.0], rate_func=smooth),
            total_beats=11, frac=1.00, max_anim_s=None,
        )
        self.play_for_beat(5, FadeIn(box_rot_e), FadeIn(mat_rot[1]), total_beats=11, frac=1.00)

        # Beat 6: Emphasize zero stress / zero energy under pure rigid spin
        self.play_for_beat(6, FadeIn(tag_rot), Indicate(mat_rot[1], color=ManimColor("#4ADE80")), total_beats=11, frac=1.00)

        # Beat 7: Switch preset smoothly to Simple Shear (fade out old tag & matrices at frac=0.35 first!)
        self.play_for_beat(7, FadeOut(tag_rot), FadeOut(mat_rot), total_beats=11, frac=0.35)
        self.play_for_beat(
            7,
            Transform(box_rot_H, box_sh_H),
            Transform(box_rot_e, box_sh_e),
            Transform(box_rot_w, box_sh_w),
            FadeIn(mat_sh),
            FadeIn(tag_sh),
            total_beats=11, frac=1.00,
        )

        # Beat 8 & 9: Highlight half symmetric shear eps_xy = gamma/2 and half clockwise spin -gamma/2
        self.play_for_beat(8, Indicate(box_rot_e, color=self.accent_alt()), total_beats=11, frac=1.00)
        self.play_for_beat(9, Indicate(box_rot_w, color=self.accent()), total_beats=11, frac=1.00)

        # Beat 10: Smooth fade out into Scene 05 (Strain Compatibility)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(ref_squares), FadeOut(hdrs), FadeOut(eq_sgn), FadeOut(pl_sgn),
            FadeOut(box_rot_H), FadeOut(box_rot_e), FadeOut(box_rot_w), FadeOut(mat_sh),
            FadeOut(tag_sh), FadeOut(eq_split),
        )


# ---------------------------------------------------------------------------
# Scene 05: Saint-Venant Strain Compatibility (11 beats)
# ---------------------------------------------------------------------------

class StrainCompatibilityScene(SciVidScene):
    scene_id = "s05_strain_compatibility"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            DOWN, FadeIn, FadeOut, Indicate, ManimColor, MathTex,
            Polygon, Rectangle, RIGHT, Transform, UP, VGroup, Write,
        )

        headline = self.make_text("Compatible strain fields assemble without gaps or overlaps")
        headline.to_edge(UP, buff=0.34)

        p_ok = compatibility_patch_check("compat_bend", alpha=0.32, nu=0.30, nx=5, ny=3)
        p_gap = compatibility_patch_check("incompat_gap", alpha=0.32, nu=0.30, nx=5, ny=3)
        p_ov = compatibility_patch_check("incompat_overlap", alpha=0.32, nu=0.30, nx=5, ny=3)

        def build_patch_group(patch, center_xy, scale, stroke_col, fill_col):
            cx, cy = center_xy
            grp = VGroup()
            for idx, verts in enumerate(patch["tiles"]):
                pts = [np.array([cx + float(v[0]) * scale, cy + float(v[1]) * scale, 0.0]) for v in verts]
                op = 0.24 if idx % 2 == 0 else 0.36
                grp.add(Polygon(*pts, color=stroke_col, stroke_width=2.1, fill_color=fill_col, fill_opacity=op))
            return grp

        fr_l = Rectangle(width=5.60, height=3.85, color=self.ink(), stroke_width=2.0, fill_opacity=0.0).move_to([-3.25, 0.30, 0.0])
        fr_r = Rectangle(width=5.60, height=3.85, color=self.ink(), stroke_width=2.0, fill_opacity=0.0).move_to([3.25, 0.30, 0.0])

        tiles_ok = build_patch_group(p_ok, (-3.25, 0.25), 0.86, self.accent(), self.accent())
        tiles_gap = build_patch_group(p_gap, (3.25, 0.25), 0.84, self.highlight(), self.highlight())
        tiles_ov = build_patch_group(p_ov, (3.25, 0.25), 0.84, self.accent_alt(), self.accent_alt())

        lbl_l = self.make_text("Compatible Bending", color=self.accent()).scale(0.74).next_to(fr_l, UP, buff=0.14)
        lbl_r = self.make_text("Incompatible Field", color=self.accent_alt()).scale(0.74).next_to(fr_r, UP, buff=0.14)
        stat_l = MathTex(r"\eta = 0\;\;(\text{no gaps})", font_size=28, color=ManimColor("#4ADE80")).next_to(fr_l, DOWN, buff=0.14)
        stat_r = MathTex(r"\eta \neq 0\;\;(\text{tears / overlaps})", font_size=28, color=self.accent_alt()).next_to(fr_r, DOWN, buff=0.14)

        count_note = MathTex(
            r"3\text{ strains }(\varepsilon_{xx}, \varepsilon_{yy}, \varepsilon_{xy}) \;\longleftarrow\; 2\text{ displacements }(u_x, u_y)",
            font_size=28, color=self.highlight(),
        ).to_edge(DOWN, buff=0.28)

        eq_compat = VGroup(
            MathTex(r"\frac{\partial^2 \varepsilon_{xx}}{\partial y^2} + \frac{\partial^2 \varepsilon_{yy}}{\partial x^2}", font_size=33, color=self.accent()),
            MathTex("=", font_size=33, color=self.ink()),
            MathTex(r"2\frac{\partial^2 \varepsilon_{xy}}{\partial x\,\partial y}", font_size=33, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.26)

        eq_eta = MathTex(
            r"\eta = \frac{\partial^2 \varepsilon_{xx}}{\partial y^2} + \frac{\partial^2 \varepsilon_{yy}}{\partial x^2} - 2\frac{\partial^2 \varepsilon_{xy}}{\partial x\,\partial y} = 0",
            font_size=31, color=ManimColor("#4ADE80"),
        ).to_edge(DOWN, buff=0.26)

        # Beat 0 & 1: Headline + overdetermined 3-strains-from-2-displacements note
        self.play_for_beat(0, FadeIn(headline), Write(count_note), total_beats=11, frac=1.00)
        self.play_for_beat(1, Indicate(count_note, color=self.highlight()), total_beats=11, frac=1.00)

        # Beat 2 & 3: Reveal left matching compatible bending patch
        self.play_for_beat(2, FadeIn(fr_l), FadeIn(lbl_l), total_beats=11, frac=1.00)
        self.play_for_beat(3, FadeIn(tiles_ok), total_beats=11, frac=1.00)

        # Beat 4 & 5: Reveal right coral-red incompatible overlaps (+alpha y^2) -> morph into torn gaps!
        self.play_for_beat(4, FadeIn(fr_r), FadeIn(lbl_r), FadeIn(tiles_ov), total_beats=11, frac=1.00)
        self.play_for_beat(5, Transform(tiles_ov, tiles_gap), total_beats=11, frac=1.00)

        # Beat 6 & 7: Swap bottom formula cleanly (fade count_note at frac=0.35 -> write Saint-Venant PDE)
        self.play_for_beat(6, FadeOut(count_note), total_beats=11, frac=0.35)
        self.play_for_beat(6, Write(eq_compat), total_beats=11, frac=1.00)
        self.play_for_beat(7, Indicate(eq_compat, color=self.accent()), total_beats=11, frac=1.00)

        # Beat 8: Swap to incompatibility residual eta = 0 + show panel readouts!
        self.play_for_beat(8, FadeOut(eq_compat), total_beats=11, frac=0.35)
        self.play_for_beat(8, Write(eq_eta), Write(stat_l), Write(stat_r), total_beats=11, frac=1.00)

        # Beat 9: Emphasize eta = 0 guaranteeing single-valued u on simply connected solid
        self.play_for_beat(9, Indicate(stat_l, color=ManimColor("#4ADE80")), total_beats=11, frac=1.00)

        # Beat 10: Smooth fade out into Part II Scene 06 (3D Cauchy Traction)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_l), FadeOut(fr_r), FadeOut(lbl_l), FadeOut(lbl_r),
            FadeOut(tiles_ok), FadeOut(tiles_ov), FadeOut(stat_l), FadeOut(stat_r), FadeOut(eq_eta),
        )
