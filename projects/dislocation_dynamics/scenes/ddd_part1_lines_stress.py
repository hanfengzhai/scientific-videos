"""Part I Manim scenes (s01 through s05): 3D Crystal Slip Loop, 3D Burgers Circuit
and Edge/Screw/Mixed Lines, Cai Non-Singular Core Stress Fields, Peierls Friction
and Shockley Partials, and Peach-Koehler Force vs. Anisotropic Line Tension."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from ddd_solvers import (
    _diverging_hex,
    _frame_axes,
    _make_cube_wireframe,
    _make_plot_axes,
    _math_legend_entry,
    _vec_arrow3d,
    anisotropic_line_tension,
    burgers_circuit_3d,
    cai_radial_comparison,
    cai_stress_component,
    frenkel_vs_glide_barrier,
    gliding_loop_3d,
    peach_koehler_force,
    peierls_nabarro_profile,
    shockley_partial_separation,
)


# ---------------------------------------------------------------------------
# Scene 01: 3D Crystal Cube with Glowing Gliding Dislocation Loop (12 beats)
# ---------------------------------------------------------------------------

class WhyDislocations3DScene(SciVid3DScene):
    scene_id = "s01_why_dislocations_3d"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            Axes, Create, DashedLine, DEGREES, DOWN, FadeIn, FadeOut, Indicate,
            LEFT, Line, ManimColor, MathTex, OUT, Polygon, RIGHT, Transform,
            UP, VGroup, VMobject,
        )

        # Static oblique orientation keeping horizontal shear arrows wide open (never end-on)
        self.set_camera_orientation(phi=62 * DEGREES, theta=-53 * DEGREES)

        headline = self.make_text("Gliding line defects soften metals a thousandfold")
        headline.to_edge(UP, buff=0.34)

        # Proven local-axis 3D placement: camera.frame_center stays [0,0,0], cube pinned cleanly on left
        screen_shift = 3.05
        screen_y = 0.06
        rot0 = self.camera.generate_rotation_matrix()
        center_v = rot0.T @ np.array([-screen_shift, screen_y, 0.0])
        cx, cy, cz = float(center_v[0]), float(center_v[1]), float(center_v[2])
        side = 3.00
        half = 0.5 * side
        cube_center = center_v.copy()

        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.40)
        cube.set_shade_in_3d(False)

        # Tilted slip plane cutting across the 1:1:1 crystal cube
        tilt = 0.36
        ct, st = math.cos(tilt), math.sin(tilt)
        plane_span = 0.90 * half
        plane_corners = [
            cube_center + np.array([-plane_span, -plane_span * ct, -plane_span * st]),
            cube_center + np.array([plane_span, -plane_span * ct, -plane_span * st]),
            cube_center + np.array([plane_span, plane_span * ct, plane_span * st]),
            cube_center + np.array([-plane_span, plane_span * ct, plane_span * st]),
        ]
        slip_plane = Polygon(
            *plane_corners,
            fill_color=self.accent(), fill_opacity=0.14,
            stroke_color=self.accent(), stroke_width=1.4, stroke_opacity=0.55,
        )
        slip_plane.set_shade_in_3d(False)

        # Applied external shear couple arrows on top and bottom crystal faces
        shear_top = _vec_arrow3d(
            cube_center + np.array([-0.62, 0.0, half + 0.22]),
            cube_center + np.array([0.68, 0.0, half + 0.22]),
            color=self.highlight(), stroke_width=4.6,
        )
        shear_bot = _vec_arrow3d(
            cube_center + np.array([0.62, 0.0, -half - 0.22]),
            cube_center + np.array([-0.68, 0.0, -half - 0.22]),
            color=self.highlight(), stroke_width=4.6,
        )
        for arr in (shear_top, shear_bot):
            for seg in arr:
                seg.set_shade_in_3d(False)

        # Glowing 3D dislocation loop expanding across the tilted slip plane
        lp_small = gliding_loop_3d(radius=0.34, center=(cx - 0.26, cy, cz), plane_tilt_rad=tilt, aspect=1.18)
        lp_mid = gliding_loop_3d(radius=0.72, center=(cx, cy, cz), plane_tilt_rad=tilt, aspect=1.22)
        lp_wide = gliding_loop_3d(radius=1.10, center=(cx + 0.22, cy, cz), plane_tilt_rad=tilt, aspect=1.18)
        step_x = cx + half
        wide_pts = lp_wide["pts"].copy()
        wide_pts[:, 0] = np.minimum(wide_pts[:, 0], step_x)

        def make_loop_mob(pts_arr, col, sw=5.4):
            mob = VMobject(color=col, stroke_width=sw)
            mob.set_points_as_corners([np.asarray(p, dtype=float) for p in pts_arr])
            mob.set_shade_in_3d(False)
            return mob

        loop_cur = make_loop_mob(lp_small["pts"], ManimColor("#4ADE80"), sw=5.4)
        loop_mid = make_loop_mob(lp_mid["pts"], ManimColor("#4ADE80"), sw=5.4)
        loop_big = make_loop_mob(wide_pts, ManimColor("#4ADE80"), sw=5.4)

        # Emergent +b sheared step tilted onto the slip plane (z = cz + y * tan(tilt)) at the right wall
        dy_s = 0.76
        dz_s = dy_s * math.tan(tilt)
        step_poly = Polygon(
            np.array([step_x, cy - dy_s, cz - dz_s]),
            np.array([step_x + 0.26, cy - dy_s, cz - dz_s]),
            np.array([step_x + 0.26, cy + dy_s, cz + dz_s]),
            np.array([step_x, cy + dy_s, cz + dz_s]),
            fill_color=ManimColor("#4ADE80"), fill_opacity=0.45,
            stroke_color=ManimColor("#4ADE80"), stroke_width=2.2,
        )
        step_poly.set_shade_in_3d(False)

        # Right fixed-in-frame HUD: Ideal vs. real strength + Frenkel barrier mini-plot with clean LaTeX ticks
        bar_data = frenkel_vs_glide_barrier(n_pts=96, tau_y_ratio=1e-4)
        lbl_ideal = MathTex(r"\text{Ideal block: }\;\tau_{\mathrm{th}} \approx \frac{\mu}{2\pi}", font_size=29, color=self.accent_alt()).move_to([3.65, 2.22, 0.0])
        lbl_real = MathTex(r"\text{Real crystal: }\;\tau_y \sim 10^{-4}\mu", font_size=29, color=ManimColor("#4ADE80")).move_to([3.65, 1.44, 0.0])

        ax_b = Axes(
            x_range=[0.0, 1.0, 0.5], y_range=[-1.15, 1.15, 1.0],
            x_length=4.60, y_length=2.05,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False},
        ).move_to([3.65, -0.58, 0.0])
        fr_b = _frame_axes(self, ax_b, (0.0, 1.0), (-1.15, 1.15), stroke_width=1.9)
        c_zero = DashedLine(
            ax_b.c2p(0.0, 0.0), ax_b.c2p(1.0, 0.0),
            color=ManimColor("#6A7D9B"), stroke_width=1.6, dash_length=0.10,
        )
        c_frenkel = VMobject(color=self.accent_alt(), stroke_width=3.6).set_points_as_corners(
            [ax_b.c2p(float(u), float(v)) for u, v in zip(bar_data["u"], bar_data["tau_frenkel"])]
        )
        # Tiny positive glide threshold clearly distinct above the dashed y = 0 baseline
        c_glide = Line(ax_b.c2p(0.0, 0.11), ax_b.c2p(1.0, 0.11), color=ManimColor("#4ADE80"), stroke_width=4.0)

        b_tick_lines = VGroup()
        b_tick_labels = VGroup()
        for xv, xlbl in ((0.0, "0"), (0.5, "0.5"), (1.0, "1")):
            p = ax_b.c2p(xv, -1.15)
            b_tick_lines.add(Line(p, p + DOWN * 0.08, color=self.ink(), stroke_width=1.5))
            mt = MathTex(xlbl, font_size=22, color=self.ink()).next_to(p + DOWN * 0.08, DOWN, buff=0.08)
            b_tick_labels.add(mt)
        for yv, ylbl in ((-1.0, "-1"), (0.0, "0"), (1.0, "1")):
            p = ax_b.c2p(0.0, yv)
            b_tick_lines.add(Line(p, p + LEFT * 0.08, color=self.ink(), stroke_width=1.5))
            mt = MathTex(ylbl, font_size=22, color=self.ink()).next_to(p + LEFT * 0.08, LEFT, buff=0.08)
            b_tick_labels.add(mt)

        b_title = MathTex(r"\tau(u)/\tau_{\mathrm{th}}\;\text{vs.}\;u/b", font_size=26, color=self.ink()).next_to(fr_b, UP, buff=0.10)
        b_tag_f = MathTex(r"\text{Frenkel}", font_size=25, color=self.accent_alt()).move_to(ax_b.c2p(0.25, 0.50))
        b_tag_g = MathTex(r"\text{Glide}", font_size=25, color=ManimColor("#4ADE80")).move_to(ax_b.c2p(0.75, 0.44))

        eq_bot = VGroup(
            MathTex(r"\tau_{\mathrm{th}}", font_size=36, color=self.accent_alt()),
            MathTex(r"\approx", font_size=36, color=self.ink()),
            MathTex(r"\frac{\mu}{2\pi} \;\gg\; \tau_y \sim 10^{-4}\mu", font_size=36, color=ManimColor("#4ADE80")),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.30)

        stroke_hud = [fr_b, c_zero, b_tick_lines, c_frenkel, c_glide]
        text_hud = [headline, lbl_ideal, lbl_real, b_title, b_tick_labels, b_tag_f, b_tag_g, eq_bot]
        self.add_fixed_in_frame_mobjects(*stroke_hud, *text_hud)
        for m in stroke_hud:
            m.set_fill(opacity=0.0)
            m.set_stroke(opacity=0.0)
        for m in text_hud:
            m.set_opacity(0.0)

        # Safe local-axis 3D orbit around fixed screen-left center_v (zero drift, active until teardown)
        spin_objs = [cube, slip_plane, shear_top, shear_bot, loop_cur, loop_mid, loop_big, step_poly]
        spin_active = [True]
        pulse_loop = [False]
        pulse_t = [0.0]

        def _spin_3d(dt):
            if dt <= 0.0:
                return
            if spin_active[0]:
                ang = 0.022 * dt
                for mobj in spin_objs:
                    mobj.rotate(ang, axis=OUT, about_point=center_v)
            if pulse_loop[0]:
                pulse_t[0] += dt
                sw = 5.4 + 2.4 * (0.5 - 0.5 * math.cos(2.8 * pulse_t[0]))
                loop_cur.set_stroke(width=sw)

        self.add_updater(_spin_3d)
        self._ambient_active = True

        # Beat 0: Headline + 1:1:1 crystal cube + tilted slip plane
        spin_active[0] = False
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(cube), FadeIn(slip_plane), total_beats=12, frac=0.45, max_anim_s=1.2)
        spin_active[0] = True
        self.play_for_beat(0, total_beats=12, frac=1.00)

        # Beat 1: Shear couple arrows shearing the crystal block
        spin_active[0] = False
        self.play_for_beat(1, FadeIn(shear_top), FadeIn(shear_bot), total_beats=12, frac=0.45, max_anim_s=1.1)
        spin_active[0] = True
        self.play_for_beat(1, total_beats=12, frac=1.00)

        # Beat 2: Ideal Frenkel strength tau_th ~ mu/(2 pi)
        self.play_for_beat(2, lbl_ideal.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 3: Real crystal yield tau_y ~ 10^-4 mu
        self.play_for_beat(3, lbl_real.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 4: Highlight the thousandfold strength gap while crystal cube smoothly orbits
        self.play_for_beat(4, Indicate(lbl_real, color=ManimColor("#4ADE80")), total_beats=12, frac=1.00)

        # Beat 5: Nucleate glowing 3D dislocation loop on the slip plane
        spin_active[0] = False
        self.play_for_beat(5, Create(loop_cur), total_beats=12, frac=0.55, max_anim_s=1.2)
        spin_active[0] = True
        self.play_for_beat(5, total_beats=12, frac=1.00)

        # Beat 6: Loop expands sequentially across the slip plane (rug-ripple glide!)
        spin_active[0] = False
        self.play_for_beat(6, Transform(loop_cur, loop_mid), total_beats=12, frac=0.55, max_anim_s=1.2)
        spin_active[0] = True
        self.play_for_beat(6, total_beats=12, frac=1.00)

        # Beat 7: Loop sweeps wide and carves a visible +b crystal surface step
        spin_active[0] = False
        self.play_for_beat(7, Transform(loop_cur, loop_big), FadeIn(step_poly), total_beats=12, frac=0.55, max_anim_s=1.2)
        spin_active[0] = True
        self.play_for_beat(7, total_beats=12, frac=1.00)

        # Beat 8: Reveal right barrier frame + zero baseline + ticks + tall coral Frenkel sine wave
        self.play_for_beat(
            8,
            fr_b.animate.set_stroke(opacity=1.0),
            c_zero.animate.set_stroke(opacity=0.85),
            b_tick_lines.animate.set_stroke(opacity=1.0),
            c_frenkel.animate.set_stroke(opacity=1.0),
            b_tick_labels.animate.set_opacity(1.0),
            b_title.animate.set_opacity(1.0),
            b_tag_f.animate.set_opacity(1.0),
            total_beats=12, frac=1.00,
        )

        # Beat 9: Reveal flat green dislocation glide line cleanly above y = 0 baseline
        self.play_for_beat(
            9, c_glide.animate.set_stroke(opacity=1.0), b_tag_g.animate.set_opacity(1.0),
            total_beats=12, frac=1.00,
        )

        # Beat 10: Reveal bottom strength-gap equation + enable subtle pulsing glow on curved loop
        pulse_loop[0] = True
        self.play_for_beat(10, eq_bot.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 11: Keep 3D orbit + subtle loop glow pulsing smoothly until teardown (zero frozen tail!)
        hold_until = self.cue_seconds() - 0.87
        if hold_until > self._used_s + 0.05:
            self.play_to(hold_until)
        spin_active[0] = False
        pulse_loop[0] = False
        self.remove_updater(_spin_3d)
        self._ambient_active = False
        self.fade_out_at_end(
            FadeOut(cube), FadeOut(slip_plane), FadeOut(shear_top), FadeOut(shear_bot),
            FadeOut(loop_cur), FadeOut(step_poly),
            *[m.animate.set_stroke(opacity=0.0) for m in stroke_hud],
            *[m.animate.set_opacity(0.0) for m in text_hud],
        )


# ---------------------------------------------------------------------------
# Scene 02: 3D Burgers Circuit, Edge vs. Screw & Mixed Curved Loop (12 beats)
# ---------------------------------------------------------------------------

class BurgersEdgeScrew3DScene(SciVid3DScene):
    scene_id = "s02_burgers_and_edge_screw_3d"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            Create, DEGREES, Dot3D, DOWN, FadeIn, FadeOut, Indicate, Line,
            ManimColor, MathTex, OUT, RIGHT, Transform, UP, VGroup, VMobject,
        )

        self.set_camera_orientation(phi=60 * DEGREES, theta=-52 * DEGREES)

        headline = self.make_text("Burgers circuits measure constant slip along curved lines")
        headline.to_edge(UP, buff=0.34)

        screen_shift = 3.00
        screen_y = 0.06
        rot0 = self.camera.generate_rotation_matrix()
        center_v = rot0.T @ np.array([-screen_shift, screen_y, 0.0])
        cx, cy, cz = float(center_v[0]), float(center_v[1]), float(center_v[2])
        side = 3.00
        cube_center = center_v.copy()
        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.40)
        cube.set_shade_in_3d(False)

        # Distinct high-contrast color for Burgers vector b (separate from coral-red Edge legend!)
        b_col = ManimColor("#E879F9")

        # Compute exact 3D Volterra Burgers circuits for pure edge (90 deg) and pure screw (0 deg)
        circ_edge = burgers_circuit_3d(character_deg=90.0, nu=0.34, half_size=2.2, steps_per_side=16)
        circ_screw = burgers_circuit_3d(character_deg=0.0, nu=0.34, half_size=2.2, steps_per_side=16)

        scale_c = 0.34

        def map_circuit(pts_arr):
            return [cube_center + np.array([-p[0] * scale_c, p[2] * scale_c, p[1] * scale_c]) for p in pts_arr]

        # Closed zero-gap reference circuit in a perfect crystal (half_size=2.2)
        h_ref, m_ref = 2.2, 16
        ref_raw = []
        for i in range(m_ref):
            ref_raw.append([-h_ref + (2.0 * h_ref * i) / m_ref, -h_ref, 0.0])
        for i in range(m_ref):
            ref_raw.append([h_ref, -h_ref + (2.0 * h_ref * i) / m_ref, 0.0])
        for i in range(m_ref):
            ref_raw.append([h_ref - (2.0 * h_ref * i) / m_ref, h_ref, 0.0])
        for i in range(m_ref + 1):
            ref_raw.append([-h_ref, h_ref - (2.0 * h_ref * i) / m_ref, 0.0])

        ref_pts = map_circuit(ref_raw)
        edge_pts = map_circuit(circ_edge["pts"])
        screw_pts = map_circuit(circ_screw["pts"])

        # Dislocation core tangent line xi running along y inside cube
        xi_arr = _vec_arrow3d(
            cube_center + np.array([0.0, -0.95, 0.0]),
            cube_center + np.array([0.0, 0.95, 0.0]),
            color=self.accent(), stroke_width=5.2,
        )
        # Edge extra half-plane ribs above z = 0
        half_plane = VGroup()
        for yr in (-0.65, -0.22, 0.22, 0.65):
            half_plane.add(Line(
                cube_center + np.array([0.0, yr, 0.0]),
                cube_center + np.array([0.0, yr, 1.02]),
                color=self.accent_alt(), stroke_width=2.6, stroke_opacity=0.84,
            ))

        circuit_mob = VMobject(color=ManimColor("#4ADE80"), stroke_width=4.4)
        circuit_mob.set_points_as_corners(ref_pts)
        edge_circuit_mob = VMobject(color=ManimColor("#4ADE80"), stroke_width=4.4)
        edge_circuit_mob.set_points_as_corners(edge_pts)
        screw_mob = VMobject(color=ManimColor("#4ADE80"), stroke_width=4.4)
        screw_mob.set_points_as_corners(screw_pts)

        # Closure failure vector b for edge (perpendicular to xi) vs screw (parallel to xi)
        b_edge_arr = _vec_arrow3d(edge_pts[0], edge_pts[-1], color=b_col, stroke_width=5.8, tip_len=0.20, tip_r=0.075)
        b_screw_arr = _vec_arrow3d(screw_pts[0], screw_pts[-1], color=b_col, stroke_width=5.8, tip_len=0.20, tip_r=0.075)
        dot_ref = Dot3D(point=ref_pts[0], radius=0.075, color=ManimColor("#4ADE80"))
        dot_s = Dot3D(point=edge_pts[0], radius=0.07, color=ManimColor("#4ADE80"))
        dot_f = Dot3D(point=edge_pts[-1], radius=0.07, color=b_col)

        # Mixed curved 3D loop (shown on Beat 8) with constant magenta Burgers vector b along +x
        mixed_lp = gliding_loop_3d(radius=0.86, center=(cx, cy, cz), plane_tilt_rad=0.28, aspect=1.18, n_pts=68)
        mixed_mob = VMobject(color=self.highlight(), stroke_width=5.2)
        mixed_mob.set_points_as_corners([np.asarray(p, dtype=float) for p in mixed_lp["pts"]])
        b_loop_arr = _vec_arrow3d(
            cube_center + np.array([-0.36, 0.0, 0.0]),
            cube_center + np.array([0.46, 0.0, 0.0]),
            color=b_col, stroke_width=5.4,
        )
        for m in (circuit_mob, edge_circuit_mob, screw_mob, mixed_mob):
            m.set_shade_in_3d(False)
        for grp in (xi_arr, half_plane, b_edge_arr, b_screw_arr, b_loop_arr):
            for seg in grp:
                seg.set_shade_in_3d(False)

        # Fixed-in-frame right HUD (strict separation: stroke_hud vs text_hud)
        eq_b = VGroup(
            MathTex(r"\mathbf{b}", font_size=38, color=b_col),
            MathTex(r"=", font_size=38, color=self.ink()),
            MathTex(r"\oint_C \mathrm{d}\mathbf{u}", font_size=38, color=ManimColor("#4ADE80")),
        ).arrange(RIGHT, buff=0.22).move_to([3.55, 2.22, 0.0])

        eq_cos = MathTex(r"\cos\theta = \hat{\mathbf{b}}\cdot\hat{\boldsymbol{\xi}}", font_size=33, color=self.ink()).move_to([3.55, 1.32, 0.0])

        sw_b = Line([1.65, 0.52, 0.0], [2.15, 0.52, 0.0], color=b_col, stroke_width=4.6)
        tx_b = MathTex(r"\text{Burgers vector }\mathbf{b}", font_size=26, color=b_col).next_to(sw_b, RIGHT, buff=0.16)

        sw_e = Line([1.65, -0.08, 0.0], [2.15, -0.08, 0.0], color=self.accent_alt(), stroke_width=4.6)
        tx_e = MathTex(r"\text{Edge: }\mathbf{b}\perp\boldsymbol{\xi}\;(\theta=90^\circ)", font_size=26, color=self.accent_alt()).next_to(sw_e, RIGHT, buff=0.16)

        sw_s = Line([1.65, -0.68, 0.0], [2.15, -0.68, 0.0], color=self.accent(), stroke_width=4.6)
        tx_s = MathTex(r"\text{Screw: }\mathbf{b}\parallel\boldsymbol{\xi}\;(\theta=0^\circ)", font_size=26, color=self.accent()).next_to(sw_s, RIGHT, buff=0.16)

        sw_m = Line([1.65, -1.28, 0.0], [2.15, -1.28, 0.0], color=self.highlight(), stroke_width=4.6)
        tx_m = MathTex(r"\text{Mixed curved loop}", font_size=26, color=self.highlight()).next_to(sw_m, RIGHT, buff=0.16)

        eq_bot_c = MathTex(
            r"\mathbf{b} = \text{const. along every line (closed loops, nodes, or free surfaces)}",
            font_size=28, color=self.ink(),
        ).to_edge(DOWN, buff=0.30)

        eq_bot_e = VGroup(
            MathTex(r"E(\theta)", font_size=34, color=self.highlight()),
            MathTex(r"\propto", font_size=34, color=self.ink()),
            MathTex(r"\mu b^2\,\frac{1 - \nu\cos^2\theta}{1 - \nu}", font_size=34, color=self.accent()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.30)

        stroke_hud = [sw_b, sw_e, sw_s, sw_m]
        text_hud = [headline, eq_b, eq_cos, tx_b, tx_e, tx_s, tx_m, eq_bot_c, eq_bot_e]
        self.add_fixed_in_frame_mobjects(*stroke_hud, *text_hud)
        for m in stroke_hud:
            m.set_fill(opacity=0.0)
            m.set_stroke(opacity=0.0)
        for m in text_hud:
            m.set_opacity(0.0)

        spin_objs = [
            cube, xi_arr, half_plane, circuit_mob, edge_circuit_mob, screw_mob,
            b_edge_arr, b_screw_arr, dot_ref, dot_s, dot_f, mixed_mob, b_loop_arr,
        ]
        spin_active = [True]

        def _spin_3d(dt):
            if spin_active[0] and dt > 0.0:
                ang = 0.022 * dt
                for mobj in spin_objs:
                    mobj.rotate(ang, axis=OUT, about_point=center_v)

        self.add_updater(_spin_3d)
        self._ambient_active = True

        # Beat 0: Headline + 1:1:1 cube + dislocation line tangent xi
        spin_active[0] = False
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(cube), FadeIn(xi_arr), total_beats=12, frac=0.45, max_anim_s=1.2)
        spin_active[0] = True
        self.play_for_beat(0, total_beats=12, frac=1.00)

        # Beat 1: Trace closed reference loop C + eq_b
        spin_active[0] = False
        self.play_for_beat(1, Create(circuit_mob), eq_b.animate.set_opacity(1.0), total_beats=12, frac=0.55, max_anim_s=1.2)
        spin_active[0] = True
        self.play_for_beat(1, total_beats=12, frac=1.00)

        # Beat 2: Closed zero-gap reference circuit returning cleanly to its starting atom
        spin_active[0] = False
        self.play_for_beat(2, FadeIn(dot_ref), Indicate(circuit_mob, color=ManimColor("#4ADE80"), scale_factor=1.02), total_beats=12, frac=0.50, max_anim_s=1.1)
        spin_active[0] = True
        self.play_for_beat(2, total_beats=12, frac=1.00)

        # Beat 3: Circling the dislocation opens the path, leaving start/finish dots and magenta Burgers vector b
        spin_active[0] = False
        self.play_for_beat(
            3, FadeOut(dot_ref), Transform(circuit_mob, edge_circuit_mob),
            FadeIn(dot_s), FadeIn(dot_f), FadeIn(b_edge_arr),
            sw_b.animate.set_stroke(opacity=1.0), tx_b.animate.set_opacity(1.0),
            total_beats=12, frac=0.55, max_anim_s=1.2,
        )
        spin_active[0] = True
        self.play_for_beat(3, total_beats=12, frac=1.00)

        # Beat 4: Topological invariance along line
        self.play_for_beat(4, eq_bot_c.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 5: Introduce character angle cos(theta) = b_hat . xi_hat
        self.play_for_beat(5, eq_cos.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 6: Pure edge character (b perp xi) with extra half-plane
        spin_active[0] = False
        self.play_for_beat(
            6, FadeIn(half_plane),
            sw_e.animate.set_stroke(opacity=1.0), tx_e.animate.set_opacity(1.0),
            total_beats=12, frac=0.45, max_anim_s=1.1,
        )
        spin_active[0] = True
        self.play_for_beat(6, total_beats=12, frac=1.00)

        # Beat 7: Morph to pure screw helical ramp (b parallel xi)
        spin_active[0] = False
        self.play_for_beat(
            7, FadeOut(half_plane), FadeOut(dot_s), FadeOut(dot_f),
            Transform(circuit_mob, screw_mob), Transform(b_edge_arr, b_screw_arr),
            sw_s.animate.set_stroke(opacity=1.0), tx_s.animate.set_opacity(1.0),
            total_beats=12, frac=0.55, max_anim_s=1.2,
        )
        spin_active[0] = True
        self.play_for_beat(7, total_beats=12, frac=1.00)

        # Beat 8: Swap straight core for 3D curved mixed loop with constant magenta Burgers vector b
        spin_active[0] = False
        self.play_for_beat(
            8, FadeOut(circuit_mob), FadeOut(b_edge_arr), FadeOut(xi_arr),
            Create(mixed_mob), FadeIn(b_loop_arr),
            sw_m.animate.set_stroke(opacity=1.0), tx_m.animate.set_opacity(1.0),
            total_beats=12, frac=0.55, max_anim_s=1.2,
        )
        spin_active[0] = True
        self.play_for_beat(8, total_beats=12, frac=1.00)

        # Beat 9: Highlight mixed curved loop while continuous 3D orbit reveals screw sides & edge fronts
        self.play_for_beat(9, Indicate(tx_m, color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 10: Swap bottom equation (fade out eq_bot_c at frac=0.30 BEFORE showing E(theta) at frac=1.00)
        self.play_for_beat(10, eq_bot_c.animate.set_opacity(0.0), total_beats=12, frac=0.30, max_anim_s=0.7)
        self.play_for_beat(10, eq_bot_e.animate.set_opacity(1.0), total_beats=12, frac=1.00, max_anim_s=1.0)

        # Beat 11: Smooth continuous orbit through bridge beat before teardown
        hold_until = self.cue_seconds() - 0.87
        if hold_until > self._used_s + 0.05:
            self.play_to(hold_until)
        spin_active[0] = False
        self.remove_updater(_spin_3d)
        self._ambient_active = False
        self.fade_out_at_end(
            FadeOut(cube), FadeOut(mixed_mob), FadeOut(b_loop_arr),
            *[m.animate.set_stroke(opacity=0.0) for m in stroke_hud],
            *[m.animate.set_opacity(0.0) for m in text_hud],
        )


# ---------------------------------------------------------------------------
# Scene 03: Singular 1/r Stress Fields vs. Cai (2006) Non-Singular Core (11 beats)
# ---------------------------------------------------------------------------

class StressFieldsCaiCoreScene(SciVidScene):
    scene_id = "s03_stress_fields_and_cai_core"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Create, DashedVMobject, Dot, DOWN, FadeIn, FadeOut, Indicate,
            LEFT, Line, ManimColor, MathTex, Rectangle, RIGHT, ShowPassingFlash,
            Square, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Non-singular core width smooths stress at zero radius")
        headline.to_edge(UP, buff=0.34)

        # Helper: odd 21x21 2D stress field tile grid centered at r = 0 so Cai zero-core cavity & annular ring resolve
        def build_stress_grid(kind, center_xy, box_side=3.40, a_val=1.0, singular_peak=False):
            n_g = 21
            cell = box_side / n_g
            xs = np.linspace(-4.4, 4.4, n_g)
            ys = np.linspace(-4.4, 4.4, n_g)
            X, Y = np.meshgrid(xs, ys)
            if singular_peak:
                R = np.sqrt(X * X + Y * Y)
                S = 1.0 / np.maximum(R, 0.38)
                s_max = float(np.max(np.abs(S)))
            else:
                S = cai_stress_component(X, Y, kind=kind, component="shear", a=a_val, nu=0.34)
                s_max = max(1e-6, float(np.max(np.abs(S))))
            cx0, cy0 = center_xy
            x_start = cx0 - 0.5 * box_side + 0.5 * cell
            y_start = cy0 - 0.5 * box_side + 0.5 * cell
            tiles = VGroup()
            for j in range(n_g):
                for i in range(n_g):
                    val = float(S[j, i]) / s_max
                    sq = Square(
                        side_length=cell * 0.99,
                        fill_color=ManimColor(_diverging_hex(val)),
                        fill_opacity=0.95, stroke_width=0.0,
                    ).move_to([x_start + i * cell, y_start + j * cell, 0.0])
                    tiles.add(sq)
            frame = Rectangle(
                width=box_side + 0.04, height=box_side + 0.04,
                color=self.ink(), stroke_width=2.1, fill_opacity=0.0,
            ).move_to([cx0, cy0, 0.0])
            core = Dot([cx0, cy0, 0.0], radius=0.045, color=self.highlight())
            return tiles, frame, core

        edge_tiles, map_frame, core_dot = build_stress_grid("edge", (-3.55, 0.34), box_side=3.40, a_val=0.45)
        screw_sing_tiles, _, _ = build_stress_grid("screw", (-3.55, 0.34), box_side=3.40, singular_peak=True)
        screw_cai_tiles, _, _ = build_stress_grid("screw", (-3.55, 0.34), box_side=3.40, a_val=1.55)
        lbl_edge = MathTex(r"\text{Edge }\sigma_{xy}(x,y)", font_size=26, color=self.accent()).next_to(map_frame, UP, buff=0.12)
        lbl_screw = MathTex(r"\text{Volterra screw }\sigma_{\theta z}(r)\;(p=0)", font_size=25, color=self.accent_alt()).next_to(map_frame, UP, buff=0.12)
        lbl_cai = MathTex(r"\text{Cai non-singular }|\sigma_{\theta z}^{\mathrm{ns}}(r)|", font_size=25, color=ManimColor("#4ADE80")).next_to(map_frame, UP, buff=0.12)
        x_map_lbl = MathTex(r"x / b", font_size=26, color=self.ink()).next_to(map_frame, DOWN, buff=0.12)
        y_map_lbl = MathTex(r"y / b", font_size=26, color=self.ink()).next_to(map_frame, LEFT, buff=0.12)

        # Right framed radial profile: Singular 1/r vs. Cai non-singular (a = 1.0 b) with clean LaTeX ticks
        rad = cai_radial_comparison(r_max=8.0, n_pts=160, a=1.0, nu=0.34)
        ax_r, frame_r, fr_r = _make_plot_axes(
            self, center=(3.20, 0.34, 0.0), x_len=5.25, y_len=3.40,
            x_range=(0.0, 8.0, 2.0), y_range=(0.0, 1.6, 0.5),
            x_ticks=[(0, "0"), (2, "2"), (4, "4"), (6, "6"), (8, "8")],
            y_ticks=[(0, "0"), (0.5, "0.5"), (1.0, "1.0"), (1.5, "1.5")],
        )
        xr_lab = MathTex(r"r / b", font_size=26, color=self.ink()).next_to(fr_r, DOWN, buff=0.08).set_x(frame_r.get_center()[0])
        yr_lab = MathTex(r"\sigma_{\theta z} / (\mu / 2\pi)", font_size=26, color=self.ink()).next_to(frame_r, UP, buff=0.12)

        # Exact dimensionless radial profiles in units of mu / (2 pi)
        y_sg = np.clip(rad["screw_sing"] * (2.0 * math.pi), 0.0, 1.56)
        y_ns = np.clip(rad["screw_ns"] * (2.0 * math.pi), 0.0, 1.56)
        pts_sg = [ax_r.c2p(float(rv), float(yv)) for rv, yv in zip(rad["r"], y_sg) if rv >= 0.64]
        pts_ns = [ax_r.c2p(float(rv), float(yv)) for rv, yv in zip(rad["r"], y_ns)]

        c_sing = DashedVMobject(VMobject(color=self.accent_alt(), stroke_width=3.6).set_points_as_corners(pts_sg), num_dashes=26)
        c_cai = VMobject(color=ManimColor("#4ADE80"), stroke_width=4.4).set_points_as_corners(pts_ns)
        a_line = DashedVMobject(Line(ax_r.c2p(1.0, 0.0), ax_r.c2p(1.0, 1.56), color=self.highlight(), stroke_width=2.0), num_dashes=14)
        a_tag = MathTex(r"r = a", font_size=25, color=self.highlight()).move_to(ax_r.c2p(1.85, 1.38))

        leg_r = VGroup(
            _math_legend_entry(self, r"\text{Volterra } 1/r", self.accent_alt(), font_size=25, dashed=True),
            _math_legend_entry(self, r"\text{Cai non-singular}", ManimColor("#4ADE80"), font_size=25, dashed=False),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to(ax_r.c2p(5.25, 1.24))

        # Bottom equations: Volterra 1/r -> Cai non-singular (clean swap)
        eq_volt = VGroup(
            MathTex(r"\sigma_{xy}^{\mathrm{edge}}", font_size=31, color=self.accent()),
            MathTex(r"=", font_size=31, color=self.ink()),
            MathTex(r"\frac{\mu b}{2\pi(1-\nu)}\frac{x(x^2-y^2)}{r^4}, \quad \sigma_{\theta z}^{\mathrm{screw}} = \frac{\mu b}{2\pi r}", font_size=29, color=self.accent_alt()),
        ).arrange(RIGHT, buff=0.20).to_edge(DOWN, buff=0.26)

        eq_cai = VGroup(
            MathTex(r"r_a = \sqrt{r^2 + a^2}, \quad \sigma_{\theta z}^{\mathrm{ns}}", font_size=30, color=ManimColor("#4ADE80")),
            MathTex(r"=", font_size=30, color=self.ink()),
            MathTex(r"\frac{\mu b}{2\pi}\frac{r}{r_a^2}\!\left(1 + \frac{a^2}{r_a^2}\right)", font_size=30, color=self.highlight()),
        ).arrange(RIGHT, buff=0.20).to_edge(DOWN, buff=0.26)

        # Beat 0: Headline + edge stress field map
        self.play_for_beat(0, FadeIn(headline), FadeIn(edge_tiles), FadeIn(map_frame), FadeIn(core_dot), FadeIn(lbl_edge), FadeIn(x_map_lbl), FadeIn(y_map_lbl), total_beats=11, frac=1.00)

        # Beat 1: Classical Volterra formula
        self.play_for_beat(1, Write(eq_volt), total_beats=11, frac=1.00, max_anim_s=1.2)

        # Beat 2: Switch left map cleanly to singular axisymmetric screw stress field (hot center)
        self.play_for_beat(2, FadeOut(edge_tiles), FadeOut(lbl_edge), total_beats=11, frac=0.30, max_anim_s=0.7)
        self.play_for_beat(2, FadeIn(screw_sing_tiles), FadeIn(lbl_screw), total_beats=11, frac=1.00, max_anim_s=1.0)

        # Beat 3: Highlight slow 1/r decay
        self.play_for_beat(3, Indicate(eq_volt, color=self.accent_alt()), total_beats=11, frac=1.00)

        # Beat 4 & 5: Reveal right radial plot + singular 1/r divergence at r -> 0
        self.play_for_beat(4, FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), Create(c_sing), FadeIn(leg_r[0]), total_beats=11, frac=1.00, max_anim_s=1.2)
        self.play_for_beat(5, Indicate(c_sing, color=self.accent_alt(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 6: Core singularity breaks close-passing / junction simulations
        self.play_for_beat(6, Indicate(core_dot, color=self.accent_alt()), total_beats=11, frac=1.00)

        # Beat 7: Swap bottom equation cleanly -> Cai (2006) core + transition left heatmap to smoothed annular ring
        self.play_for_beat(7, FadeOut(eq_volt), FadeOut(screw_sing_tiles), FadeOut(lbl_screw), total_beats=11, frac=0.28, max_anim_s=0.7)
        self.play_for_beat(7, Write(eq_cai), FadeIn(screw_cai_tiles), FadeIn(lbl_cai), total_beats=11, frac=0.80, max_anim_s=1.1)
        self.play_for_beat(7, total_beats=11, frac=1.00)

        # Beat 8: Mark r = a AND draw solid green Cai non-singular curve completely BEFORE hero capture!
        self.play_for_beat(8, FadeIn(a_line), FadeIn(a_tag), Create(c_cai), FadeIn(leg_r[1]), total_beats=11, frac=0.65, max_anim_s=1.1)
        self.play_for_beat(8, total_beats=11, frac=1.00)

        # Beat 9: Sweep bright passing flash along solid green Cai curve from core zero over annular peak to far field
        self.play_for_beat(
            9,
            ShowPassingFlash(c_cai.copy().set_color(self.highlight()).set_stroke(width=6.0), time_width=0.38),
            Indicate(leg_r[1], color=ManimColor("#4ADE80")),
            total_beats=11, frac=1.00, max_anim_s=1.4,
        )

        # Beat 10: Fade out into Scene 04
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(screw_cai_tiles), FadeOut(map_frame), FadeOut(core_dot),
            FadeOut(lbl_cai), FadeOut(x_map_lbl), FadeOut(y_map_lbl),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab),
            FadeOut(c_sing), FadeOut(c_cai), FadeOut(a_line), FadeOut(a_tag), FadeOut(leg_r),
            FadeOut(eq_cai),
        )


# ---------------------------------------------------------------------------
# Scene 04: Peierls Lattice Friction & FCC Shockley Partials (11 beats)
# ---------------------------------------------------------------------------

class PeierlsShockleyPartialsScene(SciVidScene):
    scene_id = "s04_peierls_and_shockley_partials"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Create, Dot, DoubleArrow, DOWN, FadeIn, FadeOut, Indicate, LEFT, Line,
            ManimColor, MathTex, Rectangle, RIGHT, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Core width sets lattice friction and partial gap")
        headline.to_edge(UP, buff=0.34)

        # Left framed plot: Peierls-Nabarro core slip profile phi(x)/b (wide FCC Cu vs narrow BCC)
        pn_fcc = peierls_nabarro_profile(x_max=5.0, n_pts=140, d_over_b=0.82, nu=0.34)
        pn_bcc = peierls_nabarro_profile(x_max=5.0, n_pts=140, d_over_b=0.45, nu=0.29)

        ax_l, frame_l, fr_l = _make_plot_axes(
            self, center=(-3.15, 0.36, 0.0), x_len=5.05, y_len=3.25,
            x_range=(-5.0, 5.0, 2.5), y_range=(-0.05, 1.08, 0.5),
            x_ticks=[(-5, "-5"), (0, "0"), (5, "5")],
            y_ticks=[(0, "0"), (0.5, "0.5"), (1, "1")],
        )
        xl_lab = MathTex(r"x / b", font_size=26, color=self.ink()).next_to(fr_l, DOWN, buff=0.08).set_x(frame_l.get_center()[0])
        yl_lab = MathTex(r"\phi(x) / b", font_size=26, color=self.ink()).next_to(frame_l, UP, buff=0.12)

        c_fcc = VMobject(color=ManimColor("#4ADE80"), stroke_width=4.0).set_points_as_corners(
            [ax_l.c2p(float(xv), float(pv)) for xv, pv in zip(pn_fcc["x"], pn_fcc["phi"])]
        )
        c_bcc = VMobject(color=self.accent_alt(), stroke_width=4.0).set_points_as_corners(
            [ax_l.c2p(float(xv), float(pv)) for xv, pv in zip(pn_bcc["x"], pn_bcc["phi"])]
        )
        leg_l = VGroup(
            _math_legend_entry(self, r"\text{Wide FCC}", ManimColor("#4ADE80"), font_size=25),
            _math_legend_entry(self, r"\text{Narrow BCC}", self.accent_alt(), font_size=25),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to(ax_l.c2p(2.75, 0.24))

        # Right top: FCC Shockley partial dissociation diagram + separated stacking fault & 2-partial labels
        p_full = Line([1.15, 1.62, 0.0], [5.45, 1.62, 0.0], color=self.highlight(), stroke_width=5.0)
        p_full_lbl = MathTex(r"\text{Full }\mathbf{b}\;(b^2)", font_size=25, color=self.highlight()).next_to(p_full, UP, buff=0.14)

        sf_ribbon = Rectangle(
            width=4.30, height=0.76,
            fill_color=self.accent(), fill_opacity=0.28,
            stroke_width=0.0,
        ).move_to([3.30, 1.62, 0.0])
        p_top = Line([1.15, 2.00, 0.0], [5.45, 2.00, 0.0], color=ManimColor("#4ADE80"), stroke_width=4.6)
        p_bot = Line([1.15, 1.24, 0.0], [5.45, 1.24, 0.0], color=self.accent_alt(), stroke_width=4.6)
        p_sf_lbl = MathTex(r"\text{Stacking fault }\gamma_{\mathrm{sf}}", font_size=25, color=self.ink()).move_to([3.30, 1.62, 0.0])
        p_en_lbl = MathTex(r"\text{2 partials: }\tfrac{2}{3}b^2", font_size=25, color=ManimColor("#4ADE80")).next_to(p_top, UP, buff=0.14)
        d_arr = DoubleArrow([5.68, 1.24, 0.0], [5.68, 2.00, 0.0], buff=0.0, color=self.highlight(), stroke_width=2.6, tip_length=0.16)
        d_lbl = MathTex(r"d_{\mathrm{eq}}", font_size=26, color=self.highlight()).next_to(d_arr, RIGHT, buff=0.08)

        # Right bottom: Framed equilibrium width d_eq vs stacking fault energy gamma_sf (Ag, Cu, Al)
        g_grid = np.linspace(16.0, 175.0, 80)
        d_vals = [shockley_partial_separation(gamma_sf_mJm2=float(g), beta_deg=0.0)["d_eq_nm"] for g in g_grid]
        ax_r, frame_r, fr_r = _make_plot_axes(
            self, center=(3.35, -0.78, 0.0), x_len=4.90, y_len=1.88,
            x_range=(0.0, 180.0, 60.0), y_range=(0.0, 4.0, 2.0),
            x_ticks=[(0, "0"), (60, "60"), (120, "120"), (180, "180")],
            y_ticks=[(0, "0"), (2, "2"), (4, "4")],
        )
        xr_lab = MathTex(r"\gamma_{\mathrm{sf}}\;\text{[mJ/m}^2\text{]}", font_size=25, color=self.ink()).next_to(fr_r, DOWN, buff=0.06).set_x(frame_r.get_center()[0])
        yr_lab = MathTex(r"d_{\mathrm{eq}}\;\text{[nm]}", font_size=25, color=self.ink()).next_to(frame_r, UP, buff=0.08)
        c_deq = VMobject(color=self.accent(), stroke_width=3.8).set_points_as_corners(
            [ax_r.c2p(float(gv), float(min(3.92, dv))) for gv, dv in zip(g_grid, d_vals)]
        )
        metal_marks = VGroup()
        for name, g_m, col in (("Ag", 20.0, ManimColor("#4ADE80")), ("Cu", 45.0, self.highlight()), ("Al", 160.0, self.accent_alt())):
            dv = min(3.85, shockley_partial_separation(gamma_sf_mJm2=g_m, beta_deg=0.0)["d_eq_nm"])
            pt = ax_r.c2p(g_m, dv)
            dot = Dot(pt, radius=0.075, color=col)
            off_dir = RIGHT if name == "Ag" else (UP + RIGHT if name == "Cu" else UP)
            txt = MathTex(rf"\text{{{name}}}", font_size=25, color=col).next_to(dot, off_dir, buff=0.08)
            metal_marks.add(VGroup(dot, txt))

        # Bottom equations: Peierls tau_P -> Shockley d_eq (bright visible denominator gamma_sf)
        eq_pn = VGroup(
            MathTex(r"\tau_P", font_size=33, color=self.accent_alt()),
            MathTex(r"\approx", font_size=33, color=self.ink()),
            MathTex(r"\frac{2\mu}{1-\nu}\exp\!\left(-\frac{2\pi w}{b}\right), \quad w = \frac{d}{1-\nu}", font_size=31, color=self.highlight()),
        ).arrange(RIGHT, buff=0.20).to_edge(DOWN, buff=0.26)

        eq_sh = VGroup(
            MathTex(r"d_{\mathrm{eq}}", font_size=34, color=self.accent()),
            MathTex(r"\propto", font_size=34, color=self.ink()),
            MathTex(r"\frac{\mu b_p^2}{\gamma_{\mathrm{sf}}}", font_size=34, color=ManimColor("#4ADE80")),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.26)

        # Beat 0 & 1: Headline + left Peierls-Nabarro frame + wide FCC core curve
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr_l), FadeIn(xl_lab), FadeIn(yl_lab), total_beats=11, frac=1.00)
        self.play_for_beat(1, Create(c_fcc), FadeIn(leg_l[0]), total_beats=11, frac=1.00, max_anim_s=1.2)

        # Beat 2 & 3: Peierls exponential barrier formula + wide FCC vs narrow BCC comparison
        self.play_for_beat(2, Write(eq_pn), total_beats=11, frac=1.00, max_anim_s=1.1)
        self.play_for_beat(3, Indicate(eq_pn, color=self.highlight()), total_beats=11, frac=1.00)

        # Beat 4: Draw steep narrow BCC core curve
        self.play_for_beat(4, Create(c_bcc), FadeIn(leg_l[1]), total_beats=11, frac=1.00, max_anim_s=1.2)

        # Beat 5: Introduce parent full FCC dislocation on right
        self.play_for_beat(5, Create(p_full), FadeIn(p_full_lbl), total_beats=11, frac=1.00, max_anim_s=1.1)

        # Beat 6: Split into two Shockley partials + shaded stacking fault ribbon (b^2 -> 2/3 b^2)
        self.play_for_beat(6, FadeOut(p_full), FadeOut(p_full_lbl), total_beats=11, frac=0.30, max_anim_s=0.7)
        self.play_for_beat(6, FadeIn(sf_ribbon), Create(p_top), Create(p_bot), FadeIn(p_sf_lbl), FadeIn(p_en_lbl), total_beats=11, frac=1.00, max_anim_s=1.1)

        # Beat 7: Double-headed d_eq arrow + fast Write(eq_sh) finishing WELL BEFORE hero capture!
        self.play_for_beat(7, FadeIn(d_arr), FadeIn(d_lbl), FadeOut(eq_pn), total_beats=11, frac=0.35, max_anim_s=0.8)
        self.play_for_beat(7, Write(eq_sh), total_beats=11, frac=0.78, max_anim_s=1.0)
        self.play_for_beat(7, total_beats=11, frac=1.00)

        # Beat 8: Highlight stacking fault gamma_sf AND reveal complete d_eq(gamma_sf) curve + Ag/Cu/Al markers
        self.play_for_beat(
            8, FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab),
            Create(c_deq), FadeIn(metal_marks),
            total_beats=11, frac=0.65, max_anim_s=1.1,
        )
        self.play_for_beat(8, total_beats=11, frac=1.00)

        # Beat 9: Highlight d_eq scaling equation and Ag/Cu/Al comparison markers
        self.play_for_beat(9, Indicate(eq_sh, color=ManimColor("#4ADE80")), Indicate(metal_marks, color=self.highlight()), total_beats=11, frac=1.00)

        # Beat 10: Fade out into Scene 05
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_l), FadeOut(xl_lab), FadeOut(yl_lab),
            FadeOut(c_fcc), FadeOut(c_bcc), FadeOut(leg_l),
            FadeOut(sf_ribbon), FadeOut(p_top), FadeOut(p_bot), FadeOut(p_sf_lbl), FadeOut(p_en_lbl),
            FadeOut(d_arr), FadeOut(d_lbl),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab), FadeOut(c_deq), FadeOut(metal_marks),
            FadeOut(eq_sh),
        )


# ---------------------------------------------------------------------------
# Scene 05: Peach-Koehler Driving Force & Line Tension Balance (12 beats)
# ---------------------------------------------------------------------------

class PeachKoehlerLineTensionScene(SciVidScene):
    scene_id = "s05_peach_koehler_and_line_tension"
    default_duration_s = 86.0

    def construct(self):
        from manim import (
            Arrow, Create, DashedLine, DashedVMobject, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, Line, ManimColor, MathTex, RIGHT, Transform, UP, VGroup,
            VMobject, Write,
        )

        headline = self.make_text("Stress drives lines forward while tension pulls back")
        headline.to_edge(UP, buff=0.34)

        # Sanity check Peach-Koehler vector law via solver
        sigma_demo = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=float)
        _ = peach_koehler_force(sigma_demo, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))

        # Left diagram: Pinned straight segment bowing under Peach-Koehler drive vs restoring line tension
        p_l = np.array([-5.35, -0.55, 0.0])
        p_r = np.array([-1.05, -0.55, 0.0])
        pin_l = Dot(p_l, radius=0.10, color=self.highlight())
        pin_r = Dot(p_r, radius=0.10, color=self.highlight())

        ts_seg = np.linspace(0.0, 1.0, 64)
        str_pts = [p_l + u * (p_r - p_l) for u in ts_seg]
        arc_pts = [
            np.array([p_l[0] + u * (p_r[0] - p_l[0]), p_l[1] + 1.55 * math.sin(math.pi * u), 0.0])
            for u in ts_seg
        ]

        seg_mob = VMobject(color=self.accent(), stroke_width=5.2).set_points_as_corners(str_pts)
        arc_mob = VMobject(color=self.accent(), stroke_width=5.2).set_points_as_corners(arc_pts)

        # Tangent xi arrow and Burgers b arrow on segment
        xi_arr = Arrow([-3.90, -0.55, 0.0], [-2.55, -0.55, 0.0], buff=0.0, color=self.highlight(), stroke_width=4.2)
        xi_lbl = MathTex(r"\boldsymbol{\xi}", font_size=30, color=self.highlight()).next_to(xi_arr, DOWN, buff=0.12)
        b_lbl = MathTex(r"\boldsymbol{\sigma},\;\mathbf{b}", font_size=28, color=self.ink()).move_to([-3.20, -1.42, 0.0])

        # Outward Peach-Koehler drive arrows normal to the bowed arc (scalar f_PK matching f_LT below)
        pk_arrows = VGroup()
        for idx in (16, 32, 48):
            pt = arc_pts[idx]
            tang = arc_pts[idx + 1] - arc_pts[idx - 1]
            norm = np.array([-tang[1], tang[0], 0.0])
            norm = norm / max(1e-6, float(np.linalg.norm(norm)))
            if norm[1] < 0:
                norm = -norm
            pk_arrows.add(Arrow(pt, pt + 0.78 * norm, buff=0.04, color=ManimColor("#4ADE80"), stroke_width=4.0))
        pk_lbl = MathTex(r"f_{\mathrm{PK}} = \tau_{\mathrm{rss}}\,b", font_size=27, color=ManimColor("#4ADE80")).move_to([-3.20, 2.02, 0.0])

        # Inward restoring line tension arrow f_LT = -T / R with label cleanly inside arch below tip
        apex = arc_pts[32]
        lt_arr = Arrow(apex, apex + np.array([0.0, -0.78, 0.0]), buff=0.04, color=self.accent_alt(), stroke_width=4.6)
        lt_lbl = MathTex(r"f_{\mathrm{LT}} = -\mathcal{T}/R", font_size=26, color=self.accent_alt()).next_to(lt_arr, DOWN, buff=0.12)
        rad_line = DashedLine([-3.20, -1.05, 0.0], arc_pts[12], color=ManimColor("#8FA4C2"), stroke_width=1.8)
        rad_lbl = MathTex(r"R", font_size=26, color=ManimColor("#8FA4C2")).move_to([-4.35, -0.42, 0.0])

        # Right framed plot: Anisotropic line energy E(theta) and de Wit-Koehler tension T(theta)
        lt_data = anisotropic_line_tension(n_pts=91, nu=0.34)
        ax_r, frame_r, fr_r = _make_plot_axes(
            self, center=(3.35, 0.36, 0.0), x_len=5.15, y_len=3.30,
            x_range=(0.0, 90.0, 45.0), y_range=(0.25, 2.25, 0.5),
            x_ticks=[(0, r"0^\circ"), (45, r"45^\circ"), (90, r"90^\circ")],
            y_ticks=[(0.5, "0.5"), (1.0, "1.0"), (1.5, "1.5"), (2.0, "2.0")],
        )
        xr_lab = MathTex(r"\theta\;\text{[deg]}\;(0^\circ\text{ screw},\;90^\circ\text{ edge})", font_size=25, color=self.ink()).next_to(fr_r, DOWN, buff=0.08).set_x(frame_r.get_center()[0])
        yr_lab = MathTex(r"\text{Normalized } E(\theta),\;\mathcal{T}(\theta)", font_size=26, color=self.ink()).next_to(frame_r, UP, buff=0.12)

        c_E = DashedVMobject(
            VMobject(color=self.accent(), stroke_width=3.2).set_points_as_corners(
                [ax_r.c2p(float(d), float(ev)) for d, ev in zip(lt_data["theta_deg"], lt_data["E"])]
            ),
            num_dashes=26,
        )
        c_T = VMobject(color=self.accent_alt(), stroke_width=4.2).set_points_as_corners(
            [ax_r.c2p(float(d), float(tv)) for d, tv in zip(lt_data["theta_deg"], lt_data["T"])]
        )
        screw_dot = Dot(ax_r.c2p(0.0, float(lt_data["T_screw"])), radius=0.085, color=self.highlight())
        leg_r = VGroup(
            _math_legend_entry(self, r"E(\theta)\;\text{(energy)}", self.accent(), font_size=25, dashed=True),
            _math_legend_entry(self, r"\mathcal{T}(\theta)=E+E''", self.accent_alt(), font_size=25, dashed=False),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to(ax_r.c2p(60.0, 1.92))

        # Bottom split equations (Peach-Koehler -> Line tension balance)
        eq_pk = VGroup(
            MathTex(r"\mathbf{f}_{\mathrm{PK}}", font_size=34, color=ManimColor("#4ADE80")),
            MathTex(r"=", font_size=34, color=self.ink()),
            MathTex(r"(\boldsymbol{\sigma}\cdot\mathbf{b})\times\boldsymbol{\xi}, \quad f_{\mathrm{glide}} = \tau_{\mathrm{rss}}\,b", font_size=33, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.26)

        eq_lt = VGroup(
            MathTex(r"f_{\mathrm{LT}}", font_size=34, color=self.accent_alt()),
            MathTex(r"=", font_size=34, color=self.ink()),
            MathTex(r"-\frac{\mathcal{T}(\theta)}{R}, \quad \mathcal{T}(\theta) = E(\theta) + \frac{\mathrm{d}^2 E}{\mathrm{d}\theta^2}", font_size=32, color=self.accent()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.26)

        # Beat 0 & 1: Headline + straight pinned segment with sigma, b, xi
        self.play_for_beat(0, FadeIn(headline), FadeIn(pin_l), FadeIn(pin_r), Create(seg_mob), FadeIn(b_lbl), total_beats=12, frac=1.00)
        self.play_for_beat(1, FadeIn(xi_arr), FadeIn(xi_lbl), total_beats=12, frac=1.00)

        # Beat 2 & 3: Peach-Koehler vector force equation
        self.play_for_beat(2, Write(eq_pk), total_beats=12, frac=1.00, max_anim_s=1.2)
        self.play_for_beat(3, Indicate(eq_pk, color=ManimColor("#4ADE80")), total_beats=12, frac=1.00)

        # Beat 4: Resolved shear glide force tau_rss * b
        self.play_for_beat(4, FadeOut(xi_arr), FadeOut(xi_lbl), FadeIn(pk_lbl), total_beats=12, frac=1.00)

        # Beat 5: Pinned segment bows up like a guitar string under outward PK drive arrows!
        self.play_for_beat(5, Transform(seg_mob, arc_mob), FadeIn(pk_arrows), total_beats=12, frac=1.00)

        # Beat 6 & 7: Show arc radius R + inward restoring line tension arrow f_LT = -T / R
        self.play_for_beat(6, Create(rad_line), FadeIn(rad_lbl), total_beats=12, frac=1.00)
        self.play_for_beat(7, FadeIn(lt_arr), FadeIn(lt_lbl), total_beats=12, frac=1.00)

        # Beat 8: Swap bottom equation cleanly -> anisotropic line tension T(theta)
        self.play_for_beat(8, FadeOut(eq_pk), total_beats=12, frac=0.30, max_anim_s=0.7)
        self.play_for_beat(8, Write(eq_lt), total_beats=12, frac=1.00, max_anim_s=1.1)

        # Beat 9 & 10: Reveal right E(theta) and T(theta) chart on b9, highlight stiff screw at 0 deg on b10!
        self.play_for_beat(9, FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), Create(c_E), Create(c_T), FadeIn(leg_r), total_beats=12, frac=1.00, max_anim_s=1.2)
        self.play_for_beat(10, FadeIn(screw_dot), Indicate(c_T, color=self.accent_alt(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Stage II (Scene 06)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(pin_l), FadeOut(pin_r), FadeOut(seg_mob), FadeOut(b_lbl),
            FadeOut(pk_arrows), FadeOut(pk_lbl), FadeOut(lt_arr), FadeOut(lt_lbl),
            FadeOut(rad_line), FadeOut(rad_lbl),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab), FadeOut(c_E), FadeOut(c_T), FadeOut(screw_dot), FadeOut(leg_r),
            FadeOut(eq_lt),
        )
