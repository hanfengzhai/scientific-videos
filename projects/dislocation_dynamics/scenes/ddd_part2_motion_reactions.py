"""Part II Manim scenes (s06 through s10): FCC Phonon Drag vs. BCC Kink Pairs,
3D Frank-Read Source Multiplication, Orowan Bypass / Edge Dipoles / Forest Junctions,
Screw Cross-Slip & Edge Vacancy Climb, and Nodal DDD Segments & Adaptive Remeshing."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from ddd_solvers import (
    _frame_axes,
    _make_cube_wireframe,
    _make_plot_axes,
    _math_legend_entry,
    _vec_arrow3d,
    adaptive_remesh_polyline,
    bcc_kink_pair_velocity,
    cross_slip_and_climb_rates,
    fcc_phonon_drag_velocity,
    frank_read_source_3d,
    nodal_force_and_kirchhoff,
    orowan_dipole_junction_physics,
)


# ---------------------------------------------------------------------------
# Scene 06: FCC Viscous Phonon Drag vs. BCC Thermal Kink-Pair Mobility (11 beats)
# ---------------------------------------------------------------------------

class FccDragVsBccKinksScene(SciVidScene):
    scene_id = "s06_fcc_drag_vs_bcc_kinks"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Create, DashedLine, DOWN, FadeIn, FadeOut, Indicate, LEFT,
            ManimColor, MathTex, RIGHT, Transform, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Phonon drag rules FCC while kinks rule BCC")
        headline.to_edge(UP, buff=0.34)

        # Left framed plot: FCC linear viscous drag approaching shear wave speed c_s
        # Unified temperature colors across BOTH panels: 150 K cyan, 300 K green, 500 K coral-red
        tau_fcc = np.linspace(0.0, 200.0, 100)
        fcc_150 = fcc_phonon_drag_velocity(tau_fcc, T_K=150.0)
        fcc_300 = fcc_phonon_drag_velocity(tau_fcc, T_K=300.0)
        fcc_500 = fcc_phonon_drag_velocity(tau_fcc, T_K=500.0)

        ax_l, frame_l, fr_l = _make_plot_axes(
            self, center=(-3.25, 0.35, 0.0), x_len=5.05, y_len=3.30,
            x_range=(0.0, 200.0, 100.0), y_range=(0.0, 2500.0, 1000.0),
            x_ticks=[(0, "0"), (100, "100"), (200, "200")],
            y_ticks=[(0, "0"), (1000, "1000"), (2000, "2000")],
        )
        xl_lab = MathTex(r"\tau\;\text{[MPa]}", font_size=26, color=self.ink()).next_to(fr_l, DOWN, buff=0.08).set_x(frame_l.get_center()[0])
        yl_lab = MathTex(r"v_{\mathrm{FCC}}\;\text{[m/s]}", font_size=26, color=self.accent()).next_to(frame_l, UP, buff=0.12)

        cs_line = DashedLine(ax_l.c2p(0.0, 2300.0), ax_l.c2p(200.0, 2300.0), color=ManimColor("#8FA4C2"), stroke_width=2.0)
        cs_tag = MathTex(r"c_s\;\text{(wave limit)}", font_size=25, color=ManimColor("#8FA4C2")).move_to(ax_l.c2p(66.0, 2080.0))

        def fcc_curve(res, col):
            return VMobject(color=col, stroke_width=3.8).set_points_as_corners(
                [ax_l.c2p(float(t), float(min(2450.0, v))) for t, v in zip(res["tau_MPa"], res["v_mps"])]
            )

        cf_150 = fcc_curve(fcc_150, self.accent())
        cf_300 = fcc_curve(fcc_300, ManimColor("#4ADE80"))
        cf_500 = fcc_curve(fcc_500, self.accent_alt())
        leg_l = VGroup(
            _math_legend_entry(self, r"150\,\mathrm{K}", self.accent(), font_size=25),
            _math_legend_entry(self, r"300\,\mathrm{K}", ManimColor("#4ADE80"), font_size=25),
            _math_legend_entry(self, r"500\,\mathrm{K}", self.accent_alt(), font_size=25),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.11).move_to(ax_l.c2p(154.0, 620.0))

        # Right framed plot: BCC thermally activated screw log10(v / [m/s]) vs stress tau
        tau_bcc = np.linspace(15.0, 400.0, 100)
        bcc_150 = bcc_kink_pair_velocity(tau_bcc, T_K=150.0)
        bcc_300 = bcc_kink_pair_velocity(tau_bcc, T_K=300.0)
        bcc_500 = bcc_kink_pair_velocity(tau_bcc, T_K=500.0)

        ax_r, frame_r, fr_r = _make_plot_axes(
            self, center=(3.35, 0.35, 0.0), x_len=5.05, y_len=3.30,
            x_range=(0.0, 400.0, 200.0), y_range=(-8.5, 3.6, 4.0),
            x_ticks=[(0, "0"), (200, "200"), (400, "400")],
            y_ticks=[(-8, "-8"), (-4, "-4"), (0, "0"), (3, "3")],
        )
        xr_lab = MathTex(r"\tau\;\text{[MPa]}", font_size=26, color=self.ink()).next_to(fr_r, DOWN, buff=0.08).set_x(frame_r.get_center()[0])
        yr_lab = MathTex(r"\log_{10}\!\left(v_{\mathrm{BCC}} / [\mathrm{m/s}]\right)", font_size=26, color=self.accent_alt()).next_to(frame_r, UP, buff=0.12)

        def bcc_curve(res, col):
            pts = [
                ax_r.c2p(float(t), float(np.clip(math.log10(max(1e-9, float(v))), -8.35, 3.45)))
                for t, v in zip(res["tau_MPa"], res["v_mps"])
            ]
            return VMobject(color=col, stroke_width=3.8).set_points_as_corners(pts)

        cb_150 = bcc_curve(bcc_150, self.accent())
        cb_300 = bcc_curve(bcc_300, ManimColor("#4ADE80"))
        cb_500 = bcc_curve(bcc_500, self.accent_alt())

        # Straight screw line morphing into a yellow kink-pair bulge inside bottom-right open region
        kink_flat_pts = [
            ax_r.c2p(215.0, -7.1), ax_r.c2p(265.0, -7.1),
            ax_r.c2p(280.0, -7.1), ax_r.c2p(335.0, -7.1),
            ax_r.c2p(350.0, -7.1), ax_r.c2p(390.0, -7.1),
        ]
        kink_pts = [
            ax_r.c2p(215.0, -7.1), ax_r.c2p(265.0, -7.1),
            ax_r.c2p(280.0, -5.8), ax_r.c2p(335.0, -5.8),
            ax_r.c2p(350.0, -7.1), ax_r.c2p(390.0, -7.1),
        ]
        kink_mob = VMobject(color=self.highlight(), stroke_width=3.6).set_points_as_corners(kink_flat_pts)
        kink_bulge = VMobject(color=self.highlight(), stroke_width=3.6).set_points_as_corners(kink_pts)
        kink_lbl = MathTex(r"\text{Kink pair}", font_size=25, color=self.highlight()).move_to(ax_r.c2p(305.0, -4.6))

        leg_r = VGroup(
            _math_legend_entry(self, r"500\,\mathrm{K}", self.accent_alt(), font_size=25),
            _math_legend_entry(self, r"300\,\mathrm{K}", ManimColor("#4ADE80"), font_size=25),
            _math_legend_entry(self, r"150\,\mathrm{K}", self.accent(), font_size=25),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.10).move_to(ax_r.c2p(68.0, 1.80))

        # Bottom split equations (FCC drag -> BCC Arrhenius kink pairs)
        eq_fcc = VGroup(
            MathTex(r"v_{\mathrm{FCC}}", font_size=34, color=ManimColor("#4ADE80")),
            MathTex(r"=", font_size=34, color=self.ink()),
            MathTex(r"\frac{\tau b}{B(T)} < c_s, \quad B(T) \propto T", font_size=34, color=self.accent()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.26)

        eq_bcc = VGroup(
            MathTex(r"v_{\mathrm{BCC}}", font_size=34, color=self.accent_alt()),
            MathTex(r"=", font_size=34, color=self.ink()),
            MathTex(r"v_0\exp\!\left(-\frac{\Delta G(\tau)}{k_B T}\right)", font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.26)

        # Beat 0 & 1: Headline + FCC overdamped drag frame
        self.play_for_beat(0, FadeIn(headline), total_beats=11, frac=1.00)
        self.play_for_beat(1, FadeIn(fr_l), FadeIn(xl_lab), FadeIn(yl_lab), total_beats=11, frac=1.00)

        # Beat 2 & 3: Wide-core FCC glide curve (300 K) + linear phonon drag law eq_fcc
        self.play_for_beat(2, Create(cf_300), FadeIn(leg_l[1]), total_beats=11, frac=1.00, max_anim_s=1.2)
        self.play_for_beat(3, Write(eq_fcc), total_beats=11, frac=1.00, max_anim_s=1.1)

        # Beat 4 & 5: Elastic shear wave speed limit c_s + mild T shift (150 K cyan and 500 K red)
        self.play_for_beat(4, Create(cs_line), FadeIn(cs_tag), total_beats=11, frac=1.00)
        self.play_for_beat(5, Create(cf_150), FadeIn(leg_l[0]), Create(cf_500), FadeIn(leg_l[2]), total_beats=11, frac=1.00, max_anim_s=1.2)

        # Beat 6 & 7: Right BCC chart + straight screw locked in Peierls valley
        self.play_for_beat(6, FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), total_beats=11, frac=1.00)
        self.play_for_beat(7, FadeOut(eq_fcc), Create(kink_mob), total_beats=11, frac=1.00)

        # Beat 8: Kink pair bows out + BCC Arrhenius law eq_bcc + all 3 temperature curves (500/300/150 K)
        self.play_for_beat(
            8, Write(eq_bcc), Transform(kink_mob, kink_bulge), FadeIn(kink_lbl),
            Create(cb_500), FadeIn(leg_r[0]), Create(cb_300), FadeIn(leg_r[1]),
            Create(cb_150), FadeIn(leg_r[2]),
            total_beats=11, frac=0.72, max_anim_s=1.2,
        )
        self.play_for_beat(8, total_beats=11, frac=1.00)

        # Beat 9: Highlight cold 150 K freeze-out curve and Arrhenius exponential
        self.play_for_beat(
            9, Indicate(cb_150, color=self.accent(), scale_factor=1.0),
            Indicate(eq_bcc, color=self.highlight()),
            total_beats=11, frac=1.00,
        )

        # Beat 10: Fade out into 3D Frank-Read source (Scene 07)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_l), FadeOut(xl_lab), FadeOut(yl_lab),
            FadeOut(cs_line), FadeOut(cs_tag), FadeOut(cf_150), FadeOut(cf_300), FadeOut(cf_500), FadeOut(leg_l),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab),
            FadeOut(cb_150), FadeOut(cb_300), FadeOut(cb_500), FadeOut(leg_r),
            FadeOut(kink_mob), FadeOut(kink_lbl), FadeOut(eq_bcc),
        )


# ---------------------------------------------------------------------------
# Scene 07: Iconic 3D Frank-Read Source Bow-Out, Pinch-Off & Reset (12 beats)
# ---------------------------------------------------------------------------

class FrankReadSource3DScene(SciVid3DScene):
    scene_id = "s07_frank_read_source_3d"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            Create, DEGREES, Dot3D, DOWN, FadeIn, FadeOut, Indicate, Line,
            ManimColor, MathTex, OUT, Polygon, RIGHT, Transform,
            UP, VGroup, VMobject,
        )

        # Static oblique orientation keeping pins widely separated horizontally throughout orbit
        self.set_camera_orientation(phi=58 * DEGREES, theta=-54 * DEGREES)

        headline = self.make_text("Pinned arcs bow past semicircles to emit loops")
        headline.to_edge(UP, buff=0.34)

        screen_shift = 3.00
        screen_y = 0.06
        rot0 = self.camera.generate_rotation_matrix()
        center_v = rot0.T @ np.array([-screen_shift, screen_y, 0.0])
        cx, cy, cz = float(center_v[0]), float(center_v[1]), float(center_v[2])
        side = 3.00
        half = 0.5 * side
        cube_center = center_v.copy()
        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.40)
        cube.set_shade_in_3d(False)

        tilt = 0.34
        ct, st = math.cos(tilt), math.sin(tilt)
        span = 0.90 * half
        slip_plane = Polygon(
            cube_center + np.array([-span, -span * ct, -span * st]),
            cube_center + np.array([span, -span * ct, -span * st]),
            cube_center + np.array([span, span * ct, span * st]),
            cube_center + np.array([-span, span * ct, span * st]),
            fill_color=self.accent(), fill_opacity=0.14,
            stroke_color=self.accent(), stroke_width=1.3, stroke_opacity=0.52,
        )
        slip_plane.set_shade_in_3d(False)

        # Compute exact 3D Frank-Read source evolution geometry
        fr_center = (cx, cy - 0.10 * ct, cz - 0.10 * st)
        fr = frank_read_source_3d(L=1.20, plane_tilt_rad=tilt, center=fr_center, n_pts=72)
        pin_l = Dot3D(point=fr["pin_left"], radius=0.095, color=self.highlight())
        pin_r = Dot3D(point=fr["pin_right"], radius=0.095, color=self.highlight())

        def make_curve(pts, col, sw=5.4):
            m = VMobject(color=col, stroke_width=sw)
            m.set_points_as_corners([np.asarray(p, dtype=float) for p in pts])
            m.set_shade_in_3d(False)
            return m

        line_cur = make_curve(fr["stage_straight"], self.accent(), sw=5.4)
        line_sub = make_curve(fr["stage_subcritical"], self.accent(), sw=5.4)
        line_semi = make_curve(fr["stage_semicircle"], self.highlight(), sw=5.6)
        line_kid = make_curve(fr["stage_kidney"], self.accent_alt(), sw=5.6)
        loop_out = make_curve(fr["emitted_loop"], ManimColor("#4ADE80"), sw=5.4)
        seg_reset = make_curve(fr["reset_segment"], self.accent(), sw=5.4)
        # Second-cycle gentle forward bow showing reset segment ready to fire again
        half_L = 0.5 * fr["L"]
        rx_b = np.linspace(-half_L, half_L, 72)
        ry_b = 0.42 * half_L * np.sin(math.pi * (rx_b + half_L) / fr["L"])
        reset_bow_pts = np.column_stack([fr_center[0] + rx_b, fr_center[1] + ry_b * ct, fr_center[2] + ry_b * st])
        seg_reset_bow = make_curve(reset_bow_pts, self.accent(), sw=5.4)

        # Resolved shear drive arrow during bowing stages (Beats 1..8)
        tau_arr = _vec_arrow3d(
            cube_center + np.array([0.0, -0.82 * ct, -0.82 * st]),
            cube_center + np.array([0.0, -0.22 * ct, -0.22 * st]),
            color=ManimColor("#4ADE80"), stroke_width=4.6,
        )
        # Clean outward expansion arrows on the emitted outer green loop at Step 4 (replacing inward arrow)
        y_unit = np.array([0.0, ct, st])
        fc_v = np.array(fr_center)
        exp_arr_top = _vec_arrow3d(
            fc_v + (1.06 * y_unit),
            fc_v + (1.42 * y_unit),
            color=ManimColor("#4ADE80"), stroke_width=4.4, tip_len=0.16, tip_r=0.06,
        )
        exp_arr_bot = _vec_arrow3d(
            fc_v - (0.72 * y_unit),
            fc_v - (1.08 * y_unit),
            color=ManimColor("#4ADE80"), stroke_width=4.4, tip_len=0.16, tip_r=0.06,
        )
        for arr in (tau_arr, exp_arr_top, exp_arr_bot):
            for seg in arr:
                seg.set_shade_in_3d(False)

        # Right fixed-in-frame HUD (strict separation: stroke_hud vs text_hud)
        eq_R = VGroup(
            MathTex(r"R", font_size=36, color=self.accent()),
            MathTex(r"=", font_size=36, color=self.ink()),
            MathTex(r"\frac{\mathcal{T}}{\tau b}", font_size=36, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).move_to([3.55, 2.02, 0.0])

        sw_1 = Line([1.72, 1.02, 0.0], [2.22, 1.02, 0.0], color=self.accent(), stroke_width=4.6)
        tx_1 = MathTex(r"1.\;\text{Subcritical bow }(\tau < \tau_c)", font_size=26, color=self.accent()).next_to(sw_1, RIGHT, buff=0.14)

        sw_2 = Line([1.72, 0.34, 0.0], [2.22, 0.34, 0.0], color=self.highlight(), stroke_width=4.6)
        tx_2 = MathTex(r"2.\;\text{Semicircle }(R = L/2)", font_size=26, color=self.highlight()).next_to(sw_2, RIGHT, buff=0.14)

        sw_3 = Line([1.72, -0.34, 0.0], [2.22, -0.34, 0.0], color=self.accent_alt(), stroke_width=4.6)
        tx_3 = MathTex(r"3.\;\text{Kidney wrap-around}", font_size=26, color=self.accent_alt()).next_to(sw_3, RIGHT, buff=0.14)

        sw_4 = Line([1.72, -1.02, 0.0], [2.22, -1.02, 0.0], color=ManimColor("#4ADE80"), stroke_width=4.6)
        tx_4 = MathTex(r"4.\;\text{Pinch-off loop + reset}", font_size=26, color=ManimColor("#4ADE80")).next_to(sw_4, RIGHT, buff=0.14)

        eq_tc = VGroup(
            MathTex(r"\tau_c", font_size=36, color=self.highlight()),
            MathTex(r"=", font_size=36, color=self.ink()),
            MathTex(r"\frac{2\mathcal{T}}{b L} \approx \frac{\mu b}{L}", font_size=36, color=ManimColor("#4ADE80")),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.30)

        stroke_hud = [sw_1, sw_2, sw_3, sw_4]
        text_hud = [headline, eq_R, tx_1, tx_2, tx_3, tx_4, eq_tc]
        self.add_fixed_in_frame_mobjects(*stroke_hud, *text_hud)
        for m in stroke_hud:
            m.set_fill(opacity=0.0)
            m.set_stroke(opacity=0.0)
        for m in text_hud:
            m.set_opacity(0.0)

        spin_objs = [
            cube, slip_plane, pin_l, pin_r, line_cur, line_sub, line_semi,
            line_kid, loop_out, seg_reset, seg_reset_bow, tau_arr, exp_arr_top, exp_arr_bot,
        ]
        spin_active = [True]

        def _spin_3d(dt):
            if spin_active[0] and dt > 0.0:
                ang = 0.022 * dt
                for mobj in spin_objs:
                    mobj.rotate(ang, axis=OUT, about_point=center_v)

        self.add_updater(_spin_3d)
        self._ambient_active = True

        # Beat 0 & 1: Headline + 1:1:1 crystal cube + slip plane + pinned straight segment
        spin_active[0] = False
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(cube), FadeIn(slip_plane), total_beats=12, frac=0.45, max_anim_s=1.2)
        spin_active[0] = True
        self.play_for_beat(0, total_beats=12, frac=1.00)

        spin_active[0] = False
        self.play_for_beat(1, FadeIn(pin_l), FadeIn(pin_r), Create(line_cur), FadeIn(tau_arr), total_beats=12, frac=0.50, max_anim_s=1.2)
        spin_active[0] = True
        self.play_for_beat(1, total_beats=12, frac=1.00)

        # Beat 2 & 3: Subcritical bowing R = T / (tau b)
        self.play_for_beat(2, eq_R.animate.set_opacity(1.0), sw_1.animate.set_stroke(opacity=1.0), tx_1.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        spin_active[0] = False
        self.play_for_beat(3, Transform(line_cur, line_sub), total_beats=12, frac=0.55, max_anim_s=1.2)
        spin_active[0] = True
        self.play_for_beat(3, total_beats=12, frac=1.00)

        # Beat 4 & 5: Critical semicircle R = L/2 at tau_c ~ mu b / L!
        spin_active[0] = False
        self.play_for_beat(
            4, Transform(line_cur, line_semi),
            sw_2.animate.set_stroke(opacity=1.0), tx_2.animate.set_opacity(1.0),
            total_beats=12, frac=0.55, max_anim_s=1.2,
        )
        spin_active[0] = True
        self.play_for_beat(4, total_beats=12, frac=1.00)
        self.play_for_beat(5, eq_tc.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 6: Highlight inverse span scaling tau_c ~ 1/L
        self.play_for_beat(6, Indicate(eq_tc, color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 7 & 8: Instability past tau_c -> supercritical kidney wrap-around behind gold pins!
        self.play_for_beat(7, Indicate(tx_2, color=self.highlight()), total_beats=12, frac=1.00)
        spin_active[0] = False
        self.play_for_beat(
            8, Transform(line_cur, line_kid),
            sw_3.animate.set_stroke(opacity=1.0), tx_3.animate.set_opacity(1.0),
            total_beats=12, frac=0.55, max_anim_s=1.2,
        )
        spin_active[0] = True
        self.play_for_beat(8, total_beats=12, frac=1.00)

        # Beat 9: Pinch-off emits outer green loop with outward expansion arrows + regenerated inner pin-to-pin segment!
        spin_active[0] = False
        self.play_for_beat(
            9, Transform(line_cur, loop_out), FadeOut(tau_arr),
            FadeIn(exp_arr_top), FadeIn(exp_arr_bot), Create(seg_reset),
            sw_4.animate.set_stroke(opacity=1.0), tx_4.animate.set_opacity(1.0),
            total_beats=12, frac=0.60, max_anim_s=1.2,
        )
        spin_active[0] = True
        self.play_for_beat(9, total_beats=12, frac=1.00)

        # Beat 10: Fresh inner segment bows gently ready to fire the next loop cycle
        spin_active[0] = False
        self.play_for_beat(10, Transform(seg_reset, seg_reset_bow), Indicate(tx_4, color=ManimColor("#4ADE80")), total_beats=12, frac=0.55, max_anim_s=1.2)
        spin_active[0] = True
        self.play_for_beat(10, total_beats=12, frac=1.00)

        # Beat 11: Smooth continuous 3D orbit through bridge beat before teardown
        hold_until = self.cue_seconds() - 0.87
        if hold_until > self._used_s + 0.05:
            self.play_to(hold_until)
        spin_active[0] = False
        self.remove_updater(_spin_3d)
        self._ambient_active = False
        self.fade_out_at_end(
            FadeOut(cube), FadeOut(slip_plane), FadeOut(pin_l), FadeOut(pin_r),
            FadeOut(line_cur), FadeOut(seg_reset), FadeOut(exp_arr_top), FadeOut(exp_arr_bot),
            *[m.animate.set_stroke(opacity=0.0) for m in stroke_hud],
            *[m.animate.set_opacity(0.0) for m in text_hud],
        )


# ---------------------------------------------------------------------------
# Scene 08: Orowan Precipitate Bypass, Edge Dipoles & Forest Junctions (11 beats)
# ---------------------------------------------------------------------------

class OrowanDipolesJunctionsScene(SciVidScene):
    scene_id = "s08_orowan_dipoles_junctions"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Arrow, Circle, Create, DashedLine, Dot, DOWN, FadeIn, FadeOut,
            Indicate, Line, ManimColor, MathTex, Rectangle, RIGHT, UP, VGroup,
            VMobject, Write,
        )

        headline = self.make_text("Particles, dipoles, and forest junctions block dislocation glide")
        headline.to_edge(UP, buff=0.34)

        phys = orowan_dipole_junction_physics()
        _ = phys["reactions"]["lomer_cottrell"]["frank_favorable"]

        # Three clean framed side-by-side physics panels
        box_w, box_h = 3.85, 3.65
        panel_xs = [-4.35, 0.0, 4.35]
        py = 0.28

        boxes = [
            Rectangle(width=box_w, height=box_h, color=self.ink(), stroke_width=2.0, fill_color=ManimColor("#141B27"), fill_opacity=0.90).move_to([px, py, 0.0])
            for px in panel_xs
        ]
        # Identical MathTex font_size and shared cap-line top alignment so all three baselines align to 0 px
        titles = [
            MathTex(r"\text{Orowan Bypass}", font_size=28, color=self.accent()),
            MathTex(r"\text{Edge Dipole }(45^\circ)", font_size=28, color=self.highlight()),
            MathTex(r"\text{Lomer-Cottrell Lock}", font_size=28, color=self.accent_alt()),
        ]
        top_y = boxes[0].get_top()[1] + 0.44
        for t_m, box in zip(titles, boxes):
            t_m.move_to([box.get_center()[0], top_y, 0.0], aligned_edge=UP)

        # Panel 1: Orowan precipitates (diameter D, spacing L) + bowing dislocation + residual Orowan loops
        p1_l = Circle(radius=0.34, color=self.highlight(), fill_color=self.highlight(), fill_opacity=0.35, stroke_width=2.4).move_to([panel_xs[0] - 0.92, py - 0.10, 0.0])
        p1_r = Circle(radius=0.34, color=self.highlight(), fill_color=self.highlight(), fill_opacity=0.35, stroke_width=2.4).move_to([panel_xs[0] + 0.92, py - 0.10, 0.0])
        oro_ring_l = Circle(radius=0.45, color=ManimColor("#4ADE80"), stroke_width=3.2).move_to(p1_l.get_center())
        oro_ring_r = Circle(radius=0.45, color=ManimColor("#4ADE80"), stroke_width=3.2).move_to(p1_r.get_center())
        xs_o = np.linspace(-1.72, 1.72, 60)
        bow_o = VMobject(color=self.accent(), stroke_width=4.0).set_points_as_corners([
            [panel_xs[0] + float(xv), py + 0.72 + 0.36 * math.cos(math.pi * xv / 0.92) ** 2, 0.0]
            for xv in xs_o
        ])
        eq_p1 = MathTex(r"\Delta\tau_{\mathrm{Or}} = \frac{\mu b}{L - D}", font_size=26, color=self.accent()).move_to([panel_xs[0], py - 1.32, 0.0])

        # Panel 2: Opposite-sign edge dipole locked at 45 deg across height h
        sp_top = DashedLine([panel_xs[1] - 1.55, py + 0.55, 0.0], [panel_xs[1] + 1.55, py + 0.55, 0.0], color=ManimColor("#6A7D9B"), stroke_width=1.6)
        sp_bot = DashedLine([panel_xs[1] - 1.55, py - 0.35, 0.0], [panel_xs[1] + 1.55, py - 0.35, 0.0], color=ManimColor("#6A7D9B"), stroke_width=1.6)
        # Positive edge inverted-T at (-0.45, +0.55), negative edge T at (+0.45, -0.35)
        pos_edge = VGroup(
            Line([panel_xs[1] - 0.70, py + 0.55, 0.0], [panel_xs[1] - 0.20, py + 0.55, 0.0], color=self.accent(), stroke_width=4.2),
            Line([panel_xs[1] - 0.45, py + 0.55, 0.0], [panel_xs[1] - 0.45, py + 0.95, 0.0], color=self.accent(), stroke_width=4.2),
        )
        neg_edge = VGroup(
            Line([panel_xs[1] + 0.20, py - 0.35, 0.0], [panel_xs[1] + 0.70, py - 0.35, 0.0], color=self.accent_alt(), stroke_width=4.2),
            Line([panel_xs[1] + 0.45, py - 0.35, 0.0], [panel_xs[1] + 0.45, py - 0.75, 0.0], color=self.accent_alt(), stroke_width=4.2),
        )
        dip_diag = DashedLine([panel_xs[1] - 0.45, py + 0.55, 0.0], [panel_xs[1] + 0.45, py - 0.35, 0.0], color=self.highlight(), stroke_width=2.6)
        h_lbl = MathTex(r"h,\;45^\circ", font_size=26, color=self.highlight()).move_to([panel_xs[1] + 0.95, py + 0.12, 0.0])
        eq_p2 = MathTex(r"\tau_{\mathrm{pass}} = \frac{\mu b}{8\pi(1-\nu)h}", font_size=26, color=self.highlight()).move_to([panel_xs[1], py - 1.32, 0.0])

        # Panel 3: Two intersecting FCC lines zipping into a sessile Lomer-Cottrell junction
        j_l = np.array([panel_xs[2] - 0.58, py + 0.15, 0.0])
        j_r = np.array([panel_xs[2] + 0.58, py + 0.15, 0.0])
        arm1 = Line([panel_xs[2] - 1.48, py + 1.15, 0.0], j_l, color=self.accent(), stroke_width=4.0)
        arm2 = Line([panel_xs[2] - 1.48, py - 0.85, 0.0], j_l, color=ManimColor("#4ADE80"), stroke_width=4.0)
        arm3 = Line(j_r, [panel_xs[2] + 1.48, py + 1.15, 0.0], color=ManimColor("#4ADE80"), stroke_width=4.0)
        arm4 = Line(j_r, [panel_xs[2] + 1.48, py - 0.85, 0.0], color=self.accent(), stroke_width=4.0)
        junc_seg = Line(j_l, j_r, color=self.accent_alt(), stroke_width=6.4)
        jn_dots = VGroup(Dot(j_l, radius=0.085, color=self.highlight()), Dot(j_r, radius=0.085, color=self.highlight()))
        j_lbl = MathTex(r"\mathbf{b}_3 = \mathbf{b}_1 + \mathbf{b}_2", font_size=26, color=self.accent_alt()).move_to([panel_xs[2], py + 0.62, 0.0])
        eq_p3 = MathTex(r"b_3^2 < b_1^2 + b_2^2\;\text{(sessile)}", font_size=26, color=self.accent_alt()).move_to([panel_xs[2], py - 1.32, 0.0])

        # Bottom summary equation (Frank energy criterion & strengthening)
        eq_bot = MathTex(
            r"\Delta\tau_{\mathrm{Or}} = \frac{\mu b}{L - D}, \qquad \tau_{\mathrm{pass}} = \frac{\mu b}{8\pi(1-\nu)h}, \qquad b_3^2 < b_1^2 + b_2^2",
            font_size=28, color=self.ink(),
        ).to_edge(DOWN, buff=0.28)

        # Beat 0: Headline + three empty panel frames
        self.play_for_beat(0, FadeIn(headline), FadeIn(boxes[0]), FadeIn(boxes[1]), FadeIn(boxes[2]), total_beats=11, frac=1.00)

        # Beat 1 & 2: Orowan precipitates + bowing line + bypass threshold
        self.play_for_beat(1, FadeIn(titles[0]), FadeIn(p1_l), FadeIn(p1_r), total_beats=11, frac=1.00)
        self.play_for_beat(2, Create(bow_o), Write(eq_p1), total_beats=11, frac=1.00)

        # Beat 3: Residual closed Orowan rings left around particles
        self.play_for_beat(3, Create(oro_ring_l), Create(oro_ring_r), total_beats=11, frac=1.00)

        # Beat 4 & 5: Middle panel opposite-sign edge dipole locking at 45 deg
        self.play_for_beat(4, FadeIn(titles[1]), Create(sp_top), Create(sp_bot), FadeIn(pos_edge), FadeIn(neg_edge), total_beats=11, frac=1.00)
        self.play_for_beat(5, Create(dip_diag), FadeIn(h_lbl), Write(eq_p2), total_beats=11, frac=1.00)

        # Beat 6 & 7: Right panel intersecting FCC forest lines zipping into Lomer-Cottrell junction
        self.play_for_beat(6, FadeIn(titles[2]), Create(arm1), Create(arm2), Create(arm3), Create(arm4), total_beats=11, frac=1.00)
        self.play_for_beat(7, Create(junc_seg), FadeIn(jn_dots), FadeIn(j_lbl), Write(eq_p3), total_beats=11, frac=1.00)

        # Beat 8 & 9: Emphasize sessile lock + show full combined obstacle law at bottom
        self.play_for_beat(8, Indicate(junc_seg, color=self.highlight(), scale_factor=1.0), total_beats=11, frac=1.00)
        self.play_for_beat(9, Write(eq_bot), total_beats=11, frac=1.00)

        # Beat 10: Fade out into Scene 09 (Cross-Slip & Climb)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(boxes[0]), FadeOut(boxes[1]), FadeOut(boxes[2]),
            FadeOut(titles[0]), FadeOut(titles[1]), FadeOut(titles[2]),
            FadeOut(p1_l), FadeOut(p1_r), FadeOut(oro_ring_l), FadeOut(oro_ring_r), FadeOut(bow_o), FadeOut(eq_p1),
            FadeOut(sp_top), FadeOut(sp_bot), FadeOut(pos_edge), FadeOut(neg_edge), FadeOut(dip_diag), FadeOut(h_lbl), FadeOut(eq_p2),
            FadeOut(arm1), FadeOut(arm2), FadeOut(arm3), FadeOut(arm4), FadeOut(junc_seg), FadeOut(jn_dots), FadeOut(j_lbl), FadeOut(eq_p3),
            FadeOut(eq_bot),
        )


# ---------------------------------------------------------------------------
# Scene 09: Screw Cross-Slip & High-Temperature Edge Vacancy Climb (11 beats)
# ---------------------------------------------------------------------------

class CrossSlipAndClimbScene(SciVidScene):
    scene_id = "s09_cross_slip_and_climb"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Arrow, Circle, Create, DashedLine, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, Line, ManimColor, MathTex, Polygon, RIGHT, UP,
            VGroup, VMobject, Write,
        )

        headline = self.make_text("Screws switch planes while edges climb via vacancies")
        headline.to_edge(UP, buff=0.34)

        rates = cross_slip_and_climb_rates()

        # Left top: Screw cross-slip schematic across intersecting {111} planes
        p_prim = Polygon([-5.65, 0.85, 0.0], [-1.05, 0.85, 0.0], [-1.55, 1.80, 0.0], [-6.15, 1.80, 0.0],
                         fill_color=self.accent(), fill_opacity=0.14, stroke_color=self.accent(), stroke_width=1.6)
        p_cross = Polygon([-4.15, 1.32, 0.0], [-1.35, 1.32, 0.0], [-0.85, 2.35, 0.0], [-3.65, 2.35, 0.0],
                          fill_color=ManimColor("#4ADE80"), fill_opacity=0.14, stroke_color=ManimColor("#4ADE80"), stroke_width=1.6)
        screw_line = Line([-5.15, 1.32, 0.0], [-1.60, 1.32, 0.0], color=self.highlight(), stroke_width=4.6)
        cs_bow = VMobject(color=ManimColor("#4ADE80"), stroke_width=4.4).set_points_as_corners([
            [-3.85, 1.32, 0.0], [-3.20, 1.98, 0.0], [-2.40, 2.02, 0.0], [-1.90, 1.32, 0.0],
        ])
        cs_tag = MathTex(r"\text{Screw cross-slip }(\mathbf{b}\parallel\boldsymbol{\xi})", font_size=26, color=ManimColor("#4ADE80")).move_to([-3.35, 2.74, 0.0])

        # Left bottom: Framed cross-slip log-rate vs stacking fault energy gamma_sf
        ax_l, frame_l, fr_l = _make_plot_axes(
            self, center=(-3.35, -0.80, 0.0), x_len=4.90, y_len=1.95,
            x_range=(15.0, 180.0, 55.0), y_range=(-26.0, -3.0, 8.0),
            x_ticks=[(50, "50"), (100, "100"), (150, "150")],
            y_ticks=[(-25, "-25"), (-15, "-15"), (-5, "-5")],
        )
        xl_lab = MathTex(r"\gamma_{\mathrm{sf}}\;\text{[mJ/m}^2\text{]}", font_size=25, color=self.ink()).next_to(fr_l, DOWN, buff=0.06).set_x(frame_l.get_center()[0])
        yl_lab = MathTex(r"\log_{10}\nu_{\mathrm{cs}}", font_size=25, color=ManimColor("#4ADE80")).next_to(frame_l, UP, buff=0.08)
        c_cs = VMobject(color=ManimColor("#4ADE80"), stroke_width=3.8).set_points_as_corners([
            ax_l.c2p(float(g), float(np.clip(math.log10(max(1e-26, float(r))), -25.6, -3.4)))
            for g, r in zip(rates["gamma_sf"], rates["nu_cs_rel"])
        ])
        al_tag = MathTex(r"\text{Al (easy)}", font_size=25, color=ManimColor("#4ADE80")).move_to(ax_l.c2p(142.0, -9.5))
        ag_tag = MathTex(r"\text{Ag (hard)}", font_size=25, color=self.accent_alt()).move_to(ax_l.c2p(56.0, -21.2))

        # Right top: Edge dislocation absorbing diffusing vacancies (arrow starts cleanly right of vac2, zero overlap)
        climb_sp = DashedLine([0.95, 1.25, 0.0], [5.65, 1.25, 0.0], color=ManimColor("#6A7D9B"), stroke_width=1.8)
        eh_plane = Line([3.30, 1.25, 0.0], [3.30, 2.18, 0.0], color=self.accent_alt(), stroke_width=5.2)
        eh_foot = Line([2.95, 1.25, 0.0], [3.65, 1.25, 0.0], color=self.accent_alt(), stroke_width=4.4)
        climb_arr = Arrow([3.88, 1.25, 0.0], [3.88, 2.12, 0.0], buff=0.0, color=self.highlight(), stroke_width=3.8)
        vac1 = Circle(radius=0.11, color=self.accent(), stroke_width=2.6, fill_opacity=0.0).move_to([1.92, 1.54, 0.0])
        vac2 = Circle(radius=0.11, color=self.accent(), stroke_width=2.6, fill_opacity=0.0).move_to([2.44, 1.42, 0.0])
        vac_arr = Arrow([2.60, 1.39, 0.0], [3.16, 1.33, 0.0], buff=0.0, color=self.accent(), stroke_width=3.0, max_tip_length_to_length_ratio=0.35)
        cl_tag = MathTex(r"\text{Edge vacancy climb }(\perp\text{glide})", font_size=26, color=self.accent_alt()).move_to([3.30, 2.74, 0.0])

        # Right bottom: Framed climb log-rate vs temperature T
        ax_r, frame_r, fr_r = _make_plot_axes(
            self, center=(3.35, -0.80, 0.0), x_len=4.90, y_len=1.95,
            x_range=(300.0, 1100.0, 300.0), y_range=(-34.0, -7.0, 10.0),
            x_ticks=[(400, "400"), (700, "700"), (1000, "1000")],
            y_ticks=[(-30, "-30"), (-20, "-20"), (-10, "-10")],
        )
        xr_lab = MathTex(r"T\;\text{[K]}", font_size=25, color=self.ink()).next_to(fr_r, DOWN, buff=0.06).set_x(frame_r.get_center()[0])
        yr_lab = MathTex(r"\log_{10} v_{\mathrm{climb}}", font_size=25, color=self.accent_alt()).next_to(frame_r, UP, buff=0.08)
        c_cl = VMobject(color=self.accent_alt(), stroke_width=3.8).set_points_as_corners([
            ax_r.c2p(float(t), float(np.clip(math.log10(max(1e-34, float(v))), -33.5, -7.5)))
            for t, v in zip(rates["T_K"], rates["v_climb_rel"])
        ])
        creep_tag = MathTex(r"\text{High-}T\text{ creep}", font_size=25, color=self.highlight()).move_to(ax_r.c2p(865.0, -16.5))

        # Bottom split equations (Cross-slip -> Climb potential)
        eq_cs = VGroup(
            MathTex(r"\nu_{\mathrm{cs}}", font_size=34, color=ManimColor("#4ADE80")),
            MathTex(r"\propto", font_size=34, color=self.ink()),
            MathTex(r"\exp\!\left(-\frac{\Delta H_{\mathrm{cs}}}{k_B T}\right)", font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.24)

        eq_cl = VGroup(
            MathTex(r"\Delta\mu", font_size=33, color=self.accent_alt()),
            MathTex(r"=", font_size=33, color=self.ink()),
            MathTex(r"k_B T\ln\!\left(\frac{c_v}{c_v^{\mathrm{eq}}}\right) + \frac{f_c\Omega}{b}", font_size=33, color=self.accent()),
        ).arrange(RIGHT, buff=0.20).to_edge(DOWN, buff=0.24)

        # Beat 0 & 1: Headline + primary slip plane + screw dislocation line
        self.play_for_beat(0, FadeIn(headline), FadeIn(p_prim), Create(screw_line), FadeIn(cs_tag), total_beats=11, frac=1.00)
        self.play_for_beat(1, FadeIn(p_cross), total_beats=11, frac=1.00)

        # Beat 2 & 3: Constrict partials and bow onto cross-slip plane + Friedel-Escaig equation
        self.play_for_beat(2, Create(cs_bow), total_beats=11, frac=1.00)
        self.play_for_beat(3, Write(eq_cs), total_beats=11, frac=1.00, max_anim_s=1.1)

        # Beat 4: Left cross-slip rate chart showing Al (high SFE, easy) vs Ag (low SFE, hard)
        self.play_for_beat(4, FadeIn(fr_l), FadeIn(xl_lab), FadeIn(yl_lab), Create(c_cs), FadeIn(al_tag), FadeIn(ag_tag), total_beats=11, frac=1.00, max_anim_s=1.2)

        # Beat 5 & 6: Right edge dislocation locked on glide plane + diffusing vacancies
        self.play_for_beat(5, Create(climb_sp), Create(eh_plane), Create(eh_foot), FadeIn(cl_tag), total_beats=11, frac=1.00)
        self.play_for_beat(6, FadeIn(vac1), FadeIn(vac2), FadeIn(vac_arr), total_beats=11, frac=1.00)

        # Beat 7: Edge core climbs upward perpendicular to glide plane & clear eq_cs cleanly before Beat 8
        self.play_for_beat(7, FadeIn(climb_arr), eh_plane.animate.shift(UP * 0.25), eh_foot.animate.shift(UP * 0.25), total_beats=11, frac=0.72, max_anim_s=1.1)
        self.play_for_beat(7, FadeOut(eq_cs), total_beats=11, frac=1.00, max_anim_s=0.6)

        # Beat 8: Fast Write(eq_cl) finishing WELL BEFORE hero capture + reveal thermal climb chart!
        self.play_for_beat(8, Write(eq_cl), total_beats=11, frac=0.42, max_anim_s=1.0)
        self.play_for_beat(8, FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), Create(c_cl), total_beats=11, frac=0.88, max_anim_s=1.0)
        self.play_for_beat(8, total_beats=11, frac=1.00)

        # Beat 9: Highlight mechanical climb term & high-T creep curve
        self.play_for_beat(9, FadeIn(creep_tag), Indicate(eq_cl, color=self.accent()), Indicate(c_cl, color=self.accent_alt(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 10: Smooth fade out into Stage III (Scene 10)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(p_prim), FadeOut(p_cross), FadeOut(screw_line), FadeOut(cs_bow), FadeOut(cs_tag),
            FadeOut(fr_l), FadeOut(xl_lab), FadeOut(yl_lab), FadeOut(c_cs), FadeOut(al_tag), FadeOut(ag_tag),
            FadeOut(climb_sp), FadeOut(eh_plane), FadeOut(eh_foot), FadeOut(climb_arr),
            FadeOut(vac1), FadeOut(vac2), FadeOut(vac_arr), FadeOut(cl_tag),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab), FadeOut(c_cl), FadeOut(creep_tag),
            FadeOut(eq_cl),
        )


# ---------------------------------------------------------------------------
# Scene 10: Nodal DDD Segments, Kirchhoff Burgers Sum & Remeshing (12 beats)
# ---------------------------------------------------------------------------

class NodalDddRemeshingScene(SciVidScene):
    scene_id = "s10_nodal_ddd_and_remeshing"
    default_duration_s = 86.0

    def construct(self):
        from manim import (
            Arrow, Create, DashedVMobject, Dot, DOWN, FadeIn, FadeOut,
            Indicate, Line, ManimColor, MathTex, Rectangle, RIGHT, UP, VGroup,
            VMobject, Write,
        )

        headline = self.make_text("Nodal segments keep Burgers sum and adapt lengths")
        headline.to_edge(UP, buff=0.34)

        # Verify Kirchhoff sum = 0 and compute nodal forces on a real 3-arm junction
        j_nodes = np.array([[0.0, 0.0, 0.0], [-1.3, 1.0, 0.0], [-1.3, -1.0, 0.0], [1.4, 0.0, 0.0]])
        j_segs = [
            (0, 1, np.array([0.5, 0.0, -0.5])),
            (0, 2, np.array([0.0, 0.5, 0.5])),
            (0, 3, np.array([-0.5, -0.5, 0.0])),
        ]
        sigma_u = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=float)
        _ = nodal_force_and_kirchhoff(j_nodes, j_segs, sigma_u)

        # Left panel: Smooth curved line discretized into straight nodal segments + lumped nodal forces + Kirchhoff junction
        box_l = Rectangle(width=5.75, height=3.85, color=self.ink(), stroke_width=2.0, fill_color=ManimColor("#141B27"), fill_opacity=0.90).move_to([-3.25, 0.30, 0.0])
        hdr_l = self.make_text("Nodal Forces & Kirchhoff Law", color=self.accent()).scale(0.68).next_to(box_l, UP, buff=0.12)

        xs_sm = np.linspace(-5.65, -0.95, 64)
        smooth_arc = DashedVMobject(
            VMobject(color=ManimColor("#8FA4C2"), stroke_width=2.2).set_points_as_corners([
                [float(x), 0.72 + 0.85 * math.sin(math.pi * (x + 5.65) / 4.70), 0.0] for x in xs_sm
            ]),
            num_dashes=28,
        )
        node_xs = np.linspace(-5.65, -0.95, 6)
        node_pts = [np.array([float(x), 0.72 + 0.85 * math.sin(math.pi * (x + 5.65) / 4.70), 0.0]) for x in node_xs]
        seg_lines = VGroup(*[Line(node_pts[k], node_pts[k + 1], color=self.accent(), stroke_width=4.4) for k in range(len(node_pts) - 1)])
        node_dots = VGroup(*[Dot(p, radius=0.085, color=self.highlight()) for p in node_pts])
        force_arrs = VGroup(*[
            Arrow(p, p + np.array([0.0, 0.52, 0.0]), buff=0.06, color=ManimColor("#4ADE80"), stroke_width=3.6)
            for p in node_pts[1:-1]
        ])
        fi_lbl = MathTex(r"\mathbf{F}_i", font_size=26, color=ManimColor("#4ADE80")).move_to([-3.25, 2.02, 0.0])

        # Lower half of left box: 3-arm triple junction shifted upward with generous breathing room above b1+b2+b3=0
        jc = np.array([-3.25, -0.34, 0.0])
        ja1 = Arrow(jc, jc + np.array([-1.40, 0.42, 0.0]), buff=0.04, color=self.accent(), stroke_width=4.0)
        ja2 = Arrow(jc, jc + np.array([-1.32, -0.50, 0.0]), buff=0.04, color=ManimColor("#4ADE80"), stroke_width=4.0)
        ja3 = Arrow(jc, jc + np.array([1.58, 0.10, 0.0]), buff=0.04, color=self.accent_alt(), stroke_width=4.4)
        j_dot = Dot(jc, radius=0.10, color=self.highlight())
        j_tag = MathTex(r"\mathbf{b}_1 + \mathbf{b}_2 + \mathbf{b}_3 = \mathbf{0}", font_size=26, color=self.highlight()).move_to([-3.25, -1.36, 0.0])
        k_grp = VGroup(ja1, ja2, ja3, j_dot, j_tag)

        # Right panel: Authentic adaptive remeshing (shifted down for crisp clearance below Raw label)
        box_r = Rectangle(width=5.75, height=3.85, color=self.ink(), stroke_width=2.0, fill_color=ManimColor("#141B27"), fill_opacity=0.90).move_to([3.25, 0.30, 0.0])
        hdr_r = self.make_text("Adaptive Segment Remeshing", color=ManimColor("#4ADE80")).scale(0.68).next_to(box_r, UP, buff=0.12)

        raw_pts = np.array([
            [0.85, 0.69, 0.0],
            [2.85, 1.46, 0.0],  # too long! (> l_max)
            [3.02, 1.40, 0.0],  # too tiny! (< l_min)
            [3.16, 1.32, 0.0],  # too tiny! (< l_min)
            [5.55, 0.69, 0.0],  # too long! (> l_max)
        ])
        rem = adaptive_remesh_polyline(raw_pts, l_min=0.45, l_max=1.15)
        rem_pts = rem["pts"].copy()
        rem_pts[:, 1] -= 1.54  # place cleaned balanced mesh neatly below raw mesh inside right box

        raw_lines = VGroup(*[Line(raw_pts[k], raw_pts[k + 1], color=self.accent_alt(), stroke_width=4.2) for k in range(len(raw_pts) - 1)])
        raw_dots = VGroup(*[Dot(p, radius=0.085, color=self.highlight()) for p in raw_pts])
        raw_lbl = MathTex(r"\text{Raw: long }(>\ell_{\max})\text{ \& tiny }(<\ell_{\min})", font_size=26, color=self.accent_alt()).move_to([3.25, 1.96, 0.0])

        rem_lines = VGroup(*[Line(rem_pts[k], rem_pts[k + 1], color=ManimColor("#4ADE80"), stroke_width=4.4) for k in range(len(rem_pts) - 1)])
        rem_dots = VGroup(*[Dot(p, radius=0.085, color=self.accent()) for p in rem_pts])
        rem_lbl = MathTex(r"\text{Remeshed: }\ell_{\min} \le \ell_e \le \ell_{\max}", font_size=26, color=ManimColor("#4ADE80")).move_to([3.25, -1.32, 0.0])
        rem_arr = Arrow([3.25, 0.64, 0.0], [3.25, 0.06, 0.0], buff=0.02, color=self.highlight(), stroke_width=3.6)

        # Bottom split equations (Nodal force + Kirchhoff -> Remeshing bounds)
        eq_nodal = VGroup(
            MathTex(r"\mathbf{F}_i", font_size=33, color=ManimColor("#4ADE80")),
            MathTex(r"=", font_size=33, color=self.ink()),
            MathTex(r"\sum_{e\ni i}\int_e N_i(s)\,\mathbf{f}_{\mathrm{PK}}\,\mathrm{d}s, \qquad \sum_{e\ni i}\mathbf{b}_e = \mathbf{0}", font_size=31, color=self.highlight()),
        ).arrange(RIGHT, buff=0.20).to_edge(DOWN, buff=0.26)

        eq_bounds = MathTex(
            r"\ell_{\min} \le \ell_e \le \ell_{\max}\;\;(\text{split long arcs, merge tiny links})",
            font_size=30, color=ManimColor("#4ADE80"),
        ).to_edge(DOWN, buff=0.26)

        # Beat 0 & 1: Headline + smooth dashed curve broken into straight nodal segments
        self.play_for_beat(0, FadeIn(headline), FadeIn(box_l), FadeIn(hdr_l), Create(smooth_arc), total_beats=12, frac=1.00)
        self.play_for_beat(1, Create(seg_lines), FadeIn(node_dots), total_beats=12, frac=1.00)

        # Beat 2 & 3: Nodal Peach-Koehler projection integral + lumped nodal force arrows F_i
        self.play_for_beat(2, Write(eq_nodal), total_beats=12, frac=1.00)
        self.play_for_beat(3, FadeIn(force_arrs), FadeIn(fi_lbl), total_beats=12, frac=1.00)

        # Beat 4, 5 & 6: 3-arm junction obeying exact Kirchhoff Burgers conservation sum b_e = 0
        self.play_for_beat(4, FadeIn(ja1), FadeIn(ja2), FadeIn(ja3), FadeIn(j_dot), total_beats=12, frac=1.00)
        self.play_for_beat(5, Write(j_tag), total_beats=12, frac=1.00)
        self.play_for_beat(6, Indicate(j_tag, color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 7 & 8: Reveal right adaptive remeshing box with raw uneven mesh (long + tiny)
        self.play_for_beat(7, FadeIn(box_r), FadeIn(hdr_r), Create(raw_lines), FadeIn(raw_dots), FadeIn(raw_lbl), total_beats=12, frac=1.00)
        self.play_for_beat(8, Indicate(raw_lbl, color=self.accent_alt()), total_beats=12, frac=1.00)

        # Beat 9: Swap bottom equation cleanly -> l_min <= l_e <= l_max + show balanced remeshed curve!
        self.play_for_beat(9, FadeOut(eq_nodal), total_beats=12, frac=0.35)
        self.play_for_beat(9, Write(eq_bounds), FadeIn(rem_arr), Create(rem_lines), FadeIn(rem_dots), FadeIn(rem_lbl), total_beats=12, frac=1.00)

        # Beat 10: Highlight clean balanced mesh before Stage III scaling hurdle
        self.play_for_beat(10, Indicate(rem_lbl, color=ManimColor("#4ADE80")), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Scene 11 (FMM & FFT)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(box_l), FadeOut(hdr_l), FadeOut(smooth_arc),
            FadeOut(seg_lines), FadeOut(node_dots), FadeOut(force_arrs), FadeOut(fi_lbl), FadeOut(k_grp),
            FadeOut(box_r), FadeOut(hdr_r), FadeOut(raw_lines), FadeOut(raw_dots), FadeOut(raw_lbl),
            FadeOut(rem_arr), FadeOut(rem_lines), FadeOut(rem_dots), FadeOut(rem_lbl),
            FadeOut(eq_bounds),
        )
