"""Part I Manim scenes (s01 through s06): The Problem, Taylor Series, Stencils & Roundoff."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from fdm_solvers import (
    _frame_axes,
    _heat_hex,
    _legend_entry,
    _make_bridge_rod_axes,
    _rod_d2,
    _rod_deriv,
    _rod_heating_states,
    _rod_temp,
    _roundoff_curve_float64,
    _taylor_poly,
)


# ---------------------------------------------------------------------------
# Scene 01: 3D Glowing Heated Metal Bar -> 1D Grid Discretization (12 beats)
# ---------------------------------------------------------------------------

class RodDiscretizationScene(SciVid3DScene):
    scene_id = "s01_rod_problem"
    default_duration_s = 74.0

    def construct(self):
        from manim import (
            Brace, Circle, Cone, Create, DashedLine, DEGREES, Dot, DOWN,
            FadeIn, FadeOut, Indicate, LEFT, Line, ManimColor, MathTex, OUT,
            ParametricFunction, RIGHT, Rotate, Surface, Transform, UP, VGroup, Write)

        self.set_camera_orientation(phi=64 * DEGREES, theta=-68 * DEGREES)

        x_len = 6.6
        bar_r = 0.34
        z_bar = -0.78
        u_scale = 1.38
        x_nodes, heat_snaps = _rod_heating_states(n_nodes=17, n_steps=400, alpha=1.0)
        u_peak = max(1e-6, float(np.max(heat_snaps[-1])))

        def make_bar_surface(u_arr):
            surf = Surface(
                lambda u_par, v_par: np.array([
                    (u_par - 0.5) * x_len,
                    bar_r * math.cos(v_par),
                    z_bar + bar_r * math.sin(v_par),
                ]),
                u_range=[0.0, 1.0], v_range=[0.0, 2.0 * math.pi],
                resolution=(12, 10), fill_opacity=0.95, stroke_width=0.25,
                stroke_color=ManimColor("#101722"), stroke_opacity=0.25)
            surf.set_shade_in_3d(False)
            for mob in surf:
                x_norm = max(0.0, min(1.0, (mob.get_center()[0] / x_len) + 0.5))
                val = float(np.interp(x_norm, x_nodes, u_arr)) / u_peak
                mob.set_fill(ManimColor(_heat_hex(val)), opacity=0.95)
            return surf

        def make_curtain(u_arr):
            surf = Surface(
                lambda u_par, v_par: np.array([
                    (u_par - 0.5) * x_len, 0.0,
                    z_bar + bar_r + v_par * (float(np.interp(u_par, x_nodes, u_arr)) * u_scale),
                ]),
                u_range=[0.0, 1.0], v_range=[0.0, 1.0],
                resolution=(16, 4), fill_opacity=0.38, stroke_width=0.0)
            surf.set_shade_in_3d(False)
            for mob in surf:
                x_norm = max(0.0, min(1.0, (mob.get_center()[0] / x_len) + 0.5))
                val = float(np.interp(x_norm, x_nodes, u_arr)) / u_peak
                mob.set_fill(ManimColor(_heat_hex(val)), opacity=0.38)
            ridge = ParametricFunction(
                lambda u_par: np.array([
                    (u_par - 0.5) * x_len, 0.0,
                    z_bar + bar_r + float(np.interp(u_par, x_nodes, u_arr)) * u_scale,
                ]),
                t_range=[0.0, 1.0, 0.015], color=self.accent(), stroke_width=4.6)
            return VGroup(surf, ridge)

        headline = self.make_text("Turn a smooth bar into grid points")
        headline.to_edge(UP, buff=0.40)
        self.add_fixed_in_frame_mobjects(headline)

        bar = make_bar_surface(heat_snaps[0])
        flame_outer = Cone(base_radius=0.36, height=0.88, direction=UP, resolution=8, fill_opacity=0.85)
        flame_outer.set_color(ManimColor("#F5653B")).set_stroke(width=0.0)
        flame_outer.move_to([0.0, 0.0, z_bar - bar_r - 0.50])
        flame_core = Cone(base_radius=0.19, height=0.52, direction=UP, resolution=8, fill_opacity=0.95)
        flame_core.set_color(self.highlight()).set_stroke(width=0.0)
        flame_core.move_to([0.0, 0.0, z_bar - bar_r - 0.40])
        halo = Circle(radius=0.54, color=self.highlight(), stroke_width=0.0)
        halo.set_fill(ManimColor("#F5653B"), opacity=0.22)
        halo.move_to([0.0, 0.0, z_bar - bar_r - 0.25])
        flame = VGroup(halo, flame_outer, flame_core)

        # Beat 0: Cold metal bar + flame appears
        self.play_for_beat(0, FadeIn(headline), FadeIn(bar), FadeIn(flame), frac=0.62)
        self.play_for_beat(0, Transform(bar, make_bar_surface(heat_snaps[1])), frac=1.00)

        # Beat 1: Heat spreads smoothly into glowing temperature hill
        curtain = make_curtain(heat_snaps[2])
        self.play_for_beat(
            1, Transform(bar, make_bar_surface(heat_snaps[3])),
            Create(curtain[1]), FadeIn(curtain[0]), frac=0.55)
        self.play_for_beat(
            1, Transform(bar, make_bar_surface(heat_snaps[4])),
            Transform(curtain, make_curtain(heat_snaps[4])), frac=1.00)

        # Beat 2: Position x from 0 to L along the bar
        x_tag = self.make_math("x", color=self.ink()).move_to([0.0, -2.52, 0.0])
        x0_tag = self.make_math("0", color=self.ink()).move_to([-3.30, -2.52, 0.0])
        xL_tag = self.make_math("L", color=self.ink()).move_to([+3.30, -2.52, 0.0])
        self.add_fixed_in_frame_mobjects(x_tag, x0_tag, xL_tag)
        self.play_for_beat(2, FadeIn(x_tag), FadeIn(x0_tag), FadeIn(xL_tag), frac=0.45)
        orb2 = min(1.8, self._beat_remaining(2))
        self.move_camera(phi=68 * DEGREES, theta=-96 * DEGREES, run_time=orb2)
        self._used_s += orb2
        self.play_for_beat(2, frac=1.00)

        # Beat 3: Temperature u(x) with u(0)=0 and u(L)=0
        u_tag = self.make_math("u(x)", color=self.accent()).move_to([3.75, 1.38, 0.0])
        bc_tag = self.make_math(r"u(0)=u(L)=0", color=self.ink()).move_to([-3.55, 1.95, 0.0])
        self.add_fixed_in_frame_mobjects(u_tag, bc_tag)
        self.play_for_beat(3, FadeIn(u_tag), FadeIn(bc_tag), FadeOut(flame), frac=0.65)
        self.play_for_beat(3, Indicate(u_tag, color=self.accent()), Indicate(bc_tag, color=self.highlight()), frac=1.00)

        # Beat 4: Infinitely many points in nature (smooth orbit)
        orb4 = min(1.8, self._beat_remaining(4))
        self.move_camera(phi=64 * DEGREES, theta=-82 * DEGREES, run_time=orb4)
        self._used_s += orb4
        self.play_for_beat(4, frac=1.00)

        # Beat 5: Computer stores finite list (subtle highlight rings preview)
        rings = VGroup()
        for k in range(1, 8):
            xv = (k / 8.0 - 0.5) * x_len
            ring = Circle(radius=bar_r + 0.03, color=self.highlight(), stroke_width=3.2)
            ring.rotate(90 * DEGREES, axis=UP)
            ring.move_to([xv, 0.0, z_bar])
            rings.add(ring)
        self.play_for_beat(5, Create(rings), frac=0.75)
        self.play_for_beat(5, Indicate(curtain[1], color=self.accent()), frac=1.00)

        # Beat 6: Steady heat law -alpha u''(x) = q(x)
        pde = MathTex(r"-\alpha\,u''(x)", r"=", r"q(x)", font_size=self.font_size, color=self.ink())
        pde[0].set_color(self.accent())
        pde[2].set_color(self.highlight())
        pde.to_edge(DOWN, buff=0.40)
        self.add_fixed_in_frame_mobjects(pde)
        self.play_for_beat(6, FadeOut(x_tag), FadeOut(x0_tag), FadeOut(xL_tag), Write(pde), frac=0.80)
        self.play_for_beat(6, Indicate(pde, color=self.ink(), scale_factor=1.04), frac=1.00)

        # Beat 7: Explain q(x) and alpha calmly
        self.play_for_beat(7, Indicate(pde[2], color=self.highlight(), scale_factor=1.12), frac=0.55)
        self.play_for_beat(7, Indicate(pde[0], color=self.accent(), scale_factor=1.08), frac=1.00)

        # Beat 8: Explain -u''(x) downward bend
        self.play_for_beat(8, Indicate(curtain[1], color=self.highlight()), Indicate(pde[0], color=self.accent()), frac=1.00)

        # Beat 9: Pitch smoothly from 3D to clean 2D framed curve & cut into step size h!
        axes, frame, framed_ax = _make_bridge_rod_axes(self, center=(-2.15, -0.05, 0.0), x_len=7.4, y_len=4.1)
        curve = axes.plot(_rod_temp, x_range=[0.0, 1.0], color=self.accent(), stroke_width=4.2)
        stems = VGroup()
        samples = VGroup()
        for k in range(9):
            xv = k / 8.0
            p0 = axes.c2p(xv, 0.0)
            p1 = axes.c2p(xv, _rod_temp(xv))
            stems.add(DashedLine(p0, p1, color=self.highlight(), stroke_width=1.8, dash_length=0.09))
            samples.add(Dot(p1, radius=0.088 if k == 2 else 0.064, color=self.highlight()))
        brace = Brace(Line(axes.c2p(3 / 8.0, 0.0), axes.c2p(4 / 8.0, 0.0)), DOWN, color=self.highlight())
        h_lab = self.make_math("h", color=self.highlight()).next_to(brace, DOWN, buff=0.10)
        ui_lab = self.make_math("u_i", color=self.highlight()).next_to(
            axes.c2p(0.25, _rod_temp(0.25)), UP + LEFT, buff=0.16)
        xi_lab = self.make_math("x_i", color=self.highlight()).next_to(axes.c2p(0.25, 0.0), DOWN, buff=0.14)

        self.move_camera(
            phi=0 * DEGREES, theta=-90 * DEGREES, run_time=0.95,
            added_anims=[FadeOut(bar), FadeOut(curtain[0]), FadeOut(rings), FadeOut(u_tag), FadeOut(bc_tag)])
        self._used_s += 0.95
        self.play_for_beat(9, FadeIn(framed_ax), Transform(curtain[1], curve), frac=0.62)
        self.play_for_beat(9, Create(stems), FadeIn(samples), FadeIn(brace), FadeIn(h_lab), frac=1.00)

        # Beat 10: Index i, x_i, u_i
        self.play_for_beat(10, FadeIn(ui_lab), FadeIn(xi_lab), Indicate(samples[2], color=self.highlight(), scale_factor=1.35), frac=0.80)
        self.play_for_beat(10, Indicate(ui_lab, color=self.highlight()), frac=1.00)

        # Beat 11: Roadmap overview & clean 2-phase anchor-match bridge to Scene 02 (keep framed_ax, curve, anchor dot!)
        keep_dot = samples[2]
        other_dots = VGroup(*[samples[k] for k in range(9) if k != 2])
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(pde), FadeOut(stems), FadeOut(other_dots),
            FadeOut(brace), FadeOut(h_lab), FadeOut(ui_lab), FadeOut(xi_lab))

    def _beat_remaining(self, beat_idx):
        _, b_end = self.beat_window(beat_idx)
        return max(0.25, b_end - self._used_s)


# ---------------------------------------------------------------------------
# Scene 02: Taylor Series Links a Point to Its Neighbors (11 beats)
# ---------------------------------------------------------------------------

class TaylorSeriesScene(SciVidScene):
    scene_id = "s02_taylor_series"
    default_duration_s = 70.0

    def construct(self):
        from manim import (
            Create, DashedLine, Dot, DOWN, FadeIn, FadeOut, Indicate, LEFT, Line,
            MathTex, RIGHT, Transform, UP, VGroup, Write)

        axes, frame, framed_ax = _make_bridge_rod_axes(self, center=(-2.15, -0.05, 0.0), x_len=7.4, y_len=4.1)
        curve = axes.plot(_rod_temp, x_range=[0.0, 1.0], color=self.accent(), stroke_width=4.2)
        x0 = 0.25
        h_demo = 0.18
        dot_x = Dot(axes.c2p(x0, _rod_temp(x0)), radius=0.088, color=self.highlight())
        self.add(framed_ax, curve, dot_x)

        headline = self.make_text("Taylor series links a point to its neighbors")
        headline.to_edge(UP, buff=0.40)

        # Beat 0: Pose question with neighbor points x-h, x, x+h
        dot_r = Dot(axes.c2p(x0 + h_demo, _rod_temp(x0 + h_demo)), radius=0.084, color=self.accent_alt())
        dot_l = Dot(axes.c2p(x0 - h_demo, _rod_temp(x0 - h_demo)), radius=0.084, color=self.accent())
        drop_x = DashedLine(axes.c2p(x0, 0.0), axes.c2p(x0, _rod_temp(x0)), color=self.highlight(), stroke_width=1.6)
        lab_x = self.make_math("x", color=self.highlight()).next_to(axes.c2p(x0, 0.0), DOWN, buff=0.14)
        lab_xr = self.make_math("x+h", color=self.accent_alt()).next_to(axes.c2p(x0 + h_demo, 0.0), DOWN, buff=0.14)
        drop_r = DashedLine(axes.c2p(x0 + h_demo, 0.0), axes.c2p(x0 + h_demo, _rod_temp(x0 + h_demo)), color=self.accent_alt(), stroke_width=1.6)
        self.play_for_beat(0, FadeIn(headline), FadeIn(drop_x), FadeIn(lab_x), frac=1.00)

        # Beat 1: Show u(x+h) target neighbor
        self.play_for_beat(1, FadeIn(dot_r), FadeIn(drop_r), FadeIn(lab_xr), Indicate(dot_r, color=self.accent_alt()), frac=1.00)

        # Beat 2: Introduce Taylor series formula on bottom
        eq = MathTex(
            r"u(x+h)", r"=", r"u(x)", r"+ h u'(x)", r"+ \frac{h^2}{2}u''(x)",
            r"+ \frac{h^3}{6}u'''(x)", r"+ \mathcal{O}(h^4)",
            font_size=38, color=self.ink())
        eq[0].set_color(self.accent_alt())
        eq[2].set_color(self.highlight())
        eq[3].set_color(self.highlight())
        eq[4].set_color(self.accent())
        eq[5].set_color(self.accent_alt())
        eq.to_edge(DOWN, buff=0.38)
        self.play_for_beat(2, Write(eq[0]), Write(eq[1]), frac=1.00)

        # Right-side clean degree legend
        deg_title = self.make_text("Taylor terms", color=self.ink())
        l0 = _legend_entry(self, "Constant", self.highlight())
        l1 = _legend_entry(self, "Linear", self.highlight())
        l2 = _legend_entry(self, "Quadratic", self.accent())
        l3 = _legend_entry(self, "Cubic", self.accent_alt())
        leg = VGroup(deg_title, l0, l1, l2, l3).arrange(DOWN, aligned_edge=LEFT, buff=0.30)
        leg.move_to([4.15, 0.25, 0.0])

        # Beat 3: Constant term u(x)
        p0 = axes.plot(lambda xv: _taylor_poly(xv, x0, 0), x_range=[0.04, 0.62], color=self.highlight(), stroke_width=3.6)
        self.play_for_beat(3, Write(eq[2]), Create(p0), FadeIn(deg_title), FadeIn(l0), frac=1.00)

        # Beat 4: Linear tangent term + h u'(x)
        p1 = axes.plot(lambda xv: min(2.20, max(0.05, _taylor_poly(xv, x0, 1))), x_range=[0.04, 0.56], color=self.highlight(), stroke_width=3.8)
        self.play_for_beat(4, Write(eq[3]), Transform(p0, p1), FadeIn(l1), frac=1.00)

        # Beat 5: Quadratic bend term + (h^2/2) u''(x)
        p2 = axes.plot(lambda xv: min(2.20, max(0.05, _taylor_poly(xv, x0, 2))), x_range=[0.04, 0.66], color=self.accent(), stroke_width=4.0)
        self.play_for_beat(5, Write(eq[4]), Transform(p0, p2), FadeIn(l2), frac=1.00)

        # Beat 6: Cubic term + (h^3/6) u'''(x)
        p3 = axes.plot(lambda xv: min(2.20, max(0.05, _taylor_poly(xv, x0, 3))), x_range=[0.02, 0.78], color=self.accent_alt(), stroke_width=4.2)
        self.play_for_beat(6, Write(eq[5]), Transform(p0, p3), FadeIn(l3), frac=1.00)

        # Beat 7: Leftover O(h^4)
        self.play_for_beat(7, Write(eq[6]), Indicate(eq[6], color=self.highlight()), frac=1.00)

        # Beat 8: Small h shrinks high powers fast (highlight tight fit near x+h)
        self.play_for_beat(8, Indicate(dot_r, color=self.highlight(), scale_factor=1.3), Indicate(p0, color=self.accent_alt()), frac=1.00)

        # Beat 9: Step left to x - h -> odd signs flip!
        drop_l = DashedLine(axes.c2p(x0 - h_demo, 0.0), axes.c2p(x0 - h_demo, _rod_temp(x0 - h_demo)), color=self.accent(), stroke_width=1.6)
        lab_xl = self.make_math("x-h", color=self.accent()).next_to(axes.c2p(x0 - h_demo, 0.0), DOWN, buff=0.14)
        eq_minus = MathTex(
            r"u(x-h) = u(x) - h u'(x) + \frac{h^2}{2}u''(x) - \frac{h^3}{6}u'''(x) + \mathcal{O}(h^4)",
            font_size=36, color=self.ink())
        eq_minus.to_edge(DOWN, buff=0.38)
        self.play_for_beat(9, FadeIn(dot_l), FadeIn(drop_l), FadeIn(lab_xl), Transform(eq, eq_minus), frac=1.00)

        # Beat 10: Bridge cleanly into Scene 03 keeping framed_ax, curve, and dot_x!
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(eq), FadeOut(leg), FadeOut(p0),
            FadeOut(dot_r), FadeOut(dot_l), FadeOut(drop_x), FadeOut(drop_r), FadeOut(drop_l),
            FadeOut(lab_x), FadeOut(lab_xr), FadeOut(lab_xl))


# ---------------------------------------------------------------------------
# Scene 03: Forward & Backward Differences O(h) (10 beats)
# ---------------------------------------------------------------------------

class OneSidedDiffScene(SciVidScene):
    scene_id = "s03_one_sided_diffs"
    default_duration_s = 68.0

    def construct(self):
        from manim import (
            always_redraw, Create, DashedLine, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, Line, MathTex, Transform, UP, ValueTracker, VGroup, Write)

        axes, frame, framed_ax = _make_bridge_rod_axes(self, center=(-2.15, -0.05, 0.0), x_len=7.4, y_len=4.1)
        curve = axes.plot(_rod_temp, x_range=[0.0, 1.0], color=self.accent(), stroke_width=4.2)
        x_mid = 0.25
        y_mid = _rod_temp(x_mid)
        s_true = _rod_deriv(x_mid)
        mid_dot = Dot(axes.c2p(x_mid, y_mid), radius=0.088, color=self.highlight())
        self.add(framed_ax, curve, mid_dot)

        headline = self.make_text("One-sided slopes tilt off the true tangent")
        headline.to_edge(UP, buff=0.40)

        drop_mid = DashedLine(axes.c2p(x_mid, 0.0), axes.c2p(x_mid, y_mid), color=self.highlight(), stroke_width=1.6)
        xi_lab = self.make_math("x_i", color=self.highlight()).next_to(axes.c2p(x_mid, 0.0), DOWN, buff=0.14)
        tan_line = DashedLine(
            axes.c2p(x_mid - 0.19, y_mid - 0.19 * s_true),
            axes.c2p(x_mid + 0.19, y_mid + 0.19 * s_true),
            color=self.highlight(), stroke_width=3.2, dash_length=0.11)

        # Beat 0: Headline + true tangent at x_i
        self.play_for_beat(0, FadeIn(headline), FadeIn(drop_mid), FadeIn(xi_lab), Create(tan_line), frac=1.00)

        h_tr = ValueTracker(0.18)
        right_dot = always_redraw(lambda: Dot(
            axes.c2p(x_mid + h_tr.get_value(), _rod_temp(x_mid + h_tr.get_value())),
            radius=0.086, color=self.accent_alt()))
        left_dot = always_redraw(lambda: Dot(
            axes.c2p(x_mid - h_tr.get_value(), _rod_temp(x_mid - h_tr.get_value())),
            radius=0.086, color=self.accent()))
        fwd_line = always_redraw(lambda: Line(
            axes.c2p(x_mid, y_mid),
            axes.c2p(x_mid + h_tr.get_value(), _rod_temp(x_mid + h_tr.get_value())),
            color=self.accent_alt(), stroke_width=4.4))
        bwd_line = always_redraw(lambda: Line(
            axes.c2p(x_mid - h_tr.get_value(), _rod_temp(x_mid - h_tr.get_value())),
            axes.c2p(x_mid, y_mid),
            color=self.accent(), stroke_width=4.4))

        eq_fwd = MathTex(r"D_+ u_i = \frac{u_{i+1}-u_i}{h}", font_size=40, color=self.accent_alt())
        eq_bwd = MathTex(r"D_- u_i = \frac{u_i-u_{i-1}}{h}", font_size=40, color=self.accent())
        eq_err = MathTex(r"= u'(x_i) \pm \frac{h}{2}u''(x_i) + \mathcal{O}(h^2)", font_size=36, color=self.ink())
        eq_big = MathTex(r"\text{Error} = \mathcal{O}(h)", font_size=40, color=self.highlight())
        col = VGroup(
            _legend_entry(self, "True slope", self.highlight()),
            _legend_entry(self, "Forward", self.accent_alt()),
            _legend_entry(self, "Backward", self.accent()),
            eq_fwd, eq_bwd, eq_big,
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.30)
        col.move_to([4.15, -0.08, 0.0])
        eq_err.to_edge(DOWN, buff=0.36)

        # Beat 1: Right neighbor & forward formula
        self.play_for_beat(1, FadeIn(right_dot), FadeIn(col[0]), Write(eq_fwd), frac=1.00)

        # Beat 2: Forward chord D_+
        self.play_for_beat(2, FadeIn(col[1]), Create(fwd_line), frac=1.00)

        # Beat 3: Forward slope tilts below tangent
        self.play_for_beat(3, Indicate(fwd_line, color=self.accent_alt()), Indicate(tan_line, color=self.highlight()), frac=1.00)

        # Beat 4: Left neighbor & backward formula
        self.play_for_beat(4, FadeIn(left_dot), Write(eq_bwd), frac=1.00)

        # Beat 5: Backward chord D_- tilts higher
        self.play_for_beat(5, FadeIn(col[2]), Create(bwd_line), frac=1.00)

        # Beat 6: Leading error +- (h/2) u''
        self.play_for_beat(6, Write(eq_err), frac=1.00)

        # Beat 7: Big O(h) first order
        self.play_for_beat(7, Write(eq_big), Indicate(eq_big, color=self.highlight()), frac=1.00)

        # Beat 8: Live step halving h: 0.18 -> 0.09 (error cuts in half!)
        h_readout = self.make_math("h = 0.18", color=self.highlight()).move_to(axes.c2p(0.75, 1.85))
        h_half = self.make_math("h = 0.09", color=self.highlight()).move_to(axes.c2p(0.75, 1.85))
        self.play_for_beat(8, FadeIn(h_readout), frac=0.25)
        self.play_for_beat(8, h_tr.animate.set_value(0.09), Transform(h_readout, h_half), frac=1.00)

        # Beat 9: Expand back to h=0.16 and hand off cleanly to Scene 04 (keep framed_ax, curve, dots, chords, tangent!)
        self.fade_out_at_end(
            h_tr.animate.set_value(0.16),
            FadeOut(headline), FadeOut(col), FadeOut(eq_err), FadeOut(h_readout))


# ---------------------------------------------------------------------------
# Scene 04: Central Difference O(h^2) & Log-Log Convergence (11 beats)
# ---------------------------------------------------------------------------

class CentralDiffScene(SciVidScene):
    scene_id = "s04_central_diff"
    default_duration_s = 72.0

    def construct(self):
        from manim import (
            always_redraw, Axes, Brace, Create, DashedLine, Dot, DOWN, FadeIn,
            FadeOut, Indicate, LEFT, Line, MathTex, Transform, UP, ValueTracker, VGroup, Write)

        axes, frame, framed_ax = _make_bridge_rod_axes(self, center=(-2.15, -0.05, 0.0), x_len=7.4, y_len=4.1)
        curve = axes.plot(_rod_temp, x_range=[0.0, 1.0], color=self.accent(), stroke_width=4.2)
        x_mid = 0.25
        y_mid = _rod_temp(x_mid)
        s_true = _rod_deriv(x_mid)
        h_tr = ValueTracker(0.16)

        drop_mid = DashedLine(axes.c2p(x_mid, 0.0), axes.c2p(x_mid, y_mid), color=self.highlight(), stroke_width=1.6)
        xi_lab = self.make_math("x_i", color=self.highlight()).next_to(axes.c2p(x_mid, 0.0), DOWN, buff=0.14)
        tan_line = DashedLine(
            axes.c2p(x_mid - 0.19, y_mid - 0.19 * s_true),
            axes.c2p(x_mid + 0.19, y_mid + 0.19 * s_true),
            color=self.highlight(), stroke_width=3.2, dash_length=0.11)
        mid_dot = Dot(axes.c2p(x_mid, y_mid), radius=0.088, color=self.highlight())
        left_dot = always_redraw(lambda: Dot(
            axes.c2p(x_mid - h_tr.get_value(), _rod_temp(x_mid - h_tr.get_value())),
            radius=0.086, color=self.accent()))
        right_dot = always_redraw(lambda: Dot(
            axes.c2p(x_mid + h_tr.get_value(), _rod_temp(x_mid + h_tr.get_value())),
            radius=0.086, color=self.accent_alt()))
        fwd_line = Line(axes.c2p(x_mid, y_mid), axes.c2p(x_mid + 0.16, _rod_temp(x_mid + 0.16)),
                        color=self.accent_alt(), stroke_width=3.8)
        bwd_line = Line(axes.c2p(x_mid - 0.16, _rod_temp(x_mid - 0.16)), axes.c2p(x_mid, y_mid),
                        color=self.accent(), stroke_width=3.8)
        self.add(framed_ax, curve, drop_mid, xi_lab, tan_line, mid_dot, left_dot, right_dot, fwd_line, bwd_line)

        headline = self.make_text("Looking both ways cuts error four times faster")
        headline.to_edge(UP, buff=0.40)

        # Beat 0: Recap opposite tilts of forward and backward slopes
        self.play_for_beat(0, FadeIn(headline), Indicate(fwd_line, color=self.accent_alt()), Indicate(bwd_line, color=self.accent()), frac=1.00)

        # Beat 1: Average D_+ and D_- -> center height drops out
        avg_eq = MathTex(r"\frac{1}{2}(D_+ u_i + D_- u_i)", font_size=40, color=self.ink()).to_edge(DOWN, buff=0.38)
        self.play_for_beat(1, Write(avg_eq), FadeOut(fwd_line), FadeOut(bwd_line), frac=1.00)

        # Beat 2 & 3: Central difference formula D_0 u_i = (u_{i+1} - u_{i-1}) / (2h)
        cen_eq = MathTex(
            r"D_0 u_i", r"=", r"\frac{u_{i+1} - u_{i-1}}{2h}", r"= u'(x_i) + \mathcal{O}(h^2)",
            font_size=40, color=self.ink()).to_edge(DOWN, buff=0.36)
        cen_eq[0].set_color(self.accent())
        cen_eq[2].set_color(self.accent())
        cen_eq[3].set_color(self.highlight())
        self.play_for_beat(2, FadeOut(avg_eq), Write(cen_eq[0]), Write(cen_eq[1]), frac=1.00)
        self.play_for_beat(3, Write(cen_eq[2]), frac=1.00)

        # Beat 4: Balanced central chord across live 2h brace (cleanly above bottom spine, zero overlap with x_i!)
        cen_line = always_redraw(lambda: Line(
            axes.c2p(x_mid - h_tr.get_value(), _rod_temp(x_mid - h_tr.get_value())),
            axes.c2p(x_mid + h_tr.get_value(), _rod_temp(x_mid + h_tr.get_value())),
            color=self.accent(), stroke_width=4.6))
        span_brace = Brace(
            Line(axes.c2p(x_mid - 0.16, 0.28), axes.c2p(x_mid + 0.16, 0.28)),
            UP, color=self.accent())
        span_2h = self.make_math("2h", color=self.accent()).next_to(span_brace, UP, buff=0.08)
        span_brace_sm = Brace(
            Line(axes.c2p(x_mid - 0.08, 0.28), axes.c2p(x_mid + 0.08, 0.28)),
            UP, color=self.accent())
        span_2h_sm = self.make_math("2h", color=self.accent()).next_to(span_brace_sm, UP, buff=0.08)
        self.play_for_beat(4, Create(cen_line), FadeIn(span_brace), FadeIn(span_2h), frac=1.00)

        # Beat 5: Nearly parallel to true gold tangent
        self.play_for_beat(5, Indicate(cen_line, color=self.accent()), Indicate(tan_line, color=self.highlight()), frac=1.00)

        # Beat 6 & 7: Bend error cancels, O(h^2) remains
        self.play_for_beat(6, Indicate(cen_eq[2], color=self.accent()), frac=1.00)
        self.play_for_beat(7, Write(cen_eq[3]), Indicate(cen_eq[3], color=self.highlight()), frac=1.00)

        # Beat 8: Live step halving h: 0.16 -> 0.08
        self.play_for_beat(8, h_tr.animate.set_value(0.08), Transform(span_brace, span_brace_sm), Transform(span_2h, span_2h_sm), frac=1.00, max_anim_s=2.0)

        # Beat 9: Right-side framed log-log error chart (slope 1 vs slope 2!)
        e_ax = Axes(
            x_range=[-2.2, -0.6, 0.8], y_range=[-4.2, 0.45, 1.5],
            x_length=3.6, y_length=3.4,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False})
        e_ax.move_to([4.15, 0.05, 0.0])
        e_fr = _frame_axes(self, e_ax, (-2.2, -0.6), (-4.2, 0.45), stroke_width=2.0)
        hs = np.array([0.16, 0.08, 0.04, 0.02, 0.01])
        lx = np.log10(hs)
        ly_f = [math.log10(abs((_rod_temp(x_mid + h) - y_mid) / h - s_true)) for h in hs]
        ly_c = [math.log10(abs((_rod_temp(x_mid + h) - _rod_temp(x_mid - h)) / (2.0 * h) - s_true)) for h in hs]
        line_f = e_ax.plot_line_graph(x_values=lx, y_values=ly_f, add_vertex_dots=False, line_color=self.accent_alt(), stroke_width=3.8)
        line_c = e_ax.plot_line_graph(x_values=lx, y_values=ly_c, add_vertex_dots=False, line_color=self.accent(), stroke_width=4.0)
        ex_lab = self.make_math(r"\log h", color=self.ink()).next_to(e_fr, DOWN, buff=0.14)
        ey_lab = self.make_text("Error", color=self.ink()).next_to(e_fr, UP, buff=0.14)
        s1_tag = self.make_math(r"\mathcal{O}(h)", color=self.accent_alt()).move_to(e_ax.c2p(-1.58, -1.30))
        s2_tag = self.make_math(r"\mathcal{O}(h^2)", color=self.accent()).move_to(e_ax.c2p(-1.28, -3.30))
        self.play_for_beat(9, FadeIn(e_fr), FadeIn(ex_lab), FadeIn(ey_lab), Create(line_f), Create(line_c), FadeIn(s1_tag), FadeIn(s2_tag), frac=1.00)

        # Beat 10: Bridge cleanly into Scene 05 (keep framed_ax, curve, and 3 points at h=0.15!)
        self.fade_out_at_end(
            h_tr.animate.set_value(0.15),
            FadeOut(headline), FadeOut(cen_eq), FadeOut(tan_line), FadeOut(cen_line),
            FadeOut(span_brace), FadeOut(span_2h), FadeOut(drop_mid), FadeOut(xi_lab),
            FadeOut(e_fr), FadeOut(ex_lab), FadeOut(ey_lab), FadeOut(line_f), FadeOut(line_c),
            FadeOut(s1_tag), FadeOut(s2_tag))


# ---------------------------------------------------------------------------
# Scene 05: Three-Point Second Derivative Stencil D^2 (12 beats)
# ---------------------------------------------------------------------------

class SecondDerivScene(SciVidScene):
    scene_id = "s05_second_deriv"
    default_duration_s = 74.0

    def construct(self):
        from manim import (
            Arrow, Create, DashedLine, Dot, DOWN, FadeIn, FadeOut, Indicate,
            LEFT, Line, MathTex, RIGHT, UP, VGroup, Write)

        axes, frame, framed_ax = _make_bridge_rod_axes(self, center=(-2.15, -0.05, 0.0), x_len=7.4, y_len=4.1)
        curve = axes.plot(_rod_temp, x_range=[0.0, 1.0], color=self.accent(), stroke_width=4.2)
        x_mid = 0.25
        h_v = 0.15
        p_l = axes.c2p(x_mid - h_v, _rod_temp(x_mid - h_v))
        p_m = axes.c2p(x_mid, _rod_temp(x_mid))
        p_r = axes.c2p(x_mid + h_v, _rod_temp(x_mid + h_v))
        d_l = Dot(p_l, radius=0.088, color=self.accent())
        d_m = Dot(p_m, radius=0.092, color=self.highlight())
        d_r = Dot(p_r, radius=0.088, color=self.accent_alt())
        self.add(framed_ax, curve, d_l, d_m, d_r)

        headline = self.make_text("Three points measure how sharply a curve bends")
        headline.to_edge(UP, buff=0.40)

        # Beat 0 & 1: Introduce u'' and two ways to build it
        self.play_for_beat(0, FadeIn(headline), Indicate(d_m, color=self.highlight(), scale_factor=1.3), frac=1.00)
        self.play_for_beat(1, Indicate(d_l, color=self.accent()), Indicate(d_r, color=self.accent_alt()), frac=1.00)

        # Beat 2 & 3: Compare right slope vs left slope
        left_seg = Line(p_l, p_m, color=self.accent(), stroke_width=4.4)
        right_seg = Line(p_m, p_r, color=self.accent_alt(), stroke_width=4.4)
        slope_diff_eq = MathTex(
            r"\frac{\frac{u_{i+1}-u_i}{h} - \frac{u_i-u_{i-1}}{h}}{h}",
            font_size=38, color=self.ink()).move_to([4.05, 0.85, 0.0])
        self.play_for_beat(2, Create(left_seg), Create(right_seg), frac=1.00)
        self.play_for_beat(3, Write(slope_diff_eq), frac=1.00)

        # Beat 4 & 5: Adding Taylor series u(x+h) + u(x-h)
        sum_eq = MathTex(
            r"u(x+h)+u(x-h) = 2u(x) + h^2 u''(x)",
            font_size=34, color=self.ink()).to_edge(DOWN, buff=0.40)
        self.play_for_beat(4, Write(sum_eq), frac=1.00)
        self.play_for_beat(5, Indicate(sum_eq, color=self.highlight(), scale_factor=1.04), frac=1.00)

        # Beat 6 & 7: Main D^2 u_i formula
        d2_eq = MathTex(
            r"D^2 u_i", r"=", r"\frac{u_{i-1} - 2u_i + u_{i+1}}{h^2}", r"= u''(x_i) + \mathcal{O}(h^2)",
            font_size=38, color=self.ink()).to_edge(DOWN, buff=0.36)
        d2_eq[0].set_color(self.highlight())
        d2_eq[2].set_color(self.accent())
        self.play_for_beat(6, FadeOut(sum_eq), Write(d2_eq[0]), Write(d2_eq[1]), frac=1.00)
        self.play_for_beat(7, Write(d2_eq[2]), Write(d2_eq[3]), frac=1.00)

        # Beat 8: Stencil weights [1, -2, 1] / h^2 card on right
        w_card = MathTex(r"\frac{1}{h^2}\,[+1,\,-2,\,+1]", font_size=40, color=self.highlight()).move_to([4.05, -0.35, 0.0])
        self.play_for_beat(8, FadeOut(slope_diff_eq), Write(w_card), Indicate(w_card, color=self.highlight()), frac=1.00)

        # Beat 9 & 10: Chord midpoint sag geometry!
        chord = DashedLine(p_l, p_r, color=self.ink(), stroke_width=3.0, dash_length=0.10)
        y_avg = 0.5 * (_rod_temp(x_mid - h_v) + _rod_temp(x_mid + h_v))
        p_avg = axes.c2p(x_mid, y_avg)
        avg_dot = Dot(p_avg, radius=0.080, color=self.ink())
        sag_arrow = Arrow(p_m, p_avg, buff=0.06, color=self.accent_alt(), stroke_width=4.5, max_tip_length_to_length_ratio=0.35)
        sag_lab = MathTex(r"u_{\mathrm{avg}} - u_i < 0", font_size=36, color=self.accent_alt()).move_to([4.05, -1.40, 0.0])
        self.play_for_beat(9, FadeOut(left_seg), FadeOut(right_seg), Create(chord), FadeIn(avg_dot), frac=1.00)
        self.play_for_beat(10, Create(sag_arrow), Write(sag_lab), frac=1.00)

        # Beat 11: Peak sends heat out (two small outward arrows from hot center)
        out_l = Arrow(p_m + LEFT * 0.12, p_m + LEFT * 0.85, buff=0.0, color=self.highlight(), stroke_width=4.0)
        out_r = Arrow(p_m + RIGHT * 0.12, p_m + RIGHT * 0.85, buff=0.0, color=self.highlight(), stroke_width=4.0)
        self.play_for_beat(11, Indicate(sag_arrow, color=self.highlight()), Create(out_l), Create(out_r), frac=1.00)

        # Beat 12: Pure math sends h -> 0, bridge smoothly into Scene 06 computer rounding
        h_zero = MathTex(r"h \to 0\;?", font_size=self.font_size, color=self.highlight()).move_to([4.05, 0.85, 0.0])
        self.play_for_beat(12, Write(h_zero), frac=0.55)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(framed_ax), FadeOut(curve), FadeOut(d_l), FadeOut(d_m), FadeOut(d_r),
            FadeOut(chord), FadeOut(avg_dot), FadeOut(sag_arrow), FadeOut(out_l), FadeOut(out_r),
            FadeOut(d2_eq), FadeOut(w_card), FadeOut(sag_lab), FadeOut(h_zero))


# ---------------------------------------------------------------------------
# Scene 06: Truncation vs. Float64 Roundoff Error V-Curve (12 beats)
# ---------------------------------------------------------------------------

class RoundoffCurveScene(SciVidScene):
    scene_id = "s06_roundoff_error"
    default_duration_s = 74.0

    def construct(self):
        from manim import (
            always_redraw, Axes, Create, DashedLine, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, Line, MathTex, UP, ValueTracker, VGroup, Write)

        headline = self.make_text("Shrinking h too far causes rounding noise")
        headline.to_edge(UP, buff=0.40)

        hs, err_fwd, err_cen = _roundoff_curve_float64(x0=0.35)
        log_h = np.log10(hs)  # -1 down to -15
        log_ef = np.log10(np.clip(err_fwd, 1e-13, 1e1))
        log_ec = np.log10(np.clip(err_cen, 1e-13, 1e1))

        axes = Axes(
            x_range=[-15.5, -0.5, 3.0], y_range=[-13.0, 1.0, 3.0],
            x_length=7.4, y_length=3.9,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False})
        axes.move_to([-1.55, 0.35, 0.0])
        frame = _frame_axes(self, axes, (-15.5, -0.5), (-13.0, 1.0), stroke_width=2.2)

        # Clean ticks & labels with generous margins (zero edge clip or overlap!)
        ticks = VGroup()
        t_labs = VGroup()
        for xv, txt in ((-15.0, r"10^{-15}"), (-10.0, r"10^{-10}"), (-5.0, r"10^{-5}"), (-1.0, r"10^{-1}")):
            p = axes.c2p(xv, -13.0)
            ticks.add(Line(p, p + DOWN * 0.10, color=self.ink(), stroke_width=1.8))
            t_labs.add(MathTex(txt, font_size=34, color=self.ink()).next_to(p, DOWN, buff=0.14))
        for yv, txt in ((-12.0, r"10^{-12}"), (-6.0, r"10^{-6}"), (0.0, r"10^{0}")):
            p = axes.c2p(-15.5, yv)
            ticks.add(Line(p, p + LEFT * 0.10, color=self.ink(), stroke_width=1.8))
            t_labs.add(MathTex(txt, font_size=34, color=self.ink()).next_to(p, LEFT, buff=0.14))
        x_lab = self.make_math("h", color=self.ink()).next_to(axes.c2p(-8.0, -13.0), DOWN, buff=0.56)
        y_lab = self.make_math("E(h)", color=self.ink()).next_to(axes.c2p(-15.5, 1.0), UP, buff=0.12).align_to(frame, LEFT)

        # Beat 0 & 1: Pose question and reveal real float64 frame
        self.play_for_beat(0, FadeIn(headline), frac=1.00)
        self.play_for_beat(1, FadeIn(frame), FadeIn(ticks), FadeIn(t_labs), FadeIn(x_lab), FadeIn(y_lab), frac=1.00)

        # Beat 2 & 3: Machine epsilon annotation
        eps_eq = MathTex(r"\varepsilon_{\mathrm{mach}} \approx 2.2 \times 10^{-16}", font_size=38, color=self.highlight())
        eps_eq.move_to([4.35, 1.65, 0.0])
        self.play_for_beat(2, Write(eps_eq), frac=1.00)
        self.play_for_beat(3, Indicate(eps_eq, color=self.highlight()), frac=1.00)

        # Beat 4 & 5: Plot real Taylor descent (right to left) for forward & central!
        opt_idx = int(np.argmin(log_ec))
        fwd_curve = axes.plot_line_graph(x_values=log_h, y_values=log_ef, add_vertex_dots=False, line_color=self.accent_alt(), stroke_width=3.6)
        cen_down = axes.plot_line_graph(x_values=log_h[: opt_idx + 1], y_values=log_ec[: opt_idx + 1], add_vertex_dots=False, line_color=self.accent(), stroke_width=4.4)
        cen_up = axes.plot_line_graph(x_values=log_h[opt_idx:], y_values=log_ec[opt_idx:], add_vertex_dots=False, line_color=self.accent(), stroke_width=4.4)

        leg = VGroup(
            _legend_entry(self, "Forward", self.accent_alt()),
            _legend_entry(self, "Central", self.accent()),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.28).move_to([4.35, 0.35, 0.0])
        eq = MathTex(r"E(h) \approx C h^p + \frac{2\varepsilon_{\mathrm{mach}}|u|}{h}", font_size=40, color=self.ink())
        eq.to_edge(DOWN, buff=0.34)

        idx_tr = ValueTracker(0.0)
        dot = always_redraw(lambda: Dot(
            axes.c2p(
                float(np.interp(idx_tr.get_value(), np.arange(len(log_h)), log_h)),
                float(np.interp(idx_tr.get_value(), np.arange(len(log_h)), log_ec)),
            ),
            radius=0.095, color=self.highlight()))
        self.play_for_beat(4, FadeIn(leg), Create(cen_down), FadeIn(dot), idx_tr.animate.set_value(float(opt_idx)), frac=1.00, max_anim_s=2.4)
        self.play_for_beat(5, Create(fwd_curve), Write(eq), frac=1.00)

        # Beat 6 & 7: Cancellation & rounding wall climbing back UP!
        self.play_for_beat(6, Indicate(eq, color=self.accent_alt(), scale_factor=1.04), frac=1.00)
        self.play_for_beat(7, Create(cen_up), idx_tr.animate.set_value(float(len(log_h) - 1)), frac=1.00, max_anim_s=2.4)

        # Beat 8: Mark V shape & optimal sweet spot bottom
        opt_h = float(log_h[opt_idx])
        opt_e = float(log_ec[opt_idx])
        opt_drop = DashedLine(axes.c2p(opt_h, -13.0), axes.c2p(opt_h, opt_e), color=self.highlight(), stroke_width=2.4)
        self.play_for_beat(8, idx_tr.animate.set_value(float(opt_idx)), Create(opt_drop), frac=1.00)

        # Beat 9: Steeper D^2 roundoff wall (~ eps / h^2) reference line
        d2_wall = DashedLine(axes.c2p(-4.2, -7.2), axes.c2p(-7.8, 0.0), color=self.highlight(), stroke_width=2.8, dash_length=0.11)
        d2_tag = MathTex(r"D^2 \sim h^{-2}", font_size=34, color=self.highlight()).move_to(axes.c2p(-9.6, -1.2))
        self.play_for_beat(9, Create(d2_wall), FadeIn(d2_tag), frac=1.00)

        # Beat 10: Sweet spot near 10^-5 (~11 digits)
        opt_tag = MathTex(r"h_{\mathrm{opt}} \approx 10^{-5}", font_size=38, color=self.highlight()).move_to([4.35, -0.95, 0.0])
        self.play_for_beat(10, Write(opt_tag), Indicate(dot, color=self.highlight(), scale_factor=1.35), frac=1.00)

        # Beat 11: Summarize Part I and bridge cleanly to Part II (s07)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(frame), FadeOut(ticks), FadeOut(t_labs),
            FadeOut(x_lab), FadeOut(y_lab), FadeOut(eps_eq), FadeOut(leg),
            FadeOut(eq), FadeOut(fwd_curve), FadeOut(cen_down), FadeOut(cen_up),
            FadeOut(dot), FadeOut(opt_drop), FadeOut(d2_wall), FadeOut(d2_tag), FadeOut(opt_tag))
