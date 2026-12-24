"""Part III Manim scenes (s11 through s15): FTCS 3D, Von Neumann, Implicit 3D, Waves & Recap."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from fdm_solvers import (
    _advection_race_states,
    _cool_hex,
    _diverge_hex,
    _frame_axes,
    _ftcs_unclipped_states,
    _implicit_be_states,
    _legend_entry,
    _make_mini_2d_plate_tile,
    _make_mini_stability_tile,
)


def _build_3d_spacetime_waterfall(scene, center, side, x_vals, hist, stable=True, yaw_deg=28.0, z_gain=0.38):
    """Exact back-to-front painter-sorted 3D space-time sheet inside an exact 1:1:1 Cube."""
    from manim import DEGREES, ManimColor, OUT, ParametricFunction, Surface, VGroup

    z0 = center[2] - 0.12 * side
    n_t = len(hist) - 1
    peak_ref = max(0.85, float(np.max(np.abs(hist))))
    # Keep finite blow-up visible inside cube without clipping numerical states
    scale_h = min(z_gain * side, (0.48 * side) / max(0.85, peak_ref)) if not stable else z_gain * side

    def func(u_par, v_par):
        it = u_par * n_t
        t0 = min(n_t - 1, int(it))
        ft = it - t0
        ix = v_par * (len(x_vals) - 1)
        i0 = min(len(x_vals) - 2, int(ix))
        fx = ix - i0
        u_t0 = (1 - fx) * hist[t0][i0] + fx * hist[t0][i0 + 1]
        u_t1 = (1 - fx) * hist[t0 + 1][i0] + fx * hist[t0 + 1][i0 + 1]
        val = (1 - ft) * u_t0 + ft * u_t1
        px = center[0] + (v_par - 0.5) * side
        py = center[1] + (0.5 - u_par) * side  # t=0 back (+Y) -> final time front (-Y)
        pz = z0 + val * scale_h
        return np.array([px, py, pz])

    surf = Surface(
        func, u_range=[0.0, 1.0], v_range=[1.0, 0.0],
        resolution=(n_t, len(x_vals) - 1), fill_opacity=0.92, stroke_width=0.38,
        stroke_color=ManimColor("#0F1622"), stroke_opacity=0.40)
    surf.set_shade_in_3d(False)
    for mob in surf:
        pz = mob.get_center()[2]
        if stable:
            norm = max(0.0, min(1.0, (pz - z0) / max(1e-6, 0.36 * side)))
            mob.set_fill(ManimColor(_cool_hex(norm)), opacity=0.92)
        else:
            norm = max(0.0, min(1.0, 0.50 + 0.95 * (pz - z0) / max(1e-6, 0.45 * side)))
            mob.set_fill(ManimColor(_diverge_hex(norm)), opacity=0.94)
    front_ridge = ParametricFunction(
        lambda u_par: np.array([
            center[0] + (u_par - 0.5) * side,
            center[1] - 0.5 * side,
            z0 + float(np.interp(u_par, x_vals, hist[-1])) * scale_h,
        ]),
        t_range=[0.0, 1.0, 0.015],
        color=scene.accent() if stable else scene.accent_alt(), stroke_width=4.0)
    front_ridge.set_fill(opacity=0.0)
    grp = VGroup(surf, front_ridge)
    grp.rotate(yaw_deg * DEGREES, axis=OUT, about_point=center)
    return grp


def _make_g_theta_frame(scene, center=(-1.55, 0.25, 0.0), x_len=7.4, y_len=3.9):
    """Canonical framed G(theta) stability chart shared pixel-for-pixel across s12 -> s13."""
    from manim import Axes, DashedLine, DOWN, LEFT, Line, MathTex, Polygon, UP, VGroup

    ax = Axes(
        x_range=[0.0, math.pi, math.pi / 2.0], y_range=[-1.60, 1.30, 1.0],
        x_length=x_len, y_length=y_len,
        axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False})
    ax.move_to(list(center))
    frame = _frame_axes(scene, ax, (0.0, math.pi), (-1.60, 1.30), stroke_width=2.2)

    safe_band = Polygon(
        ax.c2p(0.0, -1.0), ax.c2p(math.pi, -1.0), ax.c2p(math.pi, 1.0), ax.c2p(0.0, 1.0),
        stroke_width=0.0, fill_color=scene.accent(), fill_opacity=0.08)
    danger_band = Polygon(
        ax.c2p(0.0, -1.60), ax.c2p(math.pi, -1.60), ax.c2p(math.pi, -1.0), ax.c2p(0.0, -1.0),
        stroke_width=0.0, fill_color=scene.accent_alt(), fill_opacity=0.14)
    line_m1 = DashedLine(ax.c2p(0.0, -1.0), ax.c2p(math.pi, -1.0), color=scene.accent_alt(), stroke_width=2.2, dash_length=0.12)
    line_p1 = DashedLine(ax.c2p(0.0, 1.0), ax.c2p(math.pi, 1.0), color=scene.ink(), stroke_width=1.4, stroke_opacity=0.50, dash_length=0.12)
    line_0 = Line(ax.c2p(0.0, 0.0), ax.c2p(math.pi, 0.0), color=scene.ink(), stroke_width=1.0, stroke_opacity=0.35)

    ticks = VGroup()
    labs = VGroup()
    for xv, txt in ((0.0, "0"), (math.pi / 2.0, r"\pi/2"), (math.pi, r"\pi")):
        p = ax.c2p(xv, -1.60)
        ticks.add(Line(p, p + DOWN * 0.10, color=scene.ink(), stroke_width=1.8))
        labs.add(MathTex(txt, font_size=34, color=scene.ink()).next_to(p, DOWN, buff=0.14))
    for yv, txt in ((-1.0, "-1"), (0.0, "0"), (1.0, "+1")):
        p = ax.c2p(0.0, yv)
        ticks.add(Line(p, p + LEFT * 0.10, color=scene.ink(), stroke_width=1.8))
        labs.add(MathTex(txt, font_size=34, color=scene.ink()).next_to(p, LEFT, buff=0.16))
    x_lab = scene.make_math(r"\theta", color=scene.ink()).next_to(ax.c2p(math.pi / 2.0, -1.60), DOWN, buff=0.52)
    y_lab = scene.make_math(r"G(\theta)", color=scene.ink()).next_to(ax.c2p(0.0, 1.30), UP, buff=0.10).align_to(frame, LEFT)
    shell = VGroup(safe_band, danger_band, line_0, line_p1, line_m1, frame, ticks, labs, x_lab, y_lab)
    return ax, shell, line_m1


# ---------------------------------------------------------------------------
# Scene 11: Unsteady 1D Heat & Twin Exact 1:1:1 3D FTCS Waterfalls (13 beats)
# ---------------------------------------------------------------------------

class ExplicitHeatScene(SciVid3DScene):
    scene_id = "s11_ftcs_heat"
    default_duration_s = 82.0

    def construct(self):
        from manim import (
            Arrow, Axes, Create, Cube, DEGREES, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, Line, ManimColor, MathTex, OUT, ParametricFunction,
            RIGHT, Rotate, Transform, UP, VGroup, Write)

        self.set_camera_orientation(phi=0 * DEGREES, theta=-90 * DEGREES)

        x_vals, hist_ok = _ftcs_unclipped_states(0.40, n_nodes=19, n_steps=12)
        _, hist_bad = _ftcs_unclipped_states(0.60, n_nodes=19, n_steps=12)

        headline = self.make_text("Big explicit time steps blow up past one half")
        headline.to_edge(UP, buff=0.40)
        headline.set_opacity(0.0)
        self.add_fixed_in_frame_mobjects(headline)

        ax = Axes(
            x_range=[0.0, 1.0, 0.5], y_range=[-0.10, 1.05, 0.5],
            x_length=6.4, y_length=3.4,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False})
        ax.move_to([-2.00, 0.25, 0.0])
        fr = _frame_axes(self, ax, (0.0, 1.0), (-0.10, 1.05), stroke_width=2.2)
        z_ln = Line(ax.c2p(0.0, 0.0), ax.c2p(1.0, 0.0), color=self.ink(), stroke_width=1.2, stroke_opacity=0.45)
        pulse = ax.plot_line_graph(x_values=x_vals, y_values=hist_ok[0], add_vertex_dots=False, line_color=self.accent(), stroke_width=4.4)

        # Beat 0: Back to 1D metal bar with warm bump in the middle
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(fr), FadeIn(z_ln), Create(pulse), frac=1.00)

        # Beat 1: u(x, t) depends on spot x and time t
        x_tag = self.make_math("x", color=self.ink()).next_to(fr, DOWN, buff=0.14)
        u_xt = self.make_math("u(x,t)", color=self.accent()).next_to(ax.c2p(0.0, 1.05), UP, buff=0.10).align_to(fr, LEFT)
        self.play_for_beat(1, FadeIn(x_tag), FadeIn(u_xt), frac=1.00)

        # Beat 2: Unsteady heat law u_t = alpha u_xx + gentle diffusion step
        pde = MathTex(r"u_t", r"=", r"\alpha\,u_{xx}", font_size=self.font_size, color=self.ink()).to_edge(DOWN, buff=0.38)
        pde[0].set_color(self.highlight())
        pde[2].set_color(self.accent())
        self.add_fixed_in_frame_mobjects(pde)
        pulse_2 = ax.plot_line_graph(x_values=x_vals, y_values=hist_ok[2], add_vertex_dots=False, line_color=self.accent(), stroke_width=4.4)
        self.play_for_beat(2, Write(pde), Transform(pulse, pulse_2), frac=1.00)

        # Beat 3: Discrete u_i^n and time step delta t
        pulse_4 = ax.plot_line_graph(x_values=x_vals, y_values=hist_ok[4], add_vertex_dots=False, line_color=self.accent(), stroke_width=4.4)
        dt_tag = MathTex(r"u_i^n \xrightarrow{\;\Delta t\;} u_i^{n+1}", font_size=38, color=self.highlight()).move_to([3.85, 1.45, 0.0])
        self.play_for_beat(3, Transform(pulse, pulse_4), Write(dt_tag), frac=1.00)

        # Beat 4 & 5: Explicit FTCS 3-to-1 upward stencil icon on right
        sx = [2.95, 3.85, 4.75]
        y_old, y_new = -0.55, 0.50
        st_old = VGroup(*[Dot([x0, y_old, 0.0], radius=0.095, color=self.accent()) for x0 in sx])
        st_new = Dot([sx[1], y_new, 0.0], radius=0.105, color=self.highlight())
        st_arrs = VGroup(*[Arrow([x0, y_old + 0.12, 0.0], [sx[1], y_new - 0.14, 0.0], buff=0.02, color=self.highlight(), stroke_width=3.2) for x0 in sx])
        st_l_old = MathTex("n", font_size=34, color=self.accent()).next_to(st_old[0], LEFT, buff=0.22)
        st_l_new = MathTex("n+1", font_size=34, color=self.highlight()).next_to(st_new, LEFT, buff=0.45)
        st_grp = VGroup(st_old, st_new, st_arrs, st_l_old, st_l_new)
        self.play_for_beat(4, FadeIn(st_old), FadeIn(st_l_old), Create(st_arrs), FadeIn(st_new), FadeIn(st_l_new), frac=1.00)
        self.play_for_beat(5, Indicate(st_new, color=self.highlight(), scale_factor=1.3), frac=1.00)

        # Beat 6 & 7: Explicit convex weight update equation
        ftcs_eq = MathTex(
            r"u_i^{n+1}", r"=", r"r\,u_{i-1}^n", r"+", r"(1-2r)\,u_i^n", r"+", r"r\,u_{i+1}^n",
            font_size=40, color=self.ink()).to_edge(DOWN, buff=0.36)
        ftcs_eq[0].set_color(self.highlight())
        ftcs_eq[2].set_color(self.accent())
        ftcs_eq[4].set_color(self.highlight())
        ftcs_eq[6].set_color(self.accent())
        self.play_for_beat(6, pde.animate.set_opacity(0.0), frac=0.32)
        self.remove(pde)
        ftcs_eq.set_opacity(0.0)
        self.add_fixed_in_frame_mobjects(ftcs_eq)
        self.play_for_beat(6, ftcs_eq.animate.set_opacity(1.0), frac=1.00)
        self.play_for_beat(7, Indicate(ftcs_eq[4], color=self.highlight()), Indicate(ftcs_eq[2], color=self.accent()), frac=1.00)

        # Beat 8: Spread ratio r = alpha dt / h^2 <= 1/2
        r_eq = MathTex(r"r = \frac{\alpha\,\Delta t}{h^2} \le \frac{1}{2}", font_size=40, color=self.highlight()).move_to([3.85, -1.35, 0.0])
        r_eq.set_opacity(0.0)
        self.add_fixed_in_frame_mobjects(r_eq)
        self.play_for_beat(8, r_eq.animate.set_opacity(1.0), Indicate(r_eq, color=self.highlight()), frac=1.00)

        # Beat 9: Pitch smoothly into twin exact 1:1:1 3D space-time cubes!
        cL = np.array([-3.35, -0.05, 0.0])
        cR = np.array([+3.35, -0.05, 0.0])
        side = 2.80
        yaw0 = 28.0
        cube_L = Cube(side_length=side).set_fill(opacity=0.0).set_stroke(color=self.ink(), width=1.6, opacity=0.68).move_to(cL).rotate(yaw0 * DEGREES, axis=OUT, about_point=cL)
        cube_R = Cube(side_length=side).set_fill(opacity=0.0).set_stroke(color=self.ink(), width=1.6, opacity=0.68).move_to(cR).rotate(yaw0 * DEGREES, axis=OUT, about_point=cR)

        def build_t0(center, hist0, col):
            z0 = center[2] - 0.12 * side
            c = ParametricFunction(
                lambda u_par: np.array([center[0] + (u_par - 0.5) * side, center[1] + 0.5 * side,
                                        z0 + float(np.interp(u_par, x_vals, hist0)) * (0.38 * side)]),
                t_range=[0.0, 1.0, 0.02], color=col, stroke_width=4.2)
            c.rotate(yaw0 * DEGREES, axis=OUT, about_point=center)
            return c

        init_L = build_t0(cL, hist_ok[0], self.accent())
        init_R = build_t0(cR, hist_bad[0], self.accent_alt())
        lab_L = self.make_math(r"r = 0.40", color=self.accent()).move_to([-3.35, 2.48, 0.0])
        lab_R = self.make_math(r"r = 0.60", color=self.accent_alt()).move_to([+3.35, 2.48, 0.0])
        x_3d = self.make_math("x", color=self.ink()).move_to([-2.10, -2.05, 0.0])
        t_3d = self.make_math("t", color=self.highlight()).move_to([-5.70, -1.12, 0.0])
        for m in (lab_L, lab_R, x_3d, t_3d):
            m.set_opacity(0.0)
        self.add_fixed_in_frame_mobjects(lab_L, lab_R, x_3d, t_3d)

        b9_s, _ = self.beat_window(9)
        self.play_to(b9_s + 0.35, FadeOut(fr), FadeOut(z_ln), FadeOut(pulse), FadeOut(x_tag), FadeOut(u_xt), FadeOut(dt_tag), FadeOut(st_grp),
                     ftcs_eq.animate.set_opacity(0.0), r_eq.animate.set_opacity(0.0))
        self.remove(ftcs_eq, r_eq)
        eq_3d = MathTex(r"r = \frac{\alpha\,\Delta t}{h^2} \le \frac{1}{2}", font_size=42, color=self.highlight()).to_edge(DOWN, buff=0.34)
        eq_3d.set_opacity(0.0)
        self.add_fixed_in_frame_mobjects(eq_3d)
        self.move_camera(
            phi=62 * DEGREES, theta=-90 * DEGREES, run_time=0.88,
            added_anims=[FadeIn(cube_L), FadeIn(cube_R), FadeIn(init_L), FadeIn(init_R),
                         lab_L.animate.set_opacity(1.0), lab_R.animate.set_opacity(1.0),
                         x_3d.animate.set_opacity(1.0), t_3d.animate.set_opacity(1.0), eq_3d.animate.set_opacity(1.0)])
        self._used_s += 0.88
        self.play_for_beat(9, frac=1.00)

        # Beat 10: Left serene sapphire 3D waterfall (r = 0.40) sweeps cleanly forward!
        surf_L = _build_3d_spacetime_waterfall(self, cL, side, x_vals, hist_ok, stable=True, yaw_deg=yaw0)
        self.play_for_beat(10, Create(surf_L), FadeOut(init_L), frac=0.68, max_anim_s=2.0)
        self.play_for_beat(
            10, Rotate(cube_L, angle=10 * DEGREES, axis=OUT, about_point=cL),
            Rotate(surf_L, angle=10 * DEGREES, axis=OUT, about_point=cL), frac=1.00, max_anim_s=1.4)

        # Beat 11: Right fiery unstable 3D waterfall (r = 0.60) erupts toward viewer!
        surf_R = _build_3d_spacetime_waterfall(self, cR, side, x_vals, hist_bad, stable=False, yaw_deg=yaw0)
        self.play_for_beat(11, Create(surf_R), FadeOut(init_R), Indicate(lab_R, color=self.accent_alt()), frac=0.68, max_anim_s=2.0)
        self.play_for_beat(
            11, Rotate(cube_R, angle=10 * DEGREES, axis=OUT, about_point=cR),
            Rotate(surf_R, angle=10 * DEGREES, axis=OUT, about_point=cR), frac=1.00, max_anim_s=1.4)

        # Beat 12: Extract coral front zigzag ridge -> pitch cleanly to 2D handoff matching Scene 12!
        ax_b12 = Axes(
            x_range=[0.0, 1.0, 0.5], y_range=[-1.15, 1.15, 1.0],
            x_length=7.0, y_length=3.4,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False})
        ax_b12.move_to([-1.75, 0.20, 0.0])
        fr_b12 = _frame_axes(self, ax_b12, (0.0, 1.0), (-1.15, 1.15), stroke_width=2.2)
        z_b12 = Line(ax_b12.c2p(0.0, 0.0), ax_b12.c2p(1.0, 0.0), color=self.ink(), stroke_width=1.2, stroke_opacity=0.40)
        peak_bad = max(1e-6, float(np.max(np.abs(hist_bad[-1]))))
        zig_norm = hist_bad[-1] / peak_bad
        zig_2d = ax_b12.plot_line_graph(x_values=x_vals, y_values=zig_norm, add_vertex_dots=False, line_color=self.accent_alt(), stroke_width=4.4)
        ridge = surf_R[1]

        t_end = self.cue_seconds() - 0.12
        if t_end - 2.10 > self._used_s + 0.10:
            self.play_to(t_end - 2.10)
        self.move_camera(
            phi=0 * DEGREES, theta=-90 * DEGREES, run_time=0.90,
            added_anims=[headline.animate.set_opacity(0.0), eq_3d.animate.set_opacity(0.0),
                         lab_L.animate.set_opacity(0.0), lab_R.animate.set_opacity(0.0),
                         x_3d.animate.set_opacity(0.0), t_3d.animate.set_opacity(0.0),
                         FadeOut(cube_L), FadeOut(surf_L), FadeOut(cube_R), FadeOut(surf_R[0])])
        self._used_s += 0.90
        self.play_to(max(self._used_s + 0.45, t_end - 0.55), Transform(ridge, zig_2d))
        self.play_to(t_end, FadeIn(fr_b12), FadeIn(z_b12))
        self.pad_to_cue()


# ---------------------------------------------------------------------------
# Scene 12: Von Neumann Fourier Stability Analysis & G(theta) (12 beats)
# ---------------------------------------------------------------------------

class VonNeumannScene(SciVidScene):
    scene_id = "s12_von_neumann"
    default_duration_s = 76.0

    def construct(self):
        from manim import (
            always_redraw, Axes, Create, Dot, DOWN, FadeIn, FadeOut, Indicate,
            Line, MathTex, Transform, UP, ValueTracker, VGroup, Write)

        x_vals, hist_bad = _ftcs_unclipped_states(0.60, n_nodes=19, n_steps=12)
        peak_bad = max(1e-6, float(np.max(np.abs(hist_bad[-1]))))
        zig_norm = hist_bad[-1] / peak_bad

        # Incoming pixel-locked anchor from Scene 11!
        ax_w = Axes(
            x_range=[0.0, 1.0, 0.5], y_range=[-1.15, 1.15, 1.0],
            x_length=7.0, y_length=3.4,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False})
        ax_w.move_to([-1.75, 0.20, 0.0])
        fr_w = _frame_axes(self, ax_w, (0.0, 1.0), (-1.15, 1.15), stroke_width=2.2)
        z_w = Line(ax_w.c2p(0.0, 0.0), ax_w.c2p(1.0, 0.0), color=self.ink(), stroke_width=1.2, stroke_opacity=0.40)
        zig_in = ax_w.plot_line_graph(x_values=x_vals, y_values=zig_norm, add_vertex_dots=False, line_color=self.accent_alt(), stroke_width=4.4)
        self.add(fr_w, z_w, zig_in)

        headline = self.make_text("Fourier modes show why zigzags blow up first")
        headline.to_edge(UP, buff=0.40)

        # Beat 0: Why does r=0.60 attack sharpest zigzag first?
        self.play_for_beat(0, FadeIn(headline), Indicate(zig_in, color=self.accent_alt()), frac=1.00)

        # Beat 1 & 2: Fourier wave e^{i j theta}, grid point j and angle theta = k h
        f_eq = MathTex(r"u_j^n = G^n e^{i j \theta}, \quad \theta = k h", font_size=42, color=self.ink()).to_edge(DOWN, buff=0.36)
        self.play_for_beat(1, Write(f_eq), frac=1.00)
        self.play_for_beat(2, Indicate(f_eq, color=self.highlight()), frac=1.00)

        # Beat 3, 4, 5: Live Fourier wave dial theta: 0 -> pi (zero per-frame LaTeX calls!)
        th_tr = ValueTracker(0.0)
        j_idx = np.arange(19)
        dial_wave = always_redraw(lambda: ax_w.plot_line_graph(
            x_values=x_vals,
            y_values=0.85 * np.cos(j_idx * th_tr.get_value()),
            add_vertex_dots=True,
            vertex_dot_radius=0.055,
            vertex_dot_style={"color": self.highlight()},
            line_color=self.accent() if th_tr.get_value() < 2.3 else self.accent_alt(),
            stroke_width=4.0))
        th_0 = MathTex(r"\theta = 0", font_size=42, color=self.highlight()).move_to([4.05, 0.85, 0.0])
        th_mid = MathTex(r"\theta = 0.20\pi", font_size=42, color=self.highlight()).move_to([4.05, 0.85, 0.0])
        th_pi = MathTex(r"\theta = \pi", font_size=42, color=self.accent_alt()).move_to([4.05, 0.85, 0.0])
        mode_tag = self.make_text("Grid wave dial", color=self.ink()).scale(0.85).move_to([4.05, 1.55, 0.0])

        self.play_for_beat(3, FadeOut(zig_in), FadeIn(dial_wave), FadeIn(mode_tag), FadeIn(th_0), frac=1.00)
        self.play_for_beat(4, th_tr.animate.set_value(0.20 * math.pi), Transform(th_0, th_mid), frac=1.00, max_anim_s=2.0)
        self.play_for_beat(5, th_tr.animate.set_value(math.pi), Transform(th_0, th_pi), frac=1.00, max_anim_s=2.4)

        # Beat 6: Transition cleanly to canonical framed G(theta) chart!
        g_ax, g_shell, line_m1 = _make_g_theta_frame(self)
        r_tr = ValueTracker(0.30)
        g_red = always_redraw(lambda: g_ax.plot(
            lambda th: 1.0 - 4.0 * r_tr.get_value() * (math.sin(th / 2.0) ** 2),
            x_range=[0.0, math.pi if (1.0 + 1.57) / max(1e-6, 4.0 * r_tr.get_value()) >= 1.0
                     else 2.0 * math.asin(math.sqrt(max(0.0, (1.0 + 1.57) / max(1e-6, 4.0 * r_tr.get_value()))))],
            color=self.accent_alt(), stroke_width=4.6))
        r_badge = MathTex(r"r = 0.30", font_size=44, color=self.highlight()).move_to([4.25, 1.55, 0.0])
        r_badge_60 = MathTex(r"r = 0.60", font_size=44, color=self.highlight()).move_to([4.25, 1.55, 0.0])
        self.play_for_beat(
            6, FadeOut(fr_w), FadeOut(z_w), FadeOut(dial_wave), FadeOut(mode_tag), FadeOut(th_0),
            FadeIn(g_shell), FadeIn(r_badge), frac=1.00)

        # Beat 7: Write G_FTCS(theta) = 1 - 4 r sin^2(theta/2) and reveal curve at r = 0.30
        g_eq = MathTex(
            r"G_{\mathrm{FTCS}}(\theta) = 1 - 4r\sin^2\!\left(\frac{\theta}{2}\right)",
            r",\quad |G(\theta)| \le 1",
            font_size=40, color=self.ink()).to_edge(DOWN, buff=0.32)
        g_eq[0].set_color(self.accent_alt())
        g_eq[1].set_color(self.accent())
        self.play_for_beat(7, FadeOut(f_eq), Write(g_eq[0]), Create(g_red), frac=1.00)

        # Beat 8: |G(theta)| <= 1 calm band
        self.play_for_beat(8, Write(g_eq[1]), Indicate(line_m1, color=self.accent_alt()), frac=1.00)

        # Beat 9: Sweep r: 0.30 -> 0.60 watching theta=pi plunge below -1!
        self.play_for_beat(9, r_tr.animate.set_value(0.60), Transform(r_badge, r_badge_60), frac=1.00, max_anim_s=2.4)

        # Beat 10: Mark G(pi) = -1.40 in coral danger zone!
        pi_dot = Dot(g_ax.c2p(math.pi, -1.40), radius=0.105, color=self.accent_alt())
        pi_lab = MathTex(r"G(\pi) = -1.40", font_size=38, color=self.accent_alt()).move_to([4.25, 0.40, 0.0])
        self.play_for_beat(10, FadeIn(pi_dot), Write(pi_lab), Indicate(pi_dot, color=self.highlight(), scale_factor=1.35), frac=1.00)

        # Beat 11: dt ~ h^2 constraint -> keep g_shell, g_red (r=0.60), r_badge pixel-locked into Scene 13!
        dt_lim = MathTex(r"\Delta t \le \frac{h^2}{2\alpha}", font_size=38, color=self.highlight()).move_to([4.25, -0.65, 0.0])
        self.play_for_beat(11, Write(dt_lim), frac=0.55)
        self.fade_out_at_end(FadeOut(headline), FadeOut(g_eq), FadeOut(pi_dot), FadeOut(pi_lab), FadeOut(dt_lim))


# ---------------------------------------------------------------------------
# Scene 13: Implicit Backward Euler, Crank-Nicolson & Twin 3D r=1.50 Cubes (12 beats)
# ---------------------------------------------------------------------------

class ImplicitSteppingScene(SciVid3DScene):
    scene_id = "s13_implicit_cn"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            always_redraw, Create, Cube, DEGREES, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, MathTex, OUT, RIGHT, Rotate, Transform, UP, ValueTracker, VGroup, Write)

        self.set_camera_orientation(phi=0 * DEGREES, theta=-90 * DEGREES)

        # Incoming pixel-locked anchor matching Scene 12 end frame!
        g_ax, g_shell, _ = _make_g_theta_frame(self)
        r_tr = ValueTracker(0.60)
        g_red = always_redraw(lambda: g_ax.plot(
            lambda th: 1.0 - 4.0 * r_tr.get_value() * (math.sin(th / 2.0) ** 2),
            x_range=[0.0, math.pi if (1.0 + 1.57) / max(1e-6, 4.0 * r_tr.get_value()) >= 1.0
                     else 2.0 * math.asin(math.sqrt(max(0.0, (1.0 + 1.57) / max(1e-6, 4.0 * r_tr.get_value()))))],
            color=self.accent_alt(), stroke_width=4.6))
        r_badge = MathTex(r"r = 0.60", font_size=44, color=self.highlight()).move_to([4.25, 1.55, 0.0])
        r_badge_15 = MathTex(r"r = 1.50", font_size=44, color=self.highlight()).move_to([4.25, 1.55, 0.0])
        self.add(g_shell, g_red, r_badge)

        headline = self.make_text("Implicit steps stay calm for any time step")
        headline.to_edge(UP, buff=0.40)
        headline.set_opacity(0.0)
        self.add_fixed_in_frame_mobjects(headline)

        # Beat 0: Headline + explicit looks only at old step n
        self.play_for_beat(0, headline.animate.set_opacity(1.0), Indicate(g_red, color=self.accent_alt()), frac=1.00)

        # Beat 1 & 2: Backward Euler writes space stencil at n+1 -> cyan G_BE curve!
        g_be = always_redraw(lambda: g_ax.plot(
            lambda th: 1.0 / (1.0 + 4.0 * r_tr.get_value() * (math.sin(th / 2.0) ** 2)),
            x_range=[0.0, math.pi], color=self.accent(), stroke_width=4.6))
        eq_be = MathTex(r"G_{\mathrm{BE}} = \frac{1}{1+4r\sin^2(\theta/2)}", font_size=36, color=self.accent()).to_edge(DOWN, buff=0.34).shift(LEFT * 3.1)
        leg = VGroup(
            _legend_entry(self, "Explicit", self.accent_alt()),
            _legend_entry(self, "Backward Euler", self.accent()),
            _legend_entry(self, "Crank-Nicolson", self.highlight()),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.28).move_to([4.25, -0.05, 0.0])

        self.play_for_beat(1, FadeIn(leg[0]), FadeIn(leg[1]), frac=1.00)
        self.play_for_beat(2, Write(eq_be), Create(g_be), frac=1.00)

        # Beat 3 & 4: Crank-Nicolson blends 1/2 old + 1/2 new -> gold G_CN curve!
        g_cn = always_redraw(lambda: g_ax.plot(
            lambda th: (1.0 - 2.0 * r_tr.get_value() * (math.sin(th / 2.0) ** 2))
            / (1.0 + 2.0 * r_tr.get_value() * (math.sin(th / 2.0) ** 2)),
            x_range=[0.0, math.pi], color=self.highlight(), stroke_width=4.6))
        eq_cn = MathTex(r"G_{\mathrm{CN}} = \frac{1-2r\sin^2(\theta/2)}{1+2r\sin^2(\theta/2)}", font_size=36, color=self.highlight()).to_edge(DOWN, buff=0.34).shift(RIGHT * 3.1)
        self.play_for_beat(3, FadeIn(leg[2]), Create(g_cn), frac=1.00)
        self.play_for_beat(4, Write(eq_cn), frac=1.00)

        # Beat 5: Live r sweep 0.60 -> 1.50!
        self.play_for_beat(5, r_tr.animate.set_value(1.50), Transform(r_badge, r_badge_15), frac=1.00, max_anim_s=2.4)

        # Beat 6, 7, 8: Highlight cyan BE inside (0,1], gold CN inside [-1,1], unconditional |G|<=1!
        self.play_for_beat(6, Indicate(g_be, color=self.accent()), frac=1.00)
        self.play_for_beat(7, Indicate(g_cn, color=self.highlight()), frac=1.00)
        safe_ok = MathTex(r"|G(\theta)| \le 1\;\forall r>0", font_size=36, color=self.accent()).move_to([4.25, -1.45, 0.0])
        self.play_for_beat(8, Write(safe_ok), frac=1.00)

        # Beat 9 & 10: Pitch smoothly into twin exact 1:1:1 3D space-time cubes at r = 1.50!
        cL = np.array([-3.35, -0.05, 0.0])
        cR = np.array([+3.35, -0.05, 0.0])
        side = 2.80
        yaw0 = 28.0
        cube_L = Cube(side_length=side).set_fill(opacity=0.0).set_stroke(color=self.ink(), width=1.6, opacity=0.68).move_to(cL).rotate(yaw0 * DEGREES, axis=OUT, about_point=cL)
        cube_R = Cube(side_length=side).set_fill(opacity=0.0).set_stroke(color=self.ink(), width=1.6, opacity=0.68).move_to(cR).rotate(yaw0 * DEGREES, axis=OUT, about_point=cR)

        x_vals, hist_ex15 = _ftcs_unclipped_states(1.50, n_nodes=19, n_steps=5)
        _, hist_be15 = _implicit_be_states(1.50, n_nodes=19, n_steps=12)
        surf_L = _build_3d_spacetime_waterfall(self, cL, side, x_vals, hist_ex15, stable=False, yaw_deg=yaw0)
        surf_R = _build_3d_spacetime_waterfall(self, cR, side, x_vals, hist_be15, stable=True, yaw_deg=yaw0)

        lab_L = self.make_text("Explicit, r = 1.50", color=self.accent_alt()).scale(0.86).move_to([-3.35, 2.48, 0.0])
        lab_R = self.make_text("Implicit, r = 1.50", color=self.accent()).scale(0.86).move_to([+3.35, 2.48, 0.0])
        eq_3d = MathTex(r"r = 1.50 > \frac{1}{2}:\quad \text{Implicit stays calm}", font_size=40, color=self.accent()).to_edge(DOWN, buff=0.36)
        for m in (lab_L, lab_R, eq_3d):
            m.set_opacity(0.0)
        self.add_fixed_in_frame_mobjects(lab_L, lab_R, eq_3d)

        b9_s, _ = self.beat_window(9)
        self.play_to(b9_s + 0.35, FadeOut(g_shell), FadeOut(g_red), FadeOut(g_be), FadeOut(g_cn),
                     FadeOut(r_badge), FadeOut(leg), FadeOut(eq_be), FadeOut(eq_cn), FadeOut(safe_ok))
        self.move_camera(
            phi=62 * DEGREES, theta=-90 * DEGREES, run_time=0.85,
            added_anims=[FadeIn(cube_L), FadeIn(cube_R),
                         lab_L.animate.set_opacity(1.0), lab_R.animate.set_opacity(1.0), eq_3d.animate.set_opacity(1.0)])
        self._used_s += 0.85
        self.play_for_beat(9, Create(surf_L), Create(surf_R), frac=1.00, max_anim_s=2.2)

        # Beat 10: Orbit twin 3D cubes contrasting explicit blow-up vs implicit calm!
        self.play_for_beat(
            10,
            Rotate(cube_L, angle=14 * DEGREES, axis=OUT, about_point=cL),
            Rotate(surf_L, angle=14 * DEGREES, axis=OUT, about_point=cL),
            Rotate(cube_R, angle=14 * DEGREES, axis=OUT, about_point=cR),
            Rotate(surf_R, angle=14 * DEGREES, axis=OUT, about_point=cR),
            frac=1.00, max_anim_s=2.2)

        # Beat 11: Clean fade into Scene 14 moving waves
        self.fade_out_at_end(
            headline.animate.set_opacity(0.0), lab_L.animate.set_opacity(0.0),
            lab_R.animate.set_opacity(0.0), eq_3d.animate.set_opacity(0.0),
            FadeOut(cube_L), FadeOut(surf_L), FadeOut(cube_R), FadeOut(surf_R))


# ---------------------------------------------------------------------------
# Scene 14: Moving Waves, CFL, Upwind Dissipation & Lax-Wendroff Dispersion (13 beats)
# ---------------------------------------------------------------------------

class AdvectionWaveScene(SciVidScene):
    scene_id = "s14_advection_waves"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            always_redraw, Arrow, Axes, Create, DashedLine, DOWN, FadeIn,
            FadeOut, Indicate, LEFT, Line, MathTex, RIGHT, UP, ValueTracker,
            VGroup, Write)

        headline = self.make_text("Waves need CFL at most one and fine grids")
        headline.to_edge(UP, buff=0.40)

        x_w, hist_ex, hist_up, hist_lw = _advection_race_states(nu=0.60, n_nodes=81, n_steps=36)
        ax = Axes(
            x_range=[0.0, 1.0, 0.25], y_range=[-0.28, 1.18, 0.5],
            x_length=7.4, y_length=3.9,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False})
        ax.move_to([-1.65, 0.25, 0.0])
        fr = _frame_axes(self, ax, (0.0, 1.0), (-0.28, 1.18), stroke_width=2.2)
        z_ln = Line(ax.c2p(0.0, 0.0), ax.c2p(1.0, 0.0), color=self.ink(), stroke_width=1.2, stroke_opacity=0.35)
        x_lab = self.make_math("x", color=self.ink()).next_to(fr, DOWN, buff=0.14)
        u_lab = self.make_math("u(x,t)", color=self.ink()).next_to(ax.c2p(0.0, 1.18), UP, buff=0.10).align_to(fr, LEFT)

        step_tr = ValueTracker(0.0)

        def interp_hist(hist):
            s = step_tr.get_value()
            i0 = min(len(hist) - 2, max(0, int(s)))
            a = s - i0
            return (1.0 - a) * hist[i0] + a * hist[i0 + 1]

        ex_curve = always_redraw(lambda: ax.plot_line_graph(
            x_values=x_w, y_values=interp_hist(hist_ex), add_vertex_dots=False,
            line_color=self.ink(), stroke_width=3.6))
        c_arrow = Arrow(ax.c2p(0.24, 0.96), ax.c2p(0.46, 0.96), buff=0.0, color=self.highlight(), stroke_width=4.4)
        c_tag = self.make_math("c > 0", color=self.highlight()).next_to(c_arrow, UP, buff=0.08)

        # Beat 0: Wave travels steadily one way at speed c
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr), FadeIn(z_ln), FadeIn(x_lab), FadeIn(u_lab), FadeIn(ex_curve), Create(c_arrow), FadeIn(c_tag), frac=1.00)

        # Beat 1: Advection PDE u_t + c u_x = 0 + brief wave motion
        pde = MathTex(r"u_t + c\,u_x = 0", font_size=self.font_size, color=self.ink()).to_edge(DOWN, buff=0.36)
        self.play_for_beat(1, Write(pde), step_tr.animate.set_value(8.0), frac=1.00)

        # Beat 2 & 3: Central explicit blows up -> Upwind looks left where wave arrives
        up_note = self.make_text("Upwind looks left", color=self.accent()).scale(0.84).move_to([4.15, 1.45, 0.0])
        self.play_for_beat(2, step_tr.animate.set_value(0.0), FadeOut(c_arrow), FadeOut(c_tag), frac=1.00)
        self.play_for_beat(3, FadeIn(up_note), frac=1.00)

        # Beat 4 & 5: CFL ratio nu = c dt / h, |nu| <= 1
        cfl_eq = MathTex(r"\nu = \frac{c\,\Delta t}{h}", r",\quad |\nu| \le 1", font_size=38, color=self.highlight()).move_to([4.15, 0.72, 0.0])
        self.play_for_beat(4, Write(cfl_eq[0]), frac=1.00)
        self.play_for_beat(5, Write(cfl_eq[1]), Indicate(cfl_eq[1], color=self.highlight()), frac=1.00)

        # Beat 6: Launch real numerical wave race at nu = 0.60 (Exact vs Upwind vs Lax-Wendroff)!
        up_curve = always_redraw(lambda: ax.plot_line_graph(
            x_values=x_w, y_values=interp_hist(hist_up), add_vertex_dots=False,
            line_color=self.accent(), stroke_width=4.2))
        lw_curve = always_redraw(lambda: ax.plot_line_graph(
            x_values=x_w, y_values=interp_hist(hist_lw), add_vertex_dots=False,
            line_color=self.highlight(), stroke_width=4.0))
        leg = VGroup(
            _legend_entry(self, "Exact", self.ink()),
            _legend_entry(self, "Upwind", self.accent()),
            _legend_entry(self, "Lax-Wendroff", self.highlight()),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.26).move_to([4.15, -1.05, 0.0])
        self.play_for_beat(6, FadeOut(up_note), FadeIn(leg), FadeIn(up_curve), FadeIn(lw_curve), step_tr.animate.set_value(36.0), frac=1.00, max_anim_s=2.8)

        # Beat 7: Cyan Upwind smears peak (dissipation)
        diss_tag = self.make_text("Dissipation", color=self.accent()).scale(0.84).move_to([4.15, 1.45, 0.0])
        self.play_for_beat(7, FadeIn(diss_tag), Indicate(leg[1], color=self.accent()), frac=1.00)

        # Beat 8: Gold Lax-Wendroff keeps height but leaves trailing ripples (dispersion)
        disp_tag = self.make_text("Dispersion", color=self.highlight()).scale(0.84).move_to([4.15, 1.45, 0.0])
        self.play_for_beat(8, FadeOut(diss_tag), FadeIn(disp_tag), Indicate(leg[2], color=self.highlight()), frac=1.00)

        # Beat 9: Transition cleanly to modified wavenumber chart k* h = sin(theta) vs exact theta!
        m_ax = Axes(
            x_range=[0.0, math.pi, math.pi / 2.0], y_range=[0.0, math.pi, math.pi / 2.0],
            x_length=5.4, y_length=3.9,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False})
        m_ax.move_to([-1.65, 0.25, 0.0])
        m_fr = _frame_axes(self, m_ax, (0.0, math.pi), (0.0, math.pi), stroke_width=2.2)
        m_ticks = VGroup()
        m_tlabs = VGroup()
        for v, txt in ((0.0, "0"), (math.pi / 2.0, r"\pi/2"), (math.pi, r"\pi")):
            px = m_ax.c2p(v, 0.0)
            m_ticks.add(Line(px, px + DOWN * 0.10, color=self.ink(), stroke_width=1.8))
            lx_m = MathTex(txt, font_size=32, color=self.ink()).next_to(px, DOWN, buff=0.16)
            if v == 0.0:
                lx_m.shift(RIGHT * 0.12)
            m_tlabs.add(lx_m)
            py = m_ax.c2p(0.0, v)
            m_ticks.add(Line(py, py + LEFT * 0.10, color=self.ink(), stroke_width=1.8))
            ly_m = MathTex(txt, font_size=32, color=self.ink()).next_to(py, LEFT, buff=0.16)
            if v == 0.0:
                ly_m.shift(UP * 0.12)
            m_tlabs.add(ly_m)
        m_x = self.make_math(r"\theta = k h", color=self.ink()).next_to(m_ax.c2p(math.pi / 2.0, 0.0), DOWN, buff=0.52)
        m_y = self.make_math(r"k^* h", color=self.ink()).next_to(m_ax.c2p(0.0, math.pi), UP, buff=0.10).align_to(m_fr, LEFT)

        self.play_for_beat(
            9, FadeOut(fr), FadeOut(z_ln), FadeOut(x_lab), FadeOut(u_lab),
            FadeOut(ex_curve), FadeOut(up_curve), FadeOut(lw_curve), FadeOut(leg), FadeOut(cfl_eq), FadeOut(disp_tag),
            FadeIn(m_fr), FadeIn(m_ticks), FadeIn(m_tlabs), FadeIn(m_x), FadeIn(m_y), frac=1.00)

        # Beat 10: Exact diagonal + modified wavenumber formula k* h = sin(theta) (D_0)
        ex_diag = DashedLine(m_ax.c2p(0.0, 0.0), m_ax.c2p(math.pi, math.pi), color=self.ink(), stroke_width=2.8, dash_length=0.12)
        mod_eq = MathTex(r"k^* h = \sin\theta \;\;(D_0)", font_size=self.font_size, color=self.highlight()).to_edge(DOWN, buff=0.34)
        self.play_for_beat(10, FadeOut(pde), Create(ex_diag), Write(mod_eq), frac=1.00)

        # Beat 11: Plot sin(theta) sagging below diagonal (short waves move slower!)
        sin_curve = m_ax.plot(lambda th: math.sin(th), x_range=[0.0, math.pi], color=self.highlight(), stroke_width=4.6)
        grid_sw = Line([0.0, 0.0, 0.0], [0.55, 0.0, 0.0], color=self.highlight(), stroke_width=5.0)
        grid_lbl = MathTex(r"\sin\theta", font_size=self.font_size, color=self.highlight())
        m_leg = VGroup(
            _legend_entry(self, "Exact speed", self.ink()),
            VGroup(grid_sw, grid_lbl).arrange(RIGHT, buff=0.22),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.30).move_to([3.85, 0.75, 0.0])
        self.play_for_beat(11, Create(sin_curve), FadeIn(m_leg), frac=1.00)

        # Beat 12: Rule of thumb >= 10 grid points per wave -> clean fade out into Scene 15!
        ten_note = self.make_text("Use 10+ points per wave", color=self.accent()).scale(0.86).move_to([3.85, -0.55, 0.0])
        self.play_for_beat(12, FadeIn(ten_note), frac=0.60)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(m_fr), FadeOut(m_ticks), FadeOut(m_tlabs),
            FadeOut(m_x), FadeOut(m_y), FadeOut(ex_diag), FadeOut(sin_curve),
            FadeOut(m_leg), FadeOut(mod_eq), FadeOut(ten_note))


# ---------------------------------------------------------------------------
# Scene 15: Full 4-Part Visual Roadmap Recap & 18-Slide Live Studio CTA (7 beats)
# ---------------------------------------------------------------------------

class FullRecapCtaScene(SciVidScene):
    scene_id = "s15_recap_cta"
    default_duration_s = 54.0

    def construct(self):
        from manim import (
            Axes, DOWN, FadeIn, Indicate, Line, ManimColor, MathTex,
            RoundedRectangle, UP, VGroup)

        headline = self.make_text("Explore all eighteen live finite difference labs")
        headline.to_edge(UP, buff=0.40)

        tile_xs = [-4.65, -1.55, +1.55, +4.65]
        tile_y = 0.85

        # Tile 1: V-Curve miniature
        t1_ax = Axes(x_range=[0, 1, 0.5], y_range=[0, 1, 0.5], x_length=2.3, y_length=1.4,
                     axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}).move_to([tile_xs[0], tile_y, 0.0])
        t1_fr = _frame_axes(self, t1_ax, (0.0, 1.0), (0.0, 1.0), stroke_width=1.6)
        t1_v = VGroup(
            Line(t1_ax.c2p(0.08, 0.85), t1_ax.c2p(0.50, 0.18), color=self.accent(), stroke_width=3.2),
            Line(t1_ax.c2p(0.50, 0.18), t1_ax.c2p(0.92, 0.85), color=self.accent(), stroke_width=3.2),
        )
        t1 = VGroup(t1_fr, t1_v)

        # Tile 2: Real 2D Poisson heatmap
        t2 = _make_mini_2d_plate_tile(self, center=(tile_xs[1], tile_y, 0.0))

        # Tile 3: Real G(theta) stability curves
        t3 = _make_mini_stability_tile(self, center=(tile_xs[2], tile_y, 0.0), r_val=0.60)

        # Tile 4: Real advection wave curves (Exact, Upwind, Lax-Wendroff)
        x_w, h_ex, h_up, h_lw = _advection_race_states(nu=0.60, n_nodes=61, n_steps=28)
        t4_ax = Axes(x_range=[0.0, 1.0, 0.5], y_range=[-0.25, 1.15, 0.5], x_length=2.3, y_length=1.4,
                     axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}).move_to([tile_xs[3], tile_y, 0.0])
        t4_fr = _frame_axes(self, t4_ax, (0.0, 1.0), (-0.25, 1.15), stroke_width=1.6)
        t4 = VGroup(
            t4_fr,
            t4_ax.plot_line_graph(x_values=x_w, y_values=h_ex[-1], add_vertex_dots=False, line_color=self.ink(), stroke_width=2.2),
            t4_ax.plot_line_graph(x_values=x_w, y_values=h_up[-1], add_vertex_dots=False, line_color=self.accent(), stroke_width=2.6),
            t4_ax.plot_line_graph(x_values=x_w, y_values=h_lw[-1], add_vertex_dots=False, line_color=self.highlight(), stroke_width=2.4),
        )

        tiles = [t1, t2, t3, t4]
        titles = ["Stencils", "Matrices & 2D", "Heat & Implicit", "Moving Waves"]
        cards = VGroup()
        for idx, (vis, label) in enumerate(zip(tiles, titles)):
            box = RoundedRectangle(corner_radius=0.16, width=2.82, height=2.55, stroke_color=self.ink(), stroke_width=1.6, stroke_opacity=0.45)
            box.set_fill(ManimColor("#162030"), opacity=0.72)
            box.move_to([tile_xs[idx], tile_y - 0.16, 0.0])
            cap = self.make_text(label, color=self.ink()).scale(0.68).next_to(box.get_bottom(), UP, buff=0.22)
            cards.add(VGroup(box, vis, cap))

        # Beat 0: Zoom back out to full 4-pillar visual roadmap
        self.play_for_beat(0, FadeIn(headline), FadeIn(cards), frac=1.00)

        # Beats 1-4: Highlight each pillar in lockstep with narration!
        for b_i, col in ((1, self.accent()), (2, self.highlight()), (3, self.accent()), (4, self.highlight())):
            self.play_for_beat(
                b_i,
                cards[b_i - 1][0].animate.set_stroke(color=col, width=3.2, opacity=1.0),
                Indicate(cards[b_i - 1], color=col, scale_factor=1.04),
                frac=1.00)

        # Beat 5: Reveal 18-slide live studio callout card (no URLs on screen)
        studio_box = RoundedRectangle(corner_radius=0.14, width=10.6, height=1.12, stroke_color=self.highlight(), stroke_width=2.6)
        studio_box.set_fill(ManimColor("#172336"), opacity=0.90)
        studio_box.move_to([0.0, -1.65, 0.0])
        studio_label = self.make_text("Live Finite Difference Studio (18 Labs)", color=self.highlight()).scale(0.92)
        if studio_label.width > 10.0:
            studio_label.scale_to_fit_width(10.0)
        studio_label.move_to(studio_box.get_center())
        self.play_for_beat(5, FadeIn(studio_box), FadeIn(studio_label), frac=1.00)

        # Beat 6: Point calmly to description links below (no URLs in video) and hold to end
        desc_note = self.make_text("Live studio and open-source code linked below", color=self.accent()).scale(0.84).move_to([0.0, -2.85, 0.0])
        self.play_for_beat(6, FadeIn(desc_note), Indicate(studio_box, color=self.highlight()), frac=0.75)
        self.pad_to_cue()
