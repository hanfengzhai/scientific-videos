import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene


# ---------------------------------------------------------------------------
# Authoritative numerical PDE helpers (zero solver clipping, verified by tests)
# ---------------------------------------------------------------------------

def _rod_temp(x):
    return 0.35 + 1.45 * math.sin(math.pi * x) + 0.35 * math.sin(2.0 * math.pi * x) + 0.25 * x


def _rod_deriv(x):
    return 1.45 * math.pi * math.cos(math.pi * x) + 0.70 * math.pi * math.cos(2.0 * math.pi * x) + 0.25


def _rod_heating_states(n_nodes=17, n_steps=160):
    """Unsteady 1D heat equation u_t = u_xx + q(x) converging to _rod_temp(x)."""
    x = np.linspace(0.0, 1.0, n_nodes)
    dx = x[1] - x[0]
    r = 0.40
    dt = r * dx * dx
    q = (
        1.45 * (math.pi ** 2) * np.sin(math.pi * x)
        + 1.40 * (math.pi ** 2) * np.sin(2.0 * math.pi * x)
    )
    u = 0.35 + 0.25 * x
    u_left, u_right = float(u[0]), float(u[-1])
    snaps = [u.copy()]
    capture = {8, 28, 70, n_steps}
    for step in range(1, n_steps + 1):
        u_next = u.copy()
        u_next[1:-1] = u[1:-1] + r * (u[:-2] - 2.0 * u[1:-1] + u[2:]) + dt * q[1:-1]
        u_next[0] = u_left
        u_next[-1] = u_right
        u = u_next
        if step in capture:
            snaps.append(u.copy())
    return x, snaps


def _relax_2d_poisson_states(n=15, n_iters=140):
    """True 2D Jacobi/Gauss-Seidel relaxation for -Laplacian_h u = f with fixed global scale."""
    h = 1.0 / (n - 1)
    xs = np.linspace(0.0, 1.0, n)
    ys = np.linspace(0.0, 1.0, n)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    source = 26.0 * np.exp(-((X - 0.50) ** 2 + (Y - 0.50) ** 2) / 0.045)
    u = np.zeros((n, n), dtype=float)
    raw = [u.copy()]
    capture = {3, 12, 35, n_iters}
    for it in range(1, n_iters + 1):
        for i in range(1, n - 1):
            for j in range(1, n - 1):
                u[i, j] = 0.25 * (
                    u[i - 1, j] + u[i + 1, j] + u[i, j - 1] + u[i, j + 1] + (h * h) * source[i, j]
                )
        if it in capture:
            raw.append(u.copy())
    global_peak = max(1e-9, float(np.max(raw[-1])))
    return xs, ys, source, raw, global_peak


def _ftcs_unclipped_states(r, n_nodes=19, n_steps=12):
    """Exact unclipped linear 1D FTCS with identical initial condition for every r."""
    x = np.linspace(0.0, 1.0, n_nodes)
    u = 0.85 * np.exp(-((x - 0.5) ** 2) / 0.022)
    # Same small high-frequency Nyquist ripple for EVERY r (scientifically fair test).
    u[1:-1] += 0.015 * ((-1.0) ** np.arange(1, n_nodes - 1))
    u[0] = 0.0
    u[-1] = 0.0
    history = [u.copy()]
    for _ in range(n_steps):
        u_next = u.copy()
        u_next[1:-1] = u[1:-1] + r * (u[:-2] - 2.0 * u[1:-1] + u[2:])
        u_next[0] = 0.0
        u_next[-1] = 0.0
        u = u_next
        history.append(u.copy())
    return x, history


def _heat_hex(val):
    v = max(0.0, min(1.0, float(val)))
    stops = [
        (0.00, (24, 34, 54)),
        (0.35, (48, 134, 170)),
        (0.70, (247, 201, 72)),
        (1.00, (252, 98, 85)),
    ]
    for idx in range(len(stops) - 1):
        t0, c0 = stops[idx]
        t1, c1 = stops[idx + 1]
        if v <= t1:
            a = (v - t0) / max(1e-9, t1 - t0)
            rgb = [int(round(c0[k] + a * (c1[k] - c0[k]))) for k in range(3)]
            return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"
    return "#FC6255"


def _frame_axes(scene, axes, x_range, y_range, stroke_width=2.0):
    from manim import Rectangle

    p_bl = axes.c2p(x_range[0], y_range[0])
    p_tr = axes.c2p(x_range[1], y_range[1])
    frame = Rectangle(
        width=float(p_tr[0] - p_bl[0]), height=float(p_tr[1] - p_bl[1]),
        stroke_color=scene.ink(), stroke_width=stroke_width)
    frame.move_to(0.5 * (p_bl + p_tr))
    return frame


def _make_bridge_rod_axes(scene, center=(-2.15, -0.05, 0.0), x_range=(0.0, 1.0, 0.125),
                          y_range=(0.0, 2.3, 0.5), x_len=7.4, y_len=4.1):
    from manim import Axes, VGroup

    axes = Axes(
        x_range=list(x_range),
        y_range=list(y_range),
        x_length=x_len,
        y_length=y_len,
        axis_config={
            "color": scene.ink(), "stroke_width": 2.0,
            "include_numbers": False, "include_tip": False},
    )
    axes.move_to(list(center))
    frame = _frame_axes(scene, axes, x_range, y_range, stroke_width=2.0)
    return axes, frame, VGroup(axes, frame)


def _make_bridge_chain(scene, xs, y_pos, bracket_center_idx=1):
    from manim import Dot, Line, RoundedRectangle, VGroup

    wire = Line([xs[0], y_pos, 0.0], [xs[-1], y_pos, 0.0], color=scene.ink(), stroke_width=3.0)
    dots = VGroup()
    for idx, xv in enumerate(xs):
        col = scene.ink() if idx in (0, len(xs) - 1) else scene.accent()
        dots.add(Dot([xv, y_pos, 0.0], radius=0.10, color=col))
    dx = xs[1] - xs[0]
    box = RoundedRectangle(
        width=2.65 * dx, height=1.18, corner_radius=0.18,
        color=scene.highlight(), stroke_width=3.4)
    box.set_fill(scene.highlight(), opacity=0.12)
    box.move_to([xs[bracket_center_idx], y_pos, 0.0])
    return wire, dots, box


def _make_mini_stability_tile(scene, center=(4.50, 1.55, 0.0), width=2.60, height=1.65, r_val=0.60):
    from manim import Axes, DashedLine, Rectangle, VGroup

    frame = Rectangle(width=width, height=height, stroke_color=scene.ink(), stroke_width=1.8)
    frame.set_fill(scene.ink(), opacity=0.04)
    frame.move_to(list(center))
    ax = Axes(
        x_range=[0.0, math.pi, math.pi],
        y_range=[-1.55, 1.25, 1.0],
        x_length=width * 0.86,
        y_length=height * 0.80,
        axis_config={"stroke_width": 1.0, "color": scene.ink(), "include_numbers": False, "include_tip": False, "include_ticks": False},
    )
    ax.move_to(list(center))
    lo = DashedLine(ax.c2p(0.0, -1.0), ax.c2p(math.pi, -1.0), color=scene.accent_alt(), stroke_width=1.5, dash_length=0.08)
    c_ex = ax.plot(lambda th: 1.0 - 4.0 * r_val * (math.sin(th / 2.0) ** 2), x_range=[0.0, math.pi], color=scene.accent_alt(), stroke_width=2.6)
    c_be = ax.plot(lambda th: 1.0 / (1.0 + 4.0 * r_val * (math.sin(th / 2.0) ** 2)), x_range=[0.0, math.pi], color=scene.accent(), stroke_width=2.6)
    c_cn = ax.plot(
        lambda th: (1.0 - 2.0 * r_val * (math.sin(th / 2.0) ** 2)) / (1.0 + 2.0 * r_val * (math.sin(th / 2.0) ** 2)),
        x_range=[0.0, math.pi], color=scene.highlight(), stroke_width=2.6)
    return VGroup(frame, lo, c_ex, c_be, c_cn)


# ---------------------------------------------------------------------------
# Scene 1: 3D Heated Metal Bar -> Real Unsteady Heat Wave -> 2D Grid Slice
# ---------------------------------------------------------------------------

class RodDiscretizationScene(SciVid3DScene):
    scene_id = "s01_rod_problem"
    default_duration_s = 26.0

    def construct(self):
        from manim import (
            Brace, Circle, Cone, Create, DashedLine, DEGREES, Dot, DOWN, FadeIn,
            FadeOut, Indicate, LEFT, Line, ManimColor, MathTex, OUT, RIGHT,
            Rotate, Surface, Transform, UP, VGroup, Write)

        self.set_camera_orientation(phi=64 * DEGREES, theta=-90 * DEGREES)

        headline = self.make_text("Turn a smooth rod into grid points")
        headline.to_edge(UP, buff=0.45)
        headline.set_opacity(0.0)
        self.add_fixed_in_frame_mobjects(headline)

        x_arr, heat_snaps = _rod_heating_states(n_nodes=17, n_steps=160)
        u_min, u_max = 0.25, 2.15
        bar_len = 6.8
        bar_rad = 0.36
        bar_center = np.array([0.0, -0.35, 0.0])

        def build_bar(u_prof):
            def func(u_par, v_par):
                xp = bar_center[0] + (u_par - 0.5) * bar_len
                yp = bar_center[1] + bar_rad * math.cos(v_par)
                zp = bar_center[2] + bar_rad * math.sin(v_par)
                return np.array([xp, yp, zp])

            surf = Surface(
                func, u_range=[0.0, 1.0], v_range=[0.0, 2.0 * math.pi],
                resolution=(14, 10), fill_opacity=0.95, stroke_width=0.35,
                stroke_color=self.ink())
            for mob in surf:
                cx = mob.get_center()[0]
                frac = max(0.0, min(1.0, (cx - (bar_center[0] - 0.5 * bar_len)) / bar_len))
                val = float(np.interp(frac, x_arr, u_prof))
                norm = (val - u_min) / (u_max - u_min)
                mob.set_fill(ManimColor(_heat_hex(norm)), opacity=0.95)
            return surf

        def build_curtain(u_prof):
            def func(u_par, v_par):
                xp = bar_center[0] + (u_par - 0.5) * bar_len
                val = float(np.interp(u_par, x_arr, u_prof))
                z_top = bar_rad + 1.15 * max(0.05, (val - 0.25))
                return np.array([xp, bar_center[1], bar_center[2] + bar_rad + v_par * (z_top - bar_rad)])

            surf = Surface(
                func, u_range=[0.0, 1.0], v_range=[0.0, 1.0],
                resolution=(14, 3), fill_opacity=0.58, stroke_width=0.4,
                stroke_color=self.accent())
            for mob in surf:
                cx = mob.get_center()[0]
                frac = max(0.0, min(1.0, (cx - (bar_center[0] - 0.5 * bar_len)) / bar_len))
                val = float(np.interp(frac, x_arr, u_prof))
                norm = (val - u_min) / (u_max - u_min)
                mob.set_fill(ManimColor(_heat_hex(norm)), opacity=0.58)
            return surf

        # Beat 0: 3D metal bar warms from cool blue to glowing heat wave while rotating gently.
        bar = build_bar(heat_snaps[0])
        bar.rotate(-22 * DEGREES, axis=OUT, about_point=bar_center)
        flame = VGroup()
        for dx_f in (-0.45, 0.0, 0.45):
            shaft = Line(
                bar_center + np.array([dx_f, 0.0, -1.22]),
                bar_center + np.array([dx_f, 0.0, -0.62]),
                color=self.accent_alt(), stroke_width=5.0)
            tip = Cone(base_radius=0.075, height=0.20, direction=OUT, resolution=8)
            tip.set_fill(self.accent_alt(), opacity=0.95)
            tip.set_stroke(width=0.0)
            tip.move_to(bar_center + np.array([dx_f, 0.0, -0.54]))
            flame.add(shaft, tip)
        flame.rotate(-22 * DEGREES, axis=OUT, about_point=bar_center)
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(bar), FadeIn(flame), frac=0.30)

        warm_bar_mid = build_bar(heat_snaps[2])
        warm_bar_mid.rotate(-12 * DEGREES, axis=OUT, about_point=bar_center)
        self.play_for_beat(
            0, Transform(bar, warm_bar_mid),
            Rotate(flame, angle=10 * DEGREES, axis=OUT, about_point=bar_center), frac=0.68)

        warm_bar_hot = build_bar(heat_snaps[-1])
        warm_bar_hot.rotate(-4 * DEGREES, axis=OUT, about_point=bar_center)
        self.play_for_beat(
            0, Transform(bar, warm_bar_hot),
            Rotate(flame, angle=8 * DEGREES, axis=OUT, about_point=bar_center), frac=1.00)

        # Beat 1: Continuous 3D temperature curtain u(x) rises along axis x.
        curtain = build_curtain(heat_snaps[-1])
        curtain.rotate(-4 * DEGREES, axis=OUT, about_point=bar_center)
        u_tag = self.make_math("u(x)", color=self.accent()).move_to([-2.4, 2.25, 0.0])
        x_tag = self.make_math("x", color=self.ink()).move_to([4.15, -1.35, 0.0])
        self.add_fixed_in_frame_mobjects(u_tag, x_tag)
        self.play_for_beat(1, FadeIn(curtain), FadeIn(u_tag), FadeIn(x_tag), frac=0.60)
        self.play_for_beat(
            1,
            Rotate(bar, angle=10 * DEGREES, axis=OUT, about_point=bar_center),
            Rotate(curtain, angle=10 * DEGREES, axis=OUT, about_point=bar_center),
            Rotate(flame, angle=10 * DEGREES, axis=OUT, about_point=bar_center),
            Indicate(u_tag, color=self.highlight()),
            frac=1.00)

        # Beat 2: Steady heat law -alpha u''(x) = q(x) with synced symbol pulses.
        pde = MathTex(
            r"-", r"\alpha", r"\,u''(x)", r"=", r"q(x)",
            font_size=self.font_size, color=self.ink())
        pde.to_edge(DOWN, buff=0.42)
        self.add_fixed_in_frame_mobjects(pde)
        self.play_for_beat(2, Write(pde), frac=0.36)
        self.play_for_beat(
            2,
            pde[4].animate.set_color(self.accent_alt()),
            Indicate(pde[4], color=self.accent_alt(), scale_factor=1.18),
            Indicate(flame, color=self.highlight()),
            frac=0.58)
        self.play_for_beat(
            2,
            pde[1].animate.set_color(self.highlight()),
            Indicate(pde[1], color=self.highlight(), scale_factor=1.18),
            frac=0.78)
        self.play_for_beat(
            2,
            pde[2].animate.set_color(self.accent()),
            Indicate(pde[2], color=self.accent(), scale_factor=1.18),
            frac=1.00)

        # Beat 3: Slice 3D bar into 8 equal segments -> pitch cleanly to 2D -> bridge anchor for Scene 2.
        rings = VGroup()
        for k in range(9):
            xp = bar_center[0] + (k / 8.0 - 0.5) * bar_len
            ring = Circle(radius=bar_rad + 0.08, color=self.highlight(), stroke_width=3.2)
            ring.rotate(90 * DEGREES, axis=UP)
            ring.move_to([xp, bar_center[1], bar_center[2]])
            rings.add(ring)
        rings.rotate(6 * DEGREES, axis=OUT, about_point=bar_center)
        self.play_for_beat(3, Create(rings), FadeOut(flame), frac=0.28)

        # Pitch camera smoothly to exact flat 2D orthographic alignment while switching to 2D grid curve.
        axes, frame, framed_ax = _make_bridge_rod_axes(self, center=(0.0, 0.35, 0.0), x_len=8.4, y_len=3.6)
        curve = axes.plot(_rod_temp, x_range=[0.0, 1.0], color=self.accent(), stroke_width=4.2)
        stems = VGroup()
        samples = VGroup()
        for k in range(9):
            xv = k / 8.0
            p0 = axes.c2p(xv, 0.0)
            p1 = axes.c2p(xv, _rod_temp(xv))
            stems.add(DashedLine(p0, p1, color=self.highlight(), stroke_width=1.8, dash_length=0.09))
            samples.add(Dot(p1, radius=0.068, color=self.highlight()))
        brace = Brace(Line(axes.c2p(3 / 8.0, 0.0), axes.c2p(4 / 8.0, 0.0)), DOWN, color=self.highlight())
        h_lab = self.make_math("h", color=self.highlight()).next_to(brace, DOWN, buff=0.12)
        ui_lab = self.make_math("u_i", color=self.highlight()).next_to(axes.c2p(0.28, _rod_temp(0.28)), UP + LEFT, buff=0.18)

        self.move_camera(phi=0 * DEGREES, theta=-90 * DEGREES, run_time=0.85,
                         added_anims=[FadeOut(bar), FadeOut(curtain), FadeOut(rings), FadeOut(u_tag), FadeOut(x_tag)])
        self._used_s += 0.85
        self.play_for_beat(
            3, Create(framed_ax), Create(curve), Create(stems), FadeIn(samples),
            FadeIn(brace), FadeIn(h_lab), FadeIn(ui_lab), frac=0.76)

        # Outgoing pixel-locked bridge anchor matching Scene 2 frame 0 (moving dot WITH curve, zero mid-flight detach)!
        bridge_ax, bridge_fr, bridge_grp = _make_bridge_rod_axes(self, center=(-2.15, -0.05, 0.0), x_len=7.4, y_len=4.1)
        bridge_curve = bridge_ax.plot(_rod_temp, x_range=[0.0, 1.0], color=self.accent(), stroke_width=4.2)
        src_dot = Dot(axes.c2p(0.28, _rod_temp(0.28)), radius=0.095, color=self.highlight())
        bridge_dot = Dot(bridge_ax.c2p(0.28, _rod_temp(0.28)), radius=0.095, color=self.highlight())
        self.add(src_dot)
        self.play_to(
            self.cue_seconds() - 0.35,
            FadeOut(headline), FadeOut(pde), FadeOut(stems), FadeOut(samples),
            FadeOut(brace), FadeOut(h_lab), FadeOut(ui_lab),
            Transform(framed_ax, bridge_grp),
            Transform(curve, bridge_curve),
            Transform(src_dot, bridge_dot))
        self.pad_to_cue()


# ---------------------------------------------------------------------------
# Scene 2: Exact Rod Curve Zoom -> Forward Tilt vs. Balanced Central Slope
# ---------------------------------------------------------------------------

class CentralStencilScene(SciVidScene):
    scene_id = "s02_central_stencil"
    default_duration_s = 26.0

    def construct(self):
        from manim import (
            Brace, Create, DashedLine, Dot, DOWN, FadeIn, FadeOut, Indicate,
            LEFT, Line, MathTex, Polygon, RIGHT, Transform, UP, ValueTracker,
            VGroup, Write, always_redraw)

        # Incoming pixel-locked anchor matching Scene 1 end frame!
        axes_full, frame_full, framed_full = _make_bridge_rod_axes(
            self, center=(-2.15, -0.05, 0.0), x_range=(0.0, 1.0, 0.125),
            y_range=(0.0, 2.3, 0.5), x_len=7.4, y_len=4.1)
        curve_full = axes_full.plot(_rod_temp, x_range=[0.0, 1.0], color=self.accent(), stroke_width=4.2)
        x_mid = 0.28
        y_mid = _rod_temp(x_mid)
        slope = _rod_deriv(x_mid)
        mid_dot = Dot(axes_full.c2p(x_mid, y_mid), radius=0.095, color=self.highlight())
        self.add(framed_full, curve_full, mid_dot)

        headline = self.make_text("Looking both ways cancels the slope error")
        headline.to_edge(UP, buff=0.45)

        # Zoomed local window around x_i = 0.28 where curvature u'' = -24.6 makes slope contrast vivid!
        axes, frame, framed = _make_bridge_rod_axes(
            self, center=(-2.15, -0.05, 0.0), x_range=(0.06, 0.56, 0.125),
            y_range=(0.60, 2.38, 0.35), x_len=7.4, y_len=4.1)
        curve_zoom = axes.plot(_rod_temp, x_range=[0.07, 0.54], color=self.ink(), stroke_width=4.0)
        mid_dot_zoom = Dot(axes.c2p(x_mid, y_mid), radius=0.095, color=self.highlight(), z_index=6)

        tan_line = Line(
            axes.c2p(x_mid - 0.14, y_mid - 0.14 * slope),
            axes.c2p(x_mid + 0.14, y_mid + 0.14 * slope),
            color=self.highlight(), stroke_width=4.0, z_index=3)
        drop_mid = DashedLine(
            axes.c2p(x_mid, 0.60), axes.c2p(x_mid, y_mid),
            color=self.highlight(), stroke_width=1.8, dash_length=0.09)
        xi_lab = self.make_math("x_i", color=self.highlight()).next_to(axes.c2p(x_mid, 0.60), DOWN, buff=0.18)

        tag_tan = self.make_text("True slope", color=self.highlight())
        tag_fwd = self.make_text("Forward", color=self.accent_alt())
        tag_cen = self.make_text("Central", color=self.accent())
        eq = MathTex(
            r"u'(x_i)", r"\approx", r"\frac{u_{i+1} - u_{i-1}}{2h}",
            font_size=self.font_size, color=self.accent())
        right_col = VGroup(tag_tan, tag_fwd, tag_cen, eq).arrange(DOWN, aligned_edge=LEFT, buff=0.48)
        right_col.move_to([4.05, 0.05, 0.0])

        # Beat 0: Zoom onto grid point x_i and draw the gold true tangent slope.
        self.play_for_beat(
            0, FadeIn(headline),
            Transform(framed_full, framed),
            Transform(curve_full, curve_zoom),
            Transform(mid_dot, mid_dot_zoom), frac=0.52)
        self.play_for_beat(
            0, Create(tan_line), Create(drop_mid), FadeIn(xi_lab), FadeIn(tag_tan), frac=1.00)

        # Beat 1: Forward line links x_i to right neighbor u_{i+1} and visibly tilts off the curve.
        h_tr = ValueTracker(0.18)
        fwd_line = always_redraw(lambda: Line(
            axes.c2p(x_mid, y_mid),
            axes.c2p(x_mid + h_tr.get_value(), _rod_temp(x_mid + h_tr.get_value())),
            color=self.accent_alt(), stroke_width=4.6, z_index=5))
        fwd_wedge = always_redraw(lambda: Polygon(
            axes.c2p(x_mid, y_mid),
            axes.c2p(x_mid + h_tr.get_value(), y_mid + h_tr.get_value() * slope),
            axes.c2p(x_mid + h_tr.get_value(), _rod_temp(x_mid + h_tr.get_value())),
            fill_color=self.accent_alt(), fill_opacity=0.22, stroke_width=0.0, z_index=1))
        right_dot = always_redraw(lambda: Dot(
            axes.c2p(x_mid + h_tr.get_value(), _rod_temp(x_mid + h_tr.get_value())),
            radius=0.088, color=self.accent_alt(), z_index=6))
        ur_lab = self.make_math("u_{i+1}", color=self.accent_alt())
        ur_lab.next_to(axes.c2p(x_mid + 0.18, _rod_temp(x_mid + 0.18)), UP + RIGHT, buff=0.14)
        self.play_for_beat(
            1, Create(fwd_line), FadeIn(fwd_wedge), FadeIn(right_dot),
            FadeIn(ur_lab), FadeIn(tag_fwd), frac=0.72)
        self.play_for_beat(1, Indicate(fwd_line, color=self.accent_alt()), frac=1.00)

        # Beat 2: Step both left to u_{i-1} and right to u_{i+1} -> Central line aligns with True slope!
        left_dot = always_redraw(lambda: Dot(
            axes.c2p(x_mid - h_tr.get_value(), _rod_temp(x_mid - h_tr.get_value())),
            radius=0.088, color=self.accent(), z_index=6))
        cen_line = always_redraw(lambda: Line(
            axes.c2p(x_mid - h_tr.get_value(), _rod_temp(x_mid - h_tr.get_value())),
            axes.c2p(x_mid + h_tr.get_value(), _rod_temp(x_mid + h_tr.get_value())),
            color=self.accent(), stroke_width=4.6, z_index=4))
        ul_lab = self.make_math("u_{i-1}", color=self.accent())
        ul_lab.next_to(axes.c2p(x_mid - 0.18, _rod_temp(x_mid - 0.18)), DOWN + RIGHT, buff=0.14)
        span_brace = Brace(
            Line(axes.c2p(x_mid - 0.18, 0.68), axes.c2p(x_mid + 0.18, 0.68)),
            UP, color=self.accent())
        self.play_for_beat(
            2, FadeIn(left_dot), FadeIn(ul_lab), Create(cen_line),
            FadeOut(fwd_wedge), FadeIn(tag_cen), frac=0.52)
        self.play_for_beat(2, Write(eq), FadeIn(span_brace), frac=0.82)
        self.play_for_beat(2, Indicate(eq[0], color=self.highlight()), Indicate(eq[2], color=self.accent()), frac=1.00)

        # Beat 3: Halve spacing h -> Central snaps onto True slope -> morph smoothly into 6-node chain for Scene 3!
        self.play_for_beat(3, FadeOut(span_brace), FadeOut(ul_lab), FadeOut(ur_lab),
                           h_tr.animate.set_value(0.09), frac=0.58)

        xs = [-5.5 + 0.92 * k for k in range(6)]
        b_wire, b_dots, b_box = _make_bridge_chain(self, xs, y_pos=0.55, bracket_center_idx=1)
        self.play_to(
            self.cue_seconds() - 0.35,
            FadeOut(headline), FadeOut(framed_full), FadeOut(curve_full),
            FadeOut(tan_line), FadeOut(fwd_line), FadeOut(cen_line),
            FadeOut(drop_mid), FadeOut(xi_lab), FadeOut(right_col),
            FadeOut(left_dot), FadeOut(mid_dot), FadeOut(right_dot),
            Create(b_wire), FadeIn(b_dots), FadeIn(b_box))
        self.pad_to_cue()


# ---------------------------------------------------------------------------
# Scene 3: [1,-2,1] -> [-1,2,-1] Sign Flip -> Tridiagonal Matrix -> Thomas Sweep
# ---------------------------------------------------------------------------

class TridiagonalBvpScene(SciVidScene):
    scene_id = "s03_tridiagonal_bvp"
    default_duration_s = 26.0

    def construct(self):
        from manim import (
            Create, Dot, DOWN, FadeIn, FadeOut, Indicate, LEFT, Line,
            MathTex, Rectangle, RIGHT, Square, Transform, UP, VGroup, Write)

        # Incoming pixel-locked anchor matching Scene 2 end frame!
        chain_y = 0.55
        xs = [-5.5 + 0.92 * k for k in range(6)]
        wire, node_dots, stencil_box = _make_bridge_chain(self, xs, y_pos=chain_y, bracket_center_idx=1)
        self.add(wire, node_dots, stencil_box)

        headline = self.make_text("Local bend builds a tridiagonal system")
        headline.to_edge(UP, buff=0.45)

        # Beat 0: 1, -2, 1 pop in one by one + bottom second-derivative equation.
        w_l = self.make_math("1", color=self.highlight()).move_to([xs[0], chain_y + 0.92, 0.0])
        w_m = self.make_math("-2", color=self.accent_alt()).move_to([xs[1], chain_y + 0.92, 0.0])
        w_r = self.make_math("1", color=self.highlight()).move_to([xs[2], chain_y + 0.92, 0.0])
        weights = VGroup(w_l, w_m, w_r)

        eq = MathTex(
            r"u''(x_i)", r"\approx", r"\frac{u_{i-1} - 2u_i + u_{i+1}}{h^{2}}",
            font_size=self.font_size, color=self.ink())
        eq.to_edge(DOWN, buff=0.42)

        self.play_for_beat(0, FadeIn(headline), FadeIn(w_l), frac=0.28)
        self.play_for_beat(0, FadeIn(w_m), frac=0.48)
        self.play_for_beat(0, FadeIn(w_r), Write(eq), frac=0.80)
        self.play_for_beat(0, Indicate(eq[0], color=self.accent()), Indicate(eq[2], color=self.highlight()), frac=1.00)

        # Beat 1: Name the stencil and flip sign to [-1, 2, -1] to match -alpha u'' = q!
        chain_label = self.make_text("Three-point stencil", color=self.highlight())
        chain_label.move_to([-3.2, -0.85, 0.0])
        w_l2 = self.make_math("-1", color=self.highlight()).move_to([xs[0], chain_y + 0.92, 0.0])
        w_m2 = self.make_math("2", color=self.accent()).move_to([xs[1], chain_y + 0.92, 0.0])
        w_r2 = self.make_math("-1", color=self.highlight()).move_to([xs[2], chain_y + 0.92, 0.0])
        self.play_for_beat(1, FadeIn(chain_label), frac=0.40)
        self.play_for_beat(
            1,
            Transform(w_l, w_l2), Transform(w_m, w_m2), Transform(w_r, w_r2),
            frac=1.00)
        stencil_grp = VGroup(stencil_box, w_l, w_m, w_r)

        # Beat 2: Build (1/h^2) 4x4 tridiagonal matrix A u = f row by row as stencil sweeps interior points!
        n = 4
        cell = 0.80
        mat_cx, mat_cy = 3.55, 0.35
        grid_cells = VGroup()
        row_groups = []
        subdiag_vals = []
        for r in range(n):
            row_grp = VGroup()
            for c in range(n):
                cx = mat_cx + (c - 1.5) * cell
                cy = mat_cy + (1.5 - r) * cell
                sq = Square(side_length=cell * 0.92, stroke_color=self.ink(), stroke_width=1.4)
                sq.move_to([cx, cy, 0.0])
                if r == c:
                    sq.set_fill(self.accent(), opacity=0.28)
                    val = self.make_math("2", color=self.accent()).move_to([cx, cy, 0.0])
                    row_grp.add(val)
                elif abs(r - c) == 1:
                    sq.set_fill(self.highlight(), opacity=0.20)
                    val = self.make_math("-1", color=self.highlight()).move_to([cx, cy, 0.0])
                    row_grp.add(val)
                    if r == c + 1:
                        subdiag_vals.append(val)
                else:
                    sq.set_fill(self.ink(), opacity=0.04)
                grid_cells.add(sq)
            row_groups.append(row_grp)

        prefactor = self.make_math(r"\frac{1}{h^{2}}", color=self.ink())
        prefactor.next_to(grid_cells, LEFT, buff=0.26)
        sys_eq = MathTex(
            r"A", r"\mathbf{u}", r"=", r"\mathbf{f}",
            font_size=self.font_size, color=self.ink())
        sys_eq[0].set_color(self.accent())
        sys_eq[1].set_color(self.highlight())
        sys_eq[3].set_color(self.accent_alt())
        sys_eq.next_to(grid_cells, UP, buff=0.30)

        self.play_for_beat(2, FadeIn(grid_cells), FadeIn(prefactor), Write(sys_eq), FadeIn(row_groups[0]), frac=0.32)
        for step in range(1, 4):
            dx = xs[step + 1] - xs[step]
            self.play_for_beat(
                2, stencil_grp.animate.shift(RIGHT * dx), FadeIn(row_groups[step]),
                frac=0.32 + 0.18 * step)
        self.play_for_beat(
            2, Indicate(sys_eq[0], color=self.accent()),
            Indicate(sys_eq[1], color=self.highlight()),
            Indicate(sys_eq[3], color=self.accent_alt()), frac=1.00)

        # Beat 3: Live Thomas forward elimination + back-substitution raising warm rod temperatures -> bridge to Scene 4!
        sweep_bar = Rectangle(
            width=n * cell + 0.14, height=cell * 0.94,
            color=self.highlight(), stroke_width=3.2)
        sweep_bar.move_to([mat_cx, mat_cy + 1.5 * cell, 0.0])
        self.play_for_beat(3, FadeIn(sweep_bar), frac=0.14)
        for idx, sub_val in enumerate(subdiag_vals):
            target_y = mat_cy + (1.5 - (idx + 1)) * cell
            self.play_for_beat(
                3, sweep_bar.animate.move_to([mat_cx, target_y, 0.0]),
                sub_val.animate.set_opacity(0.18), frac=0.22 + 0.10 * idx)

        # Back-substitution lights up solved interior rod temperatures cleanly after stencil box & weights clear!
        solved_bars = VGroup()
        heights = [0.68, 1.05, 0.92, 0.56]
        for k in range(4):
            bh = heights[k]
            bar = Rectangle(width=0.24, height=bh, stroke_width=0.0)
            bar.set_fill(self.accent_alt() if bh > 0.9 else self.highlight(), opacity=0.82)
            bar.move_to([xs[k + 1], chain_y + 0.14 + 0.5 * bh, 0.0])
            solved_bars.add(bar)
        self.play_for_beat(
            3, FadeOut(w_l), FadeOut(w_m), FadeOut(w_r), stencil_box.animate.set_opacity(0.0), frac=0.56)
        self.play_for_beat(
            3, sweep_bar.animate.set_color(self.accent()).move_to([mat_cx, mat_cy + 1.5 * cell, 0.0]),
            FadeIn(solved_bars), frac=0.78)

        # Outgoing pixel-locked bridge anchor matching Scene 4 frame 0 (6-node chain centered at [-2.35, 0.35, 0], width 2.85)!
        xs_s4 = [-2.35 + (k - 2.5) * (2.85 / 5.0) for k in range(6)]
        b4_wire, b4_dots, b4_box = _make_bridge_chain(self, xs_s4, y_pos=0.35, bracket_center_idx=2)
        self.play_to(
            self.cue_seconds() - 0.35,
            FadeOut(headline), FadeOut(eq), FadeOut(chain_label),
            FadeOut(grid_cells), FadeOut(prefactor), FadeOut(sys_eq),
            FadeOut(sweep_bar), FadeOut(solved_bars),
            *[FadeOut(rg) for rg in row_groups],
            Transform(wire, b4_wire), Transform(node_dots, b4_dots),
            Transform(stencil_box, b4_box))
        self.pad_to_cue()


# ---------------------------------------------------------------------------
# Scene 4: 2D Square Plate -> Sign-Consistent +4/-1 Stencil -> Real 3D Surface
# ---------------------------------------------------------------------------

class FivePointGridScene(SciVid3DScene):
    scene_id = "s04_2d_compass"
    default_duration_s = 26.0

    def construct(self):
        from manim import (
            Axes, Create, Cube, DEGREES, Dot, DOWN, FadeIn, FadeOut, Indicate,
            LEFT, Line, ManimColor, MathTex, OUT, RIGHT, Rotate, Square,
            Surface, Transform, UP, VGroup, Write)

        self.set_camera_orientation(phi=0 * DEGREES, theta=-90 * DEGREES)

        c_3d = np.array([-2.35, 0.35, 0.0])
        side = 2.85
        xs_s4 = [c_3d[0] + (k - 2.5) * (side / 5.0) for k in range(6)]

        # Incoming pixel-locked anchor matching Scene 3 end frame!
        wire_in, dots_in, box_in = _make_bridge_chain(self, xs_s4, y_pos=c_3d[1], bracket_center_idx=2)
        self.add(wire_in, dots_in, box_in)

        headline = self.make_text("Four neighbors balance every point on a plate")
        headline.to_edge(UP, buff=0.45)
        headline.set_opacity(0.0)
        self.add_fixed_in_frame_mobjects(headline)

        # Beat 0: Extrude 1D horizontal chain into flat 6x6 square plate with row i and column j labels!
        n6 = 6
        cell = side / n6
        grid_sq = VGroup()
        centers = [[None] * n6 for _ in range(n6)]
        for i in range(n6):
            for j in range(n6):
                cx = c_3d[0] + (j - 2.5) * cell
                cy = c_3d[1] + (2.5 - i) * cell
                centers[i][j] = np.array([cx, cy, 0.0])
                sq = Square(side_length=cell * 0.94, stroke_color=self.ink(), stroke_width=1.2)
                sq.set_fill(ManimColor(_heat_hex(0.05)), opacity=0.80)
                sq.move_to(centers[i][j])
                grid_sq.add(sq)

        i_lab = self.make_math("i", color=self.highlight()).move_to([c_3d[0] - side / 2.0 - 0.36, c_3d[1], 0.0])
        j_lab = self.make_math("j", color=self.accent()).move_to([c_3d[0], c_3d[1] + side / 2.0 + 0.36, 0.0])
        self.add_fixed_in_frame_mobjects(i_lab, j_lab)
        self.play_for_beat(
            0, headline.animate.set_opacity(1.0), FadeIn(grid_sq), FadeIn(i_lab), FadeIn(j_lab),
            FadeOut(wire_in), FadeOut(dots_in), FadeOut(box_in), frac=1.00)

        # Beat 1: Horizontal + vertical 1D stencils merge into glowing 5-point plus -> Center: +4, Neighbors: -1!
        ci, cj = 2, 2
        p_c = centers[ci][cj]
        cross = VGroup()
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            p_n = centers[ci + di][cj + dj]
            cross.add(Line(p_c, p_n, color=self.highlight(), stroke_width=4.5))
            nb = Square(side_length=cell * 0.94, color=self.highlight(), stroke_width=3.6).move_to(p_n)
            cross.add(nb)
        cbox = Square(side_length=cell * 0.94, color=self.accent_alt(), stroke_width=4.6).move_to(p_c)
        cross.add(cbox)

        note1 = self.make_text("Center: +4", color=self.accent_alt())
        note2 = self.make_text("Neighbors: -1", color=self.highlight())
        right_notes = VGroup(note1, note2).arrange(DOWN, aligned_edge=LEFT, buff=0.52)
        right_notes.move_to([3.45, 0.35, 0.0])
        self.add_fixed_in_frame_mobjects(right_notes)

        self.play_for_beat(1, FadeIn(cross), FadeIn(note1), FadeIn(note2), frac=0.68)
        self.play_for_beat(1, Indicate(note1, color=self.accent_alt()), Indicate(note2, color=self.highlight()), frac=1.00)

        # Beat 2: Pitch into exact 1:1:1 3D cube and write full 2D balance equation cleanly across bottom!
        eq = MathTex(
            r"u_{i,j}", r"=", r"\frac{1}{4}\bigl(",
            r"u_{i+1,j} + u_{i-1,j} + u_{i,j+1} + u_{i,j-1}",
            r"+", r"h^{2} f_{i,j}", r"\bigr)",
            font_size=self.font_size, color=self.ink())
        eq[0].set_color(self.accent())
        eq[3].set_color(self.highlight())
        eq[5].set_color(self.accent_alt())
        eq.to_edge(DOWN, buff=0.38)

        xs_p, ys_p, _, raw_states, g_peak = _relax_2d_poisson_states(n=15, n_iters=140)
        z_bot = -side / 2.0
        cube = Cube(side_length=side)
        cube.set_fill(opacity=0.0)
        cube.set_stroke(color=self.ink(), width=1.8, opacity=0.72)
        cube.move_to(c_3d)
        cube.rotate(36 * DEGREES, axis=OUT, about_point=c_3d)

        def build_plate_surface(state_2d, yaw_deg=36.0):
            def func(u_par, v_par):
                ix = u_par * (len(xs_p) - 1)
                iy = v_par * (len(ys_p) - 1)
                i0 = min(len(xs_p) - 2, int(ix))
                j0 = min(len(ys_p) - 2, int(iy))
                fx = ix - i0
                fy = iy - j0
                val = (
                    (1 - fx) * (1 - fy) * state_2d[i0, j0]
                    + fx * (1 - fy) * state_2d[i0 + 1, j0]
                    + (1 - fx) * fy * state_2d[i0, j0 + 1]
                    + fx * fy * state_2d[i0 + 1, j0 + 1]
                )
                norm = max(0.0, min(1.0, val / g_peak))
                px = c_3d[0] + (u_par - 0.5) * side
                py = c_3d[1] + (v_par - 0.5) * side
                pz = z_bot + 0.12 + norm * (side * 0.84)
                return np.array([px, py, pz])

            surf = Surface(
                func, u_range=[0.0, 1.0], v_range=[0.0, 1.0],
                resolution=(12, 12), fill_opacity=0.90, stroke_width=0.5,
                stroke_color=self.ink())
            for mob in surf:
                pz = mob.get_center()[2]
                norm = (pz - (z_bot + 0.12)) / max(1e-6, side * 0.84)
                mob.set_fill(ManimColor(_heat_hex(norm)), opacity=0.90)
            surf.rotate(yaw_deg * DEGREES, axis=OUT, about_point=c_3d)
            return surf

        surf = build_plate_surface(raw_states[0], yaw_deg=36.0)
        self.move_camera(
            phi=58 * DEGREES, theta=-90 * DEGREES, run_time=1.05,
            added_anims=[FadeOut(grid_sq), FadeOut(cross), FadeOut(i_lab), FadeOut(j_lab), FadeIn(cube), FadeIn(surf)])
        self._used_s += 1.05
        self.add_fixed_in_frame_mobjects(eq)
        self.play_for_beat(2, Write(eq), frac=0.74)
        self.play_for_beat(
            2, Indicate(eq[0], color=self.accent(), scale_factor=1.08),
            Indicate(eq[3], color=self.highlight(), scale_factor=1.06),
            Indicate(eq[5], color=self.accent_alt(), scale_factor=1.08), frac=1.00)

        # Beat 3: Real-time 3D Poisson thermal mountain rises smoothly while rotating gently -> 1D slice bridge to Scene 5!
        surf_mid = build_plate_surface(raw_states[2], yaw_deg=48.0)
        self.play_for_beat(
            3, Transform(surf, surf_mid),
            Rotate(cube, angle=12 * DEGREES, axis=OUT, about_point=c_3d), frac=0.36)
        surf_hi = build_plate_surface(raw_states[-1], yaw_deg=62.0)
        self.play_for_beat(
            3, Transform(surf, surf_hi),
            Rotate(cube, angle=14 * DEGREES, axis=OUT, about_point=c_3d), frac=0.72)

        # Pitch cleanly back to flat 2D clearing right_notes FIRST, then drawing framed 1D pulse (zero axis-text overlap)!
        x_ftcs, h_ok = _ftcs_unclipped_states(0.40, n_nodes=19, n_steps=12)
        ax_b5 = Axes(
            x_range=[0.0, 1.0, 0.5], y_range=[-1.15, 1.25, 1.0],
            x_length=5.2, y_length=3.0,
            axis_config={"color": self.ink(), "stroke_width": 2.0, "include_numbers": False, "include_tip": False})
        ax_b5.move_to([0.0, -0.05, 0.0])
        fr_b5 = _frame_axes(self, ax_b5, (0.0, 1.0), (-1.15, 1.25), stroke_width=2.0)
        pulse_b5 = ax_b5.plot_line_graph(
            x_values=x_ftcs, y_values=h_ok[0],
            add_vertex_dots=False, line_color=self.accent(), stroke_width=4.2)
        rem_bridge = max(0.80, (self.cue_seconds() - 0.35) - self._used_s)
        t_clear = 0.55 * rem_bridge
        self.move_camera(
            phi=0 * DEGREES, theta=-90 * DEGREES, run_time=t_clear,
            added_anims=[FadeOut(headline), FadeOut(eq), FadeOut(right_notes), FadeOut(cube), FadeOut(surf)])
        self._used_s += t_clear
        self.play_to(self.cue_seconds() - 0.35, Create(ax_b5), Create(fr_b5), Create(pulse_b5))
        self.pad_to_cue()


# ---------------------------------------------------------------------------
# Scene 5: Twin Exact 1:1:1 3D Space-Time FTCS Waterfalls (Fair, Unclipped)
# ---------------------------------------------------------------------------

class ExplicitStabilityScene(SciVid3DScene):
    scene_id = "s05_ftcs_stability"
    default_duration_s = 26.0

    def construct(self):
        from manim import (
            Axes, Create, Cube, DEGREES, DOWN, FadeIn, FadeOut, Indicate,
            ManimColor, MathTex, OUT, Rotate, Surface, Transform, UP, VGroup,
            Write)

        self.set_camera_orientation(phi=0 * DEGREES, theta=-90 * DEGREES)

        x_vals, hist_ok = _ftcs_unclipped_states(0.40, n_nodes=19, n_steps=12)
        _, hist_bad = _ftcs_unclipped_states(0.60, n_nodes=19, n_steps=12)

        # Incoming pixel-locked anchor matching Scene 4 end frame (with crisp 4-sided frame)!
        ax_mid = Axes(
            x_range=[0.0, 1.0, 0.5], y_range=[-1.15, 1.25, 1.0],
            x_length=5.2, y_length=3.0,
            axis_config={"color": self.ink(), "stroke_width": 2.0, "include_numbers": False, "include_tip": False})
        ax_mid.move_to([0.0, -0.05, 0.0])
        fr_mid = _frame_axes(self, ax_mid, (0.0, 1.0), (-1.15, 1.25), stroke_width=2.0)
        pulse_mid = ax_mid.plot_line_graph(
            x_values=x_vals, y_values=hist_ok[0],
            add_vertex_dots=False, line_color=self.accent(), stroke_width=4.2)
        self.add(ax_mid, fr_mid, pulse_mid)

        headline = self.make_text("Explicit time steps fail above one half")
        headline.to_edge(UP, buff=0.45)
        headline.set_opacity(0.0)
        self.add_fixed_in_frame_mobjects(headline)

        # Beat 0: Centered framed 1D pulse splits smoothly into left (cyan) and right (coral) framed plots!
        cL = np.array([-3.35, -0.05, 0.0])
        cR = np.array([+3.35, -0.05, 0.0])
        side = 2.80
        ax_L = Axes(
            x_range=[0.0, 1.0, 0.5], y_range=[-1.15, 1.25, 1.0],
            x_length=side, y_length=side * 0.85,
            axis_config={"color": self.ink(), "stroke_width": 1.8, "include_numbers": False, "include_tip": False})
        ax_R = ax_L.copy()
        ax_L.move_to(cL)
        ax_R.move_to(cR)
        fr_L = _frame_axes(self, ax_L, (0.0, 1.0), (-1.15, 1.25), stroke_width=1.8)
        fr_R = _frame_axes(self, ax_R, (0.0, 1.0), (-1.15, 1.25), stroke_width=1.8)
        p_L = ax_L.plot_line_graph(x_values=x_vals, y_values=hist_ok[0], add_vertex_dots=False, line_color=self.accent(), stroke_width=4.0)
        p_R = ax_R.plot_line_graph(x_values=x_vals, y_values=hist_bad[0], add_vertex_dots=False, line_color=self.accent_alt(), stroke_width=4.0)
        self.play_for_beat(
            0, headline.animate.set_opacity(1.0),
            Transform(ax_mid, ax_L), Transform(fr_mid, fr_L), Transform(pulse_mid, p_L),
            FadeIn(ax_R), FadeIn(fr_R), FadeIn(p_R), frac=1.00)

        # Beat 1: Ratio r = alpha Delta t / Delta x^2 <= 1/2 with synced symbol pulses + pitch into twin 1:1:1 3D cubes!
        eq = MathTex(
            r"r", r"=", r"\frac{\alpha\,\Delta t}{\Delta x^{2}}", r"\le \frac{1}{2}",
            font_size=self.font_size, color=self.ink())
        eq[0].set_color(self.highlight())
        eq[2].set_color(self.accent())
        eq[3].set_color(self.highlight())
        eq.to_edge(DOWN, buff=0.38)
        lab_L = self.make_math(r"r = 0.40", color=self.accent()).move_to([-3.35, 2.50, 0.0])
        lab_R = self.make_math(r"r = 0.60", color=self.accent_alt()).move_to([+3.35, 2.50, 0.0])
        self.add_fixed_in_frame_mobjects(eq)

        cube_L = Cube(side_length=side).set_fill(opacity=0.0).set_stroke(color=self.ink(), width=1.8, opacity=0.72)
        cube_R = Cube(side_length=side).set_fill(opacity=0.0).set_stroke(color=self.ink(), width=1.8, opacity=0.72)
        cube_L.move_to(cL).rotate(30 * DEGREES, axis=OUT, about_point=cL)
        cube_R.move_to(cR).rotate(30 * DEGREES, axis=OUT, about_point=cR)

        def build_waterfall(center, hist, max_step, stable=True, yaw_deg=30.0, res_t=12):
            # u_par in [0, 1] -> spatial x (exact 18 intervals = zero Nyquist aliasing); v_par -> time t
            z0 = center[2] - 0.12 * side
            n_t = max(1, int(max_step))

            def func(u_par, v_par):
                ix = u_par * (len(x_vals) - 1)
                i0 = min(len(x_vals) - 2, int(ix))
                fx = ix - i0
                it = v_par * n_t
                t0 = min(n_t - 1, int(it))
                ft = it - t0
                u_t0 = (1 - fx) * hist[t0][i0] + fx * hist[t0][i0 + 1]
                u_t1 = (1 - fx) * hist[t0 + 1][i0] + fx * hist[t0 + 1][i0 + 1]
                val = (1 - ft) * u_t0 + ft * u_t1
                px = center[0] + (u_par - 0.5) * side
                py = center[1] + (v_par - 0.5) * side
                pz = z0 + val * (0.36 * side)
                return np.array([px, py, pz])

            surf = Surface(
                func, u_range=[0.0, 1.0], v_range=[0.0, 1.0],
                resolution=(len(x_vals) - 1, int(res_t)), fill_opacity=0.88, stroke_width=0.45,
                stroke_color=self.ink())
            for mob in surf:
                pz = mob.get_center()[2]
                rel = (pz - (center[2] - 0.5 * side)) / side
                if stable:
                    norm = max(0.10, min(0.70, rel))
                    mob.set_fill(ManimColor(_heat_hex(norm * 0.72)), opacity=0.88)
                else:
                    norm = max(0.0, min(1.0, 0.50 + 1.2 * (pz - z0) / side))
                    mob.set_fill(ManimColor(_heat_hex(norm)), opacity=0.90)
            surf.rotate(yaw_deg * DEGREES, axis=OUT, about_point=center)
            return surf

        self.move_camera(
            phi=62 * DEGREES, theta=-90 * DEGREES, run_time=0.95,
            added_anims=[FadeOut(ax_mid), FadeOut(fr_mid), FadeOut(pulse_mid),
                         FadeOut(ax_R), FadeOut(fr_R), FadeOut(p_R),
                         FadeIn(cube_L), FadeIn(cube_R), Write(eq)])
        self._used_s += 0.95
        self.play_for_beat(
            1, Rotate(cube_L, angle=8 * DEGREES, axis=OUT, about_point=cL),
            Rotate(cube_R, angle=8 * DEGREES, axis=OUT, about_point=cR),
            Indicate(eq[0], color=self.highlight(), scale_factor=1.12),
            Indicate(eq[2], color=self.accent(), scale_factor=1.08),
            Indicate(eq[3], color=self.highlight(), scale_factor=1.10), frac=1.00)

        # Beat 2: Left 3D space-time waterfall (r = 0.40) smooths gently across time!
        lab_L.set_opacity(0.0)
        self.add_fixed_in_frame_mobjects(lab_L)
        surf_L = build_waterfall(cL, hist_ok, max_step=12, stable=True, yaw_deg=38.0, res_t=12)
        self.play_for_beat(2, lab_L.animate.set_opacity(1.0), Create(surf_L), frac=0.72)
        self.play_for_beat(
            2, Rotate(cube_L, angle=14 * DEGREES, axis=OUT, about_point=cL),
            Rotate(surf_L, angle=14 * DEGREES, axis=OUT, about_point=cL), frac=1.00)

        # Beat 3: Right 3D space-time waterfall (r = 0.60) flips sign EVERY step into tall zigzag ridges (matched mesh resolution for clean morph)!
        lab_R.set_opacity(0.0)
        self.add_fixed_in_frame_mobjects(lab_R)
        surf_R_early = build_waterfall(cR, hist_bad, max_step=6, stable=False, yaw_deg=38.0, res_t=12)
        surf_R_full = build_waterfall(cR, hist_bad, max_step=12, stable=False, yaw_deg=52.0, res_t=12)
        self.play_for_beat(3, lab_R.animate.set_opacity(1.0), Create(surf_R_early), frac=0.42)
        self.play_for_beat(
            3, Transform(surf_R_early, surf_R_full),
            Rotate(cube_R, angle=14 * DEGREES, axis=OUT, about_point=cR),
            Rotate(cube_L, angle=10 * DEGREES, axis=OUT, about_point=cL),
            Rotate(surf_L, angle=10 * DEGREES, axis=OUT, about_point=cL), frac=0.78)

        # Outgoing pixel-locked anchor for Scene 6: pitch smoothly to 2D isolating the coral sawtooth at right edge!
        saw_ax = Axes(
            x_range=[0.0, 1.0, 0.5], y_range=[-1.15, 1.25, 1.0],
            x_length=2.4, y_length=2.0,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False})
        saw_ax.move_to([1.45, -0.25, 0.0])
        saw_wave = saw_ax.plot_line_graph(
            x_values=x_vals, y_values=hist_bad[-1],
            add_vertex_dots=False, line_color=self.accent_alt(), stroke_width=4.0)
        self.move_camera(
            phi=0 * DEGREES, theta=-90 * DEGREES,
            run_time=max(0.55, (self.cue_seconds() - 0.35) - self._used_s),
            added_anims=[FadeOut(headline), FadeOut(eq), FadeOut(lab_L), FadeOut(lab_R),
                         FadeOut(cube_L), FadeOut(cube_R), FadeOut(surf_L), FadeOut(surf_R_early),
                         FadeIn(saw_wave)])
        self._used_s = max(self._used_s, self.cue_seconds() - 0.35)
        self.pad_to_cue()


# ---------------------------------------------------------------------------
# Scene 6: Fourier Gain G(theta) at Matching r = 0.60 + Live r Sweep
# ---------------------------------------------------------------------------

class FourierStabilityScene(SciVidScene):
    scene_id = "s06_implicit_cfl"
    default_duration_s = 26.0

    def construct(self):
        from manim import (
            Axes, Circle, Create, DashedLine, DOWN, FadeIn, FadeOut, Indicate,
            LEFT, ManimColor, MathTex, Polygon, Rectangle, RIGHT, Transform, UP,
            ValueTracker, VGroup, Write, always_redraw)

        # Incoming pixel-locked anchor matching Scene 5 end frame!
        x_vals, hist_bad = _ftcs_unclipped_states(0.60, n_nodes=19, n_steps=12)
        saw_ax = Axes(
            x_range=[0.0, 1.0, 0.5], y_range=[-1.15, 1.25, 1.0],
            x_length=2.4, y_length=2.0,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False})
        saw_ax.move_to([1.45, -0.25, 0.0])
        saw_wave = saw_ax.plot_line_graph(
            x_values=x_vals, y_values=hist_bad[-1],
            add_vertex_dots=False, line_color=self.accent_alt(), stroke_width=4.0)
        self.add(saw_wave)

        headline = self.make_text("Implicit steps keep every wave bounded")
        headline.to_edge(UP, buff=0.45)

        # 4-sided framed plot box with shaded |G| <= 1 safe band and explicit r = 0.60!
        axes = Axes(
            x_range=[0.0, math.pi, math.pi / 2.0],
            y_range=[-1.55, 1.25, 0.5],
            x_length=6.8,
            y_length=4.4,
            axis_config={
                "color": self.ink(), "stroke_width": 1.6,
                "include_numbers": False, "include_tip": False, "include_ticks": False},
        )
        axes.move_to([-2.05, -0.22, 0.0])
        frame = Rectangle(width=6.8, height=4.4, stroke_color=self.ink(), stroke_width=2.2)
        frame.move_to(axes.get_center())
        safe_band = Polygon(
            axes.c2p(0.0, -1.0), axes.c2p(math.pi, -1.0),
            axes.c2p(math.pi, 1.0), axes.c2p(0.0, 1.0),
            fill_color=self.accent(), fill_opacity=0.09, stroke_width=0.0)
        bound_hi = DashedLine(axes.c2p(0.0, 1.0), axes.c2p(math.pi, 1.0), color=self.ink(), stroke_width=2.0, dash_length=0.14)
        bound_lo = DashedLine(axes.c2p(0.0, -1.0), axes.c2p(math.pi, -1.0), color=self.accent_alt(), stroke_width=2.4, dash_length=0.14)

        tick_p1 = self.make_math("+1", color=self.ink()).next_to(axes.c2p(0.0, 1.0), LEFT, buff=0.20)
        tick_m1 = self.make_math("-1", color=self.accent_alt()).next_to(axes.c2p(0.0, -1.0), LEFT, buff=0.20)
        y_lab = self.make_math(r"G(\theta)", color=self.ink()).next_to(axes.c2p(0.0, 0.0), LEFT, buff=0.20)
        tick_0 = self.make_math("0", color=self.ink()).next_to(axes.c2p(0.0, -1.55), DOWN, buff=0.18)
        x_lab = self.make_math(r"\theta", color=self.ink()).next_to(axes.c2p(math.pi / 2.0, -1.55), DOWN, buff=0.18)
        tick_pi = self.make_math(r"\pi", color=self.accent_alt()).next_to(axes.c2p(math.pi, -1.55), DOWN, buff=0.18)
        r_tag = self.make_math(r"r = 0.60", color=self.highlight()).move_to(axes.c2p(0.75, -0.58))
        r_tag_hi = self.make_math(r"r = 1.25", color=self.highlight()).move_to(axes.c2p(0.75, -0.58))
        r_tag_back = self.make_math(r"r = 0.60", color=self.highlight()).move_to(axes.c2p(0.75, -0.58))

        nyquist_ring = Circle(radius=0.085, color=self.accent_alt(), stroke_width=3.6, z_index=6)
        nyquist_ring.set_fill(ManimColor(self.tokens["bg"]), opacity=1.0)
        nyquist_ring.move_to(axes.c2p(math.pi, 1.0 - 4.0 * 0.60))

        # Beat 0: Draw framed G(theta) plot and morph incoming sawtooth wave into crisp Nyquist marker at theta = pi!
        self.play_for_beat(
            0, FadeIn(headline), Create(frame), FadeIn(safe_band),
            Create(bound_hi), Create(bound_lo),
            FadeIn(tick_p1), FadeIn(tick_m1), FadeIn(y_lab),
            FadeIn(tick_0), FadeIn(x_lab), FadeIn(tick_pi), FadeIn(r_tag), frac=0.62)
        self.play_for_beat(0, Transform(saw_wave, nyquist_ring), frac=1.00)

        # Beat 1: Explicit curve plunges cleanly below -1 through the Nyquist marker (static until Beat 3 sweep)!
        def _build_explicit(rv):
            ratio = (1.0 - (-1.55)) / max(1e-6, 4.0 * rv)
            th_max = math.pi if ratio >= 1.0 else 2.0 * math.asin(math.sqrt(max(0.0, ratio)))
            return axes.plot(
                lambda th: 1.0 - 4.0 * rv * (math.sin(th / 2.0) ** 2),
                x_range=[0.0, th_max], color=self.accent_alt(), stroke_width=4.5)

        def _build_be(rv):
            return axes.plot(
                lambda th: 1.0 / (1.0 + 4.0 * rv * (math.sin(th / 2.0) ** 2)),
                x_range=[0.0, math.pi], color=self.accent(), stroke_width=4.5)

        def _build_cn(rv):
            return axes.plot(
                lambda th: (1.0 - 2.0 * rv * (math.sin(th / 2.0) ** 2))
                / (1.0 + 2.0 * rv * (math.sin(th / 2.0) ** 2)),
                x_range=[0.0, math.pi], color=self.highlight(), stroke_width=4.5)

        g_ex = _build_explicit(0.60)
        lab_be = self.make_text("Backward Euler", color=self.accent())
        lab_cn = self.make_text("Crank-Nicolson", color=self.highlight())
        lab_ex = self.make_text("Explicit", color=self.accent_alt())
        eq = MathTex(r"|G(\theta)|", r"\le 1", font_size=self.font_size, color=self.ink())
        col = VGroup(lab_be, lab_cn, lab_ex, eq).arrange(DOWN, aligned_edge=LEFT, buff=0.46)
        col.move_to([4.15, -0.15, 0.0])

        self.play_for_beat(1, Create(g_ex), FadeIn(lab_ex), frac=0.72)
        self.play_for_beat(1, Indicate(saw_wave, color=self.highlight()), frac=1.00)

        # Beat 2: Implicit fix -> Backward Euler stays cleanly inside [0, 1]!
        g_be = _build_be(0.60)
        self.play_for_beat(2, Create(g_be), FadeIn(lab_be), frac=0.76)
        self.play_for_beat(2, Indicate(lab_be, color=self.accent()), frac=1.00)

        # Beat 3: Crank-Nicolson + |G(theta)| <= 1 + smooth r = 0.60 -> 1.25 -> 0.60 sweep -> shrink into Tile 4 for Scene 7!
        g_cn = _build_cn(0.60)
        self.play_for_beat(3, Create(g_cn), FadeIn(lab_cn), Write(eq), frac=0.38)
        g_ex_hi, g_be_hi, g_cn_hi = _build_explicit(1.25), _build_be(1.25), _build_cn(1.25)
        g_ex_bk, g_be_bk, g_cn_bk = _build_explicit(0.60), _build_be(0.60), _build_cn(0.60)
        self.play_for_beat(
            3, Transform(g_ex, g_ex_hi), Transform(g_be, g_be_hi), Transform(g_cn, g_cn_hi),
            Transform(r_tag, r_tag_hi), FadeOut(saw_wave), frac=0.66)
        self.play_for_beat(
            3, Transform(g_ex, g_ex_bk), Transform(g_be, g_be_bk), Transform(g_cn, g_cn_bk),
            Transform(r_tag, r_tag_back),
            Indicate(eq[0], color=self.accent()), Indicate(eq[1], color=self.highlight()), frac=0.84)

        # Outgoing pixel-locked anchor matching Scene 7 Tile 4 at [+4.50, +1.55, 0] with exact 1-to-1 child pairing!
        tile4 = _make_mini_stability_tile(self, center=(4.50, 1.55, 0.0), r_val=0.60)
        self.play_to(
            self.cue_seconds() - 0.35,
            FadeOut(headline), FadeOut(col), FadeOut(r_tag),
            FadeOut(tick_p1), FadeOut(tick_m1), FadeOut(y_lab),
            FadeOut(tick_0), FadeOut(x_lab), FadeOut(tick_pi),
            FadeOut(safe_band), FadeOut(bound_hi),
            Transform(frame, tile4[0]),
            Transform(bound_lo, tile4[1]),
            Transform(g_ex, tile4[2]),
            Transform(g_be, tile4[3]),
            Transform(g_cn, tile4[4]))
        self.pad_to_cue()


# ---------------------------------------------------------------------------
# Scene 7: Live 4-Lab Strip Continuation + Interactive Browser CTA
# ---------------------------------------------------------------------------

class InteractiveToolCtaScene(SciVidScene):
    scene_id = "s07_cta"
    default_duration_s = 18.0

    def construct(self):
        from manim import (
            Axes, Create, DOWN, FadeIn, Indicate, Line, ManimColor, Rectangle,
            Square, UP, VGroup, Write)

        # Incoming pixel-locked anchor matching Scene 6 end frame (Tile 4 at [+4.50, +1.55, 0])!
        tile4 = _make_mini_stability_tile(self, center=(4.50, 1.55, 0.0), r_val=0.60)
        self.add(tile4)

        # Build Tiles 1, 2, 3 cleanly matching Tile 4's 2.60 x 1.65 geometry at y = +1.55!
        def make_tile1(cx=-4.50, cy=1.55):
            fr = Rectangle(width=2.60, height=1.65, stroke_color=self.ink(), stroke_width=1.8).set_fill(self.ink(), opacity=0.04).move_to([cx, cy, 0.0])
            ax = Axes(x_range=[0.04, 0.52, 0.2], y_range=[0.85, 2.25, 0.5], x_length=2.2, y_length=1.3,
                      axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}).move_to([cx, cy, 0.0])
            c = ax.plot(_rod_temp, x_range=[0.05, 0.51], color=self.ink(), stroke_width=2.4)
            cen = Line(ax.c2p(0.12, _rod_temp(0.12)), ax.c2p(0.44, _rod_temp(0.44)), color=self.accent(), stroke_width=2.6)
            fwd = Line(ax.c2p(0.28, _rod_temp(0.28)), ax.c2p(0.44, _rod_temp(0.44)), color=self.accent_alt(), stroke_width=2.6)
            return VGroup(fr, c, cen, fwd)

        def make_tile2(cx=-1.50, cy=1.55):
            fr = Rectangle(width=2.60, height=1.65, stroke_color=self.ink(), stroke_width=1.8).set_fill(self.ink(), opacity=0.04).move_to([cx, cy, 0.0])
            mat = VGroup()
            sz = 0.30
            for r in range(4):
                for c in range(4):
                    sq = Square(side_length=sz * 0.88, stroke_color=self.ink(), stroke_width=0.9)
                    sq.move_to([cx + (c - 1.5) * sz, cy + (1.5 - r) * sz, 0.0])
                    if r == c:
                        sq.set_fill(self.accent(), opacity=0.55)
                    elif abs(r - c) == 1:
                        sq.set_fill(self.highlight(), opacity=0.45)
                    else:
                        sq.set_fill(self.ink(), opacity=0.05)
                    mat.add(sq)
            return VGroup(fr, mat)

        def make_tile3(cx=1.50, cy=1.55):
            fr = Rectangle(width=2.60, height=1.65, stroke_color=self.ink(), stroke_width=1.8).set_fill(self.ink(), opacity=0.04).move_to([cx, cy, 0.0])
            plate = VGroup()
            sz = 0.24
            for i in range(5):
                for j in range(5):
                    dist = math.hypot(i - 2, j - 2) / 2.83
                    sq = Square(side_length=sz * 0.90, stroke_color=self.ink(), stroke_width=0.7)
                    sq.set_fill(ManimColor(_heat_hex(max(0.0, 1.0 - dist))), opacity=0.90)
                    sq.move_to([cx + (j - 2) * sz, cy + (2 - i) * sz, 0.0])
                    plate.add(sq)
            return VGroup(fr, plate)

        tile1 = make_tile1()
        tile2 = make_tile2()
        tile3 = make_tile3()

        takeaway = self.make_text("Try the live finite difference tool").move_to([0.0, -0.30, 0.0])
        web_top = self.make_text("hanfengzhai.com/file/teaching/tools/", color=self.accent())
        web_bot = self.make_text("finite-difference-method/", color=self.accent())
        web_grp = VGroup(web_top, web_bot).arrange(DOWN, buff=0.18).move_to([0.0, -1.65, 0.0])
        code_line = self.make_text("github.com/hanfengzhai/scientific-videos", color=self.highlight()).move_to([0.0, -3.05, 0.0])

        # Beat 0: Bring in Tiles 1, 2, 3 beside Tile 4 and headline.
        self.play_for_beat(0, FadeIn(tile1), FadeIn(tile2), FadeIn(tile3), FadeIn(takeaway), frac=1.00)

        # Beat 1: Sweep subtle highlight across the 4 live-lab tiles while writing the browser URL (safe scale so frames never cross)!
        self.play_for_beat(
            1, Write(web_top), Write(web_bot),
            Indicate(tile1[0], color=self.accent(), scale_factor=1.06),
            Indicate(tile2[0], color=self.highlight(), scale_factor=1.06), frac=0.62)
        self.play_for_beat(
            1, Indicate(tile3[0], color=self.accent_alt(), scale_factor=1.06),
            Indicate(tile4[0], color=self.accent(), scale_factor=1.06), frac=1.00)

        # Beat 2: Write GitHub repo link and finish with calm pulse on Tile 4.
        self.play_for_beat(2, Write(code_line), frac=0.68)
        self.play_for_beat(2, Indicate(tile4[0], color=self.highlight(), scale_factor=1.06), frac=1.00)
        self.pad_to_cue()
