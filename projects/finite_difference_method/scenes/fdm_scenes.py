import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene


# ---------------------------------------------------------------------------
# Authoritative numerical PDE helpers (zero solver clipping, verified by tests)
# ---------------------------------------------------------------------------

def _rod_temp(x):
    """Exact steady solution u(x) of -u''(x) = q(x) with u(0)=u(1)=0 and strictly positive q(x)>0."""
    return 1.75 * math.sin(math.pi * x) + 0.20 * math.sin(2.0 * math.pi * x)


def _rod_deriv(x):
    return 1.75 * math.pi * math.cos(math.pi * x) + 0.40 * math.pi * math.cos(2.0 * math.pi * x)


def _rod_source(x):
    """Strictly positive heat source q(x) = -u''(x) > 0 everywhere on (0, 1) (since 1.75 > 8*0.20)."""
    return (
        1.75 * (math.pi ** 2) * math.sin(math.pi * x)
        + 0.80 * (math.pi ** 2) * math.sin(2.0 * math.pi * x)
    )


def _rod_heating_states(n_nodes=17, n_steps=400, alpha=1.0):
    """Unsteady 1D heat equation u_t = alpha u_xx + q(x) converging to _rod_temp(x) with u(0)=u(1)=0."""
    x = np.linspace(0.0, 1.0, n_nodes)
    dx = x[1] - x[0]
    r = 0.40
    dt = r * dx * dx / float(alpha)
    q = np.array([_rod_source(float(xi)) for xi in x], dtype=float)
    u = np.zeros(n_nodes, dtype=float)
    snaps = [u.copy()]
    capture = {14, 55, 140, n_steps}
    for step in range(1, n_steps + 1):
        u_next = u.copy()
        u_next[1:-1] = u[1:-1] + r * (u[:-2] - 2.0 * u[1:-1] + u[2:]) + dt * q[1:-1]
        u_next[0] = 0.0
        u_next[-1] = 0.0
        u = u_next
        if step in capture:
            snaps.append(u.copy())
    return x, snaps


def _thomas_solve_tridiagonal(lower, diag, upper, rhs):
    """Genuine O(N) Thomas algorithm returning (solution, forward_elimination_pivots)."""
    n = len(diag)
    b = [float(v) for v in diag]
    d = [float(v) for v in rhs]
    pivots = [b[0]]
    for i in range(1, n):
        m = float(lower[i - 1]) / b[i - 1]
        b[i] -= m * float(upper[i - 1])
        d[i] -= m * d[i - 1]
        pivots.append(b[i])
    u = [0.0] * n
    u[-1] = d[-1] / b[-1]
    for i in range(n - 2, -1, -1):
        u[i] = (d[i] - float(upper[i]) * u[i + 1]) / b[i]
    return np.array(u, dtype=float), np.array(pivots, dtype=float)


def _rod_bvp_4node_solution(alpha=1.0):
    """Solve the 4-interior-node 1D steady BVP (1/h^2) Tridiag(-1,2,-1) u = q/alpha via Thomas."""
    n = 4
    h = 1.0 / (n + 1)
    xs = np.array([(k + 1) * h for k in range(n)], dtype=float)
    f = np.array([_rod_source(float(xi)) / float(alpha) for xi in xs], dtype=float)
    lower = [-1.0] * (n - 1)
    diag = [2.0] * n
    upper = [-1.0] * (n - 1)
    u, unscaled_pivots = _thomas_solve_tridiagonal(lower, diag, upper, (h * h) * f)
    return xs, f, u, unscaled_pivots


def _relax_2d_poisson_states(n=13, n_iters=220):
    """Pure symmetric Jacobi relaxation for -Laplacian_h u = f with u=0 boundary and fixed global scale."""
    h = 1.0 / (n - 1)
    xs = np.linspace(0.0, 1.0, n)
    ys = np.linspace(0.0, 1.0, n)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    source = 26.0 * np.exp(-((X - 0.50) ** 2 + (Y - 0.50) ** 2) / 0.045)
    u = np.zeros((n, n), dtype=float)
    raw = [u.copy()]
    capture = {6, 24, 70, n_iters}
    for it in range(1, n_iters + 1):
        u_next = np.zeros_like(u)
        u_next[1:-1, 1:-1] = 0.25 * (
            u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:]
            + (h * h) * source[1:-1, 1:-1]
        )
        u = u_next
        if it in capture:
            raw.append(u.copy())
    global_peak = max(1e-9, float(np.max(raw[-1])))
    return xs, ys, source, raw, global_peak


def _ftcs_unclipped_states(r, n_nodes=19, n_steps=12):
    """Exact unclipped linear 1D FTCS with identical nonnegative Nyquist-eigenmode IC for every r."""
    x = np.linspace(0.0, 1.0, n_nodes)
    u = 0.82 * np.exp(-((x - 0.5) ** 2) / 0.022) + 0.03 * np.sin(math.pi * x)
    # Pure highest Dirichlet eigenmode sin((N-2)*pi*x) = (-1)^(k+1) sin(pi*x): strictly nonnegative IC for all r!
    idx = np.arange(1, n_nodes - 1)
    u[1:-1] += 0.022 * ((-1.0) ** (idx + 1)) * np.sin(math.pi * x[1:-1])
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


def _interp_palette(val, stops):
    v = max(0.0, min(1.0, float(val)))
    for idx in range(len(stops) - 1):
        t0, c0 = stops[idx]
        t1, c1 = stops[idx + 1]
        if v <= t1:
            a = (v - t0) / max(1e-9, t1 - t0)
            rgb = [int(round(c0[k] + a * (c1[k] - c0[k]))) for k in range(3)]
            return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"
    c_last = stops[-1][1]
    return f"#{c_last[0]:02X}{c_last[1]:02X}{c_last[2]:02X}"


def _heat_hex(val):
    """Vibrant steel-blue -> cyan -> gold -> molten coral thermal palette."""
    return _interp_palette(val, [
        (0.00, (42, 84, 132)),
        (0.32, (48, 166, 200)),
        (0.68, (247, 201, 72)),
        (1.00, (252, 98, 85)),
    ])


def _cool_hex(val):
    """Serene sapphire -> sky -> luminous cyan palette for stable diffusion."""
    return _interp_palette(val, [
        (0.00, (28, 60, 114)),
        (0.45, (52, 152, 204)),
        (1.00, (124, 224, 244)),
    ])


def _diverge_hex(val):
    """High-drama indigo -> amber -> fiery crimson palette for unstable alternating spikes."""
    return _interp_palette(val, [
        (0.00, (54, 48, 148)),
        (0.28, (64, 118, 178)),
        (0.50, (247, 201, 72)),
        (0.76, (252, 118, 64)),
        (1.00, (255, 56, 52)),
    ])


def _frame_axes(scene, axes, x_range, y_range, stroke_width=2.0):
    from manim import Rectangle

    p_bl = axes.c2p(x_range[0], y_range[0])
    p_tr = axes.c2p(x_range[1], y_range[1])
    frame = Rectangle(
        width=float(p_tr[0] - p_bl[0]), height=float(p_tr[1] - p_bl[1]),
        stroke_color=scene.ink(), stroke_width=stroke_width)
    frame.move_to(0.5 * (p_bl + p_tr))
    return frame


def _make_bridge_rod_axes(scene, center=(-2.15, -0.05, 0.0), x_range=(0.0, 1.0, 0.25),
                          y_range=(0.0, 2.05, 0.5), x_len=7.4, y_len=4.1):
    from manim import Axes, VGroup

    axes = Axes(
        x_range=list(x_range),
        y_range=list(y_range),
        x_length=x_len,
        y_length=y_len,
        axis_config={
            "color": scene.ink(), "stroke_width": 0.0,
            "include_numbers": False, "include_tip": False, "include_ticks": False},
    )
    axes.move_to(list(center))
    frame = _frame_axes(scene, axes, x_range, y_range, stroke_width=2.2)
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


def _make_mini_stability_tile(scene, center=(4.50, 1.75, 0.0), width=2.60, height=1.65, r_val=0.60):
    from manim import Axes, DashedLine, Rectangle, VGroup

    frame = Rectangle(width=width, height=height, stroke_color=scene.ink(), stroke_width=1.8)
    frame.set_fill(scene.ink(), opacity=0.04)
    frame.move_to(list(center))
    ax = Axes(
        x_range=[0.0, math.pi, math.pi],
        y_range=[-1.55, 1.25, 1.0],
        x_length=width * 0.86,
        y_length=height * 0.80,
        axis_config={
            "stroke_width": 0.0, "include_numbers": False,
            "include_tip": False, "include_ticks": False},
    )
    ax.move_to(list(center))
    lo = DashedLine(
        ax.c2p(0.0, -1.0), ax.c2p(math.pi, -1.0),
        color=scene.accent_alt(), stroke_width=1.5, dash_length=0.08)
    c_ex = ax.plot(
        lambda th: 1.0 - 4.0 * r_val * (math.sin(th / 2.0) ** 2),
        x_range=[0.0, math.pi], color=scene.accent_alt(), stroke_width=2.6)
    c_be = ax.plot(
        lambda th: 1.0 / (1.0 + 4.0 * r_val * (math.sin(th / 2.0) ** 2)),
        x_range=[0.0, math.pi], color=scene.accent(), stroke_width=2.6)
    c_cn = ax.plot(
        lambda th: (1.0 - 2.0 * r_val * (math.sin(th / 2.0) ** 2))
        / (1.0 + 2.0 * r_val * (math.sin(th / 2.0) ** 2)),
        x_range=[0.0, math.pi], color=scene.highlight(), stroke_width=2.6)
    return VGroup(frame, lo, c_ex, c_be, c_cn)


def _legend_entry(scene, label_text, color, dashed=False):
    from manim import DashedLine, Line, RIGHT, VGroup

    if dashed:
        swatch = DashedLine([0.0, 0.0, 0.0], [0.56, 0.0, 0.0], color=color, stroke_width=4.2, dash_length=0.12)
    else:
        swatch = Line([0.0, 0.0, 0.0], [0.56, 0.0, 0.0], color=color, stroke_width=4.6)
    txt = scene.make_text(label_text, color=color)
    return VGroup(swatch, txt).arrange(RIGHT, buff=0.22)


# ---------------------------------------------------------------------------
# Scene 1: 3D Heated Metal Bar -> Real Unsteady Heat Wave -> 2D Grid Slice
# ---------------------------------------------------------------------------

class RodDiscretizationScene(SciVid3DScene):
    scene_id = "s01_rod_problem"
    default_duration_s = 26.0

    def construct(self):
        from manim import (
            Brace, Circle, Cone, Create, DashedLine, DEGREES, Dot, DOWN,
            FadeIn, FadeOut, Indicate, LaggedStart, LEFT, Line, ManimColor,
            MathTex, OUT, ParametricFunction, RIGHT, Rotate, Surface,
            Transform, UP, VGroup, Write)

        self.set_camera_orientation(phi=64 * DEGREES, theta=-90 * DEGREES)

        headline = self.make_text("Turn a smooth bar into grid points")
        headline.to_edge(UP, buff=0.42)
        headline.set_opacity(0.0)
        self.add_fixed_in_frame_mobjects(headline)

        x_arr, heat_snaps = _rod_heating_states(n_nodes=17, n_steps=400, alpha=1.0)
        u_max = 1.90
        bar_len = 6.8
        bar_rad = 0.36
        bar_center = np.array([0.0, -0.30, 0.0])
        peak_x = bar_center[0] + (0.35 - 0.5) * bar_len  # peak heat zone x = 0.35!

        def build_bar(u_prof):
            def func(u_par, v_par):
                xp = bar_center[0] + (u_par - 0.5) * bar_len
                yp = bar_center[1] + bar_rad * math.cos(v_par)
                zp = bar_center[2] + bar_rad * math.sin(v_par)
                return np.array([xp, yp, zp])

            surf = Surface(
                func, u_range=[0.0, 1.0], v_range=[0.0, 2.0 * math.pi],
                resolution=(18, 10), fill_opacity=0.96, stroke_width=0.30,
                stroke_color=ManimColor("#0D131D"), stroke_opacity=0.35)
            surf.set_shade_in_3d(False)
            for mob in surf:
                cx = mob.get_center()[0]
                frac = max(0.0, min(1.0, (cx - (bar_center[0] - 0.5 * bar_len)) / bar_len))
                val = float(np.interp(frac, x_arr, u_prof))
                mob.set_fill(ManimColor(_heat_hex(val / u_max)), opacity=0.96)
            cap_col = ManimColor(_heat_hex(0.0))
            cap_l = Circle(radius=bar_rad, stroke_width=0.8, stroke_color=ManimColor("#0D131D"))
            cap_l.set_fill(cap_col, opacity=0.96).rotate(90 * DEGREES, axis=UP)
            cap_l.move_to([bar_center[0] - 0.5 * bar_len, bar_center[1], bar_center[2]])
            cap_r = cap_l.copy().move_to([bar_center[0] + 0.5 * bar_len, bar_center[1], bar_center[2]])
            return VGroup(surf, cap_l, cap_r)

        def build_curtain(u_prof):
            def func(u_par, v_par):
                xp = bar_center[0] + (u_par - 0.5) * bar_len
                val = float(np.interp(u_par, x_arr, u_prof))
                z_top = bar_rad + 1.15 * max(0.03, val)
                return np.array([xp, bar_center[1], bar_center[2] + bar_rad + v_par * (z_top - bar_rad)])

            surf = Surface(
                func, u_range=[0.0, 1.0], v_range=[0.0, 1.0],
                resolution=(22, 2), fill_opacity=0.52, stroke_width=0.35,
                stroke_color=self.accent(), stroke_opacity=0.18)
            surf.set_shade_in_3d(False)
            for mob in surf:
                cx = mob.get_center()[0]
                frac = max(0.0, min(1.0, (cx - (bar_center[0] - 0.5 * bar_len)) / bar_len))
                val = float(np.interp(frac, x_arr, u_prof))
                mob.set_fill(ManimColor(_heat_hex(val / u_max)), opacity=0.52)
            ridge = ParametricFunction(
                lambda t: np.array([
                    bar_center[0] + (t - 0.5) * bar_len,
                    bar_center[1],
                    bar_center[2] + bar_rad + 1.15 * max(0.03, float(np.interp(t, x_arr, u_prof))),
                ]),
                t_range=[0.0, 1.0, 0.02], color=self.highlight(), stroke_width=5.0)
            return VGroup(surf, ridge)

        # Beat 0: Capped 3D metal bar warms from vibrant steel blue into steady glow above warm heat halo!
        bar = build_bar(heat_snaps[0])
        bar.rotate(-22 * DEGREES, axis=OUT, about_point=bar_center)

        halo = VGroup(
            Circle(radius=0.85, stroke_width=0.0).set_fill(self.accent_alt(), opacity=0.14),
            Circle(radius=0.52, stroke_width=0.0).set_fill(self.highlight(), opacity=0.22),
        )
        halo.move_to([peak_x, bar_center[1], bar_center[2] - 0.86])
        flame = VGroup(halo)
        for dx_f in (-0.38, 0.0, 0.38):
            shaft = Line(
                [peak_x + dx_f, bar_center[1], bar_center[2] - 1.18],
                [peak_x + dx_f, bar_center[1], bar_center[2] - 0.62],
                color=self.accent_alt(), stroke_width=4.6)
            tip = Cone(base_radius=0.068, height=0.18, direction=OUT, resolution=8)
            tip.set_fill(self.highlight(), opacity=0.95).set_stroke(width=0.0)
            tip.move_to([peak_x + dx_f, bar_center[1], bar_center[2] - 0.54])
            flame.add(shaft, tip)
        flame.rotate(-22 * DEGREES, axis=OUT, about_point=bar_center)

        b0_s, _ = self.beat_window(0)
        self.play_to(b0_s + 0.90, headline.animate.set_opacity(1.0), FadeIn(bar), FadeIn(flame))

        warm_bar_mid = build_bar(heat_snaps[2])
        warm_bar_mid.rotate(-12 * DEGREES, axis=OUT, about_point=bar_center)
        self.play_for_beat(
            0, Transform(bar, warm_bar_mid),
            Rotate(flame, angle=10 * DEGREES, axis=OUT, about_point=bar_center), frac=0.66)

        warm_bar_hot = build_bar(heat_snaps[-1])
        warm_bar_hot.rotate(-4 * DEGREES, axis=OUT, about_point=bar_center)
        self.play_for_beat(
            0, Transform(bar, warm_bar_hot),
            Rotate(flame, angle=8 * DEGREES, axis=OUT, about_point=bar_center), frac=1.00)

        # Beat 1: Silky 3D temperature curtain + glowing top ridge u(x) + 3D rod-axis line pointing to x!
        curtain = build_curtain(heat_snaps[-1])
        curtain.rotate(-4 * DEGREES, axis=OUT, about_point=bar_center)
        rod_axis = Line(
            [bar_center[0] - 0.52 * bar_len, bar_center[1] - 0.55, bar_center[2] - 1.42],
            [bar_center[0] + 0.56 * bar_len, bar_center[1] - 0.55, bar_center[2] - 1.42],
            color=self.ink(), stroke_width=2.0, stroke_opacity=0.68)
        rod_axis.rotate(-4 * DEGREES, axis=OUT, about_point=bar_center)
        u_tag = self.make_math("u(x)", color=self.highlight()).move_to([-2.45, 2.18, 0.0])
        x_tag = self.make_math("x", color=self.ink()).move_to([4.18, -1.72, 0.0])
        u_tag.set_opacity(0.0)
        x_tag.set_opacity(0.0)
        self.add_fixed_in_frame_mobjects(u_tag, x_tag)
        self.play_for_beat(
            1, FadeIn(curtain), Create(rod_axis),
            u_tag.animate.set_opacity(1.0), x_tag.animate.set_opacity(1.0), frac=0.52)
        self.play_for_beat(
            1,
            Rotate(bar, angle=10 * DEGREES, axis=OUT, about_point=bar_center),
            Rotate(curtain, angle=10 * DEGREES, axis=OUT, about_point=bar_center),
            Rotate(flame, angle=10 * DEGREES, axis=OUT, about_point=bar_center),
            Rotate(rod_axis, angle=10 * DEGREES, axis=OUT, about_point=bar_center),
            Indicate(u_tag, color=self.highlight(), scale_factor=1.12),
            frac=1.00)

        # Beat 2: Steady heat law -alpha u''(x) = q(x) with tighter word-synced pulses!
        pde = MathTex(
            r"-", r"\alpha", r"\,u''(x)", r"=", r"q(x)",
            font_size=self.font_size, color=self.ink())
        pde.to_edge(DOWN, buff=0.40)
        self.add_fixed_in_frame_mobjects(pde)
        self.play_for_beat(2, Write(pde), frac=0.28)
        self.play_for_beat(2, pde[4].animate.set_color(self.accent_alt()), frac=0.35)
        self.play_for_beat(
            2,
            Indicate(pde[4], color=self.accent_alt(), scale_factor=1.15),
            Indicate(halo, color=self.accent_alt(), scale_factor=1.18),
            frac=0.48)
        self.play_for_beat(2, pde[1].animate.set_color(self.highlight()), frac=0.55)
        self.play_for_beat(
            2,
            Indicate(pde[1], color=self.highlight(), scale_factor=1.15),
            frac=0.68)
        self.play_for_beat(
            2,
            pde[0].animate.set_color(self.accent()),
            pde[2].animate.set_color(self.accent()),
            frac=0.76)
        self.play_for_beat(
            2,
            Indicate(pde[2], color=self.accent(), scale_factor=1.15),
            Indicate(curtain[1], color=self.accent(), scale_factor=1.04),
            frac=0.92)
        self.play_for_beat(2, frac=1.00)

        # Beat 3: LaggedStart slicing rings -> smooth 3D-to-2D pitch keeping ridge alive -> 2-phase unobstructed bridge!
        rings = VGroup()
        for k in range(9):
            xp = bar_center[0] + (k / 8.0 - 0.5) * bar_len
            ring = Circle(radius=bar_rad + 0.08, color=self.highlight(), stroke_width=2.6)
            ring.rotate(90 * DEGREES, axis=UP)
            ring.move_to([xp, bar_center[1], bar_center[2]])
            rings.add(ring)
        rings.rotate(6 * DEGREES, axis=OUT, about_point=bar_center)
        self.play_for_beat(
            3, LaggedStart(*[Create(r) for r in rings], lag_ratio=0.07),
            FadeOut(flame), FadeOut(rod_axis), frac=0.26)

        axes, frame, framed_ax = _make_bridge_rod_axes(self, center=(0.0, 0.35, 0.0), x_len=8.4, y_len=3.6)
        curve = axes.plot(_rod_temp, x_range=[0.0, 1.0], color=self.accent(), stroke_width=4.2)
        stems = VGroup()
        samples = VGroup()
        for k in range(9):
            xv = k / 8.0
            p0 = axes.c2p(xv, 0.0)
            p1 = axes.c2p(xv, _rod_temp(xv))
            stems.add(DashedLine(p0, p1, color=self.highlight(), stroke_width=1.8, dash_length=0.09))
            samples.add(Dot(p1, radius=0.078 if k == 2 else 0.064, color=self.highlight()))
        brace = Brace(Line(axes.c2p(3 / 8.0, 0.0), axes.c2p(4 / 8.0, 0.0)), DOWN, color=self.highlight())
        h_lab = self.make_math("h", color=self.highlight()).next_to(brace, DOWN, buff=0.10)
        ui_lab = self.make_math("u_i", color=self.highlight()).next_to(
            axes.c2p(0.25, _rod_temp(0.25)), UP + LEFT, buff=0.16)

        # Keep ridge alive while pitching to flat 2D, settle curve FIRST, then reveal stems/dots on curve!
        self.move_camera(
            phi=0 * DEGREES, theta=-90 * DEGREES, run_time=0.75,
            added_anims=[FadeOut(bar), FadeOut(curtain[0]), FadeOut(rings), FadeOut(u_tag), FadeOut(x_tag)])
        self._used_s += 0.75
        self.play_for_beat(3, FadeIn(framed_ax), Transform(curtain[1], curve), frac=0.52)
        self.play_for_beat(3, Create(stems), FadeIn(samples), FadeIn(brace), FadeIn(h_lab), frac=0.72)
        self.play_for_beat(3, FadeIn(ui_lab), Indicate(samples[2], color=self.highlight()), frac=0.88)

        # Clean 2-phase outgoing bridge: (a) clear stems/other dots FIRST, (b) unobstructed glide to Scene 2 anchor!
        keep_dot = samples[2]
        other_dots = VGroup(*[samples[k] for k in range(9) if k != 2])
        bridge_ax, bridge_fr, bridge_grp = _make_bridge_rod_axes(self, center=(-2.15, -0.05, 0.0), x_len=7.4, y_len=4.1)
        bridge_curve = bridge_ax.plot(_rod_temp, x_range=[0.0, 1.0], color=self.accent(), stroke_width=4.2)
        bridge_dot = Dot(bridge_ax.c2p(0.25, _rod_temp(0.25)), radius=0.095, color=self.highlight())

        t_end = self.cue_seconds() - 0.25
        self.play_to(
            max(self._used_s + 0.30, t_end - 0.62),
            FadeOut(headline), FadeOut(pde), FadeOut(stems), FadeOut(other_dots),
            FadeOut(brace), FadeOut(h_lab), FadeOut(ui_lab))
        self.play_to(
            t_end,
            Transform(framed_ax, bridge_grp),
            Transform(curtain[1], bridge_curve),
            Transform(keep_dot, bridge_dot))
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

        # Incoming pixel-locked anchor matching Scene 1 end frame (exact grid point x_mid = 0.25)!
        axes_full, frame_full, framed_full = _make_bridge_rod_axes(
            self, center=(-2.15, -0.05, 0.0), x_range=(0.0, 1.0, 0.25),
            y_range=(0.0, 2.05, 0.5), x_len=7.4, y_len=4.1)
        curve_full = axes_full.plot(_rod_temp, x_range=[0.0, 1.0], color=self.accent(), stroke_width=4.2)
        x_mid = 0.25
        y_mid = _rod_temp(x_mid)
        slope = _rod_deriv(x_mid)
        mid_dot = Dot(axes_full.c2p(x_mid, y_mid), radius=0.095, color=self.highlight())
        self.add(framed_full, curve_full, mid_dot)

        headline = self.make_text("Looking both ways cancels the slope error")
        headline.to_edge(UP, buff=0.42)

        # Zoomed local window around exact grid node x_i = 0.25 (h = 0.16 -> 0.08 stays well inside frame!)
        axes, frame, framed = _make_bridge_rod_axes(
            self, center=(-2.15, 0.08, 0.0), x_range=(0.02, 0.54, 0.13),
            y_range=(0.18, 2.05, 0.45), x_len=7.4, y_len=3.95)
        curve_zoom = axes.plot(_rod_temp, x_range=[0.04, 0.51], color=self.ink(), stroke_width=3.8, stroke_opacity=0.84)
        mid_dot_zoom = Dot(axes.c2p(x_mid, y_mid), radius=0.095, color=self.highlight(), z_index=6)

        tan_line = DashedLine(
            axes.c2p(x_mid - 0.12, y_mid - 0.12 * slope),
            axes.c2p(x_mid + 0.12, y_mid + 0.12 * slope),
            color=self.highlight(), stroke_width=4.2, dash_length=0.14, z_index=3)
        drop_mid = DashedLine(
            axes.c2p(x_mid, 0.18), axes.c2p(x_mid, y_mid),
            color=self.highlight(), stroke_width=1.8, dash_length=0.09)
        xi_lab = self.make_math("x_i", color=self.highlight()).next_to(
            axes.c2p(x_mid, 0.18), UP + RIGHT, buff=0.12)

        tag_tan = _legend_entry(self, "True slope", self.highlight(), dashed=True)
        tag_fwd = _legend_entry(self, "Forward", self.accent_alt(), dashed=False)
        tag_cen = _legend_entry(self, "Central", self.accent(), dashed=False)
        eq = MathTex(
            r"u'(x_i)", r"\approx", r"\frac{u_{i+1} - u_{i-1}}{2h}",
            font_size=self.font_size, color=self.accent())
        right_col = VGroup(tag_tan, tag_fwd, tag_cen, eq).arrange(DOWN, aligned_edge=LEFT, buff=0.46)
        right_col.move_to([4.12, 0.08, 0.0])

        # Beat 0: Crisp zoom onto x_i = 0.25 and reveal dashed gold true tangent slope.
        b0_s, _ = self.beat_window(0)
        self.play_to(
            b0_s + 1.05, FadeIn(headline),
            Transform(framed_full, framed),
            Transform(curve_full, curve_zoom),
            Transform(mid_dot, mid_dot_zoom))
        self.play_for_beat(
            0, Create(tan_line), Create(drop_mid), FadeIn(xi_lab), FadeIn(tag_tan), frac=1.00)

        # Beat 1: Forward guess links x_i to right neighbor u_{i+1} and visibly tilts off the curve.
        h_tr = ValueTracker(0.16)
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
        ur_lab.next_to(axes.c2p(x_mid + 0.16, _rod_temp(x_mid + 0.16)), DOWN + RIGHT, buff=0.14)
        self.play_for_beat(
            1, Create(fwd_line), FadeIn(fwd_wedge), FadeIn(right_dot),
            FadeIn(ur_lab), FadeIn(tag_fwd), frac=0.68)
        self.play_for_beat(1, Indicate(fwd_line, color=self.accent_alt()), frac=1.00)

        # Beat 2: Looking both ways cancels the tilt -> Central chord + explicit 2h span brace below axis!
        left_dot = always_redraw(lambda: Dot(
            axes.c2p(x_mid - h_tr.get_value(), _rod_temp(x_mid - h_tr.get_value())),
            radius=0.088, color=self.accent(), z_index=6))
        cen_line = always_redraw(lambda: Line(
            axes.c2p(x_mid - h_tr.get_value(), _rod_temp(x_mid - h_tr.get_value())),
            axes.c2p(x_mid + h_tr.get_value(), _rod_temp(x_mid + h_tr.get_value())),
            color=self.accent(), stroke_width=4.6, z_index=4))
        ul_lab = self.make_math("u_{i-1}", color=self.accent())
        ul_lab.next_to(axes.c2p(x_mid - 0.16, _rod_temp(x_mid - 0.16)), DOWN + RIGHT, buff=0.14)
        span_brace = Brace(
            Line(axes.c2p(x_mid - 0.16, 0.18), axes.c2p(x_mid + 0.16, 0.18)),
            DOWN, color=self.accent())
        span_2h = self.make_math("2h", color=self.accent()).next_to(span_brace, DOWN, buff=0.10)

        self.play_for_beat(
            2, FadeIn(left_dot), FadeIn(ul_lab), Create(cen_line),
            FadeOut(fwd_wedge), FadeIn(tag_cen), frac=0.45)
        self.play_for_beat(2, FadeIn(span_brace), FadeIn(span_2h), Write(eq), frac=0.80)
        self.play_for_beat(2, Indicate(eq[0], color=self.highlight()), Indicate(eq[2], color=self.accent()), frac=1.00)

        # Beat 3: Clear side labels fast -> 2h brace contracts in lockstep as h halves -> clean 2-phase bridge!
        self.play_for_beat(3, FadeOut(ul_lab), FadeOut(ur_lab), frac=0.14)
        self.remove(span_brace, span_2h)
        span_brace_live = always_redraw(lambda: Brace(
            Line(
                axes.c2p(x_mid - h_tr.get_value(), 0.18),
                axes.c2p(x_mid + h_tr.get_value(), 0.18)),
            DOWN, color=self.accent()))
        static_2h_lbl = self.make_math("2h", color=self.accent())
        span_2h_live = always_redraw(lambda: static_2h_lbl.copy().next_to(
            Brace(
                Line(
                    axes.c2p(x_mid - h_tr.get_value(), 0.18),
                    axes.c2p(x_mid + h_tr.get_value(), 0.18)),
                DOWN, color=self.accent()),
            DOWN, buff=0.10))
        self.add(span_brace_live, span_2h_live)
        self.play_for_beat(3, h_tr.animate.set_value(0.08), frac=0.58)
        self.remove(span_brace_live, span_2h_live)
        span_brace_end = Brace(
            Line(axes.c2p(x_mid - 0.08, 0.18), axes.c2p(x_mid + 0.08, 0.18)),
            DOWN, color=self.accent())
        span_2h_end = self.make_math("2h", color=self.accent()).next_to(span_brace_end, DOWN, buff=0.10)
        self.add(span_brace_end, span_2h_end)

        # Snapshot static copies of the 3 dots so we can morph them smoothly without always_redraw fighting!
        d_l = Dot(axes.c2p(x_mid - 0.08, _rod_temp(x_mid - 0.08)), radius=0.088, color=self.accent())
        d_m = Dot(axes.c2p(x_mid, y_mid), radius=0.095, color=self.highlight())
        d_r = Dot(axes.c2p(x_mid + 0.08, _rod_temp(x_mid + 0.08)), radius=0.088, color=self.accent_alt())
        self.add(d_l, d_m, d_r)
        self.remove(left_dot, mid_dot, right_dot)

        xs = [-5.5 + 0.92 * k for k in range(6)]
        b_wire, b_dots, b_box = _make_bridge_chain(self, xs, y_pos=0.55, bracket_center_idx=1)

        t_end = self.cue_seconds() - 0.25
        self.play_to(
            max(self._used_s + 0.30, t_end - 0.58),
            FadeOut(headline), FadeOut(framed_full), FadeOut(curve_full),
            FadeOut(tan_line), FadeOut(fwd_line), FadeOut(cen_line),
            FadeOut(drop_mid), FadeOut(xi_lab), FadeOut(right_col),
            FadeOut(span_brace_end), FadeOut(span_2h_end))
        self.play_to(
            t_end,
            Transform(d_l, b_dots[0]), Transform(d_m, b_dots[1]), Transform(d_r, b_dots[2]),
            Create(b_wire), FadeIn(b_dots[3]), FadeIn(b_dots[4]), FadeIn(b_dots[5]), FadeIn(b_box))
        self.pad_to_cue()


# ---------------------------------------------------------------------------
# Scene 3: [1,-2,1] -> [-1,2,-1] + f=q/alpha -> Real Thomas Solve & Pivots
# ---------------------------------------------------------------------------

class TridiagonalBvpScene(SciVidScene):
    scene_id = "s03_tridiagonal_bvp"
    default_duration_s = 26.0

    def construct(self):
        from manim import (
            Create, Dot, DOWN, FadeIn, FadeOut, FadeTransform, GrowFromEdge,
            Indicate, LEFT, Line, ManimColor, MathTex, Rectangle, RIGHT,
            Square, Transform, UP, VGroup, Write)

        # Incoming pixel-locked anchor matching Scene 2 end frame!
        chain_y = 0.55
        xs = [-5.5 + 0.92 * k for k in range(6)]
        wire, node_dots, stencil_box = _make_bridge_chain(self, xs, y_pos=chain_y, bracket_center_idx=1)
        self.add(wire, node_dots, stencil_box)

        headline = self.make_text("Three points build a fast matrix")
        headline.to_edge(UP, buff=0.42)

        # Beat 0: Write second-derivative formula first, then pop 1, -2, 1 cleanly right as spoken!
        eq = MathTex(
            r"u''(x_i)", r"\approx", r"\frac{u_{i-1} - 2u_i + u_{i+1}}{h^{2}}",
            font_size=self.font_size, color=self.ink())
        eq.to_edge(DOWN, buff=0.38)

        w_l = self.make_math("1", color=self.highlight()).move_to([xs[0], chain_y + 0.92, 0.0])
        w_m = self.make_math("-2", color=self.accent_alt()).move_to([xs[1], chain_y + 0.92, 0.0])
        w_r = self.make_math("1", color=self.highlight()).move_to([xs[2], chain_y + 0.92, 0.0])

        b0_s, _ = self.beat_window(0)
        self.play_to(b0_s + 0.85, FadeIn(headline))
        self.play_for_beat(0, Write(eq), frac=0.52)
        self.play_for_beat(0, FadeIn(w_l), frac=0.68)
        self.play_for_beat(0, FadeIn(w_m), frac=0.80)
        self.play_for_beat(0, FadeIn(w_r), frac=0.90)
        self.play_for_beat(0, Indicate(eq[2], color=self.highlight(), scale_factor=1.08), frac=1.00)

        # Beat 1: Name stencil, FadeTransform sign flip -> [-1, 2, -1], and show scaled heat f = q / alpha!
        chain_label = self.make_text("Three-point stencil", color=self.highlight())
        chain_label.move_to([-3.20, -0.85, 0.0])
        f_def = MathTex(r"f", r"=", r"\frac{q}{\alpha}", font_size=self.font_size, color=self.accent_alt())
        f_def.move_to([-3.20, -1.78, 0.0])

        w_l2 = self.make_math("-1", color=self.highlight()).move_to([xs[0], chain_y + 0.92, 0.0])
        w_m2 = self.make_math("2", color=self.accent()).move_to([xs[1], chain_y + 0.92, 0.0])
        w_r2 = self.make_math("-1", color=self.highlight()).move_to([xs[2], chain_y + 0.92, 0.0])

        self.play_for_beat(1, FadeIn(chain_label), frac=0.30)
        self.play_for_beat(
            1, FadeTransform(w_l, w_l2), FadeTransform(w_m, w_m2), FadeTransform(w_r, w_r2), frac=0.66)
        self.play_for_beat(1, Write(f_def), frac=1.00)
        stencil_grp = VGroup(stencil_box, w_l2, w_m2, w_r2)

        # Beat 2: Build (1/h^2) 4x4 tridiagonal matrix A u = f with thin brackets & faint zeros!
        n = 4
        cell = 0.86
        mat_cx, mat_cy = 3.55, 0.25
        grid_cells = VGroup()
        zero_entries = VGroup()
        row_groups = []
        diag_vals = []
        subdiag_vals = []
        for r in range(n):
            row_grp = VGroup()
            for c in range(n):
                cx = mat_cx + (c - 1.5) * cell
                cy = mat_cy + (1.5 - r) * cell
                sq = Square(side_length=cell * 0.92, stroke_color=self.ink(), stroke_width=1.2, stroke_opacity=0.65)
                sq.move_to([cx, cy, 0.0])
                if r == c:
                    sq.set_fill(self.accent(), opacity=0.26)
                    val = self.make_math("2", color=self.accent()).move_to([cx, cy, 0.0])
                    row_grp.add(val)
                    diag_vals.append(val)
                elif abs(r - c) == 1:
                    sq.set_fill(self.highlight(), opacity=0.18)
                    val = self.make_math("-1", color=self.highlight()).move_to([cx, cy, 0.0])
                    row_grp.add(val)
                    if r == c + 1:
                        subdiag_vals.append(val)
                else:
                    sq.set_fill(self.ink(), opacity=0.03)
                    z = self.make_math("0", color=self.ink()).set_opacity(0.22).move_to([cx, cy, 0.0])
                    zero_entries.add(z)
                grid_cells.add(sq)
            row_groups.append(row_grp)

        # Sleek matrix brackets flanking the 4x4 grid
        hw = 0.5 * n * cell + 0.14
        hh = 0.5 * n * cell + 0.06
        tick = 0.18
        br_l = VGroup(
            Line([mat_cx - hw, mat_cy - hh, 0], [mat_cx - hw, mat_cy + hh, 0], color=self.ink(), stroke_width=2.6),
            Line([mat_cx - hw, mat_cy + hh, 0], [mat_cx - hw + tick, mat_cy + hh, 0], color=self.ink(), stroke_width=2.6),
            Line([mat_cx - hw, mat_cy - hh, 0], [mat_cx - hw + tick, mat_cy - hh, 0], color=self.ink(), stroke_width=2.6),
        )
        br_r = VGroup(
            Line([mat_cx + hw, mat_cy - hh, 0], [mat_cx + hw, mat_cy + hh, 0], color=self.ink(), stroke_width=2.6),
            Line([mat_cx + hw - tick, mat_cy + hh, 0], [mat_cx + hw, mat_cy + hh, 0], color=self.ink(), stroke_width=2.6),
            Line([mat_cx + hw - tick, mat_cy - hh, 0], [mat_cx + hw, mat_cy - hh, 0], color=self.ink(), stroke_width=2.6),
        )
        brackets = VGroup(br_l, br_r)

        prefactor = MathTex(
            r"A", r"=", r"\frac{1}{h^{2}}",
            font_size=self.font_size, color=self.ink())
        prefactor[0].set_color(self.accent())
        prefactor.next_to(br_l, LEFT, buff=0.18)
        sys_eq = MathTex(
            r"A", r"\mathbf{u}", r"=", r"\mathbf{f}",
            font_size=self.font_size, color=self.ink())
        sys_eq[0].set_color(self.accent())
        sys_eq[1].set_color(self.highlight())
        sys_eq[3].set_color(self.accent_alt())
        sys_eq.next_to(grid_cells, UP, buff=0.28)

        # Pulse fixed zero endpoints first as "With both ends held at zero" is spoken!
        self.play_for_beat(
            2, Indicate(node_dots[0], color=self.ink(), scale_factor=1.35),
            Indicate(node_dots[-1], color=self.ink(), scale_factor=1.35),
            FadeIn(grid_cells), FadeIn(brackets), FadeIn(zero_entries),
            FadeIn(prefactor), Write(sys_eq), FadeIn(row_groups[0]), frac=0.30)
        for step in range(1, 4):
            dx = xs[step + 1] - xs[step]
            self.play_for_beat(
                2, stencil_grp.animate.shift(RIGHT * dx), FadeIn(row_groups[step]),
                frac=0.30 + 0.14 * step)
        # Sequential word-synced pulses on A (1/h^2), u, f!
        self.play_for_beat(
            2, Indicate(sys_eq[0], color=self.accent()), Indicate(prefactor, color=self.accent()), frac=0.80)
        self.play_for_beat(2, Indicate(sys_eq[1], color=self.highlight()), frac=0.90)
        self.play_for_beat(2, Indicate(sys_eq[3], color=self.accent_alt()), frac=1.00)

        # Beat 3: REAL Thomas elimination updating pivots 2 -> 3/2 -> 4/3 -> 5/4 + upward back-substitution!
        _, _, u_sol, _ = _rod_bvp_4node_solution(alpha=1.0)
        u_peak = max(1e-9, float(np.max(u_sol)))
        bar_heights = [1.15 * float(v) / u_peak for v in u_sol]

        sweep_bar = Rectangle(
            width=n * cell + 0.14, height=cell * 0.94,
            color=self.highlight(), stroke_width=3.2)
        sweep_bar.move_to([mat_cx, mat_cy + 1.5 * cell, 0.0])

        self.play_for_beat(
            3, FadeIn(sweep_bar), FadeOut(w_l2), FadeOut(w_m2), FadeOut(w_r2),
            FadeOut(stencil_box), FadeOut(chain_label), FadeOut(f_def), frac=0.14)

        pivot_labels = ["3/2", "4/3", "5/4"]
        new_pivots = []
        for idx, (sub_val, p_str) in enumerate(zip(subdiag_vals, pivot_labels)):
            r_idx = idx + 1
            target_y = mat_cy + (1.5 - r_idx) * cell
            p_mob = self.make_math(p_str, color=self.accent()).move_to(diag_vals[r_idx].get_center())
            new_pivots.append(p_mob)
            self.play_for_beat(
                3, sweep_bar.animate.move_to([mat_cx, target_y, 0.0]),
                sub_val.animate.set_opacity(0.14),
                FadeTransform(diag_vals[r_idx], p_mob),
                frac=0.24 + 0.10 * idx)

        # Upward back-substitution: sweep bar rises row 3 -> 0 while each Thomas-solved bar grows in lockstep!
        solved_bars = VGroup()
        top_pts = [[xs[0], chain_y, 0.0]]
        for k in range(4):
            bh = bar_heights[k]
            bar = Rectangle(width=0.26, height=bh, stroke_width=0.0)
            bar.set_fill(ManimColor(_heat_hex(float(u_sol[k]) / u_peak)), opacity=0.90)
            bar.move_to([xs[k + 1], chain_y + 0.12 + 0.5 * bh, 0.0])
            solved_bars.add(bar)
            top_pts.append([xs[k + 1], chain_y + 0.12 + bh, 0.0])
        top_pts.append([xs[-1], chain_y, 0.0])

        for rev_i, k in enumerate((3, 2, 1, 0)):
            target_y = mat_cy + (1.5 - k) * cell
            self.play_for_beat(
                3, sweep_bar.animate.set_color(self.accent()).move_to([mat_cx, target_y, 0.0]),
                GrowFromEdge(solved_bars[k], DOWN),
                frac=0.56 + 0.07 * rev_i)

        profile = VGroup(*[
            Line(top_pts[i], top_pts[i + 1], color=self.highlight(), stroke_width=3.2)
            for i in range(len(top_pts) - 1)
        ])
        self.play_for_beat(3, Create(profile), frac=0.88)

        # Clean 2-phase outgoing bridge: (a) clear matrix/bars/eq FIRST, (b) glide chain cleanly to Scene 4!
        xs_s4 = [-2.35 + (k - 2.5) * (2.85 / 5.0) for k in range(6)]
        b4_wire, b4_dots, b4_box = _make_bridge_chain(self, xs_s4, y_pos=0.35, bracket_center_idx=2)
        rem_rows = VGroup(
            diag_vals[0], *new_pivots,
            *[m for rg in row_groups for m in rg if m not in diag_vals],
        )

        t_end = self.cue_seconds() - 0.25
        self.play_to(
            max(self._used_s + 0.30, t_end - 0.58),
            FadeOut(headline), FadeOut(eq), FadeOut(grid_cells), FadeOut(brackets),
            FadeOut(zero_entries), FadeOut(prefactor), FadeOut(sys_eq),
            FadeOut(sweep_bar), FadeOut(solved_bars), FadeOut(profile), FadeOut(rem_rows))
        self.play_to(
            t_end,
            Transform(wire, b4_wire), Transform(node_dots, b4_dots), FadeIn(b4_box))
        self.pad_to_cue()


# ---------------------------------------------------------------------------
# Scene 4: 2D Square Plate -> Pure Symmetric Jacobi 3D Thermal Mountain
# ---------------------------------------------------------------------------

class FivePointGridScene(SciVid3DScene):
    scene_id = "s04_2d_compass"
    default_duration_s = 26.0

    def construct(self):
        from manim import (
            Axes, Circle, Create, Cube, DEGREES, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, Line, ManimColor, MathTex, OUT,
            ParametricFunction, RIGHT, Rotate, Square, Surface, Tex,
            Transform, UP, VGroup, Write)

        self.set_camera_orientation(phi=0 * DEGREES, theta=-90 * DEGREES)

        c_3d = np.array([-2.35, 0.35, 0.0])
        side = 2.85
        xs_s4 = [c_3d[0] + (k - 2.5) * (side / 5.0) for k in range(6)]

        # Incoming pixel-locked anchor matching Scene 3 end frame!
        wire_in, dots_in, box_in = _make_bridge_chain(self, xs_s4, y_pos=c_3d[1], bracket_center_idx=2)
        self.add(wire_in, dots_in, box_in)

        headline = self.make_text("Four neighbors balance every point on a plate")
        headline.to_edge(UP, buff=0.42)
        headline.set_opacity(0.0)
        self.add_fixed_in_frame_mobjects(headline)

        # Beat 0: Crisp 0.9s headline + 6x6 plate extrusion (no 6-second ghost crawl!).
        n6 = 6
        cell = side / n6
        grid_sq = VGroup()
        centers = [[None] * n6 for _ in range(n6)]
        for i in range(n6):
            for j in range(n6):
                cx = c_3d[0] + (j - 2.5) * cell
                cy = c_3d[1] + (2.5 - i) * cell
                centers[i][j] = np.array([cx, cy, 0.0])
                sq = Square(side_length=cell * 0.94, stroke_color=self.ink(), stroke_width=1.1, stroke_opacity=0.75)
                sq.set_fill(ManimColor(_heat_hex(0.02)), opacity=0.85)
                sq.move_to(centers[i][j])
                grid_sq.add(sq)

        i_lab = self.make_math("i", color=self.highlight()).move_to([c_3d[0] - side / 2.0 - 0.36, c_3d[1], 0.0])
        j_lab = self.make_math("j", color=self.accent()).move_to([c_3d[0], c_3d[1] + side / 2.0 + 0.36, 0.0])
        i_lab.set_opacity(0.0)
        j_lab.set_opacity(0.0)
        self.add_fixed_in_frame_mobjects(i_lab, j_lab)

        b0_s, _ = self.beat_window(0)
        self.play_to(
            b0_s + 1.05, headline.animate.set_opacity(1.0), FadeIn(grid_sq),
            FadeOut(wire_in), FadeOut(dots_in), FadeOut(box_in))
        edge_border = Square(side_length=side, color=self.accent(), stroke_width=3.2).move_to(c_3d)
        self.play_for_beat(0, Create(edge_border), frac=0.52)
        self.play_for_beat(
            0, FadeOut(edge_border), i_lab.animate.set_opacity(1.0), j_lab.animate.set_opacity(1.0), frac=0.85)
        self.play_for_beat(0, Indicate(i_lab, color=self.highlight()), Indicate(j_lab, color=self.accent()), frac=1.00)

        # Beat 1: Glowing 5-point plus + proper math signs Center: +4, Neighbors: -1 + mini right-side plus glyph!
        ci, cj = 2, 2
        p_c = centers[ci][cj]
        cross = VGroup()
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            p_n = centers[ci + di][cj + dj]
            cross.add(Line(p_c, p_n, color=self.highlight(), stroke_width=4.4))
            nb = Square(side_length=cell * 0.94, color=self.highlight(), stroke_width=3.6).move_to(p_n)
            cross.add(nb)
        cross.add(Square(side_length=cell * 0.94, color=self.accent_alt(), stroke_width=4.6).move_to(p_c))

        # Mini right-side visual balance glyph matching Center: +4 / Neighbors: -1
        mini_s = 0.36
        mini_plus = VGroup()
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            msq = Square(side_length=mini_s * 0.90, color=self.highlight(), stroke_width=2.2)
            msq.set_fill(self.highlight(), opacity=0.22)
            msq.move_to([dj * mini_s, -di * mini_s, 0.0])
            mini_plus.add(msq)
        mc = Square(side_length=mini_s * 0.90, color=self.accent_alt(), stroke_width=2.6)
        mc.set_fill(self.accent_alt(), opacity=0.35)
        mini_plus.add(mc)

        note1 = Tex(r"Center: $+4$", font_size=self.font_size, color=self.accent_alt())
        note2 = Tex(r"Neighbors: $-1$", font_size=self.font_size, color=self.highlight())
        right_panel = VGroup(mini_plus, note1, note2).arrange(DOWN, buff=0.42)
        right_panel.move_to([3.35, 0.38, 0.0])
        right_panel.set_opacity(0.0)
        self.add_fixed_in_frame_mobjects(right_panel)

        self.play_for_beat(1, FadeIn(cross), mini_plus.animate.set_opacity(1.0), note1.animate.set_opacity(1.0), frac=0.30)
        self.play_for_beat(1, Indicate(note1, color=self.accent_alt(), scale_factor=1.08), frac=0.45)
        self.play_for_beat(1, note2.animate.set_opacity(1.0), frac=0.60)
        self.play_for_beat(1, Indicate(note2, color=self.highlight(), scale_factor=1.08), frac=0.78)
        self.play_for_beat(1, frac=1.00)

        # Beat 2: Clear flat 2D plate FIRST -> pitch to exact 1:1:1 3D cube (back-to-front sorted!) + Write eq cleanly!
        eq = MathTex(
            r"u_{i,j}", r"=", r"\frac{1}{4}\bigl(",
            r"u_{i+1,j} + u_{i-1,j} + u_{i,j+1} + u_{i,j-1}",
            r"+", r"h^{2} f_{i,j}", r"\bigr)",
            font_size=self.font_size, color=self.ink())
        eq[0].set_color(self.accent())
        eq[3].set_color(self.highlight())
        eq[5].set_color(self.accent_alt())
        eq.to_edge(DOWN, buff=0.38)

        xs_p, ys_p, _, raw_states, g_peak = _relax_2d_poisson_states(n=13, n_iters=220)
        z_bot = -side / 2.0
        cube = Cube(side_length=side)
        cube.set_fill(opacity=0.0)
        cube.set_stroke(color=self.ink(), width=1.6, opacity=0.68)
        cube.move_to(c_3d)
        cube.rotate(36 * DEGREES, axis=OUT, about_point=c_3d)

        base_glow = Circle(radius=0.55, stroke_width=0.0)
        base_glow.set_fill(self.accent_alt(), opacity=0.32)
        base_glow.move_to([c_3d[0], c_3d[1], z_bot + 0.04])

        def build_plate_surface(state_2d, yaw_deg=36.0):
            # Strict (i=row->y, j=col->x) alignment with back-to-front u=[1->0], v=[0->1] painter order for yaw in (0,90)!
            def func(u_par, v_par):
                jx = u_par * (len(ys_p) - 1)
                iy = v_par * (len(xs_p) - 1)
                j0 = min(len(ys_p) - 2, int(jx))
                i0 = min(len(xs_p) - 2, int(iy))
                fj = jx - j0
                fi = iy - i0
                val = (
                    (1 - fi) * (1 - fj) * state_2d[i0, j0]
                    + fi * (1 - fj) * state_2d[i0 + 1, j0]
                    + (1 - fi) * fj * state_2d[i0, j0 + 1]
                    + fi * fj * state_2d[i0 + 1, j0 + 1]
                )
                norm = max(0.0, min(1.0, val / g_peak))
                px = c_3d[0] + (u_par - 0.5) * side
                py = c_3d[1] + (0.5 - v_par) * side
                pz = z_bot + 0.10 + norm * (side * 0.85)
                return np.array([px, py, pz])

            surf = Surface(
                func, u_range=[1.0, 0.0], v_range=[0.0, 1.0],
                resolution=(14, 14), fill_opacity=0.92, stroke_width=0.45,
                stroke_color=ManimColor("#0D131D"), stroke_opacity=0.42)
            surf.set_shade_in_3d(False)
            state_scale = max(0.0, min(1.0, float(np.max(state_2d)) / g_peak))
            z_vals = [m.get_center()[2] for m in surf]
            z_lo, z_hi = min(z_vals), max(z_vals)
            for mob, pz in zip(surf, z_vals):
                rel = (pz - z_lo) / max(1e-6, z_hi - z_lo) if z_hi > z_lo + 1e-4 else 0.0
                mob.set_fill(ManimColor(_heat_hex(rel * state_scale)), opacity=0.92)
            surf.rotate(yaw_deg * DEGREES, axis=OUT, about_point=c_3d)
            return surf

        surf = build_plate_surface(raw_states[0], yaw_deg=36.0)
        b2_s, _ = self.beat_window(2)
        self.play_to(b2_s + 0.35, FadeOut(grid_sq), FadeOut(cross), FadeOut(i_lab), FadeOut(j_lab))
        self.move_camera(
            phi=58 * DEGREES, theta=-90 * DEGREES, run_time=0.68,
            added_anims=[FadeIn(cube), FadeIn(base_glow), FadeIn(surf)])
        self._used_s += 0.68
        self.add_fixed_in_frame_mobjects(eq)
        self.play_for_beat(2, Write(eq), frac=0.52)
        self.play_for_beat(2, Indicate(eq[0], color=self.accent(), scale_factor=1.08), frac=0.68)
        self.play_for_beat(2, Indicate(eq[3], color=self.highlight(), scale_factor=1.03), frac=0.84)
        self.play_for_beat(2, Indicate(eq[5], color=self.accent_alt(), scale_factor=1.08), frac=1.00)

        # Beat 3: Jewel-vivid symmetric 3D Poisson mountain rises smoothly -> live cyan centerline slice bridge (ZERO black dip)!
        surf_mid = build_plate_surface(raw_states[2], yaw_deg=48.0)
        self.play_for_beat(
            3, Transform(surf, surf_mid),
            Rotate(cube, angle=12 * DEGREES, axis=OUT, about_point=c_3d), frac=0.34)
        surf_hi = build_plate_surface(raw_states[-1], yaw_deg=62.0)
        self.play_for_beat(
            3, Transform(surf, surf_hi),
            Rotate(cube, angle=14 * DEGREES, axis=OUT, about_point=c_3d), frac=0.68)

        # Trace bright cyan 1D centerline slice cleanly above the peak BEFORE pitching to 2D!
        mid_row = raw_states[-1][len(xs_p) // 2, :]
        slice_3d = ParametricFunction(
            lambda t: np.array([
                c_3d[0] + (t - 0.5) * side,
                c_3d[1],
                z_bot + 0.24 + max(0.0, min(1.0, float(np.interp(t, ys_p, mid_row)) / g_peak)) * (side * 0.85),
            ]),
            t_range=[0.0, 1.0, 0.02], color=self.accent(), stroke_width=5.0)
        slice_3d.set_fill(opacity=0.0)
        slice_3d.rotate(62 * DEGREES, axis=OUT, about_point=c_3d)
        self.play_for_beat(3, Create(slice_3d), frac=0.84)

        x_ftcs, h_ok = _ftcs_unclipped_states(0.40, n_nodes=19, n_steps=12)
        ax_b5 = Axes(
            x_range=[0.0, 1.0, 0.5], y_range=[-1.15, 1.25, 1.0],
            x_length=5.2, y_length=3.0,
            axis_config={"color": self.ink(), "stroke_width": 0.0, "include_numbers": False,
                         "include_tip": False, "include_ticks": False})
        ax_b5.move_to([0.0, -0.05, 0.0])
        fr_b5 = _frame_axes(self, ax_b5, (0.0, 1.0), (-1.15, 1.25), stroke_width=2.0)
        z_line_b5 = Line(ax_b5.c2p(0.0, 0.0), ax_b5.c2p(1.0, 0.0), color=self.ink(), stroke_width=1.2, stroke_opacity=0.45)
        pulse_b5 = ax_b5.plot_line_graph(
            x_values=x_ftcs, y_values=h_ok[0],
            add_vertex_dots=False, line_color=self.accent(), stroke_width=4.2)

        t_end = self.cue_seconds() - 0.25
        rem = max(0.95, t_end - self._used_s)
        t_pitch = 0.48 * rem
        self.move_camera(
            phi=0 * DEGREES, theta=-90 * DEGREES, run_time=t_pitch,
            added_anims=[FadeOut(headline), FadeOut(eq), FadeOut(right_panel),
                         FadeOut(cube), FadeOut(base_glow), FadeOut(surf)])
        self._used_s += t_pitch
        # Straighten slice inside target bounds FIRST, then fade frame around settled curve (zero left-edge poke)!
        self.play_to(max(self._used_s + 0.28, t_end - 0.30), Transform(slice_3d, pulse_b5))
        self.play_to(t_end, FadeIn(fr_b5), FadeIn(z_line_b5))
        self.pad_to_cue()


# ---------------------------------------------------------------------------
# Scene 5: Twin Exact 1:1:1 3D Space-Time FTCS Waterfalls (Front-Facing!)
# ---------------------------------------------------------------------------

class ExplicitStabilityScene(SciVid3DScene):
    scene_id = "s05_ftcs_stability"
    default_duration_s = 26.0

    def construct(self):
        from manim import (
            Axes, Create, Cube, DEGREES, DOWN, FadeIn, FadeOut, FadeTransform,
            Indicate, Line, ManimColor, MathTex, OUT, ParametricFunction,
            Rotate, Surface, Transform, UP, VGroup, Write)

        self.set_camera_orientation(phi=0 * DEGREES, theta=-90 * DEGREES)

        x_vals, hist_ok = _ftcs_unclipped_states(0.40, n_nodes=19, n_steps=12)
        _, hist_bad = _ftcs_unclipped_states(0.60, n_nodes=19, n_steps=12)

        # Incoming pixel-locked anchor matching Scene 4 end frame!
        ax_mid = Axes(
            x_range=[0.0, 1.0, 0.5], y_range=[-1.15, 1.25, 1.0],
            x_length=5.2, y_length=3.0,
            axis_config={"color": self.ink(), "stroke_width": 0.0, "include_numbers": False,
                         "include_tip": False, "include_ticks": False})
        ax_mid.move_to([0.0, -0.05, 0.0])
        fr_mid = _frame_axes(self, ax_mid, (0.0, 1.0), (-1.15, 1.25), stroke_width=2.0)
        z_mid = Line(ax_mid.c2p(0.0, 0.0), ax_mid.c2p(1.0, 0.0), color=self.ink(), stroke_width=1.2, stroke_opacity=0.45)
        pulse_mid = ax_mid.plot_line_graph(
            x_values=x_vals, y_values=hist_ok[0],
            add_vertex_dots=False, line_color=self.accent(), stroke_width=4.2)
        self.add(fr_mid, z_mid, pulse_mid)

        headline = self.make_text("Big explicit time steps blow up")
        headline.to_edge(UP, buff=0.42)
        headline.set_opacity(0.0)
        self.add_fixed_in_frame_mobjects(headline)

        # Beat 0: Fast crisp split into twin framed 1D pulses + governing PDE u_t = alpha u_xx!
        cL = np.array([-3.35, -0.05, 0.0])
        cR = np.array([+3.35, -0.05, 0.0])
        side = 2.80
        ax_L = Axes(
            x_range=[0.0, 1.0, 0.5], y_range=[-1.15, 1.25, 1.0],
            x_length=side, y_length=side * 0.85,
            axis_config={"color": self.ink(), "stroke_width": 0.0, "include_numbers": False,
                         "include_tip": False, "include_ticks": False})
        ax_R = ax_L.copy()
        ax_L.move_to(cL)
        ax_R.move_to(cR)
        fr_L = _frame_axes(self, ax_L, (0.0, 1.0), (-1.15, 1.25), stroke_width=1.8)
        fr_R = _frame_axes(self, ax_R, (0.0, 1.0), (-1.15, 1.25), stroke_width=1.8)
        z_L = Line(ax_L.c2p(0.0, 0.0), ax_L.c2p(1.0, 0.0), color=self.ink(), stroke_width=1.1, stroke_opacity=0.40)
        z_R = Line(ax_R.c2p(0.0, 0.0), ax_R.c2p(1.0, 0.0), color=self.ink(), stroke_width=1.1, stroke_opacity=0.40)
        p_L = ax_L.plot_line_graph(x_values=x_vals, y_values=hist_ok[0], add_vertex_dots=False, line_color=self.accent(), stroke_width=4.0)
        p_R = ax_R.plot_line_graph(x_values=x_vals, y_values=hist_bad[0], add_vertex_dots=False, line_color=self.accent_alt(), stroke_width=4.0)

        pde_t = MathTex(r"u_t", r"=", r"\alpha\,u_{xx}", font_size=self.font_size, color=self.ink())
        pde_t[0].set_color(self.highlight())
        pde_t[2].set_color(self.accent())
        pde_t.to_edge(DOWN, buff=0.46)

        b0_s, _ = self.beat_window(0)
        self.play_to(
            b0_s + 1.10, headline.animate.set_opacity(1.0),
            Transform(fr_mid, fr_L), Transform(z_mid, z_L), Transform(pulse_mid, p_L),
            FadeIn(fr_R), FadeIn(z_R), FadeIn(p_R))
        self.add_fixed_in_frame_mobjects(pde_t)
        self.play_for_beat(0, Write(pde_t), frac=0.72)
        self.play_for_beat(0, Indicate(pde_t[0], color=self.highlight()), Indicate(pde_t[2], color=self.accent()), frac=1.00)

        # Beat 1: Pitch to twin 1:1:1 3D cubes WITH live t=0 initial curves + x/t labels + unified h equation!
        eq = MathTex(
            r"r", r"=", r"\frac{\alpha\,\Delta t}{h^{2}}", r"\le \frac{1}{2}",
            font_size=self.font_size, color=self.ink())
        eq[0].set_color(self.highlight())
        eq[2].set_color(self.accent())
        eq[3].set_color(self.highlight())
        eq.to_edge(DOWN, buff=0.38)
        lab_L = self.make_math(r"r = 0.40", color=self.accent()).move_to([-3.35, 2.52, 0.0])
        lab_R = self.make_math(r"r = 0.60", color=self.accent_alt()).move_to([+3.35, 2.52, 0.0])
        x_ax_lab = self.make_math("x", color=self.ink()).move_to([-2.12, -2.06, 0.0])
        t_ax_lab = self.make_math("t", color=self.highlight()).move_to([-5.72, -1.12, 0.0])
        for m in (lab_L, lab_R, x_ax_lab, t_ax_lab):
            m.set_opacity(0.0)
        self.add_fixed_in_frame_mobjects(lab_L, lab_R, x_ax_lab, t_ax_lab)

        yaw0 = 28.0
        cube_L = Cube(side_length=side).set_fill(opacity=0.0).set_stroke(color=self.ink(), width=1.6, opacity=0.68)
        cube_R = Cube(side_length=side).set_fill(opacity=0.0).set_stroke(color=self.ink(), width=1.6, opacity=0.68)
        cube_L.move_to(cL).rotate(yaw0 * DEGREES, axis=OUT, about_point=cL)
        cube_R.move_to(cR).rotate(yaw0 * DEGREES, axis=OUT, about_point=cR)

        def build_t0_curve(center, hist0, color, yaw_deg=yaw0):
            z0 = center[2] - 0.12 * side
            c = ParametricFunction(
                lambda u_par: np.array([
                    center[0] + (u_par - 0.5) * side,
                    center[1] + 0.5 * side,  # t = 0 starts at back (+Y), evolves forward toward viewer (-Y)!
                    z0 + float(np.interp(u_par, x_vals, hist0)) * (0.38 * side),
                ]),
                t_range=[0.0, 1.0, 0.02], color=color, stroke_width=4.2)
            c.rotate(yaw_deg * DEGREES, axis=OUT, about_point=center)
            return c

        init_L = build_t0_curve(cL, hist_ok[0], self.accent(), yaw_deg=yaw0)
        init_R = build_t0_curve(cR, hist_bad[0], self.accent_alt(), yaw_deg=yaw0)

        def build_waterfall(center, hist, stable=True, yaw_deg=yaw0):
            # Parameterize u_par = time t [0->1] and v_par = space x [1->0]:
            # BOTH marches visibly forward in time AND enforces strict back-to-front painter order!
            z0 = center[2] - 0.12 * side
            n_t = len(hist) - 1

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
                py = center[1] + (0.5 - u_par) * side  # t=0 back (+Y) -> t=12 front (-Y)!
                pz = z0 + val * (0.38 * side)
                return np.array([px, py, pz])

            surf = Surface(
                func, u_range=[0.0, 1.0], v_range=[1.0, 0.0],
                resolution=(n_t, len(x_vals) - 1), fill_opacity=0.92, stroke_width=0.38,
                stroke_color=ManimColor("#0F1622"), stroke_opacity=0.40)
            surf.set_shade_in_3d(False)
            for mob in surf:
                pz = mob.get_center()[2]
                if stable:
                    norm = max(0.0, min(1.0, (pz - z0) / (0.36 * side)))
                    mob.set_fill(ManimColor(_cool_hex(norm)), opacity=0.92)
                else:
                    norm = max(0.0, min(1.0, 0.50 + 0.95 * (pz - z0) / (0.45 * side)))
                    mob.set_fill(ManimColor(_diverge_hex(norm)), opacity=0.94)
            front_ridge = ParametricFunction(
                lambda u_par: np.array([
                    center[0] + (u_par - 0.5) * side,
                    center[1] - 0.5 * side,
                    z0 + float(np.interp(u_par, x_vals, hist[-1])) * (0.38 * side),
                ]),
                t_range=[0.0, 1.0, 0.015],
                color=self.accent() if stable else self.accent_alt(), stroke_width=4.0)
            front_ridge.set_fill(opacity=0.0)
            grp = VGroup(surf, front_ridge)
            grp.rotate(yaw_deg * DEGREES, axis=OUT, about_point=center)
            return grp

        self.move_camera(
            phi=62 * DEGREES, theta=-90 * DEGREES, run_time=0.90,
            added_anims=[FadeOut(fr_mid), FadeOut(z_mid), FadeOut(pulse_mid),
                         FadeOut(fr_R), FadeOut(z_R), FadeOut(p_R),
                         FadeIn(cube_L), FadeIn(cube_R), FadeIn(init_L), FadeIn(init_R),
                         x_ax_lab.animate.set_opacity(1.0), t_ax_lab.animate.set_opacity(1.0)])
        self._used_s += 0.90
        # Clean sequential swap on fixed_in_frame_mobjects (NEVER FadeTransform in ThreeDScene -> zero ghost overlap!)
        self.play_for_beat(1, pde_t.animate.set_opacity(0.0), frac=0.22)
        self.remove(pde_t)
        eq.set_opacity(0.0)
        self.add_fixed_in_frame_mobjects(eq)
        self.play_for_beat(
            1, eq.animate.set_opacity(1.0),
            lab_L.animate.set_opacity(1.0), lab_R.animate.set_opacity(1.0), frac=0.52)
        self.play_for_beat(
            1, Rotate(cube_L, angle=8 * DEGREES, axis=OUT, about_point=cL),
            Rotate(init_L, angle=8 * DEGREES, axis=OUT, about_point=cL),
            Rotate(cube_R, angle=8 * DEGREES, axis=OUT, about_point=cR),
            Rotate(init_R, angle=8 * DEGREES, axis=OUT, about_point=cR),
            Indicate(eq[0], color=self.highlight(), scale_factor=1.12),
            Indicate(eq[2], color=self.accent(), scale_factor=1.08),
            Indicate(eq[3], color=self.highlight(), scale_factor=1.10), frac=1.00)

        # Beat 2: Left serene 3D space-time waterfall (r = 0.40) sweeps cleanly forward in time!
        yaw1 = yaw0 + 8.0
        surf_L = build_waterfall(cL, hist_ok, stable=True, yaw_deg=yaw1)
        self.play_for_beat(2, Create(surf_L), FadeOut(init_L), frac=0.68)
        self.play_for_beat(
            2, Rotate(cube_L, angle=12 * DEGREES, axis=OUT, about_point=cL),
            Rotate(surf_L, angle=12 * DEGREES, axis=OUT, about_point=cL),
            Indicate(lab_L, color=self.accent()), frac=1.00)

        # Beat 3: Right fiery diverging 3D waterfall (r = 0.60) erupts step-by-step toward the viewer!
        surf_R = build_waterfall(cR, hist_bad, stable=False, yaw_deg=yaw1)
        self.play_for_beat(3, Create(surf_R), FadeOut(init_R), Indicate(lab_R, color=self.accent_alt()), frac=0.62)
        self.play_for_beat(
            3, Rotate(cube_R, angle=12 * DEGREES, axis=OUT, about_point=cR),
            Rotate(surf_R, angle=12 * DEGREES, axis=OUT, about_point=cR),
            Rotate(cube_L, angle=8 * DEGREES, axis=OUT, about_point=cL),
            Rotate(surf_L, angle=8 * DEGREES, axis=OUT, about_point=cL), frac=0.84)

        # Continuous live-ridge bridge (ZERO black dip!): keep front_ridge alive while clearing 3D scene -> morph to s06 sawtooth!
        saw_ax = Axes(
            x_range=[0.0, 1.0, 0.5], y_range=[-1.15, 1.25, 1.0],
            x_length=2.2, y_length=1.8,
            axis_config={"stroke_width": 0.0, "include_numbers": False,
                         "include_tip": False, "include_ticks": False})
        saw_ax.move_to([-0.35, -0.35, 0.0])
        saw_wave = saw_ax.plot_line_graph(
            x_values=x_vals, y_values=hist_bad[-1],
            add_vertex_dots=False, line_color=self.accent_alt(), stroke_width=4.0)

        surf_R_body, front_zig = surf_R[0], surf_R[1]
        self.remove(surf_R)
        self.add(surf_R_body, front_zig)
        t_end = self.cue_seconds() - 0.25
        rem = max(0.85, t_end - self._used_s)
        t_pitch = 0.55 * rem
        self.move_camera(
            phi=0 * DEGREES, theta=-90 * DEGREES, run_time=t_pitch,
            added_anims=[FadeOut(headline), FadeOut(eq), FadeOut(lab_L), FadeOut(lab_R),
                         FadeOut(x_ax_lab), FadeOut(t_ax_lab),
                         FadeOut(cube_L), FadeOut(cube_R), FadeOut(surf_L), FadeOut(surf_R_body)])
        self._used_s += t_pitch
        self.play_to(t_end, Transform(front_zig, saw_wave))
        self.pad_to_cue()


# ---------------------------------------------------------------------------
# Scene 6: Fourier Gain G(theta) with Danger Band, G=0 Line & Crisp r Sweep
# ---------------------------------------------------------------------------

class FourierStabilityScene(SciVidScene):
    scene_id = "s06_implicit_cfl"
    default_duration_s = 26.0

    def construct(self):
        from manim import (
            always_redraw, Axes, Circle, Create, DashedLine, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, Line, ManimColor, MathTex,
            Polygon, Rectangle, RIGHT, Transform, UP, ValueTracker, VGroup, Write)

        # Incoming pixel-locked anchor matching Scene 5 end frame (strictly inside plot box, zero spine straddle!)
        x_vals, hist_bad = _ftcs_unclipped_states(0.60, n_nodes=19, n_steps=12)
        saw_ax = Axes(
            x_range=[0.0, 1.0, 0.5], y_range=[-1.15, 1.25, 1.0],
            x_length=2.2, y_length=1.8,
            axis_config={"stroke_width": 0.0, "include_numbers": False,
                         "include_tip": False, "include_ticks": False})
        saw_ax.move_to([-0.35, -0.35, 0.0])
        saw_wave = saw_ax.plot_line_graph(
            x_values=x_vals, y_values=hist_bad[-1],
            add_vertex_dots=False, line_color=self.accent_alt(), stroke_width=4.0)
        self.add(saw_wave)

        headline = self.make_text("Implicit steps keep every wave calm")
        headline.to_edge(UP, buff=0.42)

        axes = Axes(
            x_range=[0.0, math.pi, math.pi / 2.0],
            y_range=[-1.55, 1.25, 0.5],
            x_length=6.6,
            y_length=4.4,
            axis_config={
                "color": self.ink(), "stroke_width": 0.0,
                "include_numbers": False, "include_tip": False, "include_ticks": False},
        )
        axes.move_to([-2.15, -0.22, 0.0])
        frame = _frame_axes(self, axes, (0.0, math.pi), (-1.55, 1.25), stroke_width=2.2)
        frame.set_z_index(12)

        safe_band = Polygon(
            axes.c2p(0.0, -1.0), axes.c2p(math.pi, -1.0),
            axes.c2p(math.pi, 1.0), axes.c2p(0.0, 1.0),
            fill_color=self.accent(), fill_opacity=0.09, stroke_width=0.0)
        danger_band = Polygon(
            axes.c2p(0.0, -1.55), axes.c2p(math.pi, -1.55),
            axes.c2p(math.pi, -1.0), axes.c2p(0.0, -1.0),
            fill_color=self.accent_alt(), fill_opacity=0.10, stroke_width=0.0)
        zero_line = Line(
            axes.c2p(0.0, 0.0), axes.c2p(math.pi, 0.0),
            color=self.ink(), stroke_width=1.2, stroke_opacity=0.26)
        bound_hi = DashedLine(
            axes.c2p(0.0, 1.0), axes.c2p(math.pi, 1.0),
            color=self.ink(), stroke_width=2.0, dash_length=0.14)
        bound_lo = DashedLine(
            axes.c2p(0.0, -1.0), axes.c2p(math.pi, -1.0),
            color=self.accent_alt(), stroke_width=2.4, dash_length=0.14)

        # Tiny crisp tick marks on left and bottom spines
        ticks = VGroup(
            Line(axes.c2p(0.0, 1.0), axes.c2p(0.0, 1.0) + LEFT * 0.10, color=self.ink(), stroke_width=1.8),
            Line(axes.c2p(0.0, 0.0), axes.c2p(0.0, 0.0) + LEFT * 0.10, color=self.ink(), stroke_width=1.6),
            Line(axes.c2p(0.0, -1.0), axes.c2p(0.0, -1.0) + LEFT * 0.10, color=self.accent_alt(), stroke_width=1.8),
            Line(axes.c2p(math.pi / 2.0, -1.55), axes.c2p(math.pi / 2.0, -1.55) + DOWN * 0.10, color=self.ink(), stroke_width=1.6),
        )

        tick_p1 = self.make_math("+1", color=self.ink()).next_to(axes.c2p(0.0, 1.0), LEFT, buff=0.22)
        tick_m1 = self.make_math("-1", color=self.accent_alt()).next_to(axes.c2p(0.0, -1.0), LEFT, buff=0.22)
        y_lab = self.make_math(r"G(\theta)", color=self.ink()).next_to(axes.c2p(0.0, 0.0), LEFT, buff=0.24)
        tick_0 = self.make_math("0", color=self.ink()).next_to(axes.c2p(0.0, -1.55), DOWN, buff=0.18)
        x_lab = self.make_math(r"\theta", color=self.ink()).next_to(axes.c2p(math.pi / 2.0, -1.55), DOWN, buff=0.18)
        tick_pi = self.make_math(r"\pi", color=self.accent_alt()).next_to(axes.c2p(math.pi, -1.55), DOWN, buff=0.18)

        r_tag = self.make_math(r"r = 0.60", color=self.highlight()).move_to(axes.c2p(0.58, -0.58))

        nyquist_ring = Circle(radius=0.085, color=self.accent_alt(), stroke_width=3.6, z_index=6)
        nyquist_ring.set_fill(ManimColor(self.tokens["bg"]), opacity=1.0)
        nyquist_ring.move_to(axes.c2p(math.pi, 1.0 - 4.0 * 0.60))

        # Beat 0: Fast crisp 1.1s reveal of framed G(theta) plot + sawtooth morph to Nyquist marker!
        b0_s, _ = self.beat_window(0)
        self.play_to(
            b0_s + 1.15, FadeIn(headline), FadeIn(frame), FadeIn(safe_band), FadeIn(danger_band),
            FadeIn(zero_line), FadeIn(bound_hi), FadeIn(bound_lo), FadeIn(ticks),
            FadeIn(tick_p1), FadeIn(tick_m1), FadeIn(y_lab),
            FadeIn(tick_0), FadeIn(x_lab), FadeIn(tick_pi), FadeIn(r_tag))
        self.play_for_beat(0, Transform(saw_wave, nyquist_ring), frac=0.72)
        self.play_for_beat(0, Indicate(tick_0, color=self.ink()), Indicate(tick_pi, color=self.accent_alt()), frac=1.00)

        def _build_explicit(rv):
            # Inset clip strictly inside bottom spine (-1.522 vs -1.55) so stroke never pokes below white frame!
            y_clip = -1.522
            ratio = (1.0 - y_clip) / max(1e-6, 4.0 * rv)
            th_max = math.pi if ratio >= 1.0 else 2.0 * math.asin(math.sqrt(max(0.0, ratio)))
            return axes.plot(
                lambda th: 1.0 - 4.0 * rv * (math.sin(th / 2.0) ** 2),
                x_range=[0.0, th_max], color=self.accent_alt(), stroke_width=4.5, z_index=4)

        def _build_be(rv):
            return axes.plot(
                lambda th: 1.0 / (1.0 + 4.0 * rv * (math.sin(th / 2.0) ** 2)),
                x_range=[0.0, math.pi], color=self.accent(), stroke_width=4.5, z_index=4)

        def _build_cn(rv):
            return axes.plot(
                lambda th: (1.0 - 2.0 * rv * (math.sin(th / 2.0) ** 2))
                / (1.0 + 2.0 * rv * (math.sin(th / 2.0) ** 2)),
                x_range=[0.0, math.pi], color=self.highlight(), stroke_width=4.5, z_index=4)

        # Beat 1: Explicit curve plunges into coral danger zone below -1 through Nyquist marker!
        g_ex = _build_explicit(0.60)
        lab_be = _legend_entry(self, "Backward Euler", self.accent())
        lab_cn = _legend_entry(self, "Crank-Nicolson", self.highlight())
        lab_ex = _legend_entry(self, "Explicit", self.accent_alt())
        eq = MathTex(r"|G(\theta)|", r"\le 1", font_size=self.font_size, color=self.ink())
        col = VGroup(lab_be, lab_cn, lab_ex, eq).arrange(DOWN, aligned_edge=LEFT, buff=0.46)
        col.move_to([4.05, -0.15, 0.0])

        b1_s, _ = self.beat_window(1)
        self.play_to(b1_s + 0.95, FadeIn(lab_ex))
        self.play_for_beat(1, Create(g_ex), frac=0.72)
        self.play_for_beat(1, Indicate(saw_wave, color=self.highlight()), frac=1.00)

        # Beat 2: Backward Euler introduced in sync with narration!
        g_be = _build_be(0.60)
        b2_s, _ = self.beat_window(2)
        self.play_to(b2_s + 0.90, FadeIn(lab_be))
        self.play_for_beat(2, Create(g_be), frac=0.70)
        self.play_for_beat(2, Indicate(lab_be, color=self.accent(), scale_factor=1.06), frac=1.00)

        # Beat 3: Sync r = 1.25 right on "one point two five" (frac=0.22), then reveal Crank-Nicolson right as named!
        b3_s, _ = self.beat_window(3)
        self.play_to(b3_s, FadeOut(saw_wave))

        r_tr = ValueTracker(0.60)
        self.remove(g_ex, g_be, r_tag)
        g_ex_live = always_redraw(lambda: _build_explicit(r_tr.get_value()))
        g_be_live = always_redraw(lambda: _build_be(r_tr.get_value()))
        r_tag_cache = {
            k: self.make_math(f"r = {k / 20.0:.2f}", color=self.highlight()).move_to(axes.c2p(0.58, -0.58))
            for k in range(12, 26)
        }
        r_tag_live = always_redraw(
            lambda: r_tag_cache[max(12, min(25, int(round(r_tr.get_value() * 20.0))))].copy())
        self.add(g_ex_live, g_be_live, r_tag_live)

        # Sweep 0.60 -> 1.25 directly across "Even when r jumps past one to one point two five"
        self.play_for_beat(3, r_tr.animate.set_value(1.25), frac=0.22)
        # Reveal Crank-Nicolson at r = 1.25 right as "Backward Euler and the averaged implicit step Crank-Nicolson" is spoken
        g_cn_125 = _build_cn(1.25)
        self.play_for_beat(
            3, Indicate(lab_be, color=self.accent(), scale_factor=1.06),
            Create(g_cn_125), FadeIn(lab_cn), frac=0.46)
        self.play_for_beat(
            3, Indicate(lab_cn, color=self.highlight(), scale_factor=1.06),
            Write(eq), frac=0.72)
        # Activate live Crank-Nicolson curve and glide cleanly back to r = 0.60 for Tile 4 bridge
        self.remove(g_cn_125)
        g_cn_live = always_redraw(lambda: _build_cn(r_tr.get_value()))
        self.add(g_cn_live)
        self.play_for_beat(
            3, r_tr.animate.set_value(0.60),
            Indicate(eq[0], color=self.accent()), Indicate(eq[1], color=self.highlight()), frac=0.92)

        # Snap back to crisp static copies right before unobstructed 2-phase bridge to Tile 4!
        self.remove(g_ex_live, g_be_live, g_cn_live, r_tag_live)
        g_ex = _build_explicit(0.60)
        g_be = _build_be(0.60)
        g_cn = _build_cn(0.60)
        r_tag_back = self.make_math(r"r = 0.60", color=self.highlight()).move_to(axes.c2p(0.58, -0.58))
        self.add(g_ex, g_be, g_cn, r_tag_back)

        # Clean 2-phase outgoing bridge: (a) clear ALL legend/text FIRST, (b) unobstructed 1-to-1 glide to Tile 4!
        tile4 = _make_mini_stability_tile(self, center=(4.50, 1.75, 0.0), r_val=0.60)
        t_end = self.cue_seconds() - 0.25
        self.play_to(
            max(self._used_s + 0.30, t_end - 0.62),
            FadeOut(headline), FadeOut(col), FadeOut(r_tag_back),
            FadeOut(ticks), FadeOut(tick_p1), FadeOut(tick_m1), FadeOut(y_lab),
            FadeOut(tick_0), FadeOut(x_lab), FadeOut(tick_pi),
            FadeOut(safe_band), FadeOut(danger_band), FadeOut(zero_line), FadeOut(bound_hi))
        self.play_to(
            t_end,
            Transform(frame, tile4[0]),
            Transform(bound_lo, tile4[1]),
            Transform(g_ex, tile4[2]),
            Transform(g_be, tile4[3]),
            Transform(g_cn, tile4[4]))
        self.pad_to_cue()


# ---------------------------------------------------------------------------
# Scene 7: Alive 4-Lab Strip Continuation (Real 7x7 Poisson Tile 3!) + CTA
# ---------------------------------------------------------------------------

class InteractiveToolCtaScene(SciVidScene):
    scene_id = "s07_cta"
    default_duration_s = 18.0

    def construct(self):
        from manim import (
            Axes, DashedLine, DOWN, FadeIn, Indicate, Line, ManimColor,
            Rectangle, Square, VGroup, Write)

        # Incoming pixel-locked anchor matching Scene 6 end frame (Tile 4 at [+4.50, +1.75, 0])!
        tile_y = 1.75
        tile4 = _make_mini_stability_tile(self, center=(4.50, tile_y, 0.0), r_val=0.60)
        self.add(tile4)

        def make_tile1(cx=-4.50, cy=tile_y):
            fr = Rectangle(width=2.60, height=1.65, stroke_color=self.ink(), stroke_width=1.8).set_fill(self.ink(), opacity=0.04).move_to([cx, cy, 0.0])
            ax = Axes(x_range=[0.04, 0.50, 0.2], y_range=[0.20, 2.00, 0.5], x_length=2.2, y_length=1.3,
                      axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}).move_to([cx, cy, 0.0])
            c = ax.plot(_rod_temp, x_range=[0.05, 0.49], color=self.ink(), stroke_width=2.2)
            xm, ym, sl = 0.25, _rod_temp(0.25), _rod_deriv(0.25)
            tan = DashedLine(ax.c2p(xm - 0.11, ym - 0.11 * sl), ax.c2p(xm + 0.11, ym + 0.11 * sl), color=self.highlight(), stroke_width=2.2, dash_length=0.07)
            cen = Line(ax.c2p(0.09, _rod_temp(0.09)), ax.c2p(0.41, _rod_temp(0.41)), color=self.accent(), stroke_width=2.5)
            fwd = Line(ax.c2p(0.25, _rod_temp(0.25)), ax.c2p(0.41, _rod_temp(0.41)), color=self.accent_alt(), stroke_width=2.5)
            return VGroup(fr, c, tan, cen, fwd)

        def make_tile2(cx=-1.50, cy=tile_y):
            fr = Rectangle(width=2.60, height=1.65, stroke_color=self.ink(), stroke_width=1.8).set_fill(self.ink(), opacity=0.04).move_to([cx, cy, 0.0])
            mat = VGroup()
            sz = 0.30
            for r in range(4):
                for c in range(4):
                    sq = Square(side_length=sz * 0.88, stroke_color=self.ink(), stroke_width=0.9)
                    sq.move_to([cx + (c - 1.5) * sz, cy + (1.5 - r) * sz, 0.0])
                    if r == c:
                        sq.set_fill(self.accent(), opacity=0.58)
                    elif abs(r - c) == 1:
                        sq.set_fill(self.highlight(), opacity=0.45)
                    else:
                        sq.set_fill(self.ink(), opacity=0.04)
                    mat.add(sq)
            return VGroup(fr, mat)

        def make_tile3(cx=1.50, cy=tile_y):
            # Genuine 7x7 discrete zero-boundary Jacobi Poisson solution (zero fake teal edges)!
            fr = Rectangle(width=2.60, height=1.65, stroke_color=self.ink(), stroke_width=1.8).set_fill(self.ink(), opacity=0.04).move_to([cx, cy, 0.0])
            _, _, _, raw7, g7 = _relax_2d_poisson_states(n=7, n_iters=140)
            u7 = raw7[-1]
            plate = VGroup()
            sz = 0.19
            for i in range(7):
                for j in range(7):
                    norm = max(0.0, min(1.0, float(u7[i, j]) / g7))
                    sq = Square(side_length=sz * 0.90, stroke_color=self.ink(), stroke_width=0.5, stroke_opacity=0.55)
                    sq.set_fill(ManimColor(_heat_hex(norm)), opacity=0.92)
                    sq.move_to([cx + (j - 3) * sz, cy + (3 - i) * sz, 0.0])
                    plate.add(sq)
            return VGroup(fr, plate)

        tile1 = make_tile1()
        tile2 = make_tile2()
        tile3 = make_tile3()
        divider = Line([-5.65, 0.44, 0.0], [5.65, 0.44, 0.0], color=self.ink(), stroke_width=1.2, stroke_opacity=0.22)

        takeaway = self.make_text("Try the live finite difference tool").move_to([0.0, -0.25, 0.0])
        web_top = self.make_text("hanfengzhai.com/file/teaching/tools/", color=self.accent())
        web_bot = self.make_text("finite-difference-method/", color=self.accent())
        web_grp = VGroup(web_top, web_bot).arrange(DOWN, buff=0.16).move_to([0.0, -1.50, 0.0])
        code_line = self.make_text("github.com/hanfengzhai/scientific-videos", color=self.highlight()).move_to([0.0, -2.75, 0.0])

        # Beat 0: Crisp 1.1s entrance of Tiles 1-3, divider & takeaway (no 6-second ghost crawl!).
        b0_s, _ = self.beat_window(0)
        self.play_to(b0_s + 1.10, FadeIn(tile1), FadeIn(tile2), FadeIn(tile3), FadeIn(divider), FadeIn(takeaway))
        self.play_for_beat(0, Indicate(tile4[0], color=self.accent(), scale_factor=1.05), frac=1.00)

        # Beat 1: Word-synced 1-to-1 highlights ("central slopes" -> T1, "fast matrices" -> T2, "heated plates" -> T3, "calm waves" -> T4, "browser" -> URL)!
        self.play_for_beat(1, Indicate(tile1[0], color=self.accent(), scale_factor=1.06), frac=0.34)
        self.play_for_beat(1, Indicate(tile2[0], color=self.highlight(), scale_factor=1.06), frac=0.50)
        self.play_for_beat(1, Indicate(tile3[0], color=self.accent_alt(), scale_factor=1.06), frac=0.66)
        self.play_for_beat(1, Indicate(tile4[0], color=self.accent(), scale_factor=1.06), frac=0.80)
        self.play_for_beat(1, Write(web_top), Write(web_bot), frac=1.00)

        # Beat 2: Pulse browser link -> pulse Tile 4 on "push the ratio r past one half" -> write GitHub repo link!
        self.play_for_beat(2, Indicate(web_grp, color=self.accent(), scale_factor=1.04), frac=0.36)
        self.play_for_beat(2, Indicate(tile4[0], color=self.highlight(), scale_factor=1.06), frac=0.68)
        self.play_for_beat(2, Write(code_line), frac=1.00)
        self.pad_to_cue()
