"""Authoritative numerical finite difference & PDE solvers plus shared Manim helpers.

Every plotted curve, heatmap, matrix solve, and 3D space-time surface in the
Finite Difference Method video series comes directly from these real numerical
solvers (zero cartoon approximations or clipped blow-ups).
"""

import math
import numpy as np


# ---------------------------------------------------------------------------
# 1. Smooth 1D rod temperature field & unsteady heat conduction solver
# ---------------------------------------------------------------------------

def _rod_temp(x):
    """Exact steady solution u(x) of -u''(x) = q(x) with u(0)=u(1)=0 and q(x) > 0."""
    return 1.75 * math.sin(math.pi * x) + 0.20 * math.sin(2.0 * math.pi * x)


def _rod_deriv(x):
    return 1.75 * math.pi * math.cos(math.pi * x) + 0.40 * math.pi * math.cos(2.0 * math.pi * x)


def _rod_d2(x):
    return (
        -1.75 * (math.pi ** 2) * math.sin(math.pi * x)
        - 0.80 * (math.pi ** 2) * math.sin(2.0 * math.pi * x)
    )


def _rod_d3(x):
    return (
        -1.75 * (math.pi ** 3) * math.cos(math.pi * x)
        - 1.60 * (math.pi ** 3) * math.cos(2.0 * math.pi * x)
    )


def _rod_source(x):
    """Strictly positive heat source q(x) = -u''(x) > 0 everywhere on (0, 1)."""
    return -_rod_d2(x)


def _taylor_poly(x, x0, order):
    """Exact Taylor polynomial of _rod_temp(x) around x0 of degree 0, 1, 2, or 3."""
    dx = float(x) - float(x0)
    val = _rod_temp(x0)
    if order >= 1:
        val += dx * _rod_deriv(x0)
    if order >= 2:
        val += 0.5 * (dx ** 2) * _rod_d2(x0)
    if order >= 3:
        val += (dx ** 3 / 6.0) * _rod_d3(x0)
    return val


def _rod_heating_states(n_nodes=17, n_steps=400, alpha=1.0):
    """Unsteady 1D heat equation u_t = alpha u_xx + q(x) converging to _rod_temp(x)."""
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


# ---------------------------------------------------------------------------
# 2. Genuine IEEE-754 float64 truncation vs. roundoff error V-curve
# ---------------------------------------------------------------------------

def _roundoff_curve_float64(x0=0.35):
    """Real float64 errors |D_+ u - u'| and |D_0 u - u'| across h in [1e-15, 1e-1]."""
    hs = np.logspace(-1.0, -15.0, 57, dtype=np.float64)
    u0 = float(_rod_temp(x0))
    exact = float(_rod_deriv(x0))
    err_fwd = []
    err_cen = []
    for h in hs:
        hf = float(h)
        d_fwd = (float(_rod_temp(x0 + hf)) - u0) / hf
        d_cen = (float(_rod_temp(x0 + hf)) - float(_rod_temp(x0 - hf))) / (2.0 * hf)
        err_fwd.append(max(1e-16, abs(d_fwd - exact)))
        err_cen.append(max(1e-16, abs(d_cen - exact)))
    return hs, np.array(err_fwd, dtype=float), np.array(err_cen, dtype=float)


# ---------------------------------------------------------------------------
# 3. 1D BVP Thomas solver, boundary conditions (Dirichlet/Neumann/Robin), & 4th order
# ---------------------------------------------------------------------------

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
    """Solve the 4-interior-node 1D steady BVP (1/h^2) Tridiag(-1,2,-1) u = q/alpha."""
    n = 4
    h = 1.0 / (n + 1)
    xs = np.array([(k + 1) * h for k in range(n)], dtype=float)
    f = np.array([_rod_source(float(xi)) / float(alpha) for xi in xs], dtype=float)
    lower = [-1.0] * (n - 1)
    diag = [2.0] * n
    upper = [-1.0] * (n - 1)
    u, unscaled_pivots = _thomas_solve_tridiagonal(lower, diag, upper, (h * h) * f)
    return xs, f, u, unscaled_pivots


def _bvp_wall_solutions(n_intervals=24, g_d=0.65, g_n=1.10, beta=2.0, g_r=-0.50):
    """Second-order finite difference solutions of -u'' = 4 on [0, 1] with u(1) = 0 under 3 left-wall BCs."""
    h = 1.0 / n_intervals
    xs = np.linspace(0.0, 1.0, n_intervals + 1)
    f_val = 4.0

    # 1. Dirichlet: u(0) = g_d, u(1) = 0 -> solve interior nodes 1..N-1
    n_int = n_intervals - 1
    rhs_d = np.full(n_int, f_val * h * h, dtype=float)
    rhs_d[0] += g_d
    u_int_d, _ = _thomas_solve_tridiagonal([-1.0] * (n_int - 1), [2.0] * n_int, [-1.0] * (n_int - 1), rhs_d)
    u_dir = np.concatenate([[g_d], u_int_d, [0.0]])

    # 2. Neumann ghost node: u'(0) = g_n -> (2 u_0 - 2 u_1)/h^2 = f_0 - 2 g_n / h
    n_neu = n_intervals
    diag_n = [2.0] * n_neu
    upper_n = [-2.0] + [-1.0] * (n_neu - 2)
    lower_n = [-1.0] * (n_neu - 1)
    rhs_n = np.full(n_neu, f_val * h * h, dtype=float)
    rhs_n[0] = f_val * h * h - 2.0 * h * g_n
    u_neu_0, _ = _thomas_solve_tridiagonal(lower_n, diag_n, upper_n, rhs_n)
    u_neu = np.concatenate([u_neu_0, [0.0]])

    # 3. Robin ghost node: beta * u_0 - u'(0) = g_r -> u_{-1} = u_1 + 2h(g_r - beta u_0)
    # (-u_{-1} + 2 u_0 - u_1)/h^2 = f_0 -> (2 + 2 h beta) u_0 - 2 u_1 = h^2 f_0 + 2 h g_r
    diag_r = [2.0 + 2.0 * h * beta] + [2.0] * (n_neu - 1)
    upper_r = [-2.0] + [-1.0] * (n_neu - 2)
    rhs_r = np.full(n_neu, f_val * h * h, dtype=float)
    rhs_r[0] = f_val * h * h + 2.0 * h * g_r
    u_rob_0, _ = _thomas_solve_tridiagonal(lower_n, diag_r, upper_r, rhs_r)
    u_rob = np.concatenate([u_rob_0, [0.0]])
    return xs, u_dir, u_neu, u_rob


def _stencil_convergence_curves(x0=0.35):
    """Exact 2nd-order D^2 (3-pt) vs 4th-order D_4^2 (5-pt) truncation errors across halving h."""
    hs = np.array([0.16, 0.08, 0.04, 0.02, 0.01], dtype=float)
    exact = _rod_d2(x0)
    err2 = []
    err4 = []
    for h in hs:
        d2 = (_rod_temp(x0 - h) - 2.0 * _rod_temp(x0) + _rod_temp(x0 + h)) / (h * h)
        d4 = (
            -_rod_temp(x0 - 2.0 * h)
            + 16.0 * _rod_temp(x0 - h)
            - 30.0 * _rod_temp(x0)
            + 16.0 * _rod_temp(x0 + h)
            - _rod_temp(x0 + 2.0 * h)
        ) / (12.0 * h * h)
        err2.append(abs(d2 - exact))
        err4.append(abs(d4 - exact))
    return hs, np.array(err2, dtype=float), np.array(err4, dtype=float)


# ---------------------------------------------------------------------------
# 4. 2D Poisson relaxation, 1D FTCS & Implicit Backward Euler, & Advection
# ---------------------------------------------------------------------------

def _relax_2d_poisson_states(n=13, n_iters=220):
    """Pure symmetric Jacobi relaxation for -Laplacian_h u = f with u=0 boundary."""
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


def _ftcs_initial_condition(n_nodes=19):
    """Nonnegative Gaussian bump + tiny highest Dirichlet eigenmode for fair FTCS/BE tests."""
    x = np.linspace(0.0, 1.0, n_nodes)
    u = 0.82 * np.exp(-((x - 0.5) ** 2) / 0.022) + 0.03 * np.sin(math.pi * x)
    idx = np.arange(1, n_nodes - 1)
    u[1:-1] += 0.022 * ((-1.0) ** (idx + 1)) * np.sin(math.pi * x[1:-1])
    u[0] = 0.0
    u[-1] = 0.0
    return x, u


def _ftcs_unclipped_states(r, n_nodes=19, n_steps=12):
    """Exact unclipped linear 1D FTCS starting from identical nonnegative IC for every r."""
    x, u = _ftcs_initial_condition(n_nodes=n_nodes)
    history = [u.copy()]
    for _ in range(n_steps):
        u_next = u.copy()
        u_next[1:-1] = u[1:-1] + r * (u[:-2] - 2.0 * u[1:-1] + u[2:])
        u_next[0] = 0.0
        u_next[-1] = 0.0
        u = u_next
        history.append(u.copy())
    return x, history


def _implicit_be_states(r, n_nodes=19, n_steps=12):
    """Exact Backward Euler tridiagonal solve (I - r D^2) u^{n+1} = u^n with identical IC."""
    x, u = _ftcs_initial_condition(n_nodes=n_nodes)
    n_int = n_nodes - 2
    lower = [-float(r)] * (n_int - 1)
    diag = [1.0 + 2.0 * float(r)] * n_int
    upper = [-float(r)] * (n_int - 1)
    history = [u.copy()]
    for _ in range(n_steps):
        u_int, _ = _thomas_solve_tridiagonal(lower, diag, upper, u[1:-1])
        u_next = np.zeros(n_nodes, dtype=float)
        u_next[1:-1] = u_int
        u = u_next
        history.append(u.copy())
    return x, history


def _advection_race_states(nu=0.60, n_nodes=81, n_steps=36):
    """Exact periodic advection u_t + c u_x = 0 vs Upwind (dissipation) vs Lax-Wendroff (dispersion)."""
    x = np.linspace(0.0, 1.0, n_nodes, endpoint=False)
    h = 1.0 / n_nodes

    def profile(x_arr, shift):
        d = (x_arr - shift + 0.5) % 1.0 - 0.5
        return np.exp(-(d ** 2) / 0.0022)

    u0 = profile(x, 0.22)
    u_up = u0.copy()
    u_lw = u0.copy()
    hist_ex = [u0.copy()]
    hist_up = [u_up.copy()]
    hist_lw = [u_lw.copy()]
    for step in range(1, n_steps + 1):
        shift = (0.22 + step * nu * h) % 1.0
        hist_ex.append(profile(x, shift))
        u_up = u_up - nu * (u_up - np.roll(u_up, 1))
        u_lw = (
            u_lw
            - 0.5 * nu * (np.roll(u_lw, -1) - np.roll(u_lw, 1))
            + 0.5 * (nu ** 2) * (np.roll(u_lw, -1) - 2.0 * u_lw + np.roll(u_lw, 1))
        )
        hist_up.append(u_up.copy())
        hist_lw.append(u_lw.copy())
    return x, hist_ex, hist_up, hist_lw


# ---------------------------------------------------------------------------
# 5. Shared thermal color palettes & framed Manim drawing helpers
# ---------------------------------------------------------------------------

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
    """High-drama indigo -> amber -> fiery crimson palette for unstable spikes."""
    return _interp_palette(val, [
        (0.00, (54, 48, 148)),
        (0.28, (64, 118, 178)),
        (0.50, (247, 201, 72)),
        (0.75, (252, 128, 72)),
        (1.00, (252, 72, 72)),
    ])


def _frame_axes(scene, axes, x_range, y_range, stroke_width=2.0):
    """Draw all 4 solid spines around an Axes box."""
    from manim import Polygon
    p00 = axes.c2p(x_range[0], y_range[0])
    p10 = axes.c2p(x_range[1], y_range[0])
    p11 = axes.c2p(x_range[1], y_range[1])
    p01 = axes.c2p(x_range[0], y_range[1])
    return Polygon(p00, p10, p11, p01, color=scene.ink(), stroke_width=stroke_width, fill_opacity=0.0)


def _legend_entry(scene, label, color):
    """Clean colored line swatch + genuine Latin Modern text (zero dots)."""
    from manim import Line, RIGHT, VGroup
    swatch = Line([0.0, 0.0, 0.0], [0.55, 0.0, 0.0], color=color, stroke_width=5.0)
    txt = scene.make_text(label, color=color)
    return VGroup(swatch, txt).arrange(RIGHT, buff=0.22)


def _make_bridge_rod_axes(scene, center=(-2.15, -0.05, 0.0), x_len=7.4, y_len=4.1):
    """Shared 1D rod Axes + 4-sided frame + tick marks for pixel-locked bridges."""
    from manim import Axes, DOWN, LEFT, Line, VGroup
    ax = Axes(
        x_range=[0.0, 1.0, 0.25], y_range=[0.0, 2.25, 0.5],
        x_length=x_len, y_length=y_len,
        axis_config={"color": scene.ink(), "stroke_width": 0.0, "include_numbers": False,
                     "include_tip": False, "include_ticks": False})
    ax.move_to(list(center))
    frame = _frame_axes(scene, ax, (0.0, 1.0), (0.0, 2.25), stroke_width=2.2)
    ticks = VGroup()
    for xv in (0.25, 0.50, 0.75):
        p = ax.c2p(xv, 0.0)
        ticks.add(Line(p, p + DOWN * 0.09, color=scene.ink(), stroke_width=1.6))
    for yv in (0.5, 1.0, 1.5, 2.0):
        p = ax.c2p(0.0, yv)
        ticks.add(Line(p, p + LEFT * 0.09, color=scene.ink(), stroke_width=1.6))
    return ax, frame, VGroup(frame, ticks)


def _make_bridge_chain(scene, xs, y_pos=0.55, bracket_center_idx=1):
    """Shared 6-node 1D stencil chain with boundary/interior coloring and gold bracket."""
    from manim import Dot, Line, ManimColor, Rectangle, VGroup
    wire = Line([xs[0], y_pos, 0.0], [xs[-1], y_pos, 0.0], color=scene.ink(), stroke_width=2.4)
    dots = VGroup()
    for k, xv in enumerate(xs):
        col = ManimColor("#7A8699") if k in (0, len(xs) - 1) else scene.accent()
        dots.add(Dot([xv, y_pos, 0.0], radius=0.092, color=col))
    dx = xs[1] - xs[0]
    box = Rectangle(width=2.35 * dx, height=0.62, color=scene.highlight(), stroke_width=2.8)
    box.move_to([xs[bracket_center_idx], y_pos, 0.0])
    return wire, dots, box


def _make_mini_stability_tile(scene, center=(4.50, 1.75, 0.0), r_val=0.60):
    """Shared Tile 4 Fourier G(theta) miniature used in recap."""
    from manim import Axes, DashedLine, VGroup
    ax = Axes(
        x_range=[0.0, math.pi, math.pi], y_range=[-1.55, 1.25, 1.0],
        x_length=2.4, y_length=1.45,
        axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False})
    ax.move_to(list(center))
    fr = _frame_axes(scene, ax, (0.0, math.pi), (-1.55, 1.25), stroke_width=1.6)
    bnd = DashedLine(ax.c2p(0.0, -1.0), ax.c2p(math.pi, -1.0), color=scene.accent_alt(), stroke_width=1.6)
    y_clip = -1.522
    ratio = (1.0 - y_clip) / max(1e-6, 4.0 * r_val)
    th_max = math.pi if ratio >= 1.0 else 2.0 * math.asin(math.sqrt(max(0.0, ratio)))
    g_ex = ax.plot(lambda th: 1.0 - 4.0 * r_val * (math.sin(th / 2.0) ** 2),
                   x_range=[0.0, th_max], color=scene.accent_alt(), stroke_width=2.6)
    g_be = ax.plot(lambda th: 1.0 / (1.0 + 4.0 * r_val * (math.sin(th / 2.0) ** 2)),
                   x_range=[0.0, math.pi], color=scene.accent(), stroke_width=2.6)
    g_cn = ax.plot(
        lambda th: (1.0 - 2.0 * r_val * (math.sin(th / 2.0) ** 2))
        / (1.0 + 2.0 * r_val * (math.sin(th / 2.0) ** 2)),
        x_range=[0.0, math.pi], color=scene.highlight(), stroke_width=2.6)
    return VGroup(fr, bnd, g_ex, g_be, g_cn)


def _make_mini_2d_plate_tile(scene, center=(1.50, 1.75, 0.0)):
    """Real 7x7 discrete zero-boundary Jacobi Poisson heatmap tile."""
    from manim import ManimColor, Square, VGroup
    _, _, _, raw_states, g_peak = _relax_2d_poisson_states(n=7, n_iters=140)
    u_ss = raw_states[-1]
    tile = VGroup()
    c_sz = 0.21
    for i in range(7):
        for j in range(7):
            val = float(u_ss[i, j]) / g_peak
            col = ManimColor("#1A2332") if i in (0, 6) or j in (0, 6) else ManimColor(_heat_hex(val))
            sq = Square(side_length=c_sz - 0.015)
            sq.set_fill(col, opacity=0.90)
            sq.set_stroke(color=scene.ink(), width=0.5, opacity=0.30)
            sq.move_to([center[0] + (j - 3.0) * c_sz, center[1] + (3.0 - i) * c_sz, 0.0])
            tile.add(sq)
    return tile
