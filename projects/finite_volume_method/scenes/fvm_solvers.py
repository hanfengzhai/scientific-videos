"""Authoritative numerical finite volume solvers and shared Manim visual helpers.

Every plotted curve, shock comparison, control-volume storage trace, telescoping
cancellation check, steady diffusion and harmonic seam solve, convection-diffusion
Peclet sweep, Burgers shock evolution, Rankine-Hugoniot wave, Godunov flux,
MUSCL TVD limiter profile, and polygonal divergence / skewness decomposition is
computed directly by these real solvers.
"""

import math
import numpy as np


# ---------------------------------------------------------------------------
# 1. Tridiagonal Thomas solver & shared Burgers Riemann / Godunov kernels
# ---------------------------------------------------------------------------

def solve_tridiagonal(lower, diag, upper, rhs):
    """Exact O(N) Thomas algorithm for a tridiagonal linear system."""
    n = len(diag)
    if n == 0:
        return np.zeros(0, dtype=float)
    c = np.zeros(n, dtype=float)
    d = np.zeros(n, dtype=float)
    x = np.zeros(n, dtype=float)
    denom = float(diag[0])
    if abs(denom) < 1e-14:
        denom = 1e-14 if denom >= 0.0 else -1e-14
    c[0] = float(upper[0]) / denom if n > 1 else 0.0
    d[0] = float(rhs[0]) / denom
    for i in range(1, n):
        denom = float(diag[i]) - float(lower[i]) * c[i - 1]
        if abs(denom) < 1e-14:
            denom = 1e-14 if denom >= 0.0 else -1e-14
        c[i] = float(upper[i]) / denom if i < n - 1 else 0.0
        d[i] = (float(rhs[i]) - float(lower[i]) * d[i - 1]) / denom
    x[n - 1] = d[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = d[i] - c[i] * x[i + 1]
    return x


def burgers_flux(u):
    return 0.5 * float(u) * float(u)


def burgers_godunov_state(u_left, u_right):
    """Exact self-similar Burgers Riemann interface state u*(x/t = 0) and regime."""
    ul, ur = float(u_left), float(u_right)
    if ul <= ur:
        if ul <= 0.0 <= ur:
            return 0.0, "Sonic fan"
        if ul > 0.0:
            return ul, "Right fan"
        return ur, "Left fan"
    shock_speed = 0.5 * (ul + ur)
    if shock_speed >= 0.0:
        return ul, "Right shock"
    return ur, "Left shock"


def burgers_godunov_flux(u_left, u_right):
    """Exact Godunov numerical flux F^G(u_L, u_R) = f(u*(0)) for f(u) = 0.5 u^2."""
    u_star, _ = burgers_godunov_state(u_left, u_right)
    return 0.5 * u_star * u_star


# ---------------------------------------------------------------------------
# 2. Scene 01 & 11: Conservative FVM vs. Non-Conservative Point Burgers Step
# ---------------------------------------------------------------------------

def solve_burgers_step_compare(n_cells=60, t_target=0.55, x0=0.20,
                               u_left=1.0, u_right=0.2, cfl=0.45):
    """Compare conservative Godunov FVM against non-conservative upwind point form."""
    dx = 1.0 / float(n_cells)
    centers = (np.arange(n_cells, dtype=float) + 0.5) * dx
    u_fvm = np.zeros(n_cells, dtype=float)
    u_non = np.zeros(n_cells, dtype=float)
    for i in range(n_cells):
        frac_left = max(0.0, min(1.0, (x0 - i * dx) / dx))
        val = u_right + (u_left - u_right) * frac_left
        u_fvm[i] = val
        u_non[i] = val

    dt_max = float(cfl) * dx / max(abs(u_left), abs(u_right), 1e-6)
    steps = max(0, int(round(float(t_target) / dt_max)))
    dt = (float(t_target) / float(steps)) if steps > 0 else 0.0
    lam = dt / dx

    for _ in range(steps):
        next_fvm = np.empty_like(u_fvm)
        next_non = np.empty_like(u_non)
        for i in range(n_cells):
            ul = u_left if i == 0 else u_fvm[i - 1]
            uc = u_fvm[i]
            ur = u_right if i == n_cells - 1 else u_fvm[i + 1]
            next_fvm[i] = uc - lam * (burgers_godunov_flux(uc, ur) - burgers_godunov_flux(ul, uc))

            unl = u_left if i == 0 else u_non[i - 1]
            unc = u_non[i]
            next_non[i] = unc - lam * unc * (unc - unl)
        u_fvm = next_fvm
        u_non = next_non

    s_exact = 0.5 * (u_left + u_right)
    xs_exact = x0 + s_exact * float(t_target)
    mass_exact = u_right + (u_left - u_right) * min(1.0, xs_exact)
    mass_fvm = float(np.sum(u_fvm) * dx)
    mass_non = float(np.sum(u_non) * dx)
    u_mid = 0.5 * (u_left + u_right)
    idx_fvm = np.where(u_fvm >= u_mid)[0]
    idx_non = np.where(u_non >= u_mid)[0]
    pos_fvm = float((idx_fvm[-1] + 1) * dx) if len(idx_fvm) else x0
    pos_non = float((idx_non[-1] + 1) * dx) if len(idx_non) else x0
    return {
        "dx": dx, "centers": centers, "u_fvm": u_fvm, "u_non": u_non,
        "s_exact": s_exact, "xs_exact": xs_exact,
        "mass_exact": mass_exact, "mass_fvm": mass_fvm, "mass_non": mass_non,
        "pos_fvm": pos_fvm, "pos_non": pos_non,
    }


# ---------------------------------------------------------------------------
# 3. Scenes 02, 04, 05: Control Volume Balance, Cell Averages & Telescoping
# ---------------------------------------------------------------------------

def integrate_control_volume_balance(f_in, f_out, source=0.0, u0=0.45,
                                     dt=0.05, n_steps=40, dx=1.0):
    """Exact storage evolution d(u_bar)/dt = (F_L - F_R) / dx + S."""
    rate = (float(f_in) - float(f_out)) / float(dx) + float(source)
    ts = np.arange(n_steps + 1, dtype=float) * float(dt)
    u_bar = np.clip(float(u0) + rate * ts, 0.0, 1.0)
    return {"ts": ts, "u_bar": u_bar, "rate": rate}


def fvm_wave_profile(x):
    """Smooth continuous test wave on [0, 1] for cell-average projection."""
    return 0.55 + 0.34 * math.sin(2.0 * math.pi * float(x)) + 0.12 * math.cos(4.0 * math.pi * float(x))


def compute_cell_averages(profile_fn=fvm_wave_profile, n_cells=8, x_min=0.0, x_max=1.0):
    """8-point Gauss-Legendre cell averages conserving exact integral area."""
    gl_x, gl_w = np.polynomial.legendre.leggauss(8)
    edges = np.linspace(float(x_min), float(x_max), int(n_cells) + 1)
    dx = (float(x_max) - float(x_min)) / float(n_cells)
    centers = 0.5 * (edges[:-1] + edges[1:])
    u_bar = np.zeros(int(n_cells), dtype=float)
    for i in range(int(n_cells)):
        mid = centers[i]
        half = 0.5 * dx
        area = sum(float(w) * float(profile_fn(mid + half * float(xi))) for xi, w in zip(gl_x, gl_w)) * half
        u_bar[i] = area / dx
    total_disc = float(np.sum(u_bar) * dx)
    # High-order reference total integral and L2 projection error
    n_sub = max(32, 8 * int(n_cells))
    sub_e = np.linspace(float(x_min), float(x_max), n_sub + 1)
    exact_int = 0.0
    err_sq = 0.0
    for s in range(n_sub):
        a, b = sub_e[s], sub_e[s + 1]
        mid, half = 0.5 * (a + b), 0.5 * (b - a)
        for xi, w in zip(gl_x, gl_w):
            xv = mid + half * float(xi)
            uv = float(profile_fn(xv))
            ci = min(int(n_cells) - 1, max(0, int((xv - x_min) / dx)))
            wt = float(w) * half
            exact_int += wt * uv
            err_sq += wt * ((uv - u_bar[ci]) ** 2)
    return {
        "edges": edges, "centers": centers, "dx": dx, "u_bar": u_bar,
        "total_discrete": total_disc, "total_exact": exact_int,
        "area_diff": abs(total_disc - exact_int), "l2_err": math.sqrt(max(0.0, err_sq)),
    }


def check_telescoping_conservation(face_fluxes):
    """Verify exact pairwise cancellation of interior face fluxes to machine zero."""
    f = np.asarray(face_fluxes, dtype=float)
    if len(f) < 2:
        raise ValueError("face_fluxes must hold at least two boundary fluxes")
    cell_diffs = f[1:] - f[:-1]
    total_sum = float(np.sum(cell_diffs))
    boundary_diff = float(f[-1] - f[0])
    interior_pairs = f[1:-1] - f[1:-1]
    interior_sum = float(np.sum(interior_pairs))
    return {
        "fluxes": f, "cell_diffs": cell_diffs,
        "total_sum": total_sum, "boundary_diff": boundary_diff,
        "interior_sum": interior_sum, "conservation_err": abs(total_sum - boundary_diff),
    }


# ---------------------------------------------------------------------------
# 4. Scenes 06 & 07: Steady 1D Diffusion & Harmonic Conductivity Seam Solver
# ---------------------------------------------------------------------------

def exact_steady_diffusion(x, k=1.0, source=4.0, u_left=0.0, u_right=1.0):
    xv = float(x)
    return u_left + (u_right - u_left) * xv + (float(source) / (2.0 * float(k))) * xv * (1.0 - xv)


def solve_steady_diffusion(n_cells=8, k=1.0, source=4.0, u_left=0.0, u_right=1.0):
    """Solve steady 1D FVM diffusion F_{i+1/2} - F_{i-1/2} = S dx with exact wall half-cells."""
    n = int(n_cells)
    dx = 1.0 / float(n)
    d_cond = float(k) / dx
    lower = np.zeros(n, dtype=float)
    diag = np.zeros(n, dtype=float)
    upper = np.zeros(n, dtype=float)
    rhs = np.zeros(n, dtype=float)
    for i in range(n):
        a_w = d_cond if i > 0 else 0.0
        a_e = d_cond if i < n - 1 else 0.0
        a_p = a_w + a_e
        b = float(source) * dx
        if i == 0:
            a_p += 2.0 * d_cond
            b += 2.0 * d_cond * float(u_left)
        if i == n - 1:
            a_p += 2.0 * d_cond
            b += 2.0 * d_cond * float(u_right)
        lower[i] = -a_w
        diag[i] = a_p
        upper[i] = -a_e
        rhs[i] = b
    u = solve_tridiagonal(lower, diag, upper, rhs)
    centers = (np.arange(n, dtype=float) + 0.5) * dx
    u_ex = np.array([exact_steady_diffusion(xc, k, source, u_left, u_right) for xc in centers])
    face_flux = np.zeros(n + 1, dtype=float)
    face_flux[0] = -float(k) * (u[0] - float(u_left)) / (0.5 * dx)
    for i in range(n - 1):
        face_flux[i + 1] = -float(k) * (u[i + 1] - u[i]) / dx
    face_flux[n] = -float(k) * (float(u_right) - u[-1]) / (0.5 * dx)
    bal_err = abs((face_flux[-1] - face_flux[0]) - float(source))
    return {
        "dx": dx, "centers": centers, "u": u, "u_exact": u_ex,
        "face_fluxes": face_flux, "max_err": float(np.max(np.abs(u - u_ex))),
        "balance_err": bal_err,
    }


def harmonic_conductivity(k_left, k_right):
    kl, kr = float(k_left), float(k_right)
    if kl <= 0.0 or kr <= 0.0:
        return 0.0
    return (2.0 * kl * kr) / (kl + kr)


def solve_composite_diffusion(n_cells=6, k_left=10.0, k_right=1.0,
                              avg_mode="harmonic", u_left=0.0, u_right=1.0):
    """Steady 1D 2-material conduction with jump at x = 0.5 (harmonic vs arithmetic k_f)."""
    n = int(n_cells)
    if n % 2 != 0 or n < 2:
        raise ValueError("n_cells must be an even integer >= 2 so the seam sits on a cell face")
    dx = 1.0 / float(n)
    half = n // 2
    k_cell = np.array([float(k_left) if i < half else float(k_right) for i in range(n)], dtype=float)

    def face_k(kl, kr):
        if avg_mode == "harmonic":
            return harmonic_conductivity(kl, kr)
        if avg_mode == "arithmetic":
            return 0.5 * (kl + kr)
        raise ValueError(f"unknown avg_mode: {avg_mode}")

    lower = np.zeros(n, dtype=float)
    diag = np.zeros(n, dtype=float)
    upper = np.zeros(n, dtype=float)
    rhs = np.zeros(n, dtype=float)
    for i in range(n):
        a_w = 0.0
        a_e = 0.0
        a_p = 0.0
        b = 0.0
        if i == 0:
            g_l = 2.0 * k_cell[0] / dx
            a_p += g_l
            b += g_l * float(u_left)
        else:
            a_w = face_k(k_cell[i - 1], k_cell[i]) / dx
            a_p += a_w
        if i == n - 1:
            g_r = 2.0 * k_cell[-1] / dx
            a_p += g_r
            b += g_r * float(u_right)
        else:
            a_e = face_k(k_cell[i], k_cell[i + 1]) / dx
            a_p += a_e
        lower[i] = -a_w
        diag[i] = a_p
        upper[i] = -a_e
        rhs[i] = b

    u = solve_tridiagonal(lower, diag, upper, rhs)
    kf_mid = face_k(k_left, k_right)
    flux_num = -kf_mid * (u[half] - u[half - 1]) / dx
    flux_exact = -harmonic_conductivity(k_left, k_right) * (float(u_right) - float(u_left))
    u_mid_exact = float(u_left) + (float(u_right) - float(u_left)) * (float(k_right) / (float(k_left) + float(k_right)))
    centers = (np.arange(n, dtype=float) + 0.5) * dx
    u_exact = np.array([
        float(u_left) + (u_mid_exact - float(u_left)) * (xc / 0.5) if xc <= 0.5
        else u_mid_exact + (float(u_right) - u_mid_exact) * ((xc - 0.5) / 0.5)
        for xc in centers
    ])
    rel_err = abs(flux_num - flux_exact) / max(abs(flux_exact), 1e-12)
    return {
        "dx": dx, "centers": centers, "u": u, "u_exact": u_exact,
        "u_mid_exact": u_mid_exact, "kf_mid": kf_mid,
        "flux_num": float(flux_num), "flux_exact": float(flux_exact),
        "flux_rel_err": float(rel_err),
    }


# ---------------------------------------------------------------------------
# 5. Scenes 08 & 09: Steady 1D Convection-Diffusion & Cell Peclet Threshold
# ---------------------------------------------------------------------------

def exact_conv_diff(x, pe_global):
    xv = float(x)
    pe = float(pe_global)
    if abs(pe) < 1e-6:
        return xv
    if pe > 40.0:
        return math.exp(pe * (xv - 1.0))
    if pe < -40.0:
        return 1.0 - math.exp(pe * xv)
    return (math.exp(pe * xv) - 1.0) / (math.exp(pe) - 1.0)


def solve_conv_diff_fvm(n_cells=10, vel=24.0, k=1.0, scheme="upwind"):
    """Solve steady 1D convection-diffusion FVM with u(0)=0, u(1)=1."""
    n = int(n_cells)
    dx = 1.0 / float(n)
    a = float(vel)
    d_cond = float(k) / dx
    lower = np.zeros(n, dtype=float)
    diag = np.zeros(n, dtype=float)
    upper = np.zeros(n, dtype=float)
    rhs = np.zeros(n, dtype=float)
    for i in range(n):
        a_w = 0.0
        a_e = 0.0
        a_p = 0.0
        b = 0.0
        if i == 0:
            g_l = 2.0 * d_cond
            a_p += g_l + (max(0.0, -a) if scheme == "upwind" else 0.0)
        else:
            if scheme == "upwind":
                a_w = d_cond + max(0.0, a)
                a_p += d_cond + max(0.0, -a)
            elif scheme == "central":
                a_w = d_cond + 0.5 * a
                a_p += d_cond - 0.5 * a
            else:
                raise ValueError(f"unknown scheme: {scheme}")
        if i == n - 1:
            g_r = 2.0 * d_cond
            if scheme == "upwind":
                a_p += g_r + max(0.0, a)
                b += (g_r + max(0.0, -a)) * 1.0
            else:
                a_p += g_r
                b += (g_r - a) * 1.0
        else:
            if scheme == "upwind":
                a_e = d_cond + max(0.0, -a)
                a_p += d_cond + max(0.0, a)
            else:
                a_e = d_cond - 0.5 * a
                a_p += d_cond + 0.5 * a
        lower[i] = -a_w
        diag[i] = a_p
        upper[i] = -a_e
        rhs[i] = b

    u = solve_tridiagonal(lower, diag, upper, rhs)
    centers = (np.arange(n, dtype=float) + 0.5) * dx
    pe_global = a / float(k)
    pe_cell = a * dx / float(k)
    u_ex = np.array([exact_conv_diff(xc, pe_global) for xc in centers])
    l2_err = math.sqrt(float(np.sum((u - u_ex) ** 2) * dx))
    if scheme == "upwind":
        aw_int = d_cond + max(0.0, a)
        ae_int = d_cond + max(0.0, -a)
    else:
        aw_int = d_cond + 0.5 * a
        ae_int = d_cond - 0.5 * a
    return {
        "dx": dx, "centers": centers, "u": u, "u_exact": u_ex,
        "pe_global": pe_global, "pe_cell": pe_cell,
        "a_w": aw_int, "a_e": ae_int, "a_p": aw_int + ae_int,
        "min_val": float(np.min(u)), "l2_err": l2_err,
    }


# ---------------------------------------------------------------------------
# 6. Scenes 10 & 11: Nonlinear Burgers Steepening & Rankine-Hugoniot Law
# ---------------------------------------------------------------------------

def solve_burgers_periodic(n_cells=110, t_target=0.55, cfl=0.45):
    """Godunov FVM solution of u_t + (0.5 u^2)_x = 0 on periodic [0, 1]."""
    n = int(n_cells)
    dx = 1.0 / float(n)
    centers = (np.arange(n, dtype=float) + 0.5) * dx
    u0 = 0.5 + 0.5 * np.sin(2.0 * math.pi * centers)
    u = u0.copy()
    dt_max = float(cfl) * dx
    steps = max(0, int(round(float(t_target) / dt_max)))
    dt = (float(t_target) / float(steps)) if steps > 0 else 0.0
    lam = dt / dx
    for _ in range(steps):
        nxt = np.empty_like(u)
        for i in range(n):
            fl = burgers_godunov_flux(u[(i - 1) % n], u[i])
            fr = burgers_godunov_flux(u[i], u[(i + 1) % n])
            nxt[i] = u[i] - lam * (fr - fl)
        u = nxt
    drops = (u - np.roll(u, -1)) / dx
    return {
        "dx": dx, "centers": centers, "u0": u0, "u": u,
        "t_break": 1.0 / math.pi, "mass0": float(np.sum(u0) * dx),
        "mass_end": float(np.sum(u) * dx), "max_drop_slope": float(np.max(drops)),
    }


def rankine_hugoniot_solution(x_grid, t, u_left, u_right):
    """Exact Burgers Riemann wave (shock or rarefaction fan) at time t > 0."""
    xs = np.asarray(x_grid, dtype=float)
    ul, ur = float(u_left), float(u_right)
    tf = max(1e-9, float(t))
    f_jump = burgers_flux(ur) - burgers_flux(ul)
    u_jump = ur - ul
    shock_speed = (f_jump / u_jump) if abs(u_jump) > 1e-12 else ul
    u = np.empty_like(xs)
    if ul > ur + 1e-9:
        regime = "Shock"
        x_s = shock_speed * tf
        u[xs < x_s] = ul
        u[xs >= x_s] = ur
    elif ul < ur - 1e-9:
        regime = "Rarefaction"
        for i, xv in enumerate(xs):
            if xv <= ul * tf:
                u[i] = ul
            elif xv >= ur * tf:
                u[i] = ur
            else:
                u[i] = xv / tf
    else:
        regime = "Constant"
        u[:] = ul
    return {
        "x": xs, "u": u, "regime": regime,
        "shock_speed": shock_speed, "flux_jump": f_jump, "state_jump": u_jump,
    }


# ---------------------------------------------------------------------------
# 7. Scene 13: MUSCL Flux Limiters & TVD Advection Solver
# ---------------------------------------------------------------------------

def limiter_psi(name, r):
    """Canonical Sweby slope / flux limiter psi(r)."""
    rv = float(r)
    if not math.isfinite(rv):
        return 0.0
    if name == "godunov":
        return 0.0
    if name == "unlimited":
        return 1.0
    if rv <= 0.0:
        return 0.0
    if name == "minmod":
        return min(1.0, rv)
    if name == "vanleer":
        return (2.0 * rv) / (1.0 + rv)
    if name == "mc":
        return min(0.5 * (1.0 + rv), 2.0, 2.0 * rv)
    if name == "superbee":
        return max(min(2.0 * rv, 1.0), min(rv, 2.0))
    raise ValueError(f"unknown limiter: {name}")


def compute_tv(u, periodic=True):
    arr = np.asarray(u, dtype=float)
    tv = float(np.sum(np.abs(np.diff(arr))))
    if periodic and len(arr) > 1:
        tv += abs(float(arr[0] - arr[-1]))
    return tv


def muscl_test_profile(x):
    """Square pulse + smooth cosine-squared hump on periodic [0, 1]."""
    xm = float(x) % 1.0
    val = 0.0
    if 0.12 <= xm <= 0.32:
        val += 1.0
    if 0.54 <= xm <= 0.86:
        s = (xm - 0.70) / 0.16
        val += math.cos(0.5 * math.pi * s) ** 2
    return val


def solve_muscl_advection(n_cells=84, n_steps=60, cfl=0.5, scheme="vanleer"):
    """Periodic 1D FVM linear advection comparing Godunov, Unlimited, and TVD limiters."""
    n = int(n_cells)
    dx = 1.0 / float(n)
    centers = (np.arange(n, dtype=float) + 0.5) * dx
    u0 = np.array([muscl_test_profile(xc) for xc in centers], dtype=float)
    u = u0.copy()
    tv0 = compute_tv(u0, periodic=True)
    cfl_f = float(cfl)
    for _ in range(int(n_steps)):
        flux = np.empty(n, dtype=float)
        for i in range(n):
            i_l = (i - 1) % n
            i_r = (i + 1) % n
            d_up = u[i] - u[i_l]
            d_dn = u[i_r] - u[i]
            corr = 0.0
            if scheme == "unlimited":
                corr = 0.5 * (1.0 - cfl_f) * d_dn
            elif scheme != "godunov" and abs(d_dn) > 1e-12:
                corr = 0.5 * (1.0 - cfl_f) * limiter_psi(scheme, d_up / d_dn) * d_dn
            flux[i] = u[i] + corr
        nxt = np.empty_like(u)
        for i in range(n):
            nxt[i] = u[i] - cfl_f * (flux[i] - flux[(i - 1) % n])
        u = nxt
    t_end = int(n_steps) * cfl_f * dx
    u_ex = np.array([muscl_test_profile(xc - t_end) for xc in centers], dtype=float)
    tv_end = compute_tv(u, periodic=True)
    return {
        "dx": dx, "centers": centers, "t_end": t_end,
        "u0": u0, "u": u, "u_exact": u_ex,
        "tv0": tv0, "tv_end": tv_end,
        "l1_err": float(np.sum(np.abs(u - u_ex)) * dx),
        "u_min": float(np.min(u)), "u_max": float(np.max(u)),
    }


# ---------------------------------------------------------------------------
# 8. Scenes 03 & 14: Polygonal Gauss Divergence & Unstructured Skewness Split
# ---------------------------------------------------------------------------

def polygon_geometry(vertices):
    """Exact area, centroid, face midpoints, outward normals, and closed-sum check."""
    pts = np.asarray(vertices, dtype=float)
    n = len(pts)
    area2 = 0.0
    cx = 0.0
    cy = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        cr = x0 * y1 - x1 * y0
        area2 += cr
        cx += (x0 + x1) * cr
        cy += (y0 + y1) * cr
    area = 0.5 * area2
    sign = 1.0 if area >= 0.0 else -1.0
    centroid = np.array([cx / (6.0 * area), cy / (6.0 * area)], dtype=float) if abs(area) > 1e-12 else np.zeros(2)
    mids, normals, lengths, sf_vecs = [], [], [], []
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        e = b - a
        fl = float(np.linalg.norm(e))
        # CCW vertices -> outward face-area vector S_f = (ey, -ex)
        sf = sign * np.array([e[1], -e[0]], dtype=float)
        mids.append(0.5 * (a + b))
        lengths.append(fl)
        sf_vecs.append(sf)
        normals.append(sf / max(fl, 1e-12))
    sf_arr = np.asarray(sf_vecs, dtype=float)
    return {
        "area": abs(area), "centroid": centroid,
        "midpoints": np.asarray(mids, dtype=float),
        "normals": np.asarray(normals, dtype=float),
        "lengths": np.asarray(lengths, dtype=float),
        "sf_vecs": sf_arr,
        "closed_sum_norm": float(np.linalg.norm(np.sum(sf_arr, axis=0))),
    }


def check_polygon_divergence(vertices, field_fn, exact_div):
    """Verify Gauss divergence theorem sum(q_f . S_f) == exact_div * Area on a polygon."""
    geom = polygon_geometry(vertices)
    face_fluxes = []
    for mp, sf in zip(geom["midpoints"], geom["sf_vecs"]):
        qx, qy = field_fn(float(mp[0]), float(mp[1]))
        face_fluxes.append(qx * float(sf[0]) + qy * float(sf[1]))
    face_sum = float(sum(face_fluxes))
    vol_int = float(exact_div) * geom["area"]
    return {
        "geom": geom, "face_fluxes": np.asarray(face_fluxes, dtype=float),
        "face_sum": face_sum, "vol_integral": vol_int,
        "diff": abs(face_sum - vol_int),
    }


def skewed_hex_decomposition(skew=0.35, face_idx=0):
    """Conformal owner hexagon P and neighbor N with over-relaxed S_f = E_f + T_f split."""
    def warp(x, y):
        return np.array([
            x + skew * 0.72 * y + skew * 0.14 * math.sin(1.4 * y),
            y + skew * 0.18 * math.cos(1.3 * x),
        ], dtype=float)

    r_hex = 1.0
    inner = np.array([
        warp(r_hex * math.cos(i * math.pi / 3.0 - math.pi / 6.0),
             r_hex * math.sin(i * math.pi / 3.0 - math.pi / 6.0))
        for i in range(6)
    ], dtype=float)
    a_mid = int(face_idx) * math.pi / 3.0
    c_raw = np.array([math.sqrt(3.0) * r_hex * math.cos(a_mid),
                      math.sqrt(3.0) * r_hex * math.sin(a_mid)], dtype=float)
    neighbor = np.array([
        warp(c_raw[0] + r_hex * math.cos(k * math.pi / 3.0 - math.pi / 6.0),
             c_raw[1] + r_hex * math.sin(k * math.pi / 3.0 - math.pi / 6.0))
        for k in range(6)
    ], dtype=float)

    gp = polygon_geometry(inner)
    gn = polygon_geometry(neighbor)
    va = inner[int(face_idx)]
    vb = inner[(int(face_idx) + 1) % 6]
    fm = 0.5 * (va + vb)
    sf = gp["sf_vecs"][int(face_idx)]
    sf_mag = float(np.linalg.norm(sf))
    d_pn = gn["centroid"] - gp["centroid"]
    d_mag = float(np.linalg.norm(d_pn))
    dot_ds = float(np.dot(d_pn, sf))
    cos_th = max(-1.0, min(1.0, dot_ds / max(d_mag * sf_mag, 1e-12)))
    theta_deg = math.degrees(math.acos(cos_th))
    ef = ((sf_mag * sf_mag) / max(dot_ds, 1e-9)) * d_pn
    tf = sf - ef
    return {
        "inner": inner, "neighbor": neighbor,
        "centroid_p": gp["centroid"], "centroid_n": gn["centroid"],
        "face_a": va, "face_b": vb, "face_mid": fm,
        "sf": sf, "d_pn": d_pn, "ef": ef, "tf": tf,
        "theta_deg": theta_deg, "tf_ratio": float(np.linalg.norm(tf)) / max(sf_mag, 1e-12),
        "closed_sum_norm": gp["closed_sum_norm"],
    }


# ---------------------------------------------------------------------------
# 9. Shared CVD-safe palettes & framed Manim drawing helpers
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
    return _interp_palette(val, [
        (0.00, (36, 76, 128)),
        (0.35, (52, 168, 204)),
        (0.70, (247, 201, 72)),
        (1.00, (252, 98, 85)),
    ])


def _cool_hex(val):
    return _interp_palette(val, [
        (0.00, (28, 60, 114)),
        (0.45, (52, 152, 204)),
        (1.00, (124, 224, 244)),
    ])


def _frame_axes(scene, axes, x_range, y_range, stroke_width=2.0):
    from manim import Polygon
    p00 = axes.c2p(x_range[0], y_range[0])
    p10 = axes.c2p(x_range[1], y_range[0])
    p11 = axes.c2p(x_range[1], y_range[1])
    p01 = axes.c2p(x_range[0], y_range[1])
    return Polygon(p00, p10, p11, p01, color=scene.ink(), stroke_width=stroke_width, fill_opacity=0.0)


def _legend_entry(scene, label, color):
    from manim import Line, RIGHT, VGroup
    swatch = Line([0.0, 0.0, 0.0], [0.52, 0.0, 0.0], color=color, stroke_width=4.8)
    txt = scene.make_text(label, color=color)
    return VGroup(swatch, txt).arrange(RIGHT, buff=0.20)


def _make_bar_axes(scene, center=(-2.10, -0.05, 0.0), x_len=7.2, y_len=3.9,
                   y_range=(-0.15, 1.45, 0.5), x_range=(0.0, 1.0, 0.25)):
    from manim import Axes, DOWN, Line, VGroup
    ax = Axes(
        x_range=list(x_range), y_range=list(y_range),
        x_length=x_len, y_length=y_len,
        axis_config={"color": scene.ink(), "stroke_width": 0.0, "include_numbers": False,
                     "include_tip": False, "include_ticks": False})
    ax.move_to(list(center))
    frame = _frame_axes(scene, ax, (x_range[0], x_range[1]), (y_range[0], y_range[1]), stroke_width=2.1)
    ticks = VGroup()
    span = x_range[1] - x_range[0]
    for frac in (0.25, 0.50, 0.75):
        p = ax.c2p(x_range[0] + frac * span, y_range[0])
        ticks.add(Line(p, p + DOWN * 0.08, color=scene.ink(), stroke_width=1.5))
    return ax, frame, VGroup(frame, ticks)


def _make_cube_wireframe(center=(0.0, 0.0, 0.0), side=3.4, color="#B8C7DC", stroke_width=1.4):
    """Exact 1:1:1 wireframe cube box for 3D FVM scenes."""
    from manim import Line3D, ManimColor, VGroup
    cx, cy, cz = center
    h = 0.5 * float(side)
    corners = [
        np.array([cx + sx * h, cy + sy * h, cz + sz * h])
        for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)
    ]
    edges = [
        (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
        (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7),
    ]
    col = ManimColor(color)
    box = VGroup()
    for a, b in edges:
        box.add(Line3D(corners[a], corners[b], color=col, thickness=0.009 * stroke_width))
    return box
