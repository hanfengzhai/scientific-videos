"""Authoritative numerical solvers for comparing FDM, FVM, and FEM in 1D and 2D.

Every plotted curve, matrix comparison, flux balance residual, nonlinear shock
profile, curved-hole area error, log-log convergence slope, and 3D arena dome
is computed directly by these double-precision solvers.
"""

import math
import numpy as np


# ---------------------------------------------------------------------------
# 1. Exact 1D model BVP solutions on x in [0, 1]
#    -(k(x) u')' + Pe * u' = f(x)  <=>  dq/dx = f(x),  q = Pe * u - k * u'
# ---------------------------------------------------------------------------

def _case_params(case_name, pe=20.0, k1=1.0, k2=10.0, x_jump=0.5):
    c = str(case_name).lower().strip()
    if c == "smooth":
        return {"case": "smooth", "u0": 0.0, "u1": 0.0, "pe": 0.0,
                "k1": 1.0, "k2": 1.0, "x_jump": 0.5, "has_jump": False,
                "int_f": 2.0 * math.pi}
    if c == "layer":
        return {"case": "layer", "u0": 0.0, "u1": 1.0, "pe": float(pe),
                "k1": 1.0, "k2": 1.0, "x_jump": 0.5, "has_jump": False,
                "int_f": 0.0}
    if c == "jump":
        k1_f, k2_f, xj = float(k1), float(k2), float(x_jump)
        if not (k1_f > 0.0 and k2_f > 0.0):
            raise ValueError("k1 and k2 must be positive")
        if not (0.0 < xj < 1.0):
            raise ValueError("x_jump must lie strictly in (0, 1)")
        return {"case": "jump", "u0": 0.0, "u1": 1.0, "pe": 0.0,
                "k1": k1_f, "k2": k2_f, "x_jump": xj, "has_jump": True,
                "int_f": 0.0}
    raise ValueError(f"Unknown case_name: {case_name}")


def eval_exact_1d(case_name, x, pe=20.0, k1=1.0, k2=10.0, x_jump=0.5):
    """Exact solution state (u, du, flux, k, f) for 'smooth', 'layer', or 'jump'."""
    cfg = _case_params(case_name, pe=pe, k1=k1, k2=k2, x_jump=x_jump)
    xv = float(x)
    if cfg["case"] == "smooth":
        s = math.sin(math.pi * xv)
        c = math.cos(math.pi * xv)
        return {"u": s, "du": math.pi * c, "flux": -math.pi * c,
                "k": 1.0, "f": (math.pi ** 2) * s}
    if cfg["case"] == "layer":
        p = cfg["pe"]
        if abs(p) < 1e-6:
            p2 = p * p
            u = xv + 0.5 * p * xv * (xv - 1.0) + (p2 / 12.0) * xv * (xv - 1.0) * (2.0 * xv - 1.0)
            du = 1.0 + 0.5 * p * (2.0 * xv - 1.0) + (p2 / 12.0) * (6.0 * xv * xv - 6.0 * xv + 1.0)
            flux = -(1.0 - 0.5 * p + p2 / 12.0)
            return {"u": u, "du": du, "flux": flux, "k": 1.0, "f": 0.0}
        if p > 500.0:
            u = 0.0 if xv <= 0.0 else math.exp(-p * (1.0 - xv))
            du = p * math.exp(-p * (1.0 - xv))
            flux = -p * math.exp(-p)
            return {"u": u, "du": du, "flux": flux, "k": 1.0, "f": 0.0}
        denom = math.expm1(p)
        u = math.expm1(p * xv) / denom
        du = p * math.exp(p * xv) / denom
        flux = -p / denom
        return {"u": u, "du": du, "flux": flux, "k": 1.0, "f": 0.0}
    # case == "jump"
    k1_v, k2_v, xj = cfg["k1"], cfg["k2"], cfg["x_jump"]
    flux = -(k1_v * k2_v) / (k2_v * xj + k1_v * (1.0 - xj))
    u_j = (-flux / k1_v) * xj
    if xv < xj:
        du = -flux / k1_v
        return {"u": du * xv, "du": du, "flux": flux, "k": k1_v, "f": 0.0}
    if xv > xj:
        du = -flux / k2_v
        return {"u": u_j + du * (xv - xj), "du": du, "flux": flux, "k": k2_v, "f": 0.0}
    k_harm = 2.0 * k1_v * k2_v / (k1_v + k2_v)
    return {"u": u_j, "du": -flux / k_harm, "flux": flux, "k": k_harm, "f": 0.0}


def harmonic_mean_k(k1, k2):
    return 2.0 * float(k1) * float(k2) / (float(k1) + float(k2))


def _harmonic_interval_k(cfg, a, b):
    if not cfg["has_jump"]:
        return 1.0
    xj = cfg["x_jump"]
    if b <= xj:
        return cfg["k1"]
    if a >= xj:
        return cfg["k2"]
    span = b - a
    if span <= 0.0:
        return harmonic_mean_k(cfg["k1"], cfg["k2"])
    alpha = (xj - a) / span
    beta = (b - xj) / span
    return 1.0 / (alpha / cfg["k1"] + beta / cfg["k2"])


def _pointwise_k(cfg, x):
    if not cfg["has_jump"]:
        return 1.0
    if x < cfg["x_jump"] - 1e-14:
        return cfg["k1"]
    if x > cfg["x_jump"] + 1e-14:
        return cfg["k2"]
    return 0.5 * (cfg["k1"] + cfg["k2"])


def _eval_f(cfg, x):
    if cfg["case"] == "smooth":
        return (math.pi ** 2) * math.sin(math.pi * x)
    return 0.0


_G4_PTS, _G4_WTS = np.polynomial.legendre.leggauss(4)


def _gauss4_integrate(fn, a, b, n_sub=2):
    panels = max(1, int(n_sub))
    step = (b - a) / panels
    half = 0.5 * step
    total = 0.0
    for p in range(panels):
        mid = a + (p + 0.5) * step
        for xi, w in zip(_G4_PTS, _G4_WTS):
            total += half * float(w) * float(fn(mid + half * float(xi)))
    return total


# ---------------------------------------------------------------------------
# 2. Genuine 1D FDM, FVM (harmonic face k), and P1/P2 FEM solvers
# ---------------------------------------------------------------------------

def solve_fdm_1d(case_name, n_int=16, pe=20.0, k1=1.0, k2=10.0, x_jump=0.5,
                 scheme="central", form="naive"):
    """1D uniform-grid FDM solver (central/upwind; naive pointwise k vs divergence form)."""
    n_i = int(n_int)
    if n_i < 2:
        raise ValueError("solve_fdm_1d requires n_int >= 2")
    cfg = _case_params(case_name, pe=pe, k1=k1, k2=k2, x_jump=x_jump)
    h = 1.0 / n_i
    xs = np.linspace(0.0, 1.0, n_i + 1)
    m = n_i - 1
    A = np.zeros((m, m), dtype=float)
    rhs = np.zeros(m, dtype=float)
    div_form = (form == "divergence")
    for i in range(1, n_i):
        xi = float(xs[i])
        if cfg["has_jump"] and div_form:
            kw = _harmonic_interval_k(cfg, xs[i - 1], xi)
            ke = _harmonic_interval_k(cfg, xi, xs[i + 1])
            aw, ap, ae = -kw / (h * h), (kw + ke) / (h * h), -ke / (h * h)
        else:
            ki = _pointwise_k(cfg, xi)
            aw, ap, ae = -ki / (h * h), 2.0 * ki / (h * h), -ki / (h * h)
        if cfg["pe"] != 0.0:
            if scheme == "upwind":
                if cfg["pe"] >= 0.0:
                    aw += -cfg["pe"] / h
                    ap += cfg["pe"] / h
                else:
                    ap += -cfg["pe"] / h
                    ae += cfg["pe"] / h
            else:
                aw += -0.5 * cfg["pe"] / h
                ae += 0.5 * cfg["pe"] / h
        row = i - 1
        bval = _eval_f(cfg, xi)
        if i == 1:
            bval -= aw * cfg["u0"]
        else:
            A[row, row - 1] = aw
        A[row, row] = ap
        if i == n_i - 1:
            bval -= ae * cfg["u1"]
        else:
            A[row, row + 1] = ae
        rhs[row] = bval
    u_int = np.linalg.solve(A, rhs)
    u = np.zeros(n_i + 1, dtype=float)
    u[0], u[1:-1], u[-1] = cfg["u0"], u_int, cfg["u1"]
    exact = np.array([eval_exact_1d(case_name, x, pe=pe, k1=k1, k2=k2, x_jump=x_jump)["u"] for x in xs])
    diff = np.abs(u - exact)
    wts = np.ones(n_i + 1, dtype=float)
    wts[0], wts[-1] = 0.5, 0.5
    l2_err = math.sqrt(h * float(np.sum(wts * diff * diff)))
    max_err = float(np.max(diff))
    k_l = _harmonic_interval_k(cfg, xs[0], xs[1])
    k_r = _harmonic_interval_k(cfg, xs[-2], xs[-1])
    if cfg["pe"] != 0.0:
        if scheme == "upwind":
            cl = cfg["pe"] * u[0] if cfg["pe"] >= 0.0 else cfg["pe"] * u[1]
            cr = cfg["pe"] * u[-2] if cfg["pe"] >= 0.0 else cfg["pe"] * u[-1]
        else:
            cl = 0.5 * cfg["pe"] * (u[0] + u[1])
            cr = 0.5 * cfg["pe"] * (u[-2] + u[-1])
    else:
        cl, cr = 0.0, 0.0
    flux_l = cl - k_l * (u[1] - u[0]) / h
    flux_r = cr - k_r * (u[-1] - u[-2]) / h
    cons_err = abs((flux_r - flux_l) - cfg["int_f"])
    return {
        "xs": xs, "u": u, "exact": exact, "matrix": A, "rhs": rhs,
        "l2_error": l2_err, "max_error": max_err,
        "flux_left": float(flux_l), "flux_right": float(flux_r),
        "conservation_error": float(cons_err), "max_cell_pe": abs(cfg["pe"]) * h,
    }


def solve_fvm_1d(case_name, n_cells=16, pe=20.0, k1=1.0, k2=10.0, x_jump=0.5,
                 scheme="central"):
    """1D cell-centered conservative FVM with exact harmonic face conductivities."""
    nc = int(n_cells)
    if nc < 1:
        raise ValueError("solve_fvm_1d requires n_cells >= 1")
    cfg = _case_params(case_name, pe=pe, k1=k1, k2=k2, x_jump=x_jump)
    h = 1.0 / nc
    faces = np.linspace(0.0, 1.0, nc + 1)
    centers = (np.arange(nc) + 0.5) * h
    k_face = np.zeros(nc + 1, dtype=float)
    k_face[0] = _harmonic_interval_k(cfg, 0.0, float(centers[0]))
    for j in range(1, nc):
        k_face[j] = _harmonic_interval_k(cfg, float(centers[j - 1]), float(centers[j]))
    k_face[nc] = _harmonic_interval_k(cfg, float(centers[-1]), 1.0)
    n_sub = max(1, math.ceil(h / 0.0625)) if cfg["case"] == "smooth" else 1
    cell_src = np.array([
        _gauss4_integrate(lambda x: _eval_f(cfg, x), float(faces[i]), float(faces[i + 1]), n_sub)
        if cfg["case"] == "smooth" else 0.0 for i in range(nc)
    ], dtype=float)
    A = np.zeros((nc, nc), dtype=float)
    rhs = cell_src.copy()
    d0 = 2.0 * k_face[0] / h
    c0_u0 = -d0 + (cfg["pe"] if (cfg["pe"] < 0.0 and scheme == "upwind") else 0.0)
    c0_const = d0 * cfg["u0"] + (0.0 if (cfg["pe"] < 0.0 and scheme == "upwind") else cfg["pe"] * cfg["u0"])
    A[0, 0] += -c0_u0
    rhs[0] += c0_const
    for j in range(1, nc):
        dj = k_face[j] / h
        cl, cr = dj, -dj
        if cfg["pe"] != 0.0:
            if scheme == "upwind":
                if cfg["pe"] >= 0.0:
                    cl += cfg["pe"]
                else:
                    cr += cfg["pe"]
            else:
                cl += 0.5 * cfg["pe"]
                cr += 0.5 * cfg["pe"]
        A[j - 1, j - 1] += cl
        A[j - 1, j] += cr
        A[j, j - 1] += -cl
        A[j, j] += -cr
    dn = 2.0 * k_face[nc] / h
    cn_un = dn + (cfg["pe"] if (cfg["pe"] >= 0.0 and scheme == "upwind") else 0.0)
    cn_const = -dn * cfg["u1"] + (0.0 if (cfg["pe"] >= 0.0 and scheme == "upwind") else cfg["pe"] * cfg["u1"])
    A[nc - 1, nc - 1] += cn_un
    rhs[nc - 1] -= cn_const
    u = np.linalg.solve(A, rhs)
    face_fluxes = np.zeros(nc + 1, dtype=float)
    face_fluxes[0] = c0_u0 * u[0] + c0_const
    for j in range(1, nc):
        dj = k_face[j] / h
        if cfg["pe"] != 0.0:
            conv = (cfg["pe"] * u[j - 1] if cfg["pe"] >= 0.0 else cfg["pe"] * u[j]) if scheme == "upwind" else 0.5 * cfg["pe"] * (u[j - 1] + u[j])
        else:
            conv = 0.0
        face_fluxes[j] = conv - dj * (u[j] - u[j - 1])
    face_fluxes[nc] = cn_un * u[-1] + cn_const
    cell_res = (face_fluxes[1:] - face_fluxes[:-1]) - cell_src
    cons_err = abs((face_fluxes[-1] - face_fluxes[0]) - cfg["int_f"])
    exact = np.array([eval_exact_1d(case_name, x, pe=pe, k1=k1, k2=k2, x_jump=x_jump)["u"] for x in centers])
    diff = np.abs(u - exact)
    return {
        "centers": centers, "faces": faces, "u": u, "exact": exact,
        "face_fluxes": face_fluxes, "cell_residuals": cell_res,
        "matrix": A, "rhs": rhs, "k_face": k_face,
        "l2_error": math.sqrt(h * float(np.sum(diff * diff))),
        "max_error": float(np.max(diff)),
        "conservation_error": float(cons_err),
        "max_cell_pe": abs(cfg["pe"]) * h,
    }


def eval_hat_basis(i, n_elem, x):
    """Evaluate 1D P1 linear hat basis N_i(x) on uniform partition of [0, 1]."""
    if i < 0 or i > n_elem or n_elem < 1:
        return 0.0
    if x < -1e-15 or x > 1.0 + 1e-15:
        return 0.0
    d = abs(float(x) * n_elem - i)
    return 0.0 if d >= 1.0 - 1e-15 else 1.0 - d


def _shape_1d(order, xi):
    if order == 1:
        return np.array([0.5 * (1.0 - xi), 0.5 * (1.0 + xi)]), np.array([-0.5, 0.5])
    return (
        np.array([0.5 * xi * (xi - 1.0), 1.0 - xi * xi, 0.5 * xi * (xi + 1.0)]),
        np.array([xi - 0.5, -2.0 * xi, xi + 0.5]),
    )


def _elem_subintervals(cfg, x_l, x_r, n_sub):
    spans = [(x_l, cfg["x_jump"]), (cfg["x_jump"], x_r)] if (
        cfg["has_jump"] and x_l + 1e-13 < cfg["x_jump"] < x_r - 1e-13
    ) else [(x_l, x_r)]
    out = []
    panels = max(1, int(n_sub))
    for a, b in spans:
        step = (b - a) / panels
        for p in range(panels):
            out.append((a + p * step, a + (p + 1) * step))
    return out


def solve_fem_1d(case_name, n_elem=16, order=1, pe=20.0, k1=1.0, k2=10.0, x_jump=0.5):
    """1D Galerkin FEM solver (P1 or P2) with jump-aware Gauss quadrature."""
    ne = int(n_elem)
    ord_p = 2 if int(order) == 2 else 1
    if ne < 1:
        raise ValueError("solve_fem_1d requires n_elem >= 1")
    cfg = _case_params(case_name, pe=pe, k1=k1, k2=k2, x_jump=x_jump)
    n_loc = ord_p + 1
    n_nodes = ord_p * ne + 1
    h = 1.0 / ne
    inv_half_h = 2.0 / h
    nodes = np.linspace(0.0, 1.0, n_nodes)
    n_sub_asm = max(1, math.ceil(h / 0.0625)) if cfg["case"] == "smooth" else 1
    n_sub_err = min(64, max(n_sub_asm, math.ceil(abs(cfg["pe"]) * h / 0.3) if cfg["pe"] != 0.0 else 1))
    m = n_nodes - 2
    K_int = np.zeros((m, m), dtype=float)
    rhs = np.zeros(m, dtype=float)
    row0_k = np.zeros(n_loc, dtype=float)
    row0_b = 0.0
    row_last_k = np.zeros(n_loc, dtype=float)
    row_last_b = 0.0
    for e in range(ne):
        x_l, x_r = e * h, (e + 1) * h
        g0 = ord_p * e
        ke = np.zeros((n_loc, n_loc), dtype=float)
        fe = np.zeros(n_loc, dtype=float)
        for a, b in _elem_subintervals(cfg, x_l, x_r, n_sub_asm):
            mid, half = 0.5 * (a + b), 0.5 * (b - a)
            for xi_q, w_q in zip(_G4_PTS, _G4_WTS):
                xq = mid + half * float(xi_q)
                wq = half * float(w_q)
                xi = (xq - x_l) * inv_half_h - 1.0
                phi, dphi = _shape_1d(ord_p, xi)
                d_n = dphi * inv_half_h
                kq = _pointwise_k(cfg, xq)
                fq = _eval_f(cfg, xq)
                fe += wq * fq * phi
                ke += wq * (kq * np.outer(d_n, d_n) + cfg["pe"] * np.outer(phi, d_n))
        for al in range(n_loc):
            gr = g0 + al
            if gr == 0:
                row0_b += fe[al]
                row0_k += ke[al, :]
            elif gr == n_nodes - 1:
                row_last_b += fe[al]
                row_last_k += ke[al, :]
            else:
                ir = gr - 1
                rhs[ir] += fe[al]
                for bl in range(n_loc):
                    gc = g0 + bl
                    val = ke[al, bl]
                    if gc == 0:
                        rhs[ir] -= val * cfg["u0"]
                    elif gc == n_nodes - 1:
                        rhs[ir] -= val * cfg["u1"]
                    else:
                        K_int[ir, gc - 1] += val
    u_int = np.linalg.solve(K_int, rhs)
    u = np.zeros(n_nodes, dtype=float)
    u[0], u[1:-1], u[-1] = cfg["u0"], u_int, cfg["u1"]
    l2_sq, h1_sq, max_err = 0.0, 0.0, 0.0
    ortho = np.zeros(n_nodes, dtype=float)
    for e in range(ne):
        x_l, x_r = e * h, (e + 1) * h
        g0 = ord_p * e
        ue = u[g0:g0 + n_loc]
        for a, b in _elem_subintervals(cfg, x_l, x_r, n_sub_err):
            mid, half = 0.5 * (a + b), 0.5 * (b - a)
            for xi_q, w_q in zip(_G4_PTS, _G4_WTS):
                xq = mid + half * float(xi_q)
                wq = half * float(w_q)
                xi = (xq - x_l) * inv_half_h - 1.0
                phi, dphi = _shape_1d(ord_p, xi)
                d_n = dphi * inv_half_h
                uh = float(np.dot(phi, ue))
                duh = float(np.dot(d_n, ue))
                ex = eval_exact_1d(case_name, xq, pe=pe, k1=k1, k2=k2, x_jump=x_jump)
                eu, edu = ex["u"] - uh, ex["du"] - duh
                max_err = max(max_err, abs(eu))
                l2_sq += wq * eu * eu
                h1_sq += wq * edu * edu
                for al in range(n_loc):
                    gi = g0 + al
                    if 0 < gi < n_nodes - 1:
                        ortho[gi] += wq * (ex["k"] * edu * d_n[al] + cfg["pe"] * edu * phi[al])
    r0 = float(np.dot(row0_k, u[:n_loc]) - row0_b)
    r_last = float(np.dot(row_last_k, u[n_nodes - n_loc:]) - row_last_b)
    flux_l = cfg["pe"] * cfg["u0"] + r0
    flux_r = cfg["pe"] * cfg["u1"] - r_last
    cons_err = abs((flux_r - flux_l) - cfg["int_f"])
    exact = np.array([eval_exact_1d(case_name, x, pe=pe, k1=k1, k2=k2, x_jump=x_jump)["u"] for x in nodes])
    return {
        "nodes": nodes, "u": u, "exact": exact, "matrix": K_int, "rhs": rhs,
        "l2_error": math.sqrt(max(0.0, l2_sq)), "h1_error": math.sqrt(max(0.0, h1_sq)),
        "max_error": max_err, "flux_left": flux_l, "flux_right": flux_r,
        "conservation_error": cons_err, "galerkin_ortho": float(np.max(np.abs(ortho))),
        "order": ord_p,
    }


def same_matrix_comparison(n_int=5):
    """Compare interior (n_int-1)x(n_int-1) matrices for uniform k=1, a=0 FDM, vertex-FVM, and P1 FEM."""
    n_i = int(n_int)
    h = 1.0 / n_i
    fdm = solve_fdm_1d("smooth", n_i)
    fem = solve_fem_1d("smooth", n_i, order=1)
    K_fdm_scaled = h * fdm["matrix"]
    # Vertex-centered FVM on dual control volumes [x_i - h/2, x_i + h/2]:
    # F_{i+1/2} - F_{i-1/2} = -(u_{i+1}-u_i)/h + (u_i-u_{i-1})/h
    m = n_i - 1
    K_fvm = np.zeros((m, m), dtype=float)
    for r in range(m):
        K_fvm[r, r] = 2.0 / h
        if r > 0:
            K_fvm[r, r - 1] = -1.0 / h
        if r < m - 1:
            K_fvm[r, r + 1] = -1.0 / h
    K_fem = fem["matrix"]
    return {
        "h": h, "K_fdm": K_fdm_scaled, "K_fvm": K_fvm, "K_fem": K_fem,
        "max_diff_fdm_fvm": float(np.max(np.abs(K_fdm_scaled - K_fvm))),
        "max_diff_fvm_fem": float(np.max(np.abs(K_fvm - K_fem))),
        "max_diff_fdm_fem": float(np.max(np.abs(K_fdm_scaled - K_fem))),
    }


# ---------------------------------------------------------------------------
# 3. 1D Nonlinear Inviscid Burgers Shock: Conservative FVM vs Non-Conservative FDM
# ---------------------------------------------------------------------------

def solve_burgers_shock(n_cells=100, n_steps=150, u_l=1.2, u_r=0.2, x0=0.22, cfl=0.50):
    """March u_t + (0.5 u^2)_x = 0 for u_L > u_R > 0 comparing FVM vs non-conservative u u_x."""
    nc = int(n_cells)
    dx = 1.0 / nc
    xs = (np.arange(nc) + 0.5) * dx
    dt = float(cfl) * dx / max(abs(u_l), abs(u_r), 1e-6)
    s_exact = 0.5 * (float(u_l) + float(u_r))
    u_init = np.where(xs < float(x0), float(u_l), float(u_r))
    u_fvm = u_init.copy()
    u_nc = u_init.copy()
    hist_fvm = [u_fvm.copy()]
    hist_nc = [u_nc.copy()]
    times = [0.0]
    for step in range(1, int(n_steps) + 1):
        # Conservative upwind FVM: F_{i+1/2} = 0.5 u_i^2 (since u >= 0)
        f_right = 0.5 * u_fvm * u_fvm
        f_left = np.empty_like(f_right)
        f_left[0] = 0.5 * float(u_l) * float(u_l)
        f_left[1:] = f_right[:-1]
        u_fvm = u_fvm - (dt / dx) * (f_right - f_left)
        # Non-conservative upwind FDM: u_i^{n+1} = u_i^n - (dt/dx) u_i^n (u_i^n - u_{i-1}^n)
        u_prev = np.empty_like(u_nc)
        u_prev[0] = float(u_l)
        u_prev[1:] = u_nc[:-1]
        u_nc = u_nc - (dt / dx) * u_nc * (u_nc - u_prev)
        hist_fvm.append(u_fvm.copy())
        hist_nc.append(u_nc.copy())
        times.append(step * dt)

    def _shock_pos(arr):
        mid = 0.5 * (float(u_l) + float(u_r))
        idx = int(np.argmin(np.abs(arr - mid)))
        if 0 < idx < nc - 1 and arr[idx - 1] != arr[idx + 1]:
            # Linear crossing estimate
            for k in range(nc - 1):
                if arr[k] >= mid >= arr[k + 1]:
                    w = (arr[k] - mid) / max(1e-12, arr[k] - arr[k + 1])
                    return float(xs[k] + w * dx)
        return float(xs[idx])

    t_end = times[-1]
    x_exact_end = float(x0) + s_exact * t_end
    x_fvm_end = _shock_pos(hist_fvm[-1])
    x_nc_end = _shock_pos(hist_nc[-1])
    # Exact mass gain over [0, t_end]: (F_in - F_out) * t_end
    mass_init = float(np.sum(u_init) * dx)
    exact_mass_end = mass_init + 0.5 * (float(u_l) ** 2 - float(u_r) ** 2) * t_end
    mass_err_fvm = abs(float(np.sum(hist_fvm[-1]) * dx) - exact_mass_end)
    mass_err_nc = abs(float(np.sum(hist_nc[-1]) * dx) - exact_mass_end)
    return {
        "xs": xs, "times": np.array(times), "dx": dx, "dt": dt,
        "u_l": float(u_l), "u_r": float(u_r), "x0": float(x0), "s_exact": s_exact,
        "hist_fvm": hist_fvm, "hist_nc": hist_nc,
        "x_exact_end": x_exact_end, "x_fvm_end": x_fvm_end, "x_nc_end": x_nc_end,
        "mass_err_fvm": mass_err_fvm, "mass_err_nc": mass_err_nc,
    }


# ---------------------------------------------------------------------------
# 4. 2D Curved-Hole Geometry Conformity: FDM Staircase vs FVM Cut-Cells vs FEM Triangles
# ---------------------------------------------------------------------------

def _poly_area(verts):
    if len(verts) < 3:
        return 0.0
    acc = 0.0
    n = len(verts)
    for i in range(n):
        p, q = verts[i], verts[(i + 1) % n]
        acc += p[0] * q[1] - q[0] * p[1]
    return 0.5 * acc


def _clip_square_outside_circle(x0, y0, x1, y1, r_hole):
    r2 = r_hole * r_hole
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    if all(cx * cx + cy * cy <= r2 + 1e-13 for cx, cy in corners):
        return []
    segs = []
    any_cut = False
    for e in range(4):
        ax, ay = corners[e]
        bx, by = corners[(e + 1) % 4]
        dx, dy = bx - ax, by - ay
        a_c = dx * dx + dy * dy
        b_c = ax * dx + ay * dy
        c_c = ax * ax + ay * ay - r2
        disc = b_c * b_c - a_c * c_c
        ts = [0.0]
        if disc > 1e-15:
            sd = math.sqrt(disc)
            t1, t2 = (-b_c - sd) / a_c, (-b_c + sd) / a_c
            if 1e-11 < t1 < 1.0 - 1e-11:
                ts.append(t1)
            if 1e-11 < t2 < 1.0 - 1e-11 and (len(ts) == 1 or t2 - ts[-1] > 1e-11):
                ts.append(t2)
        ts.append(1.0)
        for m in range(len(ts) - 1):
            ta, tb = ts[m], ts[m + 1]
            tm = 0.5 * (ta + tb)
            mx, my = ax + tm * dx, ay + tm * dy
            if mx * mx + my * my >= r2 - 1e-13:
                segs.append(((ax + ta * dx, ay + ta * dy), (ax + tb * dx, ay + tb * dy), e))
            else:
                any_cut = True
    if not segs:
        return []
    if not any_cut:
        return [{"verts": corners, "area": _poly_area(corners), "is_cut": False}]
    chains = []
    for p_a, p_b, e_idx in segs:
        if chains and math.hypot(chains[-1]["verts"][-1][0] - p_a[0], chains[-1]["verts"][-1][1] - p_a[1]) < 1e-9:
            chains[-1]["verts"].append(p_b)
            chains[-1]["end_e"] = e_idx
        else:
            chains.append({"verts": [p_a, p_b], "start_e": e_idx, "end_e": e_idx})
    if len(chains) > 1:
        p_end = chains[-1]["verts"][-1]
        p_st = chains[0]["verts"][0]
        if math.hypot(p_end[0] - p_st[0], p_end[1] - p_st[1]) < 1e-9:
            chains[0]["verts"] = chains[-1]["verts"][:-1] + chains[0]["verts"]
            chains[0]["start_e"] = chains[-1]["start_e"]
            chains.pop()
    polys = []
    for ch in chains:
        raw = list(ch["verts"])
        if len(chains) == 1 and ch["start_e"] == ch["end_e"]:
            mx = 0.5 * (raw[-1][0] + raw[0][0])
            my = 0.5 * (raw[-1][1] + raw[0][1])
            mr = math.hypot(mx, my)
            if mr > 1e-12:
                raw.append((r_hole * mx / mr, r_hole * my / mr))
        verts = []
        for pt in raw:
            if not verts or math.hypot(verts[-1][0] - pt[0], verts[-1][1] - pt[1]) > 1e-10:
                verts.append(pt)
        if len(verts) > 1 and math.hypot(verts[0][0] - verts[-1][0], verts[0][1] - verts[-1][1]) <= 1e-10:
            verts.pop()
        area = _poly_area(verts)
        if len(verts) >= 3 and area > 1e-11:
            polys.append({"verts": verts, "area": area, "is_cut": True})
    return polys


def curved_hole_geometry_comparison(res=12, hole_r=0.48):
    """Exact FDM staircase, FVM cut-cell polygon, and FEM conforming triangle comparison on [-1,1]^2 \\ disk(R)."""
    n_res = max(4, int(res))
    r_h = float(hole_r)
    h = 2.0 / n_res
    exact_area = 4.0 - math.pi * r_h * r_h
    exact_perim = 8.0 + 2.0 * math.pi * r_h
    # 1. FDM Cartesian staircase
    active = np.zeros((n_res, n_res), dtype=bool)
    for j in range(n_res):
        cy = -1.0 + (j + 0.5) * h
        for i in range(n_res):
            cx = -1.0 + (i + 0.5) * h
            active[j, i] = (cx * cx + cy * cy >= r_h * r_h)
    fdm_cells = []
    fdm_perim = 0.0
    for j in range(n_res):
        y0, y1 = -1.0 + j * h, -1.0 + (j + 1) * h
        for i in range(n_res):
            if not active[j, i]:
                continue
            x0, x1 = -1.0 + i * h, -1.0 + (i + 1) * h
            near = False
            for ni, nj in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if ni < 0 or ni >= n_res or nj < 0 or nj >= n_res:
                    fdm_perim += h
                elif not active[nj, ni]:
                    fdm_perim += h
                    near = True
            fdm_cells.append({"verts": [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], "is_boundary": near})
    fdm_area = len(fdm_cells) * h * h
    # 2. FVM cut-cell polygons
    fvm_polys = []
    fvm_area = 0.0
    for j in range(n_res):
        y0, y1 = -1.0 + j * h, -1.0 + (j + 1) * h
        for i in range(n_res):
            x0, x1 = -1.0 + i * h, -1.0 + (i + 1) * h
            for poly in _clip_square_outside_circle(x0, y0, x1, y1, r_h):
                fvm_polys.append(poly)
                fvm_area += poly["area"]
    # 3. FEM radial-to-square conforming triangulation
    n_side = n_res
    n_th = 4 * n_side
    n_rad = max(2, round(0.35 * n_res))
    outer_pts, inner_pts = [], []
    for k in range(n_th):
        side = k // n_side
        t = -1.0 + 2.0 * (k % n_side) / n_side
        if side == 0:
            ox, oy = 1.0, t
        elif side == 1:
            ox, oy = -t, 1.0
        elif side == 2:
            ox, oy = -1.0, -t
        else:
            ox, oy = t, -1.0
        outer_pts.append((ox, oy))
        th = math.atan2(oy, ox)
        inner_pts.append((r_h * math.cos(th), r_h * math.sin(th)))
    fem_nodes = []
    for r in range(n_rad + 1):
        frac = r / float(n_rad)
        for k in range(n_th):
            ip, op = inner_pts[k], outer_pts[k]
            fem_nodes.append(((1.0 - frac) * ip[0] + frac * op[0], (1.0 - frac) * ip[1] + frac * op[1]))
    fem_tris = []
    fem_area = 0.0
    for r in range(n_rad):
        for k in range(n_th):
            kn = (k + 1) % n_th
            a, b, c, d = r * n_th + k, (r + 1) * n_th + k, (r + 1) * n_th + kn, r * n_th + kn
            pa, pb, pc, pd = fem_nodes[a], fem_nodes[b], fem_nodes[c], fem_nodes[d]
            if math.hypot(pa[0] - pc[0], pa[1] - pc[1]) <= math.hypot(pb[0] - pd[0], pb[1] - pd[1]):
                fem_tris.extend([(a, b, c), (a, c, d)])
                fem_area += _poly_area([pa, pb, pc]) + _poly_area([pa, pc, pd])
            else:
                fem_tris.extend([(a, b, d), (b, c, d)])
                fem_area += _poly_area([pa, pb, pd]) + _poly_area([pb, pc, pd])
    return {
        "res": n_res, "h": h, "hole_r": r_h, "exact_area": exact_area, "exact_perim": exact_perim,
        "fdm": {"cells": fdm_cells, "area": fdm_area, "perim": fdm_perim,
                "rel_area_err": abs(fdm_area - exact_area) / exact_area,
                "rel_perim_err": abs(fdm_perim - exact_perim) / exact_perim},
        "fvm": {"polys": fvm_polys, "area": fvm_area,
                "rel_area_err": abs(fvm_area - exact_area) / exact_area},
        "fem": {"nodes": fem_nodes, "tris": fem_tris, "area": fem_area,
                "rel_area_err": abs(fem_area - exact_area) / exact_area},
    }


def curved_geometry_convergence(res_list=(8, 12, 16, 24, 32), hole_r=0.48):
    hs, e_fdm, e_fvm, e_fem = [], [], [], []
    for r in res_list:
        comp = curved_hole_geometry_comparison(res=r, hole_r=hole_r)
        hs.append(comp["h"])
        e_fdm.append(comp["fdm"]["rel_area_err"])
        e_fvm.append(comp["fvm"]["rel_area_err"])
        e_fem.append(comp["fem"]["rel_area_err"])
    return {
        "hs": np.array(hs), "fdm": np.array(e_fdm),
        "fvm": np.array(e_fvm), "fem": np.array(e_fem),
    }


# ---------------------------------------------------------------------------
# 5. Convergence Study Helper (1D Smooth, Layer, Aligned & Unaligned Jumps)
# ---------------------------------------------------------------------------

def _fit_slope(hs, errs):
    xs, ys = [], []
    for h_v, e_v in zip(hs, errs):
        if h_v > 0.0 and e_v > 1e-13 and math.isfinite(e_v):
            xs.append(math.log(h_v))
            ys.append(math.log(e_v))
    if len(xs) < 2:
        return None
    x_a, y_a = np.array(xs), np.array(ys)
    dx = x_a - np.mean(x_a)
    den = float(np.sum(dx * dx))
    return float(np.sum(dx * (y_a - np.mean(y_a))) / den) if den > 0.0 else None


def run_convergence_study(case_name="smooth", ns=(8, 16, 32, 64), pe=20.0,
                          k1=1.0, k2=10.0, x_jump=0.5):
    hs = np.array([1.0 / int(n) for n in ns], dtype=float)
    fdm_e, fvm_e, p1_e, p2_e = [], [], [], []
    for n in ns:
        fdm_e.append(solve_fdm_1d(case_name, n, pe=pe, k1=k1, k2=k2, x_jump=x_jump)["l2_error"])
        fvm_e.append(solve_fvm_1d(case_name, n, pe=pe, k1=k1, k2=k2, x_jump=x_jump)["l2_error"])
        p1_e.append(solve_fem_1d(case_name, n, order=1, pe=pe, k1=k1, k2=k2, x_jump=x_jump)["l2_error"])
        p2_e.append(solve_fem_1d(case_name, n, order=2, pe=pe, k1=k1, k2=k2, x_jump=x_jump)["l2_error"])
    fdm_a, fvm_a, p1_a, p2_a = np.array(fdm_e), np.array(fvm_e), np.array(p1_e), np.array(p2_e)
    return {
        "ns": list(ns), "hs": hs,
        "fdm": fdm_a, "fvm": fvm_a, "fem_p1": p1_a, "fem_p2": p2_a,
        "slopes": {
            "fdm": _fit_slope(hs, fdm_a), "fvm": _fit_slope(hs, fvm_a),
            "fem_p1": _fit_slope(hs, p1_a), "fem_p2": _fit_slope(hs, p2_a),
        },
    }


# ---------------------------------------------------------------------------
# 6. Genuine 2D Side-by-Side Arena Solver: -(k(x,y) grad u) = f on [0,1]^2
#    Jump k1=1 (x < 0.5) vs k2=8 (x >= 0.5), u = 0 on boundary
# ---------------------------------------------------------------------------

def solve_2d_arena_comparison(n=12, k1=1.0, k2=8.0, source_amp=18.0):
    """Solve 2D material-jump diffusion by naive 2D FDM, harmonic 2D FVM, and aligned 2D P1 FEM."""
    n_even = max(6, int(n) if int(n) % 2 == 0 else int(n) + 1)
    h = 1.0 / n_even
    k1_f, k2_f = float(k1), float(k2)
    amp = float(source_amp)

    def src_fn(x, y):
        return amp * math.sin(math.pi * x) * math.sin(math.pi * y)

    # --- 1. 2D Naive Pointwise FDM on (n+1)x(n+1) nodes ---
    xs_n = np.linspace(0.0, 1.0, n_even + 1)
    ys_n = np.linspace(0.0, 1.0, n_even + 1)
    m = n_even - 1
    A_fdm = np.zeros((m * m, m * m), dtype=float)
    b_fdm = np.zeros(m * m, dtype=float)
    for j in range(1, n_even):
        for i in range(1, n_even):
            idx = (j - 1) * m + (i - 1)
            xi, yj = float(xs_n[i]), float(ys_n[j])
            ki = k1_f if xi < 0.5 - 1e-12 else (k2_f if xi > 0.5 + 1e-12 else 0.5 * (k1_f + k2_f))
            A_fdm[idx, idx] = 4.0 * ki / (h * h)
            for ni, nj in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if 1 <= ni <= m and 1 <= nj <= m:
                    A_fdm[idx, (nj - 1) * m + (ni - 1)] = -ki / (h * h)
            b_fdm[idx] = src_fn(xi, yj)
    u_fdm = np.zeros((n_even + 1, n_even + 1), dtype=float)
    u_fdm[1:-1, 1:-1] = np.linalg.solve(A_fdm, b_fdm).reshape((m, m))

    # --- 2. 2D Cell-Centered Harmonic FVM on n x n control volumes ---
    xc_f = (np.arange(n_even) + 0.5) * h
    yc_f = (np.arange(n_even) + 0.5) * h
    k_cell = np.where(xc_f[None, :] < 0.5, k1_f, k2_f) * np.ones((n_even, n_even), dtype=float)
    A_fvm = np.zeros((n_even * n_even, n_even * n_even), dtype=float)
    b_fvm = np.zeros(n_even * n_even, dtype=float)
    for j in range(n_even):
        for i in range(n_even):
            idx = j * n_even + i
            k_c = float(k_cell[j, i])
            b_fvm[idx] = src_fn(float(xc_f[i]), float(yc_f[j])) * h * h
            for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ni, nj = i + di, j + dj
                if 0 <= ni < n_even and 0 <= nj < n_even:
                    k_nb = float(k_cell[nj, ni])
                    k_f = harmonic_mean_k(k_c, k_nb)
                    A_fvm[idx, idx] += k_f
                    A_fvm[idx, nj * n_even + ni] -= k_f
                else:
                    # Dirichlet u = 0 at half-cell distance h/2 -> conductance 2 * k_c
                    A_fvm[idx, idx] += 2.0 * k_c
    u_fvm_vec = np.linalg.solve(A_fvm, b_fvm)
    u_fvm = u_fvm_vec.reshape((n_even, n_even))
    # Verify exact discrete global flux balance: sum_boundary_out_flux - sum_cell_sources
    out_flux = 0.0
    for j in range(n_even):
        for i in range(n_even):
            k_c = float(k_cell[j, i])
            for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ni, nj = i + di, j + dj
                if not (0 <= ni < n_even and 0 <= nj < n_even):
                    out_flux += 2.0 * k_c * float(u_fvm[j, i])
    fvm_flux_err = abs(out_flux - float(np.sum(b_fvm)))

    # --- 3. 2D P1 Triangular FEM aligned with seam x = 0.5 ---
    n_tot = (n_even + 1) * (n_even + 1)
    K_fem = np.zeros((n_tot, n_tot), dtype=float)
    F_fem = np.zeros(n_tot, dtype=float)
    tris = []
    nodes = [(float(xs_n[i]), float(ys_n[j])) for j in range(n_even + 1) for i in range(n_even + 1)]
    stride = n_even + 1
    for j in range(n_even):
        for i in range(n_even):
            n00 = j * stride + i
            n10 = n00 + 1
            n01 = (j + 1) * stride + i
            n11 = n01 + 1
            k_el = k1_f if (i + 0.5) * h < 0.5 else k2_f
            for tri in ((n00, n10, n11), (n00, n11, n01)):
                tris.append(tri)
                (x0, y0), (x1, y1), (x2, y2) = [nodes[idx] for idx in tri]
                two_a = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
                area = 0.5 * abs(two_a)
                grads = np.array([
                    [(y1 - y2) / two_a, (x2 - x1) / two_a],
                    [(y2 - y0) / two_a, (x0 - x2) / two_a],
                    [(y0 - y1) / two_a, (x1 - x0) / two_a],
                ])
                cx = (x0 + x1 + x2) / 3.0
                cy = (y0 + y1 + y2) / 3.0
                f_tri = src_fn(cx, cy)
                for a in range(3):
                    F_fem[tri[a]] += (area / 3.0) * f_tri
                    for b in range(3):
                        K_fem[tri[a], tri[b]] += k_el * area * float(np.dot(grads[a], grads[b]))
    for j in range(n_even + 1):
        for i in range(n_even + 1):
            if i == 0 or i == n_even or j == 0 or j == n_even:
                nid = j * stride + i
                K_fem[nid, :] = 0.0
                K_fem[:, nid] = 0.0
                K_fem[nid, nid] = 1.0
                F_fem[nid] = 0.0
    u_fem = np.linalg.solve(K_fem, F_fem).reshape((n_even + 1, n_even + 1))

    # Relative L2 difference vs aligned FEM solution on shared grid
    ref_peak = max(1e-9, float(np.max(u_fem)))
    fdm_rel_err = math.sqrt(float(np.mean((u_fdm - u_fem) ** 2))) / ref_peak
    # Evaluate FEM at FVM cell centers (average of 4 cell corners) for clean cell-center comparison
    fem_centers = 0.25 * (u_fem[:-1, :-1] + u_fem[:-1, 1:] + u_fem[1:, :-1] + u_fem[1:, 1:])
    fvm_rel_diff = math.sqrt(float(np.mean((u_fvm - fem_centers) ** 2))) / ref_peak
    return {
        "n": n_even, "h": h, "k1": k1_f, "k2": k2_f,
        "xs_n": xs_n, "ys_n": ys_n, "xc_f": xc_f, "yc_f": yc_f,
        "u_fdm": u_fdm, "u_fvm": u_fvm, "u_fem": u_fem,
        "nodes": np.asarray(nodes), "tris": tris,
        "fvm_flux_err": float(fvm_flux_err),
        "fdm_rel_err": float(fdm_rel_err),
        "fvm_rel_diff": float(fvm_rel_diff),
        "peak_fdm": float(np.max(u_fdm)),
        "peak_fvm": float(np.max(u_fvm)),
        "peak_fem": float(np.max(u_fem)),
    }


# ---------------------------------------------------------------------------
# 7. Shared CVD-safe palettes & framed Manim drawing helpers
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


def _frame_axes(scene, axes, x_range, y_range, stroke_width=2.0):
    from manim import Polygon
    p00 = axes.c2p(x_range[0], y_range[0])
    p10 = axes.c2p(x_range[1], y_range[0])
    p11 = axes.c2p(x_range[1], y_range[1])
    p01 = axes.c2p(x_range[0], y_range[1])
    return Polygon(p00, p10, p11, p01, color=scene.ink(), stroke_width=stroke_width, fill_opacity=0.0)


def _legend_entry(scene, label, color):
    from manim import Line, RIGHT, VGroup
    swatch = Line([0.0, 0.0, 0.0], [0.50, 0.0, 0.0], color=color, stroke_width=4.6)
    txt = scene.make_text(label, color=color).scale(0.84)
    return VGroup(swatch, txt).arrange(RIGHT, buff=0.18)


def _make_bar_axes(scene, center=(-2.10, -0.05, 0.0), x_len=7.0, y_len=3.8,
                   y_range=(-0.15, 1.35, 0.5)):
    from manim import Axes, DOWN, Line, VGroup
    ax = Axes(
        x_range=[0.0, 1.0, 0.25], y_range=list(y_range),
        x_length=x_len, y_length=y_len,
        axis_config={"color": scene.ink(), "stroke_width": 0.0, "include_numbers": False,
                     "include_tip": False, "include_ticks": False})
    ax.move_to(list(center))
    frame = _frame_axes(scene, ax, (0.0, 1.0), (y_range[0], y_range[1]), stroke_width=2.1)
    ticks = VGroup()
    for xv in (0.25, 0.50, 0.75):
        p = ax.c2p(xv, y_range[0])
        ticks.add(Line(p, p + DOWN * 0.08, color=scene.ink(), stroke_width=1.5))
    return ax, frame, VGroup(frame, ticks)


def _make_cube_wireframe(center=(0.0, 0.0, 0.0), side=2.4, color="#8FA4C2", stroke_width=1.2):
    """Exact 1:1:1 wireframe cube box for 3D comparison scenes."""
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
        box.add(Line3D(corners[a], corners[b], color=col, thickness=0.0085 * stroke_width))
    return box
