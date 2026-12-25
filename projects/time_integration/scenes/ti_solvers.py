"""Authoritative numerical time-integration solvers and shared Manim visual helpers.

Every plotted orbit, convergence curve, 3D Dahlquist stability surface, Butcher
stage slope, adaptive step history, stiff decay curve, BDF boundary locus,
implicit RK gain, Hamiltonian phase shell, Strang splitting error, Method of
Lines spectrum, Von Neumann dispersion curve, Parareal sweep, and Pareto front
is computed directly by these double-precision solvers.
"""

import cmath
import math
import numpy as np


# ---------------------------------------------------------------------------
# 1. Constants & Dahlquist Stability Functions R(z)
# ---------------------------------------------------------------------------

SDIRK2_GAMMA = 1.0 - math.sqrt(0.5)  # 0.2928932188134525

# Exact Alexander 3-stage L-stable SDIRK diagonal root of g^3 - 3g^2 + 1.5g - 1/6 = 0
SDIRK3_GAMMA = 0.4358665215084590

BDF_COEFFS = {
    1: (np.array([-1.0, 1.0]), 1.0),
    2: (np.array([1.0 / 3.0, -4.0 / 3.0, 1.0]), 2.0 / 3.0),
    3: (np.array([-2.0 / 11.0, 9.0 / 11.0, -18.0 / 11.0, 1.0]), 6.0 / 11.0),
    4: (np.array([3.0 / 25.0, -16.0 / 25.0, 36.0 / 25.0, -48.0 / 25.0, 1.0]), 12.0 / 25.0),
    5: (np.array([-12.0 / 137.0, 75.0 / 137.0, -200.0 / 137.0, 300.0 / 137.0, -300.0 / 137.0, 1.0]), 60.0 / 137.0),
    6: (np.array([10.0 / 147.0, -72.0 / 147.0, 225.0 / 147.0, -400.0 / 147.0, 450.0 / 147.0, -360.0 / 147.0, 1.0]), 60.0 / 147.0),
    7: (np.array([-60.0 / 1089.0, 490.0 / 1089.0, -1764.0 / 1089.0, 3675.0 / 1089.0, -4900.0 / 1089.0, 4410.0 / 1089.0, -2940.0 / 1089.0, 1.0]), 420.0 / 1089.0),
}

BDF_WEDGE_DEG = {
    1: 90.0,
    2: 90.0,
    3: 86.03,
    4: 73.35,
    5: 51.84,
    6: 17.84,
}


def stability_function(method, z, theta=0.5, gamma=None):
    """Evaluate exact complex Dahlquist stability function R(z) at scalar or array z."""
    key = str(method).lower()
    zv = np.asarray(z, dtype=np.complex128)
    if key in ("fe", "rk1", "euler"):
        out = 1.0 + zv
    elif key in ("rk2", "midpoint", "heun"):
        out = 1.0 + zv + 0.5 * (zv ** 2)
    elif key in ("rk3", "ssprk3"):
        out = 1.0 + zv + 0.5 * (zv ** 2) + (zv ** 3) / 6.0
    elif key == "rk4":
        out = 1.0 + zv + 0.5 * (zv ** 2) + (zv ** 3) / 6.0 + (zv ** 4) / 24.0
    elif key in ("be", "bdf1", "radau1"):
        out = 1.0 / (1.0 - zv)
    elif key in ("cn", "trapezoidal", "implicit_midpoint"):
        out = (1.0 + 0.5 * zv) / (1.0 - 0.5 * zv)
    elif key == "theta":
        th = float(theta)
        out = (1.0 + (1.0 - th) * zv) / (1.0 - th * zv)
    elif key == "gauss2":
        z2 = zv ** 2
        out = (1.0 + 0.5 * zv + z2 / 12.0) / (1.0 - 0.5 * zv + z2 / 12.0)
    elif key == "radau2":
        z2 = zv ** 2
        out = (1.0 + zv / 3.0) / (1.0 - (2.0 / 3.0) * zv + z2 / 6.0)
    elif key == "sdirk2":
        g = SDIRK2_GAMMA if gamma is None else float(gamma)
        out = (1.0 + (1.0 - 2.0 * g) * zv) / ((1.0 - g * zv) ** 2)
    elif key == "sdirk3":
        g = SDIRK3_GAMMA if gamma is None else float(gamma)
        tau2 = 0.5 * (1.0 + g)
        b1 = -(6.0 * g * g - 16.0 * g + 1.0) / 4.0
        b2 = (6.0 * g * g - 20.0 * g + 5.0) / 4.0
        A = np.array([[g, 0.0, 0.0], [tau2 - g, g, 0.0], [b1, b2, g]], dtype=np.complex128)
        b = np.array([b1, b2, g], dtype=np.complex128)
        ones = np.ones(3, dtype=np.complex128)
        flat = zv.ravel()
        vals = np.empty_like(flat)
        eye3 = np.eye(3, dtype=np.complex128)
        for idx, zc in enumerate(flat):
            sol = np.linalg.solve(eye3 - zc * A, ones)
            vals[idx] = 1.0 + zc * np.dot(b, sol)
        out = vals.reshape(zv.shape)
    else:
        raise ValueError(f"Unknown stability_function method: {method}")
    if np.ndim(z) == 0:
        return complex(out)
    return out


def stability_surface_grid(method, re_lim=(-3.2, 2.2), im_lim=(-2.7, 2.7), n_re=42, n_im=42, cap=2.2):
    """Compute clipped |R(z)| surface over a regular (Re z, Im z) grid for 3D visualization."""
    re_vals = np.linspace(float(re_lim[0]), float(re_lim[1]), int(n_re))
    im_vals = np.linspace(float(im_lim[0]), float(im_lim[1]), int(n_im))
    RR, II = np.meshgrid(re_vals, im_vals)
    Z = RR + 1j * II
    with np.errstate(divide="ignore", invalid="ignore"):
        mag = np.abs(stability_function(method, Z))
    mag = np.where(np.isfinite(mag), mag, float(cap))
    mag = np.clip(mag, 0.0, float(cap))
    return re_vals, im_vals, mag


def rk4_boundary_curve(n_ang=240):
    """Trace polar boundary |R_RK4(r * e^{i theta})| = 1 around center z0 = -1.0."""
    thetas = np.linspace(0.0, 2.0 * math.pi, int(n_ang) + 1)
    pts = []
    for th in thetas:
        # Bisect radial distance r from center (-1.0, 0.0) where |R_RK4| = 1
        lo, hi = 0.0, 3.6
        for _ in range(36):
            mid = 0.5 * (lo + hi)
            z = complex(-1.0 + mid * math.cos(th), mid * math.sin(th))
            if abs(stability_function("rk4", z)) <= 1.0:
                lo = mid
            else:
                hi = mid
        r = 0.5 * (lo + hi)
        pts.append((-1.0 + r * math.cos(th), r * math.sin(th)))
    return np.asarray(pts, dtype=float)


def bdf_boundary_locus(k, n_pts=360):
    """Exact BDF-k stability boundary locus z(theta) = sum_{m=1}^k (1 - e^{-i theta})^m / m."""
    if k < 1 or k > 7:
        raise ValueError(f"BDF order k must sit in 1..7, got {k}")
    thetas = np.linspace(0.0, 2.0 * math.pi, int(n_pts) + 1)
    zs = np.zeros_like(thetas, dtype=np.complex128)
    for m in range(1, int(k) + 1):
        zs += ((1.0 - np.exp(-1j * thetas)) ** m) / float(m)
    return thetas, zs.real, zs.imag


def bdf_zero_stability_roots(k):
    """Roots of first characteristic polynomial rho(zeta) = sum alpha_j zeta^j for BDF-k."""
    if k not in BDF_COEFFS:
        raise ValueError(f"Unsupported BDF order k={k}")
    alpha, _ = BDF_COEFFS[k]
    # np.roots expects descending powers [alpha_k, ..., alpha_0]
    roots = np.roots(alpha[::-1])
    max_abs = float(np.max(np.abs(roots)))
    # Check simple unimodular roots
    on_circle = [r for r in roots if abs(abs(r) - 1.0) < 1e-6]
    simple_ok = True
    for i in range(len(on_circle)):
        for j in range(i + 1, len(on_circle)):
            if abs(on_circle[i] - on_circle[j]) < 1e-5:
                simple_ok = False
    return roots, max_abs, (max_abs <= 1.0 + 1e-9 and simple_ok)


# ---------------------------------------------------------------------------
# 2. General Vector ODE Integrators (Explicit, Implicit, Adaptive, Multistep)
# ---------------------------------------------------------------------------

def _as_vec(y):
    arr = np.asarray(y, dtype=float)
    if arr.ndim == 0:
        return arr.reshape(1), True
    return arr.astype(float, copy=True), False


def _fd_jacobian(f_vec, t, y, f0):
    n = y.size
    J = np.zeros((n, n), dtype=float)
    for j in range(n):
        eps = 1e-7 * max(1.0, abs(float(y[j])))
        yp = y.copy()
        yp[j] += eps
        fp = f_vec(t, yp)
        J[:, j] = (fp - f0) / eps
    return J


def _solve_implicit_stage(f_vec, jac_vec, t_eval, rhs, coef, y_guess, tol=1e-11, max_iter=25):
    """Solve Y - rhs - coef * f(t_eval, Y) = 0 with damped Newton-Raphson."""
    Y = y_guess.copy()
    n = Y.size
    eye_n = np.eye(n, dtype=float)
    evals = 0
    for _ in range(max_iter):
        fY = f_vec(t_eval, Y)
        evals += 1
        G = Y - rhs - coef * fY
        res = float(np.max(np.abs(G)))
        scale = 1.0 + float(np.max(np.abs(Y)))
        if res <= tol * scale:
            return Y, fY, True, evals
        if jac_vec is not None:
            Jf = jac_vec(t_eval, Y)
        else:
            Jf = _fd_jacobian(f_vec, t_eval, Y, fY)
            evals += n
        JG = eye_n - coef * Jf
        try:
            delta = np.linalg.solve(JG, -G)
        except np.linalg.LinAlgError:
            return Y, fY, False, evals
        alpha = 1.0
        for _ in range(5):
            Yc = Y + alpha * delta
            fc = f_vec(t_eval, Yc)
            evals += 1
            rc = float(np.max(np.abs(Yc - rhs - coef * fc)))
            if rc <= 10.0 * res or rc <= tol * (1.0 + float(np.max(np.abs(Yc)))):
                Y = Yc
                fY = fc
                break
            alpha *= 0.5
        if float(np.max(np.abs(alpha * delta))) <= tol * (1.0 + float(np.max(np.abs(Y)))):
            return Y, fY, True, evals
    return Y, f_vec(t_eval, Y), False, evals + 1


class ODEIntegrator:
    """Unified time integrator covering explicit RK, implicit Euler/CN/BDF2/Radau/Gauss/SDIRK, and adaptive RK23."""

    def __init__(self, f, jac=None):
        self.f = f
        self.jac = jac

    def _wrap(self, is_scalar):
        def f_vec(t, y):
            val = self.f(t, float(y[0])) if is_scalar else self.f(t, y)
            return np.asarray(val, dtype=float).reshape(-1)

        jac_vec = None
        if self.jac is not None:
            def jac_vec(t, y):
                val = self.jac(t, float(y[0])) if is_scalar else self.jac(t, y)
                arr = np.asarray(val, dtype=float)
                return arr.reshape((y.size, y.size))
        return f_vec, jac_vec

    def _step_grid(self, t0, t_end, dt):
        raw = (float(t_end) - float(t0)) / float(dt)
        n_steps = max(1, int(round(raw))) if abs(raw - round(raw)) < 1e-9 else int(math.ceil(raw - 1e-12))
        return n_steps

    def integrate(self, method, y0, t0, t_end, dt, max_abs=1e7):
        key = str(method).lower()
        y_curr, is_scalar = _as_vec(y0)
        f_vec, jac_vec = self._wrap(is_scalar)
        n_steps = self._step_grid(t0, t_end, dt)
        ts = [float(t0)]
        ys = [float(y_curr[0]) if is_scalar else y_curr.copy()]
        evals = 0
        diverged = False
        t = float(t0)
        y_prev = None

        for s in range(n_steps):
            h = (float(t_end) - t) if s == n_steps - 1 else float(dt)
            t_next = float(t_end) if s == n_steps - 1 else (t + h)

            if key in ("fe", "euler"):
                k1 = f_vec(t, y_curr)
                evals += 1
                y_next = y_curr + h * k1
            elif key in ("rk2", "midpoint"):
                k1 = f_vec(t, y_curr)
                k2 = f_vec(t + 0.5 * h, y_curr + 0.5 * h * k1)
                evals += 2
                y_next = y_curr + h * k2
            elif key == "rk4":
                k1 = f_vec(t, y_curr)
                k2 = f_vec(t + 0.5 * h, y_curr + 0.5 * h * k1)
                k3 = f_vec(t + 0.5 * h, y_curr + 0.5 * h * k2)
                k4 = f_vec(t + h, y_curr + h * k3)
                evals += 4
                y_next = y_curr + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            elif key in ("be", "radau1", "bdf1"):
                y_next, _, _, ev = _solve_implicit_stage(f_vec, jac_vec, t_next, y_curr, h, y_curr)
                evals += ev
            elif key in ("cn", "trapezoidal"):
                f0 = f_vec(t, y_curr)
                evals += 1
                rhs = y_curr + 0.5 * h * f0
                y_next, _, _, ev = _solve_implicit_stage(f_vec, jac_vec, t_next, rhs, 0.5 * h, y_curr)
                evals += ev
            elif key == "bdf2":
                if s == 0:
                    y_next, _, _, ev = _solve_implicit_stage(f_vec, jac_vec, t_next, y_curr, h, y_curr)
                    evals += ev
                else:
                    rhs = (4.0 / 3.0) * y_curr - (1.0 / 3.0) * y_prev
                    y_next, _, _, ev = _solve_implicit_stage(f_vec, jac_vec, t_next, rhs, (2.0 / 3.0) * h, y_curr)
                    evals += ev
            elif key == "sdirk2":
                g = SDIRK2_GAMMA
                y1, f1, _, ev1 = _solve_implicit_stage(f_vec, jac_vec, t + g * h, y_curr, g * h, y_curr)
                rhs2 = y_curr + (1.0 - g) * h * f1
                y_next, _, _, ev2 = _solve_implicit_stage(f_vec, jac_vec, t_next, rhs2, g * h, y1)
                evals += ev1 + ev2
            elif key in ("radau2", "gauss2"):
                y_next, ev = self._step_irk2(key, f_vec, jac_vec, t, y_curr, h)
                evals += ev
            else:
                raise ValueError(f"Unknown ODEIntegrator method: {method}")

            if not np.all(np.isfinite(y_next)) or float(np.max(np.abs(y_next))) > float(max_abs):
                diverged = True
                break
            y_prev = y_curr.copy()
            y_curr = y_next
            t = t_next
            ts.append(t)
            ys.append(float(y_curr[0]) if is_scalar else y_curr.copy())

        return {
            "t": np.asarray(ts, dtype=float),
            "y": np.asarray(ys, dtype=float),
            "evals": int(evals),
            "steps": len(ts) - 1,
            "diverged": bool(diverged),
        }

    def _step_irk2(self, key, f_vec, jac_vec, t, y, h, tol=1e-11, max_iter=25):
        if key == "radau2":
            A = np.array([[5.0 / 12.0, -1.0 / 12.0], [3.0 / 4.0, 1.0 / 4.0]], dtype=float)
            c = (1.0 / 3.0, 1.0)
        else:
            s = math.sqrt(3.0) / 6.0
            A = np.array([[0.25, 0.25 - s], [0.25 + s, 0.25]], dtype=float)
            c = (0.5 - s, 0.5 + s)
        n = y.size
        t1, t2 = t + c[0] * h, t + c[1] * h
        Y1, Y2 = y.copy(), y.copy()
        eye2 = np.eye(2 * n, dtype=float)
        evals = 0
        for _ in range(max_iter):
            f1, f2 = f_vec(t1, Y1), f_vec(t2, Y2)
            evals += 2
            G1 = Y1 - y - h * (A[0, 0] * f1 + A[0, 1] * f2)
            G2 = Y2 - y - h * (A[1, 0] * f1 + A[1, 1] * f2)
            G = np.concatenate([G1, G2])
            scale = 1.0 + max(float(np.max(np.abs(Y1))), float(np.max(np.abs(Y2))))
            if float(np.max(np.abs(G))) <= tol * scale:
                break
            J1 = jac_vec(t1, Y1) if jac_vec is not None else _fd_jacobian(f_vec, t1, Y1, f1)
            J2 = jac_vec(t2, Y2) if jac_vec is not None else _fd_jacobian(f_vec, t2, Y2, f2)
            if jac_vec is None:
                evals += 2 * n
            JG = eye2.copy()
            JG[:n, :n] -= h * A[0, 0] * J1
            JG[:n, n:] -= h * A[0, 1] * J2
            JG[n:, :n] -= h * A[1, 0] * J1
            JG[n:, n:] -= h * A[1, 1] * J2
            delta = np.linalg.solve(JG, -G)
            Y1 = Y1 + delta[:n]
            Y2 = Y2 + delta[n:]
            if float(np.max(np.abs(delta))) <= tol * scale:
                break
        if key == "radau2":
            return Y2, evals
        return y + math.sqrt(3.0) * (Y2 - Y1), evals

    def integrate_adaptive_rk23(self, y0, t0, t_end, dt0=0.15, rtol=1e-4, atol=1e-6, max_steps=4000):
        """Bogacki-Shampine 3(2) embedded adaptive Runge-Kutta pair with FSAL."""
        y_curr, is_scalar = _as_vec(y0)
        f_vec, _ = self._wrap(is_scalar)
        t = float(t0)
        h = min(float(dt0), float(t_end) - t)
        k1 = f_vec(t, y_curr)
        evals = 1
        ts = [t]
        ys = [float(y_curr[0]) if is_scalar else y_curr.copy()]
        dts = []
        errs = []
        rejected = 0
        history = []

        for _ in range(int(max_steps)):
            if t >= float(t_end) - 1e-13:
                break
            last = False
            if t + h >= float(t_end):
                h = float(t_end) - t
                last = True
            k2 = f_vec(t + 0.5 * h, y_curr + 0.5 * h * k1)
            k3 = f_vec(t + 0.75 * h, y_curr + 0.75 * h * k2)
            y_hi = y_curr + h * ((2.0 / 9.0) * k1 + (1.0 / 3.0) * k2 + (4.0 / 9.0) * k3)
            k4 = f_vec(t + h, y_hi)
            evals += 3
            y_lo = y_curr + h * ((7.0 / 24.0) * k1 + 0.25 * k2 + (1.0 / 3.0) * k3 + 0.125 * k4)
            err_vec = y_hi - y_lo
            sc = float(atol) + float(rtol) * np.maximum(np.abs(y_curr), np.abs(y_hi))
            err_norm = float(np.sqrt(np.mean((err_vec / sc) ** 2)))
            accepted = bool(np.isfinite(err_norm) and err_norm <= 1.0)
            history.append({"t": t + h, "dt": h, "err": err_norm, "accepted": accepted})
            if accepted:
                t = float(t_end) if last else (t + h)
                y_curr = y_hi
                k1 = k4  # FSAL reuse
                ts.append(t)
                ys.append(float(y_curr[0]) if is_scalar else y_curr.copy())
                dts.append(h)
                errs.append(err_norm)
                fac = 4.0 if err_norm < 1e-14 else min(4.0, max(0.2, 0.9 * (err_norm ** (-1.0 / 3.0))))
                h = max(1e-6, min(0.55, h * fac))
            else:
                rejected += 1
                fac = max(0.2, min(0.85, 0.9 * (max(err_norm, 1e-12) ** (-1.0 / 3.0))))
                h = max(1e-7, h * fac)

        return {
            "t": np.asarray(ts, dtype=float),
            "y": np.asarray(ys, dtype=float),
            "dts": np.asarray(dts, dtype=float),
            "errs": np.asarray(errs, dtype=float),
            "accepted": len(dts),
            "rejected": int(rejected),
            "evals": int(evals),
            "history": history,
        }


# Convenience functional wrappers
def forward_euler(f, y0, t0, t_end, dt):
    return ODEIntegrator(f).integrate("fe", y0, t0, t_end, dt)


def backward_euler(f, y0, t0, t_end, dt, jac=None):
    return ODEIntegrator(f, jac=jac).integrate("be", y0, t0, t_end, dt)


def crank_nicolson(f, y0, t0, t_end, dt, jac=None):
    return ODEIntegrator(f, jac=jac).integrate("cn", y0, t0, t_end, dt)


def rk2_midpoint(f, y0, t0, t_end, dt):
    return ODEIntegrator(f).integrate("rk2", y0, t0, t_end, dt)


def rk4(f, y0, t0, t_end, dt):
    return ODEIntegrator(f).integrate("rk4", y0, t0, t_end, dt)


def adaptive_rk23(f, y0, t0, t_end, dt0=0.15, rtol=1e-4, atol=1e-6):
    return ODEIntegrator(f).integrate_adaptive_rk23(y0, t0, t_end, dt0=dt0, rtol=rtol, atol=atol)


def bdf2(f, y0, t0, t_end, dt, jac=None):
    return ODEIntegrator(f, jac=jac).integrate("bdf2", y0, t0, t_end, dt)


def radau_1(f, y0, t0, t_end, dt, jac=None):
    return ODEIntegrator(f, jac=jac).integrate("radau1", y0, t0, t_end, dt)


def radau_2(f, y0, t0, t_end, dt, jac=None):
    return ODEIntegrator(f, jac=jac).integrate("radau2", y0, t0, t_end, dt)


def gauss_2(f, y0, t0, t_end, dt, jac=None):
    return ODEIntegrator(f, jac=jac).integrate("gauss2", y0, t0, t_end, dt)


def sdirk_2(f, y0, t0, t_end, dt, jac=None):
    return ODEIntegrator(f, jac=jac).integrate("sdirk2", y0, t0, t_end, dt)


def rk4_stage_slopes(f, t, y, dt):
    """Return exact intermediate states and slopes (k1, k2, k3, k4) for one scalar RK4 step."""
    k1 = float(f(t, y))
    y2 = y + 0.5 * dt * k1
    k2 = float(f(t + 0.5 * dt, y2))
    y3 = y + 0.5 * dt * k2
    k3 = float(f(t + 0.5 * dt, y3))
    y4 = y + dt * k3
    k4 = float(f(t + dt, y4))
    y_next = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return {
        "k1": k1, "k2": k2, "k3": k3, "k4": k4,
        "pts": [(t, y), (t + 0.5 * dt, y2), (t + 0.5 * dt, y3), (t + dt, y4)],
        "y_next": y_next,
    }


# ---------------------------------------------------------------------------
# 3. Canonical Models: Convergence, Sharp Spikes, Stiff Systems, Hamiltonians
# ---------------------------------------------------------------------------

def smooth_decay_ode():
    """Smooth ODE y' = -0.8 y + cos(t), y(0) = 1.0 with closed exact solution for order checks."""
    a = 0.8
    denom = a * a + 1.0
    c0 = 1.0 - a / denom

    def exact(t):
        return c0 * math.exp(-a * t) + (a * math.cos(t) + math.sin(t)) / denom

    def f(t, y):
        return -a * y + math.cos(t)

    def jac(t, y):
        return -a

    return {"f": f, "jac": jac, "exact": exact, "y0": 1.0, "t0": 0.0, "t_end": 2.0}


def local_vs_global_convergence(dts=(0.4, 0.2, 0.1, 0.05)):
    """Compute exact 1-step local errors and T=2 global errors for FE, RK2, and RK4."""
    prob = smooth_decay_ode()
    f, exact, y0, t_end = prob["f"], prob["exact"], prob["y0"], prob["t_end"]
    dts_arr = np.asarray(dts, dtype=float)
    out = {"dts": dts_arr}
    for name in ("fe", "rk2", "rk4"):
        loc_errs = []
        glob_errs = []
        for dt in dts_arr:
            r1 = ODEIntegrator(f).integrate(name, y0, 0.0, float(dt), float(dt))
            loc_errs.append(abs(float(r1["y"][-1]) - exact(float(dt))))
            rg = ODEIntegrator(f).integrate(name, y0, 0.0, t_end, float(dt))
            glob_errs.append(abs(float(rg["y"][-1]) - exact(t_end)))
        out[f"{name}_local"] = np.asarray(loc_errs, dtype=float)
        out[f"{name}_global"] = np.asarray(glob_errs, dtype=float)
    return out


def sharp_spike_ode():
    """Smooth curve with two sharp Gaussian spikes for adaptive step-size control demos."""
    def exact(t):
        p1 = 1.05 * math.exp(-24.0 * ((t - 1.35) ** 2))
        p2 = 0.90 * math.exp(-32.0 * ((t - 3.65) ** 2))
        return 0.25 + 0.12 * math.sin(0.9 * t) + p1 + p2

    def dexact(t):
        p1 = 1.05 * (-48.0 * (t - 1.35)) * math.exp(-24.0 * ((t - 1.35) ** 2))
        p2 = 0.90 * (-64.0 * (t - 3.65)) * math.exp(-32.0 * ((t - 3.65) ** 2))
        return 0.12 * 0.9 * math.cos(0.9 * t) + p1 + p2

    def f(t, y):
        return dexact(t) - 0.6 * (y - exact(t))

    return {"f": f, "exact": exact, "y0": exact(0.0), "t0": 0.0, "t_end": 5.0}


def stiff_two_scale_system(lam_fast=50.0, lam_slow=1.0):
    """Coupled 2-mode stiff linear system with eigenvalues -lam_slow and -lam_fast."""
    lf = abs(float(lam_fast))
    ls = abs(float(lam_slow))
    a_diag = -0.5 * (ls + lf)
    a_off = -0.5 * (lf - ls)
    A = np.array([[a_diag, a_off], [a_off, a_diag]], dtype=float)
    y0 = np.array([2.0, 0.0], dtype=float)  # Equal excitation of slow and fast modes

    def f(t, y):
        return A @ y

    def jac(t, y):
        return A

    def exact(t):
        es = math.exp(-ls * t)
        ef = math.exp(-lf * t)
        return np.array([es + ef, -es + ef], dtype=float)

    return {
        "A": A, "f": f, "jac": jac, "exact": exact, "y0": y0,
        "lam_fast": -lf, "lam_slow": -ls, "stiffness_ratio": lf / ls,
    }


def curtiss_hirschfelder_system(lam=40.0):
    """Curtiss-Hirschfelder stiff scalar ODE y' = -lam*(y - cos t) - sin t, y(0) = 2."""
    lv = abs(float(lam))

    def f(t, y):
        return -lv * (y - math.cos(t)) - math.sin(t)

    def jac(t, y):
        return -lv

    def exact(t):
        return math.cos(t) + math.exp(-lv * t)

    return {"f": f, "jac": jac, "exact": exact, "y0": 2.0, "lam": lv}


class HamiltonianIntegrator:
    """Geometric & standard integrators for harmonic and nonlinear pendulum Hamiltonians."""

    @staticmethod
    def harmonic_energy(q, p, omega=1.0):
        return 0.5 * (p * p + (omega * omega) * (q * q))

    @staticmethod
    def pendulum_energy(q, p):
        return 0.5 * p * p + (1.0 - math.cos(q))

    def integrate_harmonic(self, method, q0=1.0, p0=0.0, omega=1.0, t_end=18.0, dt=0.22):
        key = str(method).lower()
        n_steps = max(1, int(round(float(t_end) / float(dt))))
        h = float(t_end) / float(n_steps)
        w2 = float(omega) ** 2
        q, p = float(q0), float(p0)
        ts = [0.0]
        qs, ps = [q], [p]
        Es = [self.harmonic_energy(q, p, omega)]
        det_acc = 1.0
        areas = [1.0]

        for s in range(n_steps):
            if key == "fe":
                q_n = q + h * p
                p_n = p - h * w2 * q
                step_det = 1.0 + (h * h) * w2
            elif key == "be":
                denom = 1.0 + (h * h) * w2
                q_n = (q + h * p) / denom
                p_n = (p - h * w2 * q) / denom
                step_det = 1.0 / denom
            elif key in ("verlet", "stormer_verlet"):
                p_half = p - 0.5 * h * w2 * q
                q_n = q + h * p_half
                p_n = p_half - 0.5 * h * w2 * q_n
                step_det = 1.0
            elif key == "rk4":
                k1q, k1p = p, -w2 * q
                k2q, k2p = p + 0.5 * h * k1p, -w2 * (q + 0.5 * h * k1q)
                k3q, k3p = p + 0.5 * h * k2p, -w2 * (q + 0.5 * h * k2q)
                k4q, k4p = p + h * k3p, -w2 * (q + h * k3q)
                q_n = q + (h / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)
                p_n = p + (h / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
                z = complex(0.0, omega * h)
                step_det = abs(stability_function("rk4", z)) ** 2
            else:
                raise ValueError(f"Unknown harmonic method: {method}")
            q, p = q_n, p_n
            det_acc *= step_det
            ts.append((s + 1) * h)
            qs.append(q)
            ps.append(p)
            Es.append(self.harmonic_energy(q, p, omega))
            areas.append(det_acc)

        return {
            "t": np.asarray(ts, dtype=float),
            "q": np.asarray(qs, dtype=float),
            "p": np.asarray(ps, dtype=float),
            "E": np.asarray(Es, dtype=float),
            "dE": np.asarray(Es, dtype=float) - Es[0],
            "area_ratio": np.asarray(areas, dtype=float),
        }

    def integrate_pendulum(self, method, q0=1.65, p0=0.0, t_end=24.0, dt=0.22):
        key = str(method).lower()
        n_steps = max(1, int(round(float(t_end) / float(dt))))
        h = float(t_end) / float(n_steps)
        q, p = float(q0), float(p0)
        ts = [0.0]
        qs, ps = [q], [p]
        Hs = [self.pendulum_energy(q, p)]
        det_acc = 1.0
        areas = [1.0]

        for s in range(n_steps):
            if key == "fe":
                q_n = q + h * p
                p_n = p - h * math.sin(q)
                step_det = 1.0 + (h * h) * math.cos(q)
            elif key == "be":
                # Newton solve q_n - q - h*p_n = 0, p_n - p + h*sin(q_n) = 0 -> q_n + h^2 sin(q_n) = q + h*p
                rhs_q = q + h * p
                qn = q
                for _ in range(15):
                    g = qn + h * h * math.sin(qn) - rhs_q
                    dg = 1.0 + h * h * math.cos(qn)
                    qn -= g / dg
                    if abs(g) < 1e-13:
                        break
                q_n = qn
                p_n = p - h * math.sin(q_n)
                step_det = 1.0 / (1.0 + (h * h) * math.cos(q_n))
            elif key in ("verlet", "stormer_verlet"):
                p_half = p - 0.5 * h * math.sin(q)
                q_n = q + h * p_half
                p_n = p_half - 0.5 * h * math.sin(q_n)
                step_det = 1.0
            elif key == "rk4":
                k1q, k1p = p, -math.sin(q)
                k2q, k2p = p + 0.5 * h * k1p, -math.sin(q + 0.5 * h * k1q)
                k3q, k3p = p + 0.5 * h * k2p, -math.sin(q + 0.5 * h * k2q)
                k4q, k4p = p + h * k3p, -math.sin(q + h * k3q)
                q_n = q + (h / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)
                p_n = p + (h / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
                step_det = 1.0
            else:
                raise ValueError(f"Unknown pendulum method: {method}")
            q, p = q_n, p_n
            det_acc *= step_det
            ts.append((s + 1) * h)
            qs.append(q)
            ps.append(p)
            Hs.append(self.pendulum_energy(q, p))
            areas.append(det_acc)

        return {
            "t": np.asarray(ts, dtype=float),
            "q": np.asarray(qs, dtype=float),
            "p": np.asarray(ps, dtype=float),
            "H": np.asarray(Hs, dtype=float),
            "dH": np.asarray(Hs, dtype=float) - Hs[0],
            "area_ratio": np.asarray(areas, dtype=float),
        }


def stormer_verlet_harmonic(q0=1.0, p0=0.0, omega=1.0, t_end=18.0, dt=0.22):
    return HamiltonianIntegrator().integrate_harmonic("verlet", q0, p0, omega, t_end, dt)


def stormer_verlet_pendulum(q0=1.65, p0=0.0, t_end=24.0, dt=0.22):
    return HamiltonianIntegrator().integrate_pendulum("verlet", q0, p0, t_end, dt)


# ---------------------------------------------------------------------------
# 4. Operator Splitting (Lie vs Strang), IMEX, MOL Spectra, Von Neumann & Parareal
# ---------------------------------------------------------------------------

def _expm_2x2(M):
    """Exact 2x2 matrix exponential via eigendecomposition / Putzer formula."""
    a, b = float(M[0, 0]), float(M[0, 1])
    c, d = float(M[1, 0]), float(M[1, 1])
    tr = 0.5 * (a + d)
    disc = 0.25 * ((a - d) ** 2) + b * c
    e_tr = math.exp(tr)
    B = np.array([[0.5 * (a - d), b], [c, -0.5 * (a - d)]], dtype=float)
    I2 = np.eye(2, dtype=float)
    if disc > 1e-14:
        mu = math.sqrt(disc)
        return e_tr * (math.cosh(mu) * I2 + (math.sinh(mu) / mu) * B)
    if disc < -1e-14:
        mu = math.sqrt(-disc)
        return e_tr * (math.cos(mu) * I2 + (math.sin(mu) / mu) * B)
    return e_tr * (I2 + B)


def strang_splitting_error_check(dts=(0.4, 0.2, 0.1, 0.05), t_end=1.6):
    """Verify Lie-Trotter O(dt) vs symmetric Strang O(dt^2) on non-commuting A, B."""
    A = np.array([[-0.5, 1.2], [0.0, -0.3]], dtype=float)
    B = np.array([[0.0, -0.4], [1.1, -0.8]], dtype=float)
    y0 = np.array([1.0, 0.4], dtype=float)
    y_exact = _expm_2x2(float(t_end) * (A + B)) @ y0
    dts_arr = np.asarray(dts, dtype=float)
    lie_errs, strang_errs = [], []
    for dt in dts_arr:
        n_steps = max(1, int(round(float(t_end) / float(dt))))
        h = float(t_end) / float(n_steps)
        eA = _expm_2x2(h * A)
        eB = _expm_2x2(h * B)
        eA_half = _expm_2x2(0.5 * h * A)
        y_lie = y0.copy()
        y_str = y0.copy()
        for _ in range(n_steps):
            y_lie = eB @ (eA @ y_lie)
            y_str = eA_half @ (eB @ (eA_half @ y_str))
        lie_errs.append(float(np.linalg.norm(y_lie - y_exact)))
        strang_errs.append(float(np.linalg.norm(y_str - y_exact)))
    return {
        "dts": dts_arr,
        "lie_errs": np.asarray(lie_errs, dtype=float),
        "strang_errs": np.asarray(strang_errs, dtype=float),
        "commutator_norm": float(np.linalg.norm(A @ B - B @ A)),
    }


def _solve_periodic_tridiag(a_val, b_val, c_val, rhs):
    """Exact periodic cyclic tridiagonal solve for constant bands (a, b, c)."""
    n = rhs.size
    M = np.zeros((n, n), dtype=float)
    for i in range(n):
        M[i, i] = b_val
        M[i, (i - 1) % n] += a_val
        M[i, (i + 1) % n] += c_val
    return np.linalg.solve(M, rhs)


def imex_advection_diffusion_1d(n_grid=48, c=0.8, nu=0.015, t_end=0.36, dt=0.012):
    """Solve 1D periodic u_t + c u_x = nu u_xx with IMEX (explicit upwind + implicit BE diffusion) vs explicit."""
    dx = 1.0 / float(n_grid)
    x = np.arange(n_grid, dtype=float) * dx
    u0 = np.exp(-55.0 * (np.sin(math.pi * (x - 0.30)) ** 2))
    n_steps = max(1, int(round(float(t_end) / float(dt))))
    h = float(t_end) / float(n_steps)
    r_diff = nu * h / (dx * dx)
    cfl = c * h / dx

    u_imex = u0.copy()
    u_exp = u0.copy()
    exp_diverged = False
    for _ in range(n_steps):
        adv_im = -c * (u_imex - np.roll(u_imex, 1)) / dx
        rhs = u_imex + h * adv_im
        u_imex = _solve_periodic_tridiag(-r_diff, 1.0 + 2.0 * r_diff, -r_diff, rhs)

        if not exp_diverged:
            adv_ex = -c * (u_exp - np.roll(u_exp, 1)) / dx
            diff_ex = nu * (np.roll(u_exp, -1) - 2.0 * u_exp + np.roll(u_exp, 1)) / (dx * dx)
            u_exp = u_exp + h * (adv_ex + diff_ex)
            if float(np.max(np.abs(u_exp))) > 1e4:
                exp_diverged = True

    return {
        "x": x, "u0": u0, "u_imex": u_imex, "u_exp": u_exp,
        "cfl": cfl, "r_diff": r_diff, "exp_diverged": exp_diverged,
    }


def mol_heat_eigenvalues(n_grid=24, dx=0.1, alpha=0.04):
    """Exact 1D periodic Method-of-Lines central diffusion eigenvalues on the negative real axis."""
    k = np.arange(int(n_grid), dtype=float)
    th = 2.0 * math.pi * k / float(n_grid)
    re = -(4.0 * float(alpha) / (float(dx) ** 2)) * (np.sin(0.5 * th) ** 2)
    im = np.zeros_like(re)
    return re, im


def mol_wave_eigenvalues(n_grid=24, dx=0.1, c=0.22, scheme="central"):
    """Exact 1D periodic Method-of-Lines advection eigenvalues (imaginary axis for central)."""
    k = np.arange(int(n_grid), dtype=float)
    th = 2.0 * math.pi * k / float(n_grid)
    if str(scheme).lower() == "central":
        re = np.zeros_like(th)
        im = -(float(c) / float(dx)) * np.sin(th)
    else:
        re = -(abs(float(c)) / float(dx)) * (1.0 - np.cos(th))
        im = -(float(c) / float(dx)) * np.sin(th)
    return re, im


def von_neumann_factor(scheme, xi, cfl=0.65):
    """Exact complex Von Neumann factor G(xi), |G(xi)|, and relative wave speed c_num / c."""
    key = str(scheme).lower()
    nu = float(cfl)
    xi_arr = np.asarray(xi, dtype=float)
    if key == "upwind":
        G = (1.0 - abs(nu) * (1.0 - np.cos(xi_arr))) - 1j * nu * np.sin(xi_arr)
    elif key == "lax_wendroff":
        G = (1.0 - (nu ** 2) * (1.0 - np.cos(xi_arr))) - 1j * nu * np.sin(xi_arr)
    elif key == "ftcs_adv":
        G = 1.0 - 1j * nu * np.sin(xi_arr)
    else:
        raise ValueError(f"Unknown von_neumann_factor scheme: {scheme}")
    mag = np.abs(G)
    phase = np.angle(G)
    with np.errstate(divide="ignore", invalid="ignore"):
        speed_ratio = np.where(np.abs(nu * xi_arr) < 1e-10, 1.0, -phase / (nu * xi_arr))
    return G, mag, speed_ratio


def advection_1d_step(scheme, u0, cfl=0.65, n_steps=30):
    """Step 1D periodic wave advection for Upwind, Lax-Wendroff, or exact shift."""
    key = str(scheme).lower()
    u = np.asarray(u0, dtype=float).copy()
    nu = float(cfl)
    n = u.size
    if key == "exact":
        shift_cells = nu * float(n_steps)
        k_fft = np.fft.rfftfreq(n, d=1.0 / n)
        phase = np.exp(-2j * math.pi * k_fft * (shift_cells / float(n)))
        return np.fft.irfft(np.fft.rfft(u) * phase, n=n)
    for _ in range(int(n_steps)):
        um = np.roll(u, 1)
        up = np.roll(u, -1)
        if key == "upwind":
            u = u - nu * (u - um)
        elif key == "lax_wendroff":
            u = u - 0.5 * nu * (up - um) + 0.5 * (nu * nu) * (up - 2.0 * u + um)
        elif key == "ftcs_adv":
            u = u - 0.5 * nu * (up - um)
        else:
            raise ValueError(f"Unknown advection_1d_step scheme: {scheme}")
        if float(np.max(np.abs(u))) > 1e5:
            break
    return u


def run_parareal(P=8, k_max=5, t_end=6.0, lam=-0.55, omega=1.35, coarse_sub=1, fine_sub=24):
    """Authentic Lions-Maday-Turinici Parareal convergence on a damped 2D linear oscillator."""
    dT = float(t_end) / float(P)
    A = np.array([[float(lam), -float(omega)], [float(omega), float(lam)]], dtype=float)
    y0 = np.array([1.0, 0.0], dtype=float)

    def f(t, y):
        return A @ y

    def jac(t, y):
        return A

    solver = ODEIntegrator(f, jac=jac)

    def prop_G(t_a, t_b, ya):
        res = solver.integrate("be", ya, t_a, t_b, (t_b - t_a) / float(coarse_sub))
        return res["y"][-1]

    def prop_F(t_a, t_b, ya):
        res = solver.integrate("rk4", ya, t_a, t_b, (t_b - t_a) / float(fine_sub))
        return res["t"], res["y"]

    slice_t = np.linspace(0.0, float(t_end), int(P) + 1)

    # Exact serial fine reference
    fine_nodes = [y0.copy()]
    fine_t_all, fine_y_all = [0.0], [y0.copy()]
    cur = y0.copy()
    for n in range(int(P)):
        ts_seg, ys_seg = prop_F(slice_t[n], slice_t[n + 1], cur)
        fine_t_all.extend(ts_seg[1:].tolist())
        fine_y_all.extend(ys_seg[1:].tolist())
        cur = ys_seg[-1].copy()
        fine_nodes.append(cur.copy())
    fine_nodes = np.asarray(fine_nodes, dtype=float)

    # k = 0: coarse sequential sweep
    U = np.zeros((int(P) + 1, 2), dtype=float)
    G_prev = np.zeros((int(P), 2), dtype=float)
    U[0] = y0.copy()
    for n in range(int(P)):
        G_prev[n] = prop_G(slice_t[n], slice_t[n + 1], U[n])
        U[n + 1] = G_prev[n].copy()

    nodes_by_iter = [U.copy()]
    err_by_iter = [float(np.max(np.linalg.norm(U - fine_nodes, axis=1)))]
    fine_slices_by_iter = []

    for _ in range(int(k_max)):
        F_end = np.zeros((int(P), 2), dtype=float)
        segs = []
        for n in range(int(P)):
            ts_seg, ys_seg = prop_F(slice_t[n], slice_t[n + 1], U[n])
            F_end[n] = ys_seg[-1]
            segs.append((ts_seg, ys_seg))
        fine_slices_by_iter.append(segs)

        U_next = np.zeros_like(U)
        G_next = np.zeros_like(G_prev)
        U_next[0] = y0.copy()
        for n in range(int(P)):
            G_next[n] = prop_G(slice_t[n], slice_t[n + 1], U_next[n])
            U_next[n + 1] = G_next[n] + F_end[n] - G_prev[n]
        U = U_next
        G_prev = G_next
        nodes_by_iter.append(U.copy())
        err_by_iter.append(float(np.max(np.linalg.norm(U - fine_nodes, axis=1))))

    r_cf = float(fine_sub * 4) / float(coarse_sub * 2)
    speedups = [float(P) / (k + float(P) / r_cf) if k > 0 else float(P) for k in range(int(k_max) + 1)]
    return {
        "P": int(P),
        "slice_t": slice_t,
        "fine_t": np.asarray(fine_t_all, dtype=float),
        "fine_y": np.asarray(fine_y_all, dtype=float),
        "fine_nodes": fine_nodes,
        "nodes_by_iter": nodes_by_iter,
        "fine_slices_by_iter": fine_slices_by_iter,
        "err_by_iter": np.asarray(err_by_iter, dtype=float),
        "speedups": np.asarray(speedups, dtype=float),
    }


def work_precision_pareto():
    """Real work-precision benchmark curves across FE, RK2, RK4, BDF2, and Radau2 on smooth_decay_ode."""
    prob = smooth_decay_ode()
    f, jac, exact, y0, t_end = prob["f"], prob["jac"], prob["exact"], prob["y0"], prob["t_end"]
    y_ref = exact(t_end)
    solver = ODEIntegrator(f, jac=jac)
    specs = {
        "fe": [0.25, 0.125, 0.0625, 0.03125],
        "rk2": [0.40, 0.20, 0.10, 0.05],
        "rk4": [0.50, 0.25, 0.125, 0.0625],
        "bdf2": [0.40, 0.20, 0.10, 0.05],
        "radau2": [0.50, 0.25, 0.125, 0.0625],
    }
    out = {}
    for name, dts in specs.items():
        works, errs = [], []
        for dt in dts:
            res = solver.integrate(name, y0, 0.0, t_end, dt)
            err = max(1e-13, abs(float(res["y"][-1]) - y_ref))
            works.append(float(max(1, res["evals"])))
            errs.append(err)
        out[name] = (np.asarray(works, dtype=float), np.asarray(errs, dtype=float))
    return out


# ---------------------------------------------------------------------------
# 5. Shared CVD-Safe Palettes & Framed Manim Drawing Helpers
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


def _stability_hex(mag):
    """Map |R(z)| smoothly: deep cool teal inside <= 1, gold at boundary, coral above 1."""
    v = max(0.0, min(1.0, float(mag) / 2.0))
    return _interp_palette(v, [
        (0.00, (24, 92, 138)),
        (0.45, (64, 186, 214)),
        (0.52, (247, 201, 72)),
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
    txt = scene.make_text(label, color=color)
    return VGroup(swatch, txt).arrange(RIGHT, buff=0.18)


def _math_legend_entry(scene, tex, color, font_size=32):
    from manim import Line, MathTex, RIGHT, VGroup
    swatch = Line([0.0, 0.0, 0.0], [0.48, 0.0, 0.0], color=color, stroke_width=4.6)
    mt = MathTex(tex, font_size=font_size, color=color)
    return VGroup(swatch, mt).arrange(RIGHT, buff=0.18)


def _make_plot_axes(scene, center=(-2.10, -0.02, 0.0), x_len=6.8, y_len=3.8,
                    x_range=(0.0, 5.0, 1.0), y_range=(-1.2, 1.4, 0.5)):
    from manim import Axes, DOWN, Line, VGroup
    ax = Axes(
        x_range=list(x_range), y_range=list(y_range),
        x_length=x_len, y_length=y_len,
        axis_config={
            "color": scene.ink(), "stroke_width": 0.0,
            "include_numbers": False, "include_tip": False, "include_ticks": False,
        },
    )
    ax.move_to(list(center))
    frame = _frame_axes(scene, ax, (x_range[0], x_range[1]), (y_range[0], y_range[1]), stroke_width=2.1)
    ticks = VGroup()
    x_step = float(x_range[2])
    xv = float(x_range[0]) + x_step
    while xv < float(x_range[1]) - 1e-6:
        p = ax.c2p(xv, y_range[0])
        ticks.add(Line(p, p + DOWN * 0.08, color=scene.ink(), stroke_width=1.4))
        xv += x_step
    return ax, frame, VGroup(frame, ticks)


def _make_cube_wireframe(center=(0.0, 0.0, 0.0), side=3.2, color="#B8C7DC", stroke_width=1.3):
    """Exact 1:1:1 wireframe cube box for 3D time-integration scenes."""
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
