"""Authoritative numerical DAE solvers and shared Manim visual helpers.

Every 3D spherical pendulum orbit, singular-perturbation boundary layer,
semi-explicit manifold fold, Kirchhoff circuit waveform, Lagrange multiplier
trace, index noise-growth curve, tangent-bundle projection, unstabilized drift
spiral, Baumgarte pullback, Gear-Gupta-Leimkuhler (GGL) stabilized index-2
solution, BDF-1/BDF-2 coupled Newton step, and 2-stage Radau IIA integration
is computed directly by these double-precision solvers.
"""

import math
import numpy as np


GRAVITY_G0 = 9.81


# ---------------------------------------------------------------------------
# 1. Scene 01, 09, 14: 3D Spherical Pendulum (Exact, Free Fall, Drift, Radau IIA)
# ---------------------------------------------------------------------------

class SphericalPendulumSolver:
    """Double-precision 3D constrained spherical pendulum solvers."""

    def __init__(self, length=1.0, mass=1.0, gravity=GRAVITY_G0):
        self.length = float(length)
        self.mass = float(mass)
        self.gravity = float(gravity)

    def _spherical_to_cartesian(self, theta, phi, dtheta, dphi):
        L = self.length
        st, ct = math.sin(theta), math.cos(theta)
        sp, cp = math.sin(phi), math.cos(phi)
        q = np.array([L * st * cp, L * st * sp, -L * ct], dtype=float)
        v = np.array([
            L * (ct * cp * dtheta - st * sp * dphi),
            L * (ct * sp * dtheta + st * cp * dphi),
            L * st * dtheta,
        ], dtype=float)
        return q, v

    def exact_multiplier(self, q, v):
        L2 = self.length * self.length
        speed2 = float(np.dot(v, v))
        return (self.mass / (2.0 * L2)) * (speed2 - self.gravity * float(q[2]))

    def integrate_exact(self, theta0=1.02, phi0=0.0, dtheta0=0.0, dphi0=1.75, t_end=6.0, dt=0.01):
        """Exact spherical pendulum orbit on ||q|| = L via RK4 in spherical angles."""
        L = self.length
        g0 = self.gravity
        n_steps = max(1, int(round(float(t_end) / float(dt))))
        h = float(t_end) / float(n_steps)

        def rhs(st):
            th, ph, dth, dph = st
            s_th = max(1e-6, abs(math.sin(th)))
            sign_s = 1.0 if math.sin(th) >= 0.0 else -1.0
            cot_th = math.cos(th) / (sign_s * s_th)
            ddth = math.sin(th) * math.cos(th) * dph * dph - (g0 / L) * math.sin(th)
            ddph = -2.0 * cot_th * dth * dph
            return np.array([dth, dph, ddth, ddph], dtype=float)

        state = np.array([float(theta0), float(phi0), float(dtheta0), float(dphi0)], dtype=float)
        ts = np.zeros(n_steps + 1, dtype=float)
        qs = np.zeros((n_steps + 1, 3), dtype=float)
        vs = np.zeros((n_steps + 1, 3), dtype=float)
        lams = np.zeros(n_steps + 1, dtype=float)
        g_err = np.zeros(n_steps + 1, dtype=float)
        gd_err = np.zeros(n_steps + 1, dtype=float)

        for n in range(n_steps + 1):
            q, v = self._spherical_to_cartesian(*state)
            ts[n] = n * h
            qs[n] = q
            vs[n] = v
            lams[n] = self.exact_multiplier(q, v)
            g_err[n] = abs(float(np.dot(q, q)) - L * L)
            gd_err[n] = abs(2.0 * float(np.dot(q, v)))
            if n < n_steps:
                k1 = rhs(state)
                k2 = rhs(state + 0.5 * h * k1)
                k3 = rhs(state + 0.5 * h * k2)
                k4 = rhs(state + h * k3)
                state = state + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        return {
            "t": ts, "q": qs, "v": vs, "lam": lams,
            "g_err": g_err, "gd_err": gd_err,
        }

    def integrate_free_fall(self, q0, v0, t_end=0.70, dt=0.01):
        """Unconstrained ODE free fall under gravity from identical initial state."""
        q0_arr = np.asarray(q0, dtype=float)
        v0_arr = np.asarray(v0, dtype=float)
        n_steps = max(1, int(round(float(t_end) / float(dt))))
        h = float(t_end) / float(n_steps)
        ts = np.arange(n_steps + 1, dtype=float) * h
        qs = np.zeros((n_steps + 1, 3), dtype=float)
        g_vec = np.array([0.0, 0.0, -self.gravity], dtype=float)
        for n, t in enumerate(ts):
            qs[n] = q0_arr + v0_arr * t + 0.5 * g_vec * (t * t)
        g_err = np.abs(np.sum(qs * qs, axis=1) - self.length * self.length)
        return {"t": ts, "q": qs, "g_err": g_err}

    def integrate_explicit_drift(self, q0, v0, t_end=6.0, dt=0.045, method="euler"):
        """Unstabilized index-1 Cartesian 3D spherical pendulum drifting off ||q|| = L."""
        L2 = self.length * self.length
        g_vec = np.array([0.0, 0.0, -self.gravity], dtype=float)
        n_steps = max(1, int(round(float(t_end) / float(dt))))
        h = float(t_end) / float(n_steps)
        key = str(method).lower()

        def rhs(q, v):
            r2 = max(0.05, float(np.dot(q, q)))
            lam = (self.mass / (2.0 * r2)) * (float(np.dot(v, v)) + float(np.dot(q, g_vec)))
            acc = g_vec - (2.0 * lam / self.mass) * q
            return v, acc

        q = np.asarray(q0, dtype=float).copy()
        v = np.asarray(v0, dtype=float).copy()
        ts = [0.0]
        qs = [q.copy()]
        vs = [v.copy()]
        g_err = [max(1e-15, abs(float(np.dot(q, q)) - L2))]
        gd_err = [max(1e-15, abs(2.0 * float(np.dot(q, v))))]

        for n in range(1, n_steps + 1):
            if float(np.linalg.norm(q)) > 4.5 * self.length:
                break
            if key == "euler":
                dq, dv = rhs(q, v)
                q = q + h * dq
                v = v + h * dv
            elif key == "heun":
                dq1, dv1 = rhs(q, v)
                dq2, dv2 = rhs(q + h * dq1, v + h * dv1)
                q = q + 0.5 * h * (dq1 + dq2)
                v = v + 0.5 * h * (dv1 + dv2)
            else:
                raise ValueError(f"Unknown explicit 3D method: {method}")
            ts.append(n * h)
            qs.append(q.copy())
            vs.append(v.copy())
            g_err.append(max(1e-15, abs(float(np.dot(q, q)) - L2)))
            gd_err.append(max(1e-15, abs(2.0 * float(np.dot(q, v)))))

        return {
            "t": np.asarray(ts, dtype=float),
            "q": np.asarray(qs, dtype=float),
            "v": np.asarray(vs, dtype=float),
            "g_err": np.asarray(g_err, dtype=float),
            "gd_err": np.asarray(gd_err, dtype=float),
        }

    def integrate_radau_iia_ggl(self, q0, v0, t_end=6.0, dt=0.045, tol=1e-12, max_iter=16):
        """Stiffly accurate 2-stage Radau IIA on GGL index-2 3D spherical pendulum.

        State per stage i in {1, 2}: (Q_i(3), V_i(3), lam_i, mu_i) -> 16 coupled unknowns.
        Stiff accuracy (c_2 = 1, b^T = e_2^T A) sets q_{n+1} = Q_2, v_{n+1} = V_2 directly
        on both ||q||^2 = L^2 and q . v = 0.
        """
        L2 = self.length * self.length
        m = self.mass
        g_vec = np.array([0.0, 0.0, -self.gravity], dtype=float)
        n_steps = max(1, int(round(float(t_end) / float(dt))))
        h = float(t_end) / float(n_steps)
        a11, a12 = 5.0 / 12.0, -1.0 / 12.0
        a21, a22 = 3.0 / 4.0, 1.0 / 4.0

        q = np.asarray(q0, dtype=float).copy()
        v = np.asarray(v0, dtype=float).copy()
        lam = self.exact_multiplier(q, v)

        ts = np.zeros(n_steps + 1, dtype=float)
        qs = np.zeros((n_steps + 1, 3), dtype=float)
        vs = np.zeros((n_steps + 1, 3), dtype=float)
        lams = np.zeros(n_steps + 1, dtype=float)
        mus = np.zeros(n_steps + 1, dtype=float)
        g_err = np.zeros(n_steps + 1, dtype=float)
        gd_err = np.zeros(n_steps + 1, dtype=float)

        qs[0] = q
        vs[0] = v
        lams[0] = lam
        g_err[0] = max(1e-15, abs(float(np.dot(q, q)) - L2))
        gd_err[0] = max(1e-15, abs(2.0 * float(np.dot(q, v))))

        def stage_rhs(Q, V, lm, mu):
            dq = V - 2.0 * mu * Q
            dv = g_vec - (2.0 * lm / m) * Q
            return dq, dv

        def residual(u_vec, q_n, v_n):
            Q1, V1, lm1, mu1 = u_vec[0:3], u_vec[3:6], u_vec[6], u_vec[7]
            Q2, V2, lm2, mu2 = u_vec[8:11], u_vec[11:14], u_vec[14], u_vec[15]
            dq1, dv1 = stage_rhs(Q1, V1, lm1, mu1)
            dq2, dv2 = stage_rhs(Q2, V2, lm2, mu2)
            R = np.empty(16, dtype=float)
            R[0:3] = Q1 - q_n - h * (a11 * dq1 + a12 * dq2)
            R[3:6] = V1 - v_n - h * (a11 * dv1 + a12 * dv2)
            R[6] = float(np.dot(Q1, Q1)) - L2
            R[7] = 2.0 * float(np.dot(Q1, V1))
            R[8:11] = Q2 - q_n - h * (a21 * dq1 + a22 * dq2)
            R[11:14] = V2 - v_n - h * (a21 * dv1 + a22 * dv2)
            R[14] = float(np.dot(Q2, Q2)) - L2
            R[15] = 2.0 * float(np.dot(Q2, V2))
            return R

        def analytic_jac(u_vec):
            Q1, V1, lm1, mu1 = u_vec[0:3], u_vec[3:6], u_vec[6], u_vec[7]
            Q2, V2, lm2, mu2 = u_vec[8:11], u_vec[11:14], u_vec[14], u_vec[15]
            I3 = np.eye(3, dtype=float)
            J = np.zeros((16, 16), dtype=float)

            # Stage 1 differential rows (0:3 -> Q1, 3:6 -> V1)
            J[0:3, 0:3] = (1.0 + 2.0 * h * a11 * mu1) * I3
            J[0:3, 3:6] = -h * a11 * I3
            J[0:3, 7] = 2.0 * h * a11 * Q1
            J[0:3, 8:11] = (2.0 * h * a12 * mu2) * I3
            J[0:3, 11:14] = -h * a12 * I3
            J[0:3, 15] = 2.0 * h * a12 * Q2

            J[3:6, 0:3] = (2.0 * h * a11 * lm1 / m) * I3
            J[3:6, 3:6] = I3
            J[3:6, 6] = (2.0 * h * a11 / m) * Q1
            J[3:6, 8:11] = (2.0 * h * a12 * lm2 / m) * I3
            J[3:6, 14] = (2.0 * h * a12 / m) * Q2

            # Stage 1 algebraic rows
            J[6, 0:3] = 2.0 * Q1
            J[7, 0:3] = 2.0 * V1
            J[7, 3:6] = 2.0 * Q1

            # Stage 2 differential rows (8:11 -> Q2, 11:14 -> V2)
            J[8:11, 0:3] = (2.0 * h * a21 * mu1) * I3
            J[8:11, 3:6] = -h * a21 * I3
            J[8:11, 7] = 2.0 * h * a21 * Q1
            J[8:11, 8:11] = (1.0 + 2.0 * h * a22 * mu2) * I3
            J[8:11, 11:14] = -h * a22 * I3
            J[8:11, 15] = 2.0 * h * a22 * Q2

            J[11:14, 0:3] = (2.0 * h * a21 * lm1 / m) * I3
            J[11:14, 6] = (2.0 * h * a21 / m) * Q1
            J[11:14, 8:11] = (2.0 * h * a22 * lm2 / m) * I3
            J[11:14, 11:14] = I3
            J[11:14, 14] = (2.0 * h * a22 / m) * Q2

            # Stage 2 algebraic rows
            J[14, 8:11] = 2.0 * Q2
            J[15, 8:11] = 2.0 * V2
            J[15, 11:14] = 2.0 * Q2
            return J

        for n in range(1, n_steps + 1):
            a0 = g_vec - (2.0 * lam / m) * q
            q_p1 = q + (h / 3.0) * v
            v_p1 = v + (h / 3.0) * a0
            q_p2 = q + h * v
            v_p2 = v + h * a0
            u_vec = np.concatenate([q_p1, v_p1, [lam, 0.0], q_p2, v_p2, [lam, 0.0]])
            for _ in range(int(max_iter)):
                R = residual(u_vec, q, v)
                if float(np.max(np.abs(R))) < tol:
                    break
                J = analytic_jac(u_vec)
                delta = np.linalg.solve(J, -R)
                max_pos = float(np.max(np.abs(delta[[0, 1, 2, 8, 9, 10]])))
                damp = 0.8 / max_pos if max_pos > 0.8 else 1.0
                u_vec = u_vec + damp * delta
                if float(np.max(np.abs(damp * delta))) < tol:
                    break

            q = u_vec[8:11].copy()
            v = u_vec[11:14].copy()
            lam = float(u_vec[14])
            mu = float(u_vec[15])
            ts[n] = n * h
            qs[n] = q
            vs[n] = v
            lams[n] = lam
            mus[n] = mu
            g_err[n] = max(1e-15, abs(float(np.dot(q, q)) - L2))
            gd_err[n] = max(1e-15, abs(2.0 * float(np.dot(q, v))))

        return {
            "t": ts, "q": qs, "v": vs, "lam": lams, "mu": mus,
            "g_err": g_err, "gd_err": gd_err,
        }


# ---------------------------------------------------------------------------
# 2. Scene 02: Singular Perturbation Limit eps -> 0 (ODE -> Index-1 DAE)
# ---------------------------------------------------------------------------

def simulate_singular_perturbation(eps=0.1, x0=1.2, z0=-0.35, t_end=3.2, dt=0.008):
    """Implicit Backward Euler solve of x' = -0.55 x + 0.45 z, eps * z' = x^2 - 0.55 - z."""
    eps_v = float(eps)
    n_steps = max(1, int(round(float(t_end) / float(dt))))
    h = float(t_end) / float(n_steps)
    ts = np.zeros(n_steps + 1, dtype=float)
    xs = np.zeros(n_steps + 1, dtype=float)
    zs = np.zeros(n_steps + 1, dtype=float)
    x = float(x0)
    z = (x * x - 0.55) if eps_v == 0.0 else float(z0)
    xs[0], zs[0] = x, z

    for n in range(n_steps):
        xn, zn = x, z
        for _ in range(10):
            f1 = (1.0 + 0.55 * h) * xn - 0.45 * h * zn - x
            f2 = -h * xn * xn + (eps_v + h) * zn - eps_v * z + 0.55 * h
            j11 = 1.0 + 0.55 * h
            j12 = -0.45 * h
            j21 = -2.0 * h * xn
            j22 = eps_v + h
            det = j11 * j22 - j12 * j21
            if abs(det) < 1e-15:
                break
            dx = (f1 * j22 - f2 * j12) / det
            dz = (j11 * f2 - j21 * f1) / det
            xn -= dx
            zn -= dz
            if math.hypot(dx, dz) < 1e-13:
                break
        x, z = xn, zn
        ts[n + 1] = (n + 1) * h
        xs[n + 1] = x
        zs[n + 1] = z

    g_res = np.abs(xs * xs - 0.55 - zs)
    return {
        "t": ts, "x": xs, "z": zs, "g_res": g_res,
        "eps": eps_v, "det_M": eps_v,
    }


# ---------------------------------------------------------------------------
# 3. Scene 03: Semi-Explicit Manifold g(x, z) = 0 & Fold Singularity Check
# ---------------------------------------------------------------------------

def semi_explicit_manifold(mode="monotone", n_pts=160):
    """Parametric manifold curve g(x, z) = 0 and algebraic Jacobian g_z = dg/dz."""
    key = str(mode).lower()
    zs = np.linspace(-1.55, 1.55, int(n_pts))
    if key == "monotone":
        xs = zs + 0.25 * np.sin(2.0 * zs)
        gz = 1.0 + 0.50 * np.cos(2.0 * zs)
        folds = []
    elif key == "steep":
        xs = zs + 0.45 * np.sin(2.0 * zs)
        gz = 1.0 + 0.90 * np.cos(2.0 * zs)
        folds = []
    elif key == "fold":
        xs = zs ** 3 - 1.05 * zs
        gz = 3.0 * zs ** 2 - 1.05
        zf = math.sqrt(1.05 / 3.0)
        xf = zf ** 3 - 1.05 * zf
        folds = [(-xf, -zf), (xf, zf)]
    else:
        raise ValueError(f"Unknown semi_explicit_manifold mode: {mode}")
    return {"x": xs, "z": zs, "gz": gz, "folds": folds}


def solve_semi_explicit_z(x, mode="monotone"):
    """Solve g(x, z) = 0 for algebraic state z at given differential state x."""
    key = str(mode).lower()
    xv = float(x)
    if key == "monotone":
        g_fn = lambda zv: zv + 0.25 * math.sin(2.0 * zv) - xv
        gz_fn = lambda zv: 1.0 + 0.50 * math.cos(2.0 * zv)
        z = 0.75 * xv
    elif key == "steep":
        g_fn = lambda zv: zv + 0.45 * math.sin(2.0 * zv) - xv
        gz_fn = lambda zv: 1.0 + 0.90 * math.cos(2.0 * zv)
        z = 0.70 * xv
    elif key == "fold":
        g_fn = lambda zv: zv ** 3 - 1.05 * zv - xv
        gz_fn = lambda zv: 3.0 * zv ** 2 - 1.05
        z = 1.25 if xv >= -0.35 else -1.25
    else:
        raise ValueError(f"Unknown mode: {mode}")

    for _ in range(25):
        r = g_fn(z)
        dg = gz_fn(z)
        if abs(dg) < 1e-8:
            break
        step = max(-0.5, min(0.5, r / dg))
        z -= step
        if abs(r) < 1e-13:
            break
    return float(z), float(gz_fn(z)), abs(float(g_fn(z)))


# ---------------------------------------------------------------------------
# 4. Scene 04: Kirchhoff RC / RLC Circuit Index-1 DAE
# ---------------------------------------------------------------------------

def simulate_circuit_dae(topology="RC", wave="square", cap_c=0.8, r1=1.0, r2=0.8,
                         r3=1.2, ind_l=0.55, t_end=6.6, dt=0.015):
    """Implicit descriptor solve for RC or RLC Kirchhoff nodal index-1 DAE."""
    topo = str(topology).upper()
    G1, G2, G3 = 1.0 / float(r1), 1.0 / float(r2), 1.0 / float(r3)
    C, L = float(cap_c), float(ind_l)
    n_steps = max(1, int(round(float(t_end) / float(dt))))
    h = float(t_end) / float(n_steps)

    def vin_of(t):
        if wave == "step":
            return 1.0 if t >= 0.6 else 0.0
        if wave == "square":
            t_eff = min(t, float(t_end) - 0.5 * h)
            return 1.0 if (int(math.floor((t_eff + 1e-12) / 2.2)) % 2 == 0) else -0.4
        return 0.85 * math.sin(1.9 * t) + 0.15

    ts = np.zeros(n_steps + 1, dtype=float)
    vins = np.zeros(n_steps + 1, dtype=float)
    v1s = np.zeros(n_steps + 1, dtype=float)
    vcs = np.zeros(n_steps + 1, dtype=float)
    ils = np.zeros(n_steps + 1, dtype=float)
    kcl_res = np.zeros(n_steps + 1, dtype=float)

    vc, il = 0.0, 0.0
    for n in range(n_steps + 1):
        t = n * h
        vin = vin_of(t)
        ts[n] = t
        vins[n] = vin
        if n == 0:
            v1 = (G1 * vin + G2 * vc) / (G1 + G2 + G3) if topo == "RC" else (G1 * vin - il) / (G1 + G3)
            v1s[0], vcs[0], ils[0] = v1, vc, il
            kcl_res[0] = (
                abs((v1 - vin) * G1 + (v1 - vc) * G2 + v1 * G3)
                if topo == "RC" else abs((v1 - vin) * G1 + v1 * G3 + il)
            )
            continue

        if topo == "RC":
            A = np.array([[C / h + G2, -G2], [-G2, G1 + G2 + G3]], dtype=float)
            b = np.array([(C / h) * vc, G1 * vin], dtype=float)
            sol = np.linalg.solve(A, b)
            vc, v1 = float(sol[0]), float(sol[1])
            kcl = abs((v1 - vin) * G1 + (v1 - vc) * G2 + v1 * G3)
        elif topo == "RLC":
            A = np.array([
                [C / h, -1.0, 0.0],
                [1.0, L / h + float(r2), -1.0],
                [0.0, 1.0, G1 + G3],
            ], dtype=float)
            b = np.array([(C / h) * vc, (L / h) * il, G1 * vin], dtype=float)
            sol = np.linalg.solve(A, b)
            vc, il, v1 = float(sol[0]), float(sol[1]), float(sol[2])
            kcl = abs((v1 - vin) * G1 + v1 * G3 + il)
        else:
            raise ValueError(f"Unknown circuit topology: {topology}")

        vcs[n], v1s[n], ils[n], kcl_res[n] = vc, v1, il, kcl

    return {
        "t": ts, "v_in": vins, "v1": v1s, "v_c": vcs, "i_l": ils,
        "kcl_res": kcl_res, "max_kcl": float(np.max(kcl_res)),
        "gz_val": (G1 + G2 + G3) if topo == "RC" else (G1 + G3),
    }


# ---------------------------------------------------------------------------
# 5. Scene 05, 08, 10, 11, 12: Planar Cartesian Pendulum Solvers
# ---------------------------------------------------------------------------

def simulate_planar_pendulum_exact(theta0_deg=115.0, L=1.0, m=1.0, g0=GRAVITY_G0,
                                   t_end=5.0, dt=0.01):
    """Exact planar pendulum coordinates, velocities, multiplier lambda(t), and invariants."""
    th = math.radians(float(theta0_deg))
    om = 0.0
    n_steps = max(1, int(round(float(t_end) / float(dt))))
    h = float(t_end) / float(n_steps)

    ts = np.zeros(n_steps + 1, dtype=float)
    xs = np.zeros(n_steps + 1, dtype=float)
    ys = np.zeros(n_steps + 1, dtype=float)
    us = np.zeros(n_steps + 1, dtype=float)
    vs = np.zeros(n_steps + 1, dtype=float)
    lams = np.zeros(n_steps + 1, dtype=float)
    g_res = np.zeros(n_steps + 1, dtype=float)
    gd_res = np.zeros(n_steps + 1, dtype=float)
    gdd_res = np.zeros(n_steps + 1, dtype=float)

    for n in range(n_steps + 1):
        x = L * math.sin(th)
        y = -L * math.cos(th)
        u = L * om * math.cos(th)
        v = L * om * math.sin(th)
        lam = (m / (2.0 * L * L)) * (u * u + v * v - g0 * y)
        ts[n], xs[n], ys[n], us[n], vs[n], lams[n] = n * h, x, y, u, v, lam
        g_res[n] = abs(x * x + y * y - L * L)
        gd_res[n] = abs(2.0 * (x * u + y * v))
        gdd_res[n] = abs(2.0 * (u * u + v * v - g0 * y - (2.0 * lam / m) * L * L))
        if n < n_steps:
            k1t, k1w = om, -(g0 / L) * math.sin(th)
            k2t, k2w = om + 0.5 * h * k1w, -(g0 / L) * math.sin(th + 0.5 * h * k1t)
            k3t, k3w = om + 0.5 * h * k2w, -(g0 / L) * math.sin(th + 0.5 * h * k2t)
            k4t, k4w = om + h * k3w, -(g0 / L) * math.sin(th + h * k3t)
            th += (h / 6.0) * (k1t + 2.0 * k2t + 2.0 * k3t + k4t)
            om += (h / 6.0) * (k1w + 2.0 * k2w + 2.0 * k3w + k4w)

    return {
        "t": ts, "x": xs, "y": ys, "u": us, "v": vs, "lam": lams,
        "tension": 2.0 * lams * L,
        "g_res": g_res, "gd_res": gd_res, "gdd_res": gdd_res,
    }


def index_noise_amplification(amp=0.025, omega=10.0, t_end=3.0, n_pts=240):
    """Exact perturbation growth z_k = q^{(k-1)} + delta^{(k-1)} for index 1, 2, 3."""
    ts = np.linspace(0.0, float(t_end), int(n_pts))
    a = float(amp)
    w = float(omega)
    base1 = np.sin(1.4 * ts)
    base2 = 1.4 * np.cos(1.4 * ts)
    base3 = -1.96 * np.sin(1.4 * ts)
    z1 = base1 + a * np.sin(w * ts)
    z2 = base2 + a * w * np.cos(w * ts)
    z3 = base3 - a * (w * w) * np.sin(w * ts)
    ws = np.linspace(1.0, 24.0, 48)
    return {
        "t": ts,
        "base1": base1, "base2": base2, "base3": base3,
        "z1": z1, "z2": z2, "z3": z3,
        "omega_grid": ws,
        "gain1": np.ones_like(ws),
        "gain2": ws.copy(),
        "gain3": ws * ws,
    }


def project_consistent_ic(x0=0.88, y0=-0.94, u0=1.45, v0=-0.38, L=1.0, m=1.0, g0=GRAVITY_G0):
    """Project raw initial state (q0, v0) onto consistent tangent bundle T M."""
    q0 = np.array([float(x0), float(y0)], dtype=float)
    v0_vec = np.array([float(u0), float(v0)], dtype=float)
    r = max(1e-9, float(np.linalg.norm(q0)))
    q_star = (float(L) / r) * q0
    rad_comp = float(np.dot(v0_vec, q_star)) / (float(L) * float(L))
    v_star = v0_vec - rad_comp * q_star
    lam_star = (float(m) / (2.0 * float(L) * float(L))) * (float(np.dot(v_star, v_star)) - float(g0) * float(q_star[1]))
    return {
        "q0": q0, "v0": v0_vec,
        "q_star": q_star, "v_star": v_star, "lam_star": float(lam_star),
        "raw_g": abs(float(np.dot(q0, q0)) - float(L) ** 2),
        "raw_gd": abs(2.0 * float(np.dot(q0, v0_vec))),
        "proj_g": abs(float(np.dot(q_star, q_star)) - float(L) ** 2),
        "proj_gd": abs(2.0 * float(np.dot(q_star, v_star))),
    }


def integrate_planar_pendulum_baumgarte(alpha=0.0, beta=0.0, dr0=0.0, theta0_rad=1.10,
                                        L=1.0, g0=GRAVITY_G0, t_end=10.0, dt=0.035,
                                        method="heun"):
    """Planar index-1 reduced pendulum with optional Baumgarte feedback (alpha, beta)."""
    a_v, b_v = float(alpha), float(beta)
    r0 = float(L) + float(dr0)
    s = np.array([r0 * math.sin(theta0_rad), -r0 * math.cos(theta0_rad), 0.0, 0.0], dtype=float)
    n_steps = max(1, int(round(float(t_end) / float(dt))))
    h = float(t_end) / float(n_steps)
    key = str(method).lower()

    def rhs(st):
        x, y, u, v = st
        r2 = max(0.05, x * x + y * y)
        g_pos = r2 - L * L
        g_vel = 2.0 * (x * u + y * v)
        lam = (u * u + v * v - g0 * y + a_v * g_vel + 0.5 * (b_v * b_v) * g_pos) / (2.0 * r2)
        return np.array([u, v, -2.0 * lam * x, -g0 - 2.0 * lam * y], dtype=float)

    ts, xs, ys, g_err, gd_err = [], [], [], [], []
    for n in range(n_steps + 1):
        ts.append(n * h)
        xs.append(float(s[0]))
        ys.append(float(s[1]))
        g_err.append(max(1e-15, abs(s[0] * s[0] + s[1] * s[1] - L * L)))
        gd_err.append(max(1e-15, abs(2.0 * (s[0] * s[2] + s[1] * s[3]))))
        if math.hypot(s[0], s[1]) > 4.8 * L:
            break
        if n < n_steps:
            if key == "euler":
                s = s + h * rhs(s)
            elif key == "heun":
                k1 = rhs(s)
                k2 = rhs(s + h * k1)
                s = s + 0.5 * h * (k1 + k2)
            elif key == "rk4":
                k1 = rhs(s)
                k2 = rhs(s + 0.5 * h * k1)
                k3 = rhs(s + 0.5 * h * k2)
                k4 = rhs(s + h * k3)
                s = s + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            else:
                raise ValueError(f"Unknown planar method: {method}")

    return {
        "t": np.asarray(ts, dtype=float),
        "x": np.asarray(xs, dtype=float),
        "y": np.asarray(ys, dtype=float),
        "g_err": np.asarray(g_err, dtype=float),
        "gd_err": np.asarray(gd_err, dtype=float),
    }


def integrate_planar_pendulum_ggl(theta0_deg=95.0, L=1.0, g0=GRAVITY_G0, t_end=6.0,
                                  dt=0.045, tol=1e-13, max_iter=16):
    """Gear-Gupta-Leimkuhler (GGL) stabilized index-2 implicit midpoint solver."""
    th0 = math.radians(float(theta0_deg))
    x = float(L) * math.sin(th0)
    y = -float(L) * math.cos(th0)
    u, v = 0.0, 0.0
    lam = (-float(g0) * y) / (2.0 * float(L) * float(L))
    mu = 0.0

    n_steps = max(1, int(round(float(t_end) / float(dt))))
    h = float(t_end) / float(n_steps)
    ts = np.zeros(n_steps + 1, dtype=float)
    xs = np.zeros(n_steps + 1, dtype=float)
    ys = np.zeros(n_steps + 1, dtype=float)
    g_err = np.zeros(n_steps + 1, dtype=float)
    gd_err = np.zeros(n_steps + 1, dtype=float)
    lams = np.zeros(n_steps + 1, dtype=float)
    mus = np.zeros(n_steps + 1, dtype=float)

    xs[0], ys[0], lams[0], mus[0] = x, y, lam, mu
    g_err[0], gd_err[0] = 1e-15, 1e-15

    for n in range(1, n_steps + 1):
        xn = x + h * u
        yn = y + h * v
        un = u - h * 2.0 * lam * x
        vn = v - h * (g0 + 2.0 * lam * y)
        ln, mn = lam, 0.0

        for _ in range(int(max_iter)):
            xm, ym = 0.5 * (x + xn), 0.5 * (y + yn)
            um, vm = 0.5 * (u + un), 0.5 * (v + vn)
            R = np.array([
                xn - x - h * (um - 2.0 * mn * xm),
                yn - y - h * (vm - 2.0 * mn * ym),
                un - u - h * (-2.0 * ln * xm),
                vn - v - h * (-g0 - 2.0 * ln * ym),
                xn * xn + yn * yn - L * L,
                2.0 * (xn * un + yn * vn),
            ], dtype=float)
            if float(np.max(np.abs(R))) < tol:
                break
            J = np.array([
                [1.0 + h * mn, 0.0, -0.5 * h, 0.0, 0.0, 2.0 * h * xm],
                [0.0, 1.0 + h * mn, 0.0, -0.5 * h, 0.0, 2.0 * h * ym],
                [h * ln, 0.0, 1.0, 0.0, 2.0 * h * xm, 0.0],
                [0.0, h * ln, 0.0, 1.0, 2.0 * h * ym, 0.0],
                [2.0 * xn, 2.0 * yn, 0.0, 0.0, 0.0, 0.0],
                [2.0 * un, 2.0 * vn, 2.0 * xn, 2.0 * yn, 0.0, 0.0],
            ], dtype=float)
            delta = np.linalg.solve(J, R)
            max_d = float(np.max(np.abs(delta[:4])))
            damp = 1.2 / max_d if max_d > 1.2 else 1.0
            xn -= damp * delta[0]
            yn -= damp * delta[1]
            un -= damp * delta[2]
            vn -= damp * delta[3]
            ln -= damp * delta[4]
            mn -= damp * delta[5]

        x, y, u, v, lam, mu = xn, yn, un, vn, ln, mn
        ts[n] = n * h
        xs[n], ys[n], lams[n], mus[n] = x, y, lam, mu
        g_err[n] = max(1e-15, abs(x * x + y * y - L * L))
        gd_err[n] = max(1e-15, abs(2.0 * (x * u + y * v)))

    return {
        "t": ts, "x": xs, "y": ys, "lam": lams, "mu": mus,
        "g_err": g_err, "gd_err": gd_err,
    }


# ---------------------------------------------------------------------------
# 6. Scene 13: Implicit BDF-1 & BDF-2 Coupled Newton Solver for Index-1 DAEs
# ---------------------------------------------------------------------------

def solve_bdf_index1_dae(order=2, h=0.16, t_end=5.0, x0=0.6, tol=1e-12):
    """Coupled BDF-1/BDF-2 Newton solve for x' = -0.8x - 1.6z + 1.4 sin(2t), 0 = z^3 + z - x - 0.5 cos(t)."""
    ord_i = int(order)
    if ord_i not in (1, 2):
        raise ValueError(f"BDF order must be 1 or 2, got {order}")
    n_steps = max(1, int(round(float(t_end) / float(h))))
    dt = float(t_end) / float(n_steps)

    def f_dae(t, x, z):
        return -0.8 * x - 1.6 * z + 1.4 * math.sin(2.0 * t)

    def g_dae(t, x, z):
        return z * z * z + z - x - 0.5 * math.cos(t)

    # Consistent initial z0 via scalar Newton on g(0, x0, z0) = 0
    z0 = 0.0
    for _ in range(20):
        r = g_dae(0.0, float(x0), z0)
        z0 -= r / (3.0 * z0 * z0 + 1.0)
        if abs(r) < 1e-14:
            break

    ts = np.zeros(n_steps + 1, dtype=float)
    xs = np.zeros(n_steps + 1, dtype=float)
    zs = np.zeros(n_steps + 1, dtype=float)
    g_res = np.zeros(n_steps + 1, dtype=float)
    xs[0], zs[0], g_res[0] = float(x0), z0, max(1e-15, abs(g_dae(0.0, float(x0), z0)))
    total_iters = 0

    for n in range(1, n_steps + 1):
        t = n * dt
        use_bdf2 = (ord_i == 2 and n >= 2)
        alpha0 = 1.5 if use_bdf2 else 1.0
        rhs_hist = (2.0 * xs[n - 1] - 0.5 * xs[n - 2]) if use_bdf2 else xs[n - 1]
        xn, zn = float(xs[n - 1]), float(zs[n - 1])
        iters = 0
        for _ in range(20):
            iters += 1
            r1 = alpha0 * xn - rhs_hist - dt * f_dae(t, xn, zn)
            r2 = g_dae(t, xn, zn)
            if max(abs(r1), abs(r2)) < float(tol):
                break
            j11 = alpha0 + 0.8 * dt
            j12 = 1.6 * dt
            j21 = -1.0
            j22 = 3.0 * zn * zn + 1.0
            det = j11 * j22 - j12 * j21
            xn -= (r1 * j22 - r2 * j12) / det
            zn -= (j11 * r2 - j21 * r1) / det
        total_iters += iters
        ts[n], xs[n], zs[n] = t, xn, zn
        g_res[n] = max(1e-15, abs(g_dae(t, xn, zn)))

    return {
        "t": ts, "x": xs, "z": zs, "g_res": g_res,
        "avg_iters": float(total_iters) / float(n_steps),
    }


# ---------------------------------------------------------------------------
# 7. Scene 14 Companion: Stiff Nonlinear Index-1 DAE (Radau IIA vs Midpoint vs RK4)
# ---------------------------------------------------------------------------

def solve_stiff_dae_radau_comparison(h=0.16, kappa=16.0, t_end=4.2):
    """Compare Radau IIA (stiffly accurate), Implicit Midpoint, and Explicit RK4 on a stiff DAE."""
    kv = float(kappa)
    n_steps = max(1, int(round(float(t_end) / float(h))))
    dt = float(t_end) / float(n_steps)

    def f_sys(t, x, z):
        return -kv * (x - math.cos(1.5 * t)) + 0.5 * z

    def g_sys(x, z):
        return z + 0.6 * (z ** 3) - math.sin(1.4 * x)

    def gx_sys(x):
        return -1.4 * math.cos(1.4 * x)

    def gz_sys(z):
        return 1.0 + 1.8 * z * z

    def solve_z_exact(x):
        z = 0.7 * math.sin(1.4 * x)
        for _ in range(20):
            r = g_sys(x, z)
            z -= r / gz_sys(z)
            if abs(r) < 1e-14:
                break
        return z

    x0 = 1.0
    z0 = solve_z_exact(x0)

    # 2-stage Radau IIA
    a11, a12 = 5.0 / 12.0, -1.0 / 12.0
    a21, a22 = 3.0 / 4.0, 1.0 / 4.0
    rx, rz = [x0], [z0]
    rg = [1e-15]
    rt = [0.0]
    x, z = x0, z0
    for n in range(n_steps):
        t1, t2 = (n + 1.0 / 3.0) * dt, (n + 1.0) * dt
        X1, Z1, X2, Z2 = x, z, x, z
        for _ in range(16):
            f1, f2 = f_sys(t1, X1, Z1), f_sys(t2, X2, Z2)
            R = np.array([
                X1 - x - dt * (a11 * f1 + a12 * f2),
                g_sys(X1, Z1),
                X2 - x - dt * (a21 * f1 + a22 * f2),
                g_sys(X2, Z2),
            ], dtype=float)
            if float(np.max(np.abs(R))) < 1e-13:
                break
            J = np.array([
                [1.0 + dt * a11 * kv, -0.5 * dt * a11, dt * a12 * kv, -0.5 * dt * a12],
                [gx_sys(X1), gz_sys(Z1), 0.0, 0.0],
                [dt * a21 * kv, -0.5 * dt * a21, 1.0 + dt * a22 * kv, -0.5 * dt * a22],
                [0.0, 0.0, gx_sys(X2), gz_sys(Z2)],
            ], dtype=float)
            d = np.linalg.solve(J, R)
            X1 -= d[0]
            Z1 -= d[1]
            X2 -= d[2]
            Z2 -= d[3]
        x, z = X2, Z2
        rt.append((n + 1) * dt)
        rx.append(x)
        rz.append(z)
        rg.append(max(1e-15, abs(g_sys(x, z))))

    # Implicit Midpoint (not stiffly accurate -> bounces off curved manifold)
    mx, mz, mg, mt = [x0], [z0], [1e-15], [0.0]
    x, z = x0, z0
    for n in range(n_steps):
        tm = (n + 0.5) * dt
        Xm, Zm = x, z
        for _ in range(16):
            r1 = Xm - x - 0.5 * dt * f_sys(tm, Xm, Zm)
            r2 = g_sys(Xm, Zm)
            if max(abs(r1), abs(r2)) < 1e-13:
                break
            j11, j12 = 1.0 + 0.5 * dt * kv, -0.25 * dt
            j21, j22 = gx_sys(Xm), gz_sys(Zm)
            det = j11 * j22 - j12 * j21
            Xm -= (r1 * j22 - r2 * j12) / det
            Zm -= (j11 * r2 - j21 * r1) / det
        x, z = 2.0 * Xm - x, 2.0 * Zm - z
        mt.append((n + 1) * dt)
        mx.append(x)
        mz.append(z)
        mg.append(max(1e-15, abs(g_sys(x, z))))

    # Explicit RK4 on index-1 reduced ODE (can blow up when kappa * h > 2.785)
    kx, kz, kg, kt = [x0], [z0], [1e-15], [0.0]
    x, z = x0, z0
    rk4_diverged = False

    def rhs_rk4(t_v, xv, zv):
        dx = f_sys(t_v, xv, zv)
        dz = -(gx_sys(xv) / gz_sys(zv)) * dx
        return dx, dz

    for n in range(n_steps):
        t_v = n * dt
        k1 = rhs_rk4(t_v, x, z)
        k2 = rhs_rk4(t_v + 0.5 * dt, x + 0.5 * dt * k1[0], z + 0.5 * dt * k1[1])
        k3 = rhs_rk4(t_v + 0.5 * dt, x + 0.5 * dt * k2[0], z + 0.5 * dt * k2[1])
        k4 = rhs_rk4(t_v + dt, x + dt * k3[0], z + dt * k3[1])
        x += (dt / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        z += (dt / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        if not (math.isfinite(x) and math.isfinite(z)) or abs(x) > 8.0 or abs(z) > 8.0:
            rk4_diverged = True
            break
        kt.append((n + 1) * dt)
        kx.append(x)
        kz.append(z)
        kg.append(max(1e-15, abs(g_sys(x, z))))

    return {
        "radau": {"t": np.asarray(rt), "x": np.asarray(rx), "z": np.asarray(rz), "g_res": np.asarray(rg)},
        "midpoint": {"t": np.asarray(mt), "x": np.asarray(mx), "z": np.asarray(mz), "g_res": np.asarray(mg)},
        "rk4": {"t": np.asarray(kt), "x": np.asarray(kx), "z": np.asarray(kz), "g_res": np.asarray(kg), "diverged": rk4_diverged},
    }


# ---------------------------------------------------------------------------
# 8. Shared CVD-Safe Palettes & Framed / Fast-Vector 3D Manim Helpers
# ---------------------------------------------------------------------------

def _vec_arrow3d(start, end, color, stroke_width=4.6, tip_len=0.18, tip_r=0.065):
    """Fast pure-vector 3D arrow (zero surface polygons, fast pure-line rendering)."""
    from manim import Line, VGroup
    p0 = np.asarray(start, dtype=float)
    p1 = np.asarray(end, dtype=float)
    v = p1 - p0
    L = float(np.linalg.norm(v))
    if L < 1e-6:
        return VGroup(Line(p0, p1, color=color, stroke_width=stroke_width))
    u = v / L
    ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, ref)
    e1 = e1 / max(1e-9, float(np.linalg.norm(e1)))
    e2 = np.cross(u, e1)
    tl = min(float(tip_len), 0.35 * L)
    base = p1 - tl * u
    parts = [Line(p0, p1, color=color, stroke_width=stroke_width)]
    for ang in (0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0):
        wing = base + float(tip_r) * (math.cos(ang) * e1 + math.sin(ang) * e2)
        parts.append(Line(p1, wing, color=color, stroke_width=stroke_width * 0.88))
    return VGroup(*parts)


def _make_cube_wireframe(center=(0.0, 0.0, 0.0), side=3.1, color="#8FA4C2", stroke_width=1.4):
    """Exact 1:1:1 wireframe cube box built from fast pure-vector Lines."""
    from manim import Line, ManimColor, VGroup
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
        box.add(Line(corners[a], corners[b], color=col, stroke_width=stroke_width))
    return box


def _make_sphere_wireframe(center=(0.0, 0.0, 0.0), radius=1.05, color="#4A88A8",
                           stroke_width=1.25, stroke_opacity=0.45):
    """Pure-vector latitude and longitude rings for a 3D constraint sphere ||q|| = L."""
    from manim import ManimColor, VGroup, VMobject
    cx, cy, cz = center
    R = float(radius)
    col = ManimColor(color)
    grp = VGroup()
    # Latitude circles
    for lat_deg in (-60, -30, 0, 30, 60):
        lat = math.radians(lat_deg)
        r_ring = R * math.cos(lat)
        z_ring = cz + R * math.sin(lat)
        pts = [
            np.array([cx + r_ring * math.cos(th), cy + r_ring * math.sin(th), z_ring])
            for th in np.linspace(0.0, 2.0 * math.pi, 65)
        ]
        vm = VMobject(color=col, stroke_width=stroke_width * (1.35 if lat_deg == 0 else 1.0),
                      stroke_opacity=stroke_opacity * (1.35 if lat_deg == 0 else 1.0))
        vm.set_points_as_corners(pts)
        grp.add(vm)
    # Longitude meridians
    for lon_deg in (0, 45, 90, 135):
        lon = math.radians(lon_deg)
        pts = [
            np.array([
                cx + R * math.sin(th) * math.cos(lon),
                cy + R * math.sin(th) * math.sin(lon),
                cz + R * math.cos(th),
            ])
            for th in np.linspace(0.0, 2.0 * math.pi, 65)
        ]
        vm = VMobject(color=col, stroke_width=stroke_width, stroke_opacity=stroke_opacity)
        vm.set_points_as_corners(pts)
        grp.add(vm)
    return grp


def _frame_axes(scene, axes, x_range, y_range, stroke_width=2.0):
    from manim import Polygon
    p00 = axes.c2p(x_range[0], y_range[0])
    p10 = axes.c2p(x_range[1], y_range[0])
    p11 = axes.c2p(x_range[1], y_range[1])
    p01 = axes.c2p(x_range[0], y_range[1])
    return Polygon(p00, p10, p11, p01, color=scene.ink(), stroke_width=stroke_width, fill_opacity=0.0)


def _legend_entry(scene, label, color):
    from manim import Line, RIGHT, VGroup
    swatch = Line([0.0, 0.0, 0.0], [0.48, 0.0, 0.0], color=color, stroke_width=4.6)
    txt = scene.make_text(label, color=color)
    return VGroup(swatch, txt).arrange(RIGHT, buff=0.18)


def _math_legend_entry(scene, tex, color, font_size=30):
    from manim import Line, MathTex, RIGHT, VGroup
    swatch = Line([0.0, 0.0, 0.0], [0.46, 0.0, 0.0], color=color, stroke_width=4.6)
    mt = MathTex(tex, font_size=font_size, color=color)
    return VGroup(swatch, mt).arrange(RIGHT, buff=0.18)


def _make_plot_axes(scene, center=(-2.10, -0.02, 0.0), x_len=6.4, y_len=3.6,
                    x_range=(0.0, 5.0, 1.0), y_range=(-1.2, 1.4, 0.5), include_ticks=True):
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
    if not include_ticks:
        return ax, frame, VGroup(frame)
    ticks = VGroup()
    x_step = float(x_range[2])
    xv = float(x_range[0]) + x_step
    while xv < float(x_range[1]) - 1e-6:
        p = ax.c2p(xv, y_range[0])
        ticks.add(Line(p, p + DOWN * 0.08, color=scene.ink(), stroke_width=1.4))
        xv += x_step
    return ax, frame, VGroup(frame, ticks)
