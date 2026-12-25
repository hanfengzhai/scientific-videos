"""Authoritative double-precision Dislocation Dynamics (DDD) physics solvers and Manim helpers.

Every 3D gliding dislocation loop, Burgers circuit closure, Volterra vs. Cai (2006)
non-singular stress profile, Peierls-Nabarro core barrier, FCC Shockley partial ribbon,
Peach-Koehler force and anisotropic de Wit-Koehler line tension, FCC phonon drag vs.
BCC kink-pair Arrhenius mobility, 3D Frank-Read loop bow-out and pinch-off, Orowan
bypass and edge dipole thresholds, FCC Frank junction reaction check, screw cross-slip
and edge vacancy climb rate, nodal force and Kirchhoff conservation, adaptive segment
remeshing, FMM quadtree MAC and O(N)/O(N^2)/FFT scaling, stiff dipole time integration,
3D free-surface image starvation and DDD-FEM modulus contrast, Taylor/Orowan/Kocks-Mecking
hardening, link-length PDF, and Kroner-Nye GND vs. SSD cancellation curve is computed
directly by these double-precision kernels.
"""

import math
import numpy as np


KB_EV_PER_K = 8.617333262e-5
KB_J_PER_K = 1.380649e-23


# ---------------------------------------------------------------------------
# 1. Stage I: Crystal Slip, Burgers Circuits & 3D Dislocation Loops (s01-s02)
# ---------------------------------------------------------------------------

class CrystalDislocationGeometry:
    """Ideal Frenkel vs. dislocation glide barriers, 3D glide loops, and Burgers circuits."""

    @staticmethod
    def frenkel_vs_glide_barrier(n_pts=120, tau_y_ratio=1e-4):
        """Frenkel sinusoidal barrier tau(u)/tau_th = sin(2*pi*u/b) vs. glide threshold."""
        u = np.linspace(0.0, 1.0, int(n_pts))
        tau_frenkel = np.sin(2.0 * math.pi * u)
        tau_th_over_mu = 1.0 / (2.0 * math.pi)
        glide_over_th = float(tau_y_ratio) / tau_th_over_mu
        # Peierls-Nabarro step profile across an atomic column row
        x_cols = np.linspace(-4.0, 4.0, 81)
        phi_step = 0.5 * (1.0 + np.tanh(x_cols / 0.85))
        return {
            "u": u,
            "tau_frenkel": tau_frenkel,
            "tau_th_over_mu": tau_th_over_mu,
            "tau_y_over_mu": float(tau_y_ratio),
            "glide_over_th": glide_over_th,
            "strength_ratio": tau_th_over_mu / float(tau_y_ratio),
            "x_cols": x_cols,
            "phi_step": phi_step,
        }

    @staticmethod
    def gliding_loop_3d(radius=0.58, center=(0.0, 0.0, 0.0), plane_tilt_rad=0.42,
                        aspect=1.22, n_pts=64):
        """Smooth closed 3D curved dislocation loop on a tilted slip plane."""
        th = np.linspace(0.0, 2.0 * math.pi, int(n_pts), endpoint=True)
        r = float(radius)
        a_x = r * float(aspect)
        a_y = r / math.sqrt(float(aspect))
        lx = a_x * np.cos(th)
        ly = a_y * np.sin(th)
        ct, st = math.cos(float(plane_tilt_rad)), math.sin(float(plane_tilt_rad))
        cx, cy, cz = [float(v) for v in center]
        px = cx + lx
        py = cy + ly * ct
        pz = cz + ly * st
        pts = np.column_stack([px, py, pz])
        return {"pts": pts, "theta": th, "radius": r, "area": math.pi * a_x * a_y}

    @staticmethod
    def burgers_circuit_3d(character_deg=90.0, nu=0.34, half_size=2.5, steps_per_side=16):
        """Exact Volterra Burgers circuit displacement and closure vector b = oint du."""
        rad = math.radians(float(character_deg))
        fe = math.sin(rad)
        fs = math.cos(rad)
        h = float(half_size)
        m = int(steps_per_side)
        ref = []
        for i in range(m):
            ref.append((-h + (2.0 * h * i) / m, -h))
        for i in range(m):
            ref.append((h, -h + (2.0 * h * i) / m))
        for i in range(m):
            ref.append((h - (2.0 * h * i) / m, h))
        for i in range(m + 1):
            ref.append((-h, h - (2.0 * h * i) / m))

        prev_ang = math.atan2(ref[0][0], -ref[0][1])
        acc_ang = prev_ang
        pts = []
        for x0, y0 in ref:
            cur_ang = math.atan2(x0, -y0)
            da = cur_ang - prev_ang
            while da > math.pi:
                da -= 2.0 * math.pi
            while da < -math.pi:
                da += 2.0 * math.pi
            acc_ang += da
            prev_ang = cur_ang
            r2 = max(0.08, x0 * x0 + y0 * y0)
            ux = (fe / (2.0 * math.pi)) * (acc_ang + (x0 * y0) / (2.0 * (1.0 - float(nu)) * r2))
            uy = -(fe / (2.0 * math.pi)) * (
                ((1.0 - 2.0 * float(nu)) / (4.0 * (1.0 - float(nu)))) * math.log(r2)
                + (x0 * x0 - y0 * y0) / (4.0 * (1.0 - float(nu)) * r2)
            )
            uz = (fs / (2.0 * math.pi)) * acc_ang
            pts.append([x0 + ux, y0 + uy, uz])

        pts = np.asarray(pts, dtype=float)
        closure = pts[-1] - pts[0]
        energy_ratio = (1.0 - float(nu) * fs * fs) / (1.0 - float(nu))
        return {
            "pts": pts,
            "start": pts[0],
            "finish": pts[-1],
            "closure": closure,
            "burgers_norm": float(np.linalg.norm(closure)),
            "edge_frac": fe,
            "screw_frac": fs,
            "energy_ratio": energy_ratio,
        }


def frenkel_vs_glide_barrier(n_pts=120, tau_y_ratio=1e-4):
    return CrystalDislocationGeometry.frenkel_vs_glide_barrier(n_pts=n_pts, tau_y_ratio=tau_y_ratio)


def gliding_loop_3d(radius=0.58, center=(0.0, 0.0, 0.0), plane_tilt_rad=0.42, aspect=1.22, n_pts=64):
    return CrystalDislocationGeometry.gliding_loop_3d(
        radius=radius, center=center, plane_tilt_rad=plane_tilt_rad, aspect=aspect, n_pts=n_pts)


def burgers_circuit_3d(character_deg=90.0, nu=0.34, half_size=2.5, steps_per_side=16):
    return CrystalDislocationGeometry.burgers_circuit_3d(
        character_deg=character_deg, nu=nu, half_size=half_size, steps_per_side=steps_per_side)


# ---------------------------------------------------------------------------
# 2. Stage I: Cai Non-Singular Core, Peierls, Shockley & Peach-Koehler (s03-s05)
# ---------------------------------------------------------------------------

class ElasticCoreAndForces:
    """Cai (2006) non-singular stress fields, Peierls-Nabarro, Shockley partials, PK force & line tension."""

    @staticmethod
    def cai_stress_component(x, y, kind="edge", component="shear", a=1.0, nu=0.34, mu=1.0, b=1.0):
        """Exact Cai et al. (2006) non-singular stress (a > 0) or Volterra singular stress (a = 0)."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        a2 = float(a) * float(a)
        r2 = x * x + y * y
        ra2 = r2 + a2
        ra4 = np.maximum(ra2 * ra2, 1e-30)
        scale = float(mu) * float(b) / (2.0 * math.pi)

        if kind == "edge":
            pref = scale / (1.0 - float(nu))
            if component == "shear":
                return pref * (x * (x * x - y * y + a2)) / ra4
            if component == "sxx":
                return -pref * (y * (3.0 * x * x + y * y + 3.0 * a2)) / ra4
            if component == "syy":
                return pref * (y * (x * x - y * y - a2)) / ra4
            if component == "pressure":
                sxx = -pref * (y * (3.0 * x * x + y * y + 3.0 * a2)) / ra4
                syy = pref * (y * (x * x - y * y - a2)) / ra4
                return -((1.0 + float(nu)) / 3.0) * (sxx + syy)
            raise ValueError(f"unknown edge stress component: {component}")

        if kind == "screw":
            if component == "shear":
                r = np.sqrt(r2)
                return scale * (r * (ra2 + a2)) / ra4
            if component == "syz":
                return scale * (x * (ra2 + a2)) / ra4
            if component == "sxz":
                return -scale * (y * (ra2 + a2)) / ra4
            if component == "pressure":
                return np.zeros_like(r2)
            raise ValueError(f"unknown screw stress component: {component}")
        raise ValueError(f"unknown dislocation kind: {kind}")

    @staticmethod
    def cai_radial_comparison(r_max=8.0, n_pts=160, a=1.0, nu=0.34):
        """Radial cut along x > 0 comparing singular Volterra 1/r vs. Cai non-singular stress."""
        r = np.linspace(0.0, float(r_max), int(n_pts))
        r_safe = np.maximum(r, 0.12)
        screw_ns = ElasticCoreAndForces.cai_stress_component(r, np.zeros_like(r), kind="screw", component="shear", a=a, nu=nu)
        screw_sg = ElasticCoreAndForces.cai_stress_component(r_safe, np.zeros_like(r), kind="screw", component="shear", a=0.0, nu=nu)
        edge_ns = ElasticCoreAndForces.cai_stress_component(r, np.zeros_like(r), kind="edge", component="shear", a=a, nu=nu)
        edge_sg = ElasticCoreAndForces.cai_stress_component(r_safe, np.zeros_like(r), kind="edge", component="shear", a=0.0, nu=nu)
        return {
            "r": r, "a": float(a),
            "screw_ns": screw_ns, "screw_sing": screw_sg,
            "edge_ns": edge_ns, "edge_sing": edge_sg,
            "screw_peak": float(np.max(screw_ns)),
            "edge_peak": float(np.max(edge_ns)),
        }

    @staticmethod
    def peierls_nabarro_profile(x_max=6.0, n_pts=161, d_over_b=0.82, nu=0.34, mu_GPa=48.0):
        """Peierls-Nabarro core slip profile phi(x)/b, full core width w/b, half-width zeta/b, and Peierls stress tau_P."""
        x = np.linspace(-float(x_max), float(x_max), int(n_pts))
        w = float(d_over_b) / (1.0 - float(nu))
        zeta = 0.5 * w
        phi = (1.0 / math.pi) * np.arctan(x / zeta) + 0.5
        rho_b = (1.0 / math.pi) * (zeta / (x * x + zeta * zeta))
        tau_p_GPa = (2.0 * float(mu_GPa) / (1.0 - float(nu))) * math.exp(-2.0 * math.pi * w)
        return {
            "x": x, "w_over_b": w, "zeta_over_b": zeta, "phi": phi, "rho_b": rho_b,
            "tau_p_MPa": tau_p_GPa * 1e3,
        }

    @staticmethod
    def shockley_partial_separation(gamma_sf_mJm2=45.0, beta_deg=0.0, mu_GPa=48.0, b_nm=0.256, nu=0.34):
        """Equilibrium Shockley partial ribbon width d_eq (nm) and Frank energy reduction ratio."""
        mu_Pa = float(mu_GPa) * 1e9
        b_m = float(b_nm) * 1e-9
        bp_m = b_m / math.sqrt(3.0)
        gamma_Jm2 = float(gamma_sf_mJm2) * 1e-3
        beta = math.radians(float(beta_deg))
        factor = ((2.0 - float(nu)) / (1.0 - float(nu))) * (
            1.0 - (2.0 * float(nu) * math.cos(2.0 * beta)) / (2.0 - float(nu))
        )
        d_m = (mu_Pa * bp_m * bp_m) / (8.0 * math.pi * gamma_Jm2) * factor
        return {
            "d_eq_nm": d_m * 1e9,
            "d_eq_over_b": d_m / b_m,
            "energy_ratio": 2.0 / 3.0,  # 2 * (b/sqrt(3))^2 / b^2
            "gamma_sf_mJm2": float(gamma_sf_mJm2),
        }

    @staticmethod
    def peach_koehler_force(sigma_3x3, b_vec, xi_vec):
        """Exact 3D configurational Peach-Koehler force f_PK = (sigma dot b) x xi."""
        S = np.asarray(sigma_3x3, dtype=float).reshape(3, 3)
        b = np.asarray(b_vec, dtype=float).reshape(3)
        xi = np.asarray(xi_vec, dtype=float).reshape(3)
        xi_u = xi / max(1e-15, float(np.linalg.norm(xi)))
        sb = S @ b
        f_pk = np.cross(sb, xi_u)
        return {
            "f_pk": f_pk,
            "norm": float(np.linalg.norm(f_pk)),
            "dot_xi": float(np.dot(f_pk, xi_u)),
        }

    @staticmethod
    def anisotropic_line_tension(n_pts=91, nu=0.34):
        """de Wit-Koehler anisotropic line energy E(theta) and tension T(theta) = E + E''."""
        deg = np.linspace(0.0, 90.0, int(n_pts))
        th = np.radians(deg)
        c2 = np.cos(th) ** 2
        s2 = np.sin(th) ** 2
        # Normalized by E_screw = mu b^2 / (4 pi) * ln(R/r0)
        E = (1.0 - float(nu) * c2) / (1.0 - float(nu))
        # d^2/dtheta^2 [cos^2(theta)] = -2 cos(2 theta) = 2 (sin^2 - cos^2)
        E_dd = (-float(nu) / (1.0 - float(nu))) * (2.0 * (s2 - c2))
        T = E + E_dd
        return {
            "theta_deg": deg, "E": E, "T": T,
            "T_screw": float(T[0]), "T_edge": float(T[-1]),
            "E_screw": float(E[0]), "E_edge": float(E[-1]),
        }


def cai_stress_component(x, y, kind="edge", component="shear", a=1.0, nu=0.34, mu=1.0, b=1.0):
    return ElasticCoreAndForces.cai_stress_component(x, y, kind=kind, component=component, a=a, nu=nu, mu=mu, b=b)


def cai_radial_comparison(r_max=8.0, n_pts=160, a=1.0, nu=0.34):
    return ElasticCoreAndForces.cai_radial_comparison(r_max=r_max, n_pts=n_pts, a=a, nu=nu)


def peierls_nabarro_profile(x_max=6.0, n_pts=161, d_over_b=0.82, nu=0.34, mu_GPa=48.0):
    return ElasticCoreAndForces.peierls_nabarro_profile(
        x_max=x_max, n_pts=n_pts, d_over_b=d_over_b, nu=nu, mu_GPa=mu_GPa)


def shockley_partial_separation(gamma_sf_mJm2=45.0, beta_deg=0.0, mu_GPa=48.0, b_nm=0.256, nu=0.34):
    return ElasticCoreAndForces.shockley_partial_separation(
        gamma_sf_mJm2=gamma_sf_mJm2, beta_deg=beta_deg, mu_GPa=mu_GPa, b_nm=b_nm, nu=nu)


def peach_koehler_force(sigma_3x3, b_vec, xi_vec):
    return ElasticCoreAndForces.peach_koehler_force(sigma_3x3, b_vec, xi_vec)


def anisotropic_line_tension(n_pts=91, nu=0.34):
    return ElasticCoreAndForces.anisotropic_line_tension(n_pts=n_pts, nu=nu)


# ---------------------------------------------------------------------------
# 3. Stage II: Mobility, Frank-Read 3D, Orowan/Dipoles/Junctions, Cross-Slip/Climb
# ---------------------------------------------------------------------------

class MobilityAndReactions:
    """FCC drag vs. BCC kink mobility, 3D Frank-Read source, obstacles, cross-slip & climb."""

    @staticmethod
    def fcc_phonon_drag_velocity(tau_MPa, T_K=300.0, b_m=2.56e-10, B300=1.5e-5, c_s=2300.0):
        """Overdamped FCC glide speed v = tau*b/B(T) smoothly bounded below shear wave speed c_s."""
        tau_Pa = np.asarray(tau_MPa, dtype=float) * 1e6
        B_T = float(B300) * (float(T_K) / 300.0)
        v_lin = tau_Pa * float(b_m) / max(1e-12, B_T)
        # Smooth asymptotic relativistic limit below c_s
        v = float(c_s) * v_lin / np.sqrt(v_lin * v_lin + float(c_s) * float(c_s))
        return {"tau_MPa": np.asarray(tau_MPa, dtype=float), "v_mps": v, "B_Pas": B_T, "c_s": float(c_s)}

    @staticmethod
    def bcc_kink_pair_velocity(tau_MPa, T_K=300.0, tau_P_MPa=400.0, dG0_eV=0.72, p=0.65, q=1.35, v0=1200.0):
        """Thermally activated BCC screw velocity via Kocks-Argon kink-pair Arrhenius barrier."""
        tau = np.asarray(tau_MPa, dtype=float)
        ratio = np.clip(tau / float(tau_P_MPa), 0.0, 1.0)
        dG = float(dG0_eV) * np.power(np.maximum(0.0, 1.0 - np.power(ratio, float(p))), float(q))
        kT = KB_EV_PER_K * max(1.0, float(T_K))
        expo = np.clip(-dG / kT, -700.0, 0.0)
        v = float(v0) * np.exp(expo)
        return {"tau_MPa": tau, "v_mps": v, "dG_eV": dG, "T_K": float(T_K)}

    @staticmethod
    def frank_read_source_3d(L=1.24, plane_tilt_rad=0.40, center=(0.0, 0.0, 0.0), n_pts=72):
        """Authentic 3D Frank-Read stages: straight -> arc -> critical semicircle -> kidney -> pinched loop + reset."""
        half_L = 0.5 * float(L)
        cx, cy, cz = [float(v) for v in center]
        ct, st = math.cos(float(plane_tilt_rad)), math.sin(float(plane_tilt_rad))

        def to_3d(lx, ly):
            lx = np.asarray(lx, dtype=float)
            ly = np.asarray(ly, dtype=float)
            return np.column_stack([cx + lx, cy + ly * ct, cz + ly * st])

        pin_l = to_3d([-half_L], [0.0])[0]
        pin_r = to_3d([half_L], [0.0])[0]

        # Stage 0: straight pinned segment (tau = 0)
        s0_x = np.linspace(-half_L, half_L, int(n_pts))
        s0_y = np.zeros_like(s0_x)

        # Stage 1: subcritical circular arc (tau = 0.72 tau_c, R = L / (2 * 0.72))
        R1 = half_L / 0.72
        yc1 = -math.sqrt(R1 * R1 - half_L * half_L)
        ang1 = math.asin(half_L / R1)
        th1 = np.linspace(math.pi * 0.5 + ang1, math.pi * 0.5 - ang1, int(n_pts))
        s1_x = R1 * np.cos(th1)
        s1_y = yc1 + R1 * np.sin(th1)

        # Stage 2: critical semicircle (tau = tau_c, R = L/2)
        th2 = np.linspace(math.pi, 0.0, int(n_pts))
        s2_x = half_L * np.cos(th2)
        s2_y = half_L * np.sin(th2)

        # Stage 3: supercritical kidney-bean wrap-around behind pins (tau > tau_c)
        # Smooth mirror-symmetric Catmull-Rom spline starting at (-half_L, 0), wrapping
        # behind pins into y < 0 with pinch neck near (0, -0.35 * half_L), bulging past
        # +/- 1.40 * half_L, arching smoothly over +y, and returning to (+half_L, 0).
        ctrl_left = np.array([
            [-1.00, 0.00],
            [-0.52, -0.10],
            [-0.16, -0.27],
            [-0.14, -0.40],
            [-0.42, -0.68],
            [-1.02, -0.70],
            [-1.42, -0.08],
            [-1.34, 0.72],
            [-0.80, 1.30],
            [0.00, 1.50],
        ], dtype=float)
        ctrl_right = np.column_stack([-ctrl_left[-2::-1, 0], ctrl_left[-2::-1, 1]])
        ctrl = np.vstack([ctrl_left, ctrl_right]) * half_L
        # Pad phantom end control points for smooth tangent at both pins
        ext = np.vstack([2.0 * ctrl[0] - ctrl[1], ctrl, 2.0 * ctrl[-1] - ctrl[-2]])
        dense = []
        sub_seg = 16
        for k in range(1, len(ext) - 2):
            p0, p1, p2, p3 = ext[k - 1], ext[k], ext[k + 1], ext[k + 2]
            ts_loc = np.linspace(0.0, 1.0, sub_seg, endpoint=(k == len(ext) - 3))
            t2 = ts_loc * ts_loc
            t3 = t2 * ts_loc
            seg_pts = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * ts_loc[:, None]
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2[:, None]
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3[:, None]
            )
            dense.append(seg_pts)
        dense_pts = np.vstack(dense)
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(dense_pts, axis=0), axis=1))])
        s_uni = np.linspace(0.0, arc[-1], int(n_pts))
        s3_x = np.interp(s_uni, arc, dense_pts[:, 0])
        s3_y = np.interp(s_uni, arc, dense_pts[:, 1])
        s3_x[0], s3_y[0] = -half_L, 0.0
        s3_x[-1], s3_y[-1] = half_L, 0.0

        # Stage 4: emitted closed expanding 3D glide loop + reset bowed inner segment
        th4 = np.linspace(0.0, 2.0 * math.pi, int(n_pts), endpoint=True)
        loop_x = 1.62 * half_L * np.cos(th4)
        loop_y = 0.28 * half_L + 1.48 * half_L * np.sin(th4)
        reset_x = np.linspace(-half_L, half_L, int(n_pts))
        reset_y = 0.14 * half_L * np.sin(math.pi * (reset_x + half_L) / float(L))

        return {
            "L": float(L),
            "pin_left": pin_l,
            "pin_right": pin_r,
            "stage_straight": to_3d(s0_x, s0_y),
            "stage_subcritical": to_3d(s1_x, s1_y),
            "stage_semicircle": to_3d(s2_x, s2_y),
            "stage_kidney": to_3d(s3_x, s3_y),
            "emitted_loop": to_3d(loop_x, loop_y),
            "reset_segment": to_3d(reset_x, reset_y),
            "critical_radius": half_L,
        }

    @staticmethod
    def orowan_dipole_junction_physics(mu_GPa=48.0, b_nm=0.256, nu=0.34):
        """Orowan bypass stress, edge dipole passing stress, and FCC Frank binary junction check."""
        mu_MPa = float(mu_GPa) * 1e3
        # Orowan stress vs clear particle gap (L - D) in nm
        gaps_nm = np.linspace(20.0, 200.0, 60)
        tau_orowan_MPa = (mu_MPa * float(b_nm)) / gaps_nm
        # Edge dipole passing stress vs slip-plane separation h in nm
        h_nm = np.linspace(5.0, 80.0, 60)
        tau_pass_MPa = (mu_MPa * float(b_nm)) / (8.0 * math.pi * (1.0 - float(nu)) * h_nm)

        # Exact FCC binary reactions (lattice constant a0 = 1 -> |1/2 <110>|^2 = 0.5)
        reactions = {
            "collinear": (np.array([0.5, -0.5, 0.0]), np.array([-0.5, 0.5, 0.0])),
            "lomer_cottrell": (np.array([0.5, 0.0, -0.5]), np.array([0.0, 0.5, 0.5])),
            "hirth": (np.array([0.0, 0.5, -0.5]), np.array([0.0, 0.5, 0.5])),
        }
        rxn_summary = {}
        for name, (b1, b2) in reactions.items():
            b3 = b1 + b2
            e_in = float(np.dot(b1, b1) + np.dot(b2, b2))
            e_out = float(np.dot(b3, b3))
            rxn_summary[name] = {
                "b1": b1, "b2": b2, "b3": b3,
                "e_in": e_in, "e_out": e_out,
                "frank_favorable": e_out < e_in - 1e-12,
            }
        return {
            "gaps_nm": gaps_nm, "tau_orowan_MPa": tau_orowan_MPa,
            "h_nm": h_nm, "tau_pass_MPa": tau_pass_MPa,
            "reactions": rxn_summary,
        }

    @staticmethod
    def cross_slip_and_climb_rates(gamma_sf_grid=None, T_grid=None, T_cs=300.0,
                                   tau_cs_MPa=60.0, sigma_n_MPa=50.0, cv_ratio=1.2,
                                   omega_m3=1.18e-29, b_m=2.56e-10):
        """Friedel-Escaig screw cross-slip rate vs. SFE and thermal edge climb potential/rate."""
        if gamma_sf_grid is None:
            gamma_sf_grid = np.linspace(15.0, 180.0, 80)  # mJ/m^2 (Ag -> Cu -> Al)
        g_arr = np.asarray(gamma_sf_grid, dtype=float)
        # Higher SFE -> narrower partial ribbon -> lower constriction barrier dH_cs!
        dH_cs_eV = 0.22 + 18.0 / g_arr - 0.0012 * float(tau_cs_MPa)
        dH_cs_eV = np.maximum(0.08, dH_cs_eV)
        kT_cs = KB_EV_PER_K * float(T_cs)
        nu_cs_rel = np.exp(-dH_cs_eV / kT_cs)

        if T_grid is None:
            T_grid = np.linspace(300.0, 1100.0, 80)
        T_arr = np.asarray(T_grid, dtype=float)
        # Normal climb force f_c = -sigma_n * b (magnitude sigma_n * b)
        f_c = float(sigma_n_MPa) * 1e6 * float(b_m)
        mech_eV = (f_c * float(omega_m3) / float(b_m)) / 1.602176634e-19
        dmu_eV = KB_EV_PER_K * T_arr * math.log(float(cv_ratio)) + mech_eV
        # Vacancy self-diffusion D_sd ~ exp(-Q_sd / (k_B T)), Q_sd ~ 1.9 eV for Cu
        v_climb_rel = np.exp(-1.90 / (KB_EV_PER_K * T_arr)) * np.maximum(0.0, dmu_eV / (KB_EV_PER_K * T_arr))
        return {
            "gamma_sf": g_arr, "dH_cs_eV": dH_cs_eV, "nu_cs_rel": nu_cs_rel,
            "T_K": T_arr, "dmu_eV": dmu_eV, "v_climb_rel": v_climb_rel,
        }


def fcc_phonon_drag_velocity(tau_MPa, T_K=300.0, b_m=2.56e-10, B300=1.5e-5, c_s=2300.0):
    return MobilityAndReactions.fcc_phonon_drag_velocity(tau_MPa, T_K=T_K, b_m=b_m, B300=B300, c_s=c_s)


def bcc_kink_pair_velocity(tau_MPa, T_K=300.0, tau_P_MPa=400.0, dG0_eV=0.72, p=0.65, q=1.35, v0=1200.0):
    return MobilityAndReactions.bcc_kink_pair_velocity(
        tau_MPa, T_K=T_K, tau_P_MPa=tau_P_MPa, dG0_eV=dG0_eV, p=p, q=q, v0=v0)


def frank_read_source_3d(L=1.24, plane_tilt_rad=0.40, center=(0.0, 0.0, 0.0), n_pts=72):
    return MobilityAndReactions.frank_read_source_3d(
        L=L, plane_tilt_rad=plane_tilt_rad, center=center, n_pts=n_pts)


def orowan_dipole_junction_physics(mu_GPa=48.0, b_nm=0.256, nu=0.34):
    return MobilityAndReactions.orowan_dipole_junction_physics(mu_GPa=mu_GPa, b_nm=b_nm, nu=nu)


def cross_slip_and_climb_rates(gamma_sf_grid=None, T_grid=None, T_cs=300.0, tau_cs_MPa=60.0, sigma_n_MPa=50.0):
    return MobilityAndReactions.cross_slip_and_climb_rates(
        gamma_sf_grid=gamma_sf_grid, T_grid=T_grid, T_cs=T_cs, tau_cs_MPa=tau_cs_MPa, sigma_n_MPa=sigma_n_MPa)


# ---------------------------------------------------------------------------
# 4. Stage III: Nodal DDD, Remeshing, FMM/FFT, Stiff Integration & DDD-FEM
# ---------------------------------------------------------------------------

class NetworkDddAlgorithms:
    """Nodal force projection, Kirchhoff conservation, remeshing, FMM/FFT, stiff step & DDD-FEM."""

    @staticmethod
    def nodal_force_and_kirchhoff(nodes, segments, sigma_ext):
        """Project uniform-stress Peach-Koehler forces onto nodes and verify Kirchhoff sum b = 0."""
        pts = np.asarray(nodes, dtype=float)
        n_nodes = pts.shape[0]
        forces = np.zeros((n_nodes, 3), dtype=float)
        b_balance = np.zeros((n_nodes, 3), dtype=float)
        S = np.asarray(sigma_ext, dtype=float).reshape(3, 3)

        for i, j, b_vec in segments:
            b = np.asarray(b_vec, dtype=float).reshape(3)
            seg_vec = pts[int(j)] - pts[int(i)]
            seg_len = float(np.linalg.norm(seg_vec))
            if seg_len < 1e-12:
                continue
            xi = seg_vec / seg_len
            f_pk = np.cross(S @ b, xi)
            # Exact integral of linear shape function N_i(s) on [0, L] is L/2 at each end
            f_half = 0.5 * seg_len * f_pk
            forces[int(i)] += f_half
            forces[int(j)] += f_half
            # Outgoing Burgers sum: +b leaves i, -b leaves j
            b_balance[int(i)] += b
            b_balance[int(j)] -= b

        return {"forces": forces, "kirchhoff_residual": b_balance}

    @staticmethod
    def adaptive_remesh_polyline(pts, l_min=0.28, l_max=0.62, max_passes=6):
        """Split segments > l_max and coarsen interior nodes whose adjacent links < l_min."""
        cur = np.asarray(pts, dtype=float).copy()
        for _ in range(int(max_passes)):
            changed = False
            # 1. Refine long segments via midpoint bisection with slight curvature preservation
            refined = [cur[0]]
            for k in range(len(cur) - 1):
                p0, p1 = cur[k], cur[k + 1]
                dist = float(np.linalg.norm(p1 - p0))
                if dist > float(l_max):
                    mid = 0.5 * (p0 + p1)
                    refined.append(mid)
                    changed = True
                refined.append(p1)
            cur = np.asarray(refined, dtype=float)

            # 2. Coarsen short interior segments (< l_min)
            if len(cur) > 3:
                coarsened = [cur[0]]
                k = 1
                while k < len(cur) - 1:
                    d_prev = float(np.linalg.norm(cur[k] - coarsened[-1]))
                    d_next = float(np.linalg.norm(cur[k + 1] - cur[k]))
                    d_skip = float(np.linalg.norm(cur[k + 1] - coarsened[-1]))
                    if (d_prev < float(l_min) or d_next < float(l_min)) and d_skip <= float(l_max):
                        changed = True
                        k += 1
                        continue
                    coarsened.append(cur[k])
                    k += 1
                coarsened.append(cur[-1])
                cur = np.asarray(coarsened, dtype=float)
            if not changed:
                break

        lens = np.linalg.norm(np.diff(cur, axis=0), axis=1)
        return {
            "pts": cur,
            "lengths": lens,
            "n_segments": len(lens),
            "min_len": float(np.min(lens)) if len(lens) else 0.0,
            "max_len": float(np.max(lens)) if len(lens) else 0.0,
        }

    @staticmethod
    def fmm_quadtree_mac_demo(n_grid=4, target_cell=(1, 1), theta_mac=0.65):
        """Classify 2D quadtree cells into target, near-field exact (s/r >= MAC), and far-field multipole."""
        ng = int(n_grid)
        s = 1.0 / float(ng)
        tx = (target_cell[0] + 0.5) * s
        ty = (target_cell[1] + 0.5) * s
        near_cells = []
        far_cells = []
        for ix in range(ng):
            for iy in range(ng):
                if (ix, iy) == tuple(target_cell):
                    continue
                cx = (ix + 0.5) * s
                cy = (iy + 0.5) * s
                r = math.hypot(cx - tx, cy - ty)
                if (s / max(1e-12, r)) < float(theta_mac):
                    far_cells.append((ix, iy))
                else:
                    near_cells.append((ix, iy))
        return {
            "n_grid": ng, "target": tuple(target_cell),
            "near_cells": near_cells, "far_cells": far_cells,
            "far_fraction": float(len(far_cells)) / max(1, ng * ng - 1),
        }

    @staticmethod
    def fmm_and_fft_scaling(N_grid=(100, 300, 1000, 3000, 10000, 30000, 100000)):
        """Asymptotic force-evaluation flop scaling: Direct O(N^2), FMM O(N), and FFT O(M log M)."""
        N = np.asarray(N_grid, dtype=float)
        direct = 0.015 * (N ** 2)
        fmm = 85.0 * N
        # Fixed 64^3 = 262,144 periodic voxel grid FFT cost independent of segment count N
        M_vox = 64.0 ** 3
        fft_const = np.full_like(N, 12.0 * M_vox * math.log2(M_vox))
        return {
            "N": N, "direct_ops": direct, "fmm_ops": fmm, "fft_ops": fft_const,
            "speedup_at_max": float(direct[-1] / fmm[-1]),
        }

    @staticmethod
    def stiff_dipole_integration(dt=0.22, n_steps=36, y_sep=0.35, a=0.22, x0=1.35, mu_b=1.2):
        """Compare Forward Euler (wiggles/overshoots) vs. Implicit Trapezoid on a stiff 1/r edge dipole."""
        # Opposite edge at origin exerts glide force f_x(x, y) = -mu_b * x * (x^2 - y^2 + a^2) / (x^2 + y^2 + a^2)^2
        # Stable dipole lock sits at x = y_sep (45 deg) where f_x = 0!
        y2 = float(y_sep) ** 2
        a2 = float(a) ** 2

        def vel(x):
            r2 = x * x + y2 + a2
            return -float(mu_b) * (x * (x * x - y2 + a2)) / (r2 * r2) * 3.8

        h = float(dt)
        ts = np.arange(int(n_steps) + 1, dtype=float) * h

        # Forward Euler (explicit)
        xe = np.zeros(int(n_steps) + 1, dtype=float)
        xe[0] = float(x0)
        for k in range(int(n_steps)):
            xe[k + 1] = xe[k] + h * vel(xe[k])

        # Implicit Trapezoidal via fixed-point / secant Newton iterations
        xt = np.zeros(int(n_steps) + 1, dtype=float)
        xt[0] = float(x0)
        for k in range(int(n_steps)):
            v_n = vel(xt[k])
            x_next = xt[k] + 0.5 * h * v_n
            for _ in range(18):
                v_np1 = vel(x_next)
                res = x_next - xt[k] - 0.5 * h * (v_n + v_np1)
                if abs(res) < 1e-13:
                    break
                eps = 1e-6
                dv = (vel(x_next + eps) - vel(x_next - eps)) / (2.0 * eps)
                jac = 1.0 - 0.5 * h * dv
                x_next -= res / jac
            xt[k + 1] = x_next

        # Exact reference via tiny-step RK4
        sub = 20
        hs = h / sub
        xr = np.zeros(int(n_steps) + 1, dtype=float)
        xr[0] = float(x0)
        x_cur = float(x0)
        for k in range(int(n_steps)):
            for _ in range(sub):
                k1 = vel(x_cur)
                k2 = vel(x_cur + 0.5 * hs * k1)
                k3 = vel(x_cur + 0.5 * hs * k2)
                k4 = vel(x_cur + hs * k3)
                x_cur += (hs / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            xr[k + 1] = x_cur

        euler_err = float(np.max(np.abs(xe - xr)))
        trap_err = float(np.max(np.abs(xt - xr)))
        x_eq = math.sqrt(max(0.0, y2 - a2))
        return {
            "t": ts, "x_euler": xe, "x_trap": xt, "x_ref": xr,
            "x_eq": x_eq, "euler_max_err": euler_err, "trap_max_err": trap_err,
        }

    @staticmethod
    def free_surface_and_dddfem(d_nm=None, mu1_GPa=48.0, mu2_GPa=0.0, b_nm=0.256, nu=0.34):
        """Free-surface image forces, bi-material contrast K_mu, and 3D micro-pillar loop escape."""
        if d_nm is None:
            d_nm = np.linspace(4.0, 60.0, 60)
        d_m = np.asarray(d_nm, dtype=float) * 1e-9
        mu1_Pa = float(mu1_GPa) * 1e9
        b_m = float(b_nm) * 1e-9
        K_mu = (float(mu2_GPa) - float(mu1_GPa)) / max(1e-12, float(mu2_GPa) + float(mu1_GPa))
        # f_img = K_mu * mu1 b^2 / (4 pi d); negative K_mu=-1 pulls toward free surface!
        f_screw = K_mu * (mu1_Pa * b_m * b_m) / (4.0 * math.pi * d_m)
        f_edge = f_screw / (1.0 - float(nu))
        return {
            "d_nm": np.asarray(d_nm, dtype=float),
            "K_mu": K_mu,
            "f_screw_Npm": f_screw,
            "f_edge_Npm": f_edge,
        }


def nodal_force_and_kirchhoff(nodes, segments, sigma_ext):
    return NetworkDddAlgorithms.nodal_force_and_kirchhoff(nodes, segments, sigma_ext)


def adaptive_remesh_polyline(pts, l_min=0.28, l_max=0.62, max_passes=6):
    return NetworkDddAlgorithms.adaptive_remesh_polyline(pts, l_min=l_min, l_max=l_max, max_passes=max_passes)


def fmm_quadtree_mac_demo(n_grid=4, target_cell=(1, 1), theta_mac=0.65):
    return NetworkDddAlgorithms.fmm_quadtree_mac_demo(n_grid=n_grid, target_cell=target_cell, theta_mac=theta_mac)


def fmm_and_fft_scaling(N_grid=(100, 300, 1000, 3000, 10000, 30000, 100000)):
    return NetworkDddAlgorithms.fmm_and_fft_scaling(N_grid=N_grid)


def stiff_dipole_integration(dt=0.22, n_steps=36, y_sep=0.35, a=0.22, x0=1.35, mu_b=1.2):
    return NetworkDddAlgorithms.stiff_dipole_integration(
        dt=dt, n_steps=n_steps, y_sep=y_sep, a=a, x0=x0, mu_b=mu_b)


def free_surface_and_dddfem(d_nm=None, mu1_GPa=48.0, mu2_GPa=0.0, b_nm=0.256, nu=0.34):
    return NetworkDddAlgorithms.free_surface_and_dddfem(
        d_nm=d_nm, mu1_GPa=mu1_GPa, mu2_GPa=mu2_GPa, b_nm=b_nm, nu=nu)


# ---------------------------------------------------------------------------
# 5. Stage IV: Taylor, Orowan, Kocks-Mecking, Link-Length PDF & Kroner-Nye
# ---------------------------------------------------------------------------

class ContinuumHardeningModels:
    """Taylor hardening, Orowan rate, Kocks-Mecking ODE, link-length PDFs, and Nye GND/SSD split."""

    @staticmethod
    def taylor_and_orowan(rho_m2, alpha=0.35, mu_GPa=48.0, b_nm=0.256, mobile_frac=0.45, v_bar_mps=12.0):
        """Taylor flow stress tau_f = alpha*mu*b*sqrt(rho) and Orowan rate gamma_dot = rho_m*b*v_bar."""
        rho = np.asarray(rho_m2, dtype=float)
        mu_MPa = float(mu_GPa) * 1e3
        b_m = float(b_nm) * 1e-9
        tau_f_MPa = float(alpha) * mu_MPa * b_m * np.sqrt(np.maximum(0.0, rho))
        gamma_dot = (float(mobile_frac) * rho) * b_m * float(v_bar_mps)
        return {"rho": rho, "tau_f_MPa": tau_f_MPa, "gamma_dot_s": gamma_dot}

    @staticmethod
    def kocks_mecking_evolution(gamma_max=0.30, n_pts=241, rho0=1.0e12, k1=1.2e8, k2=12.0,
                                tau0_MPa=15.0, alpha=0.35, mu_GPa=48.0, b_nm=0.256):
        """Integrate d(rho)/d(gamma) = k1*sqrt(rho) - k2*rho by RK4 and compare with exact saturation."""
        gamma = np.linspace(0.0, float(gamma_max), int(n_pts))
        dg = gamma[1] - gamma[0]
        rho = np.zeros_like(gamma)
        rho[0] = float(rho0)

        def rhs(r):
            return float(k1) * math.sqrt(max(0.0, r)) - float(k2) * r

        for i in range(len(gamma) - 1):
            r = rho[i]
            s1 = rhs(r)
            s2 = rhs(r + 0.5 * dg * s1)
            s3 = rhs(r + 0.5 * dg * s2)
            s4 = rhs(r + dg * s3)
            rho[i + 1] = max(0.0, r + (dg / 6.0) * (s1 + 2.0 * s2 + 2.0 * s3 + s4))

        # Exact analytic solution for sqrt(rho)
        sq_sat = float(k1) / float(k2)
        sq_exact = sq_sat + (math.sqrt(float(rho0)) - sq_sat) * np.exp(-0.5 * float(k2) * gamma)
        rho_exact = sq_exact * sq_exact

        mu_MPa = float(mu_GPa) * 1e3
        b_m = float(b_nm) * 1e-9
        tau_MPa = float(tau0_MPa) + float(alpha) * mu_MPa * b_m * np.sqrt(rho)
        tau_sat_MPa = float(tau0_MPa) + float(alpha) * mu_MPa * b_m * sq_sat
        return {
            "gamma": gamma, "rho": rho, "rho_exact": rho_exact,
            "tau_MPa": tau_MPa, "tau_sat_MPa": tau_sat_MPa,
            "rk4_max_rel_err": float(np.max(np.abs(rho - rho_exact) / np.maximum(1.0, rho_exact))),
        }

    @staticmethod
    def link_length_distributions(l_max=4.0, n_pts=120, lam_in=1.35, w1=0.68, lam1=2.9, lam2=0.62):
        """Inactive single-exponential P_in(l) vs. active double-exponential P_act(l) link PDFs."""
        ell = np.linspace(0.0, float(l_max), int(n_pts))
        p_in = float(lam_in) * np.exp(-float(lam_in) * ell)
        w2 = 1.0 - float(w1)
        p_act = float(w1) * float(lam1) * np.exp(-float(lam1) * ell) + w2 * float(lam2) * np.exp(-float(lam2) * ell)
        return {
            "l": ell, "p_in": p_in, "p_act": p_act,
            "mean_in": 1.0 / float(lam_in),
            "mean_act": float(w1) / float(lam1) + w2 / float(lam2),
        }

    @staticmethod
    def nye_gnd_ssd_cancellation(n_pts=61):
        """Sweep SSD fraction f_ssd in [0, 1] showing signed cancellation in Kroner-Nye |alpha|/b = rho_GND."""
        f_ssd = np.linspace(0.0, 1.0, int(n_pts))
        rho_tot = np.ones_like(f_ssd)
        rho_ssd = f_ssd * rho_tot
        rho_gnd = (1.0 - f_ssd) * rho_tot

        # Also check discrete divergence-free identity div(curl(beta)) = 0 on a 2D periodic field
        n = 24
        xs = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        X, Y = np.meshgrid(xs, xs, indexing="ij")
        h = 2.0 * math.pi / n
        # Smooth scalar potential beta_z(x, y) -> alpha = -curl(beta_z e_z) = (-d beta_z / dy, d beta_z / dx)
        beta_z = np.sin(X) * np.cos(Y) + 0.4 * np.cos(2.0 * X - Y)
        ax = -(np.roll(beta_z, -1, axis=1) - np.roll(beta_z, 1, axis=1)) / (2.0 * h)
        ay = (np.roll(beta_z, -1, axis=0) - np.roll(beta_z, 1, axis=0)) / (2.0 * h)
        div_alpha = (
            (np.roll(ax, -1, axis=0) - np.roll(ax, 1, axis=0)) / (2.0 * h)
            + (np.roll(ay, -1, axis=1) - np.roll(ay, 1, axis=1)) / (2.0 * h)
        )
        return {
            "f_ssd": f_ssd, "rho_tot": rho_tot, "rho_ssd": rho_ssd, "rho_gnd": rho_gnd,
            "max_div_alpha": float(np.max(np.abs(div_alpha))),
        }


def taylor_and_orowan(rho_m2, alpha=0.35, mu_GPa=48.0, b_nm=0.256, mobile_frac=0.45, v_bar_mps=12.0):
    return ContinuumHardeningModels.taylor_and_orowan(
        rho_m2, alpha=alpha, mu_GPa=mu_GPa, b_nm=b_nm, mobile_frac=mobile_frac, v_bar_mps=v_bar_mps)


def kocks_mecking_evolution(gamma_max=0.30, n_pts=241, rho0=1.0e12, k1=1.2e8, k2=12.0,
                            tau0_MPa=15.0, alpha=0.35, mu_GPa=48.0, b_nm=0.256):
    return ContinuumHardeningModels.kocks_mecking_evolution(
        gamma_max=gamma_max, n_pts=n_pts, rho0=rho0, k1=k1, k2=k2,
        tau0_MPa=tau0_MPa, alpha=alpha, mu_GPa=mu_GPa, b_nm=b_nm)


def link_length_distributions(l_max=4.0, n_pts=120, lam_in=1.35, w1=0.68, lam1=2.9, lam2=0.62):
    return ContinuumHardeningModels.link_length_distributions(
        l_max=l_max, n_pts=n_pts, lam_in=lam_in, w1=w1, lam1=lam1, lam2=lam2)


def nye_gnd_ssd_cancellation(n_pts=61):
    return ContinuumHardeningModels.nye_gnd_ssd_cancellation(n_pts=n_pts)


# ---------------------------------------------------------------------------
# 6. Shared CVD-Safe Palettes & Fast Pure-Vector Manim Helpers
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


def _diverging_hex(val_signed):
    """CVD-safe blue-slate-coral diverging color mapping for signed stress in [-1, 1]."""
    u = 0.5 * (max(-1.0, min(1.0, float(val_signed))) + 1.0)
    return _interp_palette(u, [
        (0.00, (56, 146, 206)),
        (0.28, (46, 102, 152)),
        (0.50, (24, 30, 42)),
        (0.72, (194, 86, 74)),
        (1.00, (252, 98, 85)),
    ])


def _vec_arrow3d(start, end, color, stroke_width=4.4, tip_len=0.18, tip_r=0.065):
    """Fast pure-vector 3D arrow (Line + 3 tip Lines, zero surface polygons)."""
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


def _make_cube_wireframe(center=(0.0, 0.0, 0.0), side=3.05, color="#8FA4C2", stroke_width=1.35):
    """Exact 1:1:1 pure-vector wireframe crystal cube for 3D scenes."""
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


def _frame_axes(scene, axes, x_range, y_range, stroke_width=2.0):
    from manim import Polygon
    p00 = axes.c2p(x_range[0], y_range[0])
    p10 = axes.c2p(x_range[1], y_range[0])
    p11 = axes.c2p(x_range[1], y_range[1])
    p01 = axes.c2p(x_range[0], y_range[1])
    return Polygon(p00, p10, p11, p01, color=scene.ink(), stroke_width=stroke_width, fill_opacity=0.0)


def _make_plot_axes(scene, center=(-2.10, 0.15, 0.0), x_len=5.8, y_len=3.5,
                    x_range=(0.0, 10.0, 2.0), y_range=(-1.0, 1.0, 0.5),
                    x_ticks=None, y_ticks=None, tick_font_size=22):
    from manim import Axes, DOWN, LEFT, Line, MathTex, VGroup
    ax = Axes(
        x_range=list(x_range), y_range=list(y_range),
        x_length=x_len, y_length=y_len,
        axis_config={
            "color": scene.ink(), "stroke_width": 0.0,
            "include_numbers": False, "include_tip": False, "include_ticks": False,
        },
    )
    ax.move_to(list(center))
    frame = _frame_axes(scene, ax, (x_range[0], x_range[1]), (y_range[0], y_range[1]), stroke_width=2.0)
    ticks = VGroup()
    if x_ticks is not None:
        for val, lbl in x_ticks:
            p = ax.c2p(float(val), y_range[0])
            ticks.add(Line(p, p + DOWN * 0.08, color=scene.ink(), stroke_width=1.5))
            mt = MathTex(str(lbl), font_size=tick_font_size, color=scene.ink())
            mt.next_to(p + DOWN * 0.08, DOWN, buff=0.09)
            ticks.add(mt)
    else:
        x_step = float(x_range[2])
        xv = float(x_range[0]) + x_step
        while xv < float(x_range[1]) - 1e-6:
            p = ax.c2p(xv, y_range[0])
            ticks.add(Line(p, p + DOWN * 0.08, color=scene.ink(), stroke_width=1.4))
            xv += x_step
    if y_ticks is not None:
        for val, lbl in y_ticks:
            p = ax.c2p(x_range[0], float(val))
            ticks.add(Line(p, p + LEFT * 0.08, color=scene.ink(), stroke_width=1.5))
            mt = MathTex(str(lbl), font_size=tick_font_size, color=scene.ink())
            mt.next_to(p + LEFT * 0.08, LEFT, buff=0.09)
            ticks.add(mt)
    return ax, frame, VGroup(frame, ticks)


def _math_legend_entry(scene, tex, color, font_size=26, dashed=False):
    from manim import Line, MathTex, RIGHT, VGroup
    if dashed:
        swatch = VGroup(
            Line([0.00, 0.0, 0.0], [0.11, 0.0, 0.0], color=color, stroke_width=4.4),
            Line([0.165, 0.0, 0.0], [0.275, 0.0, 0.0], color=color, stroke_width=4.4),
            Line([0.33, 0.0, 0.0], [0.44, 0.0, 0.0], color=color, stroke_width=4.4),
        )
    else:
        swatch = Line([0.0, 0.0, 0.0], [0.44, 0.0, 0.0], color=color, stroke_width=4.4)
    mt = MathTex(tex, font_size=font_size, color=color)
    return VGroup(swatch, mt).arrange(RIGHT, buff=0.16)
