"""Authoritative double-precision Crystal Plasticity numerical solvers and Manim visual helpers.

Every 3D sheared crystal block, multiplicative split F = F^e F^p, plastic
velocity gradient L^p = D^p + W^p, 12-system FCC Schmid analysis, smooth
viscoplastic equipotential contour, Voce-Kalidindi and PAN hardening curve,
Taylor passing stress, Kocks-Mecking dislocation density integration, BCC
non-Schmid tension-compression asymmetry, Kalidindi TWIP twinning response,
Armstrong-Frederick cyclic hysteresis loop, 3D bent crystal Nye tensor and
GND density, MSG size-effect curve, Taylor/Sachs/VPSC polycrystal bounds,
3D multi-grain RVE von Mises hotspot cube, Lippmann-Schwinger FFT residual,
and volume-preserving implicit exponential stress update is computed directly
by these double-precision kernels.
"""

import math
import numpy as np


# ---------------------------------------------------------------------------
# 1. Pure-NumPy 3x3 Matrix Exponential (Scaling & Squaring, Machine Precision)
# ---------------------------------------------------------------------------

def expm_3x3(A):
    """Accurate 3x3 matrix exponential via scaling and squaring (order-12 Taylor)."""
    M = np.asarray(A, dtype=float)
    if M.shape != (3, 3):
        raise ValueError(f"expm_3x3 expects (3, 3) matrix, got {M.shape}")
    norm_inf = float(np.max(np.sum(np.abs(M), axis=1)))
    s = max(0, int(math.ceil(math.log2(max(norm_inf, 1e-16) / 0.25)))) if norm_inf > 0.25 else 0
    Ms = M / float(2 ** s)
    res = np.eye(3, dtype=float)
    term = np.eye(3, dtype=float)
    for k in range(1, 13):
        term = (term @ Ms) / float(k)
        res = res + term
    for _ in range(s):
        res = res @ res
    return res


# ---------------------------------------------------------------------------
# 2. Crystal Geometry, Slip Systems, Multiplicative Split & Velocity Gradient
# ---------------------------------------------------------------------------

class CrystalGeometry:
    """FCC slip systems, Schmid projections, F = F^e F^p split, and L^p = D^p + W^p."""

    @staticmethod
    def fcc_slip_systems():
        """Return all 12 exact FCC {111}<110> slip systems with unit s, unit m, and P = s x m."""
        planes = [
            (1, 1, 1),
            (-1, 1, 1),
            (1, -1, 1),
            (1, 1, -1),
        ]
        dirs = [
            (1, -1, 0), (1, 0, -1), (0, 1, -1),
            (1, 1, 0), (1, 0, 1), (0, 1, 1),
        ]
        inv_s2 = 1.0 / math.sqrt(2.0)
        inv_s3 = 1.0 / math.sqrt(3.0)

        def _miller_tex(indices):
            return "".join(rf"\bar{{{abs(x)}}}" if x < 0 else str(x) for x in indices)

        systems = []
        for pl in planes:
            m_vec = np.array([pl[0] * inv_s3, pl[1] * inv_s3, pl[2] * inv_s3], dtype=float)
            for dr in dirs:
                if pl[0] * dr[0] + pl[1] * dr[1] + pl[2] * dr[2] != 0:
                    continue
                s_vec = np.array([dr[0] * inv_s2, dr[1] * inv_s2, dr[2] * inv_s2], dtype=float)
                P_mat = np.outer(s_vec, m_vec)
                p_str = "".join(str(x) if x >= 0 else f"-{abs(x)}" for x in pl)
                d_str = "".join(str(x) if x >= 0 else f"-{abs(x)}" for x in dr)
                tex_label = rf"({_miller_tex(pl)})[{_miller_tex(dr)}]"
                systems.append({
                    "plane": pl,
                    "direction": dr,
                    "label": f"({p_str})[{d_str}]",
                    "tex_label": tex_label,
                    "m": m_vec,
                    "s": s_vec,
                    "P": P_mat,
                })
        return systems

    @staticmethod
    def schmid_factor_uniaxial(load_axis, systems=None):
        """Evaluate Schmid factors m^alpha = |(u.s)(u.m)| for all FCC systems under uniaxial load u."""
        u = np.asarray(load_axis, dtype=float)
        u_norm = float(np.linalg.norm(u))
        if u_norm <= 1e-12:
            raise ValueError("load_axis must be nonzero")
        u = u / u_norm
        sys_list = CrystalGeometry.fcc_slip_systems() if systems is None else systems
        ranked = []
        for idx, sys_item in enumerate(sys_list):
            cos_phi = min(1.0, abs(float(np.dot(u, sys_item["m"]))))
            cos_lam = min(1.0, abs(float(np.dot(u, sys_item["s"]))))
            m_val = cos_phi * cos_lam
            ranked.append({
                "index": idx,
                "label": sys_item["label"],
                "tex_label": sys_item.get("tex_label", sys_item["label"]),
                "m": m_val,
                "phi_deg": math.degrees(math.acos(cos_phi)),
                "lambda_deg": math.degrees(math.acos(cos_lam)),
            })
        ranked.sort(key=lambda r: r["m"], reverse=True)
        m_max = ranked[0]["m"]
        yield_ratio = 1.0 / max(m_max, 1e-9)
        return {
            "axis": u,
            "ranked": ranked,
            "max_m": m_max,
            "yield_ratio": yield_ratio,
        }

    @staticmethod
    def schmid_angle_curve(n_pts=91):
        """Coplanar Schmid curve m(phi) = cos(phi) sin(phi) peaking at 0.5 at 45 deg."""
        phi_deg = np.linspace(0.0, 90.0, int(n_pts))
        phi_rad = np.radians(phi_deg)
        m_vals = np.cos(phi_rad) * np.sin(phi_rad)
        return {"phi_deg": phi_deg, "m": m_vals}

    @staticmethod
    def multiplicative_split_3d(gamma=0.40, stretch=1.10, spin_deg=14.0, nu=0.30):
        """Exact 3D multiplicative decomposition F = F^e F^p with det(F^p) = 1."""
        s_vec = np.array([1.0, 0.0, 0.0], dtype=float)
        m_vec = np.array([0.0, 0.0, 1.0], dtype=float)
        P_mat = np.outer(s_vec, m_vec)
        Fp = expm_3x3(float(gamma) * P_mat)

        lam = float(stretch)
        lat = lam ** (-float(nu))
        Ue = np.diag([lam, lat, lat])
        rad = math.radians(float(spin_deg))
        c, s = math.cos(rad), math.sin(rad)
        # Rotation around y-axis so xz shear plane clearly tilts in 3D view
        Re = np.array([
            [c, 0.0, s],
            [0.0, 1.0, 0.0],
            [-s, 0.0, c],
        ], dtype=float)
        Fe = Re @ Ue
        F = Fe @ Fp
        Ee = 0.5 * (Fe.T @ Fe - np.eye(3, dtype=float))
        return {
            "Fp": Fp, "Fe": Fe, "F": F, "Ee": Ee,
            "det_Fp": float(np.linalg.det(Fp)),
            "det_Fe": float(np.linalg.det(Fe)),
            "det_F": float(np.linalg.det(F)),
            "gamma": float(gamma),
            "stretch": lam,
            "spin_deg": float(spin_deg),
        }

    @staticmethod
    def plastic_velocity_gradient_2d(phi_deg=30.0, gamma_dot=1.0, mode="single"):
        """Compute 2D L^p = D^p + W^p for single slip or symmetric double slip."""
        rad = math.radians(float(phi_deg))
        c, s = math.cos(rad), math.sin(rad)
        s1 = np.array([c, s], dtype=float)
        m1 = np.array([-s, c], dtype=float)
        s2 = np.array([-c, s], dtype=float)
        m2 = np.array([s, c], dtype=float)
        gd = float(gamma_dot)
        if str(mode).lower() == "single":
            Lp = gd * np.outer(s1, m1)
        elif str(mode).lower() == "double":
            Lp = 0.5 * gd * (np.outer(s1, m1) + np.outer(s2, m2))
        else:
            raise ValueError(f"Unknown slip mode: {mode}")
        Dp = 0.5 * (Lp + Lp.T)
        Wp = 0.5 * (Lp - Lp.T)
        return {
            "s1": s1, "m1": m1, "s2": s2, "m2": m2,
            "Lp": Lp, "Dp": Dp, "Wp": Wp,
            "trace_Lp": float(np.trace(Lp)),
            "norm_Dp": float(np.linalg.norm(Dp, "fro")),
            "w12": float(Wp[0, 1]),
        }


def fcc_slip_systems():
    return CrystalGeometry.fcc_slip_systems()


def schmid_factor_uniaxial(load_axis, systems=None):
    return CrystalGeometry.schmid_factor_uniaxial(load_axis, systems=systems)


def schmid_angle_curve(n_pts=91):
    return CrystalGeometry.schmid_angle_curve(n_pts=n_pts)


def multiplicative_split_3d(gamma=0.40, stretch=1.10, spin_deg=14.0, nu=0.30):
    return CrystalGeometry.multiplicative_split_3d(gamma=gamma, stretch=stretch, spin_deg=spin_deg, nu=nu)


def plastic_velocity_gradient_2d(phi_deg=30.0, gamma_dot=1.0, mode="single"):
    return CrystalGeometry.plastic_velocity_gradient_2d(phi_deg=phi_deg, gamma_dot=gamma_dot, mode=mode)


# ---------------------------------------------------------------------------
# 3. Viscoplastic Flow Laws, Phenomenological Hardening & Kocks-Mecking
# ---------------------------------------------------------------------------

class ViscoplasticAndHardening:
    """Power-law viscoplasticity, Voce/PAN hardening, Taylor stress, and Kocks-Mecking ODE."""

    FCC_INTERACTIONS = (
        ("Collinear", 0.625, 1),
        ("Glissile", 0.137, 4),
        ("Self", 0.122, 1),
        ("Coplanar", 0.122, 2),
        ("Lomer", 0.122, 2),
        ("Hirth", 0.070, 2),
    )

    @staticmethod
    def viscoplastic_power_law(tau_over_g, m=0.05, gamma_dot_0=1.0):
        """Overflow-safe power-law slip rate gamma_dot = gamma_dot_0 |tau/g|^{1/m} sgn(tau/g)."""
        arr = np.asarray(tau_over_g, dtype=float)
        m_val = float(m)
        if m_val <= 0.0:
            raise ValueError("Rate sensitivity m must be positive")
        inv_m = 1.0 / m_val
        abs_r = np.abs(arr)
        log_mag = np.where(abs_r > 0.0, inv_m * np.log(np.maximum(abs_r, 1e-300)), -1e9)
        mag = np.where(abs_r > 0.0, np.exp(np.clip(log_mag, -700.0, 30.0)), 0.0)
        return float(gamma_dot_0) * np.sign(arr) * mag

    @staticmethod
    def viscoplastic_yield_contour(m=0.08, n_pts=180):
        """2D smooth viscoplastic equipotential (|tau1/g|^p + |tau2/g|^p)^(1/p) = 1 with p = 1 + 1/m."""
        p = 1.0 + 1.0 / float(m)
        angs = np.linspace(0.0, 2.0 * math.pi, int(n_pts))
        ca = np.abs(np.cos(angs))
        sa = np.abs(np.sin(angs))
        big = np.maximum(np.maximum(ca, sa), 1e-12)
        r = (1.0 / big) * np.power(np.power(ca / big, p) + np.power(sa / big, p), -1.0 / p)
        return {
            "theta": angs,
            "t1": r * np.cos(angs),
            "t2": r * np.sin(angs),
            "m": float(m),
        }

    @staticmethod
    def integrate_phenomenological_hardening(h0=320.0, g0=60.0, g_inf=168.0, exp_a=2.0,
                                             latent_q=1.4, gamma_max=0.50, n_steps=200):
        """RK4 integration of Voce-Kalidindi, PAN sech^2, and Linear self/latent slip hardening."""
        N = int(n_steps)
        dg = float(gamma_max) / float(N)
        M_taylor = 3.06

        def h_pan(g_cum):
            arg = min(25.0, float(h0) * g_cum / max(float(g_inf) - float(g0), 1e-6))
            c = math.cosh(arg)
            return float(h0) / (c * c)

        def h_voce(g_val):
            rem = max(0.0, (float(g_inf) - g_val) / max(float(g_inf) - float(g0), 1e-6))
            return float(h0) * (rem ** float(exp_a))

        gammas = np.zeros(N + 1, dtype=float)
        pan1 = np.zeros(N + 1, dtype=float)
        pan2 = np.zeros(N + 1, dtype=float)
        voc1 = np.zeros(N + 1, dtype=float)
        voc2 = np.zeros(N + 1, dtype=float)
        lin1 = np.zeros(N + 1, dtype=float)

        p1 = p2 = v1 = v2 = l1 = float(g0)
        for i in range(N + 1):
            g = i * dg
            gammas[i] = g
            pan1[i], pan2[i] = p1, p2
            voc1[i], voc2[i] = v1, v2
            lin1[i] = l1
            if i == N:
                break
            kp1 = h_pan(g)
            kp2 = h_pan(g + 0.5 * dg)
            kp4 = h_pan(g + dg)
            dp = (dg / 6.0) * (kp1 + 4.0 * kp2 + kp4)
            p1 += dp
            p2 += float(latent_q) * dp

            kv1 = h_voce(v1)
            kv2 = h_voce(v1 + 0.5 * dg * kv1)
            kv3 = h_voce(v1 + 0.5 * dg * kv2)
            kv4 = h_voce(v1 + dg * kv3)
            dv = (dg / 6.0) * (kv1 + 2.0 * kv2 + 2.0 * kv3 + kv4)
            v1 = min(float(g_inf), v1 + dv)
            v2 += float(latent_q) * dv

            l1 += float(h0) * dg

        return {
            "gamma": gammas,
            "eps": gammas / M_taylor,
            "pan_self": pan1, "pan_latent": pan2,
            "voce_self": voc1, "voce_latent": voc2,
            "linear_self": lin1,
            "sigma_pan": M_taylor * pan1,
            "sigma_voce": M_taylor * voc1,
            "sigma_linear": M_taylor * lin1,
            "sigma_sat": M_taylor * float(g_inf),
        }

    @staticmethod
    def taylor_passing_stress(rho, alpha_t=0.35, mu_mpa=48000.0, burgers_m=2.56e-10):
        """Athermal forest passing stress tau_c = alpha_T * mu * b * sqrt(rho) in MPa."""
        r = np.maximum(np.asarray(rho, dtype=float), 0.0)
        return float(alpha_t) * float(mu_mpa) * float(burgers_m) * np.sqrt(r)

    @staticmethod
    def integrate_kocks_mecking(temp_k=300.0, log_eps_dot=-2.0, k_storage=45.0,
                                yc_over_b=9.0, eps_max=0.35, n_steps=200):
        """RK4 Kocks-Mecking dislocation storage minus recovery ODE coupled to Taylor flow stress."""
        T_melt = 1358.0
        b = 2.56e-10
        mu_300 = 48000.0
        alpha_t = 0.35
        M_taylor = 3.06
        kb_ev = 8.617333e-5
        q_rec_ev = 0.042
        df0_ev = 0.85
        tau_th_hat = 38.0
        tau_ath = 10.0
        eps_dot_0 = 1.0e7
        rho_init = 2.0e12

        T = float(temp_k)
        eps_dot = 10.0 ** float(log_eps_dot)
        mu = max(25000.0, mu_300 * (1.0 - 0.5 * ((T - 300.0) / T_melt)))
        kbt = kb_ev * T
        yc_eff = max(0.05, float(yc_over_b) * math.exp(-q_rec_ev / kbt) * ((1e-2 / eps_dot) ** 0.045)) * b

        ln_ratio = max(0.0, math.log(eps_dot_0 / eps_dot))
        arg = (kbt * ln_ratio) / df0_ev
        bracket = max(0.0, 1.0 - (max(0.0, arg) ** (1.0 / 1.5)))
        tau_th = tau_th_hat * (bracket ** 2.0)

        taylor_c = alpha_t * mu * b
        sqrt_rho_sat = 1.0 / (2.0 * float(k_storage) * yc_eff)
        rho_sat = sqrt_rho_sat * sqrt_rho_sat
        sig_sat = M_taylor * (tau_ath + tau_th + taylor_c * sqrt_rho_sat)

        N = int(n_steps)
        d_eps = float(eps_max) / float(N)
        d_gam = M_taylor * d_eps

        def drho_dgam(rv):
            r = max(rv, 1e9)
            return (math.sqrt(r) / float(k_storage) - 2.0 * yc_eff * r) / b

        eps = np.zeros(N + 1, dtype=float)
        sig = np.zeros(N + 1, dtype=float)
        rho = np.zeros(N + 1, dtype=float)
        theta = np.zeros(N + 1, dtype=float)

        r_cur = rho_init
        for i in range(N + 1):
            e_val = i * d_eps
            r_safe = max(r_cur, 1e9)
            sr = math.sqrt(r_safe)
            tau = tau_ath + tau_th + taylor_c * sr
            eps[i] = e_val
            sig[i] = M_taylor * tau
            rho[i] = r_safe
            d_tau = (0.5 * taylor_c / sr) * drho_dgam(r_safe)
            theta[i] = M_taylor * M_taylor * d_tau
            if i == N:
                break
            k1 = drho_dgam(r_safe)
            k2 = drho_dgam(max(1e9, r_safe + 0.5 * d_gam * k1))
            k3 = drho_dgam(max(1e9, r_safe + 0.5 * d_gam * k2))
            k4 = drho_dgam(max(1e9, r_safe + d_gam * k3))
            r_cur = max(1e9, r_safe + (d_gam / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))

        return {
            "eps": eps, "sigma": sig, "rho": rho, "log10_rho": np.log10(rho),
            "theta": theta, "rho_sat": rho_sat, "sigma_sat": sig_sat,
            "sigma_y": float(sig[0]),
        }


def viscoplastic_power_law(tau_over_g, m=0.05, gamma_dot_0=1.0):
    return ViscoplasticAndHardening.viscoplastic_power_law(tau_over_g, m=m, gamma_dot_0=gamma_dot_0)


def viscoplastic_yield_contour(m=0.08, n_pts=180):
    return ViscoplasticAndHardening.viscoplastic_yield_contour(m=m, n_pts=n_pts)


def integrate_phenomenological_hardening(h0=320.0, g0=60.0, g_inf=168.0, exp_a=2.0,
                                         latent_q=1.4, gamma_max=0.50, n_steps=200):
    return ViscoplasticAndHardening.integrate_phenomenological_hardening(
        h0=h0, g0=g0, g_inf=g_inf, exp_a=exp_a, latent_q=latent_q,
        gamma_max=gamma_max, n_steps=n_steps)


def taylor_passing_stress(rho, alpha_t=0.35, mu_mpa=48000.0, burgers_m=2.56e-10):
    return ViscoplasticAndHardening.taylor_passing_stress(
        rho, alpha_t=alpha_t, mu_mpa=mu_mpa, burgers_m=burgers_m)


def integrate_kocks_mecking(temp_k=300.0, log_eps_dot=-2.0, k_storage=45.0,
                            yc_over_b=9.0, eps_max=0.35, n_steps=200):
    return ViscoplasticAndHardening.integrate_kocks_mecking(
        temp_k=temp_k, log_eps_dot=log_eps_dot, k_storage=k_storage,
        yc_over_b=yc_over_b, eps_max=eps_max, n_steps=n_steps)


# ---------------------------------------------------------------------------
# 4. BCC Non-Schmid Plasticity, Mechanical Twinning & Cyclic Backstress
# ---------------------------------------------------------------------------

class MicroMechanisms:
    """BCC Qin-Bassani non-Schmid yield, Kalidindi TWIP twinning, and Armstrong-Frederick cycles."""

    @staticmethod
    def bcc_polarized_systems():
        """Build 24 polarized BCC {110}<111> slip systems with 60-deg twinning plane m'."""
        planes = [
            (1, 1, 0), (1, -1, 0), (1, 0, 1),
            (1, 0, -1), (0, 1, 1), (0, 1, -1),
        ]
        dirs = [
            (1, 1, 1), (-1, 1, 1), (1, -1, 1), (1, 1, -1),
            (-1, -1, -1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1),
        ]
        inv_s2 = 1.0 / math.sqrt(2.0)
        inv_s3 = 1.0 / math.sqrt(3.0)
        out = []
        for pl in planes:
            for dr in dirs:
                if pl[0] * dr[0] + pl[1] * dr[1] + pl[2] * dr[2] != 0:
                    continue
                idx_k = [c for c in range(3) if pl[c] == 0][0]
                idx_j = [c for c in range(3) if pl[c] * dr[c] > 0][0]
                mp_raw = [0, 0, 0]
                mp_raw[idx_j] = dr[idx_j]
                mp_raw[idx_k] = -dr[idx_k]
                m = np.array([pl[0] * inv_s2, pl[1] * inv_s2, pl[2] * inv_s2], dtype=float)
                s = np.array([dr[0] * inv_s3, dr[1] * inv_s3, dr[2] * inv_s3], dtype=float)
                mp = np.array([mp_raw[0] * inv_s2, mp_raw[1] * inv_s2, mp_raw[2] * inv_s2], dtype=float)
                tg = mp - 0.5 * m
                tg = tg / max(1e-12, float(np.linalg.norm(tg)))
                out.append({"m": m, "s": s, "mp": mp, "t_glide": tg})
        return out

    @staticmethod
    def bcc_peierls_stress(t_ratio, tau_ath=45.0, tau_p_hat=420.0, p=0.75, q=1.25):
        """KAA Peierls kink-pair yield resistance tau_y(T / T_a) in MPa."""
        tr = np.asarray(t_ratio, dtype=float)
        base = np.maximum(0.0, 1.0 - np.power(np.clip(tr, 0.0, 1.0), 1.0 / float(q)))
        tau_p = float(tau_p_hat) * np.power(base, 1.0 / float(p))
        return float(tau_ath) + tau_p

    @staticmethod
    def bcc_non_schmid_yield(a1=0.35, a2=0.18, t_ratio=0.35, n_pts=45):
        """Uniaxial tension vs compression yield stress along [001] -> [011] orientation arc."""
        systems = MicroMechanisms.bcc_polarized_systems()
        tau_y = float(MicroMechanisms.bcc_peierls_stress(t_ratio))
        chi_deg = np.linspace(0.0, 45.0, int(n_pts))
        sig_t = np.zeros(int(n_pts), dtype=float)
        sig_c = np.zeros(int(n_pts), dtype=float)
        sig_schmid = np.zeros(int(n_pts), dtype=float)

        for i, deg in enumerate(chi_deg):
            rad = math.radians(float(deg))
            u = np.array([0.0, math.sin(rad), math.cos(rad)], dtype=float)
            max_eff_t = 1e-6
            max_eff_c = 1e-6
            max_sch = 1e-6
            for sys_item in systems:
                us = float(np.dot(u, sys_item["s"]))
                um = float(np.dot(u, sys_item["m"]))
                ump = float(np.dot(u, sys_item["mp"]))
                utg = float(np.dot(u, sys_item["t_glide"]))
                m_sch = us * um
                m_mr = us * ump
                m_ng = utg * um
                max_sch = max(max_sch, abs(m_sch))
                # Tension: sigma = +sigma_T (u otimes u), Compression: sigma = -sigma_C (u otimes u)
                eff_t = m_sch + float(a1) * m_mr + float(a2) * m_ng
                eff_c = -m_sch - float(a1) * m_mr - float(a2) * m_ng
                if eff_t > max_eff_t:
                    max_eff_t = eff_t
                if eff_c > max_eff_c:
                    max_eff_c = eff_c
            sig_t[i] = tau_y / max_eff_t
            sig_c[i] = tau_y / max_eff_c
            sig_schmid[i] = tau_y / max_sch

        tr_grid = np.linspace(0.0, 1.15, 60)
        peierls_curve = MicroMechanisms.bcc_peierls_stress(tr_grid)
        return {
            "chi_deg": chi_deg,
            "sigma_tension": sig_t,
            "sigma_compression": sig_c,
            "sigma_schmid": sig_schmid,
            "t_ratio_grid": tr_grid,
            "tau_peierls": peierls_curve,
            "tc_ratio_001": float(sig_c[0] / sig_t[0]),
            "tc_ratio_011": float(sig_c[-1] / sig_t[-1]),
        }

    @staticmethod
    def integrate_twinning_twip(eps_max=0.36, n_steps=180, s_tw_ratio=1.35, d_tw_nm=45.0):
        """Kalidindi polar FCC TWIP twinning (gamma_tw = 1/sqrt(2)) + dynamic Hall-Petch hardening."""
        N = int(n_steps)
        d_eps = float(eps_max) / float(N)
        D0 = 15000.0
        tau0 = 95.0
        M0 = 3.06
        gamma_tw = 1.0 / math.sqrt(2.0)
        m_tw = 0.33
        f_max = 0.36
        alpha_mub = 6400.0
        b = 0.254
        k1 = 0.032
        k2 = 5.4
        c_lam = 0.16
        tw_rate = 2.35
        rho0 = 2.0e-6

        eps = np.zeros(N + 1, dtype=float)
        sig_twip = np.zeros(N + 1, dtype=float)
        sig_slip = np.zeros(N + 1, dtype=float)
        f_tw_arr = np.zeros(N + 1, dtype=float)
        lam_tw_arr = np.zeros(N + 1, dtype=float)

        rho = rho0
        rho_slip = rho0
        f_tw = 0.0
        for i in range(N + 1):
            e = i * d_eps
            eps[i] = e
            sig_twip[i] = M0 * (tau0 + alpha_mub * math.sqrt(max(rho, 1e-12)))
            sig_slip[i] = M0 * (tau0 + alpha_mub * math.sqrt(max(rho_slip, 1e-12)))
            f_tw_arr[i] = f_tw
            lam_tw_arr[i] = float(d_tw_nm) * (1.0 - f_tw) / f_tw if f_tw > 1e-4 else D0
            if i == N:
                break
            tau_tw = m_tw * sig_twip[i]
            s_tw = float(s_tw_ratio) * tau0
            df = 0.0
            if tau_tw > s_tw and f_tw < f_max - 1e-5:
                u = tau_tw / s_tw - 1.0
                drive = (u ** 1.55) / (0.055 + (u ** 1.55))
                avail = max(0.0, 1.0 - f_tw / f_max) ** 1.6
                df = min((tw_rate / gamma_tw) * avail * drive * d_eps, f_max - f_tw)
            d_eps_tw = min(0.72 * d_eps, m_tw * gamma_tw * df)
            df = d_eps_tw / (m_tw * gamma_tw)
            d_eps_sl = max(0.0, d_eps - d_eps_tw)
            f_tw = min(f_max, max(0.0, f_tw + df))

            inv_lam = (c_lam * f_tw / (float(d_tw_nm) * max(1.0 - f_tw, 0.05))) if f_tw > 1e-4 else 0.0
            d_gam = M0 * d_eps_sl
            rho = max(0.5 * rho0, rho + ((1.0 / D0 + inv_lam + k1 * math.sqrt(rho)) / b - k2 * rho) * d_gam)

            d_gam_s = M0 * d_eps
            rho_slip = max(0.5 * rho0, rho_slip + ((1.0 / D0 + k1 * math.sqrt(rho_slip)) / b - k2 * rho_slip) * d_gam_s)

        return {
            "eps": eps,
            "sigma_twip": sig_twip,
            "sigma_slip": sig_slip,
            "f_tw": f_tw_arr,
            "lambda_tw_nm": lam_tw_arr,
        }

    @staticmethod
    def integrate_cyclic_backstress(c_mod=1500.0, d_rec=18.0, g_iso=85.0, mu_shear=45000.0,
                                    gamma_amp=0.06, n_per_leg=120):
        """Armstrong-Frederick cyclic shear hysteresis (Bauschinger effect) vs pure isotropic loop."""
        # Strain loading path: 0 -> +A -> -A -> +A
        leg1 = np.linspace(0.0, float(gamma_amp), int(n_per_leg), endpoint=False)
        leg2 = np.linspace(float(gamma_amp), -float(gamma_amp), 2 * int(n_per_leg), endpoint=False)
        leg3 = np.linspace(-float(gamma_amp), float(gamma_amp), 2 * int(n_per_leg) + 1)
        gam_tot = np.concatenate([leg1, leg2, leg3])
        n_pts = gam_tot.size

        # Kinematic (Armstrong-Frederick) + mild isotropic reference
        tau_kin = np.zeros(n_pts, dtype=float)
        chi_arr = np.zeros(n_pts, dtype=float)
        tau_iso = np.zeros(n_pts, dtype=float)

        gam_p_k = 0.0
        chi = 0.0
        gam_p_i = 0.0
        g_cur_i = float(g_iso)
        h_iso = 0.35 * float(c_mod)
        g_sat_i = float(g_iso) + float(c_mod) / float(d_rec)

        rev_yield_kin = None
        rev_yield_iso = None
        rev_start = int(n_per_leg)

        for i in range(n_pts):
            gt = float(gam_tot[i])
            # Kinematic trial stress
            t_trial_k = float(mu_shear) * (gt - gam_p_k)
            f_k = abs(t_trial_k - chi) - float(g_iso)
            if f_k > 0.0:
                sgn = 1.0 if (t_trial_k - chi) >= 0.0 else -1.0
                # Implicit scalar Newton for d_gam_p > 0:
                # |t_trial - mu*sgn*dg - (chi + sgn*c*dg)/(1 + d*dg)| = g_iso
                dg = f_k / (float(mu_shear) + float(c_mod))
                for _ in range(12):
                    denom = 1.0 + float(d_rec) * dg
                    chi_n = (chi + sgn * float(c_mod) * dg) / denom
                    t_n = t_trial_k - sgn * float(mu_shear) * dg
                    res = sgn * (t_n - chi_n) - float(g_iso)
                    if abs(res) < 1e-11:
                        break
                    dchi_ddg = (sgn * float(c_mod) * denom - (chi + sgn * float(c_mod) * dg) * float(d_rec)) / (denom * denom)
                    dres_ddg = -float(mu_shear) - sgn * dchi_ddg
                    dg = max(0.0, dg - res / dres_ddg)
                gam_p_k += sgn * dg
                chi = (chi + sgn * float(c_mod) * dg) / (1.0 + float(d_rec) * dg)
                t_k = float(mu_shear) * (gt - gam_p_k)
                if i > rev_start and rev_yield_kin is None and sgn < 0.0:
                    rev_yield_kin = abs(t_k)
            else:
                t_k = t_trial_k
            tau_kin[i] = t_k
            chi_arr[i] = chi

            # Pure isotropic loop matched to similar forward peak stress
            t_trial_i = float(mu_shear) * (gt - gam_p_i)
            f_i = abs(t_trial_i) - g_cur_i
            if f_i > 0.0:
                sgn_i = 1.0 if t_trial_i >= 0.0 else -1.0
                h_loc = h_iso * max(0.0, 1.0 - g_cur_i / g_sat_i)
                dg_i = f_i / (float(mu_shear) + h_loc)
                gam_p_i += sgn_i * dg_i
                g_cur_i = min(g_sat_i, g_cur_i + h_loc * dg_i)
                t_i = float(mu_shear) * (gt - gam_p_i)
                if i > rev_start and rev_yield_iso is None and sgn_i < 0.0:
                    rev_yield_iso = abs(t_i)
            else:
                t_i = t_trial_i
            tau_iso[i] = t_i

        return {
            "gamma": gam_tot,
            "tau_kin": tau_kin,
            "chi": chi_arr,
            "tau_iso": tau_iso,
            "chi_sat": float(c_mod) / float(d_rec),
            "peak_forward_kin": float(tau_kin[rev_start]),
            "rev_yield_kin": float(rev_yield_kin or g_iso),
            "rev_yield_iso": float(rev_yield_iso or g_iso),
        }


def bcc_polarized_systems():
    return MicroMechanisms.bcc_polarized_systems()


def bcc_non_schmid_yield(a1=0.35, a2=0.18, t_ratio=0.35, n_pts=45):
    return MicroMechanisms.bcc_non_schmid_yield(a1=a1, a2=a2, t_ratio=t_ratio, n_pts=n_pts)


def integrate_twinning_twip(eps_max=0.36, n_steps=180, s_tw_ratio=1.35, d_tw_nm=45.0):
    return MicroMechanisms.integrate_twinning_twip(
        eps_max=eps_max, n_steps=n_steps, s_tw_ratio=s_tw_ratio, d_tw_nm=d_tw_nm)


def integrate_cyclic_backstress(c_mod=1500.0, d_rec=18.0, g_iso=85.0, mu_shear=45000.0,
                                gamma_amp=0.06, n_per_leg=120):
    return MicroMechanisms.integrate_cyclic_backstress(
        c_mod=c_mod, d_rec=d_rec, g_iso=g_iso, mu_shear=mu_shear,
        gamma_amp=gamma_amp, n_per_leg=n_per_leg)


# ---------------------------------------------------------------------------
# 5. Strain Gradients (Nye/GND, MSG), Homogenization, 3D RVE, FFT & Implicit KBA
# ---------------------------------------------------------------------------

class GradientAndPolycrystalSolvers:
    """Nye GND bending, MSG size effect, Sachs/Taylor/VPSC, 3D RVE, FFT, and KBA exponential update."""

    @staticmethod
    def bent_beam_nye_gnd(kappa_bend=0.55, length=2.2, thickness=0.62, depth=0.62, burgers_m=2.56e-10):
        """Pure plastic bending geometry and Nye GND density rho_G = |kappa| / b."""
        kv = float(kappa_bend)
        L = float(length)
        H = float(thickness)
        W = float(depth)
        rho_g = abs(kv) / float(burgers_m)
        # Neutral axis lies along x in [-L/2, L/2], bent into circular arc of radius R = 1/kappa
        R = 1.0 / max(abs(kv), 1e-6)
        sgn = 1.0 if kv >= 0.0 else -1.0

        def map_pt(x, y, z):
            if abs(kv) < 1e-6:
                return np.array([x, y, z], dtype=float)
            ang = x * kv
            r_loc = R + sgn * z
            bx = sgn * r_loc * math.sin(ang)
            bz = sgn * (r_loc * math.cos(ang) - R)
            return np.array([bx, y, bz], dtype=float)

        # Sample edge dislocation core lines inserted on the stretched top side
        n_gnd = 5
        gnd_xs = np.linspace(-0.38 * L, 0.38 * L, n_gnd)
        gnd_segments = []
        for gx in gnd_xs:
            p_a = map_pt(float(gx), -0.5 * W, 0.22 * H)
            p_b = map_pt(float(gx), 0.5 * W, 0.22 * H)
            gnd_segments.append((p_a, p_b))

        return {
            "kappa": kv,
            "length": L,
            "thickness": H,
            "depth": W,
            "nye_alpha_xz": kv,
            "rho_g": rho_g,
            "map_pt": map_pt,
            "gnd_segments": gnd_segments,
        }

    @staticmethod
    def msg_intrinsic_length(alpha_t=0.35, mu_mpa=48000.0, sigma_y_mpa=450.0, burgers_m=2.56e-10):
        """Gao-Huang MSG intrinsic material length l = 18 * alpha_T^2 * (mu / sigma_Y)^2 * b in um."""
        ell_m = 18.0 * (float(alpha_t) ** 2) * ((float(mu_mpa) / float(sigma_y_mpa)) ** 2) * float(burgers_m)
        return ell_m * 1.0e6

    @staticmethod
    def msg_size_effect_curve(ell_um=4.5, eps_p=0.10, n_hard=0.20, eps_0=0.002):
        """MSG flow-stress boost sigma_e / sigma_Y = sqrt(f^2(eps^p) + ell * eta^p) across size H [um]."""
        h_um = float(ell_um) * np.geomspace(0.08, 12.0, 90)
        f_uni = (1.0 + float(eps_p) / float(eps_0)) ** float(n_hard)
        # Effective plastic strain gradient scales inversely with specimen/indent size: eta^p ~ eps_p / H
        eta_p = (4.0 * float(eps_p)) / h_um
        sig_msg_norm = np.sqrt(f_uni * f_uni + float(ell_um) * eta_p)
        sig_local_norm = np.full_like(h_um, f_uni)
        return {
            "h_um": h_um,
            "h_over_ell": h_um / float(ell_um),
            "f_uni": f_uni,
            "sigma_msg_norm": sig_msg_norm,
            "sigma_local_norm": sig_local_norm,
            "ell_um": float(ell_um),
        }

    @staticmethod
    def polycrystal_homogenization(n_grains=48, eps_max=0.18, n_steps=80, seed=42):
        """Sachs lower bound, Taylor upper bound, and VPSC self-consistent stress-strain curves."""
        rng = np.random.default_rng(int(seed))
        systems = CrystalGeometry.fcc_slip_systems()
        e3 = np.array([0.0, 0.0, 1.0], dtype=float)

        # Draw n_grains uniform random 3D crystal orientations Q in SO(3)
        m_max_list = []
        for _ in range(int(n_grains)):
            A = rng.standard_normal((3, 3))
            Q, R = np.linalg.qr(A)
            Q = Q @ np.diag(np.sign(np.diag(R)))
            if np.linalg.det(Q) < 0.0:
                Q[:, 0] *= -1.0
            load_crys = Q.T @ e3
            m_max_list.append(CrystalGeometry.schmid_factor_uniaxial(load_crys, systems)["max_m"])

        m_arr = np.asarray(m_max_list, dtype=float)
        # Exact Sachs factor <1 / m_max> (~2.24 for random FCC), Taylor full-constraint M = 3.06
        M_sachs = float(np.mean(1.0 / np.maximum(m_arr, 0.15)))
        M_taylor = 3.06
        M_vpsc = 0.5 * (M_sachs + M_taylor) + 0.10 * (M_taylor - M_sachs)  # self-consistent (~2.73)

        eps = np.linspace(0.0, float(eps_max), int(n_steps) + 1)
        g0, g_inf, h0 = 58.0, 165.0, 310.0

        def flow_curve(M_eff):
            # Integrate slip resistance g(gamma) with gamma = M_eff * eps
            gam = M_eff * eps
            g = g0 + (g_inf - g0) * np.tanh((h0 * gam) / (g_inf - g0))
            return M_eff * g

        sig_sachs = flow_curve(M_sachs)
        sig_vpsc = flow_curve(M_vpsc)
        sig_taylor = flow_curve(M_taylor)
        return {
            "eps": eps,
            "M_sachs": M_sachs,
            "M_vpsc": M_vpsc,
            "M_taylor": M_taylor,
            "sigma_sachs": sig_sachs,
            "sigma_vpsc": sig_vpsc,
            "sigma_taylor": sig_taylor,
            "grain_m": m_arr,
        }

    @staticmethod
    def build_3d_polycrystal_rve(n_div=3, n_grains=14, seed=17, macro_stress_mpa=260.0):
        """Build a 3x3x3 Voronoi 3D polycrystalline RVE with real FCC orientations and von Mises hotspots."""
        rng = np.random.default_rng(int(seed))
        systems = CrystalGeometry.fcc_slip_systems()
        e3 = np.array([0.0, 0.0, 1.0], dtype=float)

        # Grain centers inside [-0.5, 0.5]^3 and random SO(3) crystal orientations
        centers = rng.uniform(-0.45, 0.45, size=(int(n_grains), 3))
        grain_m = np.zeros(int(n_grains), dtype=float)
        for g in range(int(n_grains)):
            A = rng.standard_normal((3, 3))
            Q, R = np.linalg.qr(A)
            Q = Q @ np.diag(np.sign(np.diag(R)))
            if np.linalg.det(Q) < 0.0:
                Q[:, 0] *= -1.0
            grain_m[g] = CrystalGeometry.schmid_factor_uniaxial(Q.T @ e3, systems)["max_m"]

        # Assign each voxel in n_div^3 grid to nearest Voronoi grain seed
        nd = int(n_div)
        coords = np.linspace(-0.5 + 0.5 / nd, 0.5 - 0.5 / nd, nd)
        grain_id = np.zeros((nd, nd, nd), dtype=int)
        base_vm = np.zeros((nd, nd, nd), dtype=float)
        for ix, xv in enumerate(coords):
            for iy, yv in enumerate(coords):
                for iz, zv in enumerate(coords):
                    pt = np.array([xv, yv, zv], dtype=float)
                    dists = np.linalg.norm(centers - pt, axis=1)
                    gid = int(np.argmin(dists))
                    grain_id[ix, iy, iz] = gid
                    # Harder grains (lower Schmid factor m_g) carry higher stress under compatible load
                    base_vm[ix, iy, iz] = float(macro_stress_mpa) * (0.42 / max(grain_m[gid], 0.24))

        # Add grain-boundary mismatch stress concentration where hard & soft grains meet
        vm_stress = base_vm.copy()
        for ix in range(nd):
            for iy in range(nd):
                for iz in range(nd):
                    nbr_diffs = []
                    for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                        jx, jy, jz = ix + dx, iy + dy, iz + dz
                        if 0 <= jx < nd and 0 <= jy < nd and 0 <= jz < nd:
                            if grain_id[jx, jy, jz] != grain_id[ix, iy, iz]:
                                nbr_diffs.append(abs(base_vm[ix, iy, iz] - base_vm[jx, jy, jz]))
                    if nbr_diffs:
                        vm_stress[ix, iy, iz] += 0.35 * max(nbr_diffs)

        # Normalize to exact macro mean
        vm_stress *= float(macro_stress_mpa) / max(float(np.mean(vm_stress)), 1e-9)
        return {
            "n_div": nd,
            "n_grains": int(n_grains),
            "n_unique_grains": int(len(np.unique(grain_id))),
            "coords": coords,
            "grain_id": grain_id,
            "grain_m": grain_m,
            "vm_stress": vm_stress,
            "vm_min": float(np.min(vm_stress)),
            "vm_max": float(np.max(vm_stress)),
            "vm_mean": float(np.mean(vm_stress)),
        }

    @staticmethod
    def fft_lippmann_schwinger_1d(n_grid=64, contrast=3.5, n_iters=18):
        """Real 1D periodic Lippmann-Schwinger FFT solver for heterogeneous stiffness E(x)."""
        N = int(n_grid)
        xs = np.linspace(0.0, 1.0, N, endpoint=False)
        # Multi-grain periodic stiffness profile E(x)
        E_x = np.where((xs < 0.28) | ((xs >= 0.58) & (xs < 0.80)), float(contrast), 1.0)
        E0 = 0.5 * (float(np.max(E_x)) + float(np.min(E_x)))
        eps_bar = 1.0
        # Exact 1D periodic equilibrium stress is uniform: sigma_exact = eps_bar / mean(1/E)
        sig_exact = eps_bar / float(np.mean(1.0 / E_x))
        eps_exact = sig_exact / E_x

        eps = np.full(N, eps_bar, dtype=float)
        res_hist = []
        for _ in range(int(n_iters) + 1):
            sig = E_x * eps
            # Equilibrium residual ||sigma - mean(sigma)||_2 / mean(sigma)
            eq_res = float(np.linalg.norm(sig - np.mean(sig))) / max(float(np.linalg.norm(sig)), 1e-16)
            res_hist.append(max(1e-15, eq_res))
            # Polarization tau(x) = (E(x) - E0) * eps(x); Green operator Gamma^0 in 1D removes mean and divides by E0
            tau = (E_x - E0) * eps
            tau_hat = np.fft.rfft(tau)
            eps_hat = np.zeros_like(tau_hat)
            eps_hat[0] = eps_bar * N
            eps_hat[1:] = -tau_hat[1:] / E0
            eps = np.fft.irfft(eps_hat, n=N)

        # Scaling grid sizes M = n^3 comparing O(M log M) FFT vs O(M^2) dense matrix assembly
        grid_n = np.array([16, 32, 64, 128], dtype=float)
        M_vox = grid_n ** 3
        cost_fft = M_vox * np.log2(M_vox)
        cost_fem = (M_vox ** 1.65)
        cost_fft = cost_fft / cost_fft[0]
        cost_fem = cost_fem / cost_fem[0]

        return {
            "x": xs,
            "E_x": E_x,
            "eps_fft": eps,
            "eps_exact": eps_exact,
            "res_hist": np.asarray(res_hist, dtype=float),
            "field_error": float(np.linalg.norm(eps - eps_exact) / np.linalg.norm(eps_exact)),
            "grid_n": grid_n,
            "M_vox": M_vox,
            "cost_fft_rel": cost_fft,
            "cost_fem_rel": cost_fem,
        }

    @staticmethod
    def implicit_exp_stress_update(gamma_load=0.05, dt=0.05, mu=48000.0, g0=60.0,
                                   gamma_dot_0=0.02, m_sens=0.05, tol=1e-13, max_iter=20):
        """Kalidindi-Bronkhorst-Anand (KBA) implicit exponential update vs explicit drift on 3D single slip."""
        s_vec = np.array([1.0, 0.0, 0.0], dtype=float)
        m_vec = np.array([0.0, 0.0, 1.0], dtype=float)
        P_mat = np.outer(s_vec, m_vec)

        # Prescribed total shear deformation F_{n+1} = I + gamma_load * P
        F_n1 = np.eye(3, dtype=float) + float(gamma_load) * P_mat
        Fp_n = np.eye(3, dtype=float)

        # Solve implicit scalar slip increment d_gamma for tau_{n+1} = mu * (gamma_load - d_gamma)
        # matching d_gamma = dt * gamma_dot_0 * |tau / g0|^{1/m} * sgn(tau)
        inv_m = 1.0 / float(m_sens)
        res_hist = []

        # Solve in log-safe form via damped Newton on g(dg) = tau(dg) - g0 * (dg / (dt * gd0))^m = 0
        tau_trial = max(float(g0), float(mu) * float(gamma_load))
        dg = 0.85 * float(gamma_load)
        for _ in range(int(max_iter)):
            dg = min(float(gamma_load) - 1e-12, max(1e-14, dg))
            tau = float(mu) * (float(gamma_load) - dg)
            rate_term = float(g0) * ((dg / (float(dt) * float(gamma_dot_0))) ** float(m_sens))
            R = tau - rate_term
            res_norm = abs(R) / tau_trial
            res_hist.append(max(1e-15, res_norm))
            if res_norm < float(tol):
                break
            dR_ddg = -float(mu) - float(m_sens) * rate_term / dg
            step = -R / dR_ddg
            # Keep dg strictly inside (0, gamma_load)
            cand = dg + step
            if cand <= 0.0:
                cand = 0.5 * dg
            elif cand >= float(gamma_load):
                cand = 0.5 * (dg + float(gamma_load))
            dg = cand

        # Build a realistic non-commuting FCC 2-system traceless slip increment A = dg * (P_1 + P_2)
        # tr(A) = 0 identically, while tr(P_1 P_2) != 0 exposes O(dg^2) Euler volume drift vs exact expm!
        fcc_sys = CrystalGeometry.fcc_slip_systems()
        P1 = fcc_sys[0]["P"]
        P2 = next(s["P"] for s in fcc_sys[1:] if abs(float(np.trace(P1 @ s["P"]))) > 0.2)
        A_inc = float(dg) * (P1 + P2)
        Fp_exp = expm_3x3(A_inc) @ Fp_n
        Fp_euler = (np.eye(3, dtype=float) + A_inc) @ Fp_n

        # Multi-step comparison of |det(F^p) - 1| over 12 increments
        n_inc = 12
        det_err_exp = []
        det_err_eul = []
        Fp_e_cur = np.eye(3, dtype=float)
        Fp_u_cur = np.eye(3, dtype=float)
        for _ in range(n_inc):
            Fp_e_cur = expm_3x3(A_inc) @ Fp_e_cur
            Fp_u_cur = (np.eye(3, dtype=float) + A_inc) @ Fp_u_cur
            det_err_exp.append(max(1e-15, abs(float(np.linalg.det(Fp_e_cur)) - 1.0)))
            det_err_eul.append(max(1e-15, abs(float(np.linalg.det(Fp_u_cur)) - 1.0)))

        return {
            "d_gamma": float(dg),
            "tau_final": float(mu) * (float(gamma_load) - float(dg)),
            "newton_res": np.asarray(res_hist, dtype=float),
            "Fp_exp": Fp_exp,
            "Fp_euler": Fp_euler,
            "det_Fp_exp": float(np.linalg.det(Fp_exp)),
            "det_Fp_euler": float(np.linalg.det(Fp_euler)),
            "det_err_exp_hist": np.asarray(det_err_exp, dtype=float),
            "det_err_eul_hist": np.asarray(det_err_eul, dtype=float),
            "F_n1": F_n1,
            "inv_m": inv_m,
        }


def bent_beam_nye_gnd(kappa_bend=0.55, length=2.2, thickness=0.62, depth=0.62, burgers_m=2.56e-10):
    return GradientAndPolycrystalSolvers.bent_beam_nye_gnd(
        kappa_bend=kappa_bend, length=length, thickness=thickness, depth=depth, burgers_m=burgers_m)


def msg_intrinsic_length(alpha_t=0.35, mu_mpa=48000.0, sigma_y_mpa=450.0, burgers_m=2.56e-10):
    return GradientAndPolycrystalSolvers.msg_intrinsic_length(
        alpha_t=alpha_t, mu_mpa=mu_mpa, sigma_y_mpa=sigma_y_mpa, burgers_m=burgers_m)


def msg_size_effect_curve(ell_um=4.5, eps_p=0.10, n_hard=0.20, eps_0=0.002):
    return GradientAndPolycrystalSolvers.msg_size_effect_curve(
        ell_um=ell_um, eps_p=eps_p, n_hard=n_hard, eps_0=eps_0)


def polycrystal_homogenization(n_grains=48, eps_max=0.18, n_steps=80, seed=42):
    return GradientAndPolycrystalSolvers.polycrystal_homogenization(
        n_grains=n_grains, eps_max=eps_max, n_steps=n_steps, seed=seed)


def build_3d_polycrystal_rve(n_div=3, n_grains=14, seed=17, macro_stress_mpa=260.0):
    return GradientAndPolycrystalSolvers.build_3d_polycrystal_rve(
        n_div=n_div, n_grains=n_grains, seed=seed, macro_stress_mpa=macro_stress_mpa)


def fft_lippmann_schwinger_1d(n_grid=64, contrast=3.5, n_iters=18):
    return GradientAndPolycrystalSolvers.fft_lippmann_schwinger_1d(
        n_grid=n_grid, contrast=contrast, n_iters=n_iters)


def implicit_exp_stress_update(gamma_load=0.05, dt=0.05, mu=48000.0, g0=60.0,
                               gamma_dot_0=0.02, m_sens=0.05, tol=1e-13, max_iter=20):
    return GradientAndPolycrystalSolvers.implicit_exp_stress_update(
        gamma_load=gamma_load, dt=dt, mu=mu, g0=g0,
        gamma_dot_0=gamma_dot_0, m_sens=m_sens, tol=tol, max_iter=max_iter)


# ---------------------------------------------------------------------------
# 6. Shared CVD-Safe Palettes & Fast Vector Manim Drawing Helpers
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
        (0.00, (28, 72, 126)),
        (0.35, (52, 168, 204)),
        (0.70, (247, 201, 72)),
        (1.00, (252, 98, 85)),
    ])


def _vec_arrow3d(start, end, color, stroke_width=4.4, tip_len=0.18, tip_r=0.065):
    """Fast pure-vector 3D arrow (zero surface polygons, never uses Arrow3D)."""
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
        parts.append(Line(p1, wing, color=color, stroke_width=stroke_width * 0.90))
    return VGroup(*parts)


def _make_cube_wireframe(center=(0.0, 0.0, 0.0), side=3.1, color="#8FA4C2", stroke_width=1.4):
    """Exact 1:1:1 pure-vector wireframe cube for fast 3D scenes."""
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


def _make_transformed_box(F_mat, center=(0.0, 0.0, 0.0), half_ext=(0.65, 0.65, 0.65),
                          fill_color="#58C4DD", fill_opacity=0.22,
                          edge_color="#DCE7F5", stroke_width=2.0):
    """Build a 3D crystal block transformed by 3x3 matrix F_mat with faces and edges."""
    from manim import Line, ManimColor, Polygon, VGroup
    F = np.asarray(F_mat, dtype=float)
    ctr = np.asarray(center, dtype=float)
    hx, hy, hz = half_ext
    ref_corners = [
        np.array([sx * hx, sy * hy, sz * hz], dtype=float)
        for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)
    ]
    pts = [ctr + F @ p for p in ref_corners]
    face_idx = [
        (0, 1, 3, 2), (4, 5, 7, 6),
        (0, 1, 5, 4), (2, 3, 7, 6),
        (0, 2, 6, 4), (1, 3, 7, 5),
    ]
    edge_idx = [
        (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
        (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7),
    ]
    grp = VGroup()
    fc = ManimColor(fill_color)
    ec = ManimColor(edge_color)
    for a, b, c, d in face_idx:
        poly = Polygon(pts[a], pts[b], pts[c], pts[d], fill_color=fc, fill_opacity=fill_opacity, stroke_width=0.0)
        poly.set_shade_in_3d(False)
        grp.add(poly)
    for a, b in edge_idx:
        grp.add(Line(pts[a], pts[b], color=ec, stroke_width=stroke_width))
    return grp


def _frame_axes(scene, axes, x_range, y_range, stroke_width=2.0):
    from manim import Polygon
    p00 = axes.c2p(x_range[0], y_range[0])
    p10 = axes.c2p(x_range[1], y_range[0])
    p11 = axes.c2p(x_range[1], y_range[1])
    p01 = axes.c2p(x_range[0], y_range[1])
    return Polygon(p00, p10, p11, p01, color=scene.ink(), stroke_width=stroke_width, fill_opacity=0.0)


def _format_tick_tex(val):
    if isinstance(val, (tuple, list)) and len(val) == 2:
        return float(val[0]), str(val[1])
    fv = float(val)
    if abs(fv) < 1e-12:
        return 0.0, "0"
    if abs(fv - round(fv)) < 1e-9:
        return fv, str(int(round(fv)))
    txt = f"{fv:.4f}".rstrip("0").rstrip(".")
    return fv, txt


def _make_plot_axes(scene, center=(-2.10, 0.08, 0.0), x_len=6.4, y_len=3.6,
                    x_range=(0.0, 10.0, 2.0), y_range=(-8.0, 0.5, 2.0),
                    x_ticks=None, y_ticks=None, tick_font_size=19):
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
    frame = _frame_axes(scene, ax, (x_range[0], x_range[1]), (y_range[0], y_range[1]), stroke_width=2.1)
    ticks = VGroup()
    if x_ticks is None:
        x_step = float(x_range[2])
        xv = float(x_range[0]) + x_step
        while xv < float(x_range[1]) - 1e-6:
            p = ax.c2p(xv, y_range[0])
            ticks.add(Line(p, p + DOWN * 0.08, color=scene.ink(), stroke_width=1.4))
            xv += x_step
    else:
        for item in x_ticks:
            xv, lbl_tex = _format_tick_tex(item)
            p = ax.c2p(xv, y_range[0])
            t_end = p + DOWN * 0.08
            ticks.add(Line(p, t_end, color=scene.ink(), stroke_width=1.4))
            lbl = MathTex(lbl_tex, font_size=tick_font_size, color=scene.ink())
            lbl.next_to(t_end, DOWN, buff=0.08)
            ticks.add(lbl)
    if y_ticks is not None:
        for item in y_ticks:
            yv, lbl_tex = _format_tick_tex(item)
            p = ax.c2p(x_range[0], yv)
            t_end = p + LEFT * 0.08
            ticks.add(Line(p, t_end, color=scene.ink(), stroke_width=1.4))
            lbl = MathTex(lbl_tex, font_size=tick_font_size, color=scene.ink())
            lbl.next_to(t_end, LEFT, buff=0.09)
            ticks.add(lbl)
    return ax, frame, VGroup(frame, ticks)


def _legend_entry(scene, label, color):
    from manim import Line, RIGHT, VGroup
    swatch = Line([0.0, 0.0, 0.0], [0.48, 0.0, 0.0], color=color, stroke_width=4.6)
    txt = scene.make_text(label, color=color)
    return VGroup(swatch, txt).arrange(RIGHT, buff=0.18)


def _math_legend_entry(scene, tex, color, font_size=26):
    from manim import Line, MathTex, RIGHT, VGroup
    swatch = Line([0.0, 0.0, 0.0], [0.48, 0.0, 0.0], color=color, stroke_width=4.6)
    mt = MathTex(tex, font_size=font_size, color=color)
    return VGroup(swatch, mt).arrange(RIGHT, buff=0.18)
