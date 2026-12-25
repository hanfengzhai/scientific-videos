"""Authoritative double-precision elasticity physics kernels and Manim drawing helpers.

Every 3D deforming beam, displacement field, unit-square strain box, symmetric-plus-spin
gradient split, Saint-Venant compatibility patch, 3D Cauchy tetrahedron traction vector,
moment-balance shear square, Mohr's circle rotation, static equilibrium free-body balance,
Hooke's law moduli curve, volumetric-versus-distortional strain energy split, 3D plane-stress
versus plane-strain slab, biharmonic Airy potential field, Euler-Bernoulli beam, and exact
Kirsch stress concentration around a hole is computed directly by these double-precision kernels.
"""

import math
import numpy as np


# ---------------------------------------------------------------------------
# 1. Kinematics & Strain Kernels (Scenes s01 - s05)
# ---------------------------------------------------------------------------

class KinematicsSolver:
    """Displacement fields, small strain tensors, rigid-spin splits, and compatibility."""

    @staticmethod
    def displacement_field_grid(mode="stretch", amp=0.65, nx=6, ny=4):
        """Evaluate reference grid X, displacement u(X), and deformed grid x = X + u(X)."""
        xs = np.linspace(-1.0, 1.0, int(nx) + 1)
        ys = np.linspace(-0.7, 0.7, int(ny) + 1)
        X, Y = np.meshgrid(xs, ys)
        a = float(amp)
        key = str(mode).lower()

        if key == "stretch":
            ux = 0.34 * a * X
            uy = -0.14 * a * Y
            grad_center = np.array([[0.34 * a, 0.0], [0.0, -0.14 * a]], dtype=float)
        elif key == "shear":
            ux = 0.42 * a * Y
            uy = np.zeros_like(Y)
            grad_center = np.array([[0.0, 0.42 * a], [0.0, 0.0]], dtype=float)
        elif key == "bend":
            ux = -0.32 * a * X * Y
            uy = 0.22 * a * (X * X - 0.35)
            grad_center = np.array([[0.0, 0.0], [0.0, 0.0]], dtype=float)
        elif key == "swirl":
            r2 = X * X + Y * Y
            th = 0.42 * a * (1.0 - 0.25 * r2)
            ux = X * np.cos(th) - Y * np.sin(th) - X
            uy = X * np.sin(th) + Y * np.cos(th) - Y
            t0 = 0.42 * a
            grad_center = np.array([[math.cos(t0) - 1.0, -math.sin(t0)],
                                    [math.sin(t0), math.cos(t0) - 1.0]], dtype=float)
        else:
            raise ValueError(f"Unknown displacement field mode: {mode}")

        F_center = np.eye(2, dtype=float) + grad_center
        return {
            "X": X, "Y": Y, "ux": ux, "uy": uy,
            "x": X + ux, "y": Y + uy,
            "grad_center": grad_center, "F_center": F_center,
        }

    @staticmethod
    def unit_square_strain(eps_xx=0.18, eps_yy=-0.08, gamma_xy=0.22):
        """Deform unit square [0, 1]^2 under small-strain tensor components."""
        exx = float(eps_xx)
        eyy = float(eps_yy)
        gxy = float(gamma_xy)
        exy = 0.5 * gxy
        eps_tensor = np.array([[exx, exy], [exy, eyy]], dtype=float)
        F = np.eye(2, dtype=float) + eps_tensor

        ref_corners = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=float)
        def_corners = (F @ ref_corners.T).T
        e1 = def_corners[1] - def_corners[0]
        e2 = def_corners[3] - def_corners[0]
        diag = def_corners[2] - def_corners[0]

        ang1 = math.atan2(float(e1[1]), float(e1[0]))
        ang2 = math.atan2(float(e2[1]), float(e2[0]))
        corner_rad = ang2 - ang1
        corner_deg = math.degrees(corner_rad)
        angle_change_rad = 0.5 * math.pi - corner_rad
        lx_ratio = float(np.linalg.norm(e1))
        ly_ratio = float(np.linalg.norm(e2))
        diag_ratio = float(np.linalg.norm(diag)) / math.sqrt(2.0)
        vol_strain = exx + eyy

        return {
            "eps": eps_tensor, "F": F,
            "ref_corners": ref_corners, "def_corners": def_corners,
            "corner_deg": corner_deg, "angle_change_rad": angle_change_rad,
            "lx_ratio": lx_ratio, "ly_ratio": ly_ratio,
            "diag_ratio": diag_ratio, "vol_strain": vol_strain,
        }

    @staticmethod
    def decompose_displacement_gradient(H):
        """Split displacement gradient H = grad(u) into symmetric strain eps + skew spin omega."""
        H = np.asarray(H, dtype=float)
        if H.ndim != 2 or H.shape[0] != H.shape[1]:
            raise ValueError("H must be a square 2D matrix")
        eps = 0.5 * (H + H.T)
        omega = 0.5 * (H - H.T)
        eps_norm = float(np.linalg.norm(eps, "fro"))
        omega_norm = float(np.linalg.norm(omega, "fro"))
        theta_z = float(omega[1, 0]) if H.shape[0] >= 2 else 0.0
        recon_err = float(np.linalg.norm(H - (eps + omega), "fro"))
        return {
            "H": H, "eps": eps, "omega": omega,
            "eps_norm": eps_norm, "omega_norm": omega_norm,
            "theta_z_rad": theta_z, "theta_z_deg": math.degrees(theta_z),
            "trace_eps": float(np.trace(eps)),
            "recon_err": recon_err,
        }

    @staticmethod
    def compatibility_patch_check(mode="compat_bend", alpha=0.30, nu=0.30, nx=5, ny=3):
        """Verify Saint-Venant compatibility PDE eta = d2(exx)/dy2 + d2(eyy)/dx2 - 2 d2(exy)/dxdy."""
        a = float(alpha)
        key = str(mode).lower()

        # Finite-difference verification on a smooth interior stencil
        h = 0.05
        xs_fd = np.linspace(-1.0, 1.0, 41)
        ys_fd = np.linspace(-1.0, 1.0, 41)
        Xf, Yf = np.meshgrid(xs_fd, ys_fd)

        if key == "compat_bend":
            # Exact bending displacement u_x = a*x*y, u_y = -0.5*a*(x^2 + nu*y^2)
            exx_f = a * Yf
            eyy_f = -float(nu) * a * Yf
            exy_f = np.zeros_like(Xf)
            eta_exact = 0.0
        elif key == "incompat_gap":
            # Quadratic strain eps_xx = -a * y^2 -> d2(exx)/dy2 = -2a != 0
            exx_f = -a * (Yf * Yf)
            eyy_f = np.zeros_like(Xf)
            exy_f = np.zeros_like(Xf)
            eta_exact = -2.0 * a
        elif key == "incompat_overlap":
            # Quadratic strain eps_xx = +a * y^2 -> d2(exx)/dy2 = +2a != 0
            exx_f = a * (Yf * Yf)
            eyy_f = np.zeros_like(Xf)
            exy_f = np.zeros_like(Xf)
            eta_exact = 2.0 * a
        else:
            raise ValueError(f"Unknown compatibility mode: {mode}")

        d2exx_dy2 = (exx_f[2:, 1:-1] - 2.0 * exx_f[1:-1, 1:-1] + exx_f[:-2, 1:-1]) / (h * h)
        d2eyy_dx2 = (eyy_f[1:-1, 2:] - 2.0 * eyy_f[1:-1, 1:-1] + eyy_f[1:-1, :-2]) / (h * h)
        d2exy_dxdy = (
            exy_f[2:, 2:] - exy_f[2:, :-2] - exy_f[:-2, 2:] + exy_f[:-2, :-2]
        ) / (4.0 * h * h)
        eta_fd = float(np.mean(d2exx_dy2 + d2eyy_dx2 - 2.0 * d2exy_dxdy))

        # Tile vertex polygons for clean 2D visual comparison
        tiles = []
        if key == "compat_bend":
            def map_c(X, Y):
                ux = 0.22 * a * X * Y
                uy = -0.11 * a * (X * X + float(nu) * Y * Y)
                return np.array([X + ux, Y + uy], dtype=float)

            for ir in range(int(ny)):
                for ic in range(int(nx)):
                    x0 = ic - 0.5 * nx
                    y0 = ir - 0.5 * ny
                    verts = [map_c(x0, y0), map_c(x0 + 1, y0), map_c(x0 + 1, y0 + 1), map_c(x0, y0 + 1)]
                    tiles.append(np.asarray(verts, dtype=float))
        else:
            sgn = -1.0 if key == "incompat_gap" else 1.0
            for ir in range(int(ny)):
                for ic in range(int(nx)):
                    xc = ic - 0.5 * (nx - 1)
                    yc = ir - 0.5 * (ny - 1)
                    local_ex = sgn * 0.28 * (a / 0.30) * (yc * yc)
                    hw = 0.5 * (1.0 + local_ex)
                    hh = 0.5
                    cx_t = xc * 1.01
                    cy_t = yc * 1.01
                    verts = [
                        [cx_t - hw, cy_t - hh],
                        [cx_t + hw, cy_t - hh],
                        [cx_t + hw, cy_t + hh],
                        [cx_t - hw, cy_t + hh],
                    ]
                    tiles.append(np.asarray(verts, dtype=float))

        return {
            "mode": key, "eta_exact": eta_exact, "eta_fd": eta_fd,
            "compatible": abs(eta_exact) < 1e-12, "tiles": tiles,
        }


def displacement_field_grid(mode="stretch", amp=0.65, nx=6, ny=4):
    return KinematicsSolver.displacement_field_grid(mode=mode, amp=amp, nx=nx, ny=ny)


def unit_square_strain(eps_xx=0.18, eps_yy=-0.08, gamma_xy=0.22):
    return KinematicsSolver.unit_square_strain(eps_xx=eps_xx, eps_yy=eps_yy, gamma_xy=gamma_xy)


def decompose_displacement_gradient(H):
    return KinematicsSolver.decompose_displacement_gradient(H)


def compatibility_patch_check(mode="compat_bend", alpha=0.30, nu=0.30, nx=5, ny=3):
    return KinematicsSolver.compatibility_patch_check(mode=mode, alpha=alpha, nu=nu, nx=nx, ny=ny)


# ---------------------------------------------------------------------------
# 2. Stress & Equilibrium Kernels (Scenes s06 - s09)
# ---------------------------------------------------------------------------

class StressBalanceSolver:
    """Cauchy traction tetrahedron, shear symmetry, Mohr's circle, and force equilibrium."""

    @staticmethod
    def cauchy_traction_3d(sigma, normal):
        """Compute traction t = sigma @ n, normal sigma_n, shear tau_n, and tetrahedron balance."""
        sig = np.asarray(sigma, dtype=float)
        n_raw = np.asarray(normal, dtype=float)
        n_norm = float(np.linalg.norm(n_raw))
        if n_norm <= 1e-14:
            raise ValueError("normal vector must be non-zero")
        n = n_raw / n_norm

        t = sig @ n
        sigma_n = float(np.dot(n, t))
        t_normal = sigma_n * n
        t_shear = t - t_normal
        tau_n = float(np.linalg.norm(t_shear))
        t_mag = float(np.linalg.norm(t))

        # Tetrahedron area balance: A_slant * t = A_x * t_x + A_y * t_y + A_z * t_z
        # Since A_k = n_k * A_slant, sum_k (sig[:, k] * n_k) must equal t exactly
        tetra_sum = sig[:, 0] * n[0] + sig[:, 1] * n[1] + sig[:, 2] * n[2]
        balance_err = float(np.linalg.norm(t - tetra_sum))
        return {
            "n": n, "t": t, "sigma_n": sigma_n, "tau_n": tau_n,
            "t_normal": t_normal, "t_shear": t_shear, "t_mag": t_mag,
            "balance_err": balance_err,
        }

    @staticmethod
    def stress_symmetry_torque(sxy, syx, dx=1e-3, dy=1e-3, dz=1e-3, rho=7850.0):
        """Compute net torque M_z = (sigma_yx - sigma_xy) dx dy dz and angular acceleration alpha_z."""
        diff = float(syx) - float(sxy)
        vol = float(dx) * float(dy) * float(dz)
        moment_z = diff * vol
        inertia_z = float(rho) * vol * (float(dx) ** 2 + float(dy) ** 2) / 12.0
        alpha_z = moment_z / max(inertia_z, 1e-300)
        return {
            "sxy": float(sxy), "syx": float(syx), "diff": diff,
            "moment_z": moment_z, "inertia_z": inertia_z, "alpha_z": alpha_z,
            "symmetric": abs(diff) < 1e-12,
        }

    @staticmethod
    def mohr_circle_2d(sxx, syy, txy, theta_rad=0.0, n_pts=120):
        """Exact 2D Mohr's circle parameters, invariants, and rotated stresses at angle theta."""
        sxx, syy, txy = float(sxx), float(syy), float(txy)
        s_avg = 0.5 * (sxx + syy)
        half_diff = 0.5 * (sxx - syy)
        radius = math.hypot(half_diff, txy)
        s1 = s_avg + radius
        s2 = s_avg - radius
        theta_p = 0.5 * math.atan2(2.0 * txy, sxx - syy)

        def transform(th):
            c2 = math.cos(2.0 * float(th))
            s2t = math.sin(2.0 * float(th))
            sxp = s_avg + half_diff * c2 + txy * s2t
            syp = s_avg - half_diff * c2 - txy * s2t
            txyp = -half_diff * s2t + txy * c2
            return sxp, syp, txyp

        sxp, syp, txyp = transform(theta_rad)
        s1_chk, s2_chk, tau_p = transform(theta_p)
        angs = np.linspace(0.0, 2.0 * math.pi, int(n_pts))
        circ_s = s_avg + radius * np.cos(angs)
        circ_t = radius * np.sin(angs)
        i1 = sxx + syy
        i2 = sxx * syy - txy * txy
        return {
            "s_avg": s_avg, "radius": radius, "tau_max": radius,
            "s1": s1, "s2": s2, "theta_p_rad": theta_p, "theta_p_deg": math.degrees(theta_p),
            "sxp": sxp, "syp": syp, "txyp": txyp,
            "s1_check": max(s1_chk, s2_chk), "s2_check": min(s1_chk, s2_chk),
            "tau_at_principal": tau_p,
            "trace_inv": i1, "det_inv": i2,
            "circ_s": circ_s, "circ_t": circ_t,
            "transform": transform,
        }

    @staticmethod
    def hanging_bar_equilibrium(L=2.0, rho=7850.0, g=9.81, n_pts=41):
        """Exact 1D static equilibrium d(sigma_yy)/dy + b_y = 0 for a hanging bar (b_y = -rho*g)."""
        ys = np.linspace(0.0, float(L), int(n_pts))
        by = -float(rho) * float(g)
        # Traction-free bottom at y = 0, hung from top clamp at y = L -> sigma_yy(y) = rho * g * y
        syy = float(rho) * float(g) * ys
        dsyy_dy = np.gradient(syy, ys)
        residual = dsyy_dy + by
        return {
            "y": ys, "syy": syy, "by": by, "dsyy_dy": dsyy_dy,
            "max_residual": float(np.max(np.abs(residual))),
        }

    @staticmethod
    def equilibrium_residual_2d(dsxx_dx, dsxy_dy, dsxy_dx, dsyy_dy, bx, by):
        """Pointwise 2D static equilibrium div(sigma) + b = 0 residual check."""
        rx = float(dsxx_dx) + float(dsxy_dy) + float(bx)
        ry = float(dsxy_dx) + float(dsyy_dy) + float(by)
        return {"rx": rx, "ry": ry, "norm": math.hypot(rx, ry), "balanced": math.hypot(rx, ry) < 1e-12}


def cauchy_traction_3d(sigma, normal):
    return StressBalanceSolver.cauchy_traction_3d(sigma, normal)


def stress_symmetry_torque(sxy, syx, dx=1e-3, dy=1e-3, dz=1e-3, rho=7850.0):
    return StressBalanceSolver.stress_symmetry_torque(sxy, syx, dx=dx, dy=dy, dz=dz, rho=rho)


def mohr_circle_2d(sxx, syy, txy, theta_rad=0.0, n_pts=120):
    return StressBalanceSolver.mohr_circle_2d(sxx, syy, txy, theta_rad=theta_rad, n_pts=n_pts)


def hanging_bar_equilibrium(L=2.0, rho=7850.0, g=9.81, n_pts=41):
    return StressBalanceSolver.hanging_bar_equilibrium(L=L, rho=rho, g=g, n_pts=n_pts)


def equilibrium_residual_2d(dsxx_dx, dsxy_dy, dsxy_dx, dsyy_dy, bx, by):
    return StressBalanceSolver.equilibrium_residual_2d(dsxx_dx, dsxy_dy, dsxy_dx, dsyy_dy, bx, by)


# ---------------------------------------------------------------------------
# 3. Constitutive Laws, Strain Energy & Plane Reductions (Scenes s10 - s12)
# ---------------------------------------------------------------------------

class ConstitutiveEnergySolver:
    """Isotropic Hooke's law, Lamé constants, strain energy split, and plane reductions."""

    @staticmethod
    def isotropic_moduli(E, nu):
        """Compute shear G = mu, bulk K, and first Lamé constant lambda from (E, nu)."""
        E = float(E)
        nu = float(nu)
        if E <= 0.0:
            raise ValueError("Young's modulus E must be strictly positive")
        if not (-1.0 < nu < 0.5):
            raise ValueError("Poisson's ratio nu must lie strictly in (-1, 0.5)")
        G = E / (2.0 * (1.0 + nu))
        K = E / (3.0 * (1.0 - 2.0 * nu))
        lam = (E * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu))
        return {"E": E, "nu": nu, "G": G, "mu": G, "K": K, "lam": lam}

    @staticmethod
    def hooke_stress_from_strain(eps_3d, E, nu):
        """Forward 3D isotropic Hooke's law: sigma = 2*mu*eps + lam*tr(eps)*I."""
        eps = np.asarray(eps_3d, dtype=float)
        if eps.shape != (3, 3):
            raise ValueError("eps_3d must be a 3x3 symmetric tensor")
        m = ConstitutiveEnergySolver.isotropic_moduli(E, nu)
        return 2.0 * m["mu"] * eps + m["lam"] * float(np.trace(eps)) * np.eye(3, dtype=float)

    @staticmethod
    def hooke_strain_from_stress(sigma_3d, E, nu):
        """Inverse 3D isotropic Hooke's law: eps = ((1+nu)/E)*sigma - (nu/E)*tr(sigma)*I."""
        sig = np.asarray(sigma_3d, dtype=float)
        if sig.shape != (3, 3):
            raise ValueError("sigma_3d must be a 3x3 symmetric tensor")
        E = float(E)
        nu = float(nu)
        ConstitutiveEnergySolver.isotropic_moduli(E, nu)
        return ((1.0 + nu) / E) * sig - (nu / E) * float(np.trace(sig)) * np.eye(3, dtype=float)

    @staticmethod
    def strain_energy_split(sigma_3d, E=200e3, nu=0.30):
        """Compute total W = 0.5*sigma:eps and exact volumetric + distortional split."""
        sig = np.asarray(sigma_3d, dtype=float)
        m = ConstitutiveEnergySolver.isotropic_moduli(E, nu)
        eps = ConstitutiveEnergySolver.hooke_strain_from_stress(sig, E, nu)

        W_tot = 0.5 * float(np.sum(sig * eps))
        p = float(np.trace(sig)) / 3.0
        eps_v = float(np.trace(eps))
        s_dev = sig - p * np.eye(3, dtype=float)
        e_dev = eps - (eps_v / 3.0) * np.eye(3, dtype=float)
        sigma_vm = math.sqrt(max(0.0, 1.5 * float(np.sum(s_dev * s_dev))))

        W_vol = 0.5 * m["K"] * (eps_v ** 2)
        W_vol_p = (p ** 2) / (2.0 * m["K"])
        W_dist = m["G"] * float(np.sum(e_dev * e_dev))
        W_dist_vm = (sigma_vm ** 2) / (6.0 * m["G"])

        return {
            "eps": eps, "W_tot": W_tot,
            "W_vol": W_vol, "W_vol_from_p": W_vol_p,
            "W_dist": W_dist, "W_dist_from_vm": W_dist_vm,
            "split_err": abs(W_tot - (W_vol + W_dist)),
            "vol_frac": W_vol / max(W_tot, 1e-300),
            "dist_frac": W_dist / max(W_tot, 1e-300),
            "p": p, "eps_v": eps_v, "sigma_vm": sigma_vm,
        }

    @staticmethod
    def plane_stress_vs_plane_strain(sxx=140.0, syy=60.0, txy=0.0, E=200e3, nu=0.30):
        """Compare thin-plate plane stress (sigma_zz=0) against thick-wall plane strain (eps_zz=0)."""
        sxx, syy, txy = float(sxx), float(syy), float(txy)
        E, nu = float(E), float(nu)
        ConstitutiveEnergySolver.isotropic_moduli(E, nu)

        # Plane stress (sigma_zz = 0)
        sig_ps = np.array([[sxx, txy, 0.0], [txy, syy, 0.0], [0.0, 0.0, 0.0]], dtype=float)
        eps_ps = ConstitutiveEnergySolver.hooke_strain_from_stress(sig_ps, E, nu)

        # Plane strain (eps_zz = 0 => sigma_zz = nu * (sxx + syy))
        szz_pe = nu * (sxx + syy)
        sig_pe = np.array([[sxx, txy, 0.0], [txy, syy, 0.0], [0.0, 0.0, szz_pe]], dtype=float)
        eps_pe = ConstitutiveEnergySolver.hooke_strain_from_stress(sig_pe, E, nu)

        E_eff = E / (1.0 - nu * nu)
        nu_eff = nu / (1.0 - nu)
        stiff_ratio = 1.0 / (1.0 - nu * nu)
        return {
            "sig_ps": sig_ps, "eps_ps": eps_ps,
            "sig_pe": sig_pe, "eps_pe": eps_pe,
            "ezz_ps": float(eps_ps[2, 2]), "szz_pe": szz_pe,
            "exx_ps": float(eps_ps[0, 0]), "exx_pe": float(eps_pe[0, 0]),
            "E_eff": E_eff, "nu_eff": nu_eff, "stiff_ratio": stiff_ratio,
        }


def isotropic_moduli(E, nu):
    return ConstitutiveEnergySolver.isotropic_moduli(E, nu)


def hooke_stress_from_strain(eps_3d, E, nu):
    return ConstitutiveEnergySolver.hooke_stress_from_strain(eps_3d, E, nu)


def hooke_strain_from_stress(sigma_3d, E, nu):
    return ConstitutiveEnergySolver.hooke_strain_from_stress(sigma_3d, E, nu)


def strain_energy_split(sigma_3d, E=200e3, nu=0.30):
    return ConstitutiveEnergySolver.strain_energy_split(sigma_3d, E=E, nu=nu)


def plane_stress_vs_plane_strain(sxx=140.0, syy=60.0, txy=0.0, E=200e3, nu=0.30):
    return ConstitutiveEnergySolver.plane_stress_vs_plane_strain(sxx=sxx, syy=syy, txy=txy, E=E, nu=nu)


# ---------------------------------------------------------------------------
# 4. Airy Potentials, Euler-Bernoulli Beams & Exact Kirsch Holes (s01, s13, s14)
# ---------------------------------------------------------------------------

class StructuralSolutionsSolver:
    """Biharmonic Airy potentials, Euler-Bernoulli beams, exact Kirsch hole, and 3D meshes."""

    @staticmethod
    def airy_field_2d(case="cantilever", load_scale=1.0, nx=41, ny=21, L=4.0, c=1.0):
        """Evaluate exact biharmonic Airy potential phi(x,y) and equilibrated stress components."""
        xs = np.linspace(0.0, float(L), int(nx))
        ys = np.linspace(-float(c), float(c), int(ny))
        X, Y = np.meshgrid(xs, ys)
        I = (2.0 * (float(c) ** 3)) / 3.0
        key = str(case).lower()

        if key == "cantilever":
            P = 24.0 * float(load_scale)
            phi = (P / (2.0 * I)) * ((X * (Y ** 3)) / 3.0 - (float(c) ** 2) * X * Y)
            sxx = (P * X * Y) / I
            syy = np.zeros_like(X)
            sxy = (P / (2.0 * I)) * (float(c) ** 2 - Y * Y)
        elif key == "bending":
            M = 60.0 * float(load_scale)
            phi = -(M / (6.0 * I)) * (Y ** 3)
            sxx = -(M / I) * Y
            syy = np.zeros_like(X)
            sxy = np.zeros_like(X)
        elif key == "tension":
            s0 = 80.0 * float(load_scale)
            phi = 0.5 * s0 * (Y ** 2)
            sxx = np.full_like(X, s0)
            syy = np.zeros_like(X)
            sxy = np.zeros_like(X)
        else:
            raise ValueError(f"Unknown Airy case: {case}")

        # Numerical verification of div(sigma) = 0 and nabla^4 phi = 0 on interior grid
        dx = float(xs[1] - xs[0])
        dy = float(ys[1] - ys[0])
        dsxx_dx = (sxx[1:-1, 2:] - sxx[1:-1, :-2]) / (2.0 * dx)
        dsxy_dy = (sxy[2:, 1:-1] - sxy[:-2, 1:-1]) / (2.0 * dy)
        dsxy_dx = (sxy[1:-1, 2:] - sxy[1:-1, :-2]) / (2.0 * dx)
        dsyy_dy = (syy[2:, 1:-1] - syy[:-2, 1:-1]) / (2.0 * dy)
        eq_res = max(float(np.max(np.abs(dsxx_dx + dsxy_dy))),
                     float(np.max(np.abs(dsxy_dx + dsyy_dy))))

        # Compute Laplacian then biharmonic on interior stencil
        lap = (
            (phi[1:-1, 2:] - 2.0 * phi[1:-1, 1:-1] + phi[1:-1, :-2]) / (dx * dx)
            + (phi[2:, 1:-1] - 2.0 * phi[1:-1, 1:-1] + phi[:-2, 1:-1]) / (dy * dy)
        )
        biharm = (
            (lap[1:-1, 2:] - 2.0 * lap[1:-1, 1:-1] + lap[1:-1, :-2]) / (dx * dx)
            + (lap[2:, 1:-1] - 2.0 * lap[1:-1, 1:-1] + lap[:-2, 1:-1]) / (dy * dy)
        )
        biharm_res = float(np.max(np.abs(biharm)))
        return {
            "X": X, "Y": Y, "phi": phi, "sxx": sxx, "syy": syy, "sxy": sxy,
            "eq_residual": eq_res, "biharmonic_residual": biharm_res,
            "top_shear_max": float(np.max(np.abs(sxy[-1, :]))),
            "bot_shear_max": float(np.max(np.abs(sxy[0, :]))),
        }

    @staticmethod
    def euler_bernoulli_beam(mode="cantilever", P=50e3, L=4.0, b=0.12, h=0.24, E=200e9, n_x=51):
        """Exact Euler-Bernoulli beam deflection w(x), moment M(x), curvature kappa(x), and sigma_xx."""
        L, b, h, E, P = float(L), float(b), float(h), float(E), float(P)
        I = (b * (h ** 3)) / 12.0
        EI = E * I
        c = 0.5 * h
        xs = np.linspace(0.0, L, int(n_x))
        key = str(mode).lower()

        if key == "cantilever":
            # Fixed at x = 0, downward tip load P at x = L (downward w positive)
            w = (P * (xs ** 2) * (3.0 * L - xs)) / (6.0 * EI)
            M = -P * (L - xs)
            V = np.full_like(xs, P)
        elif key == "simple":
            # Simply supported at x = 0, L with downward center load P at x = L/2
            s = np.minimum(xs, L - xs)
            w = (P * s * (3.0 * L * L - 4.0 * s * s)) / (48.0 * EI)
            M = 0.5 * P * s
            V = np.where(xs <= 0.5 * L, 0.5 * P, -0.5 * P)
        elif key == "uniform":
            # Simply supported under uniform downward load q = P / L
            q = P / L
            w = (q * xs * (L ** 3 - 2.0 * L * xs * xs + xs ** 3)) / (24.0 * EI)
            M = 0.5 * q * xs * (L - xs)
            V = q * (0.5 * L - xs)
        else:
            raise ValueError(f"Unknown beam mode: {mode}")

        kappa = M / EI
        top_stress_mpa = ((-M * c) / I) / 1e6
        bot_stress_mpa = ((M * c) / I) / 1e6
        max_vm_mpa = float(np.max(np.abs(top_stress_mpa)))
        return {
            "x": xs, "w_m": w, "w_mm": w * 1000.0,
            "M_Nm": M, "M_kNm": M / 1000.0, "V_N": V,
            "kappa": kappa, "I": I, "EI": EI, "c": c,
            "top_stress_mpa": top_stress_mpa, "bot_stress_mpa": bot_stress_mpa,
            "max_defl_mm": float(np.max(w) * 1000.0),
            "max_stress_mpa": max_vm_mpa,
        }

    @staticmethod
    def kirsch_hole_stress(r, theta, a=1.0, s0=1.0, beta=0.0):
        """Exact analytical Kirsch stress field around circular hole radius a under far-field s0, beta*s0."""
        r_arr = np.maximum(np.asarray(r, dtype=float), float(a))
        th_arr = np.asarray(theta, dtype=float)
        rho = float(a) / r_arr
        r2 = rho * rho
        r4 = r2 * r2
        c2 = np.cos(2.0 * th_arr)
        s2 = np.sin(2.0 * th_arr)
        s0 = float(s0)
        beta = float(beta)

        srr = 0.5 * s0 * ((1.0 + beta) * (1.0 - r2) + (1.0 - beta) * (1.0 - 4.0 * r2 + 3.0 * r4) * c2)
        stt = 0.5 * s0 * ((1.0 + beta) * (1.0 + r2) - (1.0 - beta) * (1.0 + 3.0 * r4) * c2)
        srt = -0.5 * s0 * (1.0 - beta) * (1.0 + 2.0 * r2 - 3.0 * r4) * s2
        vm = np.sqrt(np.maximum(0.0, srr * srr - srr * stt + stt * stt + 3.0 * srt * srt))
        kt = max(abs((1.0 + beta) + 2.0 * (1.0 - beta)), abs((1.0 + beta) - 2.0 * (1.0 - beta)))
        return {"srr": srr, "stt": stt, "srt": srt, "vm": vm, "kt": kt}

    @staticmethod
    def cantilever_3d_beam_mesh(length=2.1, width=0.52, height=0.46, tip_defl=0.42, nu=0.30, nx=12, nz=4):
        """Compute exact 3D deformed Euler-Bernoulli cantilever surface quads & stress values."""
        xs = np.linspace(0.0, float(length), int(nx) + 1)
        zs = np.linspace(-0.5 * float(height), 0.5 * float(height), int(nz) + 1)
        L = float(length)
        half_w = 0.5 * float(width)
        half_h = 0.5 * float(height)

        def deform_pt(x, y, z, scale=1.0):
            u = x / L
            # Exact cantilever shape: w(u) = 0.5 * tip_defl * u^2 * (3 - u), downward (-z)
            w_z = -float(scale) * float(tip_defl) * 0.5 * (u * u) * (3.0 - u)
            # Slope dw/dx = -1.5 * tip_defl / L * u * (2 - u)
            dw_dx = -float(scale) * 1.5 * (float(tip_defl) / L) * u * (2.0 - u)
            # Plane sections stay normal to centerline: u_x = -z * dw/dx
            u_x = -z * dw_dx
            # Anticlastic Poisson curvature across width y
            kappa_loc = float(scale) * 3.0 * (float(tip_defl) / (L * L)) * (1.0 - u)
            u_y = -float(nu) * kappa_loc * y * z
            return np.array([x - 0.5 * L + u_x, y + u_y, z + w_z], dtype=float)

        def stress_norm(x, z):
            # Signed normalized bending stress in [-1, 1]: top (+z) tension (+1), bottom (-z) compression (-1)
            u = x / L
            return (1.0 - u) * (z / max(half_h, 1e-9))

        return {
            "xs": xs, "zs": zs, "length": L, "half_w": half_w, "half_h": half_h,
            "deform_pt": deform_pt, "stress_norm": stress_norm,
        }


def airy_field_2d(case="cantilever", load_scale=1.0, nx=41, ny=21, L=4.0, c=1.0):
    return StructuralSolutionsSolver.airy_field_2d(
        case=case, load_scale=load_scale, nx=nx, ny=ny, L=L, c=c)


def euler_bernoulli_beam(mode="cantilever", P=50e3, L=4.0, b=0.12, h=0.24, E=200e9, n_x=51):
    return StructuralSolutionsSolver.euler_bernoulli_beam(
        mode=mode, P=P, L=L, b=b, h=h, E=E, n_x=n_x)


def kirsch_hole_stress(r, theta, a=1.0, s0=1.0, beta=0.0):
    return StructuralSolutionsSolver.kirsch_hole_stress(r, theta, a=a, s0=s0, beta=beta)


def cantilever_3d_beam_mesh(length=2.1, width=0.52, height=0.46, tip_defl=0.42, nu=0.30, nx=12, nz=4):
    return StructuralSolutionsSolver.cantilever_3d_beam_mesh(
        length=length, width=width, height=height, tip_defl=tip_defl, nu=nu, nx=nx, nz=nz)


# ---------------------------------------------------------------------------
# 5. Shared CVD-Safe Palettes & Fast Pure-Vector Manim Drawing Helpers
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
    """CVD-safe magnitude colormap (0 = deep blue -> teal -> gold -> 1 = bright coral)."""
    return _interp_palette(val, [
        (0.00, (28, 72, 126)),
        (0.35, (52, 168, 204)),
        (0.70, (247, 201, 72)),
        (1.00, (252, 98, 85)),
    ])


def _div_hex(val):
    """CVD-safe signed stress colormap (-1 = deep blue compression, 0 = cool slate, +1 = bright coral tension)."""
    u = 0.5 * (max(-1.0, min(1.0, float(val))) + 1.0)
    return _interp_palette(u, [
        (0.00, (42, 118, 210)),
        (0.28, (76, 178, 212)),
        (0.50, (36, 48, 68)),
        (0.72, (244, 186, 74)),
        (1.00, (252, 98, 85)),
    ])


def _vec_arrow3d(start, end, color, stroke_width=4.4, tip_len=0.18, tip_r=0.065):
    """Fast pure-vector 3D arrow (Line + 3 tip Lines; zero surface polygons)."""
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


def _frame_axes(scene, axes, x_range, y_range, stroke_width=2.0):
    from manim import Polygon
    p00 = axes.c2p(x_range[0], y_range[0])
    p10 = axes.c2p(x_range[1], y_range[0])
    p11 = axes.c2p(x_range[1], y_range[1])
    p01 = axes.c2p(x_range[0], y_range[1])
    return Polygon(p00, p10, p11, p01, color=scene.ink(), stroke_width=stroke_width, fill_opacity=0.0)


def _make_plot_axes(scene, center=(-2.10, 0.08, 0.0), x_len=6.4, y_len=3.6,
                    x_range=(0.0, 10.0, 2.0), y_range=(-8.0, 0.5, 2.0),
                    include_ticks=True):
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


def _legend_entry(scene, label, color):
    from manim import Line, RIGHT, VGroup
    swatch = Line([0.0, 0.0, 0.0], [0.48, 0.0, 0.0], color=color, stroke_width=4.6)
    txt = scene.make_text(label, color=color)
    return VGroup(swatch, txt).arrange(RIGHT, buff=0.18)


def _math_legend_entry(scene, tex, color, font_size=28):
    from manim import Line, MathTex, RIGHT, VGroup
    swatch = Line([0.0, 0.0, 0.0], [0.48, 0.0, 0.0], color=color, stroke_width=4.6)
    mt = MathTex(tex, font_size=font_size, color=color)
    return VGroup(swatch, mt).arrange(RIGHT, buff=0.18)
