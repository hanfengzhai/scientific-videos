"""Authoritative double-precision Dynamic Mode Decomposition (DMD) solvers and Manim visual helpers.

Every space-time wavefield, POD/FFT/DMD comparison, Gavish-Donoho singular-value
cutoff, Exact vs Projected DMD mode residual, unit-circle and Nyquist aliasing
curve, Vandermonde optimal amplitude forecast, 2D cylinder-wake harmonic mode,
exact Koopman closure, Duffing Extended DMD with ridge damping, Hankel time-delay
and 3D Lorenz HAVOK burst analysis, DMDc control separation, fbDMD/TLS-DMD noise
debiasing, spDMD Pareto front, mrDMD dyadic peeling, and piDMD manifold operator
is computed directly by these numerical solvers.
"""

import cmath
import math
import numpy as np


# ---------------------------------------------------------------------------
# 1. Gavish-Donoho Cutoff, Vandermonde Gram & Core Exact / Projected DMD
# ---------------------------------------------------------------------------

def gavish_donoho_threshold(singular_values, n_rows, n_cols):
    """Optimal hard singular-value cutoff tau = omega(beta) * sigma_med (Gavish & Donoho 2014)."""
    s = np.asarray(singular_values, dtype=float)
    if s.size == 0:
        return {"tau": 0.0, "omega": 0.0, "beta": 1.0, "median": 0.0, "rank": 0}
    m = max(1, int(n_rows))
    n = max(1, int(n_cols))
    beta = float(min(m, n)) / float(max(m, n))
    omega = 0.56 * (beta ** 3) - 0.95 * (beta ** 2) + 1.82 * beta + 1.43
    med = float(np.median(s))
    tau = omega * med
    rank = int(np.sum(s > tau))
    if rank == 0 and s[0] > 0.0:
        rank = 1
    return {"tau": tau, "omega": omega, "beta": beta, "median": med, "rank": rank}


def build_vandermonde(mu, num_steps):
    """Build r x M complex Vandermonde matrix V_{k,j} = mu_k^j for j = 0..M-1."""
    mu_arr = np.asarray(mu, dtype=np.complex128).reshape(-1)
    r = mu_arr.size
    m = max(0, int(num_steps))
    V = np.zeros((r, m), dtype=np.complex128)
    if r == 0 or m == 0:
        return V
    V[:, 0] = 1.0 + 0.0j
    for j in range(1, m):
        nxt = V[:, j - 1] * mu_arr
        mag = np.abs(nxt)
        V[:, j] = np.where(mag < 1e120, nxt, V[:, j - 1])
    return V


def dmd_gram_system(Phi, mu, X_full):
    """Form Hermitian Gram matrix P = (Phi^* Phi) * conj(V V^*) and vector q = diag(Phi^* X V^*)."""
    Phi_c = np.asarray(Phi, dtype=np.complex128)
    X_c = np.asarray(X_full, dtype=np.complex128)
    V = build_vandermonde(mu, X_c.shape[1])
    G_phi = Phi_c.conj().T @ Phi_c
    G_v = V @ V.conj().T
    P = G_phi * G_v.conj()
    P = 0.5 * (P + P.conj().T)
    q = np.sum((Phi_c.conj().T @ X_c) * V.conj(), axis=1)
    return {"P": P, "q": q, "V": V}


def compute_optimal_amplitudes(Phi, mu, X_full, reg=0.0):
    """Solve min_b ||X_full - Phi diag(b) V||_F^2 (Jovanovic et al. 2014)."""
    mu_arr = np.asarray(mu, dtype=np.complex128).reshape(-1)
    r = mu_arr.size
    if r == 0:
        return np.zeros(0, dtype=np.complex128)
    gram = dmd_gram_system(Phi, mu_arr, X_full)
    P = gram["P"].copy()
    q = gram["q"]
    r_pen = max(0.0, float(reg))
    if r_pen > 0.0:
        P[np.diag_indices(r)] += r_pen
    try:
        return np.linalg.solve(P, q)
    except np.linalg.LinAlgError:
        tr = float(np.real(np.trace(P))) / float(max(1, r))
        ridge = max(r_pen, 1e-12 * max(1.0, abs(tr)))
        P[np.diag_indices(r)] += ridge
        return np.linalg.lstsq(P, q, rcond=None)[0]


def _sort_eigenpairs(vals, vecs):
    """Sort eigenpairs by descending |mu|, keeping conjugate pairs adjacent (+im before -im)."""
    vals = np.asarray(vals, dtype=np.complex128)
    vecs = np.asarray(vecs, dtype=np.complex128)
    order = sorted(
        range(vals.size),
        key=lambda idx: (-round(abs(vals[idx]), 10), -round(float(vals[idx].real), 10), -float(vals[idx].imag)),
    )
    return vals[order], vecs[:, order]


class DMDSolver:
    """Unified solver suite for Exact DMD, optimal amplitudes, EDMD, Hankel, DMDc, fbDMD, TLS-DMD, spDMD, and piDMD."""

    def __init__(self, dt=1.0, tol=1e-12):
        if float(dt) <= 0.0:
            raise ValueError("dt must be positive")
        self.dt = float(dt)
        self.tol = float(tol)

    def fit_exact(self, X, Xp, rank=None, X_full=None, reg=0.0):
        """Exact and Projected DMD (Tu et al. 2014; Schmid 2010)."""
        X_arr = np.asarray(X, dtype=float)
        Xp_arr = np.asarray(Xp, dtype=float)
        if X_arr.ndim != 2 or Xp_arr.ndim != 2 or X_arr.shape != Xp_arr.shape:
            raise ValueError("X and Xp must be 2D arrays of matching shape")
        n, m = X_arr.shape
        U, S, Vt = np.linalg.svd(X_arr, full_matrices=False)
        V = Vt.T
        s_tol = self.tol * (float(S[0]) if S.size > 0 else 1.0)
        r_pos = int(np.sum(S > s_tol))
        if r_pos == 0:
            return {
                "U": U, "S": S, "V": V, "r": 0, "Atilde": np.zeros((0, 0)),
                "mu": np.zeros(0, dtype=np.complex128), "omega": np.zeros(0, dtype=np.complex128),
                "sigma": np.zeros(0), "freq": np.zeros(0),
                "Phi": np.zeros((n, 0), dtype=np.complex128),
                "Phi_proj": np.zeros((n, 0), dtype=np.complex128),
                "b_init": np.zeros(0, dtype=np.complex128),
                "b_opt": np.zeros(0, dtype=np.complex128),
                "exact_residuals": np.zeros(0), "proj_residuals": np.zeros(0),
                "reconstruct": lambda t_vals, use_opt=True, active_mask=None: np.zeros((n, len(np.atleast_1d(t_vals)))),
            }

        r_eff = max(1, min(int(rank) if rank is not None else r_pos, r_pos))
        Ur = U[:, :r_eff]
        Sr = S[:r_eff]
        Vr = V[:, :r_eff]

        Xp_Vr_Sinv = (Xp_arr @ Vr) / Sr[np.newaxis, :]
        Atilde = Ur.T @ Xp_Vr_Sinv
        mu_raw, W_raw = np.linalg.eig(Atilde)
        mu, W = _sort_eigenpairs(mu_raw, W_raw)

        Phi = Xp_Vr_Sinv @ W
        Phi_proj = Ur @ W

        # Exact operator A_r = Xp V_r Sigma_r^{-1} U_r^T eigenpair residual check (never forming n x n explicitly)
        exact_res = np.zeros(r_eff, dtype=float)
        proj_res = np.zeros(r_eff, dtype=float)
        for k in range(r_eff):
            phi_k = Phi[:, k]
            a_phi = Xp_Vr_Sinv @ (Ur.T @ phi_k)
            denom = max(1e-15, float(np.linalg.norm(phi_k)))
            exact_res[k] = float(np.linalg.norm(a_phi - mu[k] * phi_k)) / denom

            p_k = Phi_proj[:, k]
            a_p = Xp_Vr_Sinv @ (Ur.T @ p_k)
            denom_p = max(1e-15, float(np.linalg.norm(p_k)))
            proj_res[k] = float(np.linalg.norm(a_p - mu[k] * p_k)) / denom_p

        omega = np.where(np.abs(mu) > 1e-15, np.log(mu.astype(np.complex128)) / self.dt, -1e6 + 0.0j)
        sigma = np.real(omega)
        freq = np.imag(omega) / (2.0 * math.pi)

        b_init = np.linalg.lstsq(Phi, X_arr[:, 0].astype(np.complex128), rcond=None)[0]
        X_ref = np.asarray(X_full, dtype=float) if X_full is not None else X_arr
        b_opt = compute_optimal_amplitudes(Phi, mu, X_ref, reg=reg)
        dt_local = self.dt

        def reconstruct(t_vals, use_opt=True, active_mask=None):
            ts = np.atleast_1d(np.asarray(t_vals, dtype=float))
            b = b_opt.copy() if use_opt else b_init.copy()
            if active_mask is not None:
                mask = np.asarray(active_mask, dtype=bool)
                b = np.where(mask, b, 0.0 + 0.0j)
            # Use exact powers mu^(t / dt) so discrete and continuous time match cleanly
            exps = np.exp(np.outer(omega, ts))
            out = np.real(Phi @ (b[:, np.newaxis] * exps))
            return out

        return {
            "U": U, "S": S, "V": V, "r": r_eff, "Atilde": Atilde,
            "W": W, "mu": mu, "omega": omega, "sigma": sigma, "freq": freq,
            "Phi": Phi, "Phi_proj": Phi_proj,
            "b_init": b_init, "b_opt": b_opt,
            "exact_residuals": exact_res, "proj_residuals": proj_res,
            "dt": dt_local, "reconstruct": reconstruct,
        }

    def fit_fbdmd(self, X, Xp, rank=None):
        """Forward-Backward DMD (Dawson et al. 2016) canceling inward noise bias."""
        X_arr = np.asarray(X, dtype=float)
        Xp_arr = np.asarray(Xp, dtype=float)
        U, S, Vt = np.linalg.svd(X_arr, full_matrices=False)
        V = Vt.T
        s_tol = self.tol * (float(S[0]) if S.size > 0 else 1.0)
        r_pos = int(np.sum(S > s_tol))
        r_eff = max(1, min(int(rank) if rank is not None else r_pos, r_pos))
        Ur = U[:, :r_eff]
        Sr = S[:r_eff]
        Vr = V[:, :r_eff]

        Z0 = Ur.T @ X_arr
        Z1 = Ur.T @ Xp_arr
        Af = (Ur.T @ Xp_arr @ Vr) / Sr[np.newaxis, :]
        Ab = Z0 @ np.linalg.pinv(Z1, rcond=self.tol)
        Ab_inv = np.linalg.pinv(Ab, rcond=self.tol)
        M = Af @ Ab_inv

        vals_m, W_raw = np.linalg.eig(M)
        vals_m, W = _sort_eigenpairs(vals_m, W_raw)

        mu_fb = np.zeros(r_eff, dtype=np.complex128)
        k = 0
        while k < r_eff:
            # Handle degenerate negative real pair from pure +/- i*omega poles
            if (
                k < r_eff - 1
                and abs(vals_m[k].imag) < 1e-9 and vals_m[k].real < 0.0
                and abs(vals_m[k + 1].imag) < 1e-9 and vals_m[k + 1].real < 0.0
                and abs(vals_m[k].real - vals_m[k + 1].real) <= 1e-4 * abs(vals_m[k].real)
            ):
                mag = math.sqrt(-0.5 * float(vals_m[k].real + vals_m[k + 1].real))
                mu_fb[k] = 1j * mag
                mu_fb[k + 1] = -1j * mag
                k += 2
                continue
            root = cmath.sqrt(vals_m[k])
            wk = W[:, k]
            ray = np.vdot(wk, Af @ wk)
            if (root.real * ray.real + root.imag * ray.imag) < 0.0:
                root = -root
            mu_fb[k] = root
            k += 1

        mu_fb, W = _sort_eigenpairs(mu_fb, W)
        try:
            A_fb = np.real(W @ np.diag(mu_fb) @ np.linalg.inv(W))
        except np.linalg.LinAlgError:
            A_fb = Af
        Xp_Vr_Sinv = (Xp_arr @ Vr) / Sr[np.newaxis, :]
        Phi = Xp_Vr_Sinv @ W
        omega = np.where(np.abs(mu_fb) > 1e-15, np.log(mu_fb) / self.dt, -1e6 + 0.0j)
        return {
            "r": r_eff, "Af": Af, "Ab": Ab, "Atilde": A_fb,
            "mu": mu_fb, "omega": omega, "Phi": Phi, "Ur": Ur,
        }

    def fit_tlsdmd(self, X, Xp, rank=None):
        """Total Least-Squares DMD (Hemati et al. 2017) via joint row-space projector P_r = V_{Z,r} V_{Z,r}^*."""
        X_arr = np.asarray(X, dtype=float)
        Xp_arr = np.asarray(Xp, dtype=float)
        Z = np.vstack([X_arr, Xp_arr])
        _, Sz, Vzt = np.linalg.svd(Z, full_matrices=False)
        Vz = Vzt.T
        r_eff = max(1, min(int(rank) if rank is not None else Sz.size, Sz.size))
        Vq = Vz[:, :r_eff]
        P_r = Vq @ Vq.T
        X_clean = X_arr @ P_r
        Xp_clean = Xp_arr @ P_r
        res = self.fit_exact(X_clean, Xp_clean, rank=r_eff, X_full=X_arr)
        res["Vq"] = Vq
        res["P_r"] = P_r
        res["Sz"] = Sz
        return res

    def fit_dmdc(self, X, Xp, U_ctrl, rank=None, p_rank=None):
        """DMD with Control (Proctor et al. 2016) separating unforced plant A from input matrix B."""
        X_arr = np.asarray(X, dtype=float)
        Xp_arr = np.asarray(Xp, dtype=float)
        U_arr = np.atleast_2d(np.asarray(U_ctrl, dtype=float))
        n, m = X_arr.shape
        q = U_arr.shape[0]
        if U_arr.shape[1] != m:
            raise ValueError("U_ctrl must have the same number of snapshot columns as X")

        Omega = np.vstack([X_arr, U_arr])
        U_om, S_om, Vt_om = np.linalg.svd(Omega, full_matrices=False)
        V_om = Vt_om.T
        om_tol = self.tol * (float(S_om[0]) if S_om.size > 0 else 1.0)
        p_pos = int(np.sum(S_om > om_tol))
        p_eff = max(1, min(int(p_rank) if p_rank is not None else p_pos, max(1, p_pos)))
        U1 = U_om[:n, :p_eff]
        U2 = U_om[n:, :p_eff]
        S_om_p = S_om[:p_eff]
        V_om_p = V_om[:, :p_eff]

        U_hat, S_hat, _ = np.linalg.svd(Xp_arr, full_matrices=False)
        xp_tol = self.tol * (float(S_hat[0]) if S_hat.size > 0 else 1.0)
        r_pos = int(np.sum(S_hat > xp_tol))
        r_eff = max(1, min(int(rank) if rank is not None else r_pos, max(1, r_pos)))
        U_hat_r = U_hat[:, :r_eff]

        Xp_V_Sinv = (Xp_arr @ V_om_p) / S_om_p[np.newaxis, :]
        Atilde = U_hat_r.T @ Xp_V_Sinv @ (U1.T @ U_hat_r)
        Btilde = U_hat_r.T @ Xp_V_Sinv @ U2.T

        if r_eff >= n:
            A = Xp_V_Sinv @ U1.T
            B = Xp_V_Sinv @ U2.T
        else:
            A = U_hat_r @ Atilde @ U_hat_r.T
            B = U_hat_r @ Btilde

        mu_raw, W_raw = np.linalg.eig(Atilde)
        mu, W = _sort_eigenpairs(mu_raw, W_raw)
        Phi = Xp_V_Sinv @ (U1.T @ U_hat_r) @ W
        resid = float(np.linalg.norm(Xp_arr - (A @ X_arr + B @ U_arr), ord="fro"))
        rel_err = resid / max(1e-15, float(np.linalg.norm(Xp_arr, ord="fro")))

        def simulate(x0, u_seq):
            u_m = np.atleast_2d(np.asarray(u_seq, dtype=float))
            steps = u_m.shape[1]
            out = np.zeros((n, steps + 1), dtype=float)
            out[:, 0] = np.asarray(x0, dtype=float).reshape(n)
            for k in range(steps):
                out[:, k + 1] = A @ out[:, k] + B @ u_m[:, k]
            return out

        return {
            "A": A, "B": B, "Atilde": Atilde, "Btilde": Btilde,
            "U_hat": U_hat_r, "mu": mu, "Phi": Phi,
            "residual_norm": resid, "rel_error": rel_err,
            "r": r_eff, "p": p_eff, "simulate": simulate,
        }

    def fit_edmd(self, X, Xp, lift_fn, reg=0.0):
        """Extended DMD with Tikhonov ridge damping K_alpha = Psi_Xp Psi_X^* (Psi_X Psi_X^* + alpha I)^{-1}."""
        X_arr = np.asarray(X, dtype=float)
        Xp_arr = np.asarray(Xp, dtype=float)
        n, m = X_arr.shape
        Psi = np.column_stack([np.asarray(lift_fn(X_arr[:, k]), dtype=float) for k in range(m)])
        Psi_p = np.column_stack([np.asarray(lift_fn(Xp_arr[:, k]), dtype=float) for k in range(m)])
        p_dim = Psi.shape[0]
        alpha = max(0.0, float(reg))

        U, S, Vt = np.linalg.svd(Psi, full_matrices=False)
        s_tol = 1e-12 * max(p_dim, m) * (float(S[0]) if S.size > 0 else 1.0)
        if alpha > 0.0:
            filt = S / (S * S + alpha)
        else:
            filt = np.where(S > s_tol, 1.0 / np.maximum(S, 1e-30), 0.0)
        Psi_pinv = (Vt.T * filt[np.newaxis, :]) @ U.T
        K = Psi_p @ Psi_pinv
        C = X_arr @ Psi_pinv
        G = Psi @ Psi.T
        cond_G = float(np.linalg.cond(G + alpha * np.eye(p_dim)))
        mu_raw, W_raw = np.linalg.eig(K)
        mu, W = _sort_eigenpairs(mu_raw, W_raw)
        rel_err = float(np.linalg.norm(Psi_p - K @ Psi, ord="fro")) / max(1e-15, float(np.linalg.norm(Psi_p, ord="fro")))

        def predict(x0, steps):
            z = np.asarray(lift_fn(np.asarray(x0, dtype=float)), dtype=float)
            states = np.zeros((n, int(steps) + 1), dtype=float)
            states[:, 0] = np.asarray(x0, dtype=float).reshape(n)
            for k in range(int(steps)):
                z = K @ z
                if not np.all(np.isfinite(z)) or float(np.max(np.abs(z))) > 1e6:
                    states[:, k + 1:] = np.nan
                    break
                states[:, k + 1] = C @ z
            return states

        return {
            "K": K, "C": C, "Psi": Psi, "Psi_p": Psi_p, "G": G,
            "cond_G": cond_G, "mu": mu, "W": W, "rel_error": rel_err,
            "max_eig_abs": float(np.max(np.abs(mu))) if mu.size else 0.0,
            "predict": predict,
        }

    def fit_spdmd(self, Phi, mu, X_full, gamma=0.0):
        """Sparsity-promoting DMD (Jovanovic et al. 2014) via complex ADMM + support polishing."""
        Phi_c = np.asarray(Phi, dtype=np.complex128)
        mu_arr = np.asarray(mu, dtype=np.complex128).reshape(-1)
        X_c = np.asarray(X_full, dtype=np.complex128)
        r = mu_arr.size
        gam = max(0.0, float(gamma))
        x_norm = max(1e-15, float(np.linalg.norm(X_c, ord="fro")))

        gram = dmd_gram_system(Phi_c, mu_arr, X_c)
        P, q, V = gram["P"], gram["q"], gram["V"]
        gamma_max = float(2.0 * np.max(np.abs(q))) if r > 0 else 0.0
        tr_p = float(np.real(np.trace(P))) / float(max(1, r))
        tiny_reg = 1e-12 * max(1.0, abs(tr_p))

        b_dense = compute_optimal_amplitudes(Phi_c, mu_arr, X_c, reg=0.0)
        active = np.zeros(r, dtype=bool)
        b_pol = np.zeros(r, dtype=np.complex128)

        if gam <= 1e-14:
            active[:] = True
            b_pol = b_dense.copy()
        elif gam < gamma_max * (1.0 + 1e-9):
            rho = max(abs(tr_p), 1e-6)
            P_rho_inv = np.linalg.inv(P + rho * np.eye(r, dtype=np.complex128))
            b_cur = b_dense.copy()
            z_cur = b_dense.copy()
            u_cur = np.zeros(r, dtype=np.complex128)
            kappa = gam / (2.0 * rho)
            tol_admm = 1e-7 * max(1e-12, float(np.linalg.norm(b_dense)))

            for _ in range(450):
                b_cur = P_rho_inv @ (q + rho * (z_cur - u_cur))
                v_arg = b_cur + u_cur
                mag = np.abs(v_arg)
                z_old = z_cur.copy()
                scale = np.where(mag > kappa, (mag - kappa) / np.maximum(mag, 1e-30), 0.0)
                z_cur = v_arg * scale
                u_cur = u_cur + (b_cur - z_cur)
                if float(np.linalg.norm(b_cur - z_cur)) < tol_admm and float(np.linalg.norm(z_cur - z_old)) < tol_admm:
                    break

            max_z = float(np.max(np.abs(z_cur))) if r > 0 else 0.0
            active = np.abs(z_cur) > (1e-6 * max(1.0, max_z))

            # Keep complex-conjugate pairs coupled so reconstructions stay strictly real
            for k in range(r - 1):
                if (
                    abs(mu_arr[k].imag) > 1e-9
                    and abs(mu_arr[k].real - mu_arr[k + 1].real) < 1e-8
                    and abs(mu_arr[k].imag + mu_arr[k + 1].imag) < 1e-8
                ):
                    if active[k] or active[k + 1]:
                        active[k] = True
                        active[k + 1] = True

            supp = np.where(active)[0]
            if supp.size > 0:
                P_s = P[np.ix_(supp, supp)].copy()
                q_s = q[supp]
                try:
                    b_s = np.linalg.solve(P_s, q_s)
                except np.linalg.LinAlgError:
                    P_s[np.diag_indices(supp.size)] += tiny_reg
                    b_s = np.linalg.lstsq(P_s, q_s, rcond=None)[0]
                b_pol[supp] = b_s

        recon = np.real(Phi_c @ (b_pol[:, np.newaxis] * V))
        abs_err = float(np.linalg.norm(np.real(X_c) - recon, ord="fro"))
        return {
            "b": b_pol, "b_dense": b_dense, "active_mask": active,
            "nnz": int(np.sum(active)), "abs_error": abs_err,
            "rel_error": abs_err / x_norm, "gamma": gam, "gamma_max": gamma_max,
        }

    def fit_pidmd(self, X, Xp, manifold="orthogonal", rank=None):
        """Physics-informed DMD (Baddoo et al. 2023) on structured matrix manifolds."""
        X_arr = np.asarray(X, dtype=float)
        Xp_arr = np.asarray(Xp, dtype=float)
        mode = str(manifold).lower()
        n, m = X_arr.shape

        if mode in ("circulant", "shift", "toeplitz_periodic"):
            Xh = np.fft.fft(X_arr, axis=0) / math.sqrt(float(n))
            Yh = np.fft.fft(Xp_arr, axis=0) / math.sqrt(float(n))
            num = np.sum(Yh * Xh.conj(), axis=1)
            den = np.sum(np.abs(Xh) ** 2, axis=1)
            a_hat = np.where(den > 1e-24, num / np.maximum(den, 1e-30), 0.0 + 0.0j)
            first_col = np.real(np.fft.ifft(a_hat))
            idx = (np.arange(n)[:, np.newaxis] - np.arange(n)[np.newaxis, :]) % n
            A = first_col[idx]
            mu, _ = _sort_eigenpairs(a_hat, np.eye(n, dtype=np.complex128))
            resid = float(np.linalg.norm(Xp_arr - A @ X_arr, ord="fro"))
            rel_err = resid / max(1e-15, float(np.linalg.norm(Xp_arr, ord="fro")))
            return {
                "manifold": "circulant", "A": A, "Ar": A, "Ur": np.eye(n),
                "first_col": first_col, "mu": mu, "rel_error": rel_err,
                "free_params": int(n),
            }

        U, S, _ = np.linalg.svd(X_arr, full_matrices=False)
        s_tol = self.tol * (float(S[0]) if S.size > 0 else 1.0)
        r_pos = int(np.sum(S > s_tol))
        r_eff = max(1, min(int(rank) if rank is not None else r_pos, max(1, r_pos)))
        Ur = U[:, :r_eff]
        Xr = Ur.T @ X_arr
        Yr = Ur.T @ Xp_arr

        if mode in ("orthogonal", "unitary"):
            Up, _, Vpt = np.linalg.svd(Yr @ Xr.T, full_matrices=False)
            Ar = Up @ Vpt
            free_p = int(r_eff * (r_eff - 1) // 2)
        elif mode in ("symmetric", "self-adjoint"):
            C = Xr @ Xr.T
            d, Q = np.linalg.eigh(C)
            rhs = Yr @ Xr.T + Xr @ Yr.T
            M = Q.T @ rhs @ Q
            denom = d[:, np.newaxis] + d[np.newaxis, :]
            d_tol = 1e-14 * max(1.0, float(np.max(np.abs(d))))
            Ahat = np.where(np.abs(denom) > d_tol, M / np.where(np.abs(denom) > d_tol, denom, 1.0), 0.0)
            Ar = Q @ Ahat @ Q.T
            Ar = 0.5 * (Ar + Ar.T)
            free_p = int(r_eff * (r_eff + 1) // 2)
        elif mode in ("skew", "skew-symmetric"):
            C = Xr @ Xr.T
            d, Q = np.linalg.eigh(C)
            rhs = Yr @ Xr.T - Xr @ Yr.T
            M = Q.T @ rhs @ Q
            denom = d[:, np.newaxis] + d[np.newaxis, :]
            d_tol = 1e-14 * max(1.0, float(np.max(np.abs(d))))
            Ahat = np.where(np.abs(denom) > d_tol, M / np.where(np.abs(denom) > d_tol, denom, 1.0), 0.0)
            np.fill_diagonal(Ahat, 0.0)
            Ar = Q @ Ahat @ Q.T
            Ar = 0.5 * (Ar - Ar.T)
            free_p = int(r_eff * (r_eff - 1) // 2)
        else:
            Ar = Yr @ np.linalg.pinv(Xr, rcond=self.tol)
            free_p = int(r_eff * r_eff)

        A = Ur @ Ar @ Ur.T
        mu_raw, W_raw = np.linalg.eig(Ar)
        mu, W = _sort_eigenpairs(mu_raw, W_raw)
        resid = float(np.linalg.norm(Xp_arr - A @ X_arr, ord="fro"))
        rel_err = resid / max(1e-15, float(np.linalg.norm(Xp_arr, ord="fro")))
        return {
            "manifold": mode, "A": A, "Ar": Ar, "Ur": Ur,
            "mu": mu, "Phi": Ur @ W, "rel_error": rel_err,
            "free_params": free_p,
        }


# Functional convenience wrappers
def exact_dmd(X, Xp, rank=None, dt=1.0, X_full=None, reg=0.0):
    return DMDSolver(dt=dt).fit_exact(X, Xp, rank=rank, X_full=X_full, reg=reg)


def fb_dmd(X, Xp, rank=None, dt=1.0):
    return DMDSolver(dt=dt).fit_fbdmd(X, Xp, rank=rank)


def tls_dmd(X, Xp, rank=None, dt=1.0):
    return DMDSolver(dt=dt).fit_tlsdmd(X, Xp, rank=rank)


def dmdc_fit(X, Xp, U_ctrl, rank=None, p_rank=None, dt=1.0):
    return DMDSolver(dt=dt).fit_dmdc(X, Xp, U_ctrl, rank=rank, p_rank=p_rank)


def edmd_fit(X, Xp, lift_fn, reg=0.0, dt=1.0):
    return DMDSolver(dt=dt).fit_edmd(X, Xp, lift_fn, reg=reg)


def sp_dmd(Phi, mu, X_full, gamma=0.0):
    return DMDSolver().fit_spdmd(Phi, mu, X_full, gamma=gamma)


def pidmd_fit(X, Xp, manifold="orthogonal", rank=None, dt=1.0):
    return DMDSolver(dt=dt).fit_pidmd(X, Xp, manifold=manifold, rank=rank)


def build_hankel(series, delays):
    """Build block-Hankel time-delay matrix H with q = delays lagged rows."""
    q = max(1, int(delays))
    arr = np.asarray(series, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    n_ch, n_t = arr.shape
    ncols = n_t - q + 1
    if ncols < 1:
        raise ValueError("delays exceeds available time samples")
    H = np.zeros((n_ch * q, ncols), dtype=float)
    for lag in range(q):
        H[lag * n_ch:(lag + 1) * n_ch, :] = arr[:, lag:lag + ncols]
    return H


def hankel_dmd(series, delays, rank=None, dt=1.0):
    """Run Exact DMD on the time-delay Hankel matrix H = [H0, H1]."""
    H = build_hankel(series, delays)
    H0 = H[:, :-1]
    H1 = H[:, 1:]
    res = exact_dmd(H0, H1, rank=rank, dt=dt, X_full=H)
    res["H"] = H
    res["H0"] = H0
    res["H1"] = H1
    res["delays"] = int(delays)
    return res


# ---------------------------------------------------------------------------
# 2. Canonical Physical Benchmarks for Scenes 01 through 15
# ---------------------------------------------------------------------------

def mixed_spacetime_modes(n_x=48, n_t=64, dt=0.08):
    """Two non-orthogonal traveling spatial waves with distinct frequencies and decay rates (Scenes 01-02)."""
    x = np.linspace(-3.5, 3.5, int(n_x))
    t = np.arange(int(n_t), dtype=float) * float(dt)

    # Complex traveling wave packets give true rank-4 space-time snapshots (2 conjugate pairs)
    # Non-orthogonal spatial overlap guarantees POD mixes both frequencies
    phi1 = np.exp(-0.42 * ((x + 0.85) ** 2)) * np.exp(1j * 0.95 * x)
    phi1 = phi1 / np.linalg.norm(phi1)
    phi2 = np.exp(-0.50 * ((x - 0.65) ** 2)) * np.exp(1j * 1.85 * x) + 0.42 * phi1
    phi2 = phi2 / np.linalg.norm(phi2)

    f1, sigma1 = 0.42, -0.09
    f2, sigma2 = 1.18, -0.26

    w1 = sigma1 + 1j * 2.0 * math.pi * f1
    w2 = sigma2 + 1j * 2.0 * math.pi * f2

    U1 = 1.35 * np.real(np.outer(phi1, np.exp(w1 * t)))
    U2 = 1.05 * np.real(np.outer(phi2, np.exp(w2 * t + 0.4j)))
    X_full = U1 + U2
    X, Xp = X_full[:, :-1], X_full[:, 1:]

    # POD spatial and temporal factors
    U_pod, S_pod, Vt_pod = np.linalg.svd(X_full, full_matrices=False)
    pod_time1 = S_pod[0] * Vt_pod[0]
    pod_time2 = S_pod[1] * Vt_pod[1]

    # Single-probe FFT spectrum (drops spatial shape & decay rate)
    probe_idx = n_x // 2
    fft_freqs = np.fft.rfftfreq(int(n_t), d=float(dt))
    fft_amp = np.abs(np.fft.rfft(X_full[probe_idx])) / float(n_t)

    # Exact DMD rank-4 fit (2 complex conjugate pairs)
    dmd = exact_dmd(X, Xp, rank=4, dt=dt, X_full=X_full)
    pos_idx = [k for k in range(dmd["r"]) if dmd["freq"][k] > 1e-4]
    pos_idx.sort(key=lambda k: dmd["freq"][k])

    return {
        "x": x, "t": t, "dt": float(dt),
        "phi1": phi1, "phi2": phi2,
        "f1": f1, "sigma1": sigma1, "f2": f2, "sigma2": sigma2,
        "U1": U1, "U2": U2, "X_full": X_full,
        "U_pod": U_pod, "S_pod": S_pod, "pod_time1": pod_time1, "pod_time2": pod_time2,
        "fft_freqs": fft_freqs, "fft_amp": fft_amp,
        "dmd": dmd, "pos_mode_indices": pos_idx,
        "overlap_cos": float(abs(np.vdot(phi1, phi2))),
    }


def noisy_lowrank_snapshots(n_x=40, n_t=48, dt=0.08, noise_std=0.055, seed=7):
    """Rank-4 waving signal plus isotropic sensor noise for SVD elbow and Exact vs Projected residuals."""
    rng = np.random.default_rng(int(seed))
    base = mixed_spacetime_modes(n_x=n_x, n_t=n_t, dt=dt)
    X_clean = base["X_full"]
    X_noisy = X_clean + float(noise_std) * rng.standard_normal(X_clean.shape)
    X = X_noisy[:, :-1]
    Xp = X_noisy[:, 1:]
    _, S, _ = np.linalg.svd(X, full_matrices=False)
    gd = gavish_donoho_threshold(S, X.shape[0], X.shape[1])
    dmd = exact_dmd(X, Xp, rank=4, dt=dt, X_full=X_noisy)
    return {
        "X_clean": X_clean, "X_noisy": X_noisy, "X": X, "Xp": Xp,
        "S": S, "gd": gd, "dmd": dmd,
    }


def nyquist_aliasing_demo(dt=0.25, f_true=2.80, t_end=2.5):
    """True fast wave f_true > f_Nyq = 1/(2*dt) folding into slower aliased frequency at samples k*dt."""
    f_nyq = 0.5 / float(dt)
    fs = 1.0 / float(dt)
    # Fold f_true into [-f_Nyq, f_Nyq]
    f_fold = ((float(f_true) + f_nyq) % fs) - f_nyq
    f_alias = abs(f_fold)
    t_dense = np.linspace(0.0, float(t_end), 400)
    t_samp = np.arange(0.0, float(t_end) + 1e-9, float(dt))
    y_true = np.cos(2.0 * math.pi * float(f_true) * t_dense)
    y_samp = np.cos(2.0 * math.pi * float(f_true) * t_samp)
    y_alias = np.cos(2.0 * math.pi * f_fold * t_dense)
    return {
        "dt": float(dt), "f_nyq": f_nyq, "f_true": float(f_true),
        "f_alias": f_alias, "t_dense": t_dense, "t_samp": t_samp,
        "y_true": y_true, "y_samp": y_samp, "y_alias": y_alias,
    }


def forecast_amplitude_comparison(n_x=28, n_train=36, n_total=64, dt=0.10, frame1_noise=0.28, seed=11):
    """Compare noisy frame-1 amplitudes b_0 = Phi^+ x_1 vs optimal all-frame Vandermonde weights b_opt."""
    rng = np.random.default_rng(int(seed))
    base = mixed_spacetime_modes(n_x=n_x, n_t=n_total, dt=dt)
    X_true = base["X_full"]
    X_train = X_true[:, :int(n_train)].copy()
    # Corrupt only the very first measured frame to show frame-1 sensitivity of b_0
    X_train_noisy = X_train.copy()
    X_train_noisy[:, 0] += float(frame1_noise) * rng.standard_normal(int(n_x))

    # Extract modes from clean interior pairs so only amplitude estimation differs cleanly
    dmd = exact_dmd(X_train[:, :-1], X_train[:, 1:], rank=4, dt=dt, X_full=X_train_noisy)
    b_init_noisy = np.linalg.lstsq(dmd["Phi"], X_train_noisy[:, 0].astype(np.complex128), rcond=None)[0]
    b_opt = dmd["b_opt"]
    t_all = base["t"]
    exps = np.exp(np.outer(dmd["omega"], t_all))
    pred_init = np.real(dmd["Phi"] @ (b_init_noisy[:, np.newaxis] * exps))
    pred_opt = np.real(dmd["Phi"] @ (b_opt[:, np.newaxis] * exps))

    fut = slice(int(n_train), int(n_total))
    err_init = float(np.linalg.norm(X_true[:, fut] - pred_init[:, fut], ord="fro")) / float(np.linalg.norm(X_true[:, fut], ord="fro"))
    err_opt = float(np.linalg.norm(X_true[:, fut] - pred_opt[:, fut], ord="fro")) / float(np.linalg.norm(X_true[:, fut], ord="fro"))
    return {
        "t": t_all, "n_train": int(n_train), "X_true": X_true,
        "X_train_noisy": X_train_noisy, "pred_init": pred_init, "pred_opt": pred_opt,
        "b_init_noisy": b_init_noisy, "b_opt": b_opt,
        "err_init": err_init, "err_opt": err_opt, "dmd": dmd,
    }


def cylinder_wake_snapshots(nx=24, ny=14, n_t=36, dt=0.10, f_st=0.50):
    """Coherent 2D alternating-vortex Karman wake street: steady mean + Strouhal f_St + harmonics 2*f_St, 3*f_St."""
    x = np.linspace(-1.0, 6.2, int(nx))
    y = np.linspace(-2.0, 2.0, int(ny))
    XX, YY = np.meshgrid(x, y)  # shape (ny, nx)

    r_cyl = np.sqrt(XX ** 2 + YY ** 2)
    cyl_mask = 1.0 - np.exp(-((r_cyl / 0.46) ** 6))
    wake_env = np.clip((XX - 0.15) / 1.15, 0.0, 1.0) * np.exp(-0.15 * np.maximum(0.0, XX - 0.45))

    # Steady opposite-sign recirculation shear layers trailing cylinder shoulders (mu_0 = 1)
    phi0 = (
        -1.25 * np.exp(-0.42 * np.maximum(0.0, XX - 0.10))
        * np.tanh(YY / 0.35) * np.exp(-0.95 * ((np.abs(YY) - 0.46) ** 2))
        * np.clip((XX + 0.05) / 0.55, 0.0, 1.0) * cyl_mask
    )

    # Genuine 2D staggered double-row alternating Karman vortex shedding mode at f_St
    y0 = 0.50 + 0.048 * np.maximum(0.0, XX - 0.5)
    sig_y = 0.34 + 0.025 * np.maximum(0.0, XX - 0.5)
    upper_row = np.exp(-((YY - y0) ** 2) / (2.0 * sig_y ** 2))
    lower_row = np.exp(-((YY + y0) ** 2) / (2.0 * sig_y ** 2))
    kx1 = 1.65
    phase1 = kx1 * XX + 0.28 * (YY ** 2)
    phi1 = 1.32 * wake_env * cyl_mask * (
        upper_row * np.exp(1j * phase1)
        + lower_row * np.exp(1j * (phase1 + 0.72 * math.pi))
    )

    # Second harmonic double-row shear-layer mode at 2*f_St (antisymmetric pairing)
    kx2 = 2.0 * kx1
    phase2 = kx2 * XX + 0.22 * (YY ** 2)
    phi2 = 0.46 * wake_env * cyl_mask * (
        upper_row * np.exp(1j * phase2)
        - lower_row * np.exp(1j * (phase2 + 0.25 * math.pi))
    )

    # Third harmonic finer staggered vortex core mode at 3*f_St
    kx3 = 3.0 * kx1
    phase3 = kx3 * XX + 0.18 * (YY ** 2)
    phi3 = 0.24 * wake_env * cyl_mask * (
        upper_row * np.exp(1j * phase3)
        + lower_row * np.exp(1j * (phase3 + 0.72 * math.pi))
    )

    t = np.arange(int(n_t), dtype=float) * float(dt)
    frames = np.zeros((int(n_t), int(ny), int(nx)), dtype=float)
    cols = np.zeros((int(nx) * int(ny), int(n_t)), dtype=float)
    for k, tk in enumerate(t):
        field = (
            phi0
            + 2.0 * np.real(phi1 * np.exp(1j * 2.0 * math.pi * float(f_st) * tk))
            + 2.0 * np.real(phi2 * np.exp(1j * 4.0 * math.pi * float(f_st) * tk))
            + 2.0 * np.real(phi3 * np.exp(1j * 6.0 * math.pi * float(f_st) * tk))
        )
        frames[k] = field
        cols[:, k] = field.reshape(-1)

    dmd = exact_dmd(cols[:, :-1], cols[:, 1:], rank=7, dt=dt, X_full=cols)
    # Identify mean mode (freq ~ 0), primary f_St, and harmonics 2*f_St and 3*f_St
    abs_f = np.abs(dmd["freq"])
    idx_mean = int(np.argmin(abs_f))
    idx_h1 = int(np.argmin(np.abs(dmd["freq"] - float(f_st))))
    idx_h2 = int(np.argmin(np.abs(dmd["freq"] - 2.0 * float(f_st))))
    idx_h3 = int(np.argmin(np.abs(dmd["freq"] - 3.0 * float(f_st))))

    mode_mean = np.real(dmd["Phi"][:, idx_mean]).reshape(int(ny), int(nx))
    mode_h1 = dmd["Phi"][:, idx_h1].reshape(int(ny), int(nx))
    mode_h2 = dmd["Phi"][:, idx_h2].reshape(int(ny), int(nx))
    mode_h3 = dmd["Phi"][:, idx_h3].reshape(int(ny), int(nx))
    return {
        "x": x, "y": y, "XX": XX, "YY": YY, "t": t, "dt": float(dt), "f_st": float(f_st),
        "cyl_center": (0.0, 0.0), "cyl_radius": 0.46,
        "frames": frames, "cols": cols, "dmd": dmd,
        "mode_mean": mode_mean, "mode_h1": mode_h1, "mode_h2": mode_h2, "mode_h3": mode_h3,
        "phase_h1": np.angle(mode_h1),
        "idx_mean": idx_mean, "idx_h1": idx_h1, "idx_h2": idx_h2, "idx_h3": idx_h3,
    }


def exact_koopman_closure(lam1=-0.25, lam2=-1.20, dt=0.10, n_steps=40, x0=(1.2, 0.9)):
    """Exact 3x3 linear Koopman closure for x1' = lam1 x1, x2' = lam2 (x2 - x1^2) (Slide 18)."""
    l1, l2 = float(lam1), float(lam2)
    b = l2 / (l2 - 2.0 * l1)
    t = np.arange(int(n_steps) + 1, dtype=float) * float(dt)
    x1_0, x2_0 = float(x0[0]), float(x0[1])

    # Exact closed solution
    x1 = x1_0 * np.exp(l1 * t)
    phi2_0 = x2_0 - b * (x1_0 ** 2)
    x2 = phi2_0 * np.exp(l2 * t) + b * (x1 ** 2)
    phi1 = x1.copy()
    phi2 = x2 - b * (x1 ** 2)

    # Discrete 3x3 linear Koopman matrix K_dt = exp(G * dt) on z = [x1, x2, x1^2]
    e1 = math.exp(l1 * float(dt))
    e2 = math.exp(l2 * float(dt))
    e12 = math.exp(2.0 * l1 * float(dt))
    K_dt = np.array([
        [e1, 0.0, 0.0],
        [0.0, e2, b * (e12 - e2)],
        [0.0, 0.0, e12],
    ], dtype=float)
    Z = np.vstack([x1, x2, x1 ** 2])
    Z_roll = np.zeros_like(Z)
    Z_roll[:, 0] = Z[:, 0]
    for k in range(int(n_steps)):
        Z_roll[:, k + 1] = K_dt @ Z_roll[:, k]
    closure_err = float(np.max(np.abs(Z_roll - Z)))
    return {
        "t": t, "x1": x1, "x2": x2, "phi1": phi1, "phi2": phi2,
        "b": b, "K_dt": K_dt, "Z": Z, "closure_err": closure_err,
    }


def duffing_oscillator_snapshots(n_cases=16, n_steps=34, dt=0.08, delta=0.22, beta=1.35, seed=5):
    """Generate RK4 nonlinear Duffing oscillator snapshot pairs for EDMD and ridge tests."""
    rng = np.random.default_rng(int(seed))

    def rhs(s):
        x, v = float(s[0]), float(s[1])
        return np.array([v, -float(delta) * v - x - float(beta) * (x ** 3)], dtype=float)

    def step_rk4(s, h):
        k1 = rhs(s)
        k2 = rhs(s + 0.5 * h * k1)
        k3 = rhs(s + 0.5 * h * k2)
        k4 = rhs(s + h * k3)
        return s + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    xs_list, xps_list = [], []
    for _ in range(int(n_cases)):
        s = np.array([rng.uniform(-1.35, 1.35), rng.uniform(-1.35, 1.35)], dtype=float)
        for _ in range(int(n_steps)):
            s_next = step_rk4(s, float(dt))
            xs_list.append(s)
            xps_list.append(s_next)
            s = s_next

    # Dedicated unseen test path
    s_test = np.array([1.25, 0.15], dtype=float)
    test_path = np.zeros((2, 65), dtype=float)
    test_path[:, 0] = s_test
    for k in range(64):
        test_path[:, k + 1] = step_rk4(test_path[:, k], float(dt))

    return {
        "X": np.column_stack(xs_list),
        "Xp": np.column_stack(xps_list),
        "test_path": test_path,
        "t_test": np.arange(65, dtype=float) * float(dt),
        "dt": float(dt),
    }


def make_poly_lift(degree=3):
    """2D polynomial observable dictionary up to given degree (includes linear states x, v first)."""
    deg = int(degree)

    def lift(s):
        x, v = float(s[0]), float(s[1])
        feats = [1.0, x, v]
        for total_d in range(2, deg + 1):
            for p_x in range(total_d, -1, -1):
                p_v = total_d - p_x
                feats.append((x ** p_x) * (v ** p_v))
        return np.asarray(feats, dtype=float)

    return lift


def make_rbf_lift(n_centers=20, gamma_rbf=1.2, seed=19):
    """2D linear + radial basis function observable dictionary for EDMD conditioning tests."""
    rng = np.random.default_rng(int(seed))
    centers = rng.uniform(-1.2, 1.2, size=(int(n_centers), 2))
    g = float(gamma_rbf)

    def lift(s):
        x, v = float(s[0]), float(s[1])
        diff = centers - np.array([x, v])
        r2 = np.sum(diff * diff, axis=1)
        rbfs = np.exp(-g * r2)
        return np.concatenate([np.array([1.0, x, v]), rbfs])

    return lift


def lorenz_havok_analysis(n_steps=2600, dt=0.015, delays=45, rank=5, burn=400):
    """3D Lorenz chaotic system + time-delay Hankel SVD + HAVOK linear core & forcing spikes."""
    sig, rho, beta = 10.0, 28.0, 8.0 / 3.0

    def rhs(s):
        x, y, z = float(s[0]), float(s[1]), float(s[2])
        return np.array([sig * (y - x), x * (rho - z) - y, x * y - beta * z], dtype=float)

    total = int(burn) + int(n_steps)
    state = np.array([-8.0, 8.0, 27.0], dtype=float)
    pts = np.zeros((total, 3), dtype=float)
    h = float(dt)
    for k in range(total):
        pts[k] = state
        k1 = rhs(state)
        k2 = rhs(state + 0.5 * h * k1)
        k3 = rhs(state + 0.5 * h * k2)
        k4 = rhs(state + h * k3)
        state = state + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    xyz = pts[int(burn):]
    x_obs = xyz[:, 0]
    H = build_hankel(x_obs, int(delays))
    _, S, Vt = np.linalg.svd(H, full_matrices=False)
    r_eff = max(3, min(int(rank), Vt.shape[0]))
    V = Vt[:r_eff, :].T  # shape (ncols, r_eff)

    # Central finite difference dV/dt on interior points
    dV = (V[2:, :] - V[:-2, :]) / (2.0 * h)
    V_mid = V[1:-1, :]
    V_lin = V_mid[:, :r_eff - 1]
    v_force = V_mid[:, r_eff - 1]
    dV_lin = dV[:, :r_eff - 1]

    # Regression d/dt(v_{1:r-1}) = A_H v_{1:r-1} + b_H v_r
    Reg = np.column_stack([V_lin, v_force])
    coef = np.linalg.lstsq(Reg, dV_lin, rcond=None)[0]  # (r_eff, r_eff - 1)
    A_H = coef[:r_eff - 1, :].T
    b_H = coef[r_eff - 1, :]
    dV_pred = V_lin @ A_H.T + np.outer(v_force, b_H)
    r2_num = float(np.sum((dV_lin - dV_pred) ** 2))
    r2_den = max(1e-15, float(np.sum((dV_lin - np.mean(dV_lin, axis=0)) ** 2)))
    r2_linear = 1.0 - r2_num / r2_den

    # Detect heavy-tailed forcing spikes |v_r| > 2.0 * std(v_r)
    v_std = max(1e-12, float(np.std(v_force)))
    thresh = 2.0 * v_std
    burst_mask = np.abs(v_force) > thresh
    t_mid = np.arange(V_mid.shape[0], dtype=float) * h
    xyz_aligned = xyz[1:1 + V_mid.shape[0]]

    return {
        "xyz": xyz_aligned, "t": t_mid, "dt": h,
        "S": S, "V": V_mid, "v_force": v_force, "thresh": thresh,
        "burst_mask": burst_mask, "A_H": A_H, "b_H": b_H,
        "r2_linear": r2_linear,
    }


def forced_system_benchmark(n_steps=80, b_gain=0.95, seed=21):
    """Compare biased plain DMD against exact DMDc on a forced 2D damped rotary plant."""
    rng = np.random.default_rng(int(seed))
    r_true = 0.94
    th_true = 0.42
    A_true = r_true * np.array([
        [math.cos(th_true), -math.sin(th_true)],
        [math.sin(th_true), math.cos(th_true)],
    ], dtype=float)
    B_true = float(b_gain) * np.array([[0.85], [-0.45]], dtype=float)

    # Correlated forcing u_k shifts naive DMD poles strongly unless separated by DMDc
    X_all = np.zeros((2, int(n_steps) + 1), dtype=float)
    U_ctrl = np.zeros((1, int(n_steps)), dtype=float)
    X_all[:, 0] = np.array([1.2, -0.4], dtype=float)
    for k in range(int(n_steps)):
        u_val = 0.55 * X_all[0, k] + 0.65 * rng.standard_normal()
        U_ctrl[0, k] = u_val
        X_all[:, k + 1] = A_true @ X_all[:, k] + B_true[:, 0] * u_val

    X = X_all[:, :-1]
    Xp = X_all[:, 1:]
    plain = exact_dmd(X, Xp, rank=2, dt=1.0)
    ctrl = dmdc_fit(X, Xp, U_ctrl, rank=2, p_rank=3, dt=1.0)
    mu_true, _ = _sort_eigenpairs(np.linalg.eigvals(A_true), np.eye(2))
    return {
        "A_true": A_true, "B_true": B_true, "mu_true": mu_true,
        "X": X, "Xp": Xp, "U_ctrl": U_ctrl,
        "plain": plain, "dmdc": ctrl,
    }


def noise_bias_benchmark(n_x=16, n_t=120, dt=0.10, noise_std=0.14, seed=31):
    """Noisy rank-4 neutral wave system showing inward std-DMD pole shrinkage fixed by fbDMD and TLS-DMD."""
    rng = np.random.default_rng(int(seed))
    t = np.arange(int(n_t), dtype=float) * float(dt)
    f1, f2 = 0.70, 1.55
    x_grid = np.linspace(0.0, 2.0 * math.pi, int(n_x), endpoint=False)
    p1 = np.exp(1j * x_grid)
    p2 = np.exp(1j * 2.0 * x_grid)
    p1 /= np.linalg.norm(p1)
    p2 /= np.linalg.norm(p2)

    X_clean = (
        1.6 * np.real(np.outer(p1, np.exp(1j * 2.0 * math.pi * f1 * t)))
        + 1.3 * np.real(np.outer(p2, np.exp(1j * 2.0 * math.pi * f2 * t)))
    )
    X_noisy = X_clean + float(noise_std) * rng.standard_normal(X_clean.shape)
    X, Xp = X_noisy[:, :-1], X_noisy[:, 1:]

    std = exact_dmd(X, Xp, rank=4, dt=dt)
    fb = fb_dmd(X, Xp, rank=4, dt=dt)
    tls = tls_dmd(X, Xp, rank=4, dt=dt)
    mu_true = np.array([
        cmath.exp(1j * 2.0 * math.pi * f1 * dt),
        cmath.exp(-1j * 2.0 * math.pi * f1 * dt),
        cmath.exp(1j * 2.0 * math.pi * f2 * dt),
        cmath.exp(-1j * 2.0 * math.pi * f2 * dt),
    ], dtype=np.complex128)
    return {
        "mu_true": mu_true, "std": std, "fb": fb, "tls": tls,
        "mean_r_std": float(np.mean(np.abs(std["mu"]))),
        "mean_r_fb": float(np.mean(np.abs(fb["mu"]))),
        "mean_r_tls": float(np.mean(np.abs(tls["mu"]))),
    }


def spdmd_pareto_benchmark(n_x=24, n_t=54, dt=0.08, seed=13):
    """Build rank-8 wave signal (2 strong + 2 weak conjugate pairs) and sweep gamma for spDMD Pareto front."""
    rng = np.random.default_rng(int(seed))
    x = np.linspace(-2.5, 2.5, int(n_x))
    t = np.arange(int(n_t), dtype=float) * float(dt)
    freqs = (0.40, 1.05, 1.85, 2.55)
    amps = (1.50, 0.95, 0.14, 0.08)
    ks = (0.9, 1.7, 2.5, 3.3)
    X_full = np.zeros((int(n_x), int(n_t)), dtype=float)
    for idx, (fv, av, kv) in enumerate(zip(freqs, amps, ks)):
        shape = np.exp(-0.45 * ((x - (-1.1 + 0.75 * idx)) ** 2)) * np.exp(1j * kv * x)
        shape /= np.linalg.norm(shape)
        X_full += av * np.real(np.outer(shape, np.exp(1j * (2.0 * math.pi * fv * t + 0.3 * idx))))
    X_full += 0.006 * rng.standard_normal(X_full.shape)

    dmd = exact_dmd(X_full[:, :-1], X_full[:, 1:], rank=8, dt=dt, X_full=X_full)
    dense = sp_dmd(dmd["Phi"], dmd["mu"], X_full, gamma=0.0)
    gmax = dense["gamma_max"]
    gammas = np.concatenate([[0.0], np.geomspace(max(1e-4, 1e-3 * gmax), 0.92 * gmax, 14)])
    nnzs, errs, results = [], [], []
    for gv in gammas:
        res = sp_dmd(dmd["Phi"], dmd["mu"], X_full, gamma=float(gv))
        nnzs.append(res["nnz"])
        errs.append(res["rel_error"])
        results.append(res)
    return {
        "dmd": dmd, "gammas": gammas,
        "nnzs": np.asarray(nnzs, dtype=int),
        "errs": np.asarray(errs, dtype=float),
        "results": results,
    }


def mrdmd_burst_demo(n_x=16, n_t=64, dt=0.08):
    """Slow traveling drift plus brief mid-record high-frequency burst isolated by dyadic peeling."""
    x = np.linspace(0.0, 2.0 * math.pi, int(n_x), endpoint=False)
    t = np.arange(int(n_t), dtype=float) * float(dt)
    s_slow = np.exp(1j * x) / np.linalg.norm(np.exp(1j * x))
    s_fast = np.exp(1j * 3.0 * x) / np.linalg.norm(np.exp(1j * 3.0 * x))

    slow_wave = 1.25 * np.real(np.outer(s_slow, np.exp(1j * 2.0 * math.pi * 0.22 * t)))
    t_center = 0.62 * float(t[-1])
    burst_env = np.exp(-((t - t_center) / 0.42) ** 2)
    fast_burst = 1.15 * np.real(np.outer(s_fast, burst_env * np.exp(1j * 2.0 * math.pi * 2.40 * t)))
    X_full = slow_wave + fast_burst

    # Level 0: peel slow modes with |omega| < rho_0
    rho0 = 2.0 * math.pi * 0.75
    dmd0 = exact_dmd(X_full[:, :-1], X_full[:, 1:], rank=4, dt=dt, X_full=X_full)
    slow_mask = np.abs(dmd0["omega"]) < rho0
    slow_recon = dmd0["reconstruct"](t, use_opt=True, active_mask=slow_mask)
    resid0 = X_full - slow_recon

    # Level 1 & Level 2 dyadic window energy map
    win_energies_l1 = [float(np.linalg.norm(resid0[:, :n_t // 2])), float(np.linalg.norm(resid0[:, n_t // 2:]))]
    q_len = int(n_t) // 4
    win_energies_l2 = [float(np.linalg.norm(resid0[:, j * q_len:(j + 1) * q_len])) for j in range(4)]
    peak_q = int(np.argmax(win_energies_l2))
    return {
        "t": t, "X_full": X_full, "slow_wave": slow_wave, "fast_burst": fast_burst,
        "slow_recon": slow_recon, "resid0": resid0,
        "win_energies_l1": win_energies_l1, "win_energies_l2": win_energies_l2,
        "peak_quarter": peak_q,
    }


def conservative_advection_benchmark(n_x=16, n_t=60, noise_std=0.055, seed=41):
    """Periodic shift wave comparing unconstrained DMD vs orthogonal and circulant piDMD."""
    rng = np.random.default_rng(int(seed))
    x = np.linspace(0.0, 1.0, int(n_x), endpoint=False)
    u0 = np.exp(-26.0 * ((np.sin(math.pi * (x - 0.35))) ** 2))
    X_clean = np.zeros((int(n_x), int(n_t)), dtype=float)
    X_clean[:, 0] = u0
    # Exact unitary circular shift by 1 cell per step (energy strictly preserved)
    for k in range(int(n_t) - 1):
        X_clean[:, k + 1] = np.roll(X_clean[:, k], 1)

    X_noisy = X_clean + float(noise_std) * rng.standard_normal(X_clean.shape)
    X, Xp = X_noisy[:, :-1], X_noisy[:, 1:]

    unc = pidmd_fit(X, Xp, manifold="unconstrained", rank=int(n_x))
    orth = pidmd_fit(X, Xp, manifold="orthogonal", rank=int(n_x))
    circ = pidmd_fit(X, Xp, manifold="circulant")

    # Energy rollout over 40 steps from clean u0
    def rollout_energy(A_mat, steps=40):
        cur = u0.copy()
        e0 = float(np.dot(cur, cur))
        es = [1.0]
        for _ in range(int(steps)):
            cur = A_mat @ cur
            es.append(float(np.dot(cur, cur)) / e0)
        return np.asarray(es, dtype=float)

    return {
        "x": x, "u0": u0, "X_clean": X_clean, "X_noisy": X_noisy,
        "unconstrained": unc, "orthogonal": orth, "circulant": circ,
        "energy_unc": rollout_energy(unc["A"]),
        "energy_orth": rollout_energy(orth["A"]),
        "energy_circ": rollout_energy(circ["A"]),
    }


# ---------------------------------------------------------------------------
# 3. Shared CVD-Safe Palettes & Framed Manim Drawing Helpers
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


def _coolwarm_hex(val):
    """Map val in [-1, 1] to CVD-safe cool-to-warm color hex."""
    u = 0.5 * (max(-1.0, min(1.0, float(val))) + 1.0)
    return _interp_palette(u, [
        (0.00, (46, 98, 198)),
        (0.32, (88, 196, 221)),
        (0.50, (226, 232, 240)),
        (0.72, (247, 195, 76)),
        (1.00, (236, 78, 66)),
    ])


def _rdbu_hex(val):
    """Map signed vorticity in [-1, 1] to diverging blue-white-red hex."""
    u = 0.5 * (max(-1.0, min(1.0, float(val))) + 1.0)
    return _interp_palette(u, [
        (0.00, (26, 86, 168)),
        (0.30, (88, 178, 224)),
        (0.50, (232, 236, 242)),
        (0.70, (244, 146, 114)),
        (1.00, (214, 48, 49)),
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
    swatch = Line([0.0, 0.0, 0.0], [0.48, 0.0, 0.0], color=color, stroke_width=4.6)
    txt = scene.make_text(label, color=color)
    return VGroup(swatch, txt).arrange(RIGHT, buff=0.18)


def _math_legend_entry(scene, tex, color, font_size=30):
    from manim import Line, MathTex, RIGHT, VGroup
    swatch = Line([0.0, 0.0, 0.0], [0.46, 0.0, 0.0], color=color, stroke_width=4.6)
    mt = MathTex(tex, font_size=font_size, color=color)
    return VGroup(swatch, mt).arrange(RIGHT, buff=0.18)


def _make_plot_axes(scene, center=(-2.10, 0.05, 0.0), x_len=6.4, y_len=3.6,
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


def _make_cube_wireframe(center=(0.0, 0.0, 0.0), side=3.1, color="#8FA4C2", stroke_width=1.3):
    """Exact 1:1:1 wireframe cube box for 3D DMD scenes."""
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


def _sci_tex(val):
    """Format positive float cleanly in genuine LaTeX scientific notation (e.g. 1.0 \\times 10^{-15})."""
    v = max(1e-16, float(val))
    exp = int(math.floor(math.log10(v)))
    mant = v / (10.0 ** exp)
    if mant >= 9.95:
        mant = 1.0
        exp += 1
    return rf"{mant:.1f}\times 10^{{{exp}}}"


def _vec_arrow3d(start, end, color, stroke_width=4.6, tip_len=0.18, tip_r=0.065):
    """Fast pure-vector 3D arrow (Line plus three tip Lines, avoids slow Arrow3D polygons)."""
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
    tl = min(tip_len, 0.35 * L)
    base = p1 - tl * u
    parts = [Line(p0, p1, color=color, stroke_width=stroke_width)]
    for ang in (0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0):
        wing = base + tip_r * (math.cos(ang) * e1 + math.sin(ang) * e2)
        parts.append(Line(p1, wing, color=color, stroke_width=stroke_width * 0.92))
    return VGroup(*parts)
