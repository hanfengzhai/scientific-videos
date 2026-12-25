"""Authoritative double-precision numerical linear algebra solvers and Manim visual helpers.

Every plotted 3D energy bowl path, 3D SVD ellipsoid, LU/Cholesky/QR error bar,
CSR sparsity pattern, elimination fill-in graph, RCM and Nested Dissection
reordering, Jacobi/Gauss-Seidel/SOR smoothing wave, CG/GMRES/MINRES/BiCGSTAB
convergence curve, preconditioned eigenvalue cluster, ILU/ICC pattern, 1D/2D
Multigrid V-cycle hierarchy, Additive Schwarz overlap study, and PETSc solver
benchmark is computed directly by these double-precision kernels.
"""

from collections import deque
import math
import numpy as np


# ---------------------------------------------------------------------------
# 1. Direct Factorizations & SVD Conditioning
# ---------------------------------------------------------------------------

class DirectFactorizer:
    """Dense direct factorizations (PA=LU, Cholesky, LDL^T, QR) and SVD conditioning."""

    @staticmethod
    def lu_factor_partial_pivot(A, pivot=True, tol=1e-14):
        A = np.asarray(A, dtype=float)
        n = A.shape[0]
        U = A.copy()
        L = np.eye(n, dtype=float)
        P = np.arange(n, dtype=int)
        max_a = float(np.max(np.abs(A))) if n > 0 else 1.0
        max_u = max_a
        breakdown = False
        breakdown_step = -1

        for k in range(n - 1):
            piv_row = k
            if pivot:
                piv_row = k + int(np.argmax(np.abs(U[k:, k])))
            if piv_row != k:
                U[[k, piv_row], :] = U[[piv_row, k], :]
                P[[k, piv_row]] = P[[piv_row, k]]
                if k > 0:
                    L[[k, piv_row], :k] = L[[piv_row, k], :k]
            piv_val = float(U[k, k])
            if not math.isfinite(piv_val) or abs(piv_val) < tol:
                breakdown = True
                breakdown_step = k
                break
            mult = U[k + 1:, k] / piv_val
            L[k + 1:, k] = mult
            U[k + 1:, k] = 0.0
            U[k + 1:, k + 1:] -= np.outer(mult, U[k, k + 1:])
            cur_max = float(np.max(np.abs(U[k + 1:, k + 1:])))
            if cur_max > max_u:
                max_u = cur_max

        if not breakdown and n > 0 and (not math.isfinite(float(U[-1, -1])) or abs(float(U[-1, -1])) < tol):
            breakdown = True
            breakdown_step = n - 1

        PA = A[P, :]
        norm_a = float(np.linalg.norm(A, "fro"))
        bwd_err = float(np.linalg.norm(PA - L @ U, "fro")) / max(norm_a, 1e-16)
        growth = max_u / max(max_a, 1e-16)
        return {
            "L": L, "U": U, "P": P,
            "growth_factor": growth, "backward_error": bwd_err,
            "breakdown": breakdown, "breakdown_step": breakdown_step,
        }

    @staticmethod
    def lu_solve(L, U, P, b):
        b = np.asarray(b, dtype=float)
        n = L.shape[0]
        pb = b[P] if P is not None else b.copy()
        y = np.zeros(n, dtype=float)
        for i in range(n):
            y[i] = (pb[i] - float(np.dot(L[i, :i], y[:i]))) / float(L[i, i])
        x = np.zeros(n, dtype=float)
        for i in range(n - 1, -1, -1):
            x[i] = (y[i] - float(np.dot(U[i, i + 1:], x[i + 1:]))) / float(U[i, i])
        return x

    @staticmethod
    def cholesky_factor(A):
        A = np.asarray(A, dtype=float)
        n = A.shape[0]
        norm_a = float(np.linalg.norm(A, "fro"))
        if norm_a > 0.0 and float(np.linalg.norm(A - A.T, "fro")) / norm_a > 1e-8:
            return {"L": np.zeros_like(A), "spd": False, "fail_index": 0, "residual_error": None}
        L = np.zeros((n, n), dtype=float)
        piv_tol = 1e-14 * max(float(np.max(np.abs(np.diag(A)))), 1e-16)
        for j in range(n):
            diag = float(A[j, j]) - float(np.dot(L[j, :j], L[j, :j]))
            if not math.isfinite(diag) or diag <= piv_tol:
                return {"L": L, "spd": False, "fail_index": j, "residual_error": None}
            ljj = math.sqrt(diag)
            L[j, j] = ljj
            if j + 1 < n:
                L[j + 1:, j] = (A[j + 1:, j] - L[j + 1:, :j] @ L[j, :j]) / ljj
        res_err = float(np.linalg.norm(A - L @ L.T, "fro")) / max(norm_a, 1e-16)
        return {"L": L, "spd": True, "fail_index": -1, "residual_error": res_err}

    @staticmethod
    def cholesky_solve(L, b):
        b = np.asarray(b, dtype=float)
        n = L.shape[0]
        y = np.zeros(n, dtype=float)
        for i in range(n):
            y[i] = (b[i] - float(np.dot(L[i, :i], y[:i]))) / float(L[i, i])
        x = np.zeros(n, dtype=float)
        for i in range(n - 1, -1, -1):
            x[i] = (y[i] - float(np.dot(L[i + 1:, i], x[i + 1:]))) / float(L[i, i])
        return x

    @staticmethod
    def ldlt_factor(A):
        A = np.asarray(A, dtype=float)
        n = A.shape[0]
        L = np.eye(n, dtype=float)
        D = np.zeros(n, dtype=float)
        norm_a = float(np.linalg.norm(A, "fro"))
        tol = 1e-14 * max(norm_a, 1e-16)
        breakdown = False
        for j in range(n):
            val = float(A[j, j]) - float(np.sum((L[j, :j] ** 2) * D[:j]))
            D[j] = val
            if abs(val) < tol:
                breakdown = True
                break
            for i in range(j + 1, n):
                s = float(A[i, j]) - float(np.sum(L[i, :j] * L[j, :j] * D[:j]))
                L[i, j] = s / val
        inertia = {
            "pos": int(np.sum(D > tol)),
            "zero": int(np.sum(np.abs(D) <= tol)),
            "neg": int(np.sum(D < -tol)),
        }
        res_err = None if breakdown else float(np.linalg.norm(A - (L * D) @ L.T, "fro")) / max(norm_a, 1e-16)
        return {"L": L, "D": D, "inertia": inertia, "breakdown": breakdown, "residual_error": res_err}

    @staticmethod
    def qr_householder(A):
        A = np.asarray(A, dtype=float)
        m, n = A.shape
        R = A.copy()
        Q = np.eye(m, dtype=float)
        steps = min(m - 1, n) if m == n else min(m, n)
        for k in range(steps):
            x = R[k:, k].copy()
            norm_x = float(np.linalg.norm(x))
            if norm_x == 0.0:
                continue
            sign = 1.0 if x[0] >= 0.0 else -1.0
            v = x.copy()
            v[0] += sign * norm_x
            beta = 2.0 / float(np.dot(v, v))
            R[k:, k:] -= beta * np.outer(v, v @ R[k:, k:])
            R[k + 1:, k] = 0.0
            Q[:, k:] -= beta * np.outer(Q[:, k:] @ v, v)
        Q_thin = Q[:, :n]
        R_thin = R[:n, :]
        orth_err = float(np.linalg.norm(Q_thin.T @ Q_thin - np.eye(n), "fro"))
        norm_a = float(np.linalg.norm(A, "fro"))
        rec_err = float(np.linalg.norm(A - Q_thin @ R_thin, "fro")) / max(norm_a, 1e-16)
        return {"Q": Q_thin, "R": R_thin, "orth_error": orth_err, "residual_error": rec_err}

    @staticmethod
    def qr_cgs(A):
        A = np.asarray(A, dtype=float)
        m, n = A.shape
        Q = np.zeros((m, n), dtype=float)
        R = np.zeros((n, n), dtype=float)
        for j in range(n):
            v = A[:, j].copy()
            if j > 0:
                R[:j, j] = Q[:, :j].T @ A[:, j]
                v -= Q[:, :j] @ R[:j, j]
            R[j, j] = float(np.linalg.norm(v))
            Q[:, j] = v / max(R[j, j], 1e-300)
        orth_err = float(np.linalg.norm(Q.T @ Q - np.eye(n), "fro"))
        return {"Q": Q, "R": R, "orth_error": orth_err}

    @staticmethod
    def qr_mgs(A):
        A = np.asarray(A, dtype=float)
        m, n = A.shape
        Q = np.zeros((m, n), dtype=float)
        R = np.zeros((n, n), dtype=float)
        for j in range(n):
            v = A[:, j].copy()
            for i in range(j):
                R[i, j] = float(np.dot(Q[:, i], v))
                v -= R[i, j] * Q[:, i]
            R[j, j] = float(np.linalg.norm(v))
            Q[:, j] = v / max(R[j, j], 1e-300)
        orth_err = float(np.linalg.norm(Q.T @ Q - np.eye(n), "fro"))
        return {"Q": Q, "R": R, "orth_error": orth_err}

    @staticmethod
    def qr_orthogonality_benchmark(kappas=(1e1, 1e3, 1e5, 1e7)):
        rng = np.random.default_rng(7)
        n = 6
        U, _ = np.linalg.qr(rng.standard_normal((n, n)))
        V, _ = np.linalg.qr(rng.standard_normal((n, n)))
        hh_errs, mgs_errs, cgs_errs = [], [], []
        for kap in kappas:
            s = np.geomspace(1.0, 1.0 / float(kap), n)
            A = (U * s) @ V.T
            hh_errs.append(max(1e-16, DirectFactorizer.qr_householder(A)["orth_error"]))
            mgs_errs.append(max(1e-16, DirectFactorizer.qr_mgs(A)["orth_error"]))
            cgs_errs.append(max(1e-16, DirectFactorizer.qr_cgs(A)["orth_error"]))
        return {
            "kappas": np.asarray(kappas, dtype=float),
            "householder": np.asarray(hh_errs, dtype=float),
            "mgs": np.asarray(mgs_errs, dtype=float),
            "cgs": np.asarray(cgs_errs, dtype=float),
        }

    @staticmethod
    def svd_conditioning_3d(sigmas=(1.65, 0.92, 0.28), angle_u=0.42, angle_v=-0.35):
        s = np.asarray(sigmas, dtype=float)
        cu, su = math.cos(angle_u), math.sin(angle_u)
        cv, sv = math.cos(angle_v), math.sin(angle_v)
        U = np.array([
            [cu, -su, 0.0],
            [su * math.cos(0.30), cu * math.cos(0.30), -math.sin(0.30)],
            [su * math.sin(0.30), cu * math.sin(0.30), math.cos(0.30)],
        ], dtype=float)
        V = np.array([
            [cv, 0.0, sv],
            [0.0, 1.0, 0.0],
            [-sv, 0.0, cv],
        ], dtype=float)
        A = U @ np.diag(s) @ V.T
        kappa = float(s[0] / s[-1])
        b = U @ np.array([0.8, 0.4, 0.3], dtype=float)
        x_exact = np.linalg.solve(A, b)
        db = 0.06 * U[:, 2]  # Perturbation aligned with weakest singular direction u_3
        x_pert = np.linalg.solve(A, b + db)
        rel_b = float(np.linalg.norm(db) / np.linalg.norm(b))
        rel_x = float(np.linalg.norm(x_pert - x_exact) / np.linalg.norm(x_exact))
        # Tikhonov damping with lambda = 0.35
        lam = 0.35
        ut_b = U.T @ (b + db)
        filt = s / (s * s + lam * lam)
        x_tikh = V @ (filt * ut_b)
        rel_tikh = float(np.linalg.norm(x_tikh - x_exact) / np.linalg.norm(x_exact))
        return {
            "A": A, "U": U, "V": V, "sigmas": s, "kappa": kappa,
            "b": b, "db": db, "x_exact": x_exact, "x_pert": x_pert, "x_tikh": x_tikh,
            "rel_b": rel_b, "rel_x": rel_x, "rel_tikh": rel_tikh, "lam": lam,
        }


# Functional wrappers for DirectFactorizer
def lu_factor_partial_pivot(A, pivot=True, tol=1e-14):
    return DirectFactorizer.lu_factor_partial_pivot(A, pivot=pivot, tol=tol)


def lu_solve(L, U, P, b):
    return DirectFactorizer.lu_solve(L, U, P, b)


def cholesky_factor(A):
    return DirectFactorizer.cholesky_factor(A)


def cholesky_solve(L, b):
    return DirectFactorizer.cholesky_solve(L, b)


def ldlt_factor(A):
    return DirectFactorizer.ldlt_factor(A)


def qr_householder(A):
    return DirectFactorizer.qr_householder(A)


def qr_orthogonality_benchmark(kappas=(1e1, 1e3, 1e5, 1e7)):
    return DirectFactorizer.qr_orthogonality_benchmark(kappas=kappas)


def svd_conditioning_3d(sigmas=(1.65, 0.92, 0.28)):
    return DirectFactorizer.svd_conditioning_3d(sigmas=sigmas)


# ---------------------------------------------------------------------------
# 2. Sparse Formats, Elimination Fill-In & Reorderings (RCM, Nested Dissection)
# ---------------------------------------------------------------------------

class SparseGraphTools:
    """CSR/CSC sparse storage, clique-rule symbolic fill-in, RCM, and 2D Nested Dissection."""

    @staticmethod
    def dense_to_csr(A, tol=1e-15):
        A = np.asarray(A, dtype=float)
        n_rows, n_cols = A.shape
        row_ptr = [0]
        col_idx = []
        val = []
        for i in range(n_rows):
            for j in range(n_cols):
                if abs(float(A[i, j])) > tol:
                    col_idx.append(j)
                    val.append(float(A[i, j]))
            row_ptr.append(len(val))
        nnz = len(val)
        intensity = (2.0 * nnz) / max(1.0, 12.0 * nnz + 20.0 * n_rows)
        return {
            "n_rows": n_rows, "n_cols": n_cols, "nnz": nnz,
            "row_ptr": np.asarray(row_ptr, dtype=int),
            "col_idx": np.asarray(col_idx, dtype=int),
            "val": np.asarray(val, dtype=float),
            "intensity": intensity,
        }

    @staticmethod
    def tridiag_matrix(n=4, diag=4.0, offdiag=-1.0):
        n = int(n)
        A = np.diag(np.full(n, float(diag), dtype=float))
        for i in range(n - 1):
            A[i, i + 1] = float(offdiag)
            A[i + 1, i] = float(offdiag)
        return A

    @staticmethod
    def csr_matvec(csr, x):
        x = np.asarray(x, dtype=float)
        n = int(csr["n_rows"])
        rp = csr["row_ptr"]
        ci = csr["col_idx"]
        va = csr["val"]
        y = np.zeros(n, dtype=float)
        for i in range(n):
            s = 0.0
            for idx in range(int(rp[i]), int(rp[i + 1])):
                s += float(va[idx]) * float(x[int(ci[idx])])
            y[i] = s
        return y

    @staticmethod
    def arrow_matrix(n=8, hub_first=True):
        A = np.diag(np.full(n, 4.0, dtype=float))
        hub = 0 if hub_first else (n - 1)
        for i in range(n):
            if i != hub:
                A[hub, i] = -0.5
                A[i, hub] = -0.5
        A[hub, hub] = float(n) + 2.0
        return A

    @staticmethod
    def poisson_2d_matrix(nx=5, ny=5):
        n = int(nx) * int(ny)
        A = np.zeros((n, n), dtype=float)
        for iy in range(int(ny)):
            for ix in range(int(nx)):
                i = iy * int(nx) + ix
                A[i, i] = 4.0
                if ix > 0:
                    A[i, i - 1] = -1.0
                if ix + 1 < int(nx):
                    A[i, i + 1] = -1.0
                if iy > 0:
                    A[i, i - int(nx)] = -1.0
                if iy + 1 < int(ny):
                    A[i, i + int(nx)] = -1.0
        return A

    @staticmethod
    def symbolic_lu_fillin(A, tol=1e-14):
        A = np.asarray(A, dtype=float)
        n = A.shape[0]
        orig = np.abs(A) > tol
        np.fill_diagonal(orig, True)
        filled = orig.copy()
        for k in range(n):
            row_nz = np.where(filled[k, k + 1:])[0] + (k + 1)
            col_nz = np.where(filled[k + 1:, k])[0] + (k + 1)
            if row_nz.size > 0 and col_nz.size > 0:
                filled[np.ix_(col_nz, row_nz)] = True
        new_fill = filled & (~orig)
        nnz_orig = int(np.sum(orig))
        nnz_total = int(np.sum(filled))
        return {
            "orig": orig, "filled": filled, "new_fill": new_fill,
            "nnz_orig": nnz_orig, "nnz_total": nnz_total,
            "nnz_added": int(np.sum(new_fill)),
            "fill_ratio": float(nnz_total) / max(1, nnz_orig),
        }

    @staticmethod
    def half_bandwidth(A, tol=1e-14):
        A = np.asarray(A, dtype=float)
        rows, cols = np.where(np.abs(A) > tol)
        if rows.size == 0:
            return 0
        return int(np.max(np.abs(rows - cols)))

    @staticmethod
    def permute_matrix(A, perm):
        p = np.asarray(perm, dtype=int)
        return np.asarray(A, dtype=float)[np.ix_(p, p)]

    @staticmethod
    def rcm_ordering(A, tol=1e-14):
        A = np.asarray(A, dtype=float)
        n = A.shape[0]
        sym = (np.abs(A) > tol) | (np.abs(A.T) > tol)
        np.fill_diagonal(sym, False)
        adj = [list(np.where(sym[i])[0]) for i in range(n)]
        deg = [len(adj[i]) for i in range(n)]

        visited = [False] * n
        order = []

        def bfs_farthest(start):
            dist = {start: 0}
            q = deque([start])
            last = start
            while q:
                u = q.popleft()
                last = u
                for v in adj[u]:
                    if v not in dist:
                        dist[v] = dist[u] + 1
                        q.append(v)
            return last

        while len(order) < n:
            unvis = [i for i in range(n) if not visited[i]]
            seed = min(unvis, key=lambda i: (deg[i], i))
            # Two-pass pseudo-peripheral corner search
            start = bfs_farthest(bfs_farthest(seed))
            visited[start] = True
            comp = [start]
            q = deque([start])
            while q:
                u = q.popleft()
                nbrs = [v for v in adj[u] if not visited[v]]
                nbrs.sort(key=lambda v: (deg[v], v))
                for v in nbrs:
                    visited[v] = True
                    comp.append(v)
                    q.append(v)
            comp.reverse()
            order.extend(comp)
        return np.asarray(order, dtype=int)

    @staticmethod
    def nested_dissection_2d_ordering(nx, ny):
        """Recursive 2D grid bisection ordering separators last."""
        def rec(x0, x1, y0, y1):
            w = x1 - x0
            h = y1 - y0
            if w <= 2 and h <= 2:
                return [y * nx + x for y in range(y0, y1) for x in range(x0, x1)]
            if w >= h and w >= 3:
                xm = (x0 + x1) // 2
                left = rec(x0, xm, y0, y1)
                right = rec(xm + 1, x1, y0, y1)
                sep = [y * nx + xm for y in range(y0, y1)]
                return left + right + sep
            ym = (y0 + y1) // 2
            bot = rec(x0, x1, y0, ym)
            top = rec(x0, x1, ym + 1, y1)
            sep = [ym * nx + x for x in range(x0, x1)]
            return bot + top + sep

        return np.asarray(rec(0, int(nx), 0, int(ny)), dtype=int)


def dense_to_csr(A, tol=1e-15):
    return SparseGraphTools.dense_to_csr(A, tol=tol)


def tridiag_matrix(n=4, diag=4.0, offdiag=-1.0):
    return SparseGraphTools.tridiag_matrix(n=n, diag=diag, offdiag=offdiag)


def csr_matvec(csr, x):
    return SparseGraphTools.csr_matvec(csr, x)


def arrow_matrix(n=8, hub_first=True):
    return SparseGraphTools.arrow_matrix(n=n, hub_first=hub_first)


def poisson_2d_matrix(nx=5, ny=5):
    return SparseGraphTools.poisson_2d_matrix(nx=nx, ny=ny)


def symbolic_lu_fillin(A, tol=1e-14):
    return SparseGraphTools.symbolic_lu_fillin(A, tol=tol)


def half_bandwidth(A, tol=1e-14):
    return SparseGraphTools.half_bandwidth(A, tol=tol)


def permute_matrix(A, perm):
    return SparseGraphTools.permute_matrix(A, perm)


def rcm_ordering(A, tol=1e-14):
    return SparseGraphTools.rcm_ordering(A, tol=tol)


def nested_dissection_2d_ordering(nx, ny):
    return SparseGraphTools.nested_dissection_2d_ordering(nx, ny)


# ---------------------------------------------------------------------------
# 3. Stationary Smoothers & Krylov Solvers (SD, CG, GMRES, MINRES, BiCGSTAB)
# ---------------------------------------------------------------------------

class IterativeKrylovSolver:
    """Authentic double-precision iterative & Krylov solvers with true residual checks."""

    @staticmethod
    def bowl_2d_paths(kappa=9.0):
        """2D stretched quadratic bowl phi(x) = 0.5 x^T A x - b^T x for SD vs CG."""
        th = math.radians(24.0)
        c, s = math.cos(th), math.sin(th)
        Q = np.array([[c, -s], [s, c]], dtype=float)
        A = Q @ np.diag([float(kappa), 1.0]) @ Q.T
        x_star = np.array([0.0, 0.0], dtype=float)
        b = A @ x_star
        u0 = np.array([0.42 / math.sqrt(float(kappa)), 0.907], dtype=float) * 2.0
        x0 = Q @ u0

        def energy(x):
            return 0.5 * float(x @ (A @ x)) - float(b @ x)

        # Steepest descent
        sd_pts = [x0.copy()]
        x = x0.copy()
        for _ in range(14):
            r = b - A @ x
            rn2 = float(r @ r)
            if rn2 < 1e-14:
                break
            alpha = rn2 / float(r @ (A @ r))
            x = x + alpha * r
            sd_pts.append(x.copy())

        # Conjugate Gradient (hits exact minimum in 2 steps for 2D SPD)
        cg_pts = [x0.copy()]
        x = x0.copy()
        r = b - A @ x
        p = r.copy()
        rs_old = float(r @ r)
        for _ in range(4):
            if rs_old < 1e-16:
                break
            Ap = A @ p
            alpha = rs_old / float(p @ Ap)
            x = x + alpha * p
            cg_pts.append(x.copy())
            r = r - alpha * Ap
            rs_new = float(r @ r)
            if rs_new < 1e-16:
                break
            p = r + (rs_new / rs_old) * p
            rs_old = rs_new

        return {
            "A": A, "b": b, "x_star": x_star, "x0": x0, "energy": energy,
            "sd_pts": np.asarray(sd_pts, dtype=float),
            "cg_pts": np.asarray(cg_pts, dtype=float),
            "sd_energies": np.asarray([energy(pt) for pt in sd_pts], dtype=float),
            "cg_energies": np.asarray([energy(pt) for pt in cg_pts], dtype=float),
        }

    @staticmethod
    def tridiag_1d(n=31):
        A = np.zeros((n, n), dtype=float)
        for i in range(n):
            A[i, i] = 2.0
            if i > 0:
                A[i, i - 1] = -1.0
            if i + 1 < n:
                A[i, i + 1] = -1.0
        return A

    @staticmethod
    def stationary_smooth_1d(n=31, method="damped_jacobi", omega=2.0 / 3.0, n_sweeps=10):
        """Smooth mixed low-freq (k=1) + high-freq (k=14) error on 1D tridiag(-1,2,-1)."""
        A = IterativeKrylovSolver.tridiag_1d(n)
        D = np.diag(np.diag(A))
        L = np.tril(A, k=-1)
        U = np.triu(A, k=1)
        key = str(method).lower()
        if key == "jacobi":
            M = D
            N = -(L + U)
        elif key == "damped_jacobi":
            M = (1.0 / float(omega)) * D
            N = M - A
        elif key in ("gs", "gauss_seidel"):
            M = D + L
            N = -U
        elif key == "sor":
            M = (1.0 / float(omega)) * D + L
            N = M - A
        else:
            raise ValueError(f"Unknown stationary smoother: {method}")

        G = np.linalg.solve(M, N)
        rho = float(np.max(np.abs(np.linalg.eigvals(G))))
        xs = np.linspace(1.0 / (n + 1), n / (n + 1), n)
        e_low = np.sin(math.pi * xs)
        e_high = np.sin(14.0 * math.pi * xs)
        e0 = 0.75 * e_low + 0.60 * e_high
        hist = [e0.copy()]
        low_amps = [float(np.dot(e0, e_low) / np.dot(e_low, e_low))]
        high_amps = [float(np.dot(e0, e_high) / np.dot(e_high, e_high))]
        e = e0.copy()
        for _ in range(int(n_sweeps)):
            e = G @ e
            hist.append(e.copy())
            low_amps.append(abs(float(np.dot(e, e_low) / np.dot(e_low, e_low))))
            high_amps.append(abs(float(np.dot(e, e_high) / np.dot(e_high, e_high))))
        return {
            "x": xs, "rho": rho, "history": np.asarray(hist, dtype=float),
            "low_amps": np.asarray(low_amps, dtype=float),
            "high_amps": np.asarray(high_amps, dtype=float),
        }

    @staticmethod
    def steepest_descent_solve(A, b, x0=None, tol=1e-10, max_iter=120):
        A = np.asarray(A, dtype=float)
        b = np.asarray(b, dtype=float)
        n = b.size
        x = np.zeros(n, dtype=float) if x0 is None else np.asarray(x0, dtype=float).copy()
        b_norm = max(float(np.linalg.norm(b)), 1e-300)
        r = b - A @ x
        rel_res = [float(np.linalg.norm(r)) / b_norm]
        for _ in range(int(max_iter)):
            if rel_res[-1] <= tol:
                break
            Ar = A @ r
            denom = float(r @ Ar)
            if abs(denom) < 1e-300:
                break
            alpha = float(r @ r) / denom
            x = x + alpha * r
            r = b - A @ x
            rel_res.append(float(np.linalg.norm(r)) / b_norm)
        return {"x": x, "rel_res": np.asarray(rel_res, dtype=float), "iters": len(rel_res) - 1, "converged": rel_res[-1] <= tol}

    @staticmethod
    def conjugate_gradient(A, b, x0=None, M_inv=None, tol=1e-10, max_iter=200):
        A = np.asarray(A, dtype=float)
        b = np.asarray(b, dtype=float)
        n = b.size
        x = np.zeros(n, dtype=float) if x0 is None else np.asarray(x0, dtype=float).copy()
        apply_m = (lambda v: v.copy()) if M_inv is None else M_inv
        b_norm = max(float(np.linalg.norm(b)), 1e-300)
        r = b - A @ x
        z = apply_m(r)
        p = z.copy()
        rz = float(r @ z)
        rel_res = [float(np.linalg.norm(r)) / b_norm]
        breakdown = False

        for _ in range(int(max_iter)):
            if rel_res[-1] <= tol:
                break
            Ap = A @ p
            pAp = float(p @ Ap)
            if not math.isfinite(pAp) or pAp <= 1e-300:
                breakdown = True
                break
            alpha = rz / pAp
            x = x + alpha * p
            r = r - alpha * Ap
            true_r = b - A @ x
            rel_res.append(float(np.linalg.norm(true_r)) / b_norm)
            if rel_res[-1] <= tol:
                break
            z = apply_m(r)
            rz_new = float(r @ z)
            if abs(rz) <= 1e-300:
                breakdown = True
                break
            beta = rz_new / rz
            p = z + beta * p
            rz = rz_new

        return {
            "x": x, "rel_res": np.asarray(rel_res, dtype=float),
            "iters": len(rel_res) - 1, "converged": bool(rel_res[-1] <= tol and not breakdown),
            "breakdown": breakdown,
        }

    @staticmethod
    def gmres_arnoldi(A, b, x0=None, restart=None, M_inv=None, side="right", tol=1e-10, max_iter=120):
        A = np.asarray(A, dtype=float)
        b = np.asarray(b, dtype=float)
        n = b.size
        x = np.zeros(n, dtype=float) if x0 is None else np.asarray(x0, dtype=float).copy()
        apply_m = (lambda v: v.copy()) if M_inv is None else M_inv
        b_norm = max(float(np.linalg.norm(b)), 1e-300)
        m_cap = int(max_iter) if restart is None else max(1, int(restart))
        rel_res = [float(np.linalg.norm(b - A @ x)) / b_norm]
        H_last = np.zeros((1, 1), dtype=float)
        total_steps = 0

        while total_steps < int(max_iter) and rel_res[-1] > tol:
            r_true = b - A @ x
            r0 = apply_m(r_true) if side == "left" else r_true
            beta = float(np.linalg.norm(r0))
            if beta <= 1e-300:
                break
            m = min(m_cap, int(max_iter) - total_steps)
            Q = np.zeros((n, m + 1), dtype=float)
            H = np.zeros((m + 1, m), dtype=float)
            Q[:, 0] = r0 / beta
            k_done = 0

            for j in range(m):
                if side == "left":
                    w = apply_m(A @ Q[:, j])
                else:
                    w = A @ apply_m(Q[:, j])
                for i in range(j + 1):
                    hij = float(np.dot(Q[:, i], w))
                    H[i, j] = hij
                    w -= hij * Q[:, i]
                # Re-orthogonalize once for robust IEEE-754 accuracy
                for i in range(j + 1):
                    dh = float(np.dot(Q[:, i], w))
                    H[i, j] += dh
                    w -= dh * Q[:, i]
                h_next = float(np.linalg.norm(w))
                H[j + 1, j] = h_next
                k_done = j + 1
                total_steps += 1
                if h_next > 1e-14:
                    Q[:, j + 1] = w / h_next
                e1 = np.zeros(k_done + 1, dtype=float)
                e1[0] = beta
                yk, _, _, _ = np.linalg.lstsq(H[:k_done + 1, :k_done], e1, rcond=None)
                dx = Q[:, :k_done] @ yk
                if side == "right":
                    dx = apply_m(dx)
                x_cand = x + dx
                res_cand = float(np.linalg.norm(b - A @ x_cand)) / b_norm
                rel_res.append(res_cand)
                if res_cand <= tol or h_next <= 1e-14:
                    x = x_cand
                    H_last = H[:k_done + 1, :k_done].copy()
                    break
            else:
                e1 = np.zeros(k_done + 1, dtype=float)
                e1[0] = beta
                yk, _, _, _ = np.linalg.lstsq(H[:k_done + 1, :k_done], e1, rcond=None)
                dx = Q[:, :k_done] @ yk
                if side == "right":
                    dx = apply_m(dx)
                x = x + dx
                H_last = H[:k_done + 1, :k_done].copy()

        return {
            "x": x, "rel_res": np.asarray(rel_res, dtype=float),
            "iters": len(rel_res) - 1, "converged": bool(rel_res[-1] <= tol),
            "H": H_last,
        }

    @staticmethod
    def minres_lanczos(A, b, x0=None, M_inv=None, tol=1e-10, max_iter=150):
        """Authentic symmetric Lanczos MINRES minimizing ||b - A x||_2 on symmetric indefinite A."""
        A = np.asarray(A, dtype=float)
        b = np.asarray(b, dtype=float)
        n = b.size
        x = np.zeros(n, dtype=float) if x0 is None else np.asarray(x0, dtype=float).copy()
        b_norm = max(float(np.linalg.norm(b)), 1e-300)
        r0 = b - A @ x
        rel_res = [float(np.linalg.norm(r0)) / b_norm]
        if rel_res[0] <= tol:
            return {"x": x, "rel_res": np.asarray(rel_res, dtype=float), "iters": 0, "converged": True}

        if M_inv is not None:
            # Split SPD preconditioner M^{-1} via symmetric Cholesky factor when passed as matrix,
            # or use left-right equivalent Krylov projection over M-inner product
            def apply_m(v):
                return M_inv(v)
        else:
            def apply_m(v):
                return v.copy()

        # M-orthonormal Lanczos basis V_k (when M=I this is standard orthonormal Lanczos)
        V = []
        Z = []
        z0 = apply_m(r0)
        beta1 = math.sqrt(max(0.0, float(r0 @ z0)))
        if beta1 <= 1e-300:
            return {"x": x, "rel_res": np.asarray(rel_res, dtype=float), "iters": 0, "converged": True}
        v_prev = np.zeros(n, dtype=float)
        v_curr = r0 / beta1
        z_curr = z0 / beta1
        V.append(v_curr)
        Z.append(z_curr)
        alphas = []
        betas = [beta1]
        T_rows = []
        steps = min(int(max_iter), n)
        x_best = x.copy()

        for k in range(steps):
            w = A @ z_curr
            if k > 0:
                w = w - betas[-1] * v_prev
            alpha_k = float(z_curr @ w)
            w = w - alpha_k * v_curr
            # Light re-orthogonalization against last 2 vectors + full M-basis for precision
            for vj, zj in zip(V, Z):
                w = w - float(zj @ w) * vj
            z_next = apply_m(w)
            beta_next = math.sqrt(max(0.0, float(w @ z_next)))
            alphas.append(alpha_k)
            betas.append(beta_next)

            m = k + 1
            T = np.zeros((m + 1, m), dtype=float)
            for j in range(m):
                T[j, j] = alphas[j]
                if j > 0:
                    T[j - 1, j] = betas[j]
                if j + 1 < m + 1:
                    T[j + 1, j] = betas[j + 1]
            e1 = np.zeros(m + 1, dtype=float)
            e1[0] = beta1
            yk, _, _, _ = np.linalg.lstsq(T, e1, rcond=None)
            Z_mat = np.column_stack(Z[:m])
            x_best = x + Z_mat @ yk
            res_k = float(np.linalg.norm(b - A @ x_best)) / b_norm
            rel_res.append(res_k)
            T_rows = T
            if res_k <= tol or beta_next <= 1e-14:
                break
            v_prev = v_curr
            v_curr = w / beta_next
            z_curr = z_next / beta_next
            V.append(v_curr)
            Z.append(z_curr)

        return {
            "x": x_best, "rel_res": np.asarray(rel_res, dtype=float),
            "iters": len(rel_res) - 1, "converged": bool(rel_res[-1] <= tol),
            "T": T_rows,
        }

    @staticmethod
    def bicgstab_solve(A, b, x0=None, M_inv=None, tol=1e-10, max_iter=150):
        A = np.asarray(A, dtype=float)
        b = np.asarray(b, dtype=float)
        n = b.size
        x = np.zeros(n, dtype=float) if x0 is None else np.asarray(x0, dtype=float).copy()
        apply_m = (lambda v: v.copy()) if M_inv is None else M_inv
        b_norm = max(float(np.linalg.norm(b)), 1e-300)
        r = b - A @ x
        r_tilde = r.copy()
        rel_res = [float(np.linalg.norm(r)) / b_norm]
        rho_old = 1.0
        alpha = 1.0
        omega = 1.0
        v = np.zeros(n, dtype=float)
        p = np.zeros(n, dtype=float)
        breakdown = False

        for _ in range(int(max_iter)):
            if rel_res[-1] <= tol:
                break
            rho_new = float(r_tilde @ r)
            if abs(rho_new) <= 1e-300 or abs(omega) <= 1e-300:
                breakdown = True
                break
            beta = (rho_new / rho_old) * (alpha / omega)
            p = r + beta * (p - omega * v)
            p_hat = apply_m(p)
            v = A @ p_hat
            rt_v = float(r_tilde @ v)
            if abs(rt_v) <= 1e-300:
                breakdown = True
                break
            alpha = rho_new / rt_v
            s = r - alpha * v
            if float(np.linalg.norm(s)) / b_norm <= tol:
                x = x + alpha * p_hat
                rel_res.append(float(np.linalg.norm(b - A @ x)) / b_norm)
                break
            s_hat = apply_m(s)
            t = A @ s_hat
            tt = float(t @ t)
            if tt <= 1e-300:
                breakdown = True
                break
            omega = float(t @ s) / tt
            x = x + alpha * p_hat + omega * s_hat
            r = s - omega * t
            rel_res.append(float(np.linalg.norm(b - A @ x)) / b_norm)
            rho_old = rho_new

        return {
            "x": x, "rel_res": np.asarray(rel_res, dtype=float),
            "iters": len(rel_res) - 1, "converged": bool(rel_res[-1] <= tol and not breakdown),
            "breakdown": breakdown,
        }


def bowl_2d_paths(kappa=9.0):
    return IterativeKrylovSolver.bowl_2d_paths(kappa=kappa)


def stationary_smooth_1d(n=31, method="damped_jacobi", omega=2.0 / 3.0, n_sweeps=10):
    return IterativeKrylovSolver.stationary_smooth_1d(n=n, method=method, omega=omega, n_sweeps=n_sweeps)


def steepest_descent_solve(A, b, x0=None, tol=1e-10, max_iter=120):
    return IterativeKrylovSolver.steepest_descent_solve(A, b, x0=x0, tol=tol, max_iter=max_iter)


def conjugate_gradient(A, b, x0=None, M_inv=None, tol=1e-10, max_iter=200):
    return IterativeKrylovSolver.conjugate_gradient(A, b, x0=x0, M_inv=M_inv, tol=tol, max_iter=max_iter)


def gmres_arnoldi(A, b, x0=None, restart=None, M_inv=None, side="right", tol=1e-10, max_iter=120):
    return IterativeKrylovSolver.gmres_arnoldi(
        A, b, x0=x0, restart=restart, M_inv=M_inv, side=side, tol=tol, max_iter=max_iter)


def minres_lanczos(A, b, x0=None, M_inv=None, tol=1e-10, max_iter=150):
    return IterativeKrylovSolver.minres_lanczos(A, b, x0=x0, M_inv=M_inv, tol=tol, max_iter=max_iter)


def bicgstab_solve(A, b, x0=None, M_inv=None, tol=1e-10, max_iter=150):
    return IterativeKrylovSolver.bicgstab_solve(A, b, x0=x0, M_inv=M_inv, tol=tol, max_iter=max_iter)


# ---------------------------------------------------------------------------
# 4. Preconditioners: ILU(k)/ICC(0), Multigrid V-Cycle, Additive Schwarz, PETSc
# ---------------------------------------------------------------------------

class PreconditionerSuite:
    """ILU(k), ICC(0), geometric Multigrid V-cycle, Additive Schwarz (ASM), and PDE benchmarks."""

    @staticmethod
    def make_advection_diffusion_2d(nx=6, ny=6, peclet=2.5):
        n = int(nx) * int(ny)
        A = np.zeros((n, n), dtype=float)
        h = 1.0 / float(nx + 1)
        adv = float(peclet) * h
        for iy in range(int(ny)):
            for ix in range(int(nx)):
                i = iy * int(nx) + ix
                A[i, i] = 4.0 + adv
                if ix > 0:
                    A[i, i - 1] = -1.0 - adv
                if ix + 1 < int(nx):
                    A[i, i + 1] = -1.0
                if iy > 0:
                    A[i, i - int(nx)] = -1.0
                if iy + 1 < int(ny):
                    A[i, i + int(nx)] = -1.0
        return A

    @staticmethod
    def make_saddle_point_matrix(n_u=16, n_p=6):
        """Symmetric indefinite saddle-point block matrix [[K, B^T], [B, 0]]."""
        K = IterativeKrylovSolver.tridiag_1d(n_u) + 0.5 * np.eye(n_u)
        B = np.zeros((n_p, n_u), dtype=float)
        step_u = max(1, n_u // n_p)
        for j in range(n_p):
            i0 = min(n_u - 2, j * step_u)
            B[j, i0] = 1.0
            B[j, i0 + 1] = -1.0
            if i0 + 2 < n_u:
                B[j, i0 + 2] = 0.35
        Z = np.zeros((n_p, n_p), dtype=float)
        A = np.block([[K, B.T], [B, Z]])
        return A, K, B

    @staticmethod
    def iluk_pattern(A, level_cap=0, tol=1e-14):
        """Exact level-of-fill symbolic pattern l(i, j) <= k."""
        A = np.asarray(A, dtype=float)
        n = A.shape[0]
        INF = 10**6
        lev = np.full((n, n), INF, dtype=int)
        for i in range(n):
            for j in range(n):
                if i == j or abs(float(A[i, j])) > tol:
                    lev[i, j] = 0
        for i in range(1, n):
            for m in range(i):
                if lev[i, m] <= level_cap:
                    for j in range(m + 1, n):
                        cand = lev[i, m] + lev[m, j] + 1
                        if cand < lev[i, j]:
                            lev[i, j] = cand
        return lev <= int(level_cap)

    @staticmethod
    def ilu0_factor(A, tol=1e-14):
        """Zero-fill ILU(0) factorization preserving exact sparsity pattern of A."""
        A = np.asarray(A, dtype=float)
        n = A.shape[0]
        nz = np.abs(A) > tol
        np.fill_diagonal(nz, True)
        LU = A.copy()
        for i in range(1, n):
            for k in range(i):
                if not nz[i, k]:
                    continue
                piv = float(LU[k, k])
                if abs(piv) < 1e-14:
                    piv = 1e-14 if piv >= 0 else -1e-14
                LU[i, k] /= piv
                for j in range(k + 1, n):
                    if nz[i, j] and nz[k, j]:
                        LU[i, j] -= LU[i, k] * LU[k, j]
        L = np.tril(LU, k=-1) + np.eye(n)
        U = np.triu(LU)
        return {"L": L, "U": U, "pattern": nz, "residual_norm": float(np.linalg.norm(A - L @ U, "fro"))}

    @staticmethod
    def ilu_apply(ilu_res, r):
        L, U = ilu_res["L"], ilu_res["U"]
        return DirectFactorizer.lu_solve(L, U, None, r)

    @staticmethod
    def icc0_factor(A, tol=1e-14):
        """Zero-fill Incomplete Cholesky ICC(0) for SPD matrices."""
        A = np.asarray(A, dtype=float)
        n = A.shape[0]
        nz = np.abs(A) > tol
        np.fill_diagonal(nz, True)
        L = np.zeros((n, n), dtype=float)
        for j in range(n):
            diag = float(A[j, j]) - float(np.dot(L[j, :j], L[j, :j]))
            if diag <= 1e-12:
                diag = max(1e-6, 0.1 * abs(float(A[j, j])))
            L[j, j] = math.sqrt(diag)
            for i in range(j + 1, n):
                if nz[i, j]:
                    s = float(A[i, j]) - float(np.dot(L[i, :j], L[j, :j]))
                    L[i, j] = s / L[j, j]
        return {"L": L, "pattern": nz, "residual_norm": float(np.linalg.norm(A - L @ L.T, "fro"))}

    @staticmethod
    def icc_apply(icc_res, r):
        return DirectFactorizer.cholesky_solve(icc_res["L"], r)

    @staticmethod
    def _mg_prolong_1d(n_coarse):
        n_fine = 2 * int(n_coarse) + 1
        P = np.zeros((n_fine, int(n_coarse)), dtype=float)
        for jc in range(int(n_coarse)):
            jf = 2 * jc + 1
            P[jf - 1, jc] = 0.5
            P[jf, jc] = 1.0
            P[jf + 1, jc] = 0.5
        return P

    @staticmethod
    def _mg_vcycle_rec(A, b, x, nu1=2, nu2=2, omega=2.0 / 3.0):
        n = b.size
        if n <= 3:
            return np.linalg.solve(A, b)
        inv_d = 1.0 / np.diag(A)
        # Pre-smoothing (damped Jacobi)
        for _ in range(int(nu1)):
            x = x + float(omega) * inv_d * (b - A @ x)
        # Restriction & Galerkin coarse operator A_c = R A P (with R = 0.5 * P^T)
        n_c = (n - 1) // 2
        P = PreconditionerSuite._mg_prolong_1d(n_c)
        R = 0.5 * P.T
        r_f = b - A @ x
        r_c = R @ r_f
        A_c = R @ A @ P
        e_c = PreconditionerSuite._mg_vcycle_rec(A_c, r_c, np.zeros(n_c, dtype=float), nu1=nu1, nu2=nu2, omega=omega)
        x = x + P @ e_c
        # Post-smoothing
        for _ in range(int(nu2)):
            x = x + float(omega) * inv_d * (b - A @ x)
        return x

    @staticmethod
    def multigrid_vcycle_1d(n_interior=31, n_cycles=12, nu1=2, nu2=2, tol=1e-10, rhs=None):
        A = IterativeKrylovSolver.tridiag_1d(n_interior) * ((n_interior + 1) ** 2)
        xs = np.linspace(1.0 / (n_interior + 1), n_interior / (n_interior + 1), n_interior)
        if rhs is None:
            b = 1.0 + 0.5 * xs + 2.0 * np.exp(-40.0 * ((xs - 0.35) ** 2))
        else:
            b = np.asarray(rhs, dtype=float)
        b_norm = float(np.linalg.norm(b))
        x = np.zeros(n_interior, dtype=float)
        rel_res = [float(np.linalg.norm(b - A @ x)) / b_norm]
        for _ in range(int(n_cycles)):
            if rel_res[-1] <= tol:
                break
            x = PreconditionerSuite._mg_vcycle_rec(A, b, x, nu1=nu1, nu2=nu2)
            rel_res.append(float(np.linalg.norm(b - A @ x)) / b_norm)
        return {
            "x": x, "rel_res": np.asarray(rel_res, dtype=float),
            "iters": len(rel_res) - 1, "converged": bool(rel_res[-1] <= tol),
        }

    @staticmethod
    def multigrid_scaling_study(sizes=(15, 31, 63, 127, 255), tol=1e-8):
        mg_iters, cg_iters = [], []
        for n in sizes:
            A = IterativeKrylovSolver.tridiag_1d(n) * ((n + 1) ** 2)
            xs = np.linspace(1.0 / (n + 1), n / (n + 1), n)
            b = 1.0 + 0.5 * xs + 2.0 * np.exp(-40.0 * ((xs - 0.35) ** 2))
            mg = PreconditionerSuite.multigrid_vcycle_1d(n_interior=n, n_cycles=25, tol=tol, rhs=b)
            cg = IterativeKrylovSolver.conjugate_gradient(A, b, tol=tol, max_iter=4 * n)
            mg_iters.append(mg["iters"])
            cg_iters.append(cg["iters"])
        return {
            "sizes": np.asarray(sizes, dtype=int),
            "mg_iters": np.asarray(mg_iters, dtype=int),
            "cg_iters": np.asarray(cg_iters, dtype=int),
        }

    @staticmethod
    def additive_schwarz_solve(nx=15, ny=15, px=4, py=4, overlap=2, coarse=True, tol=1e-8, max_iter=150):
        """2D overlapping Additive Schwarz (ASM) preconditioner with bilinear coarse space."""
        A = SparseGraphTools.poisson_2d_matrix(nx, ny)
        n = int(nx) * int(ny)
        rng = np.random.default_rng(19)
        b = rng.standard_normal(n)
        xs_edges = np.linspace(0, int(nx), int(px) + 1, dtype=int)
        ys_edges = np.linspace(0, int(ny), int(py) + 1, dtype=int)
        ov = int(overlap)

        sub_idx = []
        sub_mats = []
        for sy in range(int(py)):
            for sx in range(int(px)):
                x0 = max(0, int(xs_edges[sx]) - ov)
                x1 = min(int(nx), int(xs_edges[sx + 1]) + ov)
                y0 = max(0, int(ys_edges[sy]) - ov)
                y1 = min(int(ny), int(ys_edges[sy + 1]) + ov)
                idx = np.asarray([yy * int(nx) + xx for yy in range(y0, y1) for xx in range(x0, x1)], dtype=int)
                sub_idx.append(idx)
                sub_mats.append(A[np.ix_(idx, idx)])

        # Dryja-Widlund bilinear coarse hat basis vanishing on Dirichlet walls
        R0 = None
        A0 = None
        if coarse and int(px) >= 2 and int(py) >= 2:
            ncx = int(px) - 1
            ncy = int(py) - 1
            hx = float(nx + 1) / float(px)
            hy = float(ny + 1) / float(py)
            Px = np.zeros((int(nx), ncx), dtype=float)
            for c_i in range(ncx):
                xc = (c_i + 1) * hx
                for ix in range(int(nx)):
                    w = 1.0 - abs(float(ix + 1) - xc) / hx
                    if w > 0.0:
                        Px[ix, c_i] = w
            Py = np.zeros((int(ny), ncy), dtype=float)
            for c_j in range(ncy):
                yc = (c_j + 1) * hy
                for iy in range(int(ny)):
                    w = 1.0 - abs(float(iy + 1) - yc) / hy
                    if w > 0.0:
                        Py[iy, c_j] = w
            P0 = np.kron(Py, Px)
            R0 = P0.T
            A0 = R0 @ A @ P0

        def apply_asm(r):
            out = np.zeros(n, dtype=float)
            for idx, A_s in zip(sub_idx, sub_mats):
                out[idx] += np.linalg.solve(A_s, r[idx])
            if R0 is not None:
                e0 = np.linalg.solve(A0, R0 @ r)
                out += R0.T @ e0
            return out

        res = IterativeKrylovSolver.conjugate_gradient(A, b, M_inv=apply_asm, tol=tol, max_iter=max_iter)
        M_inv_mat = np.column_stack([apply_asm(np.eye(n)[:, j]) for j in range(n)])
        eigs = np.real(np.linalg.eigvals(M_inv_mat @ A))
        kappa = float(np.max(eigs) / max(float(np.min(eigs)), 1e-14))
        res["kappa"] = kappa
        res["subdomains"] = sub_idx
        return res

    @staticmethod
    def petsc_benchmark_suite():
        """Real iteration counts across SPD, saddle-point, and nonsymmetric PDE classes."""
        # 1. SPD 2D Poisson (7x7 = 49 DOFs)
        A_spd = SparseGraphTools.poisson_2d_matrix(7, 7)
        rng = np.random.default_rng(11)
        b_spd = rng.standard_normal(A_spd.shape[0])
        icc = PreconditionerSuite.icc0_factor(A_spd)
        cg_bare = IterativeKrylovSolver.conjugate_gradient(A_spd, b_spd, tol=1e-8, max_iter=200)
        cg_icc = IterativeKrylovSolver.conjugate_gradient(
            A_spd, b_spd, M_inv=lambda v: PreconditionerSuite.icc_apply(icc, v), tol=1e-8, max_iter=200)

        # 2. Symmetric Indefinite Saddle-Point (22 DOFs)
        A_sad, K_sad, B_sad = PreconditionerSuite.make_saddle_point_matrix(16, 6)
        b_sad = rng.standard_normal(A_sad.shape[0])
        S_schur = B_sad @ np.linalg.solve(K_sad, B_sad.T)
        M_sad_inv = np.block([
            [np.linalg.inv(K_sad), np.zeros((16, 6))],
            [np.zeros((6, 16)), np.linalg.inv(S_schur)],
        ])
        minres_bare = IterativeKrylovSolver.minres_lanczos(A_sad, b_sad, tol=1e-8, max_iter=150)
        minres_blk = IterativeKrylovSolver.minres_lanczos(
            A_sad, b_sad, M_inv=lambda v: M_sad_inv @ v, tol=1e-8, max_iter=150)

        # 3. Nonsymmetric 2D Advection-Diffusion (7x7 = 49 DOFs)
        A_ns = PreconditionerSuite.make_advection_diffusion_2d(7, 7, peclet=4.0)
        b_ns = rng.standard_normal(A_ns.shape[0])
        ilu = PreconditionerSuite.ilu0_factor(A_ns)
        gmres_bare = IterativeKrylovSolver.gmres_arnoldi(A_ns, b_ns, restart=15, tol=1e-8, max_iter=150)
        gmres_ilu = IterativeKrylovSolver.gmres_arnoldi(
            A_ns, b_ns, restart=15, M_inv=lambda v: PreconditionerSuite.ilu_apply(ilu, v),
            side="right", tol=1e-8, max_iter=150)

        return {
            "spd_bare": cg_bare["iters"], "spd_pc": cg_icc["iters"],
            "saddle_bare": minres_bare["iters"], "saddle_pc": minres_blk["iters"],
            "nonsym_bare": gmres_bare["iters"], "nonsym_pc": gmres_ilu["iters"],
        }


def make_advection_diffusion_2d(nx=6, ny=6, peclet=2.5):
    return PreconditionerSuite.make_advection_diffusion_2d(nx=nx, ny=ny, peclet=peclet)


def make_saddle_point_matrix(n_u=16, n_p=6):
    return PreconditionerSuite.make_saddle_point_matrix(n_u=n_u, n_p=n_p)


def iluk_pattern(A, level_cap=0, tol=1e-14):
    return PreconditionerSuite.iluk_pattern(A, level_cap=level_cap, tol=tol)


def ilu0_factor(A, tol=1e-14):
    return PreconditionerSuite.ilu0_factor(A, tol=tol)


def ilu_apply(ilu_res, r):
    return PreconditionerSuite.ilu_apply(ilu_res, r)


def icc0_factor(A, tol=1e-14):
    return PreconditionerSuite.icc0_factor(A, tol=tol)


def icc_apply(icc_res, r):
    return PreconditionerSuite.icc_apply(icc_res, r)


def multigrid_vcycle_1d(n_interior=31, n_cycles=12, nu1=2, nu2=2, tol=1e-10):
    return PreconditionerSuite.multigrid_vcycle_1d(
        n_interior=n_interior, n_cycles=n_cycles, nu1=nu1, nu2=nu2, tol=tol)


def multigrid_scaling_study(sizes=(15, 31, 63, 127, 255), tol=1e-8):
    return PreconditionerSuite.multigrid_scaling_study(sizes=sizes, tol=tol)


def additive_schwarz_solve(nx=15, ny=15, px=4, py=4, overlap=2, coarse=True, tol=1e-8, max_iter=150):
    return PreconditionerSuite.additive_schwarz_solve(
        nx=nx, ny=ny, px=px, py=py, overlap=overlap, coarse=coarse, tol=tol, max_iter=max_iter)


def petsc_benchmark_suite():
    return PreconditionerSuite.petsc_benchmark_suite()


# ---------------------------------------------------------------------------
# 5. Shared CVD-Safe Palettes & Fast Vector Manim Drawing Helpers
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
    """Fast pure-vector 3D arrow (zero surface polygons, ~50x faster than Arrow3D)."""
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
                    x_range=(0.0, 10.0, 2.0), y_range=(-8.0, 0.5, 2.0)):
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


def _legend_entry(scene, label, color):
    from manim import Line, RIGHT, VGroup
    swatch = Line([0.0, 0.0, 0.0], [0.48, 0.0, 0.0], color=color, stroke_width=4.6)
    txt = scene.make_text(label, color=color)
    return VGroup(swatch, txt).arrange(RIGHT, buff=0.18)


def _math_legend_entry(scene, tex, color, font_size=30):
    from manim import Line, MathTex, RIGHT, VGroup
    swatch = Line([0.0, 0.0, 0.0], [0.48, 0.0, 0.0], color=color, stroke_width=4.6)
    mt = MathTex(tex, font_size=font_size, color=color)
    return VGroup(swatch, mt).arrange(RIGHT, buff=0.18)


def _make_sparsity_grid(scene, mask_orig, mask_fill=None, center=(-2.6, 0.15, 0.0),
                        box_side=3.4, col_orig="#58C4DD", col_fill="#FC6255"):
    """Build a crisp framed sparsity-pattern plot with colored square cells."""
    from manim import ManimColor, Rectangle, Square, VGroup
    n = mask_orig.shape[0]
    cell = float(box_side) / float(n)
    x0 = float(center[0]) - 0.5 * float(box_side) + 0.5 * cell
    y0 = float(center[1]) + 0.5 * float(box_side) - 0.5 * cell
    border = Rectangle(
        width=box_side + 0.08, height=box_side + 0.08,
        color=scene.ink(), stroke_width=2.0, fill_color=ManimColor("#141B27"), fill_opacity=0.92,
    ).move_to(list(center))
    orig_grp = VGroup()
    fill_grp = VGroup()
    c_orig = ManimColor(col_orig)
    c_fill = ManimColor(col_fill)
    sq_w = max(0.05, cell * 0.78)
    for i in range(n):
        for j in range(n):
            pos = [x0 + j * cell, y0 - i * cell, 0.0]
            if mask_orig[i, j]:
                sq = Square(side_length=sq_w, fill_color=c_orig, fill_opacity=0.92, stroke_width=0.0).move_to(pos)
                orig_grp.add(sq)
            elif mask_fill is not None and mask_fill[i, j]:
                sq = Square(side_length=sq_w, fill_color=c_fill, fill_opacity=0.92, stroke_width=0.0).move_to(pos)
                fill_grp.add(sq)
    return border, orig_grp, fill_grp
