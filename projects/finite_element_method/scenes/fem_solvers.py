"""Authoritative numerical finite element solvers and shared Manim visual helpers.

Every plotted curve, stress concentration field, Gauss quadrature evaluation,
element stiffness block, 2D triangle gradient, curved Q8 Jacobian determinant,
2D Poisson heat dome, 2D plane-stress cantilever beam deformation, Cea energy
comparison, and h/p convergence curve is computed directly by these real solvers.
"""

import math
import numpy as np


# ---------------------------------------------------------------------------
# 1. Kirsch plate-with-hole stress concentration & body-fitted vs. staircase meshes
# ---------------------------------------------------------------------------

def kirsch_hoop_stress(x, y, hole_r=0.34, sigma0=1.0):
    """Exact Kirsch circumferential hoop stress sigma_theta_theta around circular hole."""
    r2 = x * x + y * y
    r = math.sqrt(max(r2, hole_r * hole_r))
    rr = hole_r / r
    rr2 = rr * rr
    rr4 = rr2 * rr2
    cos2t = (x * x - y * y) / max(1e-12, r2)
    return 0.5 * sigma0 * (1.0 + rr2) - 0.5 * sigma0 * (1.0 + 3.0 * rr4) * cos2t


def plate_hole_area_errors(hole_r=0.34, n_grid=12, n_ang=12):
    """Exact relative area mismatch E_Omega for Cartesian stair-step vs body-fitted triangles."""
    true_area = 4.0 - math.pi * (hole_r ** 2)
    # Cartesian square grid on [-1, 1]^2
    h = 2.0 / n_grid
    keep = 0
    for i in range(n_grid):
        for j in range(n_grid):
            xc = -1.0 + (i + 0.5) * h
            yc = -1.0 + (j + 0.5) * h
            if xc * xc + yc * yc >= hole_r * hole_r:
                keep += 1
    cart_area = keep * h * h
    e_cart = abs(cart_area - true_area) / true_area
    # Inscribed regular n_ang-gon approximating circle
    poly_hole = 0.5 * n_ang * (hole_r ** 2) * math.sin(2.0 * math.pi / n_ang)
    tri_area = 4.0 - poly_hole
    e_tri = abs(tri_area - true_area) / true_area
    return e_cart, e_tri


# ---------------------------------------------------------------------------
# 2. 1D bar model, smoothed kink, and exact 1D P1/P2 FEM solvers
# ---------------------------------------------------------------------------

def bar_exact(x):
    """Smooth exact solution u(x) of -u''(x) = f(x) on [0, 1] with u(0) = u(1) = 0."""
    return math.sin(math.pi * x) + 0.30 * math.sin(2.0 * math.pi * x)


def bar_deriv(x):
    return math.pi * math.cos(math.pi * x) + 0.60 * math.pi * math.cos(2.0 * math.pi * x)


def bar_d2(x):
    return -(math.pi ** 2) * math.sin(math.pi * x) - 1.20 * (math.pi ** 2) * math.sin(2.0 * math.pi * x)


def bar_source(x):
    return -bar_d2(x)


def smoothed_kink(x, xk=0.50, eps=0.08):
    """Smoothly rounded tent corner u(x), slope u'(x), and curvature u''(x) as eps -> 0."""
    z = (x - xk) / max(1e-4, eps)
    # u(x) = 1.0 - eps * log(2 cosh(z)) + const, shifted so u(0) ~ 0
    # Compute log(cosh(z)) stably
    az = abs(z)
    lcosh = az + math.log(1.0 + math.exp(-2.0 * az)) - math.log(2.0)
    z0 = (0.0 - xk) / max(1e-4, eps)
    az0 = abs(z0)
    lcosh0 = az0 + math.log(1.0 + math.exp(-2.0 * az0)) - math.log(2.0)
    u = 1.6 * (eps * (lcosh0 - lcosh))
    du = -1.6 * math.tanh(z)
    sech = 1.0 / math.cosh(min(30.0, az))
    d2u = -(1.6 / max(1e-4, eps)) * (sech * sech)
    return u, du, d2u


def gauss_rule(n_q):
    """Exact Gauss-Legendre points xi_q and weights w_q on [-1, 1]."""
    if n_q == 1:
        return np.array([0.0]), np.array([2.0])
    if n_q == 2:
        a = 1.0 / math.sqrt(3.0)
        return np.array([-a, a]), np.array([1.0, 1.0])
    if n_q == 3:
        a = math.sqrt(3.0 / 5.0)
        return np.array([-a, 0.0, a]), np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0])
    pts, wts = np.polynomial.legendre.leggauss(int(n_q))
    return pts, wts


def degree5_poly(xi):
    """Smooth degree-5 polynomial on [-1, 1] with positive area and clean waves."""
    return 1.05 + 0.35 * xi - 0.45 * (xi ** 2) + 0.30 * (xi ** 3) + 0.55 * (xi ** 4) - 0.35 * (xi ** 5)


def degree5_exact_integral():
    """Exact integral of degree5_poly(xi) over [-1, 1]."""
    # Only even powers survive: 2 * (1.05 - 0.45/3 + 0.55/5) = 2 * (1.05 - 0.15 + 0.11) = 2.02
    return 2.0 * (1.05 - 0.45 / 3.0 + 0.55 / 5.0)


def composite_gauss(fn, a, b, n_sub=4, n_q=4):
    """High-accuracy composite Gauss-Legendre integration on [a, b]."""
    pts, wts = gauss_rule(n_q)
    h = (b - a) / float(n_sub)
    total = 0.0
    for s in range(n_sub):
        x0 = a + s * h
        mid = x0 + 0.5 * h
        half = 0.5 * h
        for xi, w in zip(pts, wts):
            total += half * w * float(fn(mid + half * float(xi)))
    return total


def p1_element_ke(k_e=1.0, h_e=1.0):
    c = float(k_e) / float(h_e)
    return c * np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=float)


def p2_element_ke(k_e=1.0, h_e=1.0):
    c = float(k_e) / (3.0 * float(h_e))
    return c * np.array(
        [[7.0, -8.0, 1.0], [-8.0, 16.0, -8.0], [1.0, -8.0, 7.0]], dtype=float
    )


def solve_1d_bar_bcs(n_elem=4, k_val=1.0, f_const=2.0, g0=0.35, q_bar=0.80):
    """Assemble 1D P1 stiffness K_raw and load f_raw, apply u(0)=g0 lifting and k u'(L)=q_bar,
    solve K_tilde u = f_tilde, and recover exact support reaction R_0."""
    h = 1.0 / float(n_elem)
    n_nodes = n_elem + 1
    K_raw = np.zeros((n_nodes, n_nodes), dtype=float)
    f_raw = np.zeros(n_nodes, dtype=float)
    ke = p1_element_ke(k_val, h)
    fe = np.array([0.5 * f_const * h, 0.5 * f_const * h], dtype=float)
    for e in range(n_elem):
        idx = [e, e + 1]
        for a in range(2):
            f_raw[idx[a]] += fe[a]
            for b in range(2):
                K_raw[idx[a], idx[b]] += ke[a, b]
    # Natural Neumann flux at right end x = L
    f_raw[-1] += float(q_bar)
    # Symmetric Dirichlet lifting at left end x = 0: u(0) = g0
    K_tilde = K_raw.copy()
    f_tilde = f_raw.copy()
    for i in range(1, n_nodes):
        f_tilde[i] -= K_tilde[i, 0] * float(g0)
    K_tilde[0, :] = 0.0
    K_tilde[:, 0] = 0.0
    K_tilde[0, 0] = 1.0
    f_tilde[0] = float(g0)
    u = np.linalg.solve(K_tilde, f_tilde)
    r0 = float((K_raw @ u - f_raw)[0])
    xs = np.linspace(0.0, 1.0, n_nodes)
    return {
        "xs": xs, "K_raw": K_raw, "f_raw": f_raw,
        "K_tilde": K_tilde, "f_tilde": f_tilde, "u": u, "R0": r0,
    }


# ---------------------------------------------------------------------------
# 3. 2D linear triangles & curved Q8 isoparametric map with exact det(J)
# ---------------------------------------------------------------------------

def triangle_gradients(verts):
    """Return area A and constant shape gradients grad N_a for CCW vertices [(x0,y0),(x1,y1),(x2,y2)]."""
    (x0, y0), (x1, y1), (x2, y2) = verts
    two_a = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    area = 0.5 * abs(two_a)
    grads = np.array([
        [(y1 - y2) / two_a, (x2 - x1) / two_a],
        [(y2 - y0) / two_a, (x0 - x2) / two_a],
        [(y0 - y1) / two_a, (x1 - x0) / two_a],
    ], dtype=float)
    return area, grads


def q8_shape_and_jac(xi, eta, ctrl_pts):
    """Exact 8-node serendipity Q8 shape functions N_a, mapped (x, y), and det(J).

    Node ordering:
      0: (-1,-1), 1: (1,-1), 2: (1,1), 3: (-1,1)  (corners)
      4: (0,-1),  5: (1,0),  6: (0,1), 7: (-1,0)  (mid-sides)
    """
    r, s = float(xi), float(eta)
    N = np.array([
        0.25 * (1 - r) * (1 - s) * (-r - s - 1),
        0.25 * (1 + r) * (1 - s) * (r - s - 1),
        0.25 * (1 + r) * (1 + s) * (r + s - 1),
        0.25 * (1 - r) * (1 + s) * (-r + s - 1),
        0.5 * (1 - r * r) * (1 - s),
        0.5 * (1 + r) * (1 - s * s),
        0.5 * (1 - r * r) * (1 + s),
        0.5 * (1 - r) * (1 - s * s),
    ], dtype=float)
    dN_dr = np.array([
        0.25 * (1 - s) * (2 * r + s),
        0.25 * (1 - s) * (2 * r - s),
        0.25 * (1 + s) * (2 * r + s),
        0.25 * (1 + s) * (2 * r - s),
        -r * (1 - s),
        0.5 * (1 - s * s),
        -r * (1 + s),
        -0.5 * (1 - s * s),
    ], dtype=float)
    dN_ds = np.array([
        0.25 * (1 - r) * (r + 2 * s),
        0.25 * (1 + r) * (-r + 2 * s),
        0.25 * (1 + r) * (r + 2 * s),
        0.25 * (1 - r) * (-r + 2 * s),
        -0.5 * (1 - r * r),
        -s * (1 + r),
        0.5 * (1 - r * r),
        -s * (1 - r),
    ], dtype=float)
    pts = np.asarray(ctrl_pts, dtype=float)
    xy = N @ pts
    dx_dr, dy_dr = dN_dr @ pts
    dx_ds, dy_ds = dN_ds @ pts
    det_j = float(dx_dr * dy_ds - dx_ds * dy_dr)
    return xy, det_j


def curved_arc_q8_nodes(mid_shift=0.0):
    """CCW curved annular sector Q8 element (xi=radial outward, eta=CCW angle -> det(J) > 0).
    mid_shift > 0.30 slides inner-arc mid-side node 7 past quarter-point -> det(J) <= 0."""
    r_in, r_out = 0.65, 1.35
    th0, th1 = 0.12, 1.45
    th_m = 0.5 * (th0 + th1)
    th_in_mid = th_m - mid_shift * (th1 - th0)
    r_m = 0.5 * (r_in + r_out)
    return np.array([
        [r_in * math.cos(th0), r_in * math.sin(th0)],
        [r_out * math.cos(th0), r_out * math.sin(th0)],
        [r_out * math.cos(th1), r_out * math.sin(th1)],
        [r_in * math.cos(th1), r_in * math.sin(th1)],
        [r_m * math.cos(th0), r_m * math.sin(th0)],
        [r_out * math.cos(th_m), r_out * math.sin(th_m)],
        [r_m * math.cos(th1), r_m * math.sin(th1)],
        [r_in * math.cos(th_in_mid), r_in * math.sin(th_in_mid)],
    ], dtype=float)


# ---------------------------------------------------------------------------
# 4. Real 2D P1 triangular Poisson heat solver & CST plane-stress cantilever beam
# ---------------------------------------------------------------------------

def solve_2d_heat_lshape(m=8, source_f=24.0):
    """Genuine 2D P1 triangular FEM Poisson solver on L-shaped domain with u = 0 on boundary."""
    half = m // 2
    idx_map = {}
    nodes = []
    is_dir = []
    for j in range(m + 1):
        for i in range(m + 1):
            if i > half and j > half:
                continue
            nid = len(nodes)
            idx_map[(i, j)] = nid
            nodes.append((i / float(m), j / float(m)))
            on_outer = (i == 0 or j == 0 or i == m or j == m)
            on_notch = (i == half and j >= half) or (j == half and i >= half)
            is_dir.append(on_outer or on_notch)
    tris = []
    for j in range(m):
        for i in range(m):
            if i >= half and j >= half:
                continue
            n00 = idx_map[(i, j)]
            n10 = idx_map[(i + 1, j)]
            n11 = idx_map[(i + 1, j + 1)]
            n01 = idx_map[(i, j + 1)]
            if (i + j) % 2 == 0:
                tris.append((n00, n10, n11))
                tris.append((n00, n11, n01))
            else:
                tris.append((n00, n10, n01))
                tris.append((n10, n11, n01))
    n_dof = len(nodes)
    K = np.zeros((n_dof, n_dof), dtype=float)
    F = np.zeros(n_dof, dtype=float)
    for tri in tris:
        verts = [nodes[k] for k in tri]
        area, grads = triangle_gradients(verts)
        for a in range(3):
            F[tri[a]] += (area / 3.0) * float(source_f)
            for b in range(3):
                K[tri[a], tri[b]] += area * float(np.dot(grads[a], grads[b]))
    for i, fixed in enumerate(is_dir):
        if fixed:
            K[i, :] = 0.0
            K[:, i] = 0.0
            K[i, i] = 1.0
            F[i] = 0.0
    T = np.linalg.solve(K, F)
    return np.asarray(nodes, dtype=float), tris, T


def solve_2d_elastic_beam(nx=8, ny=4, L=2.0, H=0.52, E=1000.0, nu=0.30, load_scale=1.0):
    """Genuine 2D plane-stress CST triangular FEM solver (K^e = t A B^T C B) for clamped cantilever."""
    fac = E / (1.0 - nu * nu)
    C = fac * np.array([
        [1.0, nu, 0.0],
        [nu, 1.0, 0.0],
        [0.0, 0.0, 0.5 * (1.0 - nu)],
    ], dtype=float)
    nodes = []
    for j in range(ny + 1):
        for i in range(nx + 1):
            nodes.append((i / float(nx) * L, j / float(ny) * H))
    stride = nx + 1
    tris = []
    for j in range(ny):
        for i in range(nx):
            n00 = j * stride + i
            n10 = n00 + 1
            n01 = (j + 1) * stride + i
            n11 = n01 + 1
            if (i + j) % 2 == 0:
                tris.append((n00, n10, n11))
                tris.append((n00, n11, n01))
            else:
                tris.append((n00, n10, n01))
                tris.append((n10, n11, n01))
    n_dof = 2 * len(nodes)
    K = np.zeros((n_dof, n_dof), dtype=float)
    F = np.zeros(n_dof, dtype=float)
    elem_B = []
    for tri in tris:
        verts = [nodes[k] for k in tri]
        area, grads = triangle_gradients(verts)
        B = np.zeros((3, 6), dtype=float)
        for a in range(3):
            bx, by = grads[a]
            B[0, 2 * a] = bx
            B[1, 2 * a + 1] = by
            B[2, 2 * a] = by
            B[2, 2 * a + 1] = bx
        ke = area * (B.T @ C @ B)
        dofs = [2 * tri[0], 2 * tri[0] + 1, 2 * tri[1], 2 * tri[1] + 1, 2 * tri[2], 2 * tri[2] + 1]
        elem_B.append((dofs, B))
        for r in range(6):
            for c_idx in range(6):
                K[dofs[r], dofs[c_idx]] += ke[r, c_idx]
    # Consistent tip downward shear traction along right edge x = L
    total_p = -1.60 * float(load_scale)
    for j in range(ny + 1):
        nid = j * stride + nx
        wt = (0.5 / ny) if j in (0, ny) else (1.0 / ny)
        F[2 * nid + 1] += total_p * wt
    # Clamped left wall x = 0: u_x = u_y = 0
    for j in range(ny + 1):
        nid = j * stride
        for d in (2 * nid, 2 * nid + 1):
            K[d, :] = 0.0
            K[:, d] = 0.0
            K[d, d] = 1.0
            F[d] = 0.0
    U = np.linalg.solve(K, F)
    vm = np.zeros(len(tris), dtype=float)
    for t_idx, (dofs, B) in enumerate(elem_B):
        ue = np.array([U[d] for d in dofs], dtype=float)
        stress = C @ (B @ ue)
        sxx, syy, sxy = stress[0], stress[1], stress[2]
        vm[t_idx] = math.sqrt(max(0.0, sxx * sxx - sxx * syy + syy * syy + 3.0 * sxy * sxy))
    return np.asarray(nodes, dtype=float), tris, U, vm


# ---------------------------------------------------------------------------
# 5. Cea's lemma varying k(x) solver & real h/p/corner convergence curves
# ---------------------------------------------------------------------------

def solve_cea_variable_k(n_elem=4, beta=6.0, perturb=0.18):
    """Exact 1D Galerkin FEM for -(k(x) u')' = f(x) with k(x) = 1 + beta x^2 vs I_h u & perturbed v_h."""
    def k_fn(x):
        return 1.0 + beta * x * x

    def dk_fn(x):
        return 2.0 * beta * x

    def u_ex(x):
        return math.sin(math.pi * x) + 0.35 * math.sin(2.0 * math.pi * x)

    def du_ex(x):
        return math.pi * math.cos(math.pi * x) + 0.70 * math.pi * math.cos(2.0 * math.pi * x)

    def d2u_ex(x):
        return -(math.pi ** 2) * math.sin(math.pi * x) - 1.40 * (math.pi ** 2) * math.sin(2.0 * math.pi * x)

    def f_ex(x):
        return -(dk_fn(x) * du_ex(x) + k_fn(x) * d2u_ex(x))

    h = 1.0 / float(n_elem)
    m = n_elem - 1
    k_el = np.array([composite_gauss(k_fn, e * h, (e + 1) * h, n_sub=4) / (h * h) for e in range(n_elem)])
    K = np.zeros((m, m), dtype=float)
    rhs = np.zeros(m, dtype=float)
    for i in range(m):
        K[i, i] = k_el[i] + k_el[i + 1]
        if i > 0:
            K[i, i - 1] = -k_el[i]
        if i < m - 1:
            K[i, i + 1] = -k_el[i + 1]
        xL, xC, xR = i * h, (i + 1) * h, (i + 2) * h
        rhs[i] = (
            composite_gauss(lambda x: f_ex(x) * ((x - xL) / h), xL, xC, n_sub=4)
            + composite_gauss(lambda x: f_ex(x) * ((xR - x) / h), xC, xR, n_sub=4)
        )
    u_int = np.linalg.solve(K, rhs)
    xs = np.linspace(0.0, 1.0, n_elem + 1)
    u_fem = np.zeros(n_elem + 1, dtype=float)
    u_fem[1:-1] = u_int
    u_interp = np.array([u_ex(x) for x in xs], dtype=float)
    u_pert = u_fem.copy()
    u_pert[max(1, n_elem // 2)] += float(perturb)

    def energy_err(arr):
        tot = 0.0
        for e in range(n_elem):
            sl = (arr[e + 1] - arr[e]) / h
            tot += composite_gauss(lambda x: k_fn(x) * ((du_ex(x) - sl) ** 2), e * h, (e + 1) * h, n_sub=4)
        return math.sqrt(max(0.0, tot))

    return {
        "xs": xs, "u_ex_fn": u_ex, "u_fem": u_fem, "u_interp": u_interp, "u_pert": u_pert,
        "err_fem": energy_err(u_fem), "err_interp": energy_err(u_interp), "err_pert": energy_err(u_pert),
    }


def compute_hp_convergence():
    """Real Galerkin H1 & L2 error curves for smooth C^inf vs corner-singular (s = 2/3)."""
    def exact(x, singular=False):
        if not singular:
            return (
                math.sin(math.pi * x) + 0.5 * math.sin(2.0 * math.pi * x),
                math.pi * math.cos(math.pi * x) + math.pi * math.cos(2.0 * math.pi * x),
            )
        alpha = 7.0 / 6.0  # H^(1 + 2/3) regularity -> s = 2/3!
        xs = max(1e-12, x)
        return (xs ** alpha) - x, alpha * (xs ** (alpha - 1.0)) - 1.0

    nes = [4, 8, 16, 32]
    hs = [1.0 / ne for ne in nes]
    p1_h1, p1_l2, p2_h1, sing_h1 = [], [], [], []
    for ne in nes:
        h = 1.0 / float(ne)
        # Smooth P1 (exact nodal projection in 1D constant-k!)
        e1_h1, e1_l2, e2_h1, es_h1 = 0.0, 0.0, 0.0, 0.0
        for e in range(ne):
            x0, x1 = e * h, (e + 1) * h
            u0, _ = exact(x0, False)
            u1, _ = exact(x1, False)
            sl = (u1 - u0) / h
            e1_h1 += composite_gauss(lambda x: (exact(x, False)[1] - sl) ** 2, x0, x1, n_sub=3)
            e1_l2 += composite_gauss(
                lambda x: (exact(x, False)[0] - ((1.0 - (x - x0) / h) * u0 + ((x - x0) / h) * u1)) ** 2,
                x0, x1, n_sub=3)
            # Hierarchic P2 bubble: psi(t) = 4 t (1-t), int (dpsi/dx)^2 = 16/(3h)
            rhs_b = composite_gauss(
                lambda x: exact(x, False)[1] * (4.0 * (1.0 - 2.0 * (x - x0) / h) / h), x0, x1, n_sub=4)
            b_coef = rhs_b * (3.0 * h / 16.0)
            e2_h1 += composite_gauss(
                lambda x: (exact(x, False)[1] - (sl + b_coef * 4.0 * (1.0 - 2.0 * (x - x0) / h) / h)) ** 2,
                x0, x1, n_sub=4)
            # Singular s=2/3 P1
            s0, _ = exact(x0, True)
            s1, _ = exact(x1, True)
            sl_s = (s1 - s0) / h
            nsub = 12 if e == 0 else 3
            es_h1 += composite_gauss(lambda x: (exact(x, True)[1] - sl_s) ** 2, x0, x1, n_sub=nsub)
        p1_h1.append(math.sqrt(max(1e-24, e1_h1)))
        p1_l2.append(math.sqrt(max(1e-24, e1_l2)))
        p2_h1.append(math.sqrt(max(1e-24, e2_h1)))
        sing_h1.append(math.sqrt(max(1e-24, es_h1)))
    return {
        "hs": np.array(hs), "p1_h1": np.array(p1_h1), "p1_l2": np.array(p1_l2),
        "p2_h1": np.array(p2_h1), "sing_h1": np.array(sing_h1),
    }


# ---------------------------------------------------------------------------
# 6. Shared CVD-safe palettes & framed Manim drawing helpers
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
                   y_range=(-0.15, 1.45, 0.5)):
    from manim import Axes, DOWN, LEFT, Line, VGroup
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


def _make_cube_wireframe(center=(0.0, 0.0, 0.0), side=3.4, color="#B8C7DC", stroke_width=1.4):
    """Exact 1:1:1 wireframe cube box for 3D FEM scenes."""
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
