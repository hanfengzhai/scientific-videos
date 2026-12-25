import math
import re
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LS_SCENES = ROOT / "projects" / "linear_solvers" / "scenes"
if str(LS_SCENES) not in sys.path:
    sys.path.insert(0, str(LS_SCENES))


def test_linear_solvers_manifest_lints_and_obeys_duo_cadence():
    from scivid.manifest import BeatLinter, ManifestLoader

    manifest = ManifestLoader(ROOT / "projects" / "linear_solvers" / "video.yaml").load()
    assert manifest.slug == "linear_solvers"
    assert manifest.mode == "duo_conversation"
    assert manifest.voice_mode == "duo_conversation"
    assert manifest.theme == "slate_3b1b"
    assert len(manifest.scenes) == 15

    issues = BeatLinter().lint(manifest)
    assert BeatLinter().passed(issues), BeatLinter().report_lines(issues)

    total_beats = sum(len(s.beats) for s in manifest.scenes)
    assert 165 <= total_beats <= 178, f"Expected 165..178 beats, got {total_beats}"

    host_n = 0
    co_n = 0
    within_holds = 0
    global_speakers = []
    prev_scene_last = None

    for sc in manifest.scenes:
        assert 10 <= len(sc.beats) <= 12, f"{sc.id} has {len(sc.beats)} beats"
        on_words = [w for w in sc.on_screen.strip().split() if w]
        assert len(on_words) <= 8, f"{sc.id} on_screen exceeds 8 words: {sc.on_screen}"
        first_spk = sc.beat_speaker(0)
        if prev_scene_last is not None:
            assert first_spk != prev_scene_last, f"Same-speaker cross-scene cut before {sc.id}: {first_spk}"
        prev_spk = None
        for idx, txt in enumerate(sc.beats):
            spk = sc.beat_speaker(idx)
            global_speakers.append(spk)
            if spk == "host":
                host_n += 1
            elif spk == "co_author":
                co_n += 1
            if prev_spk == spk:
                within_holds += 1
            prev_spk = spk
            words = [w for w in txt.strip().split() if w]
            assert 15 <= len(words) <= 28, f"{sc.id}[{idx}] has {len(words)} words: {txt}"
            assert "!" not in txt, f"{sc.id}[{idx}] exclamation mark"
            assert ";" not in txt, f"{sc.id}[{idx}] semicolon"
            assert "\u2014" not in txt and "--" not in txt, f"{sc.id}[{idx}] em dash"
            assert not re.search(r"\b(rather than|instead of|cleanly|local|updating)\b", txt, re.I), f"{sc.id}[{idx}] banned phrase"
            assert not re.search(r"\blive\s+[a-z]+\b", txt, re.I), f"{sc.id}[{idx}] 'live <noun>'"
        prev_scene_last = prev_spk

    # Check global max consecutive run <= 2
    run = 1
    for i in range(1, len(global_speakers)):
        if global_speakers[i] == global_speakers[i - 1]:
            run += 1
            assert run <= 2, f"3-beat speaker run at global beat {i}"
        else:
            run = 1

    assert abs(host_n - co_n) <= 8, f"Speaker imbalance: host={host_n}, co_author={co_n}"
    assert 22 <= within_holds <= 27, f"Expected 22..27 within-scene holds, got {within_holds}"


def test_scene_files_have_no_urls_no_arrow3d_no_bare_text():
    url_re = re.compile(r"(?:https?://|www\.|\b[A-Za-z0-9-]+\.(?:com|org|edu|io|net|gov|dev)\b)", re.I)
    for fname in ("ls_solvers.py", "ls_part1_direct_sparse.py", "ls_part2_krylov.py", "ls_part3_precond_multigrid.py"):
        src = (LS_SCENES / fname).read_text(encoding="utf-8")
        assert not url_re.search(src), f"URL found in {fname}"
        assert "Arrow3D(" not in src, f"Slow Arrow3D used in {fname}"
        assert not re.search(r"\bText\(", src), f"Bare Text() used in {fname}"


def test_direct_factorizations_lu_cholesky_ldlt_qr_and_svd():
    from ls_solvers import (
        cholesky_factor,
        cholesky_solve,
        ldlt_factor,
        lu_factor_partial_pivot,
        lu_solve,
        qr_householder,
        qr_orthogonality_benchmark,
        svd_conditioning_3d,
    )

    # LU with tiny top pivot requires partial pivoting
    A_piv = np.array([[1e-12, 1.0, 2.0], [1.0, 2.0, 1.0], [2.0, 1.0, 4.0]], dtype=float)
    b = np.array([3.0, 4.0, 7.0], dtype=float)
    lu = lu_factor_partial_pivot(A_piv, pivot=True)
    assert not lu["breakdown"]
    assert lu["backward_error"] < 1e-13
    assert lu["growth_factor"] < 10.0
    x = lu_solve(lu["L"], lu["U"], lu["P"], b)
    assert float(np.linalg.norm(A_piv @ x - b)) < 1e-12

    # Cholesky on SPD vs indefinite failure
    A_spd = np.array([[4.0, 1.0, 0.5], [1.0, 5.0, 1.2], [0.5, 1.2, 3.0]], dtype=float)
    ch = cholesky_factor(A_spd)
    assert ch["spd"] and ch["residual_error"] < 1e-14
    xc = cholesky_solve(ch["L"], b)
    assert float(np.linalg.norm(A_spd @ xc - b)) < 1e-13

    A_indef = np.array([[2.0, 1.0], [1.0, -2.0]], dtype=float)
    assert not cholesky_factor(A_indef)["spd"]
    ld = ldlt_factor(A_indef)
    assert not ld["breakdown"] and ld["inertia"]["pos"] == 1 and ld["inertia"]["neg"] == 1
    assert ld["residual_error"] < 1e-14

    # QR Householder stays near machine epsilon while CGS loses orthogonality
    qr = qr_householder(A_piv)
    assert qr["orth_error"] < 1e-14 and qr["residual_error"] < 1e-14
    qb = qr_orthogonality_benchmark(kappas=(1e1, 1e4, 1e7))
    assert qb["householder"][-1] < 1e-13
    assert qb["cgs"][-1] > 1e4 * qb["householder"][-1]

    # 3D SVD conditioning & Tikhonov bound
    svd = svd_conditioning_3d(sigmas=(1.60, 0.88, 0.28))
    assert abs(svd["kappa"] - (1.60 / 0.28)) < 1e-12
    assert svd["rel_x"] <= svd["kappa"] * svd["rel_b"] + 1e-12


def test_sparse_csr_fillin_rcm_and_nested_dissection():
    from ls_solvers import (
        arrow_matrix,
        csr_matvec,
        dense_to_csr,
        half_bandwidth,
        nested_dissection_2d_ordering,
        permute_matrix,
        poisson_2d_matrix,
        rcm_ordering,
        symbolic_lu_fillin,
        tridiag_matrix,
    )

    # Exact 4x4 symmetric tridiagonal CSR invariants (matches Scene 04 arrays)
    A_tri4 = tridiag_matrix(n=4, diag=4.0, offdiag=-1.0)
    csr4 = dense_to_csr(A_tri4)
    assert csr4["nnz"] == 10
    assert len(csr4["val"]) == csr4["nnz"]
    assert len(csr4["col_idx"]) == csr4["nnz"]
    assert len(csr4["row_ptr"]) == 5 and int(csr4["row_ptr"][-1]) == csr4["nnz"]
    for row_i in range(4):
        c_slice = csr4["col_idx"][int(csr4["row_ptr"][row_i]):int(csr4["row_ptr"][row_i + 1])]
        assert len(c_slice) >= 1 and np.all(np.diff(c_slice) > 0)
        assert int(c_slice[0]) >= 0 and int(c_slice[-1]) < 4
    v4 = np.array([1.0, 2.0, -1.0, 3.0], dtype=float)
    assert np.allclose(csr_matvec(csr4, v4), A_tri4 @ v4, atol=1e-13)
    expected_i4 = (2.0 * csr4["nnz"]) / (12.0 * csr4["nnz"] + 20.0 * 4)
    assert abs(csr4["intensity"] - expected_i4) < 1e-15 and csr4["intensity"] < 0.17

    A_hub = arrow_matrix(n=8, hub_first=True)
    A_leaf = arrow_matrix(n=8, hub_first=False)
    csr = dense_to_csr(A_hub)
    v = np.linspace(1.0, 8.0, 8)
    assert np.allclose(csr_matvec(csr, v), A_hub @ v, atol=1e-13)
    assert csr["intensity"] < 0.17

    f_hub = symbolic_lu_fillin(A_hub)
    f_leaf = symbolic_lu_fillin(A_leaf)
    assert f_hub["nnz_total"] == 64 and f_hub["fill_ratio"] > 2.5
    assert f_leaf["nnz_added"] == 0 and abs(f_leaf["fill_ratio"] - 1.0) < 1e-12

    # 2D 7x4 grid: RCM strictly shrinks bandwidth and Nested Dissection achieves lowest fill-in!
    A_2d = poisson_2d_matrix(7, 4)
    f_nat = symbolic_lu_fillin(A_2d)
    A_rcm = permute_matrix(A_2d, rcm_ordering(A_2d))
    f_rcm = symbolic_lu_fillin(A_rcm)
    A_nd = permute_matrix(A_2d, nested_dissection_2d_ordering(7, 4))
    f_nd = symbolic_lu_fillin(A_nd)
    assert half_bandwidth(A_rcm) < half_bandwidth(A_2d)
    assert f_nd["nnz_total"] < f_rcm["nnz_total"] < f_nat["nnz_total"]


def test_stationary_smoothers_and_krylov_solvers():
    from ls_solvers import (
        bicgstab_solve,
        bowl_2d_paths,
        conjugate_gradient,
        gmres_arnoldi,
        make_advection_diffusion_2d,
        make_saddle_point_matrix,
        minres_lanczos,
        poisson_2d_matrix,
        stationary_smooth_1d,
        steepest_descent_solve,
    )

    # 2D bowl: CG hits exact minimum in 2 steps while Steepest Descent zigzags across steep walls
    for kap in (7.0, 9.0):
        bowl = bowl_2d_paths(kappa=kap)
        assert len(bowl["cg_pts"]) == 3
        assert bowl["cg_energies"][-1] < 1e-14
        assert len(bowl["sd_pts"]) > 8
        assert bowl["sd_energies"][1] > 0.45 * bowl["sd_energies"][0]
        assert np.all(np.diff(bowl["sd_energies"]) < 0.0)

    # Stationary damped Jacobi kills high-frequency mode much faster than low-frequency mode
    sm = stationary_smooth_1d(n=31, method="damped_jacobi", omega=2.0 / 3.0, n_sweeps=6)
    assert sm["rho"] < 1.0
    assert sm["high_amps"][-1] < 0.05 * sm["high_amps"][0]
    assert sm["low_amps"][-1] > 0.85 * sm["low_amps"][0]

    # CG beats Steepest Descent dramatically on 2D Poisson SPD
    A_spd = poisson_2d_matrix(6, 6)
    rng = np.random.default_rng(5)
    b_spd = rng.standard_normal(A_spd.shape[0])
    cg = conjugate_gradient(A_spd, b_spd, tol=1e-10, max_iter=80)
    sd = steepest_descent_solve(A_spd, b_spd, tol=1e-10, max_iter=80)
    assert cg["converged"] and cg["iters"] < sd["iters"]
    assert float(np.linalg.norm(A_spd @ cg["x"] - b_spd)) / float(np.linalg.norm(b_spd)) < 1e-9

    # GMRES full is monotone non-increasing and solves nonsymmetric matrix
    A_ns = make_advection_diffusion_2d(6, 6, peclet=5.0)
    b_ns = rng.standard_normal(A_ns.shape[0])
    gm = gmres_arnoldi(A_ns, b_ns, restart=None, tol=1e-10, max_iter=50)
    assert gm["converged"]
    assert np.all(np.diff(gm["rel_res"]) <= 1e-11)

    # MINRES solves symmetric indefinite saddle-point where CG fails
    A_sad, _, _ = make_saddle_point_matrix(14, 5)
    b_sad = rng.standard_normal(A_sad.shape[0])
    eigs = np.linalg.eigvalsh(A_sad)
    assert float(np.min(eigs)) < 0.0 < float(np.max(eigs))
    mr = minres_lanczos(A_sad, b_sad, tol=1e-9, max_iter=60)
    assert mr["converged"]
    assert float(np.linalg.norm(A_sad @ mr["x"] - b_sad)) / float(np.linalg.norm(b_sad)) < 1e-8

    # BiCGSTAB solves nonsymmetric system accurately
    bcg = bicgstab_solve(A_ns, b_ns, tol=1e-9, max_iter=80)
    assert bcg["converged"]
    assert float(np.linalg.norm(A_ns @ bcg["x"] - b_ns)) / float(np.linalg.norm(b_ns)) < 1e-8


def test_ilu_icc_multigrid_schwarz_and_petsc_benchmarks():
    from ls_solvers import (
        additive_schwarz_solve,
        conjugate_gradient,
        gmres_arnoldi,
        icc0_factor,
        icc_apply,
        ilu0_factor,
        ilu_apply,
        iluk_pattern,
        make_advection_diffusion_2d,
        multigrid_scaling_study,
        multigrid_vcycle_1d,
        petsc_benchmark_suite,
        poisson_2d_matrix,
    )

    # ILU(0) preserves sparsity pattern and slashes GMRES steps
    A_ns = make_advection_diffusion_2d(7, 7, peclet=4.5)
    rng = np.random.default_rng(13)
    b_ns = rng.standard_normal(A_ns.shape[0])
    p0 = iluk_pattern(A_ns, level_cap=0)
    p1 = iluk_pattern(A_ns, level_cap=1)
    assert int(np.sum(p1)) > int(np.sum(p0))
    ilu = ilu0_factor(A_ns)
    assert np.array_equal(ilu["pattern"], p0)
    g_bare = gmres_arnoldi(A_ns, b_ns, restart=20, tol=1e-8, max_iter=100)
    g_ilu = gmres_arnoldi(A_ns, b_ns, restart=20, M_inv=lambda v: ilu_apply(ilu, v), side="right", tol=1e-8, max_iter=100)
    assert g_ilu["converged"] and g_ilu["iters"] < g_bare["iters"]

    # ICC(0) speeds up CG on SPD Poisson
    A_spd = poisson_2d_matrix(7, 7)
    b_spd = rng.standard_normal(A_spd.shape[0])
    icc = icc0_factor(A_spd)
    c_bare = conjugate_gradient(A_spd, b_spd, tol=1e-8, max_iter=150)
    c_icc = conjugate_gradient(A_spd, b_spd, M_inv=lambda v: icc_apply(icc, v), tol=1e-8, max_iter=150)
    assert c_icc["converged"] and c_icc["iters"] < c_bare["iters"]

    # Multigrid V-cycle converges fast and mesh-independently across n = 15..255!
    mg_one = multigrid_vcycle_1d(n_interior=63, n_cycles=20, tol=1e-9)
    assert mg_one["converged"] and mg_one["iters"] <= 14
    study = multigrid_scaling_study(sizes=(15, 31, 63, 127), tol=1e-8)
    assert int(np.max(study["mg_iters"])) <= 14
    assert int(study["cg_iters"][-1]) > 3 * int(study["mg_iters"][-1])

    # Additive Schwarz (2D Poisson): overlap beats Block Jacobi (overlap=0) and coarse space cuts kappa further
    r_bj = additive_schwarz_solve(nx=15, ny=15, px=4, py=4, overlap=0, coarse=False, tol=1e-8)
    r_ov = additive_schwarz_solve(nx=15, ny=15, px=4, py=4, overlap=2, coarse=False, tol=1e-8)
    r_2l = additive_schwarz_solve(nx=15, ny=15, px=4, py=4, overlap=2, coarse=True, tol=1e-8)
    assert r_ov["converged"] and r_2l["converged"]
    assert r_ov["iters"] < r_bj["iters"]
    assert r_2l["iters"] < r_ov["iters"] and r_2l["kappa"] < r_ov["kappa"] < r_bj["kappa"]

    # PETSc 3-class benchmark suite confirms preconditioning wins on all 3 classes
    bench = petsc_benchmark_suite()
    assert bench["spd_pc"] < bench["spd_bare"]
    assert bench["saddle_pc"] < bench["saddle_bare"]
    assert bench["nonsym_pc"] < bench["nonsym_bare"]
