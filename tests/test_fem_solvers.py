import math
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FEM_SCENES = ROOT / "projects" / "finite_element_method" / "scenes"
if str(FEM_SCENES) not in sys.path:
    sys.path.insert(0, str(FEM_SCENES))


def test_fem_manifest_lints_cleanly_and_is_duo():
    from scivid.manifest import BeatLinter, ManifestLoader

    manifest = ManifestLoader(ROOT / "projects" / "finite_element_method" / "video.yaml").load()
    assert manifest.mode == "duo_conversation"
    assert manifest.voice_mode == "duo_conversation"
    assert len(manifest.scenes) == 15
    issues = BeatLinter().lint(manifest)
    assert BeatLinter().passed(issues), BeatLinter().report_lines(issues)
    speakers = [s.beat_speaker(i) for s in manifest.scenes for i in range(len(s.beats))]
    assert "host" in speakers and "co_author" in speakers


def test_kirsch_stress_peaks_at_3_sigma0_and_triangles_beat_staircase():
    from fem_solvers import kirsch_hoop_stress, plate_hole_area_errors

    # At top rim (x = 0, y = R): cos(2*theta) = -1 -> sigma = 0.5*(2) - 0.5*(4)*(-1) = 3.0!
    assert abs(kirsch_hoop_stress(0.0, 0.34, hole_r=0.34, sigma0=1.0) - 3.0) < 1e-9
    # At side rim (x = R, y = 0): cos(2*theta) = +1 -> sigma = 0.5*(2) - 0.5*(4)*(+1) = -1.0!
    assert abs(kirsch_hoop_stress(0.34, 0.0, hole_r=0.34, sigma0=1.0) - (-1.0)) < 1e-9
    e_cart, e_tri = plate_hole_area_errors(hole_r=0.34, n_grid=12, n_ang=24)
    assert e_tri < e_cart


def test_gauss_quadrature_exact_for_degree5_poly():
    from fem_solvers import degree5_exact_integral, degree5_poly, gauss_rule

    pts, wts = gauss_rule(3)
    approx = sum(float(w) * degree5_poly(float(xi)) for xi, w in zip(pts, wts))
    assert abs(approx - degree5_exact_integral()) < 1e-12


def test_element_stiffness_rigid_nullspace_and_1d_bcs_equilibrium():
    from fem_solvers import p1_element_ke, p2_element_ke, solve_1d_bar_bcs

    assert np.allclose(p1_element_ke(2.5, 0.25) @ np.ones(2), 0.0)
    assert np.allclose(p2_element_ke(2.5, 0.25) @ np.ones(3), 0.0)
    sol = solve_1d_bar_bcs(n_elem=4, k_val=1.0, f_const=2.0, g0=0.35, q_bar=0.80)
    assert abs(sol["u"][0] - 0.35) < 1e-12
    assert np.allclose(sol["K_tilde"], sol["K_tilde"].T)
    # Global force balance: reaction R0 + sum(f_body) + q_bar = 0 -> R0 = -(2.0*1.0 + 0.80) = -2.80!
    assert abs(sol["R0"] - (-2.80)) < 1e-10


def test_q8_curved_map_positive_and_quarter_point_folding():
    from fem_solvers import curved_arc_q8_nodes, q8_shape_and_jac

    good = curved_arc_q8_nodes(mid_shift=0.0)
    fold = curved_arc_q8_nodes(mid_shift=0.39)
    dets_good = [q8_shape_and_jac(r, s, good)[1] for r in np.linspace(-1, 1, 7) for s in np.linspace(-1, 1, 7)]
    dets_fold = [q8_shape_and_jac(r, s, fold)[1] for r in np.linspace(-1, 1, 7) for s in np.linspace(-1, 1, 7)]
    assert min(dets_good) > 0.0
    assert min(dets_fold) <= 0.0


def test_2d_heat_lshape_and_elastic_beam_and_cea_and_hp():
    from fem_solvers import (
        compute_hp_convergence,
        solve_2d_elastic_beam,
        solve_2d_heat_lshape,
        solve_cea_variable_k,
    )

    nodes, tris, T = solve_2d_heat_lshape(m=6)
    assert len(tris) > 20 and float(np.max(T)) > 0.5 and float(np.min(T)) >= -1e-12
    bnodes, btris, U, vm = solve_2d_elastic_beam(nx=6, ny=3)
    # Tip deflects downward (negative u_y) and von Mises stress is positive
    tip_uy = U[2 * (6) + 1]
    assert tip_uy < -0.01 and float(np.max(vm)) > 1.0
    cea = solve_cea_variable_k(n_elem=4, beta=6.0, perturb=0.18)
    assert cea["err_fem"] < cea["err_interp"] < cea["err_pert"]
    hp = compute_hp_convergence()
    # Check asymptotic convergence rates: P1 H1 ~ 1, P1 L2 ~ 2, P2 H1 ~ 2, singular ~ 2/3
    r_p1_h1 = math.log(hp["p1_h1"][0] / hp["p1_h1"][-1]) / math.log(hp["hs"][0] / hp["hs"][-1])
    r_p1_l2 = math.log(hp["p1_l2"][0] / hp["p1_l2"][-1]) / math.log(hp["hs"][0] / hp["hs"][-1])
    r_p2_h1 = math.log(hp["p2_h1"][0] / hp["p2_h1"][-1]) / math.log(hp["hs"][0] / hp["hs"][-1])
    r_sing = math.log(hp["sing_h1"][0] / hp["sing_h1"][-1]) / math.log(hp["hs"][0] / hp["hs"][-1])
    assert 0.90 < r_p1_h1 < 1.15
    assert 1.85 < r_p1_l2 < 2.15
    assert 1.85 < r_p2_h1 < 2.15
    assert 0.55 < r_sing < 0.80
