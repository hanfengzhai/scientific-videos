import ast
import math
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FDM_PROJ = ROOT / "projects" / "finite_difference_method"
if str(FDM_PROJ) not in sys.path:
    sys.path.insert(0, str(FDM_PROJ))

from scenes.fdm_solvers import (
    _advection_race_states,
    _bvp_wall_solutions,
    _ftcs_unclipped_states,
    _implicit_be_states,
    _relax_2d_poisson_states,
    _rod_bvp_4node_solution,
    _rod_d2,
    _rod_deriv,
    _rod_heating_states,
    _rod_source,
    _rod_temp,
    _roundoff_curve_float64,
    _stencil_convergence_curves,
    _taylor_poly,
)
from scivid.manifest import ManifestLoader


def test_rod_positive_source_zero_ends_and_steady_convergence():
    assert abs(_rod_temp(0.0)) < 1e-12
    assert abs(_rod_temp(1.0)) < 1e-12
    xs_in = np.linspace(0.02, 0.98, 97)
    assert all(_rod_source(float(xi)) > 0.0 for xi in xs_in)
    x, snaps = _rod_heating_states(n_nodes=17, n_steps=400, alpha=1.0)
    target = np.array([_rod_temp(float(xi)) for xi in x])
    assert float(np.max(np.abs(snaps[-1] - target))) < 0.015


def test_taylor_poly_improves_monotonically_near_expansion_point():
    x0 = 0.25
    xt = 0.42
    exact = _rod_temp(xt)
    errs = [abs(_taylor_poly(xt, x0, order) - exact) for order in (0, 1, 2, 3)]
    assert errs[0] > errs[1] > errs[2] > errs[3]
    assert errs[3] < 0.02


def test_rod_finite_difference_convergence_orders_on_exact_grid_node():
    x0 = 0.25
    exact = _rod_deriv(x0)
    for h1, h2 in ((0.16, 0.08), (0.04, 0.02)):
        ef1 = abs((_rod_temp(x0 + h1) - _rod_temp(x0)) / h1 - exact)
        ef2 = abs((_rod_temp(x0 + h2) - _rod_temp(x0)) / h2 - exact)
        ec1 = abs((_rod_temp(x0 + h1) - _rod_temp(x0 - h1)) / (2.0 * h1) - exact)
        ec2 = abs((_rod_temp(x0 + h2) - _rod_temp(x0 - h2)) / (2.0 * h2) - exact)
        assert math.log2(ef1 / ef2) > 0.95
        assert math.log2(ec1 / ec2) > 1.95


def test_roundoff_v_curve_float64_has_sweet_spot_near_1e_minus_5():
    hs, err_fwd, err_cen = _roundoff_curve_float64(x0=0.35)
    opt_idx = int(np.argmin(err_cen))
    h_opt = float(hs[opt_idx])
    assert 1e-7 <= h_opt <= 1e-4
    assert float(err_cen[opt_idx]) < 1e-10
    # Error must climb sharply back up at tiny h = 1e-15 (V-shape!)
    assert float(err_cen[-1]) > 1e-3 * float(err_cen[0])
    assert float(err_cen[-1]) > 1e6 * float(err_cen[opt_idx])
    assert float(np.min(err_fwd)) > float(err_cen[opt_idx])


def test_thomas_tridiagonal_solve_exact_residual_and_pivots():
    xs, f, u, pivots = _rod_bvp_4node_solution(alpha=1.0)
    h = 1.0 / (len(xs) + 1)
    A = (1.0 / (h * h)) * np.array([
        [2.0, -1.0, 0.0, 0.0],
        [-1.0, 2.0, -1.0, 0.0],
        [0.0, -1.0, 2.0, -1.0],
        [0.0, 0.0, -1.0, 2.0],
    ])
    assert np.allclose(A @ u, f, atol=1e-12)
    assert np.allclose(pivots, [2.0, 1.5, 4.0 / 3.0, 1.25], atol=1e-12)
    assert np.all(u > 0.0)


def test_bvp_wall_solutions_match_exact_quadratic_analytical_formulas():
    # For -u'' = 4 on [0, 1], exact solution is u(x) = -2 x^2 + A x + B, so 2nd-order FD is machine-exact!
    g_d, g_n, beta, g_r = 0.65, 1.10, 2.0, -0.50
    xs, u_dir, u_neu, u_rob = _bvp_wall_solutions(n_intervals=24, g_d=g_d, g_n=g_n, beta=beta, g_r=g_r)
    # Dirichlet: u(0) = g_d, u(1) = 0 -> u(x) = -2x^2 + (2 - g_d)x + g_d
    exact_dir = -2.0 * xs * xs + (2.0 - g_d) * xs + g_d
    assert np.allclose(u_dir, exact_dir, atol=1e-12)
    # Neumann: u'(0) = g_n, u(1) = 0 -> u(x) = -2x^2 + g_n x + (2 - g_n)
    exact_neu = -2.0 * xs * xs + g_n * xs + (2.0 - g_n)
    assert np.allclose(u_neu, exact_neu, atol=1e-12)
    # Robin: beta u(0) - u'(0) = g_r, u(1) = 0 -> beta B - A = g_r and -2 + A + B = 0
    b_rob = (2.0 + g_r) / (beta + 1.0)
    a_rob = 2.0 - b_rob
    exact_rob = -2.0 * xs * xs + a_rob * xs + b_rob
    assert np.allclose(u_rob, exact_rob, atol=1e-12)


def test_fourth_order_stencil_drops_16x_per_halving():
    hs, err2, err4 = _stencil_convergence_curves(x0=0.35)
    for k in range(len(hs) - 1):
        assert err2[k] / err2[k + 1] > 3.8
        assert err4[k] / err4[k + 1] > 15.0
    assert float(err4[-1]) < 1e-3 * float(err2[-1])


def test_2d_poisson_jacobi_symmetric_and_converged_with_fixed_scale():
    xs, ys, source, raw, g_peak = _relax_2d_poisson_states(n=13, n_iters=220)
    h = 1.0 / (len(xs) - 1)
    for state in raw:
        assert np.allclose(state, state[::-1, :], atol=1e-12)
        assert np.allclose(state, state[:, ::-1], atol=1e-12)
        assert np.allclose(state, state.T, atol=1e-12)
    u = raw[-1]
    assert np.allclose(u[0, :], 0.0) and np.allclose(u[-1, :], 0.0)
    assert np.allclose(u[:, 0], 0.0) and np.allclose(u[:, -1], 0.0)
    lap = (u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:] - 4.0 * u[1:-1, 1:-1]) / (h * h)
    res = float(np.max(np.abs(-lap - source[1:-1, 1:-1])))
    assert res < 0.02
    assert g_peak == float(np.max(u))


def test_ftcs_is_fair_nonnegative_unclipped_and_alternates_sign():
    _, h_ok = _ftcs_unclipped_states(0.40, n_nodes=19, n_steps=12)
    _, h_bad = _ftcs_unclipped_states(0.60, n_nodes=19, n_steps=12)
    assert np.allclose(h_ok[0], h_bad[0], atol=1e-15)
    assert float(np.min(h_ok[0])) >= 0.0
    assert float(np.max(np.abs(h_ok[-1]))) < float(np.max(np.abs(h_ok[0])))
    nyq = (-1.0) ** np.arange(1, len(h_bad[0]) - 1)
    amps = [float(np.dot(u[1:-1], nyq)) for u in h_bad]
    assert abs(amps[-1]) > 20.0 * abs(amps[0])
    for k in range(len(amps) - 1):
        assert amps[k] * amps[k + 1] < 0.0


def test_implicit_backward_euler_is_calm_at_r_1_50():
    _, h_ex = _ftcs_unclipped_states(1.50, n_nodes=19, n_steps=6)
    _, h_be = _implicit_be_states(1.50, n_nodes=19, n_steps=12)
    assert np.allclose(h_ex[0], h_be[0], atol=1e-15)
    assert float(np.max(np.abs(h_ex[-1]))) > 5.0
    assert float(np.min(h_be[-1])) >= -1e-12
    assert float(np.max(h_be[-1])) < float(np.max(h_be[0]))


def test_advection_race_shows_upwind_dissipation_and_lw_dispersion():
    _, h_ex, h_up, h_lw = _advection_race_states(nu=0.60, n_nodes=81, n_steps=36)
    # Upwind stays nonnegative (ripple-free) but smears peak amplitude visibly
    assert float(np.min(h_up[-1])) >= -1e-12
    assert float(np.max(h_up[-1])) < 0.85 * float(np.max(h_ex[-1]))
    # Lax-Wendroff keeps peak much higher than Upwind, with slight negative dispersion undershoot
    assert float(np.max(h_lw[-1])) > float(np.max(h_up[-1])) + 0.12
    assert float(np.min(h_lw[-1])) < -0.01


def test_all_15_scenes_match_exact_beat_counts_and_use_zero_pango_text():
    manifest = ManifestLoader(FDM_PROJ / "video.yaml").load()
    assert len(manifest.scenes) == 15
    for scene in manifest.scenes:
        rel, cls_name = scene.manim_scene.split(":", 1)
        src_path = FDM_PROJ / rel
        assert src_path.is_file(), f"Missing scene file {src_path}"
        src = src_path.read_text(encoding="utf-8")
        assert "Text(" not in src or "MathTex(" in src
        tree = ast.parse(src)
        cls_node = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name), None)
        assert cls_node is not None, f"Missing class {cls_name} in {rel}"
        # Verify zero bare Manim Text(...) calls (only Tex/MathTex via Latin Modern!)
        for node in ast.walk(cls_node):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "Text", f"Forbidden Manim Text() in {cls_name}"
        # Verify play_for_beat covers indices up to len(scene.beats) - 1 (or final beat via play_to)
        beat_idxs = set()
        for node in ast.walk(cls_node):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in ("play_for_beat", "beat_window") and node.args:
                    arg0 = node.args[0]
                    if isinstance(arg0, ast.Constant) and isinstance(arg0.value, int):
                        beat_idxs.add(arg0.value)
        n_beats = len(scene.beats)
        assert max(beat_idxs) <= n_beats - 1, f"{scene.id} references out-of-range beat {max(beat_idxs)} >= {n_beats}"
        assert max(beat_idxs) >= n_beats - 2, f"{scene.id} only reaches beat {max(beat_idxs)} of {n_beats}"
