import math
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FDM_DIR = ROOT / "projects" / "finite_difference_method" / "scenes"
if str(FDM_DIR) not in sys.path:
    sys.path.insert(0, str(FDM_DIR))

from fdm_scenes import (
    _ftcs_unclipped_states,
    _relax_2d_poisson_states,
    _rod_bvp_4node_solution,
    _rod_deriv,
    _rod_heating_states,
    _rod_source,
    _rod_temp,
)


def test_rod_positive_source_zero_ends_and_steady_convergence():
    assert abs(_rod_temp(0.0)) < 1e-12
    assert abs(_rod_temp(1.0)) < 1e-12
    xs_in = np.linspace(0.02, 0.98, 97)
    assert all(_rod_source(float(xi)) > 0.0 for xi in xs_in)
    x, snaps = _rod_heating_states(n_nodes=17, n_steps=400, alpha=1.0)
    target = np.array([_rod_temp(float(xi)) for xi in x])
    assert float(np.max(np.abs(snaps[-1] - target))) < 0.015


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
