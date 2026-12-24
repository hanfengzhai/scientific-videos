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
    _rod_deriv,
    _rod_heating_states,
    _rod_temp,
)


def test_rod_finite_difference_convergence_orders():
    x0 = 0.28
    exact = _rod_deriv(x0)
    h1, h2 = 0.04, 0.02
    ef1 = abs((_rod_temp(x0 + h1) - _rod_temp(x0)) / h1 - exact)
    ef2 = abs((_rod_temp(x0 + h2) - _rod_temp(x0)) / h2 - exact)
    ec1 = abs((_rod_temp(x0 + h1) - _rod_temp(x0 - h1)) / (2.0 * h1) - exact)
    ec2 = abs((_rod_temp(x0 + h2) - _rod_temp(x0 - h2)) / (2.0 * h2) - exact)
    assert math.log2(ef1 / ef2) > 0.95
    assert math.log2(ec1 / ec2) > 1.95


def test_rod_unsteady_heat_converges_to_steady_profile():
    x, snaps = _rod_heating_states(n_nodes=17, n_steps=160)
    target = np.array([_rod_temp(float(xi)) for xi in x])
    err_init = float(np.max(np.abs(snaps[0] - target)))
    err_final = float(np.max(np.abs(snaps[-1] - target)))
    assert err_final < 0.08 * err_init


def test_2d_poisson_relaxation_converges_with_fixed_scale():
    xs, ys, source, raw, g_peak = _relax_2d_poisson_states(n=15, n_iters=140)
    h = 1.0 / (len(xs) - 1)
    u = raw[-1]
    assert np.allclose(u[0, :], 0.0) and np.allclose(u[-1, :], 0.0)
    assert np.allclose(u[:, 0], 0.0) and np.allclose(u[:, -1], 0.0)
    lap = (u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:] - 4.0 * u[1:-1, 1:-1]) / (h * h)
    res = float(np.max(np.abs(-lap - source[1:-1, 1:-1])))
    assert res < 0.05
    assert g_peak == float(np.max(u))


def test_ftcs_is_fair_unclipped_and_alternates_sign_above_half():
    _, h_ok = _ftcs_unclipped_states(0.40, n_nodes=19, n_steps=12)
    _, h_bad = _ftcs_unclipped_states(0.60, n_nodes=19, n_steps=12)
    # Identical initial condition for both stable and unstable runs.
    assert np.allclose(h_ok[0], h_bad[0], atol=1e-15)
    # Stable run smooths down cleanly.
    assert float(np.max(np.abs(h_ok[-1]))) < float(np.max(np.abs(h_ok[0])))
    # Unstable run grows without clipping and flips Nyquist mode sign on every single step.
    nyq = (-1.0) ** np.arange(1, len(h_bad[0]) - 1)
    amps = [float(np.dot(u[1:-1], nyq)) for u in h_bad]
    assert abs(amps[-1]) > 20.0 * abs(amps[0])
    for k in range(len(amps) - 1):
        assert amps[k] * amps[k + 1] < 0.0
