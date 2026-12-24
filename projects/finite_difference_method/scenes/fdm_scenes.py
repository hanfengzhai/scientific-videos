"""Unified entry re-exporting all 15 FDM scenes and authoritative numerical solvers.

The scene implementations are modularized cleanly across:
- ``scenes/fdm_solvers.py`` (authoritative numerical PDE solvers & framed helpers)
- ``scenes/fdm_part1_stencils.py`` (s01 through s06: Problem, Taylor, Stencils, Roundoff)
- ``scenes/fdm_part2_bvps.py`` (s07 through s10: 1D Poisson Matrix, BCs, 2D 3D Plate, 4th Order)
- ``scenes/fdm_part3_time.py`` (s11 through s15: FTCS 3D, Von Neumann, Implicit 3D, Waves, Recap)
"""

import sys
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from fdm_solvers import (
    _advection_race_states,
    _bvp_wall_solutions,
    _cool_hex,
    _diverge_hex,
    _frame_axes,
    _ftcs_initial_condition,
    _ftcs_unclipped_states,
    _heat_hex,
    _implicit_be_states,
    _legend_entry,
    _make_bridge_chain,
    _make_bridge_rod_axes,
    _make_mini_2d_plate_tile,
    _make_mini_stability_tile,
    _relax_2d_poisson_states,
    _rod_bvp_4node_solution,
    _rod_d2,
    _rod_d3,
    _rod_deriv,
    _rod_heating_states,
    _rod_source,
    _rod_temp,
    _roundoff_curve_float64,
    _stencil_convergence_curves,
    _taylor_poly,
    _thomas_solve_tridiagonal,
)
from fdm_part1_stencils import (
    CentralDiffScene,
    OneSidedDiffScene,
    RodDiscretizationScene,
    RoundoffCurveScene,
    SecondDerivScene,
    TaylorSeriesScene,
)
from fdm_part2_bvps import (
    BoundaryConditionsScene,
    HigherOrderScene,
    Laplacian2dScene,
    Poisson1dMatrixScene,
)
from fdm_part3_time import (
    AdvectionWaveScene,
    ExplicitHeatScene,
    FullRecapCtaScene,
    ImplicitSteppingScene,
    VonNeumannScene,
)

__all__ = [
    "_advection_race_states",
    "_bvp_wall_solutions",
    "_cool_hex",
    "_diverge_hex",
    "_frame_axes",
    "_ftcs_initial_condition",
    "_ftcs_unclipped_states",
    "_heat_hex",
    "_implicit_be_states",
    "_legend_entry",
    "_make_bridge_chain",
    "_make_bridge_rod_axes",
    "_make_mini_2d_plate_tile",
    "_make_mini_stability_tile",
    "_relax_2d_poisson_states",
    "_rod_bvp_4node_solution",
    "_rod_d2",
    "_rod_d3",
    "_rod_deriv",
    "_rod_heating_states",
    "_rod_source",
    "_rod_temp",
    "_roundoff_curve_float64",
    "_stencil_convergence_curves",
    "_taylor_poly",
    "_thomas_solve_tridiagonal",
    "AdvectionWaveScene",
    "BoundaryConditionsScene",
    "CentralDiffScene",
    "ExplicitHeatScene",
    "FullRecapCtaScene",
    "HigherOrderScene",
    "ImplicitSteppingScene",
    "Laplacian2dScene",
    "OneSidedDiffScene",
    "Poisson1dMatrixScene",
    "RodDiscretizationScene",
    "RoundoffCurveScene",
    "SecondDerivScene",
    "TaylorSeriesScene",
    "VonNeumannScene",
]
