import math
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FVM_SCENES = ROOT / "projects" / "finite_volume_method" / "scenes"
if str(FVM_SCENES) not in sys.path:
    sys.path.insert(0, str(FVM_SCENES))


def test_fvm_manifest_lints_cleanly_and_is_duo():
    from scivid.manifest import BeatLinter, ManifestLoader

    manifest = ManifestLoader(ROOT / "projects" / "finite_volume_method" / "video.yaml").load()
    assert manifest.mode == "duo_conversation"
    assert manifest.voice_mode == "duo_conversation"
    assert manifest.theme == "slate_3b1b"
    assert len(manifest.scenes) == 15
    issues = BeatLinter().lint(manifest)
    assert BeatLinter().passed(issues), BeatLinter().report_lines(issues)
    speakers = [s.beat_speaker(i) for s in manifest.scenes for i in range(len(s.beats))]
    assert "host" in speakers and "co_author" in speakers
    assert 165 <= len(speakers) <= 180
    # Check within-scene 2-beat holds sit inside [22, 28] with zero 3-in-a-row runs
    holds = 0
    for sc in manifest.scenes:
        spks = [sc.beat_speaker(i) for i in range(len(sc.beats))]
        run = 1
        for k in range(1, len(spks)):
            if spks[k] == spks[k - 1]:
                run += 1
                assert run <= 2, f"3-beat hold in {sc.id}"
                holds += 1
            else:
                run = 1
    assert 22 <= holds <= 28, f"Expected 22-28 within-scene holds, got {holds}"


def test_telescoping_and_cell_averages_conserve_to_machine_zero():
    from fvm_solvers import check_telescoping_conservation, compute_cell_averages

    tel = check_telescoping_conservation([2.4, 1.8, 2.7, 1.5, 2.1, 1.2])
    assert tel["interior_sum"] == 0.0
    assert tel["conservation_err"] < 1e-14
    assert abs(tel["total_sum"] - (1.2 - 2.4)) < 1e-14

    avg6 = compute_cell_averages(n_cells=6)
    avg12 = compute_cell_averages(n_cells=12)
    assert avg6["area_diff"] < 1e-10
    assert avg12["area_diff"] < 1e-10
    assert avg12["l2_err"] < avg6["l2_err"]


def test_steady_diffusion_and_harmonic_vs_arithmetic_jump():
    from fvm_solvers import (
        harmonic_conductivity,
        solve_composite_diffusion,
        solve_steady_diffusion,
    )

    diff = solve_steady_diffusion(n_cells=12, k=1.0, source=4.0)
    assert diff["balance_err"] < 1e-12
    assert diff["max_err"] < 0.02

    assert abs(harmonic_conductivity(10.0, 1.0) - (20.0 / 11.0)) < 1e-12
    assert harmonic_conductivity(10.0, 0.0) == 0.0

    harm = solve_composite_diffusion(n_cells=6, k_left=10.0, k_right=1.0, avg_mode="harmonic")
    arith = solve_composite_diffusion(n_cells=6, k_left=10.0, k_right=1.0, avg_mode="arithmetic")
    assert harm["flux_rel_err"] < 1e-12
    assert float(np.max(np.abs(harm["u"] - harm["u_exact"]))) < 1e-12
    assert arith["flux_rel_err"] > 0.10


def test_convection_diffusion_peclet_threshold_and_upwind_monotonicity():
    from fvm_solvers import solve_conv_diff_fvm

    cen_safe = solve_conv_diff_fvm(n_cells=12, vel=18.0, k=1.0, scheme="central")
    assert cen_safe["pe_cell"] == 1.5
    assert cen_safe["a_e"] > 0.0
    assert cen_safe["min_val"] >= -1e-12

    cen_bad = solve_conv_diff_fvm(n_cells=12, vel=48.0, k=1.0, scheme="central")
    assert cen_bad["pe_cell"] == 4.0
    assert cen_bad["a_e"] < 0.0
    assert cen_bad["min_val"] < -0.02

    up_hi = solve_conv_diff_fvm(n_cells=12, vel=48.0, k=1.0, scheme="upwind")
    assert up_hi["a_e"] > 0.0
    assert up_hi["min_val"] >= -1e-12


def test_burgers_shock_conservation_rankine_hugoniot_and_godunov():
    from fvm_solvers import (
        burgers_godunov_flux,
        burgers_godunov_state,
        rankine_hugoniot_solution,
        solve_burgers_periodic,
        solve_burgers_step_compare,
    )

    cmp = solve_burgers_step_compare(n_cells=60, t_target=0.55, x0=0.20, u_left=1.0, u_right=0.2)
    assert abs(cmp["s_exact"] - 0.6) < 1e-12
    assert abs(cmp["mass_fvm"] - cmp["mass_exact"]) < 1e-12
    assert abs(cmp["pos_fvm"] - cmp["xs_exact"]) < 2.0 * cmp["dx"]
    # Non-conservative point update lags behind exact shock and loses mass
    assert cmp["pos_non"] < cmp["xs_exact"] - 0.05
    assert cmp["mass_non"] < cmp["mass_exact"] - 0.03

    per = solve_burgers_periodic(n_cells=110, t_target=0.55)
    assert abs(per["t_break"] - (1.0 / math.pi)) < 1e-12
    assert abs(per["mass_end"] - per["mass0"]) < 1e-12
    assert per["max_drop_slope"] > 15.0

    rh_sh = rankine_hugoniot_solution(np.linspace(-1.0, 1.0, 41), t=0.5, u_left=1.4, u_right=0.2)
    assert rh_sh["regime"] == "Shock" and abs(rh_sh["shock_speed"] - 0.8) < 1e-12
    rh_fan = rankine_hugoniot_solution(np.linspace(-1.0, 1.0, 41), t=0.5, u_left=-0.4, u_right=1.4)
    assert rh_fan["regime"] == "Rarefaction"

    u_s1, reg1 = burgers_godunov_state(1.2, -0.4)
    assert abs(u_s1 - 1.2) < 1e-12 and reg1 == "Right shock"
    assert abs(burgers_godunov_flux(1.2, -0.4) - 0.72) < 1e-12
    u_s2, reg2 = burgers_godunov_state(-0.9, 1.1)
    assert abs(u_s2) < 1e-12 and reg2 == "Sonic fan"
    assert abs(burgers_godunov_flux(-0.9, 1.1)) < 1e-12


def test_muscl_tvd_limiters_and_polygon_divergence_and_skewness():
    from fvm_solvers import (
        check_polygon_divergence,
        limiter_psi,
        skewed_hex_decomposition,
        solve_muscl_advection,
    )

    for name in ("minmod", "vanleer", "mc", "superbee"):
        assert limiter_psi(name, -0.5) == 0.0
        assert abs(limiter_psi(name, 1.0) - 1.0) < 1e-12

    god = solve_muscl_advection(n_cells=84, n_steps=60, cfl=0.5, scheme="godunov")
    unl = solve_muscl_advection(n_cells=84, n_steps=60, cfl=0.5, scheme="unlimited")
    vl = solve_muscl_advection(n_cells=84, n_steps=60, cfl=0.5, scheme="vanleer")
    mm = solve_muscl_advection(n_cells=84, n_steps=60, cfl=0.5, scheme="minmod")
    sb = solve_muscl_advection(n_cells=84, n_steps=60, cfl=0.5, scheme="superbee")

    assert unl["tv_end"] > unl["tv0"] + 0.10
    for res in (god, vl, mm, sb):
        assert res["tv_end"] <= res["tv0"] + 1e-12
        assert res["u_min"] >= -1e-12 and res["u_max"] <= 1.0 + 1e-12
    assert sb["l1_err"] < vl["l1_err"] < mm["l1_err"] < god["l1_err"]

    hex_verts = [(math.cos(i * math.pi / 3.0), math.sin(i * math.pi / 3.0)) for i in range(6)]
    div_chk = check_polygon_divergence(hex_verts, lambda x, y: (x + 0.35, y - 0.15), exact_div=2.0)
    assert div_chk["geom"]["closed_sum_norm"] < 1e-14
    assert div_chk["diff"] < 1e-13

    d0 = skewed_hex_decomposition(skew=0.0, face_idx=0)
    d1 = skewed_hex_decomposition(skew=0.48, face_idx=0)
    assert d0["theta_deg"] < 1e-9 and d0["tf_ratio"] < 1e-12
    assert d1["theta_deg"] > 15.0 and d1["closed_sum_norm"] < 1e-14
    assert np.allclose(d1["ef"] + d1["tf"], d1["sf"], atol=1e-13)
