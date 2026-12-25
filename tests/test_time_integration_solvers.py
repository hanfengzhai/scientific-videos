import math
import re
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TI_SCENES = ROOT / "projects" / "time_integration" / "scenes"
if str(TI_SCENES) not in sys.path:
    sys.path.insert(0, str(TI_SCENES))


def test_time_integration_manifest_lints_cleanly_and_has_natural_duo_cadence():
    from scivid.manifest import BeatLinter, ManifestLoader

    manifest = ManifestLoader(ROOT / "projects" / "time_integration" / "video.yaml").load()
    assert manifest.mode == "duo_conversation"
    assert manifest.voice_mode == "duo_conversation"
    assert manifest.theme == "slate_3b1b"
    assert len(manifest.scenes) == 15

    issues = BeatLinter().lint(manifest)
    assert BeatLinter().passed(issues), BeatLinter().report_lines(issues)

    total_beats = sum(len(s.beats) for s in manifest.scenes)
    assert 165 <= total_beats <= 180, f"Expected 165..180 beats, got {total_beats}"

    host_n = 0
    co_n = 0
    holds = 0
    for sc in manifest.scenes:
        assert 10 <= len(sc.beats) <= 13, f"{sc.id} has {len(sc.beats)} beats"
        on_words = [w for w in sc.on_screen.strip().split() if w]
        assert len(on_words) <= 8, f"{sc.id} on_screen exceeds 8 words: {sc.on_screen}"
        prev_spk = None
        for idx, txt in enumerate(sc.beats):
            spk = sc.beat_speaker(idx)
            if spk == "host":
                host_n += 1
            elif spk == "co_author":
                co_n += 1
            if prev_spk == spk:
                holds += 1
            prev_spk = spk
            words = [w for w in txt.strip().split() if w]
            assert 15 <= len(words) <= 36, f"{sc.id}[{idx}] has {len(words)} words: {txt}"
            assert "!" not in txt, f"{sc.id}[{idx}] contains exclamation mark"
            assert ";" not in txt, f"{sc.id}[{idx}] contains semicolon"
            assert "—" not in txt and "--" not in txt, f"{sc.id}[{idx}] contains em dash"
            assert not re.search(r"\b(rather than|instead of)\b", txt, re.I), f"{sc.id}[{idx}] contrast foil"
            assert not re.search(r"\blive\s+[a-z]+\b", txt, re.I), f"{sc.id}[{idx}] contains 'live <noun>'"

    assert host_n > 0 and co_n > 0
    assert abs(host_n - co_n) <= 16, f"Speaker imbalance: host={host_n}, co_author={co_n}"
    assert 22 <= holds <= 28, f"Expected 22..28 within-scene holds, got {holds}"


def test_dahlquist_stability_functions_and_a_vs_l_stability():
    from ti_solvers import stability_function

    assert abs(stability_function("fe", complex(-1.0, 0.0))) < 1e-12
    assert abs(stability_function("fe", complex(-2.5, 0.0))) > 1.0
    assert abs(stability_function("be", complex(-1e4, 0.0))) < 1e-3
    assert abs(abs(stability_function("cn", complex(-1e4, 0.0))) - 1.0) < 1e-3
    assert abs(stability_function("radau2", complex(-1e4, 0.0))) < 1e-3
    assert abs(abs(stability_function("gauss2", complex(-1e5, 0.0))) - 1.0) < 1e-3
    assert abs(stability_function("sdirk2", complex(-1e4, 0.0))) < 1e-3
    assert abs(stability_function("rk4", complex(0.0, 2.80))) <= 1.0


def test_local_vs_global_order_and_rk4_convergence():
    from ti_solvers import local_vs_global_convergence

    conv = local_vs_global_convergence(dts=(0.2, 0.1, 0.05, 0.025))
    dts = conv["dts"]
    log_dt = math.log(dts[0] / dts[-1])
    # Local 1-step errors: O(dt^2), O(dt^3), O(dt^5)
    p_fe_loc = math.log(conv["fe_local"][0] / conv["fe_local"][-1]) / log_dt
    p_rk2_loc = math.log(conv["rk2_local"][0] / conv["rk2_local"][-1]) / log_dt
    p_rk4_loc = math.log(conv["rk4_local"][0] / conv["rk4_local"][-1]) / log_dt
    # Global T=2 errors: O(dt^1), O(dt^2), O(dt^4)
    p_fe_glb = math.log(conv["fe_global"][0] / conv["fe_global"][-1]) / log_dt
    p_rk2_glb = math.log(conv["rk2_global"][0] / conv["rk2_global"][-1]) / log_dt
    p_rk4_glb = math.log(conv["rk4_global"][0] / conv["rk4_global"][-1]) / log_dt
    assert 1.85 < p_fe_loc < 2.15
    assert 2.85 < p_rk2_loc < 3.15
    assert 4.75 < p_rk4_loc < 5.25
    assert 0.88 < p_fe_glb < 1.15
    assert 1.85 < p_rk2_glb < 2.15
    assert 3.80 < p_rk4_glb < 4.20


def test_adaptive_rk23_tracks_sharp_spikes_and_varies_step_size():
    from ti_solvers import adaptive_rk23, sharp_spike_ode

    prob = sharp_spike_ode()
    sol = adaptive_rk23(prob["f"], prob["y0"], 0.0, 5.0, dt0=0.20, rtol=1e-3, atol=1e-5)
    errs = [abs(float(y) - prob["exact"](float(t))) for t, y in zip(sol["t"], sol["y"])]
    assert max(errs) < 5e-3
    assert float(np.max(sol["dts"])) > 3.0 * float(np.min(sol["dts"]))


def test_stiff_two_scale_and_bdf_radau_sdirk_zero_stability():
    from ti_solvers import (
        backward_euler,
        bdf2,
        bdf_zero_stability_roots,
        crank_nicolson,
        curtiss_hirschfelder_system,
        forward_euler,
        gauss_2,
        radau_1,
        radau_2,
        sdirk_2,
        stiff_two_scale_system,
    )

    sys_stiff = stiff_two_scale_system(lam_fast=50.0, lam_slow=1.0)
    fe_blow = forward_euler(sys_stiff["f"], sys_stiff["y0"], 0.0, 2.0, 0.05)
    be_ok = backward_euler(sys_stiff["f"], sys_stiff["y0"], 0.0, 2.0, 0.20, jac=sys_stiff["jac"])
    assert fe_blow["diverged"] or float(np.max(np.abs(fe_blow["y"]))) > 10.0
    assert not be_ok["diverged"]
    assert np.linalg.norm(be_ok["y"][-1] - sys_stiff["exact"](2.0)) < 0.08

    # Curtiss-Hirschfelder stiff jump: CN rings while L-stable BE/BDF2/Radau2/SDIRK2 damp cleanly
    ch = curtiss_hirschfelder_system(lam=40.0)
    cn_res = crank_nicolson(ch["f"], ch["y0"], 0.0, 2.4, 0.24, jac=ch["jac"])
    be_res = backward_euler(ch["f"], ch["y0"], 0.0, 2.4, 0.24, jac=ch["jac"])
    r1_res = radau_1(ch["f"], ch["y0"], 0.0, 2.4, 0.24, jac=ch["jac"])
    r2_res = radau_2(ch["f"], ch["y0"], 0.0, 2.4, 0.24, jac=ch["jac"])
    g2_res = gauss_2(ch["f"], ch["y0"], 0.0, 2.4, 0.24, jac=ch["jac"])
    sd_res = sdirk_2(ch["f"], ch["y0"], 0.0, 2.4, 0.24, jac=ch["jac"])
    b2_res = bdf2(ch["f"], ch["y0"], 0.0, 2.4, 0.24, jac=ch["jac"])
    assert np.allclose(be_res["y"], r1_res["y"], atol=1e-9)
    # CN residual after 1 step flips negative below cos(0.24)
    assert cn_res["y"][1] < ch["exact"](0.24) - 0.35
    assert abs(r2_res["y"][-1] - ch["exact"](2.4)) < 5e-3
    assert abs(sd_res["y"][-1] - ch["exact"](2.4)) < 2e-2
    assert abs(b2_res["y"][-1] - ch["exact"](2.4)) < 4e-2
    assert not g2_res["diverged"]

    # BDF1..6 are zero-stable; BDF7 violates Dahlquist root condition!
    for k in range(1, 7):
        _, _, ok = bdf_zero_stability_roots(k)
        assert ok, f"BDF{k} should be zero-stable"
    _, max_r7, ok7 = bdf_zero_stability_roots(7)
    assert not ok7 and max_r7 > 1.0


def test_hamiltonian_stormer_verlet_preserves_area_and_bounds_energy():
    from ti_solvers import HamiltonianIntegrator, stormer_verlet_harmonic, stormer_verlet_pendulum

    ham = HamiltonianIntegrator()
    fe_h = ham.integrate_harmonic("fe", q0=1.0, p0=0.0, omega=1.0, t_end=18.0, dt=0.20)
    be_h = ham.integrate_harmonic("be", q0=1.0, p0=0.0, omega=1.0, t_end=18.0, dt=0.20)
    vl_h = stormer_verlet_harmonic(q0=1.0, p0=0.0, omega=1.0, t_end=18.0, dt=0.20)
    assert fe_h["E"][-1] > 5.0 * fe_h["E"][0]
    assert be_h["E"][-1] < 0.25 * be_h["E"][0]
    assert float(np.max(np.abs(vl_h["dE"]))) < 0.02
    assert np.allclose(vl_h["area_ratio"], 1.0, atol=1e-12)

    vl_p = stormer_verlet_pendulum(q0=1.55, p0=0.0, t_end=24.0, dt=0.20)
    assert float(np.max(np.abs(vl_p["dH"]))) < 0.03
    assert np.allclose(vl_p["area_ratio"], 1.0, atol=1e-12)


def test_strang_splitting_imex_mol_von_neumann_and_parareal():
    from ti_solvers import (
        advection_1d_step,
        imex_advection_diffusion_1d,
        mol_heat_eigenvalues,
        mol_wave_eigenvalues,
        run_parareal,
        strang_splitting_error_check,
        von_neumann_factor,
        work_precision_pareto,
    )

    sp = strang_splitting_error_check(dts=(0.4, 0.2, 0.1, 0.05), t_end=1.6)
    log_dt = math.log(sp["dts"][0] / sp["dts"][-1])
    p_lie = math.log(sp["lie_errs"][0] / sp["lie_errs"][-1]) / log_dt
    p_str = math.log(sp["strang_errs"][0] / sp["strang_errs"][-1]) / log_dt
    assert sp["commutator_norm"] > 0.5
    assert 0.85 < p_lie < 1.15
    assert 1.85 < p_str < 2.15

    imex = imex_advection_diffusion_1d(n_grid=48, c=0.8, nu=0.015, t_end=0.36, dt=0.012)
    assert imex["r_diff"] > 0.40 and float(np.max(np.abs(imex["u_imex"]))) < 1.05

    h_re, h_im = mol_heat_eigenvalues(n_grid=16, dx=0.1, alpha=0.05)
    assert np.all(h_re <= 1e-12) and np.allclose(h_im, 0.0)
    w_re, w_im = mol_wave_eigenvalues(n_grid=16, dx=0.1, c=1.0, scheme="central")
    assert np.allclose(w_re, 0.0) and float(np.max(np.abs(w_im))) > 5.0

    xis = np.linspace(0.0, math.pi, 65)
    _, mag_ok, _ = von_neumann_factor("upwind", xis, cfl=0.65)
    _, mag_bad, _ = von_neumann_factor("upwind", xis, cfl=1.25)
    assert float(np.max(mag_ok)) <= 1.0 + 1e-12
    assert float(np.max(mag_bad)) > 1.2
    u0 = np.exp(-80.0 * ((np.linspace(0.0, 1.0, 64, endpoint=False) - 0.3) ** 2))
    u_up = advection_1d_step("upwind", u0, cfl=0.65, n_steps=20)
    assert float(np.max(u_up)) < float(np.max(u0))

    para = run_parareal(P=8, k_max=8, t_end=6.0)
    assert para["err_by_iter"][4] < 0.05 * para["err_by_iter"][0]
    assert para["err_by_iter"][-1] < 1e-10

    pareto = work_precision_pareto()
    assert set(pareto.keys()) == {"fe", "rk2", "rk4", "bdf2", "radau2"}
    assert pareto["rk4"][1][-1] < pareto["fe"][1][-1]
