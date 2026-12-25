import ast
import math
import re
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DAE_SCENES = ROOT / "projects" / "differential_algebraic_equations" / "scenes"
if str(DAE_SCENES) not in sys.path:
    sys.path.insert(0, str(DAE_SCENES))


def test_dae_manifest_lints_cleanly_and_has_natural_duo_cadence():
    from scivid.manifest import BeatLinter, ManifestLoader

    manifest = ManifestLoader(ROOT / "projects" / "differential_algebraic_equations" / "video.yaml").load()
    assert manifest.mode == "duo_conversation"
    assert manifest.voice_mode == "duo_conversation"
    assert manifest.theme == "slate_3b1b"
    assert len(manifest.scenes) == 15
    assert manifest.links.web == "https://hanfengzhai.com/file/teaching/tools/differential-algebraic-equations/#1"
    assert manifest.links.github == "https://github.com/hanfengzhai/scientific-videos"

    issues = BeatLinter().lint(manifest)
    assert BeatLinter().passed(issues), BeatLinter().report_lines(issues)

    total_beats = sum(len(s.beats) for s in manifest.scenes)
    assert 165 <= total_beats <= 178, f"Expected 165..178 beats, got {total_beats}"

    host_n = 0
    co_n = 0
    holds = 0
    prev_global = None
    cur_run = 0
    max_run = 0

    for sc in manifest.scenes:
        assert 10 <= len(sc.beats) <= 12, f"{sc.id} has {len(sc.beats)} beats"
        on_words = [w for w in sc.on_screen.strip().split() if w]
        assert len(on_words) <= 8, f"{sc.id} on_screen exceeds 8 words: {sc.on_screen}"
        prev_in = None
        for idx, txt in enumerate(sc.beats):
            spk = sc.beat_speaker(idx)
            if spk == "host":
                host_n += 1
            elif spk == "co_author":
                co_n += 1
            if prev_in == spk:
                holds += 1
            if idx == 0 and prev_global is not None:
                assert spk != prev_global, f"Same-speaker cross-scene cut at {sc.id}[0] ({spk})"
            cur_run = (cur_run + 1) if prev_global == spk else 1
            max_run = max(max_run, cur_run)
            prev_in = spk
            prev_global = spk

            words = [w for w in txt.strip().split() if w]
            assert 15 <= len(words) <= 26, f"{sc.id}[{idx}] has {len(words)} words: {txt}"
            assert "!" not in txt, f"{sc.id}[{idx}] contains exclamation mark"
            assert ";" not in txt, f"{sc.id}[{idx}] contains semicolon"
            assert "—" not in txt and "--" not in txt, f"{sc.id}[{idx}] contains em dash"
            assert not re.search(r"\b(rather than|instead of)\b", txt, re.I), f"{sc.id}[{idx}] contrast foil"
            assert not re.search(r",\s*not\s+", txt, re.I), f"{sc.id}[{idx}] X, not Y contrast foil"
            assert not re.search(r"\bcleanly\b", txt, re.I), f"{sc.id}[{idx}] banned filler 'cleanly'"
            assert not re.search(r"\blive\s+[a-z]+\b", txt, re.I), f"{sc.id}[{idx}] contains 'live <noun>'"

    assert host_n > 0 and co_n > 0
    assert abs(host_n - co_n) <= 8, f"Speaker imbalance: host={host_n}, co_author={co_n}"
    assert 22 <= holds <= 27, f"Expected 22..27 within-scene holds, got {holds}"
    assert max_run <= 2, f"Expected max global consecutive run <= 2, got {max_run}"


def test_dae_scene_files_have_no_urls_arrow3d_or_bare_text():
    url_re = re.compile(r"(?:https?://|www\.|\b[A-Za-z0-9-]+\.(?:com|org|edu|io|net|gov|dev)\b)", re.I)
    for fname in (
        "dae_solvers.py",
        "dae_part1_structure.py",
        "dae_part2_index_drift.py",
        "dae_part3_solvers_guide.py",
    ):
        text = (DAE_SCENES / fname).read_text(encoding="utf-8")
        assert not url_re.search(text), f"URL leak in {fname}"
        assert "Arrow3D" not in text, f"Slow Arrow3D found in {fname}"
        assert not re.search(r"\bText\s*\(", text), f"Bare Text() found in {fname}"


def test_spherical_pendulum_exact_drift_and_radau_iia():
    from dae_solvers import SphericalPendulumSolver

    solver = SphericalPendulumSolver(length=1.0, mass=1.0, gravity=9.81)
    ex = solver.integrate_exact(theta0=1.05, phi0=0.0, dtheta0=0.0, dphi0=2.0, t_end=3.0, dt=0.01)
    assert float(np.max(ex["g_err"])) < 1e-13
    assert float(np.max(ex["gd_err"])) < 1e-13

    q0, v0 = ex["q"][0], ex["v"][0]
    fall = solver.integrate_free_fall(q0, v0, t_end=0.40, dt=0.01)
    assert float(fall["g_err"][-1]) > 0.5

    drift = solver.integrate_explicit_drift(q0, v0, t_end=3.0, dt=0.045, method="euler")
    rad = solver.integrate_radau_iia_ggl(q0, v0, t_end=3.0, dt=0.045)
    assert float(np.max(drift["g_err"])) > 0.15
    assert float(np.max(rad["g_err"])) < 1e-11
    assert float(np.max(rad["gd_err"])) < 1e-11
    assert float(np.max(np.abs(rad["mu"]))) < 0.05


def test_singular_perturbation_and_semi_explicit_fold():
    from dae_solvers import semi_explicit_manifold, simulate_singular_perturbation, solve_semi_explicit_z

    s_big = simulate_singular_perturbation(eps=0.5, x0=1.2, z0=-0.35, t_end=3.0, dt=0.01)
    s_sml = simulate_singular_perturbation(eps=0.01, x0=1.2, z0=-0.35, t_end=3.0, dt=0.01)
    s_dae = simulate_singular_perturbation(eps=0.0, x0=1.2, z0=-0.35, t_end=3.0, dt=0.01)

    assert s_dae["det_M"] == 0.0
    assert float(np.max(s_dae["g_res"])) < 1e-12
    # After initial boundary layer (t > 0.8), smaller eps tracks the manifold far closer
    idx_tail = int(len(s_sml["t"]) * 0.35)
    assert float(np.max(s_sml["g_res"][idx_tail:])) < float(np.max(s_big["g_res"][idx_tail:]))

    mono = semi_explicit_manifold("monotone")
    fold = semi_explicit_manifold("fold")
    assert float(np.min(mono["gz"])) > 0.45
    assert len(fold["folds"]) == 2
    z_val, gz_val, res = solve_semi_explicit_z(0.65, mode="monotone")
    assert res < 1e-12 and gz_val > 0.45 and abs(z_val) < 1.5


def test_kirchhoff_circuit_and_planar_pendulum_invariants():
    from dae_solvers import simulate_circuit_dae, simulate_planar_pendulum_exact

    rc = simulate_circuit_dae(topology="RC", wave="square", t_end=4.4, dt=0.01)
    rlc = simulate_circuit_dae(topology="RLC", wave="square", t_end=4.4, dt=0.01)
    assert rc["max_kcl"] < 1e-12
    assert rlc["max_kcl"] < 1e-12
    assert rc["gz_val"] > 0.0
    # At square wave jump t = 2.2 s, algebraic node v1 jumps far more sharply than differential vC
    jump_idx = int(round(2.2 / 0.01))
    dv1 = float(np.max(np.abs(np.diff(rc["v1"][jump_idx - 2:jump_idx + 4]))))
    dvc = float(np.max(np.abs(np.diff(rc["v_c"][jump_idx - 2:jump_idx + 4]))))
    assert dv1 > 10.0 * dvc
    # Final sample point must stay on a flat plateau with zero right-border vertical drop artifact
    for end_t in (4.4, 6.0, 6.6):
        sim_end = simulate_circuit_dae(topology="RC", wave="square", t_end=end_t, dt=0.02)
        assert sim_end["v_in"][-1] == sim_end["v_in"][-2]
        assert abs(float(sim_end["v1"][-1]) - float(sim_end["v1"][-2])) < 0.05

    pend = simulate_planar_pendulum_exact(theta0_deg=118.0, t_end=4.0, dt=0.01)
    assert float(np.max(pend["g_res"])) < 1e-13
    assert float(np.max(pend["gd_res"])) < 1e-13
    assert float(np.max(pend["gdd_res"])) < 1e-12
    # High release angle > 90 deg must exhibit negative lambda (compression) near turnaround and positive at bottom
    assert float(np.min(pend["lam"])) < -1.0
    assert float(np.max(pend["lam"])) > 8.0


def test_index_noise_growth_and_consistent_ic_projection():
    from dae_solvers import index_noise_amplification, project_consistent_ic

    amp = 0.02
    omega = 12.0
    noise = index_noise_amplification(amp=amp, omega=omega, t_end=3.0, n_pts=400)
    e1 = float(np.max(np.abs(noise["z1"] - noise["base1"])))
    e2 = float(np.max(np.abs(noise["z2"] - noise["base2"])))
    e3 = float(np.max(np.abs(noise["z3"] - noise["base3"])))
    assert abs(e1 - amp) < 1e-3
    assert abs(e2 - amp * omega) < 1e-2
    assert abs(e3 - amp * omega * omega) < 0.05

    proj = project_consistent_ic(x0=0.92, y0=-0.96, u0=1.45, v0=-0.38, L=1.0)
    assert proj["raw_g"] > 0.5 and proj["raw_gd"] > 0.5
    assert proj["proj_g"] < 1e-14 and proj["proj_gd"] < 1e-14


def test_dae_scenes_match_manifest_classes_and_beats():
    from scivid.manifest import ManifestLoader

    manifest = ManifestLoader(ROOT / "projects" / "differential_algebraic_equations" / "video.yaml").load()
    proj_dir = ROOT / "projects" / "differential_algebraic_equations"
    for sc in manifest.scenes:
        rel_py, cls_name = sc.manim_scene.split(":")
        src = (proj_dir / rel_py).read_text(encoding="utf-8")
        tree = ast.parse(src)
        cls_nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name]
        assert len(cls_nodes) == 1, f"Missing class {cls_name} in {rel_py}"
        beat_idxs = set()
        has_fade = False
        for node in ast.walk(cls_nodes[0]):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "play_for_beat":
                    if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, int):
                        beat_idxs.add(node.args[0].value)
                    for kw in node.keywords:
                        if kw.arg == "total_beats":
                            assert kw.value.value == len(sc.beats), f"{sc.id}: total_beats mismatch"
                elif node.func.attr == "fade_out_at_end":
                    has_fade = True
        assert beat_idxs == set(range(len(sc.beats) - 1)), f"{sc.id}: beat indices {sorted(beat_idxs)}"
        assert has_fade, f"{sc.id}: missing fade_out_at_end"


def test_constraint_drift_baumgarte_and_ggl():
    from dae_solvers import integrate_planar_pendulum_baumgarte, integrate_planar_pendulum_ggl

    drift = integrate_planar_pendulum_baumgarte(alpha=0.0, beta=0.0, dr0=0.0, t_end=12.0, dt=0.055, method="heun")
    assert float(drift["g_err"][-1]) > 0.10
    assert float(drift["g_err"][-1]) > 4.0 * float(drift["g_err"][len(drift["g_err"]) // 3])

    raw_off = integrate_planar_pendulum_baumgarte(alpha=0.0, beta=0.0, dr0=0.20, t_end=6.0, dt=0.025, method="rk4")
    bg_crit = integrate_planar_pendulum_baumgarte(alpha=5.0, beta=5.0, dr0=0.20, t_end=6.0, dt=0.025, method="rk4")
    assert float(raw_off["g_err"][-1]) > 0.30
    assert float(bg_crit["g_err"][-1]) < 1e-5

    ggl = integrate_planar_pendulum_ggl(theta0_deg=95.0, t_end=6.0, dt=0.045)
    assert float(np.max(ggl["g_err"])) < 1e-12
    assert float(np.max(ggl["gd_err"])) < 1e-12
    assert float(np.max(np.abs(ggl["mu"]))) < 0.05


def test_bdf_order_and_radau_vs_midpoint_and_rk4():
    from dae_solvers import solve_bdf_index1_dae, solve_stiff_dae_radau_comparison

    ref = solve_bdf_index1_dae(order=2, h=0.001, t_end=4.0, tol=1e-13)
    b1_c = solve_bdf_index1_dae(order=1, h=0.08, t_end=4.0, tol=1e-12)
    b1_f = solve_bdf_index1_dae(order=1, h=0.04, t_end=4.0, tol=1e-12)
    b2_c = solve_bdf_index1_dae(order=2, h=0.08, t_end=4.0, tol=1e-12)
    b2_f = solve_bdf_index1_dae(order=2, h=0.04, t_end=4.0, tol=1e-12)

    e1_end_c = abs(float(b1_c["x"][-1]) - float(ref["x"][-1]))
    e1_end_f = abs(float(b1_f["x"][-1]) - float(ref["x"][-1]))
    e2_end_c = abs(float(b2_c["x"][-1]) - float(ref["x"][-1]))
    e2_end_f = abs(float(b2_f["x"][-1]) - float(ref["x"][-1]))
    e1_max_f = float(np.max(np.abs(b1_f["x"] - np.interp(b1_f["t"], ref["t"], ref["x"]))))
    e2_max_f = float(np.max(np.abs(b2_f["x"] - np.interp(b2_f["t"], ref["t"], ref["x"]))))

    assert 1.75 < (e1_end_c / e1_end_f) < 2.25
    assert 3.70 < (e2_end_c / e2_end_f) < 4.40
    assert e2_max_f < 0.30 * e1_max_f
    assert float(np.max(b2_c["g_res"])) < 1e-11

    # Stiff nonlinear DAE: kappa * h = 24 * 0.16 = 3.84 > 2.785 -> RK4 diverges, Midpoint bounces off g=0, Radau locks!
    comp = solve_stiff_dae_radau_comparison(h=0.16, kappa=24.0, t_end=4.0)
    assert comp["rk4"]["diverged"]
    assert float(np.max(comp["midpoint"]["g_res"])) > 1e-3
    assert float(np.max(comp["radau"]["g_res"])) < 1e-12
