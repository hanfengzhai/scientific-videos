import ast
import math
import re
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DDD_SCENES = ROOT / "projects" / "dislocation_dynamics" / "scenes"
if str(DDD_SCENES) not in sys.path:
    sys.path.insert(0, str(DDD_SCENES))


def test_ddd_manifest_lints_and_follows_duo_cadence():
    from scivid.manifest import BeatLinter, ManifestLoader

    manifest = ManifestLoader(ROOT / "projects" / "dislocation_dynamics" / "video.yaml").load()
    assert manifest.slug == "dislocation_dynamics"
    assert manifest.mode == "duo_conversation"
    assert manifest.voice_mode == "duo_conversation"
    assert manifest.theme == "slate_3b1b"
    assert len(manifest.scenes) == 15
    assert manifest.links.web == "https://hanfengzhai.com/file/teaching/tools/dislocation-dynamics/#1"
    assert manifest.links.github == "https://github.com/hanfengzhai/scientific-videos"

    issues = BeatLinter().lint(manifest)
    assert BeatLinter().passed(issues), BeatLinter().report_lines(issues)

    total_beats = sum(len(s.beats) for s in manifest.scenes)
    assert 168 <= total_beats <= 176, f"Expected 168..176 beats, got {total_beats}"
    total_dur = sum(float(s.duration_s) for s in manifest.scenes)
    assert 1180.0 <= total_dur <= 1340.0, f"Expected ~20-22 min total, got {total_dur:.1f}s"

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
            assert "\u2014" not in txt and "--" not in txt, f"{sc.id}[{idx}] contains em dash"
            assert not re.search(r"\b(rather than|instead of|in place of)\b", txt, re.I), f"{sc.id}[{idx}] contrast foil"
            assert not re.search(r",\s*not\s+", txt, re.I), f"{sc.id}[{idx}] X, not Y contrast foil"
            assert not re.search(r"\b(cleanly|yet|nested)\b", txt, re.I), f"{sc.id}[{idx}] banned filler"
            assert not re.search(r"\blive\s+[a-z]+\b", txt, re.I), f"{sc.id}[{idx}] contains 'live <noun>'"

    assert abs(host_n - co_n) <= 4, f"Speaker imbalance: host={host_n}, co_author={co_n}"
    assert 23 <= holds <= 27, f"Expected 23..27 within-scene holds, got {holds}"
    assert max_run <= 2, f"Expected max global consecutive run <= 2, got {max_run}"


def test_ddd_scenes_have_no_urls_arrow3d_bare_text_or_leaks():
    url_re = re.compile(r"(?:https?://|www\.|\b[A-Za-z0-9-]+\.(?:com|org|edu|io|net|gov|dev)\b)", re.I)
    leak_re = re.compile(
        r"(/home/[a-zA-Z0-9._-]+/|/Users/[a-zA-Z0-9._-]+/|[A-Za-z]:\\Users\\[a-zA-Z0-9._-]+"
        r"|\bm" + r"c[1-9]\b|\bsher" + r"lock\b|\bmar" + r"lowe\b)",
        re.I,
    )
    for fname in (
        "ddd_solvers.py",
        "ddd_part1_lines_stress.py",
        "ddd_part2_motion_reactions.py",
        "ddd_part3_networks_continuum.py",
    ):
        text = (DDD_SCENES / fname).read_text(encoding="utf-8")
        assert not url_re.search(text), f"URL leak in {fname}"
        assert not leak_re.search(text), f"Machine/user leak in {fname}"
        assert "Arrow3D" not in text, f"Slow Arrow3D found in {fname}"
        assert not re.search(r"\bText\s*\(", text), f"Bare Text() found in {fname}"


def test_ddd_scenes_match_manifest_classes_and_beats():
    from scivid.manifest import ManifestLoader

    manifest = ManifestLoader(ROOT / "projects" / "dislocation_dynamics" / "video.yaml").load()
    proj_dir = ROOT / "projects" / "dislocation_dynamics"
    n_3d = 0
    for sc in manifest.scenes:
        if sc.kind == "manim_3d":
            n_3d += 1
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
    assert n_3d >= 4, f"Expected at least 4 3D scenes, got {n_3d}"


def test_stage1_geometry_cai_core_peierls_shockley_and_pk():
    from ddd_solvers import (
        anisotropic_line_tension,
        burgers_circuit_3d,
        cai_radial_comparison,
        cai_stress_component,
        frenkel_vs_glide_barrier,
        gliding_loop_3d,
        peach_koehler_force,
        peierls_nabarro_profile,
        shockley_partial_separation,
    )

    bar = frenkel_vs_glide_barrier()
    assert bar["strength_ratio"] > 1000.0
    assert abs(float(np.max(bar["tau_frenkel"])) - 1.0) < 1e-3

    lp = gliding_loop_3d(radius=0.6)
    assert np.allclose(lp["pts"][0], lp["pts"][-1], atol=1e-12)

    ce = burgers_circuit_3d(character_deg=90.0, nu=0.34)
    cs = burgers_circuit_3d(character_deg=0.0, nu=0.34)
    assert abs(ce["burgers_norm"] - 1.0) < 1e-10
    assert abs(cs["burgers_norm"] - 1.0) < 1e-10
    assert ce["energy_ratio"] > 1.45 * cs["energy_ratio"]

    # Cai (2006) core: zero at r=0, finite smooth peak, exact far-field convergence to 1/r, screw pressure == 0
    rad = cai_radial_comparison(r_max=20.0, n_pts=400, a=1.0, nu=0.34)
    assert abs(float(rad["screw_ns"][0])) < 1e-12
    assert abs(float(rad["edge_ns"][0])) < 1e-12
    assert rad["screw_peak"] < 1.0 and rad["edge_peak"] < 1.0
    assert abs(float(rad["screw_ns"][-1]) - float(rad["screw_sing"][-1])) / float(rad["screw_sing"][-1]) < 5e-3
    p_screw = cai_stress_component(np.array([1.5, -2.0]), np.array([0.8, 1.1]), kind="screw", component="pressure", a=1.0)
    assert float(np.max(np.abs(p_screw))) == 0.0

    # Peierls: full core width w = d/(1-nu), half-width zeta = w/2 -> physical ~60 MPa for FCC Cu (d/b = 0.82)
    pn_cu = peierls_nabarro_profile(d_over_b=0.82, nu=0.34, mu_GPa=48.0)
    assert abs(pn_cu["w_over_b"] - (0.82 / (1.0 - 0.34))) < 1e-12
    assert abs(pn_cu["zeta_over_b"] - 0.5 * pn_cu["w_over_b"]) < 1e-12
    assert 40.0 < pn_cu["tau_p_MPa"] < 80.0, f"Unexpected FCC Cu tau_P={pn_cu['tau_p_MPa']:.2f} MPa"
    pn_bcc = peierls_nabarro_profile(d_over_b=0.45, nu=0.29, mu_GPa=48.0)
    assert pn_cu["tau_p_MPa"] < 0.05 * pn_bcc["tau_p_MPa"]

    # Shockley partials: lower SFE (Ag) gives wider stacking fault ribbon than higher SFE (Al)
    d_ag = shockley_partial_separation(gamma_sf_mJm2=20.0)
    d_al = shockley_partial_separation(gamma_sf_mJm2=160.0)
    assert d_ag["d_eq_nm"] > 7.5 * d_al["d_eq_nm"]
    assert abs(d_ag["energy_ratio"] - (2.0 / 3.0)) < 1e-12

    # Peach-Koehler force strictly orthogonal to line tangent xi
    S = np.array([[0.0, 2.0, 5.0], [2.0, 1.0, 0.0], [5.0, 0.0, -1.0]], dtype=float)
    pk = peach_koehler_force(S, np.array([1.0, 0.0, 0.0]), np.array([0.3, 0.7, -0.6]))
    assert pk["norm"] > 0.0 and abs(pk["dot_xi"]) < 1e-13

    # Anisotropic de Wit-Koehler tension: screw segments are stiffer than edge segments
    lt = anisotropic_line_tension(nu=0.34)
    assert lt["T_screw"] > 1.8 * lt["T_edge"]


def test_stage2_mobility_frank_read_orowan_cross_slip_and_climb():
    from ddd_solvers import (
        bcc_kink_pair_velocity,
        cross_slip_and_climb_rates,
        fcc_phonon_drag_velocity,
        frank_read_source_3d,
        orowan_dipole_junction_physics,
    )

    # FCC phonon drag stays subsonic (< c_s) and slows slightly with T
    f_lo = fcc_phonon_drag_velocity(np.array([50.0, 500.0]), T_K=150.0)
    f_hi = fcc_phonon_drag_velocity(np.array([50.0, 500.0]), T_K=500.0)
    assert np.all(f_lo["v_mps"] < f_lo["c_s"])
    assert float(f_lo["v_mps"][0]) > float(f_hi["v_mps"][0])

    # BCC kink pairs show orders-of-magnitude thermal sensitivity at moderate stress
    b_cold = bcc_kink_pair_velocity(np.array([120.0]), T_K=150.0)
    b_warm = bcc_kink_pair_velocity(np.array([120.0]), T_K=500.0)
    assert float(b_warm["v_mps"][0]) > 1e5 * float(b_cold["v_mps"][0])

    # 3D Frank-Read source: endpoints pinned on all bowing stages, smooth kidney wrap with zero jump, closed loop
    fr = frank_read_source_3d(L=1.22, plane_tilt_rad=0.0)
    half_L = 0.5 * fr["L"]
    for key in ("stage_straight", "stage_subcritical", "stage_semicircle", "stage_kidney", "reset_segment"):
        assert np.allclose(fr[key][0], fr["pin_left"], atol=1e-10)
        assert np.allclose(fr[key][-1], fr["pin_right"], atol=1e-10)
    assert np.allclose(fr["emitted_loop"][0], fr["emitted_loop"][-1], atol=1e-12)
    kid = fr["stage_kidney"]
    kid_steps = np.linalg.norm(np.diff(kid, axis=0), axis=1)
    assert float(np.max(kid_steps)) < 1.5 * float(np.median(kid_steps)), f"Kidney step jump: max={kid_steps.max()}, med={np.median(kid_steps)}"
    assert float(np.max(kid_steps)) < 0.25 * half_L
    assert float(np.max(np.abs(kid[:, 0]))) > 1.25 * half_L
    assert float(np.max(kid[:, 1])) > 1.25 * half_L
    assert float(np.min(kid[:, 1])) < -0.35 * half_L
    # Verify opposite arms pinch close near (0, -0.35 * half_L)
    left_arm = kid[1 : len(kid) // 2]
    right_arm = kid[len(kid) // 2 + 1 : -1]
    left_neg = left_arm[left_arm[:, 1] < -0.15 * half_L]
    right_neg = right_arm[right_arm[:, 1] < -0.15 * half_L]
    pinch_dist = float(np.min(np.linalg.norm(left_neg[:, None, :2] - right_neg[None, :, :2], axis=-1)))
    assert pinch_dist < 0.35 * half_L, f"Kidney arms did not pinch close behind pins: dist={pinch_dist}"

    # Orowan stress scales as 1/(L - D), dipole passing as 1/h, Frank criterion favors Lomer-Cottrell & collinear
    od = orowan_dipole_junction_physics()
    assert float(od["tau_orowan_MPa"][0]) > 8.0 * float(od["tau_orowan_MPa"][-1])
    assert float(od["tau_pass_MPa"][0]) > 10.0 * float(od["tau_pass_MPa"][-1])
    assert od["reactions"]["collinear"]["frank_favorable"]
    assert od["reactions"]["lomer_cottrell"]["frank_favorable"]
    assert not od["reactions"]["hirth"]["frank_favorable"]

    # Cross-slip increases with SFE and climb rises dramatically with temperature
    cc = cross_slip_and_climb_rates()
    assert float(cc["nu_cs_rel"][-1]) > 1e6 * float(cc["nu_cs_rel"][0])
    assert float(cc["v_climb_rel"][-1]) > 1e10 * float(cc["v_climb_rel"][0])


def test_stage3_and_stage4_nodal_fmm_stiff_dddfem_and_continuum():
    from ddd_solvers import (
        adaptive_remesh_polyline,
        fmm_and_fft_scaling,
        fmm_quadtree_mac_demo,
        free_surface_and_dddfem,
        kocks_mecking_evolution,
        link_length_distributions,
        nodal_force_and_kirchhoff,
        nye_gnd_ssd_cancellation,
        stiff_dipole_integration,
        taylor_and_orowan,
    )

    # Nodal Kirchhoff conservation sum b_e = 0 at triple junction
    nodes = np.array([[0.0, 0.0, 0.0], [-1.0, 1.0, 0.0], [-1.0, -1.0, 0.0], [1.2, 0.0, 0.0]])
    segs = [
        (0, 1, np.array([0.5, 0.0, -0.5])),
        (0, 2, np.array([0.0, 0.5, 0.5])),
        (0, 3, np.array([-0.5, -0.5, 0.0])),
    ]
    nk = nodal_force_and_kirchhoff(nodes, segs, np.eye(3))
    assert float(np.linalg.norm(nk["kirchhoff_residual"][0])) < 1e-14

    # Adaptive remeshing enforces l_min <= l_e <= l_max
    raw = np.array([[0.0, 0.0, 0.0], [2.2, 0.6, 0.0], [2.35, 0.58, 0.0], [4.5, 0.0, 0.0]])
    rem = adaptive_remesh_polyline(raw, l_min=0.40, l_max=1.10)
    assert rem["min_len"] >= 0.40 - 1e-12
    assert rem["max_len"] <= 1.10 + 1e-12

    # FMM quadtree MAC: 4x4 interior cell has 8 Moore near cells + 7 far cells; 8x8 compresses > 80%
    mac4 = fmm_quadtree_mac_demo(n_grid=4, target_cell=(1, 1), theta_mac=0.65)
    assert len(mac4["near_cells"]) == 8 and len(mac4["far_cells"]) == 7
    mac8 = fmm_quadtree_mac_demo(n_grid=8, target_cell=(3, 3), theta_mac=0.65)
    assert len(mac8["far_cells"]) > 5 * len(mac8["near_cells"])
    sc = fmm_and_fft_scaling()
    assert sc["speedup_at_max"] > 10.0

    # Stiff dipole integration: Implicit Trapezoidal beats Forward Euler strongly
    st = stiff_dipole_integration(dt=0.22, n_steps=34)
    assert st["trap_max_err"] < 0.15 * st["euler_max_err"]

    # Free surface attracts (K_mu = -1, f < 0); stiff coating repels (K_mu > 0, f > 0)
    fs = free_surface_and_dddfem(mu1_GPa=48.0, mu2_GPa=0.0)
    scoat = free_surface_and_dddfem(mu1_GPa=48.0, mu2_GPa=144.0)
    assert abs(fs["K_mu"] + 1.0) < 1e-12 and np.all(fs["f_screw_Npm"] < 0.0)
    assert scoat["K_mu"] > 0.45 and np.all(scoat["f_screw_Npm"] > 0.0)

    # Taylor sqrt(rho), Orowan linear in rho, Kocks-Mecking RK4 exact parity, link PDFs & Nye div = 0
    to = taylor_and_orowan(np.array([1e12, 4e12]))
    assert abs(float(to["tau_f_MPa"][1]) / float(to["tau_f_MPa"][0]) - 2.0) < 1e-12
    assert abs(float(to["gamma_dot_s"][1]) / float(to["gamma_dot_s"][0]) - 4.0) < 1e-12

    km = kocks_mecking_evolution()
    assert km["rk4_max_rel_err"] < 1e-6
    assert km["tau_MPa"][-1] > km["tau_MPa"][0] and km["tau_MPa"][-1] < km["tau_sat_MPa"]

    lk = link_length_distributions(l_max=20.0, n_pts=4000)
    assert abs(float(np.trapezoid(lk["p_in"], lk["l"])) - 1.0) < 1e-3
    assert abs(float(np.trapezoid(lk["p_act"], lk["l"])) - 1.0) < 1e-3

    ny = nye_gnd_ssd_cancellation()
    assert ny["max_div_alpha"] < 1e-13
    assert abs(float(ny["rho_gnd"][0]) - 1.0) < 1e-12
    assert abs(float(ny["rho_gnd"][-1]) - 0.0) < 1e-12
