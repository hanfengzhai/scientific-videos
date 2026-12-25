import ast
import math
import re
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CP_SCENES = ROOT / "projects" / "crystal_plasticity" / "scenes"
if str(CP_SCENES) not in sys.path:
    sys.path.insert(0, str(CP_SCENES))


def test_cp_manifest_lints_cleanly_and_has_natural_duo_cadence():
    from scivid.manifest import BeatLinter, ManifestLoader

    manifest = ManifestLoader(ROOT / "projects" / "crystal_plasticity" / "video.yaml").load()
    assert manifest.slug == "crystal_plasticity"
    assert manifest.mode == "duo_conversation"
    assert manifest.voice_mode == "duo_conversation"
    assert manifest.theme == "slate_3b1b"
    assert len(manifest.scenes) == 15
    assert manifest.links.web == "https://hanfengzhai.com/file/teaching/tools/crystal-plasticity/#1"
    assert manifest.links.github == "https://github.com/hanfengzhai/scientific-videos"

    issues = BeatLinter().lint(manifest)
    assert BeatLinter().passed(issues), BeatLinter().report_lines(issues)

    total_beats = sum(len(s.beats) for s in manifest.scenes)
    assert 168 <= total_beats <= 176, f"Expected 168..176 beats, got {total_beats}"

    host_n = 0
    co_n = 0
    holds = 0
    prev_global = None
    cur_run = 0
    max_run = 0

    banned_re = re.compile(
        r"\b(rather than|instead of|in place of|cleanly|yet|nested)\b",
        re.IGNORECASE,
    )
    machine_re = re.compile(
        r"(/home/[a-zA-Z0-9._-]+/|/Users/[a-zA-Z0-9._-]+/|[A-Za-z]:\\Users\\[a-zA-Z0-9._-]+"
        r"|\bm" + r"c[1-9]\b|\bsher" + r"lock\b|\bmar" + r"lowe\b|\bm[1-4]\s+mac\b)",
        re.IGNORECASE,
    )

    assert not banned_re.search(manifest.summary), f"Banned word in summary: {manifest.summary}"
    assert not machine_re.search(manifest.summary), f"Machine/user leak in summary"

    for sc in manifest.scenes:
        assert 10 <= len(sc.beats) <= 12, f"{sc.id} has {len(sc.beats)} beats"
        on_words = [w for w in sc.on_screen.strip().split() if w]
        assert len(on_words) <= 8, f"{sc.id} on_screen exceeds 8 words: {sc.on_screen}"
        assert not banned_re.search(sc.on_screen), f"{sc.id} on_screen banned word: {sc.on_screen}"
        assert not banned_re.search(sc.title), f"{sc.id} title banned word: {sc.title}"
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
            assert not banned_re.search(txt), f"{sc.id}[{idx}] banned word: {txt}"
            assert not re.search(r",\s*not\s+", txt, re.I), f"{sc.id}[{idx}] X, not Y contrast foil: {txt}"
            assert not re.search(r"\blive\s+[a-z]+\b", txt, re.I), f"{sc.id}[{idx}] contains 'live <noun>': {txt}"
            assert not machine_re.search(txt), f"{sc.id}[{idx}] machine/user leak: {txt}"

    assert host_n > 0 and co_n > 0
    assert abs(host_n - co_n) <= 6, f"Speaker imbalance: host={host_n}, co_author={co_n}"
    assert 23 <= holds <= 27, f"Expected 23..27 within-scene holds, got {holds}"
    assert max_run <= 2, f"Expected max global consecutive run <= 2, got {max_run}"


def test_cp_scene_files_hygiene_and_ast_beat_alignment():
    from scivid.manifest import ManifestLoader

    url_re = re.compile(r"(?:https?://|www\.|\b[A-Za-z0-9-]+\.(?:com|org|edu|io|net|gov|dev)\b)", re.I)
    for fname in (
        "cp_solvers.py",
        "cp_part1_kinematics_flow.py",
        "cp_part2_hardening_mechanisms.py",
        "cp_part3_gradients_solvers.py",
    ):
        text = (CP_SCENES / fname).read_text(encoding="utf-8")
        assert not url_re.search(text), f"URL leak in {fname}"
        assert "Arrow3D(" not in text, f"Slow Arrow3D found in {fname}"
        assert not re.search(r"\bText\s*\(", text), f"Bare Text() found in {fname}"

    manifest = ManifestLoader(ROOT / "projects" / "crystal_plasticity" / "video.yaml").load()
    proj_dir = ROOT / "projects" / "crystal_plasticity"
    n_3d = 0
    for sc in manifest.scenes:
        rel_py, cls_name = sc.manim_scene.split(":")
        src = (proj_dir / rel_py).read_text(encoding="utf-8")
        tree = ast.parse(src)
        cls_nodes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name]
        assert len(cls_nodes) == 1, f"Missing class {cls_name} in {rel_py}"
        base_names = [b.id for b in cls_nodes[0].bases if isinstance(b, ast.Name)]
        if sc.kind == "manim_3d":
            assert "SciVid3DScene" in base_names, f"{cls_name} must inherit SciVid3DScene"
            n_3d += 1
        else:
            assert "SciVidScene" in base_names, f"{cls_name} must inherit SciVidScene"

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
    assert n_3d >= 4


def test_fcc_slip_systems_schmid_and_multiplicative_split():
    from cp_solvers import (
        fcc_slip_systems,
        multiplicative_split_3d,
        plastic_velocity_gradient_2d,
        schmid_angle_curve,
        schmid_factor_uniaxial,
    )

    systems = fcc_slip_systems()
    assert len(systems) == 12
    for sys_item in systems:
        assert abs(float(np.linalg.norm(sys_item["s"])) - 1.0) < 1e-14
        assert abs(float(np.linalg.norm(sys_item["m"])) - 1.0) < 1e-14
        assert abs(float(np.dot(sys_item["s"], sys_item["m"]))) < 1e-14
        assert abs(float(np.trace(sys_item["P"]))) < 1e-14
        assert r"\texttt" not in sys_item["tex_label"]
        if any(v < 0 for v in sys_item["plane"]) or any(v < 0 for v in sys_item["direction"]):
            assert r"\bar{" in sys_item["tex_label"]

    curve = schmid_angle_curve(n_pts=91)
    idx_peak = int(np.argmax(curve["m"]))
    assert abs(float(curve["phi_deg"][idx_peak]) - 45.0) < 1e-9
    assert abs(float(curve["m"][idx_peak]) - 0.5) < 1e-12

    soft = schmid_factor_uniaxial([1.0, 2.0, 3.0], systems)
    stiff = schmid_factor_uniaxial([1.0, 1.0, 1.0], systems)
    assert 0.45 < soft["max_m"] < 0.48
    assert abs(stiff["max_m"] - (2.0 / (3.0 * math.sqrt(6.0)))) < 1e-12
    assert soft["yield_ratio"] < stiff["yield_ratio"]
    tied_111 = [r for r in stiff["ranked"] if abs(r["m"] - stiff["max_m"]) < 1e-9]
    assert len(tied_111) == 6

    split = multiplicative_split_3d(gamma=0.45, stretch=1.12, spin_deg=18.0)
    assert abs(split["det_Fp"] - 1.0) < 1e-14
    assert np.allclose(split["F"], split["Fe"] @ split["Fp"], atol=1e-14)
    assert abs(split["det_F"] - split["det_Fe"] * split["det_Fp"]) < 1e-14

    lp_s = plastic_velocity_gradient_2d(phi_deg=30.0, gamma_dot=1.0, mode="single")
    lp_d = plastic_velocity_gradient_2d(phi_deg=30.0, gamma_dot=1.0, mode="double")
    assert abs(lp_s["trace_Lp"]) < 1e-14
    assert abs(lp_d["trace_Lp"]) < 1e-14
    assert np.allclose(lp_s["Lp"], lp_s["Dp"] + lp_s["Wp"], atol=1e-14)
    assert abs(lp_s["w12"]) > 0.45
    assert abs(lp_d["w12"]) < 1e-14


def test_viscoplastic_voce_pan_taylor_and_kocks_mecking():
    from cp_solvers import (
        integrate_kocks_mecking,
        integrate_phenomenological_hardening,
        taylor_passing_stress,
        viscoplastic_power_law,
        viscoplastic_yield_contour,
    )

    r_vals = np.array([-1.2, -1.0, 0.0, 1.0, 1.2])
    gd = viscoplastic_power_law(r_vals, m=0.05, gamma_dot_0=2.0)
    assert abs(float(gd[3]) - 2.0) < 1e-12
    assert abs(float(gd[1]) + 2.0) < 1e-12
    assert float(gd[2]) == 0.0
    assert float(gd[4]) > float(gd[3])

    c_wide = viscoplastic_yield_contour(m=0.20, n_pts=180)
    c_sharp = viscoplastic_yield_contour(m=0.02, n_pts=180)
    # Corner distance along 45 deg approaches sqrt(2) as m -> 0
    r_wide = float(np.max(np.hypot(c_wide["t1"], c_wide["t2"])))
    r_sharp = float(np.max(np.hypot(c_sharp["t1"], c_sharp["t2"])))
    assert r_sharp > r_wide and r_sharp <= math.sqrt(2.0) + 1e-9

    hard = integrate_phenomenological_hardening(h0=320.0, g0=60.0, g_inf=168.0, exp_a=2.0, latent_q=1.4)
    assert float(hard["sigma_voce"][-1]) < float(hard["sigma_linear"][-1])
    assert float(hard["sigma_pan"][-1]) < float(hard["sigma_linear"][-1])
    assert float(hard["sigma_voce"][-1]) <= hard["sigma_sat"] + 1e-9
    assert float(hard["voce_latent"][-1]) > float(hard["voce_self"][-1])
    # All three hardening laws share identical initial slope h_0 at eps = 0
    ds_lin = float(hard["sigma_linear"][1] - hard["sigma_linear"][0])
    ds_voc = float(hard["sigma_voce"][1] - hard["sigma_voce"][0])
    ds_pan = float(hard["sigma_pan"][1] - hard["sigma_pan"][0])
    assert abs(ds_voc / ds_lin - 1.0) < 0.02
    assert abs(ds_pan / ds_lin - 1.0) < 0.02

    tau_c1 = float(taylor_passing_stress(1.0e14))
    tau_c4 = float(taylor_passing_stress(4.0e14))
    assert abs(tau_c4 - 2.0 * tau_c1) < 1e-12

    km300 = integrate_kocks_mecking(temp_k=300.0, eps_max=0.35)
    km500 = integrate_kocks_mecking(temp_k=500.0, eps_max=0.35)
    assert float(km300["rho"][-1]) > float(km300["rho"][0])
    assert km500["sigma_sat"] < km300["sigma_sat"]
    assert float(km500["sigma"][-1]) < float(km300["sigma"][-1])


def test_bcc_non_schmid_twinning_and_cyclic_backstress():
    from cp_solvers import (
        bcc_non_schmid_yield,
        bcc_polarized_systems,
        integrate_cyclic_backstress,
        integrate_twinning_twip,
    )

    assert len(bcc_polarized_systems()) == 24
    sym = bcc_non_schmid_yield(a1=0.0, a2=0.0, t_ratio=0.35)
    asym = bcc_non_schmid_yield(a1=0.35, a2=0.18, t_ratio=0.35)
    assert np.allclose(sym["sigma_tension"], sym["sigma_compression"], atol=1e-10)
    assert abs(asym["tc_ratio_001"] - 1.0) > 0.08
    assert float(asym["tau_peierls"][0]) > float(asym["tau_peierls"][-1])

    twip = integrate_twinning_twip(eps_max=0.36)
    assert float(twip["f_tw"][-1]) > 0.15
    assert float(twip["sigma_twip"][-1]) > float(twip["sigma_slip"][-1])

    cyc = integrate_cyclic_backstress(c_mod=1500.0, d_rec=18.0, g_iso=85.0, gamma_amp=0.06)
    assert cyc["rev_yield_kin"] < cyc["rev_yield_iso"]
    assert cyc["rev_yield_kin"] < cyc["peak_forward_kin"]
    assert float(np.max(np.abs(cyc["chi"]))) <= cyc["chi_sat"] + 1e-9


def test_nye_msg_homogenization_rve_fft_and_implicit_exp():
    from cp_solvers import (
        bent_beam_nye_gnd,
        build_3d_polycrystal_rve,
        expm_3x3,
        fft_lippmann_schwinger_1d,
        implicit_exp_stress_update,
        msg_intrinsic_length,
        msg_size_effect_curve,
        polycrystal_homogenization,
    )

    flat = bent_beam_nye_gnd(kappa_bend=0.0)
    bent = bent_beam_nye_gnd(kappa_bend=0.55, burgers_m=2.56e-10)
    assert np.allclose(flat["map_pt"](0.3, -0.1, 0.2), np.array([0.3, -0.1, 0.2]), atol=1e-14)
    assert abs(bent["rho_g"] - 0.55 / 2.56e-10) / bent["rho_g"] < 1e-12
    # Concave-down arch: ends drop below center, stretched top arc > neutral > compressed bottom arc
    mp = bent["map_pt"]
    L, H = bent["length"], bent["thickness"]
    p_mid = mp(0.0, 0.0, 0.0)
    p_end = mp(0.5 * L, 0.0, 0.0)
    assert abs(float(p_mid[2])) < 1e-14
    assert float(p_end[2]) < float(p_mid[2]) - 0.1
    xs = np.linspace(-0.5 * L, 0.5 * L, 65)
    top_pts = np.array([mp(float(x), 0.0, 0.5 * H) for x in xs])
    mid_pts = np.array([mp(float(x), 0.0, 0.0) for x in xs])
    bot_pts = np.array([mp(float(x), 0.0, -0.5 * H) for x in xs])
    top_len = float(np.sum(np.linalg.norm(np.diff(top_pts, axis=0), axis=1)))
    mid_len = float(np.sum(np.linalg.norm(np.diff(mid_pts, axis=0), axis=1)))
    bot_len = float(np.sum(np.linalg.norm(np.diff(bot_pts, axis=0), axis=1)))
    assert top_len > mid_len > bot_len

    ell = msg_intrinsic_length()
    assert 1.0 <= ell <= 10.0
    msg = msg_size_effect_curve(ell_um=ell)
    assert float(msg["sigma_msg_norm"][0]) > 1.3 * float(msg["sigma_local_norm"][0])
    assert abs(float(msg["sigma_msg_norm"][-1]) - float(msg["sigma_local_norm"][-1])) < 0.08
    log_h_ell = np.log10(msg["h_over_ell"])
    assert float(np.min(log_h_ell)) > -1.15 and float(np.max(log_h_ell)) < 1.15

    hom = polycrystal_homogenization(n_grains=48, eps_max=0.18, seed=42)
    assert hom["M_sachs"] < hom["M_vpsc"] < hom["M_taylor"]
    assert np.all(hom["sigma_sachs"] < hom["sigma_vpsc"])
    assert np.all(hom["sigma_vpsc"] < hom["sigma_taylor"])

    rve = build_3d_polycrystal_rve(n_div=4, n_grains=14, seed=17, macro_stress_mpa=260.0)
    assert rve["n_unique_grains"] == 14
    assert abs(rve["vm_mean"] - 260.0) < 1e-9
    assert rve["vm_max"] > 1.15 * rve["vm_mean"]

    fft_res = fft_lippmann_schwinger_1d(n_grid=64, contrast=3.5, n_iters=22)
    assert float(fft_res["res_hist"][-1]) < 1e-6
    assert fft_res["field_error"] < 1e-6
    assert float(fft_res["cost_fft_rel"][-1]) < 0.05 * float(fft_res["cost_fem_rel"][-1])

    # Traceless 3x3 matrix exponential must preserve det(exp(A)) == 1 to machine precision
    A_tr0 = np.array([[0.15, 0.32, -0.21], [-0.11, -0.05, 0.24], [0.18, -0.09, -0.10]], dtype=float)
    assert abs(float(np.linalg.det(expm_3x3(A_tr0))) - 1.0) < 1e-14

    kba = implicit_exp_stress_update(gamma_load=0.05, dt=0.05, m_sens=0.05)
    assert len(kba["newton_res"]) >= 3
    assert 0.0 < float(kba["newton_res"][0]) < 1.0
    assert float(kba["newton_res"][-1]) < 1e-12
    assert float(np.max(kba["det_err_exp_hist"])) < 1e-13
    assert float(kba["det_err_eul_hist"][-1]) > 1e-3
