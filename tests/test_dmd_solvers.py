import ast
import math
import re
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DMD_PROJ = ROOT / "projects" / "dmd"
DMD_SCENES = DMD_PROJ / "scenes"
if str(DMD_SCENES) not in sys.path:
    sys.path.insert(0, str(DMD_SCENES))

VIDEO_URL_RE = re.compile(
    r"(?:https?://|www\.|\b[A-Za-z0-9-]+\.(?:com|org|edu|io|net|gov|dev)\b)",
    re.IGNORECASE,
)


def test_dmd_manifest_lints_cleanly_and_has_natural_duo_cadence():
    from scivid.manifest import BeatLinter, ManifestLoader

    manifest = ManifestLoader(DMD_PROJ / "video.yaml").load()
    assert manifest.slug == "dmd"
    assert manifest.mode == "duo_conversation"
    assert manifest.voice_mode == "duo_conversation"
    assert manifest.theme == "slate_3b1b"
    assert len(manifest.scenes) == 15
    assert manifest.links.web == "https://hanfengzhai.com/file/teaching/tools/dmd/#1"
    assert manifest.links.github == "https://github.com/hanfengzhai/scientific-videos"

    issues = BeatLinter().lint(manifest)
    assert BeatLinter().passed(issues), BeatLinter().report_lines(issues)

    total_beats = sum(len(s.beats) for s in manifest.scenes)
    assert 165 <= total_beats <= 178, f"Expected 165..178 beats, got {total_beats}"

    total_dur = sum(float(s.duration_s) for s in manifest.scenes)
    assert 1140.0 <= total_dur <= 1350.0, f"Expected 19..22.5 min total duration, got {total_dur/60.0:.2f} min"

    host_n = 0
    co_n = 0
    holds = 0
    prev_global_spk = None
    global_run = 0

    for sc in manifest.scenes:
        assert 10 <= len(sc.beats) <= 12, f"{sc.id} has {len(sc.beats)} beats"
        on_words = [w for w in sc.on_screen.strip().split() if w]
        assert len(on_words) <= 8, f"{sc.id} on_screen exceeds 8 words: {sc.on_screen}"
        assert not VIDEO_URL_RE.search(sc.on_screen or "")
        assert not VIDEO_URL_RE.search(sc.title or "")
        assert not VIDEO_URL_RE.search(sc.equation or "")

        prev_scene_spk = None
        for idx, txt in enumerate(sc.beats):
            spk = sc.beat_speaker(idx)
            if spk == "host":
                host_n += 1
            elif spk == "co_author":
                co_n += 1
            if idx == 0 and prev_global_spk is not None:
                assert spk != prev_global_spk, f"Same-speaker cross-scene cut into {sc.id} ({spk})"
            if prev_scene_spk == spk:
                holds += 1
            if prev_global_spk == spk:
                global_run += 1
            else:
                global_run = 1
            assert global_run <= 2, f"3+ consecutive beats by {spk} at {sc.id}[{idx}]"
            prev_scene_spk = spk
            prev_global_spk = spk

            words = [w for w in txt.strip().split() if w]
            assert 15 <= len(words) <= 26, f"{sc.id}[{idx}] has {len(words)} words: {txt}"
            assert "!" not in txt, f"{sc.id}[{idx}] contains exclamation mark"
            assert ";" not in txt, f"{sc.id}[{idx}] contains semicolon"
            assert "—" not in txt and "--" not in txt, f"{sc.id}[{idx}] contains em dash"
            assert not re.search(r"\b(rather than|instead of)\b", txt, re.I), f"{sc.id}[{idx}] contrast foil"
            assert not re.search(r"\bcleanly\b", txt, re.I), f"{sc.id}[{idx}] banned filler 'cleanly'"
            assert not re.search(r"\blive\s+[a-z]+\b", txt, re.I), f"{sc.id}[{idx}] contains 'live <noun>'"
            assert not VIDEO_URL_RE.search(txt), f"{sc.id}[{idx}] contains URL"

    assert host_n > 0 and co_n > 0
    assert abs(host_n - co_n) <= 8, f"Speaker imbalance: host={host_n}, co_author={co_n}"
    assert 22 <= holds <= 27, f"Expected 22..27 within-scene 2-beat holds, got {holds}"


def test_exact_dmd_modes_eigenvalues_and_svd_cutoff():
    from dmd_solvers import mixed_spacetime_modes, noisy_lowrank_snapshots

    data = mixed_spacetime_modes(n_x=48, n_t=64, dt=0.08)
    assert data["overlap_cos"] > 0.25
    dmd = data["dmd"]
    pos = data["pos_mode_indices"]
    assert len(pos) == 2

    rec_f1, rec_f2 = dmd["freq"][pos[0]], dmd["freq"][pos[1]]
    rec_s1, rec_s2 = dmd["sigma"][pos[0]], dmd["sigma"][pos[1]]
    assert abs(rec_f1 - data["f1"]) < 1e-10
    assert abs(rec_f2 - data["f2"]) < 1e-10
    assert abs(rec_s1 - data["sigma1"]) < 1e-10
    assert abs(rec_s2 - data["sigma2"]) < 1e-10
    assert float(np.max(dmd["exact_residuals"])) < 1e-12

    recon = dmd["reconstruct"](data["t"], use_opt=True)
    rel_err = float(np.linalg.norm(data["X_full"] - recon, ord="fro")) / float(np.linalg.norm(data["X_full"], ord="fro"))
    assert rel_err < 1e-11

    noisy = noisy_lowrank_snapshots(n_x=40, n_t=48, dt=0.08, noise_std=0.055, seed=7)
    assert noisy["gd"]["rank"] == 4
    assert float(np.max(noisy["dmd"]["exact_residuals"])) < 1e-11
    assert float(np.mean(noisy["dmd"]["proj_residuals"])) > 1e-4


def test_nyquist_aliasing_and_optimal_vandermonde_amplitudes():
    from dmd_solvers import forecast_amplitude_comparison, nyquist_aliasing_demo

    nyq = nyquist_aliasing_demo(dt=0.25, f_true=2.80, t_end=2.5)
    assert abs(nyq["f_nyq"] - 2.0) < 1e-12
    assert abs(nyq["f_alias"] - 1.20) < 1e-12
    # True fast wave and aliased slow wave agree identically at every sample t_samp
    y_alias_samp = np.cos(2.0 * math.pi * nyq["f_alias"] * nyq["t_samp"])
    assert np.allclose(nyq["y_samp"], y_alias_samp, atol=1e-11)

    fc = forecast_amplitude_comparison(n_x=28, n_train=36, n_total=64, dt=0.10, frame1_noise=0.28, seed=11)
    assert fc["err_opt"] < 0.05
    assert fc["err_opt"] < 0.35 * fc["err_init"]


def test_2d_cylinder_wake_recovers_mean_and_strouhal_harmonics():
    from dmd_solvers import cylinder_wake_snapshots

    wake = cylinder_wake_snapshots(nx=20, ny=12, n_t=36, dt=0.10, f_st=0.50)
    dmd = wake["dmd"]
    mu_mean = dmd["mu"][wake["idx_mean"]]
    assert abs(mu_mean - 1.0) < 1e-10
    assert abs(dmd["freq"][wake["idx_h1"]] - 0.50) < 1e-10
    assert abs(dmd["freq"][wake["idx_h2"]] - 1.00) < 1e-10
    assert abs(dmd["freq"][wake["idx_h3"]] - 1.50) < 1e-10
    # Verify genuine 2D alternating staggered off-center vortex street (not a 1D y-symmetric strip)
    m1_real = np.real(wake["mode_h1"])
    ny_h = m1_real.shape[0] // 2
    upper = m1_real[ny_h:, :]
    lower = m1_real[:ny_h, :]
    assert float(np.linalg.norm(upper - lower[::-1, :])) > 0.25 * float(np.linalg.norm(m1_real))


def test_exact_koopman_closure_and_edmd_with_ridge():
    from dmd_solvers import (
        duffing_oscillator_snapshots,
        edmd_fit,
        exact_koopman_closure,
        make_poly_lift,
        make_rbf_lift,
    )

    cl = exact_koopman_closure(lam1=-0.25, lam2=-1.20, dt=0.10, n_steps=40, x0=(1.2, 0.9))
    assert cl["closure_err"] < 1e-12
    expected_phi2 = cl["phi2"][0] * np.exp(-1.20 * cl["t"])
    assert np.allclose(cl["phi2"], expected_phi2, atol=1e-12)

    duff = duffing_oscillator_snapshots(n_cases=16, n_steps=34, dt=0.08, delta=0.22, beta=1.35, seed=5)
    X, Xp, true_p = duff["X"], duff["Xp"], duff["test_path"]
    lin_res = edmd_fit(X, Xp, lift_fn=lambda s: np.array([s[0], s[1]]), reg=0.0)
    poly_res = edmd_fit(X, Xp, lift_fn=make_poly_lift(3), reg=1e-4)

    err_lin = float(np.linalg.norm(lin_res["predict"](true_p[:, 0], 40) - true_p[:, :41]))
    err_poly = float(np.linalg.norm(poly_res["predict"](true_p[:, 0], 40) - true_p[:, :41]))
    assert err_poly < 0.35 * err_lin

    rbf_lift = make_rbf_lift(n_centers=26, gamma_rbf=1.5, seed=19)
    rbf_raw = edmd_fit(X, Xp, lift_fn=rbf_lift, reg=0.0)
    rbf_reg = edmd_fit(X, Xp, lift_fn=rbf_lift, reg=0.35)
    assert rbf_reg["cond_G"] < 0.05 * rbf_raw["cond_G"]
    assert rbf_reg["max_eig_abs"] <= 1.005


def test_hankel_delay_standing_wave_and_lorenz_havok():
    from dmd_solvers import hankel_dmd, lorenz_havok_analysis

    dt = 0.05
    t = np.arange(80, dtype=float) * dt
    f0 = 1.15
    sig = np.cos(2.0 * math.pi * f0 * t)

    # q = 1 scalar standing wave collapses to rank 1 (real pole only)
    d1 = hankel_dmd(sig, delays=1, rank=1, dt=dt)
    assert d1["r"] == 1 and abs(d1["mu"][0].imag) < 1e-12

    # q = 4 unfolds the exact conjugate unit-circle pair at +/- f0
    d4 = hankel_dmd(sig, delays=4, rank=2, dt=dt)
    assert d4["r"] == 2
    assert np.allclose(np.abs(d4["mu"]), 1.0, atol=1e-10)
    assert abs(float(np.max(np.abs(d4["freq"]))) - f0) < 1e-10

    hav = lorenz_havok_analysis(n_steps=2000, dt=0.015, delays=40, rank=5, burn=400)
    assert hav["r2_linear"] > 0.85
    assert 0.005 < float(np.mean(hav["burst_mask"])) < 0.15


def test_dmdc_noise_debiasing_spdmd_mrdmd_and_pidmd():
    from dmd_solvers import (
        conservative_advection_benchmark,
        forced_system_benchmark,
        mrdmd_burst_demo,
        noise_bias_benchmark,
        pidmd_fit,
        spdmd_pareto_benchmark,
    )

    # 1. DMDc recovers exact A and B while plain DMD is biased
    ctrl = forced_system_benchmark(n_steps=80, b_gain=0.95, seed=21)
    assert float(np.linalg.norm(ctrl["dmdc"]["A"] - ctrl["A_true"])) < 1e-11
    assert float(np.linalg.norm(ctrl["dmdc"]["B"] - ctrl["B_true"])) < 1e-11
    plain_pole_err = float(np.max(np.abs(np.sort(np.abs(ctrl["plain"]["mu"])) - np.sort(np.abs(ctrl["mu_true"])))))
    dmdc_pole_err = float(np.max(np.abs(np.sort(np.abs(ctrl["dmdc"]["mu"])) - np.sort(np.abs(ctrl["mu_true"])))))
    assert plain_pole_err > 0.04
    assert dmdc_pole_err < 1e-11

    # 2. fbDMD and TLS-DMD cancel standard DMD inward noise damping bias
    nb = noise_bias_benchmark(n_x=16, n_t=120, dt=0.10, noise_std=0.14, seed=31)
    assert nb["mean_r_std"] < 0.96
    assert abs(nb["mean_r_fb"] - 1.0) < 0.025
    assert abs(nb["mean_r_tls"] - 1.0) < 0.025

    # 3. spDMD prunes weak modes and mrDMD isolates the mid-record burst
    sp = spdmd_pareto_benchmark(n_x=24, n_t=54, dt=0.08, seed=13)
    assert int(sp["nnzs"][0]) == 8
    assert int(np.min(sp["nnzs"])) <= 4
    idx_4 = int(np.argmin(np.abs(sp["nnzs"] - 4)))
    assert float(sp["errs"][idx_4]) < 0.15

    mr = mrdmd_burst_demo(n_x=16, n_t=64, dt=0.08)
    assert mr["peak_quarter"] == 2
    assert mr["win_energies_l2"][2] > 2.5 * mr["win_energies_l2"][0]

    # 4. piDMD manifolds: orthogonal Procrustes, symmetric, skew, and circulant
    adv = conservative_advection_benchmark(n_x=16, n_t=60, noise_std=0.055, seed=41)
    orth = adv["orthogonal"]
    r_o = orth["Ar"].shape[0]
    assert np.allclose(orth["A"].T @ orth["A"], np.eye(r_o), atol=1e-11)
    assert np.allclose(np.abs(orth["mu"]), 1.0, atol=1e-11)
    assert float(np.max(np.abs(adv["energy_orth"] - 1.0))) < 1e-10
    assert float(adv["energy_unc"][-1]) < 0.90

    circ = adv["circulant"]
    n_c = circ["A"].shape[0]
    for col in range(n_c):
        assert np.allclose(circ["A"][:, col], np.roll(circ["first_col"], col), atol=1e-12)

    X, Xp = adv["X_noisy"][:, :-1], adv["X_noisy"][:, 1:]
    sym = pidmd_fit(X, Xp, manifold="symmetric", rank=6)
    skew = pidmd_fit(X, Xp, manifold="skew", rank=6)
    assert np.allclose(sym["Ar"], sym["Ar"].T, atol=1e-11)
    assert np.allclose(skew["Ar"], -skew["Ar"].T, atol=1e-11)


def test_dmd_scenes_ast_hygiene_and_beat_coverage():
    from scivid.manifest import ManifestLoader

    manifest = ManifestLoader(DMD_PROJ / "video.yaml").load()
    scene_files = sorted(DMD_SCENES.glob("*.py"))
    assert len(scene_files) == 4
    for path in scene_files:
        text = path.read_text(encoding="utf-8")
        assert not VIDEO_URL_RE.search(text), f"Forbidden URL in {path.name}"
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "Text", f"Forbidden Manim Text() in {path.name}"
                assert node.func.id != "Arrow3D", f"Forbidden slow Arrow3D() in {path.name}"

    for sc in manifest.scenes:
        rel, cls_name = sc.manim_scene.split(":", 1)
        src_path = DMD_PROJ / rel
        assert src_path.is_file(), f"Missing scene file {src_path}"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        cls_node = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name), None)
        assert cls_node is not None, f"Missing class {cls_name} in {rel}"
        beat_idxs = set()
        has_fade_out = False
        for node in ast.walk(cls_node):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "play_for_beat" and node.args:
                    arg0 = node.args[0]
                    if isinstance(arg0, ast.Constant) and isinstance(arg0.value, int):
                        beat_idxs.add(arg0.value)
                elif node.func.attr == "fade_out_at_end":
                    has_fade_out = True
        expected = set(range(len(sc.beats) - 1))
        assert beat_idxs == expected, f"{cls_name} beat coverage {sorted(beat_idxs)} != {sorted(expected)}"
        assert has_fade_out, f"{cls_name} missing fade_out_at_end()"
