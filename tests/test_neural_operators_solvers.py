import ast
import re
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NO_SCENES = ROOT / "projects" / "neural_operators" / "scenes"
if str(NO_SCENES) not in sys.path:
    sys.path.insert(0, str(NO_SCENES))


def test_no_manifest_lints_cleanly_and_has_natural_duo_cadence():
    from scivid.manifest import BeatLinter, ManifestLoader

    manifest = ManifestLoader(ROOT / "projects" / "neural_operators" / "video.yaml").load()
    assert manifest.mode == "duo_conversation"
    assert manifest.voice_mode == "duo_conversation"
    assert manifest.theme == "slate_3b1b"
    assert len(manifest.scenes) == 15
    assert manifest.links.web == "https://hanfengzhai.com/file/teaching/tools/neural-operators/#1"
    assert manifest.links.github == "https://github.com/hanfengzhai/scientific-videos"

    n_3d = sum(1 for sc in manifest.scenes if sc.kind == "manim_3d")
    assert n_3d >= 3, f"Expected >= 3 genuine 3D scenes, got {n_3d}"

    issues = BeatLinter().lint(manifest)
    assert BeatLinter().passed(issues), BeatLinter().report_lines(issues)

    total_beats = sum(len(s.beats) for s in manifest.scenes)
    assert 168 <= total_beats <= 174, f"Expected 168..174 beats, got {total_beats}"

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
            assert 15 <= len(words) <= 24, f"{sc.id}[{idx}] has {len(words)} words: {txt}"
            assert "!" not in txt, f"{sc.id}[{idx}] contains exclamation mark"
            assert ";" not in txt, f"{sc.id}[{idx}] contains semicolon"
            assert "—" not in txt and "--" not in txt, f"{sc.id}[{idx}] contains em dash"
            assert not re.search(r"\b(rather than|instead of|in place of)\b", txt, re.I), f"{sc.id}[{idx}] contrast foil"
            assert not re.search(r",\s*not\s+", txt, re.I), f"{sc.id}[{idx}] X, not Y contrast foil"
            assert not re.search(r"\b(cleanly|yet|nested|stack|stacks|conceptually|celebrated|cracks|blazing|crucially|artificially|sneaky|vanish|local|locally)\b", txt, re.I), f"{sc.id}[{idx}] banned filler/word: {txt}"
            assert not re.search(r"\b(right HUD|mesh spacing|lands dead on top)\b", txt, re.I), f"{sc.id}[{idx}] banned phrase: {txt}"
            assert not re.search(r"\blive\s+[a-z]+\b", txt, re.I), f"{sc.id}[{idx}] contains 'live <noun>'"

    assert host_n > 0 and co_n > 0
    assert abs(host_n - co_n) <= 6, f"Speaker imbalance: host={host_n}, co_author={co_n}"
    assert 20 <= holds <= 28, f"Expected 20..28 within-scene holds, got {holds}"
    assert max_run <= 2, f"Expected max global consecutive run <= 2, got {max_run}"


def test_no_scene_files_have_no_urls_arrow3d_or_bare_text():
    url_re = re.compile(r"(?:https?://|www\.|\b[A-Za-z0-9-]+\.(?:com|org|edu|io|net|gov|dev)\b)", re.I)
    for fname in (
        "no_solvers.py",
        "no_part1_foundations.py",
        "no_part2_deeponet_fno.py",
        "no_part3_variants_guide.py",
    ):
        text = (NO_SCENES / fname).read_text(encoding="utf-8")
        assert not url_re.search(text), f"URL leak in {fname}"
        assert "Arrow3D" not in text, f"Slow Arrow3D found in {fname}"
        assert not re.search(r"\bText\s*\(", text), f"Bare Text() found in {fname}"


def test_no_scenes_match_manifest_classes_and_beats():
    from scivid.manifest import ManifestLoader

    manifest = ManifestLoader(ROOT / "projects" / "neural_operators" / "video.yaml").load()
    proj_dir = ROOT / "projects" / "neural_operators"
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
        if sc.kind == "manim_3d":
            method_names = {
                node.func.attr for node in ast.walk(cls_nodes[0])
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            }
            assert "begin_ambient_camera_rotation" in method_names, f"{sc.id}: missing begin_ambient_camera_rotation"
            assert "stop_ambient_camera_rotation" in method_names, f"{sc.id}: missing stop_ambient_camera_rotation"


def test_darcy_1d_2d_and_green_kernel_quadrature():
    from no_solvers import (
        amortized_query_times,
        darcy_dataset_training_curves,
        green_kernel_quadrature_1d,
        solve_darcy_1d,
        solve_darcy_2d,
    )

    # Constant-coefficient 1D Poisson -u'' = 2 => exact u(x) = x(1 - x)
    xs = np.linspace(0.0, 1.0, 101)
    u_num = solve_darcy_1d(np.ones_like(xs), np.full_like(xs, 2.0))
    u_exact = xs * (1.0 - xs)
    assert float(np.max(np.abs(u_num - u_exact))) < 1e-12

    # Non-periodic 1D Darcy BVP u(0) = 0, u(1) = 0.6 => exact u(x) = x(1 - x) + 0.6 x
    u_nonper = solve_darcy_1d(np.ones_like(xs), np.full_like(xs, 2.0), u0=0.0, u1=0.6)
    assert float(np.max(np.abs(u_nonper - (xs * (1.0 - xs) + 0.6 * xs)))) < 1e-12

    d2 = solve_darcy_2d(nx=17, ny=17)
    assert d2["rel_residual"] < 1e-12
    assert float(np.max(d2["u"])) > 0.10
    assert float(np.max(np.abs(d2["u"][0, :]))) == 0.0
    assert float(np.max(np.abs(d2["u"][-1, :]))) == 0.0

    cost = amortized_query_times(query_counts=(10, 200))
    assert cost["break_even"] > 10
    assert cost["t_operator"][1] < cost["t_classical"][1]

    ds = darcy_dataset_training_curves(n_grid=96)
    assert ds["train_l2"][-1] < 0.08 * ds["train_l2"][0]
    assert ds["test_l2"][-1] < 0.15 * ds["test_l2"][0]

    gq = green_kernel_quadrature_1d(n_grid=129, query_x=0.42, kernel="green")
    assert gq["poisson_rel_err"] < 1e-3


def test_resolution_invariance_deeponet_and_chen_chen():
    from no_solvers import (
        chen_chen_universal_approx,
        deeponet_branch_trunk_1d,
        fixed_stencil_vs_integral_1d,
        resolution_invariance_benchmark,
    )

    st = fixed_stencil_vs_integral_1d(grid_sizes=(16, 32, 64, 128))
    assert st["cnn_errs"][-1] > 4.0 * st["cnn_errs"][0]
    assert st["no_errs"][-1] < 1e-2

    ri = resolution_invariance_benchmark(grid_sizes=(16, 32, 64, 128))
    assert np.allclose(ri["cnn_tap"], ri["cnn_tap"][::-1], atol=1e-12)
    assert ri["err_cnn"][0] < 0.025, f"Expected lstsq CNN ~1-2% at N=16, got {ri['err_cnn'][0]:.4f}"
    assert ri["err_cnn"][-1] > 0.50, f"Expected frozen CNN blowup >50% at N=128, got {ri['err_cnn'][-1]:.4f}"
    assert 0.005 < ri["err_no"][-1] < 0.02
    assert ri["err_cnn"][-1] > 30.0 * ri["err_no"][-1]

    don = deeponet_branch_trunk_1d(n_sensors=16, basis_width=8, query_y=0.62, preset="sc")
    assert don["rel_err"] < 0.02
    assert don["width_errs"][-1] < don["width_errs"][0]

    cc = chen_chen_universal_approx(max_p=16, n_grid=128)
    assert cc["sup_errs"][0] > 0.25
    assert cc["sup_errs"][-1] < 0.005
    assert cc["mean_errs"][-1] <= cc["sup_errs"][-1]
    # Verify true L_inf norm on sample_recons[12] is <= sup_errs[11]
    u_s = cc["sample_true"]
    linf_12 = float(np.max(np.abs(cc["sample_recons"][12] - u_s))) / float(np.max(np.abs(u_s)))
    assert linf_12 <= cc["sup_errs"][11] + 1e-12


def test_fft_truncation_fno_pipeline_and_geofno_3d():
    from no_solvers import (
        fft2d_spectral_filter_3d,
        fno_pipeline_forward_1d,
        geofno_diffeomorphism_3d,
        spectral_truncation_study,
    )

    f2 = fft2d_spectral_filter_3d(n_grid=16, k_max=3)
    assert 0.85 < f2["energy_kept"] <= 1.0
    assert f2["mag_shift"].shape == (16, 16)
    c_idx = 8
    assert np.unravel_index(int(np.argmax(f2["mag_shift"])), f2["mag_shift"].shape) == (c_idx, c_idx)
    assert f2["mag_shift"][c_idx, c_idx] > f2["mag_shift"][c_idx, c_idx + 1] > f2["mag_shift"][c_idx, c_idx + 2]

    tr = spectral_truncation_study(n_grid=128)
    assert tr["shock_errs"][-1] < 0.05 * tr["shock_errs"][0]
    assert tr["darcy_errs"][3] < tr["shock_errs"][3]
    assert tr["e_k16"] > 0.99

    f_on = fno_pipeline_forward_1d(n_grid=64, use_skip=True)
    f_off = fno_pipeline_forward_1d(n_grid=64, use_skip=False)
    assert f_on["lift"].shape[0] == 8
    assert abs(float(f_on["u_true"][0]) - 0.0) < 1e-12
    assert abs(float(f_on["u_true"][-1]) - 0.6) < 1e-12
    assert f_on["rel_err"] < 0.02
    assert f_off["rel_err"] > 0.07
    assert f_on["rel_err"] < 0.20 * f_off["rel_err"]
    # Verify genuine linear pointwise readout u_proj = Q @ l3 + b_Q with zero blending from u_true
    rebuilt_on = f_on["q_weights"] @ f_on["l3"] + f_on["q_bias"]
    assert float(np.max(np.abs(rebuilt_on - f_on["u_proj"]))) < 1e-12

    geo = geofno_diffeomorphism_3d(nx=5, ny=5, nz=4, radius=0.72)
    assert geo["det_jac"] > 1.5
    assert abs(geo["det_jac"] - 1.0 / geo["det_jac_inv"]) < 1e-12
    assert float(np.min(geo["lat_unit"])) == 0.0 and float(np.max(geo["lat_unit"])) == 1.0
    assert geo["nbr_indices"].size >= 4


def test_pino_wavelet_laplace_and_aliasing_cno():
    from no_solvers import (
        aliasing_nyquist_demo,
        haar_dwt_1d,
        haar_idwt_1d,
        operator_selection_scores,
        pino_residual_study,
        wavelet_vs_fourier_localization,
    )

    pino = pino_residual_study(budget_m=15, regime="ood")
    assert pino["err_pino"] < 0.20 * pino["err_data"]
    assert pino["res_pino"] < 0.10 * pino["res_data"]
    assert pino["l2_curve"][-1] < 0.10 * pino["l2_curve"][0]
    assert pino["res_curve"][-1] < 0.10 * pino["res_curve"][0]

    # Exact orthogonality round-trip for Haar DWT
    sig = np.sin(np.linspace(0.0, 5.0, 64)) + np.cos(np.linspace(0.0, 9.0, 64))
    assert float(np.max(np.abs(haar_idwt_1d(haar_dwt_1d(sig)) - sig))) < 1e-12

    wl = wavelet_vs_fourier_localization(n_grid=128, budget_k=10)
    assert wl["step_err_haar"] < 0.5 * wl["step_err_fourier"]
    assert wl["trans_err_laplace"] < 0.1 * wl["trans_err_fourier"]

    al = aliasing_nyquist_demo(grid_n=16, mode_k0=5, act="sq")
    assert al["nyq"] == 8 and al["k_alias"] == 6
    assert al["err_1x"] > 0.30
    assert al["err_cno"] < 1e-12
    assert al["mag_true"][8] == 0.0 and al["mag_cno"][8] == 0.0
    assert np.allclose(al["mag_cno"], al["mag_true"], atol=1e-12)
    aliased_bins = [k for k in range(al["nyq"] + 1) if abs(al["mag_1x"][k] - al["mag_true"][k]) > 1e-6]
    assert aliased_bins == [6], f"Expected single aliased bin [6], got {aliased_bins}"

    sc = operator_selection_scores()
    assert len(sc["axes"]) == 5 and len(sc["models"]) == 5
