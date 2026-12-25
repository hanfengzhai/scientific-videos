import ast
import re
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RNN_SCENES = ROOT / "projects" / "recurrent_neural_networks" / "scenes"
if str(RNN_SCENES) not in sys.path:
    sys.path.insert(0, str(RNN_SCENES))


def test_rnn_manifest_lints_cleanly_and_has_natural_duo_cadence():
    from scivid.manifest import BeatLinter, ManifestLoader

    manifest = ManifestLoader(ROOT / "projects" / "recurrent_neural_networks" / "video.yaml").load()
    assert manifest.mode == "duo_conversation"
    assert manifest.voice_mode == "duo_conversation"
    assert manifest.theme == "slate_3b1b"
    assert len(manifest.scenes) == 15
    assert manifest.links.web == "https://hanfengzhai.com/file/teaching/tools/recurrent-neural-networks/#1"
    assert manifest.links.github == "https://github.com/hanfengzhai/scientific-videos"

    n_3d = sum(1 for sc in manifest.scenes if sc.kind == "manim_3d")
    assert n_3d >= 3, f"Expected at least 3 genuine 3D scenes, got {n_3d}"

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

    banned_patterns = (
        (r"!", "exclamation mark"),
        (r";", "semicolon"),
        (r"—|--", "em dash"),
        (r"\b(rather than|instead of|in place of)\b", "contrast foil"),
        (r",\s*not\s+", "X, not Y contrast foil"),
        (r"\bcleanly\b", "filler cleanly"),
        (r"\byet\b", "word yet"),
        (r"\bnested\b", "word nested"),
        (r"\blive\s+[a-z]+\b", "live <noun>"),
        (r"\btrajector", "banned trajectory"),
        (r"\bheld[\s-]out\b", "banned held-out"),
        (r"\bstack(s|ed|ing)?\b", "banned stack"),
        (r"\bcausal", "banned causal"),
        (r"\bteal\b", "color mismatch teal (use green for #4ADE80)"),
        (r"\b(occupy|projects|yielding|crucial|retention|spatiotemporal|dynamical)\b", "complex word (use simpler everyday word)"),
        (r"\bm[1-4]\s+mac\b|\bm" + r"c[1-9]\b|/home/[a-zA-Z0-9._-]+/|/Users/[a-zA-Z0-9._-]+/", "machine or user leak"),
    )

    for sc in manifest.scenes:
        assert 11 <= len(sc.beats) <= 12, f"{sc.id} has {len(sc.beats)} beats"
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
            for pat, desc in banned_patterns:
                assert not re.search(pat, txt, re.I), f"{sc.id}[{idx}] contains {desc}: {txt}"

    s01 = manifest.scene_by_id("s01_sequence_hidden_state_3d")
    assert r"\hat{y}_t = f_{\theta}(x_t, h_t)" in s01.equation
    assert r"f_{\theta}(x_t, h_{t-1})" not in s01.equation

    s05 = manifest.scene_by_id("s05_gradient_norm_clipping")
    assert r"\hat{\mathbf{g}}_n = \min" in s05.equation
    assert r"\|\mathbf{g}_n\|_2" in s05.equation

    assert host_n > 0 and co_n > 0
    assert abs(host_n - co_n) <= 6, f"Speaker imbalance: host={host_n}, co_author={co_n}"
    assert 22 <= holds <= 28, f"Expected 22..28 within-scene holds, got {holds}"
    assert max_run <= 2, f"Expected max global consecutive run <= 2, got {max_run}"


def test_rnn_scene_files_have_no_urls_arrow3d_or_bare_text():
    url_re = re.compile(r"(?:https?://|www\.|\b[A-Za-z0-9-]+\.(?:com|org|edu|io|net|gov|dev)\b)", re.I)
    for fname in (
        "rnn_solvers.py",
        "rnn_part1_core_bptt.py",
        "rnn_part2_gates_seq2seq.py",
        "rnn_part3_spatial_ssm.py",
    ):
        text = (RNN_SCENES / fname).read_text(encoding="utf-8")
        assert not url_re.search(text), f"URL leak in {fname}"
        assert "Arrow3D" not in text, f"Slow Arrow3D found in {fname}"
        assert not re.search(r"\bText\s*\(", text), f"Bare Text() found in {fname}"

    p1 = (RNN_SCENES / "rnn_part1_core_bptt.py").read_text(encoding="utf-8")
    assert r"\hat{y}_t = f_{\theta}(x_t, h_t)" in p1
    assert "begin_ambient_camera_rotation" not in p1
    assert "def _spin_3d(" in p1
    assert "self._ambient_active = True" in p1
    assert "resolution=(3, 4)" in p1

    p2 = (RNN_SCENES / "rnn_part2_gates_seq2seq.py").read_text(encoding="utf-8")
    assert 'rf"h_{idx+1}^{{(1)}}"' in p2 and 'rf"h_{idx+1}^{{(2)}}"' in p2
    assert "Indicate(hm_border" not in p2
    assert r"\tilde{c}_t = \tanh(W_c[h_{t-1}, x_t] + b_c)" in p2
    assert "gru_cell_grp" in p2

    p3 = (RNN_SCENES / "rnn_part3_spatial_ssm.py").read_text(encoding="utf-8")
    assert "ESN / Mamba" not in p3
    assert "SSM / Mamba" in p3
    assert r"F_t^{\prime\,\ell}" in p3
    assert "Indicate(h_arrows, color=ManimColor(\"#4ADE80\"), scale_factor=1.0)" in p3
    assert "def _spin_3d(" in p3

    solvers_src = (RNN_SCENES / "rnn_solvers.py").read_text(encoding="utf-8")
    assert "#161D2B" in solvers_src
    assert "def _reconcile_row_sums_2dp(" in solvers_src


def test_rnn_scenes_match_manifest_classes_and_beats():
    from scivid.manifest import ManifestLoader

    manifest = ManifestLoader(ROOT / "projects" / "recurrent_neural_networks" / "video.yaml").load()
    proj_dir = ROOT / "projects" / "recurrent_neural_networks"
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
        assert set(range(len(sc.beats) - 1)).issubset(beat_idxs), f"{sc.id}: missing beats {sorted(beat_idxs)}"
        assert beat_idxs.issubset(set(range(len(sc.beats)))), f"{sc.id}: extra beats {sorted(beat_idxs)}"
        assert has_fade, f"{sc.id}: missing fade_out_at_end"


def test_core_rnn_mlp_vs_rnn_unroll_bptt_and_clipping():
    from rnn_solvers import (
        compare_mlp_vs_rnn,
        compute_bptt_jacobian_norms,
        simulate_cliff_clipping,
        simulate_vanilla_rnn_1d,
        unroll_vanilla_rnn_trace,
    )

    comp = compare_mlp_vs_rnn(n_steps=40, signal="oscillator")
    assert comp["rnn_rmse"] < 0.35 * comp["mlp_rmse"]
    assert comp["rnn_r2"] > 0.98
    assert comp["sep_3d"] > 0.45

    fade = simulate_vanilla_rnn_1d(wh=0.85, wx=0.70, n_steps=32, input_kind="pulse")
    flip = simulate_vanilla_rnn_1d(wh=-0.85, wx=0.70, n_steps=32, input_kind="pulse")
    latch = simulate_vanilla_rnn_1d(wh=1.35, wx=0.70, n_steps=32, input_kind="pulse")
    assert abs(float(fade["h"][15])) < abs(float(fade["h"][5]))
    assert float(flip["h"][5]) * float(flip["h"][6]) < 0.0
    assert latch["max_abs_h"] > 0.85

    unr = unroll_vanilla_rnn_trace(n_steps=6)
    assert abs(unr["grad_wh_exact"] - unr["grad_wh_fd"]) < 1e-8
    assert unr["param_count"] == 64 * 64 + 64 * 32 + 32 * 64 + 64 + 32

    b_low = compute_bptt_jacobian_norms(rho=0.72, n_steps=40, activation="tanh")
    b_one = compute_bptt_jacobian_norms(rho=1.00, n_steps=40, activation="tanh")
    b_hi = compute_bptt_jacobian_norms(rho=1.24, n_steps=40, activation="linear")
    assert abs(b_low["spectral_radius"] - 0.72) < 1e-12
    assert float(b_low["grad_norms"][-1]) < 1e-6
    assert float(b_one["grad_norms"][-1]) < 0.5
    assert float(b_hi["grad_norms"][-1]) > 1e3
    assert np.all(b_low["jac_spec_norms"] <= b_low["upper_bound"] + 1e-8)

    clip = simulate_cliff_clipping(tau=0.75, lr=0.24, n_iters=20)
    assert clip["clipped"]["clipped_count"] >= 1
    assert float(np.max(clip["clipped"]["used_norms"])) <= 0.75 + 1e-12
    assert clip["clipped"]["min_cos_sim"] > 1.0 - 1e-12
    assert float(clip["clipped"]["losses"][-1]) < 0.01 * float(clip["raw"]["losses"][-1])


def test_lstm_gru_bidirectional_seq2seq_and_attention():
    from rnn_solvers import (
        compute_attention_weights,
        simulate_bidirectional_context,
        simulate_gru_vs_lstm,
        simulate_lstm_cell_rollout,
        simulate_lstm_memory_highway,
        simulate_seq2seq_bottleneck,
    )

    hw = simulate_lstm_memory_highway(forget_f=0.97, input_i=0.15, n_steps=45)
    assert float(hw["c_lstm"][40]) > 0.25
    assert abs(float(hw["h_rnn"][40])) < 0.10
    assert float(hw["grad_lstm"][40]) > 1e4 * float(hw["grad_rnn"][40])

    cell = simulate_lstm_cell_rollout(n_steps=28)
    assert float(cell["c"][4]) > 0.80
    assert float(np.max(np.abs(cell["h"][8:19]))) < 0.12
    assert float(cell["c"][15]) > 0.50
    assert float(cell["h"][22]) > 0.45

    gru = simulate_gru_vs_lstm(z_gate=0.25, r_gate=0.70, n_steps=30, d_h=256)
    assert abs(gru["gru_to_lstm_ratio"] - 0.75) < 1e-12
    assert float(np.max(np.abs(gru["h_gru"] - gru["h_lstm"]))) < 0.35

    bi = simulate_bidirectional_context(n_layers=2)
    assert bi["uni_sensitivity_bank"] == 0.0
    assert bi["bi_sensitivity_bank"] > 0.15

    bn = simulate_seq2seq_bottleneck(bottle_dim=32)
    assert float(bn["acc_fixed"][-1]) < 55.0
    assert float(bn["acc_attn"][-1]) > 85.0

    att = compute_attention_weights(temp=0.65, task="translate")
    row_sums = np.sum(att["alpha"], axis=1)
    assert float(np.max(np.abs(row_sums - 1.0))) < 1e-12
    assert int(np.argmax(att["alpha"][2])) == 3  # "onde" -> "wave"
    assert int(np.argmax(att["alpha"][3])) == 2  # "bleue" -> "blue"
    from rnn_solvers import _reconcile_row_sums_2dp
    disp = _reconcile_row_sums_2dp(att["alpha"])
    assert np.allclose(np.sum(disp, axis=1), 1.0, atol=1e-12)
    assert np.allclose(np.max(disp, axis=1), [0.92, 0.89, 0.91, 0.90, 0.90, 0.93], atol=1e-12)


def test_convlstm_spatial_models_esn_and_selective_mamba_ssm():
    from rnn_solvers import (
        architecture_benchmark_matrix,
        compare_spatial_rnn_models,
        simulate_convlstm_2d_wave,
        simulate_esn_predictor,
        simulate_selective_mamba,
        simulate_ssm_3d_spiral,
    )

    c1 = simulate_convlstm_2d_wave(grid_n=10, n_steps=8, kernel_size=1, speed=1.0)
    c3 = simulate_convlstm_2d_wave(grid_n=10, n_steps=8, kernel_size=3, speed=1.0)
    assert c3["mean_rmse"] < 0.55 * c1["mean_rmse"]
    assert c3["mean_r2"] > 0.88
    assert c3["mean_r2"] > c1["mean_r2"] + 0.15

    sp = compare_spatial_rnn_models(d_in=4, d_h=16, k=3)
    sp_short = compare_spatial_rnn_models(d_in=4, d_h=16, k=3, n_steps=4)
    assert abs(float(sp["rel_params"][1]) - 0.75) < 1e-12
    assert float(sp["rollout_rmse"][2]) < float(sp["rollout_rmse"][0])
    assert float(sp["rollout_rmse"][2]) < float(sp["rollout_rmse"][1])
    assert not np.allclose(sp["rollout_rmse"], sp_short["rollout_rmse"]), "rollout_rmse must come from real simulation"

    esn_ok = simulate_esn_predictor(rho=0.90, leak=0.95, lam=1e-4, n_res=24)
    esn_chaos = simulate_esn_predictor(rho=2.20, leak=0.95, lam=1e-4, n_res=24)
    assert abs(esn_ok["spectral_radius"] - 0.90) < 1e-10
    assert esn_ok["esp_gap"] < 1e-12
    assert esn_chaos["esp_gap"] > 1.0
    assert esn_ok["test_rmse"] < 0.09
    assert esn_chaos["test_rmse"] > 2.0 * esn_ok["test_rmse"]

    ssm = simulate_ssm_3d_spiral(n_steps=42, delta=0.18)
    assert ssm["max_conv_err"] < 1e-12
    assert ssm["max_scan_err"] < 1e-12

    mamba = simulate_selective_mamba(base_delta=0.25, n_steps=36)
    assert mamba["hold_err_mamba"] < 0.35 * mamba["hold_err_lti"]
    assert float(mamba["delta_seq"][4]) > 4.0 * float(mamba["delta_seq"][12])
    assert float(mamba["a_bar_mamba"][12]) > 0.95

    bench = architecture_benchmark_matrix()
    assert len(bench) == 8
    for row in bench:
        for key in ("mem", "spatial", "parallel", "infer"):
            assert 0.0 <= row[key] <= 10.0
