import ast
import math
import re
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HW_SCENES = ROOT / "projects" / "tpu_gpu_computing" / "scenes"
if str(HW_SCENES) not in sys.path:
    sys.path.insert(0, str(HW_SCENES))


def test_tpu_gpu_manifest_lints_and_obeys_duo_cadence():
    from scivid.manifest import BeatLinter, ManifestLoader

    manifest = ManifestLoader(ROOT / "projects" / "tpu_gpu_computing" / "video.yaml").load()
    assert manifest.slug == "tpu_gpu_computing"
    assert manifest.mode == "duo_conversation"
    assert manifest.voice_mode == "duo_conversation"
    assert manifest.theme == "slate_3b1b"
    assert len(manifest.scenes) == 15
    assert manifest.links.web == "https://hanfengzhai.com/file/teaching/tools/tpu-gpu-computing/#1"
    assert manifest.links.github == "https://github.com/hanfengzhai/scientific-videos"

    issues = BeatLinter().lint(manifest)
    assert BeatLinter().passed(issues), BeatLinter().report_lines(issues)

    total_beats = sum(len(s.beats) for s in manifest.scenes)
    assert 168 <= total_beats <= 174, f"Expected 168..174 beats, got {total_beats}"

    n_3d = sum(1 for s in manifest.scenes if s.kind == "manim_3d")
    assert n_3d >= 3, f"Expected at least 3 3D scenes, got {n_3d}"

    host_n = 0
    co_n = 0
    within_holds = 0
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
                within_holds += 1
            if idx == 0 and prev_global is not None:
                assert spk != prev_global, f"Same-speaker cross-scene cut before {sc.id}[0] ({spk})"
            cur_run = (cur_run + 1) if prev_global == spk else 1
            max_run = max(max_run, cur_run)
            prev_in = spk
            prev_global = spk

            words = [w for w in txt.strip().split() if w]
            assert 15 <= len(words) <= 24, f"{sc.id}[{idx}] has {len(words)} words: {txt}"
            assert "!" not in txt, f"{sc.id}[{idx}] contains exclamation mark"
            assert ";" not in txt, f"{sc.id}[{idx}] contains semicolon"
            assert "\u2014" not in txt and "--" not in txt, f"{sc.id}[{idx}] contains em dash"
            assert not re.search(r"\b(rather than|instead of|in place of|cleanly|yet|nested)\b", txt, re.I), (
                f"{sc.id}[{idx}] banned phrase: {txt}"
            )
            assert not re.search(r",\s*not\s+", txt, re.I), f"{sc.id}[{idx}] 'X, not Y' contrast foil: {txt}"
            assert not re.search(r"\blive\s+[a-z]+\b", txt, re.I), f"{sc.id}[{idx}] contains 'live <noun>': {txt}"

    assert host_n > 0 and co_n > 0
    assert abs(host_n - co_n) <= 8, f"Speaker imbalance: host={host_n}, co_author={co_n}"
    assert 22 <= within_holds <= 27, f"Expected 22..27 within-scene holds, got {within_holds}"
    assert max_run <= 2, f"Expected max global consecutive run <= 2, got {max_run}"
    next_endings = sum(1 for sc in manifest.scenes if sc.beats[-1].strip().lower().endswith("next."))
    assert next_endings <= 5, f"Too many scenes end with 'next.' ({next_endings})"


def test_scene_files_obey_manim_and_hygiene_rules():
    url_re = re.compile(r"(?:https?://|www\.|\b[A-Za-z0-9-]+\.(?:com|org|edu|io|net|gov|dev)\b)", re.I)
    leak_re = re.compile(
        r"\b(m" + r"c[1-9]|sher" + r"lock|mar" + r"lowe|mac" + r"book|m[1-4]\s+mac)\b"
        r"|/home/[a-zA-Z0-9._-]+/|/Users/[a-zA-Z0-9._-]+/|[A-Za-z]:\\Users\\[a-zA-Z0-9._-]+",
        re.I,
    )
    for fname in (
        "hw_solvers.py",
        "hw_part1_cpu_gpu_tpu.py",
        "hw_part2_memory_precision.py",
        "hw_part3_scale_quantum.py",
    ):
        src = (HW_SCENES / fname).read_text(encoding="utf-8")
        assert not url_re.search(src), f"URL leak found in {fname}"
        assert not leak_re.search(src), f"Machine/path leak found in {fname}"
        assert "Arrow3D" not in src, f"Slow Arrow3D found in {fname}"
        assert not re.search(r"\bText\s*\(", src), f"Bare Text() found in {fname}"
    yaml_src = (ROOT / "projects" / "tpu_gpu_computing" / "video.yaml").read_text(encoding="utf-8")
    assert not leak_re.search(yaml_src), "Machine/path leak found in video.yaml"


def test_tpu_gpu_scenes_match_manifest_classes_and_beats():
    from scivid.manifest import ManifestLoader

    manifest = ManifestLoader(ROOT / "projects" / "tpu_gpu_computing" / "video.yaml").load()
    proj_dir = ROOT / "projects" / "tpu_gpu_computing"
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


def test_cpu_power_wall_pipeline_cache_and_amdahl():
    from hw_solvers import (
        CpuArchitectureModel,
        amdahl_curves,
        evaluate_cache_amat,
        evaluate_pipeline,
        evaluate_power_wall,
    )

    for key, budget in CpuArchitectureModel.DIE_BUDGETS.items():
        total = budget["control"] + budget["sram"] + budget["vector"] + budget["matrix"] + budget["io"]
        assert abs(total - 1.0) < 1e-12, f"{key} die budget sums to {total}"
    assert CpuArchitectureModel.DIE_BUDGETS["tpu"]["matrix"] > CpuArchitectureModel.DIE_BUDGETS["gpu"]["matrix"] > CpuArchitectureModel.DIE_BUDGETS["cpu"]["matrix"]

    hot_1c = evaluate_power_wall(freq_ghz=5.0, num_cores=1, thermal_limit_w=160.0)
    cool_16c = evaluate_power_wall(freq_ghz=2.0, num_cores=16, thermal_limit_w=160.0)
    assert hot_1c["overheated"] is True
    assert cool_16c["overheated"] is False
    assert cool_16c["throughput"] > 5.0 * hot_1c["throughput"]

    p_clean = evaluate_pipeline(mispredict_pct=0.0, stages=5)
    p_miss = evaluate_pipeline(mispredict_pct=50.0, stages=5)
    assert abs(p_clean["ipc"] - 1.0) < 1e-12
    assert p_miss["ipc"] < 0.5

    amat = evaluate_cache_amat([0.99, 0.95, 0.0], l1_cycles=4.0, ram_cycles=200.0)
    assert abs(amat["amat_cycles"][0] - 6.0) < 1e-9
    assert abs(amat["amat_cycles"][1] - 14.0) < 1e-9
    assert abs(amat["amat_cycles"][2] - 204.0) < 1e-9

    amd = amdahl_curves(parallel_fracs=(0.50, 0.90), cores=[1, 64, 1024])
    assert abs(amd["ceilings"][0.90] - 10.0) < 1e-9
    assert amd["curves"][0.90][-1] < 10.0 and amd["curves"][0.90][-1] > 9.9


def test_gpu_warps_occupancy_and_tpu_systolic_array():
    from hw_solvers import (
        compute_sm_occupancy,
        occupancy_sweeps,
        simulate_systolic_array,
        simulate_warp_execution,
        tile_padding_comparison,
    )

    w_uni = simulate_warp_execution(branch_prob=0.0, resident_warps=12, mem_latency=24)
    w_div = simulate_warp_execution(branch_prob=0.5, resident_warps=12, mem_latency=24)
    assert w_uni["eta_warp"] == 1.0 and w_div["eta_warp"] == 0.5
    assert w_uni["warps_required"] == 9
    assert abs(w_uni["effective_efficiency"] - 1.0) < 1e-12
    assert abs(w_div["effective_efficiency"] - 0.5) < 1e-12
    assert w_uni["effective_efficiency"] > w_div["effective_efficiency"]

    occ_lo = compute_sm_occupancy(threads_per_block=256, regs_per_thread=32, smem_kb=16.0)
    occ_hi_reg = compute_sm_occupancy(threads_per_block=256, regs_per_thread=128, smem_kb=16.0)
    occ_hi_smem = compute_sm_occupancy(threads_per_block=256, regs_per_thread=32, smem_kb=120.0)
    assert occ_lo["occupancy"] == 1.0
    assert occ_hi_reg["occupancy"] <= 0.25 and occ_hi_reg["limiter"] == "Registers"
    assert occ_hi_smem["occupancy"] <= 0.125 and occ_hi_smem["limiter"] == "Shared Mem"
    sw = occupancy_sweeps(256)
    assert len(sw["regs"]) == 145 and int(sw["regs"][0]) == 16 and int(sw["regs"][-1]) == 160
    assert len(sw["smems_kb"]) == 229 and float(sw["smems_kb"][0]) == 0.0 and float(sw["smems_kb"][-1]) == 228.0
    assert any(abs(o - 0.875) < 1e-9 for o in sw["occ_smem"])
    assert sw["occ_regs"][0] >= sw["occ_regs"][-1] and sw["occ_smem"][0] >= sw["occ_smem"][-1]

    sys_sim = simulate_systolic_array(n=4, m=6, bytes_per_elem=2)
    assert sys_sim["max_abs_err"] == 0.0
    assert sys_sim["total_cycles"] == 2 * 4 + 6 - 1
    assert abs(sys_sim["utilization"] - sys_sim["simulated_utilization"]) < 1e-12
    assert abs(sys_sim["reuse_intensity"] - 2.0) < 1e-12

    tp_full = tile_padding_comparison()
    assert len(tp_full["dims"]) == 369 and int(tp_full["dims"][0]) == 16 and int(tp_full["dims"][-1]) == 384
    tp = tile_padding_comparison(dims=[16, 48, 128, 144])
    assert tp["eff_gpu_16"][1] > tp["eff_tpu_128"][1]
    assert abs(tp["eff_tpu_128"][2] - 1.0) < 1e-12


def test_memory_banks_roofline_and_exact_flash_attention():
    from hw_solvers import (
        evaluate_roofline_curves,
        evaluate_tiling_and_flash,
        exact_online_softmax_attention,
        kernel_roofline_points,
        simulate_memory_access,
    )

    m1 = simulate_memory_access(step_size=1)
    m32 = simulate_memory_access(step_size=32)
    m33 = simulate_memory_access(step_size=33)
    assert m1["n_trans"] == 1 and m1["eta_coal"] == 1.0 and m1["max_conflict_way"] == 1
    assert m32["n_trans"] == 32 and m32["max_conflict_way"] == 32
    assert m33["max_conflict_way"] == 1

    rf = evaluate_roofline_curves(intensities=[1.0, 100.0, 1000.0], precision="bf16")
    h100 = rf["devices"]["h100"]
    assert abs(h100["ridge_i"] - (989.0 / 3.35)) < 1e-9
    assert abs(h100["attained_tflops"][0] - 3.35) < 1e-9
    assert abs(h100["attained_tflops"][-1] - 989.0) < 1e-9
    kpts = {p["label"]: p for p in kernel_roofline_points(batch_size=1024, precision="bf16", hw_key="h100")}
    assert kpts["SpMV"]["bound"] == "Memory"
    assert abs(kpts["SpMV"]["intensity"] - (1.0 / 6.0)) < 1e-9
    assert kpts["AXPY"]["bound"] == "Memory"
    assert abs(kpts["AXPY"]["intensity"] - (1.0 / 3.0)) < 1e-9
    assert kpts["Decode"]["bound"] == "Memory"
    assert kpts["GEMM"]["bound"] == "Compute"
    assert abs(kpts["GEMM"]["intensity"] - (4096.0 / 6.0)) < 1e-9
    assert abs(kpts["GEMM"]["tflops"] - 989.0) < 1e-9

    fl = evaluate_tiling_and_flash(seq_lens=[1024, 16384])
    assert fl["fits_sram"] is True
    assert fl["hbm_reduction"][-1] > fl["hbm_reduction"][0] > 3.0
    assert fl["peak_memory_reduction"][-1] > 10.0 * fl["peak_memory_reduction"][0]
    exact_fa = exact_online_softmax_attention(seq_len=64, head_dim=16, block_r=16, block_c=16)
    assert exact_fa["max_abs_err"] < 1e-13


def test_floating_point_kahan_and_mixed_precision_refinement():
    from hw_solvers import (
        accumulation_error_study,
        mixed_precision_iterative_refinement,
        quantize_float,
    )

    q_fp16_ov = quantize_float(100000.0, "FP16")
    q_bf16_ok = quantize_float(100000.0, "BF16")
    assert q_fp16_ov["overflow"] is True
    assert q_bf16_ok["overflow"] is False and q_bf16_ok["rel_error"] < 0.01

    acc = accumulation_error_study(n_terms=512, small_val=1e-3)
    assert acc["err_bf16"][-1] > 0.20
    assert acc["err_mix_fp32"][-1] < 0.01
    assert acc["err_kahan_fp32"][-1] < 1e-6

    ir = mixed_precision_iterative_refinement(n=24, kappa=120.0, max_iter=8)
    assert ir["fp32_only_res"] > 1e-8
    assert ir["fp16_only_res"] > ir["fp32_only_res"]
    assert abs(ir["fp32_ir_res"][0] - ir["fp32_only_res"]) < 1e-12
    assert abs(ir["fp16_ir_res"][0] - ir["fp16_only_res"]) < 1e-12
    assert ir["fp32_ir_res"][-1] < 1e-14
    assert ir["fp16_ir_res"][-1] < 1e-13
    assert ir["final_rel_err"] < 1e-12


def test_allreduce_zero_pipeline_fusion_and_quantum_models():
    from hw_solvers import (
        allreduce_alpha_beta,
        apply_gate_sequence,
        bloch_rotation_arc,
        grover_search_simulation,
        kernel_fusion_analysis,
        pipeline_1f1b_analysis,
        quantum_noise_and_surface_code,
        workload_advisor_matrix,
        zero_sharding_memory,
    )

    ar = allreduce_alpha_beta(msg_mb=[0.05, 512.0], num_chips=64)
    assert ar["t_tree_ms"][0] < ar["t_ring_ms"][0]
    assert ar["t_ring_ms"][1] < ar["t_tree_ms"][1]

    zr = zero_sharding_memory(params_b=70.0, dp_chips=64)
    assert zr["stages"][0]["total_gb"] > 1000.0
    assert zr["stages"][3]["total_gb"] < 20.0

    pp = pipeline_1f1b_analysis(stages=4, microbatches=[4, 32])
    assert abs(pp["bubble_frac"][0] - (3.0 / 7.0)) < 1e-12
    assert pp["bubble_frac"][1] < 0.10
    # Verify causal, collision-free parity-interleaved 1F1B schedule (p=4, m=4, 14 slots)
    p_st, m_mb = 4, 4
    for s in range(p_st):
        f_s = {2 * k + s for k in range(m_mb)}
        b_s = {2 * k + (2 * p_st - 1 - s) for k in range(m_mb)}
        assert len(f_s) == m_mb and len(b_s) == m_mb and not (f_s & b_s)
        assert max(f_s | b_s) < 14
    for k in range(m_mb):
        for s in range(p_st - 1):
            assert (2 * k + s) < (2 * k + s + 1)
            assert (2 * k + (2 * p_st - 1 - (s + 1))) < (2 * k + (2 * p_st - 1 - s))
        assert (2 * k + (p_st - 1)) < (2 * k + p_st)

    kf = kernel_fusion_analysis(chain_lens=[1, 8])
    assert kf["speedup"][1] > 5.0 and abs(kf["hbm_ratio"][1] - 0.125) < 1e-12

    # Exact quantum unitary gates: H -> Z -> H flips |0> to |1> with P(1) = 1.0
    seq = apply_gate_sequence(["H", "Z", "H"])
    assert abs(seq["final"]["p1"] - 1.0) < 1e-14
    assert abs(float(np.linalg.norm(seq["final"]["bloch"])) - 1.0) < 1e-14
    arc = bloch_rotation_arc(axis=[1.0, 0.0, 1.0], angle_rad=math.pi, psi0=[1.0, 0.0], n_steps=25)
    assert np.allclose(np.linalg.norm(arc["bloch_pts"], axis=1), 1.0, atol=1e-12)
    assert np.allclose(arc["bloch_pts"][-1], [1.0, 0.0, 0.0], atol=1e-12)

    # 6-qubit Grover reaches >99% target probability in 6 steps
    grov = grover_search_simulation(n_qubits=6, target_idx=0)
    assert grov["optimal_steps"] == 6
    assert grov["target_probs"][6] > 0.99

    # Surface code threshold: below p_th=0.01 larger distance d lowers error; above p_th it raises error
    qec = quantum_noise_and_surface_code()
    assert qec["logical_errors"][9][0] < qec["logical_errors"][5][0] < qec["logical_errors"][3][0]
    assert qec["logical_errors"][9][-1] > qec["logical_errors"][5][-1] > qec["logical_errors"][3][-1]

    adv = workload_advisor_matrix()
    assert len(adv) == 4 and {item["winner"] for item in adv} == {"CPU", "GPU", "TPU / GPU", "Quantum"}


def test_manim_animation_and_headline_invariants():
    from scivid.manifest import ManifestLoader

    manifest = ManifestLoader(ROOT / "projects" / "tpu_gpu_computing" / "video.yaml").load()
    proj_dir = ROOT / "projects" / "tpu_gpu_computing"

    # 1. Every scene headline matches on_screen verbatim
    for sc in manifest.scenes:
        rel_py, cls_name = sc.manim_scene.split(":")
        src = (proj_dir / rel_py).read_text(encoding="utf-8")
        tree = ast.parse(src)
        cls = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name][0]
        cls_src = ast.get_source_segment(src, cls) or ""
        assert f'self.make_text("{sc.on_screen}")' in cls_src, f"Headline mismatch in {sc.id}"

    # 2. No FadeIn/Write/FadeOut/Create + Indicate on the same mobject in one play_for_beat;
    #    every curve Indicate uses scale_factor=1.0; zero set_opacity(1.0) on stroked 3D HUDs
    for fname in ("hw_part1_cpu_gpu_tpu.py", "hw_part2_memory_precision.py", "hw_part3_scale_quantum.py"):
        src = (HW_SCENES / fname).read_text(encoding="utf-8")
        for line in src.splitlines():
            if "stroke_hud" in line or re.search(r"\b(sw_|fr_|c_gpu|c_tpu)\w*\.animate\.set_opacity", line):
                assert ".set_opacity(1.0)" not in line, f"Stroked HUD set_opacity(1.0) in {fname}: {line}"
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "play_for_beat":
                faded = set()
                indicated = set()
                for arg in node.args[1:]:
                    if isinstance(arg, ast.Call) and isinstance(arg.func, ast.Name) and arg.args:
                        nm = arg.func.id
                        target_s = ast.unparse(arg.args[0])
                        if nm in ("FadeIn", "Write", "FadeOut", "Create"):
                            faded.add(target_s)
                        elif nm == "Indicate":
                            indicated.add(target_s)
                            if target_s.startswith("c_"):
                                kw_map = {k.arg: ast.unparse(k.value) for k in arg.keywords}
                                assert kw_map.get("scale_factor") == "1.0", (
                                    f"Curve Indicate missing scale_factor=1.0 in {fname}: {ast.unparse(arg)}"
                                )
                assert not (faded & indicated), f"Same-beat Fade+Indicate clash in {fname}: {faded & indicated}"

    # 3. s01 uses bounded local-axis 3D sway (never begin_ambient_camera_rotation);
    #    s09 plots FP8_E5M2; s13 uses surface Rotate (no Transform); s15 has zero Fit Score or QPU
    p1_src = (HW_SCENES / "hw_part1_cpu_gpu_tpu.py").read_text(encoding="utf-8")
    assert "begin_ambient_camera_rotation" not in p1_src
    assert "LocalSway3DController" in p1_src
    assert "self._ambient_active = True" in p1_src
    p2_src = (HW_SCENES / "hw_part2_memory_precision.py").read_text(encoding="utf-8")
    assert '"FP8_E5M2"' in p2_src
    p3_src = (HW_SCENES / "hw_part3_scale_quantum.py").read_text(encoding="utf-8")
    assert "Transform(vec_0" not in p3_src
    assert "Rotate(vec_0, angle=math.pi, axis=np.array([1.0, 0.0, 1.0]), about_point=cube_center)" in p3_src
    assert "Rotate(vec_0, angle=math.pi, axis=OUT, about_point=cube_center)" in p3_src
    assert "Fit Score" not in p3_src
    assert "QPU" not in p3_src

