import ast
import math
import re
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EL_SCENES = ROOT / "projects" / "basic_elasticity" / "scenes"
if str(EL_SCENES) not in sys.path:
    sys.path.insert(0, str(EL_SCENES))


def test_elasticity_manifest_lints_cleanly_and_has_natural_duo_cadence():
    from scivid.manifest import BeatLinter, ManifestLoader

    manifest = ManifestLoader(ROOT / "projects" / "basic_elasticity" / "video.yaml").load()
    assert manifest.slug == "basic_elasticity"
    assert manifest.mode == "duo_conversation"
    assert manifest.voice_mode == "duo_conversation"
    assert manifest.theme == "slate_3b1b"
    assert len(manifest.scenes) == 15
    assert sum(1 for s in manifest.scenes if s.kind == "manim_3d") >= 4
    assert manifest.links.web == "https://hanfengzhai.com/file/teaching/tools/basic-elasticity/#1"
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
            assert not re.search(r"\b(cleanly|yet|nested)\b", txt, re.I), f"{sc.id}[{idx}] banned word"
            assert not re.search(r"\blive\s+[a-z]+\b", txt, re.I), f"{sc.id}[{idx}] contains 'live <noun>'"

    assert host_n > 0 and co_n > 0
    assert abs(host_n - co_n) <= 8, f"Speaker imbalance: host={host_n}, co_author={co_n}"
    assert 23 <= holds <= 27, f"Expected 23..27 within-scene holds, got {holds}"
    assert max_run <= 2, f"Expected max global consecutive run <= 2, got {max_run}"


def test_elasticity_scene_files_have_no_urls_arrow3d_or_bare_text():
    url_re = re.compile(r"(?:https?://|www\.|\b[A-Za-z0-9-]+\.(?:com|org|edu|io|net|gov|dev)\b)", re.I)
    for fname in (
        "el_solvers.py",
        "el_part1_kinematics_strain.py",
        "el_part2_stress_balance.py",
        "el_part3_laws_solutions.py",
    ):
        text = (EL_SCENES / fname).read_text(encoding="utf-8")
        assert not url_re.search(text), f"URL leak in {fname}"
        assert "Arrow3D" not in text, f"Slow Arrow3D found in {fname}"
        assert not re.search(r"\bText\s*\(", text), f"Bare Text() found in {fname}"


def test_elasticity_scenes_match_manifest_classes_and_beats():
    from scivid.manifest import ManifestLoader

    manifest = ManifestLoader(ROOT / "projects" / "basic_elasticity" / "video.yaml").load()
    proj_dir = ROOT / "projects" / "basic_elasticity"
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


def test_kinematics_strain_rotation_and_compatibility():
    from el_solvers import (
        compatibility_patch_check,
        decompose_displacement_gradient,
        displacement_field_grid,
        unit_square_strain,
    )

    grid = displacement_field_grid("stretch", amp=0.65, nx=6, ny=4)
    assert np.allclose(grid["x"], grid["X"] + grid["ux"], atol=1e-14)
    assert np.allclose(grid["y"], grid["Y"] + grid["uy"], atol=1e-14)
    assert np.allclose(grid["F_center"], np.eye(2) + grid["grad_center"], atol=1e-14)

    sq = unit_square_strain(eps_xx=0.18, eps_yy=-0.08, gamma_xy=0.22)
    assert abs(sq["vol_strain"] - 0.10) < 1e-14
    assert sq["corner_deg"] < 90.0
    assert abs(sq["angle_change_rad"] - 0.22) < 0.03

    # Pure linearized rigid rotation gives exact zero strain
    H_rot = np.array([[0.0, -0.30], [0.30, 0.0]], dtype=float)
    d_rot = decompose_displacement_gradient(H_rot)
    assert d_rot["eps_norm"] < 1e-14
    assert abs(d_rot["theta_z_rad"] - 0.30) < 1e-14
    assert d_rot["recon_err"] < 1e-14

    # Simple shear splits equally into symmetric strain (gamma/2) and clockwise spin (-gamma/2)
    gamma = 0.36
    d_sh = decompose_displacement_gradient(np.array([[0.0, gamma], [0.0, 0.0]], dtype=float))
    assert abs(d_sh["eps"][0, 1] - 0.5 * gamma) < 1e-14
    assert abs(d_sh["theta_z_rad"] + 0.5 * gamma) < 1e-14
    assert d_sh["recon_err"] < 1e-14

    # Saint-Venant compatibility check (analytical & finite-difference parity)
    c_ok = compatibility_patch_check("compat_bend", alpha=0.30, nu=0.30)
    c_gap = compatibility_patch_check("incompat_gap", alpha=0.30, nu=0.30)
    c_ov = compatibility_patch_check("incompat_overlap", alpha=0.30, nu=0.30)
    assert c_ok["compatible"] and abs(c_ok["eta_fd"]) < 1e-12
    assert not c_gap["compatible"] and abs(c_gap["eta_fd"] - (-0.60)) < 1e-10
    assert not c_ov["compatible"] and abs(c_ov["eta_fd"] - 0.60) < 1e-10


def test_cauchy_traction_symmetry_mohr_and_equilibrium():
    from el_solvers import (
        cauchy_traction_3d,
        equilibrium_residual_2d,
        hanging_bar_equilibrium,
        mohr_circle_2d,
        stress_symmetry_torque,
    )

    sigma = np.array([[100.0, 35.0, 10.0], [35.0, 40.0, 15.0], [10.0, 15.0, 20.0]], dtype=float)
    tr = cauchy_traction_3d(sigma, np.array([1.0, 2.0, 2.0]))
    assert tr["balance_err"] < 1e-13
    assert abs(tr["sigma_n"] ** 2 + tr["tau_n"] ** 2 - tr["t_mag"] ** 2) < 1e-11
    assert abs(float(np.dot(tr["t_normal"], tr["t_shear"]))) < 1e-11

    # Moment balance proves symmetry; unbalanced mismatch scales as 1 / dx^2
    t_sym = stress_symmetry_torque(55e6, 55e6, dx=1e-3, dy=1e-3, dz=1e-3)
    assert t_sym["symmetric"] and abs(t_sym["alpha_z"]) < 1e-14
    t_big = stress_symmetry_torque(55e6, 20e6, dx=1e-2, dy=1e-2, dz=1e-2)
    t_sml = stress_symmetry_torque(55e6, 20e6, dx=1e-4, dy=1e-4, dz=1e-4)
    assert abs((t_sml["alpha_z"] / t_big["alpha_z"]) - 1e4) < 1e-8

    # Mohr's circle invariants and zero shear on principal axes
    mc = mohr_circle_2d(90.0, 20.0, 40.0, theta_rad=0.45)
    assert abs(mc["tau_at_principal"]) < 1e-12
    assert abs((mc["s1"] + mc["s2"]) - mc["trace_inv"]) < 1e-12
    assert abs((mc["s1"] * mc["s2"]) - mc["det_inv"]) < 1e-10
    assert abs((mc["sxp"] + mc["syp"]) - mc["trace_inv"]) < 1e-12
    assert abs((mc["sxp"] * mc["syp"] - mc["txyp"] ** 2) - mc["det_inv"]) < 1e-10

    # Hanging bar static equilibrium d(sigma_yy)/dy + b_y = 0
    hb = hanging_bar_equilibrium(L=2.0, rho=7850.0, g=9.81)
    assert hb["max_residual"] < 1e-9
    assert abs(hb["syy"][0]) < 1e-14
    assert abs(hb["syy"][-1] - 7850.0 * 9.81 * 2.0) < 1e-9
    assert equilibrium_residual_2d(-20.0, 0.0, 0.0, 0.0, 20.0, 0.0)["balanced"]


def test_hookes_law_strain_energy_plane_models_airy_beam_and_kirsch():
    from el_solvers import (
        airy_field_2d,
        cantilever_3d_beam_mesh,
        euler_bernoulli_beam,
        hooke_strain_from_stress,
        hooke_stress_from_strain,
        isotropic_moduli,
        kirsch_hole_stress,
        plane_stress_vs_plane_strain,
        strain_energy_split,
    )

    # Isotropic Hooke forward/inverse exact round-trip & moduli relations
    m = isotropic_moduli(E=200e3, nu=0.30)
    assert abs(m["G"] - 200e3 / 2.6) < 1e-10
    assert abs(m["K"] - 200e3 / 1.2) < 1e-10
    sig = np.array([[120.0, 35.0, -10.0], [35.0, 45.0, 15.0], [-10.0, 15.0, -25.0]], dtype=float)
    eps = hooke_strain_from_stress(sig, E=200e3, nu=0.30)
    sig_back = hooke_stress_from_strain(eps, E=200e3, nu=0.30)
    assert np.allclose(sig_back, sig, atol=1e-10)

    # Strain energy W = W_vol + W_dist across hydrostatic, uniaxial, and pure shear
    e_gen = strain_energy_split(sig, E=200e3, nu=0.30)
    assert e_gen["split_err"] < 1e-12
    assert abs(e_gen["W_vol"] - e_gen["W_vol_from_p"]) < 1e-12
    assert abs(e_gen["W_dist"] - e_gen["W_dist_from_vm"]) < 1e-12
    e_hyd = strain_energy_split(np.diag([100.0, 100.0, 100.0]), E=200e3, nu=0.30)
    assert abs(e_hyd["vol_frac"] - 1.0) < 1e-12 and e_hyd["dist_frac"] < 1e-12
    e_shr = strain_energy_split(np.array([[0.0, 80.0, 0.0], [80.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), E=200e3, nu=0.30)
    assert abs(e_shr["dist_frac"] - 1.0) < 1e-12 and e_shr["vol_frac"] < 1e-12

    # Plane stress vs plane strain out-of-plane physics and stiffness boost (steel nu = 0.30)
    ps_pe = plane_stress_vs_plane_strain(sxx=140.0, syy=60.0, txy=0.0, E=200e3, nu=0.30)
    assert abs(ps_pe["sig_ps"][2, 2]) < 1e-14 and ps_pe["ezz_ps"] < 0.0
    assert abs(ps_pe["eps_pe"][2, 2]) < 1e-14 and abs(ps_pe["szz_pe"] - 60.0) < 1e-12
    assert ps_pe["exx_pe"] < ps_pe["exx_ps"]
    assert abs(ps_pe["stiff_ratio"] - 1.0 / (1.0 - 0.30 ** 2)) < 1e-12

    # Biharmonic Airy cantilever satisfies div(sigma)=0, nabla^4 phi=0, and shear-free top/bottom faces
    airy = airy_field_2d("cantilever", load_scale=1.0, nx=41, ny=21)
    assert airy["eq_residual"] < 1e-9
    assert airy["biharmonic_residual"] < 1e-8
    assert airy["top_shear_max"] < 1e-14 and airy["bot_shear_max"] < 1e-14

    # Euler-Bernoulli cantilever beam scaling (doubling h cuts deflection 8x and stress 4x!)
    b1 = euler_bernoulli_beam("cantilever", P=50e3, L=4.0, b=0.12, h=0.20, E=200e9)
    b2 = euler_bernoulli_beam("cantilever", P=50e3, L=4.0, b=0.12, h=0.40, E=200e9)
    assert abs((b1["max_defl_mm"] / b2["max_defl_mm"]) - 8.0) < 1e-12
    assert abs((b1["max_stress_mpa"] / b2["max_stress_mpa"]) - 4.0) < 1e-12
    mesh = cantilever_3d_beam_mesh()
    assert abs(mesh["deform_pt"](0.0, 0.0, 0.0, scale=1.0)[2]) < 1e-14

    # Exact Kirsch circular hole: traction-free rim, Kt = 3 at theta = pi/2, -sigma_0 at theta = 0, fast decay at r = 3a
    k_crown = kirsch_hole_stress(1.0, 0.5 * math.pi, a=1.0, s0=100.0, beta=0.0)
    k_side = kirsch_hole_stress(1.0, 0.0, a=1.0, s0=100.0, beta=0.0)
    k_far = kirsch_hole_stress(3.0, 0.5 * math.pi, a=1.0, s0=100.0, beta=0.0)
    assert abs(float(k_crown["srr"])) < 1e-12 and abs(float(k_crown["srt"])) < 1e-12
    assert abs(float(k_crown["stt"]) - 300.0) < 1e-11 and abs(k_crown["kt"] - 3.0) < 1e-12
    assert abs(float(k_side["stt"]) + 100.0) < 1e-11
    assert 100.0 < float(k_far["stt"]) < 110.0
