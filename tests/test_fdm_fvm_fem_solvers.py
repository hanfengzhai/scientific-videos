import ast
import math
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CMP_PROJ = ROOT / "projects" / "fdm_fvm_fem"
CMP_SCENES = CMP_PROJ / "scenes"
if str(CMP_SCENES) not in sys.path:
    sys.path.insert(0, str(CMP_SCENES))


def test_fdm_fvm_fem_manifest_lints_cleanly_and_is_duo():
    from scivid.manifest import BeatLinter, ManifestLoader

    manifest = ManifestLoader(CMP_PROJ / "video.yaml").load()
    assert manifest.mode == "duo_conversation"
    assert manifest.voice_mode == "duo_conversation"
    assert manifest.theme == "slate_3b1b"
    assert len(manifest.scenes) == 12
    issues = BeatLinter().lint(manifest)
    assert BeatLinter().passed(issues), BeatLinter().report_lines(issues)
    total_beats = sum(len(s.beats) for s in manifest.scenes)
    assert 145 <= total_beats <= 160
    speakers = [s.beat_speaker(i) for s in manifest.scenes for i in range(len(s.beats))]
    assert "host" in speakers and "co_author" in speakers
    assert abs(speakers.count("host") - speakers.count("co_author")) <= 12
    # Check 2-beat holds stay within target range (20..26) with zero 3-beat holds
    holds2 = 0
    for scene in manifest.scenes:
        assert 11 <= len(scene.beats) <= 14
        on_w = [w for w in scene.on_screen.split() if w]
        assert len(on_w) <= 8
        run = 1
        for i in range(1, len(scene.beats)):
            if scene.beat_speaker(i) == scene.beat_speaker(i - 1):
                run += 1
            else:
                assert run <= 2, f"3+ beat hold in {scene.id}"
                if run == 2:
                    holds2 += 1
                run = 1
        assert run <= 2, f"3+ beat hold at end of {scene.id}"
        if run == 2:
            holds2 += 1
    assert 20 <= holds2 <= 26


def test_same_matrix_smooth_uniform_equivalence():
    from cmp_solvers import same_matrix_comparison

    res = same_matrix_comparison(n_int=6)
    assert res["max_diff_fdm_fvm"] < 1e-12
    assert res["max_diff_fvm_fem"] < 1e-12
    assert res["max_diff_fdm_fem"] < 1e-12


def test_fvm_telescoping_flux_conservation_and_fem_orthogonality():
    from cmp_solvers import solve_fdm_1d, solve_fem_1d, solve_fvm_1d

    for case_name, kwargs in (
        ("smooth", {}),
        ("layer", {"pe": 24.0}),
        ("jump", {"k1": 1.0, "k2": 10.0, "x_jump": 0.5}),
    ):
        fvm = solve_fvm_1d(case_name, n_cells=12, **kwargs)
        assert fvm["conservation_error"] < 1e-12
        assert float(np.max(np.abs(fvm["cell_residuals"]))) < 1e-12
        fem = solve_fem_1d(case_name, n_elem=12, order=1, **kwargs)
        assert fem["galerkin_ortho"] < 1e-11
        assert fem["conservation_error"] < 1e-11
    # High cell Peclet central FDM oscillates below 0 while upwind stays monotone in [0, 1]
    cen = solve_fdm_1d("layer", n_int=10, pe=32.0, scheme="central")
    upw = solve_fdm_1d("layer", n_int=10, pe=32.0, scheme="upwind")
    assert float(np.min(cen["u"])) < -0.02
    assert float(np.min(upw["u"])) >= -1e-12
    assert float(np.max(upw["u"])) <= 1.0 + 1e-12


def test_material_jump_naive_fdm_fails_while_harmonic_fvm_and_aligned_fem_exact():
    from cmp_solvers import eval_exact_1d, harmonic_mean_k, solve_fdm_1d, solve_fem_1d, solve_fvm_1d

    assert abs(harmonic_mean_k(1.0, 10.0) - (20.0 / 11.0)) < 1e-12
    exact_mid = eval_exact_1d("jump", 0.5, k1=1.0, k2=10.0, x_jump=0.5)["u"]
    assert abs(exact_mid - (10.0 / 11.0)) < 1e-12
    naive = solve_fdm_1d("jump", n_int=10, k1=1.0, k2=10.0, x_jump=0.5, form="naive")
    fvm = solve_fvm_1d("jump", n_cells=10, k1=1.0, k2=10.0, x_jump=0.5)
    fem = solve_fem_1d("jump", n_elem=10, order=1, k1=1.0, k2=10.0, x_jump=0.5)
    # Naive FDM produces straight line u(0.5) = 0.50 (large error > 0.20)
    assert abs(naive["u"][5] - 0.5) < 1e-12
    assert naive["l2_error"] > 0.20
    # Harmonic FVM and aligned P1 FEM match the exact piecewise linear jump solution to machine precision
    assert fvm["l2_error"] < 1e-12
    assert fem["l2_error"] < 1e-12


def test_burgers_shock_conservative_fvm_matches_rh_speed_while_nonconservative_lags():
    from cmp_solvers import solve_burgers_shock

    shk = solve_burgers_shock(n_cells=100, n_steps=150, u_l=1.2, u_r=0.2, x0=0.22, cfl=0.50)
    assert abs(shk["s_exact"] - 0.70) < 1e-12
    assert abs(shk["x_fvm_end"] - shk["x_exact_end"]) < 0.02
    assert (shk["x_exact_end"] - shk["x_nc_end"]) > 0.10
    assert shk["mass_err_fvm"] < 1e-12
    assert shk["mass_err_nc"] > 0.08


def test_curved_hole_geometry_and_convergence_rates():
    from cmp_solvers import (
        curved_geometry_convergence,
        curved_hole_geometry_comparison,
        run_convergence_study,
    )

    comp = curved_hole_geometry_comparison(res=14, hole_r=0.48)
    assert comp["fvm"]["rel_area_err"] < comp["fdm"]["rel_area_err"]
    assert comp["fem"]["rel_area_err"] < comp["fdm"]["rel_area_err"]
    geo = curved_geometry_convergence(res_list=(8, 16, 32), hole_r=0.48)
    assert geo["fvm"][-1] < geo["fdm"][-1]
    assert geo["fem"][-1] < geo["fdm"][-1]
    smooth = run_convergence_study("smooth", ns=(8, 16, 32, 64))
    assert 1.90 < smooth["slopes"]["fdm"] < 2.10
    assert 1.90 < smooth["slopes"]["fvm"] < 2.10
    assert 1.90 < smooth["slopes"]["fem_p1"] < 2.10
    assert 2.90 < smooth["slopes"]["fem_p2"] < 3.10
    unaligned = run_convergence_study("jump", ns=(8, 16, 32, 64), k1=1.0, k2=10.0, x_jump=1.0 / 3.0)
    assert unaligned["slopes"]["fdm"] < 0.25
    assert 0.75 < unaligned["slopes"]["fem_p1"] < 1.35


def test_2d_side_by_side_arena_solver_and_scene_ast_rules():
    from scivid.manifest import ManifestLoader
    from cmp_solvers import solve_2d_arena_comparison

    arena = solve_2d_arena_comparison(n=10, k1=1.0, k2=8.0, source_amp=18.0)
    assert arena["fvm_flux_err"] < 1e-12
    assert arena["fdm_rel_err"] > 0.12
    assert arena["fvm_rel_diff"] < 0.08
    assert arena["peak_fem"] > 0.30 and arena["peak_fvm"] > 0.30
    assert arena["peak_fem"] > 1.4 * float(np.max(arena["u_fem"][:, 6:]))

    manifest = ManifestLoader(CMP_PROJ / "video.yaml").load()
    for scene in manifest.scenes:
        rel, cls_name = scene.manim_scene.split(":", 1)
        src_path = CMP_PROJ / rel
        assert src_path.is_file(), f"Missing scene file {src_path}"
        src = src_path.read_text(encoding="utf-8")
        tree = ast.parse(src)
        cls_node = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name), None)
        assert cls_node is not None, f"Missing class {cls_name} in {rel}"
        beat_idxs = set()
        has_fade_out_at_end = False
        for node in ast.walk(cls_node):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "Text", f"Forbidden Manim Text() in {cls_name}"
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "play_for_beat" and node.args:
                    arg0 = node.args[0]
                    if isinstance(arg0, ast.Constant) and isinstance(arg0.value, int):
                        beat_idxs.add(arg0.value)
                elif node.func.attr == "fade_out_at_end":
                    has_fade_out_at_end = True
        assert has_fade_out_at_end, f"Missing fade_out_at_end in {cls_name}"
        assert max(beat_idxs) <= len(scene.beats) - 1
        assert max(beat_idxs) >= len(scene.beats) - 2
