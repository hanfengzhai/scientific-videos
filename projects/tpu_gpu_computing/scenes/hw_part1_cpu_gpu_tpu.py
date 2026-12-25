"""Part I Manim scenes (s01 through s05): 3D Clock Wall & Chip Silicon Budgets,
CPU Latency & Amdahl's Law, GPU SIMT Warps, GPU SM Occupancy, and 3D TPU Systolic Array."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from hw_solvers import (
    CpuArchitectureModel,
    LocalSway3DController,
    _frame_axes,
    _legend_entry,
    _make_cube_wireframe,
    _make_plot_axes,
    _make_prism_3d,
    _make_tick_groups,
    _math_legend_entry,
    _step_curve_points,
    _vec_arrow3d,
    amdahl_curves,
    evaluate_cache_amat,
    evaluate_pipeline,
    occupancy_sweeps,
    power_wall_curves,
    simulate_systolic_array,
    simulate_warp_execution,
    tile_padding_comparison,
)


# ---------------------------------------------------------------------------
# Scene 01: 3D Clock Heat Wall & 3D Chip Die Area Budget (12 beats)
# ---------------------------------------------------------------------------

class ClockWallDieBudget3DScene(SciVid3DScene):
    scene_id = "s01_clock_wall_die_budget_3d"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            Create, DEGREES, DOWN, FadeIn, FadeOut, Indicate, Line,
            ManimColor, MathTex, Polygon, RIGHT, UP, VGroup, VMobject,
        )

        # Keep camera orientation strictly fixed; local-axis sway keeps the 1:1:1 cube pinned left
        # and guarantees Left-to-Right: CPU | GPU | TPU order never reverses.
        self.set_camera_orientation(phi=58 * DEGREES, theta=-52 * DEGREES)
        rot0 = self.camera.get_rotation_matrix()

        headline = self.make_text("Heat stopped faster clocks so chips specialized silicon")
        headline.to_edge(UP, buff=0.34)

        cube_center = rot0.T @ np.array([-2.95, 0.05, 0.0])
        cx, cy, cz = float(cube_center[0]), float(cube_center[1]), float(cube_center[2])
        side = 3.00
        half = 0.5 * side
        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.45)

        sway = LocalSway3DController(center=cube_center, max_deg=20.0, omega=0.42)
        self._ambient_active = True
        self.add_updater(sway.update)

        # Phase A: Real 3D thermal power curves inside the 1:1:1 wireframe cube
        pw = power_wall_curves(thermal_limit_w=160.0)
        fs = pw["freqs"]
        p1 = pw["power_1core"]
        p16 = pw["power_16core"]
        max_w = 240.0

        def map_thermal(freq_v, lane_y, watts_v):
            px = cx + ((float(freq_v) - 1.5) / 4.0 - 0.5) * (side * 0.84)
            py = cy + float(lane_y) * (half * 0.55)
            pz = cz - half * 0.82 + min(1.0, max(0.0, float(watts_v) / max_w)) * (side * 0.80)
            return np.array([px, py, pz])

        # Opening Beats 0-1: Rising clock-frequency arrow & warm pre-ceiling wave (zero bare-cube hold!)
        f_rail = _vec_arrow3d(
            map_thermal(1.5, 0.0, 0.0), map_thermal(5.3, 0.0, 0.0),
            color=self.accent(), stroke_width=3.2, tip_len=0.16, tip_r=0.055,
        )
        pts_ramp = [
            map_thermal(f, -0.55, min(max_w, w))
            for f, w in zip(fs, p1) if float(f) <= 4.35
        ]
        clock_ramp_3d = VMobject(color=self.highlight(), stroke_width=4.8).set_points_as_corners(pts_ramp)
        p_ramp_end = pts_ramp[-1]
        arr_clock = _vec_arrow3d(
            p_ramp_end + np.array([0.0, 0.0, 0.42]), p_ramp_end + np.array([0.0, 0.0, 0.05]),
            color=self.highlight(), stroke_width=4.0,
        )

        # Horizontal translucent red thermal ceiling plane at 160 W
        z_ceil = map_thermal(3.5, 0.0, 160.0)[2]
        pad = half * 0.88
        ceil_plane = Polygon(
            [cx - pad, cy - pad, z_ceil], [cx + pad, cy - pad, z_ceil],
            [cx + pad, cy + pad, z_ceil], [cx - pad, cy + pad, z_ceil],
            fill_color=self.accent_alt(), fill_opacity=0.22,
            stroke_color=self.accent_alt(), stroke_width=1.6, stroke_opacity=0.78,
        )
        ceil_plane.set_shade_in_3d(False)

        pts_1c = [map_thermal(f, -0.55, min(max_w, w)) for f, w in zip(fs, p1) if w <= max_w * 1.05]
        pts_16c = [map_thermal(f, 0.55, min(max_w, w)) for f, w in zip(fs, p16) if w <= max_w * 1.05]
        curve_1c = VMobject(color=self.accent_alt(), stroke_width=4.8).set_points_as_corners(pts_1c)
        curve_16c = VMobject(color=ManimColor("#4ADE80"), stroke_width=4.8).set_points_as_corners(pts_16c)

        # Operating point pure-vector 3D arrows
        p_hot = map_thermal(5.0, -0.55, min(max_w, float(CpuArchitectureModel.core_power_w(5.0))))
        p_cool = map_thermal(2.0, 0.55, 16.0 * float(CpuArchitectureModel.core_power_w(2.0)))
        arr_hot = _vec_arrow3d(
            p_hot + np.array([0.0, 0.0, 0.45]), p_hot + np.array([0.0, 0.0, 0.05]),
            color=self.accent_alt(), stroke_width=4.2,
        )
        arr_cool = _vec_arrow3d(
            p_cool + np.array([0.0, 0.0, -0.52]), p_cool + np.array([0.0, 0.0, -0.05]),
            color=ManimColor("#4ADE80"), stroke_width=4.2,
        )

        # Phase B: 3D Silicon Die Area Budget prisms for CPU, GPU, TPU inside exact 1:1:1 cube
        seg_colors = [
            ("control", "#58C4DD"),
            ("sram", "#4ADE80"),
            ("vector", "#F7C948"),
            ("matrix", "#FC6255"),
            ("io", "#8FA4C2"),
        ]
        die_3d = VGroup()
        chip_keys = ("cpu", "gpu", "tpu")
        x_offsets = (-0.82, 0.0, 0.82)
        z_bot = cz - half * 0.78
        total_h = side * 0.76
        for key, xoff in zip(chip_keys, x_offsets):
            budget = CpuArchitectureModel.DIE_BUDGETS[key]
            z_cur = z_bot
            for cat, hex_col in seg_colors:
                dh = float(budget[cat]) * total_h
                if dh < 0.02:
                    continue
                prism = _make_prism_3d(
                    center=(cx + xoff, cy, z_cur + 0.5 * dh),
                    dx=0.54, dy=0.66, dz=dh * 0.96,
                    fill_color=hex_col, fill_opacity=0.84,
                )
                die_3d.add(prism)
                z_cur += dh

        # Pure-vector 3D arrow pointing to the 40% TPU matrix slab
        tpu_mat_z = z_bot + (0.04 + 0.30 + 0.10 + 0.20) * total_h
        arr_tpu = _vec_arrow3d(
            np.array([cx + 1.36, cy, tpu_mat_z]),
            np.array([cx + 1.10, cy, tpu_mat_z]),
            color=self.accent_alt(), stroke_width=4.4,
        )
        die_3d.add(arr_tpu)

        # Fixed-in-frame right HUD (strict separation: stroke_hud vs text_hud!)
        eq_pow = VGroup(
            MathTex("P", font_size=40, color=self.accent_alt()),
            MathTex(r"\propto", font_size=40, color=self.ink()),
            MathTex(r"C\,V^2\,f", font_size=40, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.30)

        sw_ramp = Line([1.65, 1.55, 0.0], [2.12, 1.55, 0.0], color=self.highlight(), stroke_width=4.8)
        tx_ramp = MathTex(r"\text{Rising Clock Speed } f", font_size=26, color=self.highlight()).next_to(sw_ramp, RIGHT, buff=0.14)

        sw_1c = Line([1.65, 1.55, 0.0], [2.12, 1.55, 0.0], color=self.accent_alt(), stroke_width=4.8)
        tx_1c = MathTex(r"\text{1 Core at }5\text{ GHz (Overheat)}", font_size=26, color=self.accent_alt()).next_to(sw_1c, RIGHT, buff=0.14)

        sw_16c = Line([1.65, 0.85, 0.0], [2.12, 0.85, 0.0], color=ManimColor("#4ADE80"), stroke_width=4.8)
        tx_16c = MathTex(r"\text{16 Cores at }2\text{ GHz (Safe)}", font_size=26, color=ManimColor("#4ADE80")).next_to(sw_16c, RIGHT, buff=0.14)

        tx_lim = MathTex(r"\text{Heat Ceiling} = 160\;\text{W}", font_size=28, color=self.highlight()).move_to([3.65, 0.05, 0.0])

        # Phase B right HUD swatches for silicon categories + CPU / GPU / TPU summary
        die_swatches = []
        die_texts = []
        cat_labels = [
            ("Control Logic", "#58C4DD"),
            ("SRAM / Cache", "#4ADE80"),
            ("Vector ALU", "#F7C948"),
            ("Matrix Grid (40\\% TPU)", "#FC6255"),
            ("Memory I/O", "#8FA4C2"),
        ]
        for idx, (lbl, col) in enumerate(cat_labels):
            yy = 1.65 - idx * 0.62
            sw = Line([1.65, yy, 0.0], [2.12, yy, 0.0], color=ManimColor(col), stroke_width=6.0)
            tx = MathTex(rf"\text{{{lbl}}}", font_size=26, color=ManimColor(col)).next_to(sw, RIGHT, buff=0.16)
            die_swatches.append(sw)
            die_texts.append(tx)

        die_order = MathTex(
            r"\text{Left to Right: CPU} \;\mid\; \text{GPU} \;\mid\; \text{TPU}",
            font_size=25, color=self.ink(),
        ).move_to([3.65, -1.65, 0.0])

        stroke_hud_a = [sw_ramp, sw_1c, sw_16c]
        text_hud_a = [tx_ramp, tx_1c, tx_16c, tx_lim]
        stroke_hud_b = list(die_swatches)
        text_hud_b = list(die_texts) + [die_order]

        all_stroke = stroke_hud_a + stroke_hud_b
        all_text = [headline, eq_pow] + text_hud_a + text_hud_b
        self.add_fixed_in_frame_mobjects(*all_stroke, *all_text)
        for m in all_stroke:
            m.set_fill(opacity=0.0)
            m.set_stroke(opacity=0.0)
        for m in all_text:
            m.set_opacity(0.0)

        # Beat 0: Headline + 1:1:1 wireframe cube + f-axis rail swaying smoothly from frame 1
        sway.begin_anim(cube, f_rail)
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(cube), FadeIn(f_rail), total_beats=12, frac=0.22, max_anim_s=None)
        sway.end_anim(cube, f_rail, keep=True)
        self.play_for_beat(0, total_beats=12, frac=1.00)

        # Beat 1: Animate rising clock-speed heat wave synced to "raising one processor clock speed f"
        sway.align_to_current(clock_ramp_3d, arr_clock)
        sway.begin_anim(clock_ramp_3d, arr_clock)
        self.play_for_beat(
            1, Create(clock_ramp_3d), FadeIn(arr_clock),
            sw_ramp.animate.set_stroke(opacity=1.0), tx_ramp.animate.set_opacity(1.0),
            total_beats=12, frac=0.35, max_anim_s=None,
        )
        sway.end_anim(clock_ramp_3d, arr_clock, keep=True)
        self.play_for_beat(1, total_beats=12, frac=1.00)

        # Beat 2 & 3: Dynamic heat power law P proportional to C V^2 f hits the 160 W ceiling
        sway.align_to_current(ceil_plane)
        sway.begin_anim(ceil_plane)
        self.play_for_beat(
            2, FadeIn(ceil_plane), eq_pow.animate.set_opacity(1.0), tx_lim.animate.set_opacity(1.0),
            total_beats=12, frac=0.24, max_anim_s=None,
        )
        sway.end_anim(ceil_plane, keep=True)
        self.play_for_beat(2, total_beats=12, frac=1.00)
        self.play_for_beat(3, Indicate(eq_pow[2], color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 4: Power surges roughly as f^3
        self.play_for_beat(4, Indicate(eq_pow[0], color=self.accent_alt()), Indicate(tx_lim, color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 5: Replace intro clock wave with red 1-core overheat curve shooting straight past 160 W
        sway.begin_anim(clock_ramp_3d, arr_clock)
        self.play_for_beat(
            5, FadeOut(clock_ramp_3d), FadeOut(arr_clock),
            sw_ramp.animate.set_stroke(opacity=0.0), tx_ramp.animate.set_opacity(0.0),
            total_beats=12, frac=0.14, max_anim_s=None,
        )
        sway.end_anim(clock_ramp_3d, arr_clock, keep=False)
        self.remove(clock_ramp_3d, arr_clock)

        sway.align_to_current(curve_1c, arr_hot)
        sway.begin_anim(curve_1c, arr_hot)
        self.play_for_beat(
            5, Create(curve_1c), FadeIn(arr_hot),
            sw_1c.animate.set_stroke(opacity=1.0), tx_1c.animate.set_opacity(1.0),
            total_beats=12, frac=0.38, max_anim_s=None,
        )
        sway.end_anim(curve_1c, arr_hot, keep=True)
        self.play_for_beat(5, total_beats=12, frac=1.00)

        # Beat 6: 16 slower cores at 2 GHz stay safely under ceiling
        sway.align_to_current(curve_16c, arr_cool)
        sway.begin_anim(curve_16c, arr_cool)
        self.play_for_beat(
            6, Create(curve_16c), FadeIn(arr_cool),
            sw_16c.animate.set_stroke(opacity=1.0), tx_16c.animate.set_opacity(1.0),
            total_beats=12, frac=0.26, max_anim_s=None,
        )
        sway.end_anim(curve_16c, arr_cool, keep=True)
        self.play_for_beat(6, total_beats=12, frac=1.00)

        # Beat 7: Continuous 3D sway while transitioning from heat wall to 3D chip area budgets
        self.play_for_beat(7, Indicate(eq_pow, color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 8: Explicitly FadeOut AND remove Heat Ceiling plane + all Phase-A 3D visuals (zero red sliver!)
        phase_a_3d = (ceil_plane, f_rail, curve_1c, curve_16c, arr_hot, arr_cool)
        sway.begin_anim(*phase_a_3d)
        self.play_for_beat(
            8,
            *[FadeOut(m) for m in phase_a_3d],
            *[m.animate.set_stroke(opacity=0.0) for m in stroke_hud_a],
            *[m.animate.set_opacity(0.0) for m in text_hud_a],
            total_beats=12, frac=0.28, max_anim_s=None,
        )
        sway.end_anim(*phase_a_3d, keep=False)
        self.remove(*phase_a_3d)

        sway.align_to_current(die_3d)
        sway.begin_anim(die_3d)
        self.play_for_beat(
            8,
            FadeIn(die_3d),
            *[m.animate.set_stroke(opacity=1.0) for m in stroke_hud_b],
            *[m.animate.set_opacity(1.0) for m in text_hud_b],
            total_beats=12, frac=0.58, max_anim_s=None,
        )
        sway.end_anim(die_3d, keep=True)
        self.play_for_beat(8, total_beats=12, frac=1.00)

        # Beat 9 & 10: Continuous smooth +/-20 deg sway keeps CPU | GPU | TPU strictly ordered
        self.play_for_beat(9, Indicate(die_texts[0], color=self.accent()), Indicate(die_texts[1], color=ManimColor("#4ADE80")), total_beats=12, frac=1.00)
        self.play_for_beat(10, Indicate(die_texts[3], color=self.accent_alt()), total_beats=12, frac=1.00)

        # Beat 11: Keep 3D sway running all the way up to and through FadeOut (zero frozen tail!)
        t_end = self.cue_seconds() - 0.12
        hold_until = t_end - 0.75
        if hold_until > self._used_s + 0.05:
            self.play_to(hold_until)
        sway.begin_anim(cube, die_3d)
        self.fade_out_at_end(
            FadeOut(cube), FadeOut(die_3d),
            *[m.animate.set_stroke(opacity=0.0) for m in stroke_hud_b],
            headline.animate.set_opacity(0.0),
            eq_pow.animate.set_opacity(0.0),
            *[m.animate.set_opacity(0.0) for m in text_hud_b],
        )
        sway.end_anim(cube, die_3d, keep=False)


# ---------------------------------------------------------------------------
# Scene 02: CPU Latency Engineering: Pipelines, Caches & Amdahl's Law (11 beats)
# ---------------------------------------------------------------------------

class CpuLatencyAmdahlScene(SciVidScene):
    scene_id = "s02_cpu_latency_amdahl"
    default_duration_s = 82.0

    def construct(self):
        from manim import (
            Arrow, Create, DashedLine, Dot, DOWN, FadeIn, FadeOut, Indicate,
            LEFT, ManimColor, MathTex, Rectangle, ReplacementTransform, RIGHT,
            RoundedRectangle, Succession, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Pipelines and caches cut wait time before limits")
        headline.to_edge(UP, buff=0.34)

        # Top-left: 5-stage CPU pipeline conveyor (shifted slightly left for generous center gap)
        stage_names = ("Fetch", "Decode", "Exec", "Mem", "Write")
        pipe_boxes = VGroup()
        pipe_arrows = VGroup()
        pxs = [-5.78, -4.58, -3.38, -2.18, -0.98]
        for idx, (st, px) in enumerate(zip(stage_names, pxs)):
            box = RoundedRectangle(
                corner_radius=0.10, width=0.98, height=0.84,
                fill_color=ManimColor("#172638"), fill_opacity=0.95,
                stroke_color=self.accent(), stroke_width=2.0,
            ).move_to([px, 1.72, 0.0]).set_z_index(1)
            lbl = self.make_text(st, color=self.ink()).scale(0.46).move_to(box.get_center()).set_z_index(5)
            pipe_boxes.add(VGroup(box, lbl))
            if idx < 4:
                pipe_arrows.add(Arrow(
                    [px + 0.50, 1.72, 0.0], [pxs[idx + 1] - 0.50, 1.72, 0.0],
                    buff=0.02, color=self.ink(), stroke_width=2.1, max_tip_length_to_length_ratio=0.55,
                ))
        pipe_pulse = Dot([pxs[0], 2.28, 0.0], radius=0.08, color=self.highlight())

        pipe_eval = evaluate_pipeline(mispredict_pct=50.0, stages=5)
        ipc_clean = MathTex(r"\text{Clean IPC} = 1.00", font_size=23, color=ManimColor("#4ADE80"))
        ipc_flush = MathTex(rf"\;\to\; \text{{Branch Flush IPC}} = {pipe_eval['ipc']:.2f}", font_size=23, color=self.accent_alt())
        ipc_grp = VGroup(ipc_clean, ipc_flush).arrange(RIGHT, buff=0.08).move_to([-3.38, 0.96, 0.0])

        # Bottom-left: Cache latency wait bars from evaluate_cache_amat
        amat_99 = float(evaluate_cache_amat([0.99])["amat_cycles"][0])
        amat_95 = float(evaluate_cache_amat([0.95])["amat_cycles"][0])
        bar_specs = [
            ("L1 Hit", 4.0, ManimColor("#4ADE80")),
            ("99\\% Hit", amat_99, self.accent()),
            ("95\\% Hit", amat_95, self.highlight()),
            ("Main RAM", 200.0, self.accent_alt()),
        ]
        cache_bars = VGroup()
        max_w_bar = 2.85
        for idx, (lbl, cyc, col) in enumerate(bar_specs):
            yy = 0.05 - idx * 0.56
            tx = MathTex(rf"\text{{{lbl}}}", font_size=22, color=self.ink()).move_to([-5.60, yy, 0.0])
            bw = max(0.16, (cyc / 200.0) * max_w_bar)
            bar = Rectangle(width=bw, height=0.32, fill_color=col, fill_opacity=0.88, stroke_width=0.0)
            bar.align_to([-4.62, yy, 0.0], LEFT).set_y(yy)
            val = MathTex(rf"{cyc:.0f}\;\text{{cyc}}", font_size=22, color=col).next_to(bar, RIGHT, buff=0.14)
            cache_bars.add(VGroup(tx, bar, val))

        # Right framed 4-spine plot: Amdahl's Law curves S(P) vs log2(P) with crisp LaTeX ticks
        amd = amdahl_curves(parallel_fracs=(0.50, 0.75, 0.90, 0.95))
        log_p = np.log2(amd["cores"])
        ax_r, frame_r, fr_r = _make_plot_axes(
            self, center=(3.42, 0.42, 0.0), x_len=5.15, y_len=3.55,
            x_range=(0.0, 10.2, 2.0), y_range=(0.0, 21.0, 5.0),
            x_ticks=[(0, "0"), (2, "2"), (4, "4"), (6, "6"), (8, "8"), (10, "10")],
            y_ticks=[(1, "1"), (5, "5"), (10, "10"), (15, "15"), (20, "20")],
        )
        xr_lab = MathTex(r"\log_2 P \;\; (P = 1\text{ to }1024)", font_size=24, color=self.ink()).next_to(fr_r, DOWN, buff=0.12).set_x(frame_r.get_center()[0])
        yr_lab = MathTex(r"\text{Speedup } S(P)", font_size=25, color=self.ink()).next_to(frame_r, UP, buff=0.10)

        def make_amd_curve(f_val, col, sw=3.6):
            ys = np.clip(amd["curves"][f_val], 0.1, 20.6)
            pts = [ax_r.c2p(float(x), float(y)) for x, y in zip(log_p, ys)]
            return VMobject(color=col, stroke_width=sw).set_points_as_corners(pts)

        c_50 = make_amd_curve(0.50, ManimColor("#8FA4C2"), 3.0)
        c_75 = make_amd_curve(0.75, self.accent(), 3.4)
        c_90 = make_amd_curve(0.90, self.accent_alt(), 4.2)
        c_95 = make_amd_curve(0.95, ManimColor("#4ADE80"), 3.6)

        ceil_90 = DashedLine(ax_r.c2p(0.0, 10.0), ax_r.c2p(10.2, 10.0), color=self.accent_alt(), stroke_width=2.0)
        ceil_lbl = MathTex(r"10\times\;\text{cap } (f=0.90)", font_size=21, color=self.accent_alt()).move_to(ax_r.c2p(7.1, 11.7))

        leg_r = VGroup(
            _math_legend_entry(self, r"f = 0.95", ManimColor("#4ADE80"), 20),
            _math_legend_entry(self, r"f = 0.90", self.accent_alt(), 20),
            _math_legend_entry(self, r"f = 0.75", self.accent(), 20),
            _math_legend_entry(self, r"f = 0.50", ManimColor("#8FA4C2"), 20),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.09).move_to(ax_r.c2p(2.2, 15.6))

        # Bottom equation: T_avg (Beats 5-7) -> smooth ReplacementTransform on Beat 8 to S(P)
        eq_cache = VGroup(
            MathTex(r"T_{\mathrm{avg}}", font_size=34, color=self.accent()),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex(r"t_{\mathrm{hit}} + m\, t_{\mathrm{miss}}", font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.26)

        eq_amd = VGroup(
            MathTex("S(P)", font_size=34, color=self.accent_alt()),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex(r"\frac{1}{(1 - f) + f / P}", font_size=36, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.24)

        # Beat 0: Headline + 5-stage pipeline + sequential Fetch -> Decode -> Exec -> Mem -> Write pulse
        # Target ONLY box (pipe_boxes[i][0]) so white Tex labels (pipe_boxes[i][1]) stay crisp high-contrast on every frame.
        def _stage_pulse(idx: int):
            b = pipe_boxes[idx][0]
            return Succession(
                b.animate.set_stroke(self.highlight(), width=4.0).set_fill(ManimColor("#263F5B"), opacity=0.95),
                b.animate.set_stroke(self.accent(), width=2.0).set_fill(ManimColor("#172638"), opacity=0.95),
            )

        self.play_for_beat(0, FadeIn(headline), FadeIn(pipe_boxes), FadeIn(pipe_arrows), FadeIn(pipe_pulse), total_beats=11, frac=0.22, max_anim_s=None)
        self.play_for_beat(
            0,
            Succession(*[_stage_pulse(i) for i in range(5)]),
            pipe_pulse.animate.move_to([pxs[-1], 2.28, 0.0]),
            total_beats=11, frac=0.96, max_anim_s=5.5,
        )
        self.play_for_beat(0, FadeOut(pipe_pulse), total_beats=11, frac=1.00)

        # Beat 1: Clean IPC = 1.00 with sequential green pipeline busy wave (eliminates static hold!)
        self.play_for_beat(1, Write(ipc_clean), total_beats=11, frac=0.28, max_anim_s=None)
        self.play_for_beat(
            1,
            Succession(*[pipe_boxes[i][0].animate.set_stroke(ManimColor("#4ADE80"), width=3.0) for i in range(5)]),
            total_beats=11, frac=0.88, max_anim_s=4.2,
        )
        self.play_for_beat(
            1, *[pipe_boxes[i][0].animate.set_stroke(self.accent(), width=2.0) for i in range(5)],
            total_beats=11, frac=1.00,
        )

        # Beat 2 & 3: Branch misprediction turns Fetch/Decode red bubbles and drops IPC
        self.play_for_beat(
            2,
            pipe_boxes[0][0].animate.set_stroke(self.accent_alt(), width=3.6).set_fill(ManimColor("#3A1F26"), opacity=0.95),
            pipe_boxes[1][0].animate.set_stroke(self.accent_alt(), width=3.6).set_fill(ManimColor("#3A1F26"), opacity=0.95),
            Write(ipc_flush),
            total_beats=11, frac=1.00,
        )
        self.play_for_beat(3, FadeIn(cache_bars[3]), total_beats=11, frac=1.00)

        # Beat 4 & 5: Cache hierarchy bars + average access time equation T_avg
        self.play_for_beat(4, FadeIn(cache_bars[0]), FadeIn(cache_bars[1]), FadeIn(cache_bars[2]), total_beats=11, frac=1.00)
        self.play_for_beat(5, Write(eq_cache), total_beats=11, frac=1.00)

        # Beat 6 & 7: Highlight 99% hit speedup & reveal Amdahl frame with numeric ticks
        self.play_for_beat(6, Indicate(cache_bars[1], color=self.accent()), total_beats=11, frac=1.00)
        self.play_for_beat(7, FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), total_beats=11, frac=1.00)

        # Beat 8: Smoothly swap equation + plot ALL 4 Amdahl curves, 10x cap & legend before hero capture!
        self.play_for_beat(
            8,
            ReplacementTransform(eq_cache, eq_amd),
            Create(c_50), Create(c_75), Create(c_90), Create(c_95),
            Create(ceil_90), FadeIn(ceil_lbl), FadeIn(leg_r),
            total_beats=11, frac=1.00,
        )

        # Beat 9: Highlight coral f=0.90 curve hitting 10x cap
        self.play_for_beat(
            9, Indicate(c_90, color=self.accent_alt(), scale_factor=1.0),
            Indicate(ceil_lbl, color=self.accent_alt()),
            total_beats=11, frac=1.00,
        )

        # Beat 10: Smooth fade out into Scene 03
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(pipe_boxes), FadeOut(pipe_arrows), FadeOut(ipc_clean), FadeOut(ipc_flush),
            FadeOut(cache_bars), FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab),
            FadeOut(c_50), FadeOut(c_75), FadeOut(c_90), FadeOut(c_95),
            FadeOut(ceil_90), FadeOut(ceil_lbl), FadeOut(leg_r), FadeOut(eq_amd),
        )


# ---------------------------------------------------------------------------
# Scene 03: GPU SIMT Warps, Branch Divergence & Latency Hiding (11 beats)
# ---------------------------------------------------------------------------

class GpuSimtWarpsScene(SciVidScene):
    scene_id = "s03_gpu_simt_warps_divergence"
    default_duration_s = 82.0

    def construct(self):
        from manim import (
            Create, DashedLine, DOWN, FadeIn, FadeOut, Indicate, LEFT,
            ManimColor, MathTex, ReplacementTransform, RIGHT, Square, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("GPUs run thirty-two threads together to hide waits")
        headline.to_edge(UP, buff=0.34)

        # Left side: 32-lane SIMT warp grid (2 rows x 16 lanes, shifted slightly left for center gap)
        lanes = VGroup()
        for idx in range(32):
            row = idx // 16
            col = idx % 16
            sq = Square(
                side_length=0.29, fill_color=self.accent(), fill_opacity=0.88,
                stroke_color=self.ink(), stroke_width=1.0,
            ).move_to([-5.90 + col * 0.34, 1.45 - row * 0.42, 0.0])
            lanes.add(sq)
        warp_hdr = self.make_text("32-Thread GPU Warp (SIMT)", color=self.ink()).scale(0.64).next_to(lanes, UP, buff=0.18)

        # Branch efficiency summary badges below warp lanes
        branch_tag_a = MathTex(r"\text{Pass 1 (Path A): } 16/32 \text{ active}", font_size=24, color=self.accent()).move_to([-3.35, 0.28, 0.0])
        branch_tag_b = MathTex(r"\text{Pass 2 (Path B): } 16/32 \text{ active} \;\Rightarrow\; \eta_{\mathrm{warp}} = 50\%", font_size=23, color=self.accent_alt()).move_to([-3.35, -0.35, 0.0])

        # Right framed 4-spine plot: Exact steady-state Little's Law min(1, W/W_req) (strictly linear 1..9!)
        w_counts = np.arange(1, 21, dtype=int)
        utils_uni = []
        utils_div = []
        w_req = simulate_warp_execution(branch_prob=0.0, resident_warps=8, mem_latency=24)["warps_required"]
        for nw in w_counts:
            r_u = simulate_warp_execution(branch_prob=0.0, resident_warps=int(nw), mem_latency=24)
            r_d = simulate_warp_execution(branch_prob=0.5, resident_warps=int(nw), mem_latency=24)
            utils_uni.append(100.0 * r_u["littles_utilization"] * r_u["eta_warp"])
            utils_div.append(100.0 * r_d["littles_utilization"] * r_d["eta_warp"])

        ax_r, frame_r, fr_r = _make_plot_axes(
            self, center=(3.45, 0.40, 0.0), x_len=5.20, y_len=3.55,
            x_range=(1.0, 20.0, 4.0), y_range=(0.0, 108.0, 25.0),
            x_ticks=[(1, "1"), (5, "5"), (9, "9"), (13, "13"), (17, "17")],
            y_ticks=[(0, "0"), (25, "25"), (50, "50"), (75, "75"), (100, "100")],
        )
        xr_lab = MathTex(r"\text{Resident Warps per Core}", font_size=24, color=self.ink()).next_to(fr_r, DOWN, buff=0.12).set_x(frame_r.get_center()[0])
        yr_lab = MathTex(r"\text{Useful Lane Efficiency [\%]}", font_size=24, color=self.ink()).next_to(frame_r, UP, buff=0.10)

        c_uni = VMobject(color=ManimColor("#4ADE80"), stroke_width=4.0).set_points_as_corners(
            [ax_r.c2p(float(x), float(np.clip(y, 0.5, 104.0))) for x, y in zip(w_counts, utils_uni)])
        c_div = VMobject(color=self.accent_alt(), stroke_width=3.8).set_points_as_corners(
            [ax_r.c2p(float(x), float(np.clip(y, 0.5, 104.0))) for x, y in zip(w_counts, utils_div)])

        wreq_line = DashedLine(ax_r.c2p(float(w_req), 0.0), ax_r.c2p(float(w_req), 108.0), color=self.highlight(), stroke_width=2.0)
        wreq_lbl = MathTex(rf"W_{{\mathrm{{req}}}} = {w_req}", font_size=23, color=self.highlight()).move_to(ax_r.c2p(float(w_req) + 3.0, 16.0))

        leg_r = VGroup(
            _legend_entry(self, "Uniform Warp", ManimColor("#4ADE80"), 0.52),
            _legend_entry(self, "2-Way Branch Split", self.accent_alt(), 0.52),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to(ax_r.c2p(14.8, 76.0))

        # Bottom equation: eta_warp -> smoothly transformed on Beat 9 to Little's Law
        eq_warp = VGroup(
            MathTex(r"\eta_{\mathrm{warp}}", font_size=34, color=self.accent_alt()),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex(r"\frac{1}{N_p}\sum_{p=1}^{N_p} \frac{|M_p|}{32}", font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.24)

        eq_little = VGroup(
            MathTex(r"W_{\mathrm{req}}", font_size=36, color=self.highlight()),
            MathTex("=", font_size=36, color=self.ink()),
            MathTex(r"L_{\mathrm{mem}} \cdot R_{\mathrm{issue}}", font_size=36, color=ManimColor("#4ADE80")),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.26)

        # Beat 0 & 1: Headline + all 32 lanes active in lockstep
        self.play_for_beat(0, FadeIn(headline), FadeIn(warp_hdr), FadeIn(lanes), total_beats=11, frac=1.00)
        self.play_for_beat(1, Indicate(warp_hdr, color=self.accent()), total_beats=11, frac=1.00)

        # Beat 2 & 3: Branch split masks half the warp (Path A cyan active, Path B masked -> then swap!)
        self.play_for_beat(
            2,
            *[lanes[i].animate.set_fill(ManimColor("#222A38"), opacity=0.45) for i in range(16, 32)],
            FadeIn(branch_tag_a),
            total_beats=11, frac=1.00,
        )
        self.play_for_beat(
            3,
            *[lanes[i].animate.set_fill(ManimColor("#222A38"), opacity=0.45) for i in range(0, 16)],
            *[lanes[i].animate.set_fill(self.accent_alt(), opacity=0.90) for i in range(16, 32)],
            FadeIn(branch_tag_b),
            total_beats=11, frac=1.00,
        )

        # Beat 4 & 5: Write eta_warp + display combined 16 cyan Path A / 16 coral-red Path B split
        self.play_for_beat(
            4,
            Write(eq_warp),
            *[lanes[i].animate.set_fill(self.accent(), opacity=0.88) for i in range(0, 16)],
            total_beats=11, frac=1.00,
        )
        self.play_for_beat(5, Indicate(eq_warp[2], color=self.highlight()), total_beats=11, frac=1.00)

        # Beat 6 & 7: Briefly show uniform green warp when introducing uniform memory loads, then reveal axes
        self.play_for_beat(
            6,
            *[lanes[i].animate.set_fill(ManimColor("#4ADE80"), opacity=0.88) for i in range(32)],
            total_beats=11, frac=1.00,
        )
        self.play_for_beat(7, FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), total_beats=11, frac=1.00)

        # Beat 8: Plot linear uniform vs divergent curves + restore 16 cyan Path A / 16 coral-red Path B grid
        # so the hero state matches Pass 1 (Path A) & Pass 2 (Path B) 1-to-1!
        self.play_for_beat(
            8,
            Create(c_uni), Create(c_div), Create(wreq_line), FadeIn(wreq_lbl), FadeIn(leg_r),
            *[lanes[i].animate.set_fill(self.accent(), opacity=0.88) for i in range(0, 16)],
            *[lanes[i].animate.set_fill(self.accent_alt(), opacity=0.90) for i in range(16, 32)],
            total_beats=11, frac=1.00,
        )

        # Beat 9: Smoothly transform eq_warp -> Little's law equation
        self.play_for_beat(
            9, ReplacementTransform(eq_warp, eq_little),
            Indicate(c_uni, color=ManimColor("#4ADE80"), scale_factor=1.0),
            total_beats=11, frac=1.00,
        )

        # Beat 10: Smooth fade out into Scene 04
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(warp_hdr), FadeOut(lanes),
            FadeOut(branch_tag_a), FadeOut(branch_tag_b),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab),
            FadeOut(c_uni), FadeOut(c_div), FadeOut(wreq_line), FadeOut(wreq_lbl), FadeOut(leg_r),
            FadeOut(eq_little),
        )


# ---------------------------------------------------------------------------
# Scene 04: GPU Streaming Multiprocessor Occupancy & Workspace Caps (11 beats)
# ---------------------------------------------------------------------------

class GpuSmOccupancyScene(SciVidScene):
    scene_id = "s04_gpu_sm_occupancy_scheduling"
    default_duration_s = 82.0

    def construct(self):
        from manim import (
            Create, Dot, DOWN, FadeIn, FadeOut, Indicate, ManimColor,
            MathTex, MoveAlongPath, ReplacementTransform, RIGHT, Square, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Registers and scratchpad memory cap active GPU warps")
        headline.to_edge(UP, buff=0.34)

        sw = occupancy_sweeps(threads_per_block=256)

        # Left framed 4-spine plot: Exact integer r (16..160) vertical stair-step cliffs
        ax_l, frame_l, fr_l = _make_plot_axes(
            self, center=(-3.35, 0.90, 0.0), x_len=5.05, y_len=2.80,
            x_range=(16.0, 160.0, 48.0), y_range=(0.0, 108.0, 25.0),
            x_ticks=[(16, "16"), (64, "64"), (112, "112"), (160, "160")],
            y_ticks=[(0, "0"), (25, "25"), (50, "50"), (75, "75"), (100, "100")],
        )
        xl_lab = MathTex(r"\text{Registers per Thread } r", font_size=23, color=self.ink()).next_to(fr_l, DOWN, buff=0.10).set_x(frame_l.get_center()[0])
        yl_lab = MathTex(r"\text{SM Occupancy [\%]}", font_size=23, color=self.ink()).next_to(frame_l, UP, buff=0.10)
        reg_pts = _step_curve_points(ax_l, sw["regs"], 100.0 * sw["occ_regs"], y_lo=0.5, y_hi=104.0)
        c_reg = VMobject(color=self.accent(), stroke_width=4.0).set_points_as_corners(reg_pts)
        reg_dot = Dot(reg_pts[0], radius=0.095, color=self.accent_alt())

        # Right framed 4-spine plot: Exact 1 KB step s_b (0..228) vertical stair-step cliffs
        ax_r, frame_r, fr_r = _make_plot_axes(
            self, center=(3.48, 0.90, 0.0), x_len=5.05, y_len=2.80,
            x_range=(0.0, 228.0, 64.0), y_range=(0.0, 108.0, 25.0),
            x_ticks=[(0, "0"), (64, "64"), (128, "128"), (192, "192")],
            y_ticks=[(0, "0"), (25, "25"), (50, "50"), (75, "75"), (100, "100")],
        )
        xr_lab = MathTex(r"\text{Shared Memory } s_b\;\text{[KB/block]}", font_size=23, color=self.ink()).next_to(fr_r, DOWN, buff=0.10).set_x(frame_r.get_center()[0])
        yr_lab = MathTex(r"\text{SM Occupancy [\%]}", font_size=23, color=self.ink()).next_to(frame_r, UP, buff=0.10)
        smem_pts = _step_curve_points(ax_r, sw["smems_kb"], 100.0 * sw["occ_smem"], y_lo=0.5, y_hi=104.0)
        c_smem = VMobject(color=self.highlight(), stroke_width=4.0).set_points_as_corners(smem_pts)
        smem_dot = Dot(smem_pts[0], radius=0.095, color=self.accent_alt())

        # Compact 64-slot SM warp strip cleanly below both x-axis labels
        slot_grp = VGroup()
        for idx in range(64):
            row = idx // 32
            col = idx % 32
            filled = idx < 48  # 75% balanced occupancy example
            sq = Square(
                side_length=0.20,
                fill_color=ManimColor("#4ADE80") if filled else ManimColor("#1D2636"),
                fill_opacity=0.88 if filled else 0.55,
                stroke_color=self.ink(), stroke_width=0.7,
            ).move_to([-5.95 + col * 0.24, -1.82 - row * 0.24, 0.0])
            slot_grp.add(sq)
        slot_lbl = MathTex(r"48 / 64\;\text{Warp Slots Active (75\%)}", font_size=23, color=ManimColor("#4ADE80")).next_to(slot_grp, RIGHT, buff=0.28)

        # Bottom equations: smooth ReplacementTransform from B_SM to Occ (zero 2 s blank void!)
        eq_bsm = VGroup(
            MathTex(r"B_{\mathrm{SM}}", font_size=30, color=self.accent()),
            MathTex("=", font_size=30, color=self.ink()),
            MathTex(
                r"\min\!\left(\left\lfloor\frac{R}{r T_b}\right\rfloor,\;\left\lfloor\frac{S}{s_b}\right\rfloor,\;\left\lfloor\frac{W_{\max}}{\lceil T_b / 32\rceil}\right\rfloor,\; B_{\max}\right)",
                font_size=29, color=self.highlight(),
            ),
        ).arrange(RIGHT, buff=0.18).to_edge(DOWN, buff=0.18)

        eq_occ = VGroup(
            MathTex(r"\mathrm{Occ}", font_size=33, color=ManimColor("#4ADE80")),
            MathTex("=", font_size=33, color=self.ink()),
            MathTex(r"\frac{B_{\mathrm{SM}}\lceil T_b / 32\rceil}{W_{\max}}", font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.18)

        # Beat 0 & 1: Headline + both framed SM budget plots with numeric ticks
        self.play_for_beat(0, FadeIn(headline), total_beats=11, frac=1.00)
        self.play_for_beat(1, FadeIn(fr_l), FadeIn(xl_lab), FadeIn(yl_lab), FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), total_beats=11, frac=1.00)

        # Beat 2 & 3: Write B_SM hardware ceiling equation & highlight
        self.play_for_beat(2, Write(eq_bsm), total_beats=11, frac=1.00)
        self.play_for_beat(3, Indicate(eq_bsm[2], color=self.highlight()), total_beats=11, frac=1.00)

        # Beat 4: Smooth ReplacementTransform from B_SM -> Occ (zero blank void!)
        self.play_for_beat(4, ReplacementTransform(eq_bsm, eq_occ), total_beats=11, frac=1.00)

        # Beat 5 & 6: Plot register staircase + animate glowing tracking dot walking down r = 16 -> 160 cliffs
        self.play_for_beat(5, Create(c_reg), FadeIn(reg_dot), total_beats=11, frac=0.45, max_anim_s=2.4)
        self.play_for_beat(5, MoveAlongPath(reg_dot, c_reg), total_beats=11, frac=1.00, max_anim_s=4.0)
        reg_dot.move_to(reg_pts[0])
        self.play_for_beat(6, MoveAlongPath(reg_dot, c_reg), total_beats=11, frac=1.00, max_anim_s=5.5)

        # Beat 7: Plot shared memory staircase + walk tracking dot down s_b = 0 -> 228 KB cliffs
        self.play_for_beat(7, Create(c_smem), FadeIn(smem_dot), total_beats=11, frac=0.35, max_anim_s=2.0)
        self.play_for_beat(7, MoveAlongPath(smem_dot, c_smem), total_beats=11, frac=1.00, max_anim_s=4.2)

        # Beat 8 & 9: Reveal 64-warp slot strip & highlight balanced occupancy
        self.play_for_beat(8, FadeIn(slot_grp), FadeIn(slot_lbl), total_beats=11, frac=1.00)
        self.play_for_beat(9, Indicate(slot_lbl, color=ManimColor("#4ADE80")), total_beats=11, frac=1.00)

        # Beat 10: Smooth fade out into Scene 05 (3D TPU Systolic Array)
        self.fade_out_at_end(
            FadeOut(headline),
            FadeOut(fr_l), FadeOut(xl_lab), FadeOut(yl_lab), FadeOut(c_reg), FadeOut(reg_dot),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab), FadeOut(c_smem), FadeOut(smem_dot),
            FadeOut(slot_grp), FadeOut(slot_lbl), FadeOut(eq_occ),
        )


# ---------------------------------------------------------------------------
# Scene 05: 3D TPU Systolic Array Wave & GPU Tensor Core Tile Comparison (12 beats)
# ---------------------------------------------------------------------------

class TpuSystolicArray3DScene(SciVid3DScene):
    scene_id = "s05_tpu_systolic_array_3d"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            Axes, DEGREES, DOWN, FadeIn, FadeOut, Indicate, Line, LineJointType,
            ManimColor, MathTex, RIGHT, UP, VGroup, VMobject,
        )

        # Open 3/4 face-on orientation (theta=-72 deg vs -90 deg face-on to x-z plane) so all 16
        # MAC prisms, input arrows A, and output arrows C stay clearly visible through +/-14 deg sway.
        self.set_camera_orientation(phi=68 * DEGREES, theta=-72 * DEGREES)
        rot0 = self.camera.get_rotation_matrix()

        headline = self.make_text("Systolic grids pass data neighbor-to-neighbor in lockstep")
        headline.to_edge(UP, buff=0.34)

        cube_center = rot0.T @ np.array([-2.95, 0.14, 0.0])
        cx, cy, cz = float(cube_center[0]), float(cube_center[1]), float(cube_center[2])
        side = 2.80
        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.45)

        sway = LocalSway3DController(center=cube_center, max_deg=14.0, omega=0.40)
        self._ambient_active = True
        self.add_updater(sway.update)

        # Real 4x4 weight-stationary systolic matmul simulation (T = 2N + M - 1 including drain latch)
        sys_sim = simulate_systolic_array(n=4, m=6, bytes_per_elem=2)
        N = sys_sim["N"]
        step = 0.50
        x0 = cx - 0.5 * (N - 1) * step
        z0 = cz + 0.5 * (N - 1) * step

        # Build 4x4 3D PE tile blocks inside the 1:1:1 cube
        pe_blocks = {}
        pe_grp = VGroup()
        for r in range(N):
            for c in range(N):
                bx = x0 + c * step
                bz = z0 - r * step
                blk = _make_prism_3d(
                    center=(bx, cy, bz), dx=0.35, dy=0.38, dz=0.35,
                    fill_color="#1D334D", fill_opacity=0.86, stroke_color="#58C4DD", stroke_width=1.0,
                )
                pe_blocks[(r, c)] = blk
                pe_grp.add(blk)

        # Pure-vector 3D input arrows (A flowing left->right) & output arrows (C flowing top->down)
        in_arrows = VGroup()
        out_arrows = VGroup()
        for r in range(N):
            bz = z0 - r * step
            in_arrows.add(_vec_arrow3d([x0 - 0.58, cy, bz], [x0 - 0.24, cy, bz], color=self.accent(), stroke_width=3.6, tip_len=0.14, tip_r=0.05))
        for c in range(N):
            bx = x0 + c * step
            out_arrows.add(_vec_arrow3d([bx, cy, z0 - (N - 1) * step - 0.24], [bx, cy, z0 - (N - 1) * step - 0.58], color=self.highlight(), stroke_width=3.6, tip_len=0.14, tip_r=0.05))

        # Place crisp 2D fixed-in-frame A, W, C labels strictly OUTSIDE the full +/-15 deg projected cube envelope
        # so they never touch or hide behind any wireframe edge, MAC prism, or arrow.
        half_s = 0.5 * side
        corners = [
            np.array([cx + sx * half_s, cy + sy * half_s, cz + sz * half_s])
            for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)
        ]
        xs_p, ys_p = [], []
        for deg in (-15.0, 0.0, 15.0):
            rad = math.radians(deg)
            ca, sa = math.cos(rad), math.sin(rad)
            rz_mat = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
            for pt in corners:
                rp = cube_center + rz_mat @ (pt - cube_center)
                p2d = self.camera.project_points(np.array([rp]))[0]
                xs_p.append(float(p2d[0]))
                ys_p.append(float(p2d[1]))
        cube_xmin = min(xs_p)
        cube_ymin, cube_ymax = min(ys_p), max(ys_p)

        lbl_a = MathTex("A", font_size=28, color=self.accent()).move_to([cube_xmin - 0.38, 0.14, 0.0])
        lbl_w = MathTex("W", font_size=28, color=ManimColor("#4ADE80")).move_to([-2.95, min(cube_ymax + 0.30, 2.52), 0.0])
        lbl_c = MathTex("C", font_size=28, color=self.highlight()).move_to([-2.95, max(cube_ymin - 0.30, -2.18), 0.0])

        def wave_anims(cycle_idx):
            mask = sys_sim["snapshots"][cycle_idx]["active_mask"]
            anims = []
            for r in range(N):
                for c in range(N):
                    col = ManimColor("#4ADE80") if mask[r, c] else ManimColor("#1D334D")
                    anims.append(pe_blocks[(r, c)].animate.set_fill(col, opacity=0.88))
            return anims

        # Right fixed-in-frame HUD: Equations + GPU 16x16 vs TPU 128x128 exact integer tile padding plot
        eq_mm = VGroup(
            MathTex(r"C_{ij}", font_size=36, color=self.highlight()),
            MathTex("=", font_size=36, color=self.ink()),
            MathTex(r"\sum_{k=1}^{K} A_{ik} B_{kj}", font_size=36, color=self.accent()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.26)

        eq_reuse = MathTex(
            r"I_{\mathrm{MXU}} = \frac{N}{b}, \qquad T = 2N + M - 1",
            font_size=34, color=ManimColor("#4ADE80"),
        ).to_edge(DOWN, buff=0.26)

        # Right-side framed 4-spine tile padding efficiency plot (all 369 integers M=16..384 + LaTeX ticks!)
        tp = tile_padding_comparison()
        ax_r = Axes(
            x_range=[16.0, 384.0, 128.0], y_range=[0.0, 108.0, 25.0],
            x_length=4.75, y_length=2.85,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False},
        ).move_to([3.70, 0.55, 0.0])
        fr_r = _frame_axes(self, ax_r, (16.0, 384.0), (0.0, 108.0), 2.0)
        tick_marks_r, tick_labels_r = _make_tick_groups(
            self, ax_r, (16.0, 384.0, 128.0), (0.0, 108.0, 25.0),
            x_ticks=[(16, "16"), (128, "128"), (256, "256"), (384, "384")],
            y_ticks=[(0, "0"), (25, "25"), (50, "50"), (75, "75"), (100, "100")],
            tick_font_size=18,
        )
        xr_lab = MathTex(r"\text{Matrix Size } M", font_size=23, color=self.ink()).next_to(tick_labels_r, DOWN, buff=0.10).set_x(fr_r.get_center()[0])
        yr_lab = MathTex(r"\text{Tile Efficiency [\%]}", font_size=24, color=self.ink()).next_to(fr_r, UP, buff=0.10)

        c_gpu = VMobject(color=self.accent(), stroke_width=2.8, joint_type=LineJointType.ROUND).set_points_as_corners(
            [ax_r.c2p(float(d), float(np.clip(100.0 * e, 1.0, 100.0))) for d, e in zip(tp["dims"], tp["eff_gpu_16"])])
        c_tpu = VMobject(color=self.accent_alt(), stroke_width=3.6, joint_type=LineJointType.ROUND).set_points_as_corners(
            [ax_r.c2p(float(d), float(np.clip(100.0 * e, 1.0, 100.0))) for d, e in zip(tp["dims"], tp["eff_tpu_128"])])

        sw_gpu = Line([1.65, -2.02, 0.0], [2.10, -2.02, 0.0], color=self.accent(), stroke_width=4.4)
        tx_gpu = MathTex(r"\text{GPU } 16\times 16", font_size=22, color=self.accent()).next_to(sw_gpu, RIGHT, buff=0.12)
        sw_tpu = Line([3.85, -2.02, 0.0], [4.30, -2.02, 0.0], color=self.accent_alt(), stroke_width=4.4)
        tx_tpu = MathTex(r"\text{TPU } 128\times 128", font_size=22, color=self.accent_alt()).next_to(sw_tpu, RIGHT, buff=0.12)

        # Right-top systolic phase info (shown during beats 0..8 before tile plot on beat 9)
        sys_hdr = MathTex(r"\text{Weight-Stationary } 4\times 4\;\text{MXU}", font_size=27, color=self.highlight()).move_to([3.55, 1.55, 0.0])
        sw_a = Line([1.85, 0.85, 0.0], [2.30, 0.85, 0.0], color=self.accent(), stroke_width=4.4)
        tx_a = MathTex(r"\text{Inputs } A_{ik} \text{ flow right}", font_size=25, color=self.accent()).next_to(sw_a, RIGHT, buff=0.14)
        sw_c = Line([1.85, 0.20, 0.0], [2.30, 0.20, 0.0], color=self.highlight(), stroke_width=4.4)
        tx_c = MathTex(r"\text{Sums } C_{ij} \text{ flow down}", font_size=25, color=self.highlight()).next_to(sw_c, RIGHT, buff=0.14)
        sw_w = Line([1.85, -0.45, 0.0], [2.30, -0.45, 0.0], color=ManimColor("#4ADE80"), stroke_width=4.4)
        tx_w = MathTex(r"\text{Active Diagonal Wave}", font_size=25, color=ManimColor("#4ADE80")).next_to(sw_w, RIGHT, buff=0.14)

        stroke_hud_a = [sw_a, sw_c, sw_w]
        text_hud_a = [sys_hdr, tx_a, tx_c, tx_w]
        stroke_hud_b = [fr_r, tick_marks_r, c_gpu, c_tpu, sw_gpu, sw_tpu]
        text_hud_b = [tick_labels_r, xr_lab, yr_lab, tx_gpu, tx_tpu]

        all_stroke = stroke_hud_a + stroke_hud_b
        all_text = [headline, eq_mm, eq_reuse, lbl_a, lbl_w, lbl_c] + text_hud_a + text_hud_b
        self.add_fixed_in_frame_mobjects(*all_stroke, *all_text)
        for m in all_stroke:
            m.set_fill(opacity=0.0)
            m.set_stroke(opacity=0.0)
        for m in all_text:
            m.set_opacity(0.0)

        # Beat 0 & 1: Headline + 1:1:1 cube + 3D systolic block grid + W label + C_ij formula
        sway.begin_anim(cube, pe_grp)
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(cube), FadeIn(pe_grp), lbl_w.animate.set_opacity(1.0), total_beats=12, frac=0.26, max_anim_s=None)
        sway.end_anim(cube, pe_grp, keep=True)
        self.play_for_beat(0, total_beats=12, frac=1.00)
        self.play_for_beat(1, eq_mm.animate.set_opacity(1.0), sys_hdr.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 2 & 3: Input arrows A_ik (+ A label) & partial-sum arrows C_ij (+ C label)
        sway.align_to_current(in_arrows)
        sway.begin_anim(in_arrows)
        self.play_for_beat(
            2, FadeIn(in_arrows), lbl_a.animate.set_opacity(1.0),
            sw_a.animate.set_stroke(opacity=1.0), tx_a.animate.set_opacity(1.0),
            total_beats=12, frac=0.26, max_anim_s=None,
        )
        sway.end_anim(in_arrows, keep=True)
        self.play_for_beat(2, total_beats=12, frac=1.00)

        sway.align_to_current(out_arrows)
        sway.begin_anim(out_arrows)
        self.play_for_beat(
            3, FadeIn(out_arrows), lbl_c.animate.set_opacity(1.0),
            sw_c.animate.set_stroke(opacity=1.0), tx_c.animate.set_opacity(1.0),
            total_beats=12, frac=0.26, max_anim_s=None,
        )
        sway.end_anim(out_arrows, keep=True)
        self.play_for_beat(3, total_beats=12, frac=1.00)

        # Beat 4 & 5: Diagonal systolic wave marching across 3D blocks (cycles 2 & 5)
        sway.begin_anim(pe_grp)
        self.play_for_beat(4, *wave_anims(2), sw_w.animate.set_stroke(opacity=1.0), tx_w.animate.set_opacity(1.0), total_beats=12, frac=0.26, max_anim_s=None)
        sway.end_anim(pe_grp, keep=True)
        self.play_for_beat(4, total_beats=12, frac=1.00)

        sway.begin_anim(pe_grp)
        self.play_for_beat(5, *wave_anims(5), total_beats=12, frac=0.26, max_anim_s=None)
        sway.end_anim(pe_grp, keep=True)
        self.play_for_beat(5, total_beats=12, frac=1.00)

        # Beat 6: Cleanly swap bottom formula at frac=0.25 -> I_MXU = N/b and T = 2N + M - 1 + advance wave
        self.play_for_beat(6, eq_mm.animate.set_opacity(0.0), total_beats=12, frac=0.22, max_anim_s=None)
        sway.begin_anim(pe_grp)
        self.play_for_beat(6, eq_reuse.animate.set_opacity(1.0), *wave_anims(7), total_beats=12, frac=0.50, max_anim_s=None)
        sway.end_anim(pe_grp, keep=True)
        self.play_for_beat(6, total_beats=12, frac=1.00)

        # Beat 7 & 8: Continuous 3D sway while advancing diagonal wave (cycle 9)
        self.play_for_beat(7, Indicate(eq_reuse, color=ManimColor("#4ADE80")), total_beats=12, frac=1.00)
        sway.begin_anim(pe_grp)
        self.play_for_beat(8, *wave_anims(9), total_beats=12, frac=0.28, max_anim_s=None)
        sway.end_anim(pe_grp, keep=True)
        self.play_for_beat(8, total_beats=12, frac=1.00)

        # Beat 9: Swap right HUD cleanly (fade out HUD A -> reveal exact integer GPU 16x16 vs TPU 128x128 tile chart!)
        self.play_for_beat(
            9,
            *[m.animate.set_stroke(opacity=0.0) for m in stroke_hud_a],
            *[m.animate.set_opacity(0.0) for m in text_hud_a],
            total_beats=12, frac=0.22, max_anim_s=None,
        )
        self.play_for_beat(
            9,
            fr_r.animate.set_stroke(opacity=1.0), tick_marks_r.animate.set_stroke(opacity=1.0),
            tick_labels_r.animate.set_opacity(1.0),
            xr_lab.animate.set_opacity(1.0), yr_lab.animate.set_opacity(1.0),
            c_gpu.animate.set_stroke(opacity=1.0), c_tpu.animate.set_stroke(opacity=1.0),
            sw_gpu.animate.set_stroke(opacity=1.0), tx_gpu.animate.set_opacity(1.0),
            sw_tpu.animate.set_stroke(opacity=1.0), tx_tpu.animate.set_opacity(1.0),
            total_beats=12, frac=1.00,
        )

        # Beat 10: Continuous 3D sway while highlighting tile tradeoff
        self.play_for_beat(10, Indicate(tx_tpu, color=self.accent_alt()), Indicate(tx_gpu, color=self.accent()), total_beats=12, frac=1.00)

        # Beat 11: Smooth sway up to and through fade out into Part II (Memory Ladder)
        t_end = self.cue_seconds() - 0.12
        hold_until = t_end - 0.75
        if hold_until > self._used_s + 0.05:
            self.play_to(hold_until)
        sway.begin_anim(cube, pe_grp, in_arrows, out_arrows)
        self.fade_out_at_end(
            FadeOut(cube), FadeOut(pe_grp), FadeOut(in_arrows), FadeOut(out_arrows),
            lbl_a.animate.set_opacity(0.0), lbl_w.animate.set_opacity(0.0), lbl_c.animate.set_opacity(0.0),
            *[m.animate.set_stroke(opacity=0.0) for m in stroke_hud_b],
            headline.animate.set_opacity(0.0),
            eq_reuse.animate.set_opacity(0.0),
            *[m.animate.set_opacity(0.0) for m in text_hud_b],
        )
        sway.end_anim(cube, pe_grp, in_arrows, out_arrows, keep=False)
