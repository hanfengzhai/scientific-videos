"""Part I Manim scenes (s01 through s05): 3D Hidden-State Loop, Elman Vanilla RNN,
Unrolling Through Time, BPTT Spectral Radius & Vanishing/Runaway Gradients, and Norm Clipping."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from rnn_solvers import (
    _add_axis_ticks,
    _frame_axes,
    _heat_hex,
    _make_cube_wireframe,
    _make_plot_axes,
    _math_legend_entry,
    _smooth_sample_1d,
    _vec_arrow3d,
    compare_mlp_vs_rnn,
    compute_bptt_jacobian_norms,
    simulate_cliff_clipping,
    simulate_vanilla_rnn_1d,
    unroll_vanilla_rnn_trace,
)


# ---------------------------------------------------------------------------
# Scene 01: Sequence Modeling & 3D Hidden-State Loop in 1:1:1 Cube (12 beats)
# ---------------------------------------------------------------------------

class SequenceHiddenState3DScene(SciVid3DScene):
    scene_id = "s01_sequence_hidden_state_3d"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            Axes, DashedLine, DashedVMobject, DEGREES, Dot, Dot3D, DOWN,
            FadeOut, Indicate, Line, ManimColor, MathTex, OUT, RIGHT, UP,
            UpdateFromAlphaFunc, VGroup, VMobject,
        )

        # Keep camera orientation and frame_center strictly fixed; orbit cube in place via local-axis updater
        self.set_camera_orientation(phi=58 * DEGREES, theta=-52 * DEGREES)

        headline = self.make_text("Hidden memory turns order into clear predictions")
        headline.to_edge(UP, buff=0.34)

        sim = compare_mlp_vs_rnn(n_steps=40, signal="oscillator")
        h_hist = sim["h_hist"]
        pa, pb = sim["ambig_pair"]

        # Exact 1:1:1 wireframe hidden-state cube pinned cleanly at screen-left (-2.95, 0.05) well clear of right plot
        rot0 = self.camera.generate_rotation_matrix()
        cube_center = rot0.T @ np.array([-2.95, 0.05, 0.0])
        cx, cy, cz = float(cube_center[0]), float(cube_center[1]), float(cube_center[2])
        side = 2.85
        half = 0.5 * side
        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.4)

        # Normalize 3D hidden-state coordinates (h_1, h_2, h_3) strictly inside cube
        h3 = h_hist[:, :3]
        h_max = max(0.35, float(np.max(np.abs(h3))))
        scale_h = 0.78 * half / h_max

        def to_cube(vec3):
            return cube_center + np.asarray(vec3, dtype=float) * scale_h

        # Pure-vector 3D axis arrows inside cube
        ax_x = _vec_arrow3d(cube_center - np.array([half * 0.80, 0.0, 0.0]), cube_center + np.array([half * 0.85, 0.0, 0.0]),
                            color="#5A6F8E", stroke_width=2.0, tip_len=0.14, tip_r=0.05)
        ax_y = _vec_arrow3d(cube_center - np.array([0.0, half * 0.80, 0.0]), cube_center + np.array([0.0, half * 0.85, 0.0]),
                            color="#5A6F8E", stroke_width=2.0, tip_len=0.14, tip_r=0.05)
        ax_z = _vec_arrow3d(cube_center - np.array([0.0, 0.0, half * 0.80]), cube_center + np.array([0.0, 0.0, half * 0.85]),
                            color="#5A6F8E", stroke_width=2.0, tip_len=0.14, tip_r=0.05)
        cube_axes = VGroup(ax_x, ax_y, ax_z)

        # Densely interpolated 3D hidden-state path traced smoothly across 40 steps
        t_src = sim["t"]
        _, h3_x = _smooth_sample_1d(t_src, h3[:, 0], n_dense=200)
        _, h3_y = _smooth_sample_1d(t_src, h3[:, 1], n_dense=200)
        _, h3_z = _smooth_sample_1d(t_src, h3[:, 2], n_dense=200)
        loop_pts = [to_cube([h3_x[k], h3_y[k], h3_z[k]]) for k in range(len(h3_x))]
        state_loop = VMobject(color=ManimColor("#4ADE80"), stroke_width=4.6)
        state_loop.set_points_as_corners(loop_pts)
        base_loop = state_loop.copy()

        # Two ambiguous input steps (same x_t, opposite velocity) separated far apart in 3D state space
        pt_a = to_cube(h3[pa])
        pt_b = to_cube(h3[pb])
        dot_a = Dot3D(point=pt_a, radius=0.10, color=self.highlight(), resolution=(3, 4)).set_shade_in_3d(False)
        dot_b = Dot3D(point=pt_b, radius=0.10, color=self.accent_alt(), resolution=(3, 4)).set_shade_in_3d(False)
        sep_arr = _vec_arrow3d(pt_a, pt_b, color=self.accent(), stroke_width=3.6, tip_len=0.16, tip_r=0.055)

        # Fixed-in-frame right HUD: smooth densely-sampled wave prediction comparison (True vs MLP vs RNN)
        ax_r = Axes(
            x_range=[0.0, 40.0, 20.0], y_range=[-1.25, 1.25, 1.0],
            x_length=5.15, y_length=2.80,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False},
        ).move_to([3.55, 0.96, 0.0])
        fr_r = _frame_axes(self, ax_r, (0.0, 40.0), (-1.25, 1.25), 2.0)
        tk_r_s, tk_r_l = _add_axis_ticks(self, ax_r, (0.0, 40.0), (-1.25, 1.25), x_ticks=(0, 20, 40), y_ticks=(-1, 0, 1), font_size=19)
        hdr_r = MathTex(r"\text{Next step } x_{t+1}: \;\text{MLP vs. RNN}", font_size=25, color=self.ink()).next_to(fr_r, UP, buff=0.10)
        xl_r = MathTex(r"t", font_size=24, color=self.ink()).move_to([fr_r.get_x(), fr_r.get_bottom()[1] - 0.50, 0.0])

        t_dense = np.linspace(0.0, 39.0, 320)
        y_true_d = np.sin(0.36 * (t_dense + 1.0) + 0.25)
        _, y_mlp_d = _smooth_sample_1d(t_src, sim["mlp_pred"], n_dense=320)
        _, y_rnn_d = _smooth_sample_1d(t_src, sim["rnn_pred"], n_dense=320)

        c_true = VMobject(color=self.ink(), stroke_width=2.6).set_points_as_corners(
            [ax_r.c2p(float(t), float(np.clip(v, -1.2, 1.2))) for t, v in zip(t_dense, y_true_d)])
        # Align yellow (falling) and red (rising) markers to the exact same y = 0.0 height on True x_{t+1}
        t_fall = (math.pi - 0.25) / 0.36 - 1.0
        t_rise = (2.0 * math.pi - 0.25) / 0.36 - 1.0
        p_a_2d = ax_r.c2p(t_fall, 0.0)
        p_b_2d = ax_r.c2p(t_rise, 0.0)
        dot_a_2d = Dot(point=p_a_2d, radius=0.075, color=self.highlight())
        dot_b_2d = Dot(point=p_b_2d, radius=0.075, color=self.accent_alt())
        tie_line = DashedLine(p_a_2d, p_b_2d, color=self.highlight(), stroke_width=1.8)
        c_mlp = DashedVMobject(
            VMobject(color=self.accent_alt(), stroke_width=3.2).set_points_as_corners(
                [ax_r.c2p(float(t), float(np.clip(v, -1.2, 1.2))) for t, v in zip(t_dense, y_mlp_d)]),
            num_dashes=32)
        c_rnn = VMobject(color=ManimColor("#4ADE80"), stroke_width=3.8).set_points_as_corners(
            [ax_r.c2p(float(t), float(np.clip(v, -1.2, 1.2))) for t, v in zip(t_dense, y_rnn_d)])

        # Legend swatches (stroked Lines separated strictly from text HUD)
        sw_true = Line([1.15, -1.42, 0.0], [1.60, -1.42, 0.0], color=self.ink(), stroke_width=3.6)
        tx_true = MathTex(r"\text{True } x_{t+1}", font_size=24, color=self.ink()).next_to(sw_true, RIGHT, buff=0.14)
        sw_mlp = Line([1.15, -1.86, 0.0], [1.60, -1.86, 0.0], color=self.accent_alt(), stroke_width=3.6)
        tx_mlp = MathTex(rf"\text{{MLP (RMSE }} {sim['mlp_rmse']:.2f})", font_size=24, color=self.accent_alt()).next_to(sw_mlp, RIGHT, buff=0.14)
        sw_rnn = Line([1.15, -2.30, 0.0], [1.60, -2.30, 0.0], color=ManimColor("#4ADE80"), stroke_width=4.0)
        tx_rnn = MathTex(rf"\text{{RNN (RMSE }} {sim['rnn_rmse']:.2f})", font_size=24, color=ManimColor("#4ADE80")).next_to(sw_rnn, RIGHT, buff=0.14)

        eq_core = VGroup(
            MathTex(r"h_t = g_{\theta}(x_t, h_{t-1}),", font_size=33, color=self.accent()),
            MathTex(r"\hat{y}_t = f_{\theta}(x_t, h_t)", font_size=33, color=self.highlight()),
        ).arrange(RIGHT, buff=0.32).to_edge(DOWN, buff=0.28)

        stroke_hud = [fr_r, tk_r_s, c_true, tie_line, c_mlp, c_rnn, sw_true, sw_mlp, sw_rnn]
        text_hud = [headline, hdr_r, tk_r_l, xl_r, dot_a_2d, dot_b_2d, tx_true, tx_mlp, tx_rnn, eq_core]
        self.add_fixed_in_frame_mobjects(*stroke_hud, *text_hud)
        for m in stroke_hud:
            m.set_fill(opacity=0.0)
            m.set_stroke(opacity=0.0)
        for m in text_hud:
            m.set_opacity(0.0)

        # Keep 3D cube + axes + markers + chord spinning continuously in place around cube_center
        for m in (cube, cube_axes, sep_arr):
            m.set_fill(opacity=0.0)
            m.set_stroke(opacity=0.0)
        dot_a.set_opacity(0.0)
        dot_b.set_opacity(0.0)

        world_grp = VGroup(cube, cube_axes, dot_a, dot_b, sep_arr)
        spin_state = [0.0]

        def _spin_3d(dt):
            da = -0.045 * float(dt)
            spin_state[0] += da
            world_grp.rotate(da, axis=OUT, about_point=cube_center)

        self.add(world_grp)
        self.add_updater(_spin_3d)
        self._ambient_active = True

        # Beat 0: Headline + 1:1:1 wireframe cube orbiting gently in place
        self.play_for_beat(
            0, headline.animate.set_opacity(1.0),
            UpdateFromAlphaFunc(cube, lambda m, a: m.set_stroke(opacity=a)),
            UpdateFromAlphaFunc(cube_axes, lambda m, a: m.set_stroke(opacity=a)),
            total_beats=12, frac=1.00)

        # Beat 1: Reveal right plot frame + ticks + true smooth wave
        self.play_for_beat(
            1, fr_r.animate.set_stroke(opacity=1.0), tk_r_s.animate.set_stroke(opacity=1.0),
            tk_r_l.animate.set_opacity(1.0), hdr_r.animate.set_opacity(1.0), xl_r.animate.set_opacity(1.0),
            c_true.animate.set_stroke(opacity=1.0), sw_true.animate.set_stroke(opacity=1.0), tx_true.animate.set_opacity(1.0),
            total_beats=12, frac=1.00)

        # Beat 2: Mark the two matching-height points on c_true with strictly horizontal dashed chord
        self.play_for_beat(
            2, dot_a_2d.animate.set_opacity(1.0), dot_b_2d.animate.set_opacity(1.0),
            tie_line.animate.set_stroke(opacity=1.0), total_beats=12, frac=1.00)

        # Beat 3: Draw memoryless MLP prediction and its legend entry together
        self.play_for_beat(
            3, c_mlp.animate.set_stroke(opacity=1.0), sw_mlp.animate.set_stroke(opacity=1.0),
            tx_mlp.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 4 & 5: Core recurrence equation h_t = g_theta(x_t, h_{t-1})
        self.play_for_beat(4, eq_core[0].animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(5, Indicate(eq_core[0], color=self.accent(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 6: Readout rule y_hat_t = f_theta(x_t, h_t)
        self.play_for_beat(6, eq_core[1].animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 7: Draw genuine 3D hidden-state loop in exact sync with cube spin angle
        def _grow_loop(mob, alpha):
            mob.pointwise_become_partial(base_loop, 0.0, max(1e-4, float(alpha)))
            mob.rotate(spin_state[0], axis=OUT, about_point=cube_center)

        self.add(state_loop)
        self.play_for_beat(7, UpdateFromAlphaFunc(state_loop, _grow_loop), total_beats=12, frac=0.25, max_anim_s=None)
        self.remove(state_loop)
        world_grp.add(state_loop)
        self.play_for_beat(7, total_beats=12, frac=1.00)

        # Beat 8: Highlight separated ambiguous states in 3D cube + chord arrow between them
        self.play_for_beat(
            8,
            UpdateFromAlphaFunc(dot_a, lambda m, a: m.set_opacity(a)),
            UpdateFromAlphaFunc(dot_b, lambda m, a: m.set_opacity(a)),
            UpdateFromAlphaFunc(sep_arr, lambda m, a: m.set_stroke(opacity=a)),
            total_beats=12, frac=1.00)

        # Beat 9: Stateful RNN curve nails the wave while 3D cube keeps orbiting continuously
        self.play_for_beat(
            9, c_rnn.animate.set_stroke(opacity=1.0), sw_rnn.animate.set_stroke(opacity=1.0), tx_rnn.animate.set_opacity(1.0),
            total_beats=12, frac=1.00)

        # Beat 10: Highlight O(1) fixed-size memory equation while cube orbits continuously
        self.play_for_beat(10, Indicate(eq_core, color=self.highlight(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Scene 02 while keeping continuous 3D rotation active
        self.fade_out_at_end(
            UpdateFromAlphaFunc(cube, lambda m, a: m.set_stroke(opacity=1.0 - a)),
            UpdateFromAlphaFunc(cube_axes, lambda m, a: m.set_stroke(opacity=1.0 - a)),
            UpdateFromAlphaFunc(state_loop, lambda m, a: m.set_stroke(opacity=1.0 - a)),
            UpdateFromAlphaFunc(sep_arr, lambda m, a: m.set_stroke(opacity=1.0 - a)),
            UpdateFromAlphaFunc(dot_a, lambda m, a: m.set_opacity(1.0 - a)),
            UpdateFromAlphaFunc(dot_b, lambda m, a: m.set_opacity(1.0 - a)),
            *[m.animate.set_stroke(opacity=0.0) for m in stroke_hud],
            *[m.animate.set_opacity(0.0) for m in text_hud])


# ---------------------------------------------------------------------------
# Scene 02: Vanilla RNN Recurrence & Shared Weights (11 beats)
# ---------------------------------------------------------------------------

class VanillaRnnRecurrenceScene(SciVidScene):
    scene_id = "s02_vanilla_rnn_recurrence"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Arrow, Create, CurvedArrow, DashedLine, DashedVMobject, DOWN, FadeIn,
            FadeOut, Indicate, LEFT, ManimColor, MathTex, RIGHT, RoundedRectangle,
            UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("One self-loop blends past state with new input")
        headline.to_edge(UP, buff=0.34)

        # Left side: Compact Elman cell schematic with self-loop W_h
        cell_box = RoundedRectangle(
            corner_radius=0.14, width=3.15, height=1.25,
            fill_color=ManimColor("#161E2E"), fill_opacity=0.95,
            stroke_color=self.accent(), stroke_width=2.4).move_to([-3.65, 0.35, 0.0])
        cell_lbl = MathTex(r"\tanh(W_h h_{t-1} + W_x x_t + b)", font_size=23, color=self.ink()).move_to(cell_box.get_center())
        loop_arr = CurvedArrow(
            cell_box.get_top() + RIGHT * 0.90, cell_box.get_top() + LEFT * 0.90,
            angle=1.55, color=self.accent_alt(), stroke_width=3.2)
        wh_lbl = MathTex(r"W_h", font_size=28, color=self.accent_alt()).next_to(loop_arr, UP, buff=0.08)

        in_arr = Arrow([-3.65, -1.45, 0.0], [-3.65, -0.30, 0.0], buff=0.04, color=self.accent(), stroke_width=3.0)
        in_lbl = MathTex(r"x_t \;(W_x)", font_size=26, color=self.accent()).next_to(in_arr, DOWN, buff=0.08)

        out_arr = Arrow([-2.05, 0.35, 0.0], [-0.95, 0.35, 0.0], buff=0.04, color=ManimColor("#4ADE80"), stroke_width=3.0)
        out_lbl = MathTex(r"h_t \to \hat{y}_t", font_size=26, color=ManimColor("#4ADE80")).next_to(out_arr, UP, buff=0.08)

        cell_grp = VGroup(cell_box, cell_lbl, loop_arr, wh_lbl, in_arr, in_lbl, out_arr, out_lbl)

        # Right side: Real 1D Elman simulation curves for 3 regimes of W_h
        sim_fade = simulate_vanilla_rnn_1d(wh=0.85, wx=0.70, n_steps=32, input_kind="pulse")
        sim_flip = simulate_vanilla_rnn_1d(wh=-0.85, wx=0.70, n_steps=32, input_kind="pulse")
        sim_latch = simulate_vanilla_rnn_1d(wh=1.35, wx=0.70, n_steps=32, input_kind="pulse")

        ax_r, _, fr_r = _make_plot_axes(
            self, center=(3.15, 0.38, 0.0), x_len=5.85, y_len=3.65,
            x_range=(0.0, 32.0, 8.0), y_range=(-1.18, 1.18, 0.5))
        xr_lab = MathTex(r"t", font_size=26, color=self.ink()).next_to(fr_r, DOWN, buff=0.08)
        yr_lab = MathTex(r"h_t,\; x_t", font_size=26, color=self.ink()).next_to(fr_r, UP, buff=0.10)
        z_line = DashedLine(ax_r.c2p(0.0, 0.0), ax_r.c2p(32.0, 0.0), color=ManimColor("#5B6E8B"), stroke_width=1.5)

        def trace_curve(ts, vals, col, sw=3.6):
            return VMobject(color=col, stroke_width=sw).set_points_as_corners(
                [ax_r.c2p(float(t), float(np.clip(v, -1.14, 1.14))) for t, v in zip(ts, vals)])

        c_in = DashedVMobject(trace_curve(sim_fade["t"], sim_fade["x"], self.accent(), 2.6), num_dashes=28)
        c_fade = trace_curve(sim_fade["t"], sim_fade["h"], ManimColor("#4ADE80"), 3.8)
        c_flip = trace_curve(sim_flip["t"], sim_flip["h"], self.highlight(), 3.2)
        c_latch = trace_curve(sim_latch["t"], sim_latch["h"], self.accent_alt(), 3.6)

        l0 = _math_legend_entry(self, r"x_t\;\text{(input)}", self.accent(), font_size=21)
        l1 = _math_legend_entry(self, r"W_h = 0.85", ManimColor("#4ADE80"), font_size=21)
        l2 = _math_legend_entry(self, r"W_h = -0.85", self.highlight(), font_size=21)
        l3 = _math_legend_entry(self, r"W_h = 1.35", self.accent_alt(), font_size=21)
        l1.next_to(l0, RIGHT, buff=0.55)
        l2.next_to(l0, DOWN, buff=0.14).align_to(l0, LEFT)
        l3.align_to(l1, LEFT).set_y(l2.get_y())
        leg_r = VGroup(l0, l1, l2, l3).next_to(xr_lab, DOWN, buff=0.18)
        leg_r.shift(RIGHT * (fr_r.get_x() - leg_r.get_x()))

        eq_state = VGroup(
            MathTex(r"h_t", font_size=34, color=ManimColor("#4ADE80")),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex(r"\tanh(W_h h_{t-1} + W_x x_t + b),", font_size=34, color=self.ink()),
        ).arrange(RIGHT, buff=0.18)
        eq_readout = MathTex(r"\hat{y}_t = W_y h_t + b_y", font_size=34, color=self.ink())
        eq_rnn = VGroup(eq_state, eq_readout).arrange(RIGHT, buff=0.42).to_edge(DOWN, buff=0.26)

        # Beat 0: Headline + Elman recurrence cell block & equation immediately (zero blank body gap)
        self.play_for_beat(0, FadeIn(headline), FadeIn(cell_box), FadeIn(cell_lbl), Write(eq_rnn), total_beats=11, frac=1.00)

        # Beat 1: Animate W_h self-loop and incoming x_t (W_x) directly onto the cell
        self.play_for_beat(1, FadeIn(loop_arr), FadeIn(wh_lbl), FadeIn(in_arr), FadeIn(in_lbl), total_beats=11, frac=1.00)

        # Beat 2: Highlight tanh bounding inside cell and bottom equation
        self.play_for_beat(2, Indicate(cell_lbl, color=self.accent(), scale_factor=1.0), Indicate(eq_state[2], color=self.accent(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 3: Draw readout arrow h_t -> y_hat_t and highlight readout rule
        self.play_for_beat(3, FadeIn(out_arr), FadeIn(out_lbl), Indicate(eq_readout, color=ManimColor("#4ADE80"), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 4: Pulse the red W_h self-loop carrying memory back into the hidden node
        self.play_for_beat(4, Indicate(loop_arr, color=self.accent_alt(), scale_factor=1.0), Indicate(wh_lbl, color=self.accent_alt(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 5: Reveal right plot frame + input pulse x_t
        self.play_for_beat(5, FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), Create(z_line), Create(c_in), FadeIn(leg_r[0]), total_beats=11, frac=1.00)

        # Beat 6: Fading memory W_h = 0.85
        self.play_for_beat(6, Create(c_fade), FadeIn(leg_r[1]), total_beats=11, frac=1.00)

        # Beat 7: Alternating sign flips W_h = -0.85
        self.play_for_beat(7, Create(c_flip), FadeIn(leg_r[2]), total_beats=11, frac=1.00)

        # Beat 8: Latched saturation W_h = 1.35
        self.play_for_beat(8, Create(c_latch), FadeIn(leg_r[3]), total_beats=11, frac=1.00)

        # Beat 9: Highlight W_h self-loop controlling all three regimes
        self.play_for_beat(9, Indicate(wh_lbl, color=self.accent_alt(), scale_factor=1.0), Indicate(c_fade, color=ManimColor("#4ADE80"), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 10: Fade out into Scene 03 (Unrolling Through Time)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(cell_box), FadeOut(cell_lbl), FadeOut(loop_arr), FadeOut(wh_lbl),
            FadeOut(in_arr), FadeOut(in_lbl), FadeOut(out_arr), FadeOut(out_lbl),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab), FadeOut(z_line),
            FadeOut(c_in), FadeOut(c_fade), FadeOut(c_flip), FadeOut(c_latch),
            FadeOut(leg_r), FadeOut(eq_rnn))


# ---------------------------------------------------------------------------
# Scene 03: Unrolling Through Time & Memory Horizon (11 beats)
# ---------------------------------------------------------------------------

class UnrollingThroughTimeScene(SciVidScene):
    scene_id = "s03_unrolling_through_time"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Arrow, Create, CurvedArrow, DashedLine, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, ManimColor, MathTex, Rectangle, RIGHT,
            RoundedRectangle, UP, VGroup, Write,
        )

        headline = self.make_text("Unfolding ties the exact same weights across steps")
        headline.to_edge(UP, buff=0.34)

        trace = unroll_vanilla_rnn_trace(n_steps=5)

        # Left folded loop: red self-loop along upper-left shoulder, green output cleanly right of center
        f_box = RoundedRectangle(
            corner_radius=0.12, width=1.25, height=1.05,
            fill_color=ManimColor("#161E2E"), fill_opacity=0.95,
            stroke_color=self.accent_alt(), stroke_width=2.4).move_to([-5.05, 1.30, 0.0])
        f_txt = MathTex("h", font_size=34, color=self.ink()).move_to(f_box.get_center())
        f_loop = CurvedArrow(
            f_box.get_top() + LEFT * 0.24, f_box.get_left() + DOWN * 0.10,
            angle=2.10, color=self.accent_alt(), stroke_width=3.0)
        f_wh = MathTex(r"W_h", font_size=24, color=self.accent_alt()).next_to(f_loop, UP, buff=0.06).shift(LEFT * 0.16)
        f_in = Arrow([-5.05, 0.25, 0.0], [-5.05, 0.74, 0.0], buff=0.02, color=self.accent(), stroke_width=2.6)
        f_out = Arrow([-4.77, 1.86, 0.0], [-4.77, 2.40, 0.0], buff=0.02, color=ManimColor("#4ADE80"), stroke_width=2.6)
        folded_grp = VGroup(f_box, f_txt, f_loop, f_wh, f_in, f_out)

        unfold_arr = Arrow([-4.22, 1.30, 0.0], [-3.42, 1.30, 0.0], buff=0.02, color=self.highlight(), stroke_width=3.2)

        # Right unrolled 5-step computational graph with tied W_h arrows
        step_xs = [-2.55, -0.75, 1.05, 2.85, 4.65]
        u_boxes = VGroup()
        u_links = VGroup()
        u_io = VGroup()
        for idx, sx in enumerate(step_xs):
            bx = RoundedRectangle(
                corner_radius=0.10, width=1.02, height=0.88,
                fill_color=ManimColor("#161E2E"), fill_opacity=0.95,
                stroke_color=self.accent(), stroke_width=2.1).move_to([sx, 1.30, 0.0])
            ht = MathTex(rf"h_{idx + 1}", font_size=28, color=self.ink()).move_to(bx.get_center())
            u_boxes.add(VGroup(bx, ht))

            ia = Arrow([sx, 0.32, 0.0], [sx, 0.83, 0.0], buff=0.02, color=self.accent(), stroke_width=2.4)
            xt = MathTex(rf"x_{idx + 1}", font_size=24, color=self.accent()).next_to(ia, DOWN, buff=0.04)
            oa = Arrow([sx, 1.77, 0.0], [sx, 2.28, 0.0], buff=0.02, color=ManimColor("#4ADE80"), stroke_width=2.4)
            yt = MathTex(rf"\hat{{y}}_{idx + 1}", font_size=24, color=ManimColor("#4ADE80")).next_to(oa, UP, buff=0.04)
            u_io.add(VGroup(ia, xt, oa, yt))

            if idx < len(step_xs) - 1:
                la = Arrow([sx + 0.54, 1.30, 0.0], [step_xs[idx + 1] - 0.54, 1.30, 0.0],
                           buff=0.02, color=self.accent_alt(), stroke_width=2.8)
                wl = MathTex(r"W_h", font_size=22, color=self.accent_alt()).next_to(la, UP, buff=0.06)
                u_links.add(VGroup(la, wl))

        # Lower panel: Real impulse memory horizon decay bars over lags 0..15
        ax_b, _, fr_b = _make_plot_axes(
            self, center=(0.0, -1.35, 0.0), x_len=9.8, y_len=1.80,
            x_range=(-0.5, 15.5, 5.0), y_range=(0.0, 1.12, 0.5))
        xb_lab = MathTex(r"\text{Lag } (t - 1)\text{ steps}", font_size=24, color=self.ink()).next_to(fr_b, DOWN, buff=0.06)
        yb_lab = MathTex(r"|W_h|^{\text{lag}}", font_size=24, color=self.accent_alt()).next_to(fr_b, LEFT, buff=0.14)

        bars = VGroup()
        for k in range(16):
            val = float(trace["impulse_decay"][k])
            p_bot = ax_b.c2p(float(k), 0.0)
            p_top = ax_b.c2p(float(k), val)
            bh = max(0.03, float(p_top[1] - p_bot[1]))
            col = ManimColor("#4ADE80") if k < 6 else (self.highlight() if k < 11 else self.accent_alt())
            bar = Rectangle(width=0.38, height=bh, fill_color=col, fill_opacity=0.86, stroke_width=0.0)
            bar.move_to([p_bot[0], p_bot[1] + 0.5 * bh, 0.0])
            bars.add(bar)

        thresh_line = DashedLine(ax_b.c2p(-0.5, 0.05), ax_b.c2p(15.5, 0.05), color=self.accent_alt(), stroke_width=1.8)

        # Bottom equation swapped cleanly (param count -> loss & shared BPTT sum)
        eq_params = MathTex(
            r"P_{\mathrm{RNN}} = d_h^2 + d_h d_x + d_y d_h + d_h + d_y \;\;(\text{independent of } T)",
            font_size=29, color=self.highlight()).to_edge(DOWN, buff=0.22)

        eq_loss = MathTex(
            r"\mathcal{L} = \sum_{t=1}^{T} \ell(\hat{y}_t, y_t), \qquad \frac{\partial \mathcal{L}}{\partial W_h} = \sum_{t=1}^{T} \frac{\partial \mathcal{L}}{\partial W_h^{(t)}}",
            font_size=29, color=self.ink()).to_edge(DOWN, buff=0.20)

        # Beat 0: Headline + folded Elman loop
        self.play_for_beat(0, FadeIn(headline), FadeIn(folded_grp), total_beats=11, frac=1.00)

        # Beat 1: Unfold into T=5 boxes
        self.play_for_beat(1, FadeIn(unfold_arr), FadeIn(u_boxes), FadeIn(u_io), total_beats=11, frac=1.00)

        # Beat 2: Draw shared W_h links between every neighboring step
        self.play_for_beat(2, FadeIn(u_links), total_beats=11, frac=1.00)

        # Beat 3 & 4: Fixed parameter count P_RNN independent of horizon T
        self.play_for_beat(3, Write(eq_params), total_beats=11, frac=1.00)
        self.play_for_beat(4, Indicate(eq_params, color=self.highlight(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 5: Swap bottom equation cleanly -> total loss L and shared BPTT sum
        self.play_for_beat(5, FadeOut(eq_params), total_beats=11, frac=0.35)
        self.play_for_beat(5, Write(eq_loss), total_beats=11, frac=1.00)

        # Beat 6: Highlight shared W_h gradient accumulation across every link
        self.play_for_beat(6, Indicate(u_links, color=self.accent_alt(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 7 & 8: Reveal impulse memory horizon decay bars across lag 0..15
        self.play_for_beat(7, FadeIn(fr_b), FadeIn(xb_lab), FadeIn(yb_lab), FadeIn(bars), total_beats=11, frac=1.00)
        self.play_for_beat(8, Create(thresh_line), total_beats=11, frac=1.00)

        # Beat 9: Highlight fading tail + BPTT sum setting up Scene 04
        self.play_for_beat(9, Indicate(eq_loss, color=self.accent(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 10: Fade out into Scene 04 (BPTT & Spectral Radius)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(folded_grp), FadeOut(unfold_arr),
            FadeOut(u_boxes), FadeOut(u_io), FadeOut(u_links),
            FadeOut(fr_b), FadeOut(xb_lab), FadeOut(yb_lab), FadeOut(bars), FadeOut(thresh_line),
            FadeOut(eq_loss))


# ---------------------------------------------------------------------------
# Scene 04: BPTT, Spectral Radius & Vanishing / Runaway Gradients (12 beats)
# ---------------------------------------------------------------------------

class BpttVanishingExplodingScene(SciVidScene):
    scene_id = "s04_bptt_vanishing_exploding"
    default_duration_s = 86.0

    def construct(self):
        from manim import (
            Axes, Create, DashedLine, DOWN, FadeIn, FadeOut, Indicate, LEFT,
            ManimColor, MathTex, RIGHT, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Repeated matrix products shrink or blow up gradients")
        headline.to_edge(UP, buff=0.34)

        # Left framed plot: tanh(z) derivative 1 - tanh^2(z) <= 1
        ax_l, _, fr_l = _make_plot_axes(
            self, center=(-3.55, 0.34, 0.0), x_len=4.65, y_len=3.45,
            x_range=(-3.5, 3.5, 1.75), y_range=(-0.08, 1.16, 0.5))
        xl_lab = MathTex(r"z", font_size=26, color=self.ink()).next_to(fr_l, DOWN, buff=0.08)
        yl_lab = MathTex(r"\tanh'(z) = 1 - h^2 \le 1", font_size=25, color=self.accent()).next_to(fr_l, UP, buff=0.10)
        zs = np.linspace(-3.4, 3.4, 120)
        d_tanh = 1.0 - np.tanh(zs) ** 2
        c_dtanh = VMobject(color=self.accent(), stroke_width=4.0).set_points_as_corners(
            [ax_l.c2p(float(z), float(d)) for z, d in zip(zs, d_tanh)])
        peak_line = DashedLine(ax_l.c2p(-3.5, 1.0), ax_l.c2p(3.5, 1.0), color=self.highlight(), stroke_width=1.8)
        peak_tag = MathTex(r"\gamma \le 1", font_size=24, color=self.highlight()).move_to(ax_l.c2p(2.2, 0.88))

        # Right framed semi-log plot: Real 4D BPTT gradient norms across 40 lag steps
        bptt_low = compute_bptt_jacobian_norms(rho=0.72, n_steps=40, activation="tanh")
        bptt_one = compute_bptt_jacobian_norms(rho=1.00, n_steps=40, activation="tanh")
        bptt_hi = compute_bptt_jacobian_norms(rho=1.24, n_steps=40, activation="linear")

        ax_r = Axes(
            x_range=[0.0, 40.0, 20.0], y_range=[-10.8, 4.5, 3.0],
            x_length=5.65, y_length=3.45,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False},
        ).move_to([2.95, 0.38, 0.0])
        fr_r = _frame_axes(self, ax_r, (0.0, 40.0), (-10.8, 4.5), 2.0)
        tk_r_s, tk_r_l = _add_axis_ticks(self, ax_r, (0.0, 40.0), (-10.8, 4.5), x_ticks=(0, 20, 40), y_ticks=(-6, 0, 3), font_size=19)
        xr_lab = MathTex(r"\text{Lag } (T - k)", font_size=25, color=self.ink()).move_to([fr_r.get_x(), fr_r.get_bottom()[1] - 0.50, 0.0])
        yr_lab = MathTex(r"\log_{10}\|\partial \mathcal{L}_T / \partial h_k\|_2", font_size=25, color=self.ink()).next_to(fr_r, UP, buff=0.10)

        def log_curve(res, col, sw=3.8):
            pts = [
                ax_r.c2p(float(l), float(np.clip(np.log10(max(1e-12, v)), -10.55, 4.25)))
                for l, v in zip(res["lags"], res["grad_norms"])
            ]
            return VMobject(color=col, stroke_width=sw).set_points_as_corners(pts)

        c_low = log_curve(bptt_low, self.accent_alt(), 3.8)
        c_one = log_curve(bptt_one, self.accent(), 3.4)
        c_hi = log_curve(bptt_hi, self.highlight(), 3.8)
        van_line = DashedLine(ax_r.c2p(0.0, -6.0), ax_r.c2p(40.0, -6.0), color=ManimColor("#7A8FA8"), stroke_width=1.6)

        leg_r = VGroup(
            _math_legend_entry(self, r"\rho = 0.72\;\text{(vanish)}", self.accent_alt(), font_size=21),
            _math_legend_entry(self, r"\rho = 1.00\;\text{(tanh decay)}", self.accent(), font_size=21),
            _math_legend_entry(self, r"\rho = 1.24\;\text{(blow up)}", self.highlight(), font_size=21),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        leg_r.align_to(fr_r, LEFT).shift(RIGHT * 0.18)
        leg_r.align_to(fr_r, DOWN).shift(UP * 0.10)

        # Bottom equations: Jacobian product -> upper bound (clean swap at frac=0.35)
        eq_jac = VGroup(
            MathTex(r"\frac{\partial h_T}{\partial h_k}", font_size=34, color=self.accent()),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex(r"\prod_{j=k+1}^{T} \operatorname{diag}(1 - h_j^2)\, W_h", font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.22)

        eq_bnd = MathTex(
            r"\left\|\frac{\partial h_T}{\partial h_k}\right\|_2 \le \bigl(\gamma\,\|W_h\|_2\bigr)^{T-k}, \qquad \rho(W_h) = \max_i |\lambda_i(W_h)|",
            font_size=29, color=self.ink()).to_edge(DOWN, buff=0.22)

        # Beat 0 & 1: Headline + BPTT Jacobian product equation
        self.play_for_beat(0, FadeIn(headline), total_beats=12, frac=1.00)
        self.play_for_beat(1, Write(eq_jac), total_beats=12, frac=1.00)

        # Beat 2 & 3: Left tanh derivative curve 1 - h^2 <= 1
        self.play_for_beat(2, Indicate(eq_jac[2], color=self.highlight(), scale_factor=1.0), total_beats=12, frac=1.00)
        self.play_for_beat(3, FadeIn(fr_l), FadeIn(xl_lab), FadeIn(yl_lab), Create(peak_line), Create(c_dtanh), FadeIn(peak_tag), total_beats=12, frac=1.00)

        # Beat 4 & 5: Swap bottom equation cleanly -> upper bound & spectral radius rho(W_h)
        self.play_for_beat(4, FadeOut(eq_jac), total_beats=12, frac=0.35)
        self.play_for_beat(4, Write(eq_bnd), total_beats=12, frac=1.00)
        self.play_for_beat(5, Indicate(eq_bnd, color=self.highlight(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 6: Populate right semi-log frame + ticks + rho = 0.72 vanishing curve immediately (zero empty box wait)
        self.play_for_beat(
            6, FadeIn(fr_r), FadeIn(tk_r_s), FadeIn(tk_r_l), FadeIn(xr_lab), FadeIn(yr_lab),
            Create(van_line), Create(c_low), FadeIn(leg_r[0]), total_beats=12, frac=1.00)

        # Beat 7: Highlight vanishing plunge below 1e-6 and draw rho = 1.00 curve
        self.play_for_beat(7, Indicate(c_low, color=self.accent_alt(), scale_factor=1.0), Create(c_one), FadeIn(leg_r[1]), total_beats=12, frac=1.00)

        # Beat 8: Draw exploding rho = 1.24 curve so ALL 3 curves finish comfortably before hero capture
        self.play_for_beat(8, Create(c_hi), FadeIn(leg_r[2]), total_beats=12, frac=1.00)

        # Beat 9: Spotlight rho = 1.00 tanh decay curve in sync with narration
        self.play_for_beat(9, Indicate(c_one, color=self.accent(), scale_factor=1.0), Indicate(leg_r[1], color=self.accent(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 10: Spotlight rho = 1.24 runaway curve in sync with narration
        self.play_for_beat(10, Indicate(c_hi, color=self.highlight(), scale_factor=1.0), Indicate(leg_r[2], color=self.highlight(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Scene 05 (Gradient Norm Clipping)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_l), FadeOut(xl_lab), FadeOut(yl_lab),
            FadeOut(peak_line), FadeOut(c_dtanh), FadeOut(peak_tag),
            FadeOut(fr_r), FadeOut(tk_r_s), FadeOut(tk_r_l), FadeOut(xr_lab), FadeOut(yr_lab), FadeOut(van_line),
            FadeOut(c_low), FadeOut(c_one), FadeOut(c_hi), FadeOut(leg_r), FadeOut(eq_bnd))


# ---------------------------------------------------------------------------
# Scene 05: Gradient Norm Clipping & Stable Training (11 beats)
# ---------------------------------------------------------------------------

class GradientNormClippingScene(SciVidScene):
    scene_id = "s05_gradient_norm_clipping"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Axes, Create, DashedLine, DashedVMobject, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, ManimColor, MathTex, RIGHT, Square, UP, VGroup,
            VMobject, Write,
        )

        headline = self.make_text("Norm clipping tames steep walls without turning direction")
        headline.to_edge(UP, buff=0.34)

        sim = simulate_cliff_clipping(tau=0.75, lr=0.24, n_iters=20)
        loss_fn = sim["loss_fn"]

        # Left framed 2D steep-cliff loss map over (w1, w2)
        x_min, x_max = -2.25, 1.35
        y_min, y_max = -1.05, 1.15
        ax_l, _, fr_l = _make_plot_axes(
            self, center=(-3.30, 0.34, 0.0), x_len=5.20, y_len=3.55,
            x_range=(x_min, x_max, 1.0), y_range=(y_min, y_max, 0.5))
        xl_lab = MathTex(r"w_1\;\text{(cliff on right)}", font_size=24, color=self.ink()).next_to(fr_l, DOWN, buff=0.08)
        yl_lab = MathTex(r"w_2", font_size=26, color=self.ink()).next_to(fr_l, LEFT, buff=0.10)

        # Crisp color-shaded log-loss contour cells inside frame
        n_c, n_r = 22, 15
        cw = 5.20 / n_c
        ch = 3.55 / n_r
        heat_cells = VGroup()
        for r in range(n_r):
            wy = y_max - (r + 0.5) * (y_max - y_min) / n_r
            for c in range(n_c):
                wx = x_min + (c + 0.5) * (x_max - x_min) / n_c
                lv = math.log10(1.0 + loss_fn(wx, wy))
                val = max(0.0, min(1.0, lv / 2.2))
                pt = ax_l.c2p(wx, wy)
                sq = Square(side_length=max(cw, ch) * 1.02, fill_color=ManimColor(_heat_hex(val)),
                            fill_opacity=0.62, stroke_width=0.0).stretch_to_fit_width(cw * 1.02).stretch_to_fit_height(ch * 1.02).move_to(pt)
                heat_cells.add(sq)

        cliff_line = DashedLine(ax_l.c2p(0.76, y_min), ax_l.c2p(0.76, y_max), color=self.accent_alt(), stroke_width=2.0)
        start_dot = Dot(ax_l.c2p(1.12, 0.72), radius=0.085, color=self.highlight())
        min_dot = Dot(ax_l.c2p(-0.62, 0.05), radius=0.09, color=ManimColor("#4ADE80"))
        min_lbl = MathTex(r"\theta^*", font_size=26, color=ManimColor("#4ADE80")).next_to(min_dot, DOWN, buff=0.08)

        def clamp_path(pts):
            return [
                ax_l.c2p(float(np.clip(p[0], x_min + 0.04, x_max - 0.04)),
                         float(np.clip(p[1], y_min + 0.04, y_max - 0.04)))
                for p in pts
            ]

        raw_path = DashedVMobject(
            VMobject(color=self.accent_alt(), stroke_width=3.6).set_points_as_corners(clamp_path(sim["raw"]["pts"][:10])),
            num_dashes=26)
        clip_path = VMobject(color=ManimColor("#4ADE80"), stroke_width=4.2).set_points_as_corners(clamp_path(sim["clipped"]["pts"]))

        leg_l = VGroup(
            _math_legend_entry(self, r"\text{Unclipped}", self.accent_alt(), font_size=21),
            _math_legend_entry(self, r"\text{Clipped}", ManimColor("#4ADE80"), font_size=21),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.09)
        leg_l.align_to(fr_l, LEFT).shift(RIGHT * 0.18)
        leg_l.align_to(fr_l, DOWN).shift(UP * 0.16)

        # Right framed semi-log loss curve: Unclipped flung onto plateau vs Clipped descent
        ax_r = Axes(
            x_range=[0.0, 20.0, 5.0], y_range=[-4.2, 1.0, 1.0],
            x_length=5.20, y_length=3.55,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False},
        ).move_to([3.30, 0.34, 0.0])
        fr_r = _frame_axes(self, ax_r, (0.0, 20.0), (-4.2, 1.0), 2.0)
        xr_lab = MathTex(r"\text{Step } n", font_size=26, color=self.ink()).next_to(fr_r, DOWN, buff=0.08)
        yr_lab = MathTex(r"\log_{10} \mathcal{L}(\theta_n)", font_size=26, color=self.ink()).next_to(fr_r, UP, buff=0.10)

        iters = np.arange(len(sim["raw"]["losses"]), dtype=float)
        c_raw_l = DashedVMobject(
            VMobject(color=self.accent_alt(), stroke_width=3.4).set_points_as_corners(
                [ax_r.c2p(float(k), float(np.clip(np.log10(max(1e-5, v)), -4.05, 0.92))) for k, v in zip(iters, sim["raw"]["losses"])]),
            num_dashes=28)
        c_clip_l = VMobject(color=ManimColor("#4ADE80"), stroke_width=4.0).set_points_as_corners(
            [ax_r.c2p(float(k), float(np.clip(np.log10(max(1e-5, v)), -4.05, 0.92))) for k, v in zip(iters, sim["clipped"]["losses"])])

        leg_r = VGroup(
            _math_legend_entry(self, r"\text{Unclipped GD}", self.accent_alt(), font_size=21),
            _math_legend_entry(self, r"\text{Clipped } (\tau = 0.75)", ManimColor("#4ADE80"), font_size=21),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.10)
        leg_r.align_to(fr_r, LEFT).shift(RIGHT * 0.20)
        leg_r.align_to(fr_r, DOWN).shift(UP * 0.18)

        # Bottom clipping rule
        eq_clip = MathTex(
            r"\hat{\mathbf{g}}_n = \min\!\left(1,\; \frac{\tau}{\|\mathbf{g}_n\|_2}\right)\mathbf{g}_n, \qquad \theta_{n+1} = \theta_n - \eta\,\hat{\mathbf{g}}_n",
            font_size=31, color=self.ink()).to_edge(DOWN, buff=0.24)

        # Beat 0 & 1: Headline + 2D steep-cliff contour map immediately
        self.play_for_beat(0, FadeIn(headline), FadeIn(heat_cells), FadeIn(fr_l), FadeIn(xl_lab), FadeIn(yl_lab), Create(cliff_line), total_beats=11, frac=1.00)
        self.play_for_beat(1, FadeIn(min_dot), FadeIn(min_lbl), Indicate(cliff_line, color=self.accent_alt(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 2 & 3: Start near cliff -> unclipped GD flings off course & stalls high on right log chart
        self.play_for_beat(2, FadeIn(start_dot), total_beats=11, frac=1.00)
        self.play_for_beat(
            3, Create(raw_path), FadeIn(leg_l[0]),
            FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), Create(c_raw_l), FadeIn(leg_r[0]),
            total_beats=11, frac=1.00)

        # Beat 4, 5 & 6: Write gradient norm clipping law & highlight threshold tau
        self.play_for_beat(4, Write(eq_clip), total_beats=11, frac=1.00)
        self.play_for_beat(5, Indicate(eq_clip, color=self.accent(), scale_factor=1.0), total_beats=11, frac=1.00)
        self.play_for_beat(6, Indicate(eq_clip, color=self.highlight(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 7: Clipped green path glides smoothly down into minimum theta*
        self.play_for_beat(7, Indicate(min_dot, color=ManimColor("#4ADE80")), Create(clip_path), FadeIn(leg_l[1]), total_beats=11, frac=1.00)

        # Beat 8: Complete right-hand clipped log-loss curve cleanly BEFORE hero capture (~75-80%)
        self.play_for_beat(8, Create(c_clip_l), FadeIn(leg_r[1]), Indicate(clip_path, color=ManimColor("#4ADE80"), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 9: Spotlight steady clipped log-loss descent vs unclipped plateau
        self.play_for_beat(9, Indicate(c_clip_l, color=ManimColor("#4ADE80"), scale_factor=1.0), Indicate(c_raw_l, color=self.accent_alt(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 10: Fade out into Part II Scene 06 (LSTM Cell Highway & Forget Gate)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(heat_cells), FadeOut(fr_l), FadeOut(xl_lab), FadeOut(yl_lab),
            FadeOut(cliff_line), FadeOut(start_dot), FadeOut(min_dot), FadeOut(min_lbl),
            FadeOut(raw_path), FadeOut(clip_path), FadeOut(leg_l),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab), FadeOut(c_raw_l), FadeOut(c_clip_l), FadeOut(leg_r),
            FadeOut(eq_clip))
