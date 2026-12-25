"""Part III Manim scenes (s11 through s15): DMDc Control, Noise Debiasing (fbDMD & TLS-DMD), spDMD & mrDMD, piDMD Manifolds, Workflow Recap & Closing."""

import math
import numpy as np

from scivid.manim_runner import SciVidScene
from dmd_solvers import (
    _frame_axes,
    _legend_entry,
    _make_plot_axes,
    _math_legend_entry,
    conservative_advection_benchmark,
    forced_system_benchmark,
    mrdmd_burst_demo,
    noise_bias_benchmark,
    spdmd_pareto_benchmark,
)


# ---------------------------------------------------------------------------
# Scene 11: DMD with Control Separating Free Plant A from Input Matrix B (11 beats)
# ---------------------------------------------------------------------------

class DmdcControlScene(SciVidScene):
    scene_id = "s11_dmdc_control"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Axes, Create, Cross, Dot, DOWN, FadeIn, FadeOut, Indicate, LEFT,
            Line, ManimColor, MathTex, RIGHT, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Recording control inputs recovers true unforced plant poles")
        headline.to_edge(UP, buff=0.34)

        bm = forced_system_benchmark(n_steps=80, b_gain=0.95, seed=21)

        # Left framed plot: Complex unit circle comparing True vs Plain DMD (biased) vs DMDc poles
        ax_z = Axes(
            x_range=[-1.35, 1.35, 0.5], y_range=[-1.35, 1.35, 0.5],
            x_length=4.5, y_length=3.9,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([-3.20, 0.18, 0.0])
        fr_z = _frame_axes(self, ax_z, (-1.35, 1.35), (-1.35, 1.35), 2.1)
        z_hdr = MathTex(r"\text{Plant Eigenvalues } \mu_j", font_size=28, color=self.ink()).next_to(fr_z, UP, buff=0.12)
        z_xlab = MathTex(r"\mathrm{Re}(\mu)", font_size=24, color=self.ink()).next_to(fr_z, DOWN, buff=0.14)
        z_ylab = MathTex(r"\mathrm{Im}(\mu)", font_size=24, color=self.ink()).next_to(fr_z, LEFT, buff=0.14)
        unit_c = VMobject(color=self.ink(), stroke_width=2.0, stroke_opacity=0.65).set_points_as_corners(
            [ax_z.c2p(math.cos(th), math.sin(th)) for th in np.linspace(0.0, 2.0 * math.pi, 110)])

        def pole_marks(mu_arr, col, rad=0.10):
            return VGroup(*[
                Dot(ax_z.c2p(max(-1.30, min(1.30, float(m.real))), max(-1.30, min(1.30, float(m.imag)))), radius=rad, color=col)
                for m in mu_arr
            ])

        p_true = pole_marks(bm["mu_true"], self.highlight(), 0.125)
        p_plain = pole_marks(bm["plain"]["mu"], self.accent_alt(), 0.095)
        p_dmdc = pole_marks(bm["dmdc"]["mu"], ManimColor("#4ADE80"), 0.082)

        # Right framed plot: Forced response x_1(k) under unseen control sequence with open top headroom for compact legend
        k_steps = np.arange(36, dtype=float)
        u_unseen = 0.85 * np.sin(0.45 * k_steps[:-1]).reshape(1, -1)
        x0_u = np.array([0.8, 0.2], dtype=float)
        # True forced rollout
        x_true_u = np.zeros((2, 36), dtype=float)
        x_true_u[:, 0] = x0_u
        for k in range(35):
            x_true_u[:, k + 1] = bm["A_true"] @ x_true_u[:, k] + bm["B_true"][:, 0] * u_unseen[0, k]
        x_dmdc_u = bm["dmdc"]["simulate"](x0_u, u_unseen)
        # Plain DMD rollout ignoring external control
        a_plain = bm["plain"]["Atilde"]
        u_pl = bm["plain"]["U"][:, :2]
        a_plain_full = u_pl @ a_plain @ u_pl.T
        x_plain_u = np.zeros((2, 36), dtype=float)
        x_plain_u[:, 0] = x0_u
        for k in range(35):
            x_plain_u[:, k + 1] = a_plain_full @ x_plain_u[:, k]

        y_lim = max(1.8, float(np.max(np.abs(x_true_u[0]))) * 1.24)
        y_top = 1.50 * y_lim
        ax_r, _, fr_r = _make_plot_axes(
            self, center=(2.95, 0.18, 0.0), x_len=5.6, y_len=3.9,
            x_range=(0.0, 35.0, 7.0), y_range=(-y_lim, y_top, round(y_lim, 1)))
        r_hdr = self.make_text("Unseen Control Test", color=self.ink()).scale(0.78).next_to(fr_r, UP, buff=0.12)
        r_xlab = MathTex(r"\text{Step } k", font_size=24, color=self.ink()).next_to(fr_r, DOWN, buff=0.14)
        c_t = VMobject(color=self.highlight(), stroke_width=4.0).set_points_as_corners(
            [ax_r.c2p(float(k), float(v)) for k, v in zip(k_steps, x_true_u[0])])
        c_p = VMobject(color=self.accent_alt(), stroke_width=3.2).set_points_as_corners(
            [ax_r.c2p(float(k), max(-0.95 * y_lim, min(0.98 * y_lim, float(v)))) for k, v in zip(k_steps, x_plain_u[0])])
        c_c = VMobject(color=ManimColor("#4ADE80"), stroke_width=3.2).set_points_as_corners(
            [ax_r.c2p(float(k), float(v)) for k, v in zip(k_steps, x_dmdc_u[0])])

        # Compact in-axes curve legend in open top whitespace (strictly above all 3 curves)
        leg_ct = _legend_entry(self, "True", self.highlight()).scale(0.56).move_to(ax_r.c2p(6.5, 1.28 * y_lim))
        leg_cp = _legend_entry(self, "Plain", self.accent_alt()).scale(0.56).move_to(ax_r.c2p(17.5, 1.28 * y_lim))
        leg_cc = _legend_entry(self, "DMDc", ManimColor("#4ADE80")).scale(0.56).move_to(ax_r.c2p(28.5, 1.28 * y_lim))

        # Staged bottom equations
        eq_step = VGroup(
            MathTex(r"\mathbf{x}_{k+1}", font_size=36, color=self.accent()),
            MathTex(r"=", font_size=36, color=self.ink()),
            MathTex(r"\mathbf{A}\mathbf{x}_k + \mathbf{B}\mathbf{u}_k", font_size=36, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.30)

        eq_dmdc = VGroup(
            MathTex(r"\mathbf{X}'", font_size=36, color=self.accent()),
            MathTex(r"=", font_size=36, color=self.ink()),
            MathTex(r"\begin{bmatrix}\mathbf{A} & \mathbf{B}\end{bmatrix}\boldsymbol{\Omega}, \quad \boldsymbol{\Omega} = \begin{bmatrix}\mathbf{X}\\ \boldsymbol{\Upsilon}\end{bmatrix}", font_size=32, color=ManimColor("#4ADE80")),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.30)

        # Beat 0 & 1: Headline + forced step equation
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr_z), FadeIn(z_hdr), FadeIn(z_xlab), FadeIn(z_ylab), Create(unit_c), total_beats=11, frac=1.00)
        self.play_for_beat(1, Write(eq_step), FadeIn(p_true), total_beats=11, frac=1.00)

        # Beat 2 & 3: Biased plain DMD poles drift far off gold truth
        self.play_for_beat(2, FadeIn(p_plain), total_beats=11, frac=1.00)
        self.play_for_beat(3, Indicate(p_plain, color=self.accent_alt(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 4: Show right unseen control test where plain DMD misses
        self.play_for_beat(4, FadeIn(fr_r), FadeIn(r_hdr), FadeIn(r_xlab), Create(c_t), Create(c_p), FadeIn(leg_ct), FadeIn(leg_cp), total_beats=11, frac=1.00)

        # Beat 5, 6 & 7: Swap bottom equation cleanly -> augmented DMDc block system
        self.play_for_beat(5, FadeOut(eq_step), total_beats=11, frac=0.35)
        self.play_for_beat(5, Write(eq_dmdc), total_beats=11, frac=1.00)
        self.play_for_beat(6, Indicate(eq_dmdc[2], color=ManimColor("#4ADE80"), scale_factor=1.0), total_beats=11, frac=1.00)
        self.play_for_beat(7, Indicate(eq_dmdc[0], color=self.accent(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 8 & 9: Green DMDc poles snap onto gold truth + green curve locks onto forced response!
        self.play_for_beat(8, FadeIn(p_dmdc), total_beats=11, frac=1.00)
        self.play_for_beat(9, Create(c_c), FadeIn(leg_cc), total_beats=11, frac=1.00)

        # Beat 10: Smooth fade out into Scene 12 (Noise Debiasing)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_z), FadeOut(z_hdr), FadeOut(z_xlab), FadeOut(z_ylab), FadeOut(unit_c),
            FadeOut(p_true), FadeOut(p_plain), FadeOut(p_dmdc),
            FadeOut(fr_r), FadeOut(r_hdr), FadeOut(r_xlab), FadeOut(c_t), FadeOut(c_p), FadeOut(c_c),
            FadeOut(leg_ct), FadeOut(leg_cp), FadeOut(leg_cc), FadeOut(eq_dmdc))


# ---------------------------------------------------------------------------
# Scene 12: Sensor Noise Damping Bias, Forward-Backward fbDMD & TLS-DMD (12 beats)
# ---------------------------------------------------------------------------

class NoiseDebiasingScene(SciVidScene):
    scene_id = "s12_noise_debiasing"
    default_duration_s = 86.0

    def construct(self):
        from manim import (
            Axes, Create, Dot, DOWN, FadeIn, FadeOut, Indicate, LEFT, Line,
            ManimColor, MathTex, Rectangle, RIGHT, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Forward-backward and TLS projection cancel noise damping bias")
        headline.to_edge(UP, buff=0.34)

        nb = noise_bias_benchmark(n_x=16, n_t=120, dt=0.10, noise_std=0.14, seed=31)

        # Left framed plot: Complex unit circle comparing True (|mu|=1) vs Std DMD (inward) vs fbDMD & TLS-DMD
        ax_z = Axes(
            x_range=[-1.30, 1.30, 0.5], y_range=[-1.30, 1.30, 0.5],
            x_length=4.7, y_length=4.0,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([-3.10, 0.18, 0.0])
        fr_z = _frame_axes(self, ax_z, (-1.30, 1.30), (-1.30, 1.30), 2.1)
        z_hdr = MathTex(r"\text{Noisy Spectrum } (\sigma_n = 0.14)", font_size=28, color=self.ink()).next_to(fr_z, UP, buff=0.12)
        unit_c = VMobject(color=self.highlight(), stroke_width=2.6).set_points_as_corners(
            [ax_z.c2p(math.cos(th), math.sin(th)) for th in np.linspace(0.0, 2.0 * math.pi, 110)])

        def dots_on_z(mu_arr, col, rad=0.085):
            return VGroup(*[
                Dot(ax_z.c2p(max(-1.25, min(1.25, float(m.real))), max(-1.25, min(1.25, float(m.imag)))), radius=rad, color=col)
                for m in mu_arr
            ])

        d_true = dots_on_z(nb["mu_true"], self.highlight(), 0.115)
        d_std = dots_on_z(nb["std"]["mu"], self.accent_alt(), 0.088)
        d_fb = dots_on_z(nb["fb"]["mu"], self.accent(), 0.085)
        d_tls = dots_on_z(nb["tls"]["mu"], ManimColor("#4ADE80"), 0.075)

        # Right framed plot: Mean pole radius |mu| bar chart (True = 1.00 vs Std vs fbDMD vs TLS-DMD)
        ax_b, _, fr_b = _make_plot_axes(
            self, center=(3.15, 0.18, 0.0), x_len=5.2, y_len=3.6,
            x_range=(0.0, 4.0, 1.0), y_range=(0.70, 1.08, 0.10))
        b_hdr = MathTex(r"\text{Mean Pole Radius } |\hat{\mu}|", font_size=28, color=self.ink()).next_to(fr_b, UP, buff=0.12)
        ref_1 = Line(ax_b.c2p(0.0, 1.0), ax_b.c2p(4.0, 1.0), color=self.highlight(), stroke_width=2.4)

        def make_rad_bar(x_c, val, col, lbl_str):
            v_cl = max(0.71, min(1.06, float(val)))
            p_b = ax_b.c2p(x_c, 0.70)
            p_t = ax_b.c2p(x_c, v_cl)
            h_b = max(0.14, float(p_t[1] - p_b[1]))
            rect = Rectangle(width=0.78, height=h_b, fill_color=col, fill_opacity=0.68, stroke_color=col, stroke_width=2.0).move_to([p_b[0], p_b[1] + 0.5 * h_b, 0.0])
            lbl = self.make_text(lbl_str, color=col).scale(0.58).next_to(fr_b, DOWN, buff=0.12).set_x(p_b[0])
            num = MathTex(f"{val:.3f}", font_size=24, color=self.ink()).next_to(rect, UP, buff=0.08)
            return VGroup(rect, lbl, num)

        bar_std = make_rad_bar(0.85, nb["mean_r_std"], self.accent_alt(), "Std")
        bar_fb = make_rad_bar(2.00, nb["mean_r_fb"], self.accent(), "fbDMD")
        bar_tls = make_rad_bar(3.15, nb["mean_r_tls"], ManimColor("#4ADE80"), "TLS")

        # Staged bottom equations
        eq_fb = VGroup(
            MathTex(r"\mathbf{A}_{\mathrm{fb}}", font_size=36, color=self.accent()),
            MathTex(r"=", font_size=36, color=self.ink()),
            MathTex(r"\bigl(\mathbf{A}_{\mathrm{fwd}}\,\mathbf{A}_{\mathrm{bwd}}^{-1}\bigr)^{1/2}", font_size=36, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.30)

        eq_tls = VGroup(
            MathTex(r"\mathbf{Z} = \begin{bmatrix}\mathbf{X}\\ \mathbf{X}'\end{bmatrix}, \quad \mathbf{P}_r", font_size=34, color=ManimColor("#4ADE80")),
            MathTex(r"=", font_size=34, color=self.ink()),
            MathTex(r"\mathbf{V}_{Z,r}\mathbf{V}_{Z,r}^*", font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.30)

        # Beat 0 & 1: Headline + unit circle + true gold unit-circle poles
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr_z), FadeIn(z_hdr), Create(unit_c), FadeIn(d_true), total_beats=12, frac=1.00)
        self.play_for_beat(1, FadeIn(fr_b), FadeIn(b_hdr), Create(ref_1), total_beats=12, frac=1.00)

        # Beat 2 & 3: Standard DMD poles shrink inward below |mu| = 1!
        self.play_for_beat(2, FadeIn(d_std), FadeIn(bar_std), total_beats=12, frac=1.00)
        self.play_for_beat(3, Indicate(d_std, color=self.accent_alt(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 4, 5, 6 & 7: Forward-Backward DMD geometric mean restores unit circle (scale_factor=1.0 prevents '(' hitting '=')!
        self.play_for_beat(4, Write(eq_fb), total_beats=12, frac=1.00)
        self.play_for_beat(5, Indicate(eq_fb[2], color=self.highlight(), scale_factor=1.0), total_beats=12, frac=1.00)
        self.play_for_beat(6, FadeIn(d_fb), total_beats=12, frac=1.00)
        self.play_for_beat(7, FadeIn(bar_fb), total_beats=12, frac=1.00)

        # Beat 8: Swap bottom equation cleanly -> TLS-DMD AND populate 3rd TLS bar + poles BEFORE 72% hero capture mark!
        self.play_for_beat(8, FadeOut(eq_fb), total_beats=12, frac=0.25)
        self.play_for_beat(8, Write(eq_tls), FadeIn(d_tls), FadeIn(bar_tls), total_beats=12, frac=0.58)
        self.play_for_beat(8, total_beats=12, frac=1.00)

        # Beat 9: Highlight TLS-DMD shared row-space projector P_r
        self.play_for_beat(9, Indicate(eq_tls[2], color=self.highlight(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 10: Pulse both fbDMD and TLS-DMD poles and bars on unit circle!
        self.play_for_beat(
            10,
            Indicate(d_fb, color=self.accent(), scale_factor=1.0),
            Indicate(d_tls, color=ManimColor("#4ADE80"), scale_factor=1.0),
            Indicate(bar_fb[0], color=self.accent(), scale_factor=1.0),
            Indicate(bar_tls[0], color=ManimColor("#4ADE80"), scale_factor=1.0),
            total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Scene 13 (spDMD & mrDMD)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_z), FadeOut(z_hdr), FadeOut(unit_c),
            FadeOut(d_true), FadeOut(d_std), FadeOut(d_fb), FadeOut(d_tls),
            FadeOut(fr_b), FadeOut(b_hdr), FadeOut(ref_1), FadeOut(bar_std), FadeOut(bar_fb), FadeOut(bar_tls),
            FadeOut(eq_tls))


# ---------------------------------------------------------------------------
# Scene 13: Sparsity-Promoting spDMD Pareto Front & Multi-Resolution mrDMD (12 beats)
# ---------------------------------------------------------------------------

class SpdmdAndMrdmdScene(SciVidScene):
    scene_id = "s13_spdmd_and_mrdmd"
    default_duration_s = 86.0

    def construct(self):
        from manim import (
            Create, Dot, DOWN, FadeIn, FadeOut, Indicate, Line, ManimColor,
            MathTex, Rectangle, RIGHT, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Sparse pruning and halving splits isolate key bursts")
        headline.to_edge(UP, buff=0.34)

        sp = spdmd_pareto_benchmark(n_x=24, n_t=54, dt=0.08, seed=13)
        mr = mrdmd_burst_demo(n_x=16, n_t=64, dt=0.08)

        # Part A (Beats 0..5): spDMD mode-amplitude spectrum (left) + real Pareto frontier (right)
        b_dense_abs = np.abs(sp["results"][0]["b_dense"])
        b_max = max(1e-6, float(np.max(b_dense_abs))) * 1.15
        ax_m, _, fr_m = _make_plot_axes(
            self, center=(-3.25, 0.20, 0.0), x_len=5.2, y_len=3.55,
            x_range=(0.5, 8.5, 2.0), y_range=(0.0, b_max, round(b_max / 3.0, 1)))
        m_hdr = MathTex(r"\text{Mode Weights } |b_j|", font_size=28, color=self.ink()).next_to(fr_m, UP, buff=0.12)

        # Find a sparse elbow solution with 4 active modes
        idx_4 = int(np.argmin(np.abs(sp["nnzs"] - 4)))
        mask_4 = sp["results"][idx_4]["active_mask"]
        stems_all = VGroup()
        stems_weak = VGroup()
        for k in range(len(b_dense_abs)):
            p0 = ax_m.c2p(float(k + 1), 0.0)
            p1 = ax_m.c2p(float(k + 1), float(b_dense_abs[k]))
            is_keep = bool(mask_4[k])
            col = ManimColor("#4ADE80") if is_keep else self.accent_alt()
            st = VGroup(Line(p0, p1, color=col, stroke_width=4.4 if is_keep else 3.0), Dot(p1, radius=0.075 if is_keep else 0.055, color=col))
            stems_all.add(st)
            if not is_keep:
                stems_weak.add(st)

        # Right framed plot: Pareto error vs active mode count
        ax_p, _, fr_p = _make_plot_axes(
            self, center=(3.20, 0.20, 0.0), x_len=5.2, y_len=3.55,
            x_range=(0.0, 9.0, 2.0), y_range=(0.0, 1.05, 0.25))
        p_hdr = self.make_text("spDMD Pareto Curve", color=self.ink()).scale(0.76).next_to(fr_p, UP, buff=0.12)
        xp_lab = MathTex(r"\text{Active Modes } K", font_size=26, color=self.ink()).next_to(fr_p, DOWN, buff=0.12)

        # Collapse Pareto points by unique nnz taking minimum error per count
        best_by_k = {}
        for k_cnt, err_v in zip(sp["nnzs"], sp["errs"]):
            ki = int(k_cnt)
            if ki > 0 and (ki not in best_by_k or float(err_v) < best_by_k[ki]):
                best_by_k[ki] = float(err_v)
        ks_sorted = sorted(best_by_k.keys())
        p_pts = [ax_p.c2p(float(k), min(1.0, best_by_k[k])) for k in ks_sorted]
        pareto_line = VMobject(color=self.accent(), stroke_width=3.8).set_points_as_corners(p_pts)
        pareto_dots = VGroup(*[Dot(pt, radius=0.078, color=self.highlight() if k == 4 else self.accent()) for k, pt in zip(ks_sorted, p_pts)])

        eq_sp = MathTex(
            r"\min_{\mathbf{b}}\bigl\|\mathbf{X} - \boldsymbol{\Phi}\,\mathrm{diag}(\mathbf{b})\,\mathbf{V}_{\mathrm{and}}\bigr\|_F^2 + \gamma\sum_{j=1}^{r}|b_j|",
            font_size=33, color=self.ink()).to_edge(DOWN, buff=0.30)

        # Part B (Beats 6..10): mrDMD signal with brief burst (left) + dyadic peeling tiles (right)
        t_mr = mr["t"]
        t_hi = float(t_mr[-1])
        sig_probe = mr["X_full"][4]
        sig_slow = mr["slow_recon"][4]
        s_lim = max(1e-6, float(np.max(np.abs(sig_probe)))) * 1.25

        ax_sig, _, fr_sig = _make_plot_axes(
            self, center=(-3.20, 0.20, 0.0), x_len=5.4, y_len=3.55,
            x_range=(0.0, t_hi, 1.5), y_range=(-s_lim, s_lim, round(s_lim, 1)))
        sig_hdr = self.make_text("Slow Drift plus Burst", color=self.ink()).scale(0.76).next_to(fr_sig, UP, buff=0.12)
        c_sig = VMobject(color=self.accent(), stroke_width=3.2).set_points_as_corners([ax_sig.c2p(float(t), float(v)) for t, v in zip(t_mr, sig_probe)])
        c_slow = VMobject(color=self.highlight(), stroke_width=3.4).set_points_as_corners([ax_sig.c2p(float(t), float(v)) for t, v in zip(t_mr, sig_slow)])

        # Right: Dyadic 3-level peeling grid with generous vertical breathing room above l=1 and l=2 boxes
        dyadic_grp = VGroup()
        dy_hdr = self.make_text("Halving mrDMD Windows", color=self.ink()).scale(0.76).move_to([3.20, 2.38, 0.0])
        w_tot = 5.10
        row_specs = [
            (1.34, 1, [1.0], r"\ell = 0\colon\; T"),
            (0.14, 2, mr["win_energies_l1"], r"\ell = 1\colon\; T/2"),
            (-1.06, 4, mr["win_energies_l2"], r"\ell = 2\colon\; T/4"),
        ]
        peak_tile = None
        for y_c, n_blk, energies, tag_t in row_specs:
            e_max = max(1e-6, max(energies))
            bw = (w_tot - 0.12 * (n_blk - 1)) / float(n_blk)
            x_start = 3.20 - 0.5 * w_tot
            for j in range(n_blk):
                ratio = energies[j] / e_max
                is_hot = (n_blk == 4 and j == mr["peak_quarter"])
                col = self.highlight() if is_hot else (self.accent() if ratio > 0.55 else ManimColor("#334155"))
                box = Rectangle(
                    width=bw, height=0.68,
                    fill_color=col, fill_opacity=0.75 if is_hot else (0.38 if ratio > 0.55 else 0.25),
                    stroke_color=col, stroke_width=2.6 if is_hot else 1.6
                ).move_to([x_start + (j + 0.5) * bw + j * 0.12, y_c, 0.0])
                dyadic_grp.add(box)
                if is_hot:
                    peak_tile = box
            lbl = MathTex(tag_t, font_size=24, color=self.ink()).move_to([3.20, y_c + 0.56, 0.0])
            dyadic_grp.add(lbl)

        eq_mr = MathTex(r"|\omega_j| < \rho_\ell \;\Rightarrow\; \text{peel slow modes},\quad T \to T/2", font_size=33, color=self.highlight()).to_edge(DOWN, buff=0.30)

        # Beat 0 & 1: Headline + mode weight spectrum + spDMD formula
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr_m), FadeIn(m_hdr), Create(stems_all), total_beats=12, frac=1.00)
        self.play_for_beat(1, Write(eq_sp), total_beats=12, frac=1.00)

        # Beat 2 & 3: Dim pruned weak clutter modes as gamma rises
        self.play_for_beat(2, stems_weak.animate.set_opacity(0.22), total_beats=12, frac=1.00)
        self.play_for_beat(3, Indicate(eq_sp, color=ManimColor("#4ADE80"), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 4 & 5: Reveal real spDMD Pareto curve & elbow at K = 4
        self.play_for_beat(4, FadeIn(fr_p), FadeIn(p_hdr), FadeIn(xp_lab), Create(pareto_line), FadeIn(pareto_dots), total_beats=12, frac=1.00)
        self.play_for_beat(5, Indicate(pareto_dots, color=self.highlight(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 6 & 7: Swap cleanly to mrDMD slow-drift + brief burst signal
        self.play_for_beat(
            6,
            FadeOut(fr_m), FadeOut(m_hdr), FadeOut(stems_all),
            FadeOut(fr_p), FadeOut(p_hdr), FadeOut(xp_lab), FadeOut(pareto_line), FadeOut(pareto_dots),
            FadeOut(eq_sp),
            total_beats=12, frac=0.35)
        self.play_for_beat(6, FadeIn(fr_sig), FadeIn(sig_hdr), Create(c_sig), total_beats=12, frac=1.00)
        self.play_for_beat(7, Create(c_slow), total_beats=12, frac=1.00)

        # Beat 8 & 9: Reveal mrDMD peeling formula + dyadic window blocks
        self.play_for_beat(8, Write(eq_mr), total_beats=12, frac=1.00)
        self.play_for_beat(9, FadeIn(dy_hdr), FadeIn(dyadic_grp), total_beats=12, frac=1.00)

        # Beat 10: Highlight glowing third-quarter burst tile!
        self.play_for_beat(10, Indicate(peak_tile, color=self.highlight(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Scene 14 (Physics-Informed DMD)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_sig), FadeOut(sig_hdr), FadeOut(c_sig), FadeOut(c_slow),
            FadeOut(dy_hdr), FadeOut(dyadic_grp), FadeOut(eq_mr))


# ---------------------------------------------------------------------------
# Scene 14: Physics-Informed DMD (piDMD) on Structured Matrix Manifolds (11 beats)
# ---------------------------------------------------------------------------

class PhysicsInformedDmdScene(SciVidScene):
    scene_id = "s14_physics_informed_dmd"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Create, DashedLine, DOWN, FadeIn, FadeOut, Indicate,
            ManimColor, MathTex, RIGHT, RoundedRectangle, Tex, UP,
            VGroup, VMobject, Write,
        )

        headline = Tex(
            r"Matrix manifolds lock physical conservation laws into $\mathbf{A}$",
            font_size=self.font_size, color=self.ink()
        ).to_edge(UP, buff=0.34)

        bm = conservative_advection_benchmark(n_x=16, n_t=60, noise_std=0.055, seed=41)
        steps = np.arange(len(bm["energy_unc"]), dtype=float)

        # Left framed plot: Rollout Energy E(k)/E(0) over 40 steps: Unconstrained decays vs Orthogonal piDMD flat at 1.00!
        ax_e, _, fr_e = _make_plot_axes(
            self, center=(-3.05, 0.20, 0.0), x_len=5.8, y_len=3.65,
            x_range=(0.0, 40.0, 10.0), y_range=(0.55, 1.15, 0.15))
        e_hdr = MathTex(r"\text{Energy Ratio } E_k / E_0", font_size=28, color=self.ink()).next_to(fr_e, UP, buff=0.12)
        xe_lab = MathTex(r"\text{Step } k", font_size=26, color=self.ink()).next_to(fr_e, DOWN, buff=0.12)
        ref_e = DashedLine(ax_e.c2p(0.0, 1.0), ax_e.c2p(40.0, 1.0), color=self.highlight(), stroke_width=2.0)

        c_unc = VMobject(color=self.accent_alt(), stroke_width=3.8).set_points_as_corners(
            [ax_e.c2p(float(k), max(0.56, min(1.14, float(v)))) for k, v in zip(steps, bm["energy_unc"])])
        c_orth = VMobject(color=ManimColor("#4ADE80"), stroke_width=4.2).set_points_as_corners(
            [ax_e.c2p(float(k), max(0.56, min(1.14, float(v)))) for k, v in zip(steps, bm["energy_orth"])])

        leg_u = _legend_entry(self, "Unconstrained DMD", self.accent_alt()).scale(0.70).move_to(ax_e.c2p(22.0, 0.68))
        leg_o = _legend_entry(self, "Orthogonal piDMD", ManimColor("#4ADE80")).scale(0.70).move_to(ax_e.c2p(22.0, 1.09))

        # Right panel: 3 crisp physics manifold cards (Orthogonal, Symmetric/Skew, Circulant Fourier)
        m_specs = [
            (r"\mathbf{A}^\top\mathbf{A} = \mathbf{I}", "Conservative (Procrustes)", ManimColor("#4ADE80")),
            (r"\mathbf{A} = \pm\mathbf{A}^\top", "Self-adjoint or Skew", self.accent()),
            (r"\mathbf{A} = \mathcal{F}^*\mathbf{D}\mathcal{F}", "Shift-invariant (Circulant)", self.highlight()),
        ]
        m_cards = VGroup()
        for idx, (eq_s, sub_s, col) in enumerate(m_specs):
            y_c = 1.45 - idx * 1.32
            box = RoundedRectangle(
                corner_radius=0.12, width=5.35, height=1.12,
                fill_color=ManimColor("#161D2B"), fill_opacity=0.95,
                stroke_color=col, stroke_width=2.2).move_to([3.35, y_c, 0.0])
            mt = MathTex(eq_s, font_size=30, color=col).move_to([3.35, y_c + 0.22, 0.0])
            st = self.make_text(sub_s, color=self.ink()).scale(0.62).move_to([3.35, y_c - 0.26, 0.0])
            m_cards.add(VGroup(box, mt, st))

        eq_pi = VGroup(
            MathTex(r"\mathbf{A}_{\mathrm{pi}}", font_size=36, color=ManimColor("#4ADE80")),
            MathTex(r"=", font_size=36, color=self.ink()),
            MathTex(r"\arg\min_{\mathbf{A}\in\mathcal{M}}\|\mathbf{X}' - \mathbf{A}\mathbf{X}\|_F", font_size=36, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.30)

        # Beat 0 & 1: Headline + piDMD manifold objective equation
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr_e), FadeIn(e_hdr), FadeIn(xe_lab), Create(ref_e), total_beats=11, frac=1.00)
        self.play_for_beat(1, Write(eq_pi), total_beats=11, frac=1.00)

        # Beat 2 & 3: Unconstrained noisy DMD leaks energy downward step after step
        self.play_for_beat(2, Create(c_unc), FadeIn(leg_u), total_beats=11, frac=1.00)
        self.play_for_beat(3, Indicate(c_unc, color=self.accent_alt(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 4 & 5: Reveal Orthogonal/Unitary Procrustes manifold card
        self.play_for_beat(4, FadeIn(m_cards[0]), total_beats=11, frac=1.00)
        self.play_for_beat(5, Indicate(m_cards[0], color=ManimColor("#4ADE80"), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 6: Orthogonal piDMD energy stays flat at 1.00 across 40 steps!
        self.play_for_beat(6, Create(c_orth), FadeIn(leg_o), total_beats=11, frac=1.00)

        # Beat 7: Reveal Symmetric / Skew-symmetric manifold card
        self.play_for_beat(7, FadeIn(m_cards[1]), total_beats=11, frac=1.00)

        # Beat 8 & 9: Reveal Shift-invariant Circulant Fourier manifold card & highlight parameter reduction
        self.play_for_beat(8, FadeIn(m_cards[2]), total_beats=11, frac=1.00)
        self.play_for_beat(9, Indicate(m_cards[2], color=self.highlight(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 10: Smooth fade out into Scene 15 (Workflow Recap & Closing)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_e), FadeOut(e_hdr), FadeOut(xe_lab), FadeOut(ref_e),
            FadeOut(c_unc), FadeOut(c_orth), FadeOut(leg_u), FadeOut(leg_o),
            FadeOut(m_cards), FadeOut(eq_pi))


# ---------------------------------------------------------------------------
# Scene 15: 4-Step DMD Pipeline, Method Selector & URL-Free Closing (10 beats)
# ---------------------------------------------------------------------------

class DmdWorkflowRecapScene(SciVidScene):
    scene_id = "s15_dmd_workflow_recap"
    default_duration_s = 68.0

    def construct(self):
        from manim import (
            Arrow, DOWN, FadeIn, FadeOut, ManimColor, MathTex, RIGHT,
            RoundedRectangle, UP, VGroup,
        )

        headline = self.make_text("Match your DMD variant to your data physics")
        headline.to_edge(UP, buff=0.34)

        # Top row: 4-step Core DMD Pipeline boxes
        pipe_specs = [
            ("1. Snapshots & SVD", r"\mathbf{X}, \mathbf{X}' \to \mathbf{U}_r\boldsymbol{\Sigma}_r\mathbf{V}_r^*", self.accent()),
            ("2. Reduced Modes", r"\tilde{\mathbf{A}}\mathbf{W}=\mathbf{W}\boldsymbol{\Lambda},\;\boldsymbol{\Phi}", self.highlight()),
            ("3. Rates & Weights", r"\omega_j=\tfrac{\ln\mu_j}{\Delta t},\;\mathbf{b}_{\mathrm{opt}}", ManimColor("#4ADE80")),
            ("4. Forecast & Variant", r"\mathbf{x}(t)=\sum b_j\boldsymbol{\phi}_j e^{\omega_j t}", self.accent_alt()),
        ]
        pipe_cards = VGroup()
        pipe_borders = []
        xs_p = [-4.74, -1.58, 1.58, 4.74]
        for idx, (st_title, st_eq, col) in enumerate(pipe_specs):
            box = RoundedRectangle(
                corner_radius=0.12, width=2.96, height=1.42,
                fill_color=ManimColor("#161D2B"), fill_opacity=0.95,
                stroke_color=ManimColor("#3A4760"), stroke_width=2.0).move_to([xs_p[idx], 1.52, 0.0])
            t_top = self.make_text(st_title, color=col).scale(0.56).move_to([xs_p[idx], 1.88, 0.0])
            t_eq = MathTex(st_eq, font_size=22, color=self.ink()).move_to([xs_p[idx], 1.22, 0.0])
            pipe_borders.append((box, col))
            pipe_cards.add(VGroup(box, t_top, t_eq))

        # Middle row: 4 Variant Selector cards
        var_specs = [
            ("Nonlinear / Chaos", "EDMD + Ridge, Hankel, HAVOK", self.accent()),
            ("Control Inputs", "DMDc separating A and B", self.highlight()),
            ("Noise / Bursts", "fbDMD, TLS, spDMD, mrDMD", self.accent_alt()),
            ("Physics Laws", "piDMD Procrustes & Circulant", ManimColor("#4ADE80")),
        ]
        var_cards = VGroup()
        var_borders = []
        for idx, (vt_title, vt_sub, col) in enumerate(var_specs):
            box = RoundedRectangle(
                corner_radius=0.12, width=2.96, height=1.22,
                fill_color=ManimColor("#161D2B"), fill_opacity=0.95,
                stroke_color=ManimColor("#3A4760"), stroke_width=2.0).move_to([xs_p[idx], -0.22, 0.0])
            t_top = self.make_text(vt_title, color=col).scale(0.56).move_to([xs_p[idx], 0.08, 0.0])
            t_sub = self.make_text(vt_sub, color=self.ink()).scale(0.36).move_to([xs_p[idx], -0.44, 0.0])
            var_borders.append((box, col))
            var_cards.add(VGroup(box, t_top, t_sub))

        # URL-free closing banner and footer pointing cleanly to links below
        cta_box = RoundedRectangle(
            corner_radius=0.14, width=11.6, height=0.96,
            fill_color=ManimColor("#141E30"), fill_opacity=0.95,
            stroke_color=self.highlight(), stroke_width=2.6).move_to([0.0, -1.82, 0.0])
        cta_txt = self.make_text("Hands-on DMD Studio (33 Slides and Labs)", color=self.highlight()).scale(0.86).move_to(cta_box.get_center())
        footer = self.make_text("Hands-on studio and open-source code linked below", color=self.accent()).scale(0.86).move_to([0.0, -2.92, 0.0])

        # Beat 0: Headline + 4-step pipeline grid
        self.play_for_beat(0, FadeIn(headline), FadeIn(pipe_cards), total_beats=10, frac=1.00)

        # Beat 1: Highlight Step 1 (Snapshots & SVD)
        self.play_for_beat(1, pipe_borders[0][0].animate.set_stroke(pipe_borders[0][1], width=3.8), total_beats=10, frac=1.00)

        # Beat 2: Highlight Step 2 (Reduced Modes)
        self.play_for_beat(
            2,
            pipe_borders[0][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            pipe_borders[1][0].animate.set_stroke(pipe_borders[1][1], width=3.8),
            total_beats=10, frac=1.00)

        # Beat 3: Highlight Step 3 (Rates & Weights)
        self.play_for_beat(
            3,
            pipe_borders[1][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            pipe_borders[2][0].animate.set_stroke(pipe_borders[2][1], width=3.8),
            total_beats=10, frac=1.00)

        # Beat 4: Highlight Step 4 + reveal variant selector row
        self.play_for_beat(
            4,
            pipe_borders[2][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            pipe_borders[3][0].animate.set_stroke(pipe_borders[3][1], width=3.8),
            FadeIn(var_cards),
            total_beats=10, frac=1.00)

        # Beat 5: Highlight Nonlinear / Chaos card (EDMD, Hankel, HAVOK)
        self.play_for_beat(
            5,
            pipe_borders[3][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            var_borders[0][0].animate.set_stroke(var_borders[0][1], width=3.8),
            total_beats=10, frac=1.00)

        # Beat 6: Highlight Control + Noise/Bursts cards
        self.play_for_beat(
            6,
            var_borders[0][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            var_borders[1][0].animate.set_stroke(var_borders[1][1], width=3.8),
            var_borders[2][0].animate.set_stroke(var_borders[2][1], width=3.8),
            total_beats=10, frac=1.00)

        # Beat 7: Highlight Physics Laws piDMD card + reveal gold Studio banner
        self.play_for_beat(
            7,
            var_borders[1][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            var_borders[2][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            var_borders[3][0].animate.set_stroke(var_borders[3][1], width=3.8),
            FadeIn(cta_box), FadeIn(cta_txt),
            total_beats=10, frac=1.00)

        # Beat 8: Reset border & reveal clean URL-free footer pointing below
        self.play_for_beat(
            8,
            var_borders[3][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            FadeIn(footer),
            total_beats=10, frac=1.00)

        # Beat 9: Calm sign-off hold then smooth fade out
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(pipe_cards), FadeOut(var_cards),
            FadeOut(cta_box), FadeOut(cta_txt), FadeOut(footer))
