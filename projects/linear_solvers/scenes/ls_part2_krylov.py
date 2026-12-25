"""Part II Manim scenes (s06 through s10): Stationary Smoothers, Conjugate Gradient,
GMRES & Arnoldi, MINRES & BiCGSTAB, and Preconditioning Eigenvalue Clustering."""

import math
import numpy as np

from scivid.manim_runner import SciVidScene
from ls_solvers import (
    _frame_axes,
    _legend_entry,
    _make_plot_axes,
    bicgstab_solve,
    conjugate_gradient,
    gmres_arnoldi,
    ilu0_factor,
    ilu_apply,
    make_advection_diffusion_2d,
    make_saddle_point_matrix,
    minres_lanczos,
    poisson_2d_matrix,
    stationary_smooth_1d,
    steepest_descent_solve,
)


# ---------------------------------------------------------------------------
# Scene 06: Stationary Splittings & High-Frequency Smoothing (11 beats)
# ---------------------------------------------------------------------------

class StationarySmoothersScene(SciVidScene):
    scene_id = "s06_stationary_smoothers"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Create, DashedVMobject, DOWN, FadeIn, FadeOut, Indicate, LEFT,
            ManimColor, MathTex, RIGHT, Transform, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Smoothers damp jagged waves but miss smooth ones")
        headline.to_edge(UP, buff=0.36)

        sm = stationary_smooth_1d(n=31, method="damped_jacobi", omega=2.0 / 3.0, n_sweeps=8)
        xs = sm["x"]

        # Left framed plot: mixed error wave before vs after 1, 3, 8 damped Jacobi sweeps
        ax, _, fr = _make_plot_axes(
            self, center=(-2.45, 0.15, 0.0), x_len=6.6, y_len=3.6,
            x_range=(0.0, 1.0, 0.25), y_range=(-0.55, 1.45, 0.5),
        )
        x_lab = MathTex("x", font_size=32, color=self.ink()).next_to(fr, DOWN, buff=0.14)
        y_lab = MathTex("e^{(k)}(x)", font_size=32, color=self.ink()).next_to(fr, UP, buff=0.12)

        def wave_mobj(arr, col, sw=3.6, dashed=False):
            pts = [ax.c2p(float(xv), max(-0.52, min(1.42, float(ev)))) for xv, ev in zip(xs, arr)]
            vm = VMobject(color=col, stroke_width=sw).set_points_as_corners(pts)
            return DashedVMobject(vm, num_dashes=32) if dashed else vm

        w0 = wave_mobj(sm["history"][0], self.accent_alt(), 3.6)
        w2 = wave_mobj(sm["history"][2], self.highlight(), 3.8)
        w8 = wave_mobj(sm["history"][8], self.accent(), 4.2)
        w_low_ref = wave_mobj(0.75 * np.sin(math.pi * xs), ManimColor("#94A3B8"), 2.2, dashed=True)

        # Right panel: Matrix splitting formulas + Jacobi / GS / SOR
        eq_split = VGroup(
            MathTex("A", font_size=34, color=self.accent()),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex("M - N", font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).move_to([3.70, 1.85, 0.0])

        eq_rho = MathTex(r"G = M^{-1}N, \quad \rho(G) < 1", font_size=28, color=self.ink()).move_to([3.70, 1.05, 0.0])
        eq_j = MathTex(r"\text{Jacobi: } M = D", font_size=28, color=self.accent()).move_to([3.70, 0.25, 0.0])
        eq_gs = MathTex(r"\text{Gauss-Seidel: } M = D + L", font_size=28, color=ManimColor("#4ADE80")).move_to([3.70, -0.45, 0.0])
        eq_sor = MathTex(r"\text{SOR: } M = \tfrac{1}{\omega}D + L", font_size=28, color=self.highlight()).move_to([3.70, -1.15, 0.0])

        sweep_lbl = MathTex(r"k = 0\text{ (jagged + smooth)}", font_size=26, color=self.accent_alt()).move_to(ax.c2p(0.50, 1.28))
        sweep_lbl2 = MathTex(r"k = 8\text{ (smooth arch remains)}", font_size=26, color=self.accent()).move_to(ax.c2p(0.50, 1.28))

        eq_iter = VGroup(
            MathTex("x^{(k+1)}", font_size=34, color=self.accent()),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex(r"G x^{(k)} + M^{-1}b", font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.30)

        # Beat 0 & 1: Headline + framed plot + splitting A = M - N + update rule
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr), FadeIn(x_lab), FadeIn(y_lab), total_beats=11, frac=1.00)
        self.play_for_beat(1, Write(eq_split), Write(eq_iter), total_beats=11, frac=1.00)

        # Beat 2: Spectral radius rho(G) < 1
        self.play_for_beat(2, Write(eq_rho), total_beats=11, frac=1.00)

        # Beat 3 & 4: Jacobi M = D and Gauss-Seidel M = D + L
        self.play_for_beat(3, Write(eq_j), total_beats=11, frac=1.00)
        self.play_for_beat(4, Write(eq_gs), total_beats=11, frac=1.00)

        # Beat 5: SOR relaxation weight omega
        self.play_for_beat(5, Write(eq_sor), total_beats=11, frac=1.00)

        # Beat 6: Reveal mixed jagged + smooth initial error wave
        self.play_for_beat(6, Create(w_low_ref), Create(w0), FadeIn(sweep_lbl), total_beats=11, frac=1.00)

        # Beat 7: 2 sweeps melt jagged high-frequency teeth fast!
        self.play_for_beat(7, Transform(w0, w2), total_beats=11, frac=1.00)

        # Beat 8: 8 sweeps leave the smooth low-frequency arch barely touched!
        self.play_for_beat(8, Transform(w0, w8), FadeOut(sweep_lbl), total_beats=11, frac=0.50)
        self.play_for_beat(8, FadeIn(sweep_lbl2), total_beats=11, frac=1.00)

        # Beat 9: Indicate remaining smooth error arch
        self.play_for_beat(9, Indicate(w0, color=self.accent(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 10: Smooth fade out into Conjugate Gradient (s07)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr), FadeOut(x_lab), FadeOut(y_lab),
            FadeOut(w_low_ref), FadeOut(w0), FadeOut(sweep_lbl2),
            FadeOut(eq_split), FadeOut(eq_rho), FadeOut(eq_j), FadeOut(eq_gs), FadeOut(eq_sor),
            FadeOut(eq_iter),
        )


# ---------------------------------------------------------------------------
# Scene 07: Conjugate Gradient, Krylov Subspace & Chebyshev Bound (12 beats)
# ---------------------------------------------------------------------------

class ConjugateGradientScene(SciVidScene):
    scene_id = "s07_conjugate_gradient"
    default_duration_s = 86.0

    def construct(self):
        from manim import (
            Axes, Create, DashedVMobject, DOWN, FadeIn, FadeOut, Indicate,
            LEFT, ManimColor, MathTex, RIGHT, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Conjugate directions step straight to the minimum")
        headline.to_edge(UP, buff=0.36)

        # Real SPD system (n = 36, kappa ~ 35) comparing Steepest Descent vs CG vs Chebyshev bound
        A = poisson_2d_matrix(6, 6)
        rng = np.random.default_rng(3)
        b = rng.standard_normal(A.shape[0])
        sd = steepest_descent_solve(A, b, tol=1e-10, max_iter=55)
        cg = conjugate_gradient(A, b, tol=1e-10, max_iter=55)
        eigs = np.linalg.eigvalsh(A)
        kap = float(eigs[-1] / eigs[0])
        q_cheb = (math.sqrt(kap) - 1.0) / (math.sqrt(kap) + 1.0)

        x_min, x_max = 0.0, 42.0
        y_min, y_max = -11.0, 0.8
        ax = Axes(
            x_range=[x_min, x_max, 10.0], y_range=[y_min, y_max, 2.0],
            x_length=6.4, y_length=3.6,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False},
        ).move_to([-2.40, 0.15, 0.0])
        fr = _frame_axes(self, ax, (x_min, x_max), (y_min, y_max), 2.1)
        x_lab = MathTex(r"\text{Iteration } k", font_size=30, color=self.ink()).next_to(fr, DOWN, buff=0.14)
        y_lab = MathTex(r"\log_{10}\|r_k\|_2/\|b\|_2", font_size=28, color=self.ink()).next_to(fr, UP, buff=0.12)

        def log_curve(arr, col, sw=4.0, dashed=False):
            ks = np.arange(len(arr), dtype=float)
            mask = ks <= x_max
            x_vals = np.clip(ks[mask], x_min + 0.20, x_max - 0.20)
            y_raw = np.array([math.log10(max(float(v), 1e-12)) for v in arr[mask]], dtype=float)
            y_vals = np.clip(y_raw, y_min + 0.25, y_max - 0.25)
            pts = [ax.c2p(float(xv), float(yv)) for xv, yv in zip(x_vals, y_vals)]
            vm = VMobject(color=col, stroke_width=sw).set_points_as_corners(pts)
            return DashedVMobject(vm, num_dashes=26) if dashed else vm

        c_sd = log_curve(sd["rel_res"], self.accent_alt(), 3.8)
        c_cg = log_curve(cg["rel_res"], ManimColor("#4ADE80"), 4.4)
        ks_ch = np.arange(0, 43, dtype=float)
        cheb_vals = np.minimum(1.0, 2.0 * (q_cheb ** ks_ch))
        c_cheb = log_curve(cheb_vals, self.highlight(), 2.8, dashed=True)

        leg_sd = _legend_entry(self, "Steepest Descent", self.accent_alt()).scale(0.76).move_to([3.65, 1.95, 0.0])
        leg_cg = _legend_entry(self, "Conjugate Gradient", ManimColor("#4ADE80")).scale(0.76).next_to(leg_sd, DOWN, buff=0.20, aligned_edge=LEFT)
        leg_ch = _legend_entry(self, "Chebyshev Bound", self.highlight()).scale(0.76).next_to(leg_cg, DOWN, buff=0.20, aligned_edge=LEFT)

        eq_kry = MathTex(r"\mathcal{K}_k = \mathrm{span}\{r_0, Ar_0, \dots, A^{k-1}r_0\}", font_size=26, color=self.accent()).move_to([3.65, 0.25, 0.0])
        eq_conj = MathTex(r"p_i^T A p_j = 0 \;\;(i \neq j)", font_size=28, color=ManimColor("#4ADE80")).move_to([3.65, -0.50, 0.0])
        eq_ab = MathTex(r"\alpha_k = \frac{r_k^T r_k}{p_k^T A p_k}, \quad \beta_k = \frac{r_{k+1}^T r_{k+1}}{r_k^T r_k}", font_size=26, color=self.ink()).move_to([3.65, -1.35, 0.0])

        eq_bound = MathTex(
            r"\frac{\|e_k\|_A}{\|e_0\|_A} \le 2\left(\frac{\sqrt{\kappa_2(A)} - 1}{\sqrt{\kappa_2(A)} + 1}\right)^k",
            font_size=34, color=self.highlight(),
        ).to_edge(DOWN, buff=0.28)

        # Beat 0 & 1: Headline + Krylov subspace definition
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr), FadeIn(x_lab), FadeIn(y_lab), total_beats=12, frac=1.00)
        self.play_for_beat(1, Write(eq_kry), total_beats=12, frac=1.00)

        # Beat 2 & 3: Energy norm optimality + steepest descent curve
        self.play_for_beat(2, Create(c_sd), FadeIn(leg_sd), total_beats=12, frac=1.00)
        self.play_for_beat(3, Indicate(c_sd, color=self.accent_alt(), scale_factor=1.0), Indicate(leg_sd, color=self.accent_alt()), total_beats=12, frac=1.00)

        # Beat 4: A-conjugate search directions p_i^T A p_j = 0
        self.play_for_beat(4, Write(eq_conj), total_beats=12, frac=1.00)

        # Beat 5 & 6: Step alpha_k, conjugacy beta_k + 4-vector short recurrence
        self.play_for_beat(5, Write(eq_ab), total_beats=12, frac=1.00)
        self.play_for_beat(6, Indicate(eq_ab, color=self.accent()), total_beats=12, frac=1.00)

        # Beat 7: Chebyshev upper bound formula + dashed bound curve
        self.play_for_beat(7, Write(eq_bound), Create(c_cheb), FadeIn(leg_ch), total_beats=12, frac=1.00)

        # Beat 8 & 9: Real CG curve diving straight past Steepest Descent to 1e-10!
        self.play_for_beat(8, Create(c_cg), FadeIn(leg_cg), total_beats=12, frac=1.00)
        self.play_for_beat(9, Indicate(c_cg, color=ManimColor("#4ADE80"), scale_factor=1.0), Indicate(leg_cg, color=ManimColor("#4ADE80")), total_beats=12, frac=1.00)

        # Beat 10: SPD requirement highlight
        self.play_for_beat(10, Indicate(eq_conj, color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into GMRES & Arnoldi (s08)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr), FadeOut(x_lab), FadeOut(y_lab),
            FadeOut(c_sd), FadeOut(c_cg), FadeOut(c_cheb),
            FadeOut(leg_sd), FadeOut(leg_cg), FadeOut(leg_ch),
            FadeOut(eq_kry), FadeOut(eq_conj), FadeOut(eq_ab), FadeOut(eq_bound),
        )


# ---------------------------------------------------------------------------
# Scene 08: Nonsymmetric GMRES, Arnoldi Basis & Restarted GMRES(m) (12 beats)
# ---------------------------------------------------------------------------

class GmresArnoldiScene(SciVidScene):
    scene_id = "s08_gmres_arnoldi"
    default_duration_s = 86.0

    def construct(self):
        from manim import (
            Axes, Create, DOWN, FadeIn, FadeOut, Indicate, LEFT, ManimColor,
            MathTex, RIGHT, Square, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Arnoldi shrinks nonsymmetric residuals step by step")
        headline.to_edge(UP, buff=0.36)

        # Real nonsymmetric skew-perturbed matrix A = A_sym + gamma S (n = 36)
        A_ns = make_advection_diffusion_2d(6, 6, peclet=7.0)
        rng = np.random.default_rng(9)
        b_ns = rng.standard_normal(A_ns.shape[0])
        g_full = gmres_arnoldi(A_ns, b_ns, restart=None, tol=1e-10, max_iter=42)
        g_m12 = gmres_arnoldi(A_ns, b_ns, restart=12, tol=1e-10, max_iter=42)
        g_m5 = gmres_arnoldi(A_ns, b_ns, restart=5, tol=1e-10, max_iter=42)

        # Left framed residual plot
        ax = Axes(
            x_range=[0.0, 42.0, 10.0], y_range=[-11.0, 0.8, 2.0],
            x_length=6.4, y_length=3.6,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False},
        ).move_to([-2.40, 0.15, 0.0])
        fr = _frame_axes(self, ax, (0.0, 42.0), (-11.0, 0.8), 2.1)
        x_lab = MathTex(r"\text{Iteration } k", font_size=30, color=self.ink()).next_to(fr, DOWN, buff=0.14)
        y_lab = MathTex(r"\log_{10}\|r_k\|_2/\|b\|_2", font_size=28, color=self.ink()).next_to(fr, UP, buff=0.12)

        def log_curve(arr, col, sw=4.0):
            pts = [ax.c2p(float(k), max(-10.8, min(0.6, math.log10(max(float(v), 1e-12)))))
                   for k, v in enumerate(arr[:43])]
            return VMobject(color=col, stroke_width=sw).set_points_as_corners(pts)

        c_full = log_curve(g_full["rel_res"], ManimColor("#4ADE80"), 4.4)
        c_m12 = log_curve(g_m12["rel_res"], self.highlight(), 3.8)
        c_m5 = log_curve(g_m5["rel_res"], self.accent_alt(), 3.8)

        # Right panel: Upper Hessenberg H_bar_k schematic (5x4 grid) + memory scaling
        cell = 0.42
        hx0, hy0 = 2.95, 1.85
        h_grid = VGroup()
        for r in range(5):
            for c in range(4):
                sq = Square(side_length=cell - 0.04).move_to([hx0 + c * cell, hy0 - r * cell, 0.0])
                if r <= c + 1:
                    col = self.highlight() if r == c + 1 else self.accent()
                    sq.set_fill(col, opacity=0.48).set_stroke(col, width=1.4)
                else:
                    sq.set_fill(ManimColor("#141B27"), opacity=0.90).set_stroke(ManimColor("#3B4A62"), width=1.0)
                h_grid.add(sq)
        h_hdr = MathTex(r"\bar{H}_k\text{ (Upper Hessenberg)}", font_size=26, color=self.accent()).next_to(h_grid, UP, buff=0.14)

        eq_xk = MathTex(r"x_k = x_0 + Q_k y_k", font_size=26, color=self.accent()).move_to([3.65, -0.42, 0.0])

        leg_f = _legend_entry(self, "Full GMRES", ManimColor("#4ADE80")).scale(0.74).move_to([3.65, -0.94, 0.0])
        leg_12 = _legend_entry(self, "GMRES(12)", self.highlight()).scale(0.74).next_to(leg_f, DOWN, buff=0.15, aligned_edge=LEFT)
        leg_5 = _legend_entry(self, "GMRES(5)", self.accent_alt()).scale(0.74).next_to(leg_12, DOWN, buff=0.15, aligned_edge=LEFT)

        eq_asym = MathTex(r"A = A_{\mathrm{sym}} + \gamma S", font_size=26, color=ManimColor("#4ADE80")).move_to([3.65, -2.38, 0.0])

        eq_arn_h = VGroup(
            MathTex(r"A Q_k", font_size=34, color=self.accent()),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex(r"Q_{k+1}\bar{H}_k,", font_size=34, color=self.accent()),
        ).arrange(RIGHT, buff=0.18)
        eq_arn_min = MathTex(r"\|r_k\|_2 = \min", font_size=34, color=self.highlight())
        eq_arn = VGroup(eq_arn_h, eq_arn_min).arrange(RIGHT, buff=0.38).to_edge(DOWN, buff=0.30)

        eq_mem = MathTex(r"\text{GMRES}(m):\;\; \text{RAM } \mathcal{O}(mn), \quad \text{Orthog. } \mathcal{O}(m^2 n)", font_size=28, color=self.highlight()).to_edge(DOWN, buff=0.30)

        # Beat 0 & 1: Headline + framed plot + Euclidean minimum-residual rule
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr), FadeIn(x_lab), FadeIn(y_lab), total_beats=12, frac=1.00)
        self.play_for_beat(1, Write(eq_arn_min), total_beats=12, frac=1.00)

        # Beat 2 & 3: Upper Hessenberg H_bar_k schematic + Arnoldi relation A Q_k = Q_{k+1} H_bar_k
        self.play_for_beat(2, FadeIn(h_hdr), FadeIn(h_grid), total_beats=12, frac=1.00)
        self.play_for_beat(3, Write(eq_arn_h), Indicate(h_grid, color=self.accent()), total_beats=12, frac=1.00)

        # Beat 4: Reduced least-squares on H_bar_k -> highlight minimum-residual rule
        self.play_for_beat(4, Indicate(eq_arn_min, color=self.highlight()), Indicate(h_grid, color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 5: Show x_k = x_0 + Q_k y_k update and highlight ||r_k||_2 = min (zero premature curve hold!)
        self.play_for_beat(5, Write(eq_xk), Indicate(eq_arn_min, color=ManimColor("#4ADE80")), total_beats=12, frac=1.00)

        # Beat 6: RIGHT on beat saying "Watch that steady descent on A = A_sym + gamma S", draw Full GMRES & display A = A_sym + gamma S!
        self.play_for_beat(6, Create(c_full), FadeIn(leg_f), total_beats=12, frac=0.72, max_anim_s=3.4)
        self.play_for_beat(6, Write(eq_asym), Indicate(leg_f, color=ManimColor("#4ADE80")), total_beats=12, frac=1.00)

        # Beat 7 & 8: Swap bottom equation cleanly -> restart memory scaling O(m n), O(m^2 n)
        self.play_for_beat(7, FadeOut(eq_arn_h), FadeOut(eq_arn_min), total_beats=12, frac=0.35)
        self.play_for_beat(7, Write(eq_mem), total_beats=12, frac=1.00)
        self.play_for_beat(8, Indicate(eq_mem, color=self.accent_alt()), Indicate(h_grid, color=self.accent_alt()), total_beats=12, frac=1.00)

        # Beat 9 & 10: Reveal restarted GMRES(12) and GMRES(5) showing plateau trade-off!
        self.play_for_beat(9, Create(c_m12), FadeIn(leg_12), total_beats=12, frac=1.00, max_anim_s=2.4)
        self.play_for_beat(10, Create(c_m5), FadeIn(leg_5), total_beats=12, frac=1.00, max_anim_s=2.4)

        # Beat 11: Smooth fade out into MINRES & BiCGSTAB (s09)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr), FadeOut(x_lab), FadeOut(y_lab),
            FadeOut(c_full), FadeOut(c_m12), FadeOut(c_m5),
            FadeOut(h_hdr), FadeOut(h_grid), FadeOut(eq_xk), FadeOut(eq_asym),
            FadeOut(leg_f), FadeOut(leg_12), FadeOut(leg_5),
            FadeOut(eq_mem),
        )


# ---------------------------------------------------------------------------
# Scene 09: MINRES (Symmetric Indefinite) & BiCGSTAB (Short Recurrence) (12 beats)
# ---------------------------------------------------------------------------

class MinresBicgstabScene(SciVidScene):
    scene_id = "s09_minres_and_bicgstab"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            Axes, Create, Dot, DOWN, FadeIn, FadeOut, Indicate, LEFT, Line,
            ManimColor, MathTex, RIGHT, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Short recurrences save memory on hard matrices")
        headline.to_edge(UP, buff=0.36)

        # Real symmetric indefinite saddle matrix + real nonsymmetric matrix
        A_sad, _, _ = make_saddle_point_matrix(16, 6)
        eigs_sad = np.linalg.eigvalsh(A_sad)
        rng = np.random.default_rng(17)
        b_sad = rng.standard_normal(A_sad.shape[0])
        mr = minres_lanczos(A_sad, b_sad, tol=1e-10, max_iter=36)

        A_ns = make_advection_diffusion_2d(6, 6, peclet=5.5)
        b_ns = rng.standard_normal(A_ns.shape[0])
        bcg = bicgstab_solve(A_ns, b_ns, tol=1e-10, max_iter=36)

        # Left framed plot: Residual convergence of MINRES & BiCGSTAB
        x_min, x_max = 0.0, 24.0
        y_min, y_max = -11.0, 1.0
        ax = Axes(
            x_range=[x_min, x_max, 6.0], y_range=[y_min, y_max, 2.0],
            x_length=6.3, y_length=3.5,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False},
        ).move_to([-2.45, 0.15, 0.0])
        fr = _frame_axes(self, ax, (x_min, x_max), (y_min, y_max), 2.1)
        x_lab = MathTex(r"\text{Iteration } k", font_size=30, color=self.ink()).next_to(fr, DOWN, buff=0.14)
        y_lab = MathTex(r"\log_{10}\|r_k\|_2/\|b\|_2", font_size=28, color=self.ink()).next_to(fr, UP, buff=0.12)

        def log_curve(arr, col, sw=4.2):
            ks = np.arange(len(arr), dtype=float)
            mask = ks <= x_max
            x_vals = np.clip(ks[mask], x_min + 0.15, x_max - 0.15)
            y_raw = np.array([math.log10(max(float(v), 1e-12)) for v in arr[mask]], dtype=float)
            y_vals = np.clip(y_raw, y_min + 0.25, y_max - 0.25)
            pts = [ax.c2p(float(xv), float(yv)) for xv, yv in zip(x_vals, y_vals)]
            return VMobject(color=col, stroke_width=sw).set_points_as_corners(pts)

        c_mr = log_curve(mr["rel_res"], self.accent(), 4.2)
        c_bcg = log_curve(bcg["rel_res"], self.highlight(), 4.0)

        # Right-top: Saddle-point block + real indefinite eigenvalue number line straddling 0!
        eq_sad = MathTex(r"\mathcal{A} = \begin{bmatrix} K & B^T \\ B & 0 \end{bmatrix}", font_size=32, color=self.accent()).move_to([3.65, 1.75, 0.0])
        spec_line = Line([1.85, 0.65, 0.0], [5.45, 0.65, 0.0], color=self.ink(), stroke_width=2.0)
        zero_tick = Line([2.90, 0.45, 0.0], [2.90, 0.85, 0.0], color=self.accent_alt(), stroke_width=2.6)
        zero_lbl = MathTex("0", font_size=24, color=self.accent_alt()).next_to(zero_tick, DOWN, buff=0.08)
        e_min, e_max = float(np.min(eigs_sad)), float(np.max(eigs_sad))
        eig_dots = VGroup()
        for ev in eigs_sad:
            frac = (float(ev) - e_min) / max(1e-9, e_max - e_min)
            px = 1.95 + frac * 3.40
            col = self.accent_alt() if ev < 0.0 else ManimColor("#4ADE80")
            eig_dots.add(Dot([px, 0.65, 0.0], radius=0.060, color=col))

        eq_lan = MathTex(r"\text{MINRES: } A Q_k = Q_{k+1}\bar{T}_k\;\;(5\text{ vecs})", font_size=25, color=self.accent()).move_to([3.65, -0.35, 0.0])
        eq_bcg = MathTex(r"\text{BiCGSTAB: } r_k = \psi_k(A)\phi_k(A)r_0\;\;(6\text{ vecs})", font_size=24, color=self.highlight()).move_to([3.65, -1.10, 0.0])
        eq_om = MathTex(r"\omega_k = \frac{(As_k)^T s_k}{(As_k)^T(As_k)}\;\;(2\text{ SpMVs})", font_size=25, color=self.ink()).to_edge(DOWN, buff=0.30)

        leg_mr = _legend_entry(self, "MINRES (indefinite)", self.accent()).scale(0.58)
        leg_mr.move_to(ax.c2p(0.7, -8.6), aligned_edge=LEFT)
        leg_bc = _legend_entry(self, "BiCGSTAB (nonsym)", self.highlight()).scale(0.58)
        leg_bc.next_to(leg_mr, DOWN, buff=0.14, aligned_edge=LEFT)

        # Beat 0 & 1: Headline + saddle-point block matrix
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr), FadeIn(x_lab), FadeIn(y_lab), total_beats=12, frac=1.00)
        self.play_for_beat(1, Write(eq_sad), total_beats=12, frac=1.00)

        # Beat 2 & 3: Mixed-sign eigenvalues straddling zero -> CG fails!
        self.play_for_beat(2, Create(spec_line), Create(zero_tick), FadeIn(zero_lbl), FadeIn(eig_dots), total_beats=12, frac=1.00)
        self.play_for_beat(3, Indicate(zero_tick, color=self.accent_alt()), total_beats=12, frac=1.00)

        # Beat 4 & 5: Symmetric Lanczos tridiagonal T_bar_k -> MINRES 5-vector constant memory + curve!
        self.play_for_beat(4, Write(eq_lan), total_beats=12, frac=1.00)
        self.play_for_beat(5, Create(c_mr), FadeIn(leg_mr), total_beats=12, frac=1.00)

        # Beat 6 & 7: Switch to nonsymmetric BiCGSTAB polynomial & 6-vector memory
        self.play_for_beat(6, Indicate(c_mr, color=self.accent(), scale_factor=1.0), Indicate(leg_mr, color=self.accent()), total_beats=12, frac=1.00)
        self.play_for_beat(7, Write(eq_bcg), total_beats=12, frac=1.00)

        # Beat 8 & 9: Degree-1 damping omega_k + real BiCGSTAB curve showing dips!
        self.play_for_beat(8, Write(eq_om), total_beats=12, frac=1.00)
        self.play_for_beat(9, Create(c_bcg), FadeIn(leg_bc), total_beats=12, frac=1.00)

        # Beat 10: Shared catch across bare Krylov loops
        self.play_for_beat(10, Indicate(c_bcg, color=self.highlight(), scale_factor=1.0), Indicate(leg_bc, color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Preconditioning Spectrum (s10)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr), FadeOut(x_lab), FadeOut(y_lab),
            FadeOut(c_mr), FadeOut(c_bcg), FadeOut(leg_mr), FadeOut(leg_bc),
            FadeOut(eq_sad), FadeOut(spec_line), FadeOut(zero_tick), FadeOut(zero_lbl), FadeOut(eig_dots),
            FadeOut(eq_lan), FadeOut(eq_bcg), FadeOut(eq_om),
        )


# ---------------------------------------------------------------------------
# Scene 10: Preconditioning Left/Right & Eigenvalue Clustering Around (1, 0) (11 beats)
# ---------------------------------------------------------------------------

class PreconditioningSpectrumScene(SciVidScene):
    scene_id = "s10_preconditioning_spectrum"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Axes, Circle, Create, Dot, DOWN, FadeIn, FadeOut, Indicate, LEFT,
            Line, ManimColor, MathTex, RIGHT, Transform, UP, VGroup, Write,
        )

        headline = self.make_text("Preconditioners cluster eigenvalues tightly around one")
        headline.to_edge(UP, buff=0.36)

        # Real 2D Poisson eigenvalues before vs after ILU(0) preconditioning!
        A = poisson_2d_matrix(6, 6)
        ilu = ilu0_factor(A)
        M_inv = np.column_stack([ilu_apply(ilu, np.eye(A.shape[0])[:, j]) for j in range(A.shape[0])])
        eigs_raw = np.linalg.eigvals(A)
        eigs_pc = np.linalg.eigvals(M_inv @ A)

        # Left framed complex eigenvalue plane
        ax = Axes(
            x_range=[-0.4, 8.2, 2.0], y_range=[-1.6, 1.6, 0.8],
            x_length=6.6, y_length=3.6,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False},
        ).move_to([-2.35, 0.15, 0.0])
        fr = _frame_axes(self, ax, (-0.4, 8.2), (-1.6, 1.6), 2.1)
        ax_re = Line(ax.c2p(-0.4, 0.0), ax.c2p(8.2, 0.0), color=self.ink(), stroke_width=1.2, stroke_opacity=0.45)
        ax_im = Line(ax.c2p(0.0, -1.6), ax.c2p(0.0, 1.6), color=self.ink(), stroke_width=1.2, stroke_opacity=0.45)
        x_lab = MathTex(r"\operatorname{Re}\,\lambda", font_size=30, color=self.ink()).next_to(fr, DOWN, buff=0.14)
        y_lab = MathTex(r"\operatorname{Im}\,\lambda", font_size=30, color=self.ink()).next_to(fr, UP, buff=0.12)

        # Target point (1, 0) cluster ring
        one_ring = Circle(radius=0.38, color=ManimColor("#4ADE80"), stroke_width=2.4).move_to(ax.c2p(1.0, 0.0))
        one_lbl = MathTex("(1, 0)", font_size=26, color=ManimColor("#4ADE80")).next_to(one_ring, UP, buff=0.10)

        dots_raw = VGroup(*[
            Dot(ax.c2p(float(ev.real), float(ev.imag)), radius=0.070, color=self.accent_alt())
            for ev in eigs_raw
        ])
        dots_pc = VGroup(*[
            Dot(ax.c2p(float(ev.real), float(ev.imag)), radius=0.070, color=ManimColor("#4ADE80"))
            for ev in eigs_pc
        ])

        kap_raw = float(np.max(np.abs(eigs_raw)) / np.min(np.abs(eigs_raw)))
        kap_pc = float(np.max(np.abs(eigs_pc)) / np.min(np.abs(eigs_pc)))

        # Right panel: Left vs Right preconditioning + kappa drop
        eq_left = MathTex(r"\text{Left: } M^{-1}Ax = M^{-1}b", font_size=29, color=self.accent()).move_to([3.70, 1.75, 0.0])
        eq_right = MathTex(r"\text{Right: } AM^{-1}y = b,\; x = M^{-1}y", font_size=26, color=self.highlight()).move_to([3.70, 0.90, 0.0])
        eq_res = MathTex(r"\text{Right keeps true } \|b - Ax_k\|_2", font_size=25, color=self.ink()).move_to([3.70, 0.05, 0.0])
        eq_fgm = MathTex(r"\text{Allows flexible FGMRES}", font_size=25, color=self.accent()).move_to([3.70, -0.65, 0.0])
        kap_tag = MathTex(rf"\kappa:\; {kap_raw:.1f} \;\longrightarrow\; {kap_pc:.1f}", font_size=30, color=ManimColor("#4ADE80")).move_to([3.70, -1.55, 0.0])

        eq_spec = MathTex(r"\Lambda(M^{-1}A) \approx \{1\}", font_size=38, color=ManimColor("#4ADE80")).to_edge(DOWN, buff=0.30)

        # Beat 0 & 1: Headline + eigenvalue plane
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr), FadeIn(ax_re), FadeIn(ax_im), FadeIn(x_lab), FadeIn(y_lab), total_beats=11, frac=1.00)
        self.play_for_beat(1, Create(one_ring), FadeIn(one_lbl), total_beats=11, frac=1.00)

        # Beat 2 & 3: Left vs Right preconditioning
        self.play_for_beat(2, Write(eq_left), total_beats=11, frac=1.00)
        self.play_for_beat(3, Write(eq_right), total_beats=11, frac=1.00)

        # Beat 4 & 5: True residual & FGMRES benefits of right preconditioning
        self.play_for_beat(4, Write(eq_res), total_beats=11, frac=1.00)
        self.play_for_beat(5, Write(eq_fgm), total_beats=11, frac=1.00)

        # Beat 6: Reveal scattered raw eigenvalues of A!
        self.play_for_beat(6, FadeIn(dots_raw), total_beats=11, frac=1.00)

        # Beat 7: Animate all eigenvalues rushing inward to pack around (1, 0)!
        self.play_for_beat(7, Transform(dots_raw, dots_pc), Write(eq_spec), total_beats=11, frac=1.00)

        # Beat 8 & 9: Reveal condition number drop + highlight tight cluster
        self.play_for_beat(8, Write(kap_tag), total_beats=11, frac=1.00)
        self.play_for_beat(9, Indicate(one_ring, color=ManimColor("#4ADE80")), Indicate(kap_tag, color=self.highlight()), total_beats=11, frac=1.00)

        # Beat 10: Smooth handoff into Part III (ILU & ICC)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr), FadeOut(ax_re), FadeOut(ax_im), FadeOut(x_lab), FadeOut(y_lab),
            FadeOut(one_ring), FadeOut(one_lbl), FadeOut(dots_raw),
            FadeOut(eq_left), FadeOut(eq_right), FadeOut(eq_res), FadeOut(eq_fgm),
            FadeOut(kap_tag), FadeOut(eq_spec),
        )
