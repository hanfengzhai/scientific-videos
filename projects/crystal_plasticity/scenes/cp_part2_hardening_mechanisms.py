"""Part II Manim scenes (s06 through s10): Phenomenological Hardening, Taylor & Kocks-Mecking,
BCC Non-Schmid Plasticity, Mechanical Twinning & Cyclic Backstress, and 3D Nye Tensor & GNDs."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from cp_solvers import (
    ViscoplasticAndHardening,
    _frame_axes,
    _make_cube_wireframe,
    _make_plot_axes,
    _math_legend_entry,
    _vec_arrow3d,
    bcc_non_schmid_yield,
    bent_beam_nye_gnd,
    integrate_cyclic_backstress,
    integrate_kocks_mecking,
    integrate_phenomenological_hardening,
    integrate_twinning_twip,
)


# ---------------------------------------------------------------------------
# Scene 06: Phenomenological Hardening (Voce-Kalidindi, PAN, Latent q) (11 beats)
# ---------------------------------------------------------------------------

class PhenomenologicalHardeningScene(SciVidScene):
    scene_id = "s06_phenomenological_hardening"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Create, DashedLine, DashedVMobject, DOWN, FadeIn, FadeOut, Indicate,
            LEFT, ManimColor, MathTex, RIGHT, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Slip raises resistance on active and crossing planes")
        headline.to_edge(UP, buff=0.34)

        hard = integrate_phenomenological_hardening(h0=320.0, g0=60.0, g_inf=168.0, exp_a=2.0, latent_q=1.4, gamma_max=0.50, n_steps=180)
        eps = hard["eps"]
        gam = hard["gamma"]

        # Left 4-spine plot: Macroscopic stress-strain sigma(eps)
        ax_l, box_l, fr_l = _make_plot_axes(
            self, center=(-3.30, 0.35, 0.0), x_len=5.35, y_len=3.65,
            x_range=(0.0, 0.165, 0.055), y_range=(0.0, 720.0, 180.0),
            x_ticks=(0, 0.08, 0.16), y_ticks=(0, 300, 600),
        )
        xl_lab = MathTex(r"\varepsilon = \gamma / M", font_size=26, color=self.ink()).next_to(fr_l, DOWN, buff=0.10).set_x(box_l.get_center()[0])
        yl_lab = MathTex(r"\sigma\;[\mathrm{MPa}]", font_size=26, color=self.ink()).next_to(box_l, UP, buff=0.10)

        def make_curve(ax, xs, ys, x_hi, y_hi, col, sw=3.8):
            pts = [ax.c2p(float(x), float(np.clip(y, 0.0, y_hi * 0.99))) for x, y in zip(xs, ys) if x <= x_hi and y <= y_hi]
            return VMobject(color=col, stroke_width=sw).set_points_as_corners(pts)

        c_lin = DashedVMobject(make_curve(ax_l, eps, hard["sigma_linear"], 0.165, 710.0, self.highlight(), 2.8), num_dashes=26)
        c_voc = make_curve(ax_l, eps, hard["sigma_voce"], 0.165, 710.0, self.accent(), 3.8)
        c_pan = make_curve(ax_l, eps, hard["sigma_pan"], 0.165, 710.0, self.accent_alt(), 3.8)
        sat_line = DashedLine(ax_l.c2p(0.0, hard["sigma_sat"]), ax_l.c2p(0.165, hard["sigma_sat"]),
                              color=ManimColor("#8FA4C2"), stroke_width=1.8)
        sat_lbl = MathTex(r"M g_\infty", font_size=22, color=ManimColor("#B8C7DC")).move_to(ax_l.c2p(0.149, hard["sigma_sat"] + 32.0))

        leg_l = VGroup(
            _math_legend_entry(self, r"\text{Linear}", self.highlight(), font_size=21),
            _math_legend_entry(self, r"\text{Voce}", self.accent(), font_size=21),
            _math_legend_entry(self, r"\text{PAN }\operatorname{sech}^2", self.accent_alt(), font_size=21),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.10).move_to(ax_l.c2p(0.118, 175.0))

        # Right 4-spine plot: Self g_1 vs Latent g_2 (q = 1.4)
        ax_r, box_r, fr_r = _make_plot_axes(
            self, center=(3.30, 0.35, 0.0), x_len=5.35, y_len=3.65,
            x_range=(0.0, 0.50, 0.125), y_range=(0.0, 240.0, 60.0),
            x_ticks=(0, 0.25, 0.5), y_ticks=(0, 120, 240),
        )
        xr_lab = MathTex(r"\text{Primary slip }\gamma", font_size=26, color=self.ink()).next_to(fr_r, DOWN, buff=0.10).set_x(box_r.get_center()[0])
        yr_lab = MathTex(r"g^\alpha\;[\mathrm{MPa}]", font_size=26, color=self.ink()).next_to(box_r, UP, buff=0.10)

        c_self = make_curve(ax_r, gam, hard["voce_self"], 0.50, 236.0, self.accent(), 3.8)
        c_lat = make_curve(ax_r, gam, hard["voce_latent"], 0.50, 236.0, ManimColor("#4ADE80"), 4.0)

        leg_r = VGroup(
            _math_legend_entry(self, r"\text{Latent } g_2\;(q=1.4)", ManimColor("#4ADE80"), font_size=21),
            _math_legend_entry(self, r"\text{Self } g_1\;(q=1.0)", self.accent(), font_size=21),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to(ax_r.c2p(0.32, 52.0))

        eq_voce = MathTex(
            r"\dot{g}^\alpha = \sum_{\beta} h_{\alpha\beta} |\dot{\gamma}^\beta|, \qquad h_{\alpha\beta} = q_{\alpha\beta}\,h_0 \left|\frac{g_\infty - g^\beta}{g_\infty - g_0}\right|^a",
            font_size=29, color=self.ink(),
        ).to_edge(DOWN, buff=0.24)
        eq_pan = MathTex(
            r"h_{\alpha\beta} = q_{\alpha\beta}\,h_0 \operatorname{sech}^2\!\left(\frac{h_0 \Gamma}{g_\infty - g_0}\right), \qquad q_{\alpha\beta} \in [1.0,\, 1.4]",
            font_size=29, color=self.highlight(),
        ).to_edge(DOWN, buff=0.24)

        # Beat 0 & 1: Headline + hardening evolution rate equation
        self.play_for_beat(0, FadeIn(headline), total_beats=11, frac=1.00)
        self.play_for_beat(1, Write(eq_voce), total_beats=11, frac=1.00)

        # Beat 2 & 3: Emphasize |gamma_dot| and Voce saturation structure
        self.play_for_beat(2, Indicate(eq_voce, color=self.accent()), total_beats=11, frac=1.00)
        self.play_for_beat(3, FadeIn(fr_l), FadeIn(xl_lab), FadeIn(yl_lab), Create(sat_line), FadeIn(sat_lbl), total_beats=11, frac=1.00)

        # Beat 4: Draw Linear Stage II vs Voce-Kalidindi saturation curve
        self.play_for_beat(4, Create(c_lin), FadeIn(leg_l[0]), Create(c_voc), FadeIn(leg_l[1]), total_beats=11, frac=1.00)

        # Beat 5: Swap bottom equation cleanly (frac=0.35 -> 1.00) to PAN sech^2 + plot PAN curve
        self.play_for_beat(5, FadeOut(eq_voce), total_beats=11, frac=0.35)
        self.play_for_beat(5, Write(eq_pan), Create(c_pan), FadeIn(leg_l[2]), total_beats=11, frac=1.00)

        # Beat 6: Highlight PAN & Voce comparison
        self.play_for_beat(6, Indicate(c_voc, color=self.accent(), scale_factor=1.0), Indicate(c_pan, color=self.accent_alt(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 7: Reveal right self vs latent plot and draw Self g_1 (q = 1.0)
        self.play_for_beat(7, FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), total_beats=11, frac=0.50)
        self.play_for_beat(7, Create(c_self), FadeIn(leg_r[1]), total_beats=11, frac=1.00)

        # Beat 8: Draw Latent g_2 (q = 1.4) cleanly BEFORE 78% hero capture!
        self.play_for_beat(8, Create(c_lat), FadeIn(leg_r[0]), total_beats=11, frac=1.00)

        # Beat 9: Highlight Latent g_2 climbing faster than active g_1
        self.play_for_beat(
            9,
            Indicate(c_lat, color=ManimColor("#4ADE80"), scale_factor=1.0),
            Indicate(leg_r[0], color=ManimColor("#4ADE80")),
            total_beats=11, frac=1.00)

        # Beat 10: Smooth fade out into Scene 07 (Taylor & Kocks-Mecking)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_l), FadeOut(xl_lab), FadeOut(yl_lab),
            FadeOut(sat_line), FadeOut(sat_lbl), FadeOut(c_lin), FadeOut(c_voc), FadeOut(c_pan), FadeOut(leg_l),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab), FadeOut(c_self), FadeOut(c_lat), FadeOut(leg_r),
            FadeOut(eq_pan),
        )


# ---------------------------------------------------------------------------
# Scene 07: Taylor Passing Stress & Kocks-Mecking Dislocation Evolution (12 beats)
# ---------------------------------------------------------------------------

class TaylorKocksMeckingScene(SciVidScene):
    scene_id = "s07_taylor_and_kocks_mecking"
    default_duration_s = 86.0

    def construct(self):
        from manim import (
            Create, DOWN, FadeIn, FadeOut, Indicate, LEFT, ManimColor,
            MathTex, Rectangle, RIGHT, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Tangled dislocations multiply, block glide, and annihilate")
        headline.to_edge(UP, buff=0.34)

        km_300 = integrate_kocks_mecking(temp_k=300.0, k_storage=45.0, yc_over_b=9.0, eps_max=0.35, n_steps=160)
        km_500 = integrate_kocks_mecking(temp_k=500.0, k_storage=45.0, yc_over_b=9.0, eps_max=0.35, n_steps=160)

        # Left column: Top 4-spine sigma(eps), Bottom 4-spine log10(rho / m^-2)
        ax_t, box_t, fr_t = _make_plot_axes(
            self, center=(-3.25, 1.53, 0.0), x_len=5.40, y_len=1.66,
            x_range=(0.0, 0.35, 0.0875), y_range=(0.0, 420.0, 140.0),
            x_ticks=None, y_ticks=(0, 200, 400),
        )
        yt_lab = MathTex(r"\sigma\;[\mathrm{MPa}]", font_size=24, color=self.ink()).next_to(box_t, UP, buff=0.07)

        ax_b, box_b, fr_b = _make_plot_axes(
            self, center=(-3.25, -0.84, 0.0), x_len=5.40, y_len=1.66,
            x_range=(0.0, 0.35, 0.0875), y_range=(12.0, 15.2, 1.0),
            x_ticks=(0, 0.17, 0.35), y_ticks=(12, 14, 15),
        )
        xb_lab = MathTex(r"\text{Plastic strain }\varepsilon", font_size=24, color=self.ink()).next_to(fr_b, DOWN, buff=0.08).set_x(box_b.get_center()[0])
        yb_lab = MathTex(r"\log_{10}(\rho / \mathrm{m}^{-2})", font_size=23, color=self.ink()).next_to(box_b, UP, buff=0.07)

        def line_c(ax, xs, ys, y_lo, y_hi, col, sw=3.6):
            pts = [ax.c2p(float(x), float(np.clip(y, y_lo, y_hi))) for x, y in zip(xs, ys)]
            return VMobject(color=col, stroke_width=sw).set_points_as_corners(pts)

        s300 = line_c(ax_t, km_300["eps"], km_300["sigma"], 0.0, 415.0, self.accent(), 3.8)
        s500 = line_c(ax_t, km_500["eps"], km_500["sigma"], 0.0, 415.0, self.accent_alt(), 3.6)
        r300 = line_c(ax_b, km_300["eps"], km_300["log10_rho"], 12.02, 15.15, ManimColor("#4ADE80"), 3.8)
        r500 = line_c(ax_b, km_500["eps"], km_500["log10_rho"], 12.02, 15.15, self.accent_alt(), 3.6)

        leg_t = VGroup(
            _math_legend_entry(self, r"300\,\mathrm{K}", self.accent(), font_size=20),
            _math_legend_entry(self, r"500\,\mathrm{K}", self.accent_alt(), font_size=20),
        ).arrange(RIGHT, buff=0.28).move_to(ax_t.c2p(0.225, 72.0))

        # Right panel: 6 FCC interaction coefficients a_{alpha beta}
        panel_r = Rectangle(
            width=5.65, height=3.95, stroke_color=self.ink(), stroke_width=2.0,
            fill_color=ManimColor("#141B27"), fill_opacity=0.92,
        ).move_to([3.20, 0.28, 0.0])
        hdr_r = MathTex(r"\text{FCC Forest Interactions } a_{\alpha\beta}", font_size=29, color=self.highlight()).next_to(panel_r, UP, buff=0.10)

        bars = VGroup()
        bar_cols = [self.accent_alt(), self.highlight(), self.accent(), ManimColor("#4ADE80"), self.accent(), ManimColor("#4ADE80")]
        y_top = 1.72
        dy = 0.58
        x_bar0 = 2.45
        w_max = 2.65
        for idx, ((name, val, _), col) in enumerate(zip(ViscoplasticAndHardening.FCC_INTERACTIONS, bar_cols)):
            ry = y_top - idx * dy
            nm = self.make_text(name, color=self.ink()).scale(0.54).move_to([1.35, ry, 0.0])
            wb = max(0.10, (val / 0.65) * w_max)
            rc = Rectangle(width=wb, height=0.28, stroke_width=0.0, fill_color=col, fill_opacity=0.88).move_to([x_bar0 + 0.5 * wb, ry, 0.0])
            vt = MathTex(rf"{val:.3f}", font_size=21, color=col).move_to([5.55, ry, 0.0])
            bars.add(VGroup(nm, rc, vt))

        eq_tay = VGroup(
            MathTex(r"\tau_c^\alpha", font_size=34, color=self.accent()),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex(r"\alpha_{\mathrm{T}} \mu b \sqrt{\rho} = \mu b \sqrt{\sum_\beta a_{\alpha\beta}\rho^\beta}", font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.24)

        eq_km = VGroup(
            MathTex(r"\frac{d\rho}{d\gamma}", font_size=34, color=ManimColor("#4ADE80")),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex(r"\frac{1}{b}\!\left(\frac{\sqrt{\rho}}{K} - 2 y_c \rho\right), \qquad \rho_{\mathrm{sat}} = \frac{1}{4 K^2 y_c^2}", font_size=32, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.22)

        # Beat 0 & 1: Headline + Taylor forest passing stress equation
        self.play_for_beat(0, FadeIn(headline), total_beats=12, frac=1.00)
        self.play_for_beat(1, Write(eq_tay), total_beats=12, frac=1.00)

        # Beat 2: Emphasize Taylor variables mu, b, rho, alpha_T
        self.play_for_beat(2, Indicate(eq_tay, color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 3 & 4: Right FCC 6-class interaction bars (Collinear 0.625 towering!)
        self.play_for_beat(3, FadeIn(panel_r), FadeIn(hdr_r), FadeIn(bars), total_beats=12, frac=1.00)
        self.play_for_beat(4, Indicate(bars[0], color=self.accent_alt()), total_beats=12, frac=1.00)

        # Beat 5: Swap bottom equation cleanly (frac=0.35 -> 1.00) -> Kocks-Mecking storage minus recovery ODE
        self.play_for_beat(5, FadeOut(eq_tay), total_beats=12, frac=0.35)
        self.play_for_beat(5, Write(eq_km), total_beats=12, frac=1.00)

        # Beat 6 & 7: Highlight storage sqrt(rho)/(K b) and dipole annihilation -2 y_c rho / b
        self.play_for_beat(6, FadeIn(fr_t), FadeIn(yt_lab), FadeIn(fr_b), FadeIn(xb_lab), FadeIn(yb_lab), total_beats=12, frac=1.00)
        self.play_for_beat(7, Indicate(eq_km[2], color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 8: Draw 300 K copper curves AND 500 K thermal-recovery comparison curves BEFORE 78% hero capture!
        self.play_for_beat(8, Create(s300), Create(r300), FadeIn(leg_t[0]), total_beats=12, frac=0.50)
        self.play_for_beat(8, Create(s500), Create(r500), FadeIn(leg_t[1]), total_beats=12, frac=1.00)

        # Beat 9: Highlight Stage III saturation plateau where storage balances annihilation
        self.play_for_beat(
            9,
            Indicate(r300, color=ManimColor("#4ADE80"), scale_factor=1.0),
            Indicate(eq_km[2], color=self.highlight()),
            total_beats=12, frac=1.00)

        # Beat 10: Highlight 500 K coral curves dropping due to wider thermal annihilation distance y_c!
        self.play_for_beat(
            10,
            Indicate(s500, color=self.accent_alt(), scale_factor=1.0),
            Indicate(r500, color=self.accent_alt(), scale_factor=1.0),
            Indicate(leg_t[1], color=self.accent_alt()),
            total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Scene 08 (BCC Non-Schmid Plasticity)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_t), FadeOut(yt_lab), FadeOut(fr_b), FadeOut(xb_lab), FadeOut(yb_lab),
            FadeOut(s300), FadeOut(s500), FadeOut(r300), FadeOut(r500), FadeOut(leg_t),
            FadeOut(panel_r), FadeOut(hdr_r), FadeOut(bars), FadeOut(eq_km),
        )


# ---------------------------------------------------------------------------
# Scene 08: BCC Non-Schmid Screw Core Asymmetry & Peierls Barrier (11 beats)
# ---------------------------------------------------------------------------

class BccNonSchmidScene(SciVidScene):
    scene_id = "s08_bcc_non_schmid_plasticity"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Circle, Create, DashedLine, DashedVMobject, DOWN, FadeIn, FadeOut, Indicate,
            LEFT, Line, ManimColor, MathTex, RIGHT, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Screw cores break tension and compression yield symmetry")
        headline.to_edge(UP, buff=0.34)

        bcc = bcc_non_schmid_yield(a1=0.35, a2=0.18, t_ratio=0.35, n_pts=45)

        # Minimal 3-fold BCC {110} screw core diagram shown on the left before the yield plot
        core_ctr = np.array([-3.30, 0.42, 0.0])
        core_lines = VGroup()
        for deg in (90.0, 210.0, 330.0):
            ang = math.radians(deg)
            p_end = core_ctr + np.array([math.cos(ang) * 1.48, math.sin(ang) * 1.48, 0.0])
            core_lines.add(Line(core_ctr, p_end, color=self.accent(), stroke_width=4.2))
        core_ring = Circle(radius=0.22, color=self.highlight(), stroke_width=3.2, fill_color=self.highlight(), fill_opacity=0.28).move_to(core_ctr)
        core_lbl = MathTex(r"\tfrac{1}{2}\langle 111\rangle\;\text{core across three }\{110\}\text{ planes}", font_size=23, color=self.highlight()).move_to([-3.30, -1.28, 0.0])
        bcc_core = VGroup(core_lines, core_ring, core_lbl)

        # Left 4-spine plot: Uniaxial Tension vs Compression yield stress along [001] -> [011]
        y_hi_l = float(max(np.max(bcc["sigma_tension"]), np.max(bcc["sigma_compression"])) * 1.25)
        y_lo_l = float(min(np.min(bcc["sigma_tension"]), np.min(bcc["sigma_compression"])) * 0.78)
        ax_l, _, fr_l = _make_plot_axes(
            self, center=(-3.30, 0.30, 0.0), x_len=5.35, y_len=3.65,
            x_range=(0.0, 45.0, 15.0), y_range=(y_lo_l, y_hi_l, (y_hi_l - y_lo_l) / 4.0),
        )
        xl_lab = MathTex(r"[001] \longrightarrow [011]\;[\mathrm{deg}]", font_size=25, color=self.ink()).next_to(fr_l, DOWN, buff=0.10)
        yl_lab = MathTex(r"\sigma_Y\;[\mathrm{MPa}]", font_size=26, color=self.ink()).next_to(fr_l, UP, buff=0.10)

        def clamp_line(ax, xs, ys, lo, hi, col, sw=3.8):
            pts = [ax.c2p(float(x), float(np.clip(y, lo, hi))) for x, y in zip(xs, ys)]
            return VMobject(color=col, stroke_width=sw).set_points_as_corners(pts)

        c_sch = DashedVMobject(clamp_line(ax_l, bcc["chi_deg"], bcc["sigma_schmid"], y_lo_l, y_hi_l, self.accent(), 2.8), num_dashes=26)
        c_ten = clamp_line(ax_l, bcc["chi_deg"], bcc["sigma_tension"], y_lo_l, y_hi_l, self.accent_alt(), 4.0)
        c_cmp = clamp_line(ax_l, bcc["chi_deg"], bcc["sigma_compression"], y_lo_l, y_hi_l, ManimColor("#4ADE80"), 4.0)

        leg_l = VGroup(
            _math_legend_entry(self, r"\text{Tension } \sigma_T", self.accent_alt(), font_size=21),
            _math_legend_entry(self, r"\text{Comp. } \sigma_C", ManimColor("#4ADE80"), font_size=21),
            _math_legend_entry(self, r"\text{Schmid } (a_i=0)", self.accent(), font_size=21),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.10).move_to(ax_l.c2p(21.5, y_lo_l + 0.80 * (y_hi_l - y_lo_l)))

        # Right 4-spine plot: KAA Peierls thermal softening tau_y(T / T_a)
        ax_r, _, fr_r = _make_plot_axes(
            self, center=(3.20, 0.30, 0.0), x_len=5.35, y_len=3.65,
            x_range=(0.0, 1.15, 0.25), y_range=(0.0, 500.0, 125.0),
        )
        xr_lab = MathTex(r"T / T_a", font_size=26, color=self.ink()).next_to(fr_r, DOWN, buff=0.10)
        yr_lab = MathTex(r"\tau_Y(T)\;[\mathrm{MPa}]", font_size=26, color=self.ink()).next_to(fr_r, UP, buff=0.10)

        c_peierls = clamp_line(ax_r, bcc["t_ratio_grid"], bcc["tau_peierls"], 0.0, 495.0, self.highlight(), 4.0)
        ta_line = DashedLine(ax_r.c2p(1.0, 0.0), ax_r.c2p(1.0, 495.0), color=ManimColor("#8FA4C2"), stroke_width=1.8)
        ta_lbl = MathTex(r"T = T_a\;\text{(athermal)}", font_size=22, color=ManimColor("#B8C7DC")).move_to(ax_r.c2p(0.74, 340.0))
        tp_lbl = MathTex(r"\hat{\tau}_P + \tau_{\mathrm{ath}}", font_size=22, color=self.highlight()).move_to(ax_r.c2p(0.30, 455.0))

        eq_qb = VGroup(
            MathTex(r"\tau^*_\alpha", font_size=34, color=self.accent()),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex(r"\tau^\alpha + a_1 \tau_{\mathrm{mr}}^\alpha + a_2 \tau_{\mathrm{ng}}^\alpha + a_3 \tau_{\mathrm{cb}}^\alpha", font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.26)

        # Beat 0 & 1: Headline + 3-fold BCC {110} screw core diagram
        self.play_for_beat(0, FadeIn(headline), total_beats=11, frac=1.00)
        self.play_for_beat(1, FadeIn(bcc_core), total_beats=11, frac=1.00)

        # Beat 2 & 3: Draw Peierls frame on Beat 2, then curve + athermal T_a line on Beat 3
        self.play_for_beat(2, FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), total_beats=11, frac=1.00)
        self.play_for_beat(3, Create(c_peierls), Write(tp_lbl), Create(ta_line), FadeIn(ta_lbl), total_beats=11, frac=1.00)

        # Beat 4: Highlight sharp low-temperature rise below T_a
        self.play_for_beat(4, Indicate(c_peierls, color=self.highlight(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 5 & 6: Highlight 3-fold core symmetry, then Qin-Bassani non-Schmid equation
        self.play_for_beat(5, Indicate(bcc_core, color=self.accent()), total_beats=11, frac=1.00)
        self.play_for_beat(6, Write(eq_qb), total_beats=11, frac=1.00)

        # Beat 7: Swap left core diagram for [001]-[011] yield plot + highlight non-Schmid terms
        self.play_for_beat(7, FadeOut(bcc_core), total_beats=11, frac=0.35)
        self.play_for_beat(7, FadeIn(fr_l), FadeIn(xl_lab), FadeIn(yl_lab), Indicate(eq_qb[2], color=self.highlight()), total_beats=11, frac=1.00)

        # Beat 8 & 9: Symmetric Schmid baseline, then Tension vs Compression splitting apart
        self.play_for_beat(8, Create(c_sch), FadeIn(leg_l[2]), total_beats=11, frac=1.00)
        self.play_for_beat(9, Create(c_ten), FadeIn(leg_l[0]), Create(c_cmp), FadeIn(leg_l[1]), total_beats=11, frac=1.00)

        # Beat 10: Smooth fade out into Scene 09 (Twinning & Cyclic Backstress)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_l), FadeOut(xl_lab), FadeOut(yl_lab),
            FadeOut(c_sch), FadeOut(c_ten), FadeOut(c_cmp), FadeOut(leg_l),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab), FadeOut(c_peierls), FadeOut(ta_line), FadeOut(ta_lbl), FadeOut(tp_lbl),
            FadeOut(eq_qb),
        )


# ---------------------------------------------------------------------------
# Scene 09: Mechanical Twinning (TWIP) & Cyclic Armstrong-Frederick Backstress (12 beats)
# ---------------------------------------------------------------------------

class TwinningCyclicBackstressScene(SciVidScene):
    scene_id = "s09_twinning_and_cyclic_backstress"
    default_duration_s = 86.0

    def construct(self):
        from manim import (
            Create, DashedLine, DashedVMobject, DOWN, FadeIn, FadeOut, Indicate,
            LEFT, ManimColor, MathTex, RIGHT, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Twins refine grains while backstress shifts reverse yield")
        headline.to_edge(UP, buff=0.34)

        twip = integrate_twinning_twip(eps_max=0.36, n_steps=180, s_tw_ratio=1.35, d_tw_nm=45.0)
        cyc = integrate_cyclic_backstress(c_mod=1500.0, d_rec=18.0, g_iso=85.0, gamma_amp=0.06, n_per_leg=100)

        # Left 4-spine plot: FCC TWIP vs Slip-Only stress-strain curve
        y_tw_max = float(max(np.max(twip["sigma_twip"]), 1100.0) * 1.12)
        ax_l, _, fr_l = _make_plot_axes(
            self, center=(-3.30, 0.30, 0.0), x_len=5.35, y_len=3.65,
            x_range=(0.0, 0.36, 0.09), y_range=(0.0, y_tw_max, y_tw_max / 4.0),
        )
        xl_lab = MathTex(r"\text{Strain }\varepsilon", font_size=26, color=self.ink()).next_to(fr_l, DOWN, buff=0.10)
        yl_lab = MathTex(r"\sigma\;[\mathrm{MPa}]", font_size=26, color=self.ink()).next_to(fr_l, UP, buff=0.10)

        c_slip = DashedVMobject(
            VMobject(color=self.accent(), stroke_width=3.2).set_points_as_corners(
                [ax_l.c2p(float(e), float(np.clip(s, 0.0, y_tw_max * 0.98))) for e, s in zip(twip["eps"], twip["sigma_slip"])]),
            num_dashes=26,
        )
        c_twip = VMobject(color=ManimColor("#4ADE80"), stroke_width=4.0).set_points_as_corners(
            [ax_l.c2p(float(e), float(np.clip(s, 0.0, y_tw_max * 0.98))) for e, s in zip(twip["eps"], twip["sigma_twip"])])

        tw_badge = MathTex(rf"f_{{\mathrm{{tw}}}} \to {twip['f_tw'][-1]:.2f},\;\; \gamma_{{\mathrm{{tw}}}} = 1/\sqrt{{2}}",
                           font_size=22, color=ManimColor("#4ADE80")).move_to(ax_l.c2p(0.16, y_tw_max * 0.86))
        leg_l = VGroup(
            _math_legend_entry(self, r"\text{Slip + TWIP}", ManimColor("#4ADE80"), font_size=21),
            _math_legend_entry(self, r"\text{Slip only}", self.accent(), font_size=21),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.10).move_to(ax_l.c2p(0.24, y_tw_max * 0.22))

        # Right 4-spine plot: Armstrong-Frederick Cyclic Hysteresis Loop (gamma, tau)
        peak = float(max(np.max(np.abs(cyc["tau_kin"])), np.max(np.abs(cyc["tau_iso"]))))
        t_lim = peak * 1.45
        ax_r, _, fr_r = _make_plot_axes(
            self, center=(3.20, 0.30, 0.0), x_len=5.35, y_len=3.65,
            x_range=(-0.068, 0.068, 0.034), y_range=(-t_lim, t_lim, t_lim * 0.5),
        )
        xr_lab = MathTex(r"\text{Cyclic shear }\gamma", font_size=26, color=self.ink()).next_to(fr_r, DOWN, buff=0.10)
        yr_lab = MathTex(r"\tau\;[\mathrm{MPa}]", font_size=26, color=self.ink()).next_to(fr_r, UP, buff=0.10)

        h0_line = DashedLine(ax_r.c2p(-0.068, 0.0), ax_r.c2p(0.068, 0.0), color=ManimColor("#586A86"), stroke_width=1.4)
        v0_line = DashedLine(ax_r.c2p(0.0, -peak * 1.04), ax_r.c2p(0.0, peak * 1.04), color=ManimColor("#586A86"), stroke_width=1.4)

        c_iso = DashedVMobject(
            VMobject(color=self.accent(), stroke_width=3.0).set_points_as_corners(
                [ax_r.c2p(float(g), float(np.clip(t, -t_lim * 0.96, t_lim * 0.96))) for g, t in zip(cyc["gamma"], cyc["tau_iso"])]),
            num_dashes=34,
        )
        c_kin = VMobject(color=self.accent_alt(), stroke_width=4.0).set_points_as_corners(
            [ax_r.c2p(float(g), float(np.clip(t, -t_lim * 0.96, t_lim * 0.96))) for g, t in zip(cyc["gamma"], cyc["tau_kin"])])

        leg_r = VGroup(
            _math_legend_entry(self, r"\text{Backstress }\chi", self.accent_alt(), font_size=21),
            _math_legend_entry(self, r"\text{Isotropic only}", self.accent(), font_size=21),
        ).arrange(RIGHT, buff=0.35).move_to(ax_r.c2p(0.0, peak * 1.22))

        eq_tw = MathTex(
            r"\mathbf{L}^p = (1 - f_{\mathrm{tw}})\sum_{\alpha}\dot{\gamma}^\alpha\mathbf{P}^\alpha + \sum_{\beta}\dot{f}^\beta \gamma_{\mathrm{tw}} \mathbf{P}_{\mathrm{tw}}^\beta, \quad \Lambda_{\mathrm{tw}} = d_{\mathrm{tw}}\frac{1-f_{\mathrm{tw}}}{f_{\mathrm{tw}}}",
            font_size=26, color=ManimColor("#4ADE80"),
        ).to_edge(DOWN, buff=0.24)
        eq_af = VGroup(
            MathTex(r"\dot{\chi}^\alpha", font_size=34, color=self.accent_alt()),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex(r"c\,\dot{\gamma}^\alpha - d\,\chi^\alpha |\dot{\gamma}^\alpha|, \qquad \tau_{\mathrm{eff}}^\alpha = \tau^\alpha - \chi^\alpha",
                    font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.26)

        # Beat 0 & 1: Headline + Kalidindi slip-twin L^p equation
        self.play_for_beat(0, FadeIn(headline), total_beats=12, frac=1.00)
        self.play_for_beat(1, Write(eq_tw), total_beats=12, frac=1.00)

        # Beat 2 & 3: Reveal left TWIP frame + slip-only curve & twin gamma_tw badge
        self.play_for_beat(2, FadeIn(fr_l), FadeIn(xl_lab), FadeIn(yl_lab), Create(c_slip), FadeIn(leg_l[1]), total_beats=12, frac=1.00)
        self.play_for_beat(3, FadeIn(tw_badge), total_beats=12, frac=1.00)

        # Beat 4 & 5: Dynamic Hall-Petch TWIP curve soaring above slip-only steel!
        self.play_for_beat(4, Create(c_twip), FadeIn(leg_l[0]), total_beats=12, frac=1.00)
        self.play_for_beat(5, Indicate(c_twip, color=ManimColor("#4ADE80"), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 6 & 7: Swap bottom equation cleanly (frac=0.35 -> 1.00) -> Armstrong-Frederick backstress ODE
        self.play_for_beat(6, FadeOut(eq_tw), total_beats=12, frac=0.35)
        self.play_for_beat(6, Write(eq_af), total_beats=12, frac=1.00)
        self.play_for_beat(7, Indicate(eq_af[2], color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 8 & 9: Right cyclic frame + dashed isotropic reference vs kinematic Bauschinger loop!
        self.play_for_beat(8, FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), Create(h0_line), Create(v0_line), total_beats=12, frac=1.00)
        self.play_for_beat(9, Create(c_iso), FadeIn(leg_r[1]), Create(c_kin), FadeIn(leg_r[0]), total_beats=12, frac=1.00)

        # Beat 10: Emphasize early reverse yield Bauschinger shift
        self.play_for_beat(10, Indicate(c_kin, color=self.accent_alt(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Scene 10 (3D Nye Tensor & GNDs)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_l), FadeOut(xl_lab), FadeOut(yl_lab),
            FadeOut(c_slip), FadeOut(c_twip), FadeOut(tw_badge), FadeOut(leg_l),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab), FadeOut(h0_line), FadeOut(v0_line),
            FadeOut(c_iso), FadeOut(c_kin), FadeOut(leg_r), FadeOut(eq_af),
        )


# ---------------------------------------------------------------------------
# Scene 10: 3D Bent Crystal Bar, Nye Tensor & Geometrically Necessary Dislocations (12 beats)
# ---------------------------------------------------------------------------

class NyeTensorGnds3DScene(SciVid3DScene):
    scene_id = "s10_nye_tensor_and_gnds_3d"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            Create, DEGREES, DOWN, FadeIn, FadeOut, Indicate, Line, ManimColor,
            MathTex, OUT, Polygon, RIGHT, Rotate, Transform, UP, VGroup, VMobject,
        )

        self.set_camera_orientation(phi=62 * DEGREES, theta=-50 * DEGREES)

        headline = self.make_text("Crystal bending needs geometrically necessary edge dislocations")
        headline.to_edge(UP, buff=0.34)

        cx, cy, cz = -1.80, 0.0, 0.0
        side = 3.05
        ctr = np.array([cx, cy, cz], dtype=float)
        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.25)

        straight = bent_beam_nye_gnd(kappa_bend=0.0, length=2.05, thickness=0.62, depth=0.62)
        bent = bent_beam_nye_gnd(kappa_bend=0.58, length=2.05, thickness=0.62, depth=0.62)

        def build_bar(beam_dict, col_shell="#58C4DD"):
            mp = beam_dict["map_pt"]
            L = beam_dict["length"]
            H = beam_dict["thickness"]
            W = beam_dict["depth"]
            xs = np.linspace(-0.5 * L, 0.5 * L, 15)
            grp = VGroup()
            c_sh = ManimColor(col_shell)
            # Four longitudinal edges of the 3D crystal bar
            for sy in (-0.5 * W, 0.5 * W):
                for sz in (-0.5 * H, 0.5 * H):
                    pts = [ctr + mp(float(x), sy, sz) for x in xs]
                    edge = VMobject(color=c_sh, stroke_width=2.6)
                    edge.set_points_as_corners(pts)
                    grp.add(edge)
            # Translucent front & top face strips
            for i in range(len(xs) - 1):
                x0, x1 = float(xs[i]), float(xs[i + 1])
                p00 = ctr + mp(x0, -0.5 * W, -0.5 * H)
                p10 = ctr + mp(x1, -0.5 * W, -0.5 * H)
                p11 = ctr + mp(x1, -0.5 * W, 0.5 * H)
                p01 = ctr + mp(x0, -0.5 * W, 0.5 * H)
                q_front = Polygon(p00, p10, p11, p01, fill_color=c_sh, fill_opacity=0.18, stroke_width=0.0)
                q_front.set_shade_in_3d(False)
                grp.add(q_front)

                t00 = ctr + mp(x0, -0.5 * W, 0.5 * H)
                t10 = ctr + mp(x1, -0.5 * W, 0.5 * H)
                t11 = ctr + mp(x1, 0.5 * W, 0.5 * H)
                t01 = ctr + mp(x0, 0.5 * W, 0.5 * H)
                q_top = Polygon(t00, t10, t11, t01, fill_color=c_sh, fill_opacity=0.22, stroke_width=0.0)
                q_top.set_shade_in_3d(False)
                grp.add(q_top)

            # Vertical atomic lattice planes slicing across the bar
            for gx in np.linspace(-0.46 * L, 0.46 * L, 9):
                a = ctr + mp(float(gx), -0.5 * W, -0.5 * H)
                b = ctr + mp(float(gx), -0.5 * W, 0.5 * H)
                c = ctr + mp(float(gx), 0.5 * W, 0.5 * H)
                grp.add(Line(a, b, color=ManimColor("#DCE7F5"), stroke_width=1.6, stroke_opacity=0.80))
                grp.add(Line(b, c, color=ManimColor("#DCE7F5"), stroke_width=1.3, stroke_opacity=0.55))
            return grp

        bar_straight = build_bar(straight, "#58C4DD")
        bar_bent = build_bar(bent, "#58C4DD")

        # Separate gold extra half-planes (Beat 4) and coral 3D edge GND core lines (Beat 5)
        hp_lines = VGroup()
        gnd_cores = VGroup()
        mp_b = bent["map_pt"]
        H_b = bent["thickness"]
        W_b = bent["depth"]
        for p_a, p_b in bent["gnd_segments"]:
            # Glowing coral edge dislocation core running across crystal width
            gnd_cores.add(Line(ctr + p_a, ctr + p_b, color=self.accent_alt(), stroke_width=5.4))
        for gx in np.linspace(-0.38 * bent["length"], 0.38 * bent["length"], 5):
            # Extra half-plane from stretched top tension face down to the edge core line
            p_f_top = ctr + mp_b(float(gx), -0.5 * W_b, 0.5 * H_b)
            p_f_mid = ctr + mp_b(float(gx), -0.5 * W_b, 0.22 * H_b)
            p_b_top = ctr + mp_b(float(gx), 0.5 * W_b, 0.5 * H_b)
            p_b_mid = ctr + mp_b(float(gx), 0.5 * W_b, 0.22 * H_b)
            hp_quad = Polygon(
                p_f_top, p_b_top, p_b_mid, p_f_mid,
                fill_color=self.highlight(), fill_opacity=0.32,
                stroke_color=self.highlight(), stroke_width=2.2,
            )
            hp_quad.set_shade_in_3d(False)
            hp_lines.add(hp_quad)
            hp_lines.add(Line(p_f_top, p_f_mid, color=self.highlight(), stroke_width=4.0))

        # Right fixed-in-frame HUD (strict separation: stroke_hud vs text_hud!)
        hud_bend = MathTex(r"\text{Plastic bend } \kappa", font_size=28, color=self.accent()).move_to([3.55, 2.02, 0.0])

        sw_gnd = Line([1.40, 1.25, 0.0], [1.92, 1.25, 0.0], color=self.accent_alt(), stroke_width=5.0)
        tx_gnd = MathTex(r"\text{Edge GND cores}", font_size=26, color=self.accent_alt()).next_to(sw_gnd, RIGHT, buff=0.16)

        sw_hp = Line([1.40, 0.62, 0.0], [1.92, 0.62, 0.0], color=self.highlight(), stroke_width=4.2)
        tx_hp = MathTex(r"\text{Extra half-planes}", font_size=26, color=self.highlight()).next_to(sw_hp, RIGHT, buff=0.16)

        rho_eq = MathTex(r"\rho_G = \frac{|\kappa|}{b}", font_size=34, color=ManimColor("#4ADE80")).move_to([3.55, -0.35, 0.0])
        div_eq = MathTex(r"\nabla \cdot \boldsymbol{\Lambda} = \mathbf{0}\;\;(\text{no free ends})", font_size=26, color=self.ink()).move_to([3.55, -1.25, 0.0])

        eq_bot = VGroup(
            MathTex(r"\boldsymbol{\Lambda}", font_size=36, color=self.accent()),
            MathTex("=", font_size=36, color=self.ink()),
            MathTex(r"-\bigl(\nabla \times (\mathbf{F}^p)^\top\bigr)^\top, \qquad \rho_G = \frac{|\kappa|}{b}", font_size=36, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.26)

        stroke_hud = [sw_gnd, sw_hp]
        text_hud = [headline, hud_bend, tx_gnd, tx_hp, rho_eq, div_eq, eq_bot]
        self.add_fixed_in_frame_mobjects(*stroke_hud, *text_hud)
        for m in stroke_hud:
            m.set_fill(opacity=0.0)
            m.set_stroke(opacity=0.0)
        for m in text_hud:
            m.set_opacity(0.0)

        world_grp = VGroup(cube, bar_straight)

        # Beat 0 & 1: Headline + 1:1:1 cube + straight single-crystal bar immediately on Beat 0
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(cube), FadeIn(bar_straight), total_beats=12, frac=1.00)
        self.play_for_beat(1, hud_bend.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 2: Highlight evenly spaced vertical atomic lattice planes in the straight crystal bar
        self.play_for_beat(2, Indicate(bar_straight[-18:], color=self.highlight(), scale_factor=1.02), total_beats=12, frac=1.00)

        # Beat 3: Smoothly bend the 3D crystal bar into a concave-down arch (stretched top, compressed bottom)
        self.play_for_beat(3, Transform(bar_straight, bar_bent), total_beats=12, frac=1.00)

        # Beat 4 & 5: Gold extra half-planes on Beat 4, then glowing coral edge GND cores on Beat 5
        self.play_for_beat(4, Create(hp_lines), sw_hp.animate.set_stroke(opacity=1.0), tx_hp.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(5, Create(gnd_cores), sw_gnd.animate.set_stroke(opacity=1.0), tx_gnd.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        world_grp.add(hp_lines, gnd_cores)

        # Beat 6 & 7: Nye curl equation Lambda = -(curl F^p^T)^T
        self.play_for_beat(6, eq_bot.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(7, Indicate(eq_bot, color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 8 & 9: Scalar GND density rho_G = |kappa| / b + exact div Lambda = 0 conservation!
        self.play_for_beat(8, rho_eq.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(9, div_eq.animate.set_opacity(1.0), Rotate(world_grp, angle=0.45, axis=OUT, about_point=ctr), total_beats=12, frac=1.00)

        # Beat 10: Second smooth 3D rotation displaying extra half-planes & edge lines across depth
        self.play_for_beat(10, Rotate(world_grp, angle=0.42, axis=OUT, about_point=ctr), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Part III (MSG Continuum Bridge)
        self.fade_out_at_end(
            FadeOut(world_grp),
            *[m.animate.set_stroke(opacity=0.0) for m in stroke_hud],
            *[m.animate.set_opacity(0.0) for m in text_hud],
        )
