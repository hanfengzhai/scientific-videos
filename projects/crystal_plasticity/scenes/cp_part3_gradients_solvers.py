"""Part III Manim scenes (s11 through s15): MSG Continuum Bridge, Mean-Field Homogenization,
3D Full-Field CPFEM Polycrystal RVE, FFT Spectral & Implicit Exponential Update, and Model Selector."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from cp_solvers import (
    _frame_axes,
    _heat_hex,
    _make_cube_wireframe,
    _make_plot_axes,
    _math_legend_entry,
    _vec_arrow3d,
    build_3d_polycrystal_rve,
    fft_lippmann_schwinger_1d,
    implicit_exp_stress_update,
    msg_intrinsic_length,
    msg_size_effect_curve,
    polycrystal_homogenization,
)


# ---------------------------------------------------------------------------
# Scene 11: Mechanism-Based Strain Gradient (MSG) Continuum Bridge (11 beats)
# ---------------------------------------------------------------------------

class MsgContinuumBridgeScene(SciVidScene):
    scene_id = "s11_msg_continuum_bridge"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Create, DashedLine, DashedVMobject, DOWN, FadeIn, FadeOut, Indicate,
            LEFT, ManimColor, MathTex, RIGHT, RoundedRectangle, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("One material length scale predicts smaller is stronger")
        headline.to_edge(UP, buff=0.34)

        ell_val = msg_intrinsic_length(alpha_t=0.35, mu_mpa=48000.0, sigma_y_mpa=450.0, burgers_m=2.56e-10)
        msg = msg_size_effect_curve(ell_um=ell_val, eps_p=0.10, n_hard=0.20)
        log_h_ell = np.log10(msg["h_over_ell"])

        # Left 4-spine size-effect curve sigma_e / sigma_Y vs log10(H / ell)
        y_top = float(np.max(msg["sigma_msg_norm"]) * 1.12)
        ax_l, _, fr_l = _make_plot_axes(
            self, center=(-3.25, 0.30, 0.0), x_len=5.45, y_len=3.65,
            x_range=(-1.15, 1.15, 0.575), y_range=(1.5, y_top, (y_top - 1.5) / 4.0),
        )
        xl_lab = MathTex(r"\log_{10}(H / \ell)", font_size=26, color=self.ink()).next_to(fr_l, DOWN, buff=0.10)
        yl_lab = MathTex(r"\sigma_e / \sigma_Y", font_size=26, color=self.ink()).next_to(fr_l, UP, buff=0.10)

        c_loc = DashedVMobject(
            VMobject(color=self.accent(), stroke_width=3.2).set_points_as_corners(
                [ax_l.c2p(float(x), float(y)) for x, y in zip(log_h_ell, msg["sigma_local_norm"])]),
            num_dashes=28,
        )
        c_msg = VMobject(color=self.accent_alt(), stroke_width=4.2).set_points_as_corners(
            [ax_l.c2p(float(x), float(np.clip(y, 1.52, y_top * 0.98))) for x, y in zip(log_h_ell, msg["sigma_msg_norm"])])

        v_ell = DashedLine(ax_l.c2p(0.0, 1.5), ax_l.c2p(0.0, y_top), color=self.highlight(), stroke_width=1.8)
        ell_tag = MathTex(r"H = \ell", font_size=22, color=self.highlight()).move_to(ax_l.c2p(0.24, y_top * 0.90))

        leg_l = VGroup(
            _math_legend_entry(self, r"\text{MSG size effect}", self.accent_alt(), font_size=21),
            _math_legend_entry(self, r"\text{Classical local}", self.accent(), font_size=21),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.10).move_to(ax_l.c2p(0.48, y_top * 0.72))

        # Right column: 3 crisp physics bridge cards
        card_specs = [
            ("Total Dislocation Density", r"\rho_T = \rho_S + \rho_G = \rho_S + \bar{r}\,\eta^p / b", ManimColor("#4ADE80"), 1.62),
            ("Intrinsic Length Scale", rf"\ell = 18\alpha_{{\mathrm{{T}}}}^2(\mu/\sigma_Y)^2 b \approx {ell_val:.1f}\;\mu\mathrm{{m}}", self.highlight(), 0.28),
            ("Scale Regimes", r"H \gg \ell:\;\text{local} \qquad H \lesssim \ell:\;\text{stronger}", self.accent(), -1.06),
        ]
        cards = VGroup()
        for title_s, eq_s, col, cy in card_specs:
            box = RoundedRectangle(
                corner_radius=0.12, width=5.55, height=1.12,
                fill_color=ManimColor("#161E2E"), fill_opacity=0.95,
                stroke_color=col, stroke_width=2.0,
            ).move_to([3.20, cy, 0.0])
            t_m = self.make_text(title_s, color=col).scale(0.56).move_to([3.20, cy + 0.30, 0.0])
            e_m = MathTex(eq_s, font_size=24, color=self.ink()).move_to([3.20, cy - 0.18, 0.0])
            cards.add(VGroup(box, t_m, e_m))

        eq_bot = VGroup(
            MathTex(r"\sigma_e", font_size=36, color=self.accent_alt()),
            MathTex("=", font_size=36, color=self.ink()),
            MathTex(r"\sigma_Y \sqrt{f^2(\varepsilon^p) + \ell\,\eta^p}", font_size=36, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.26)

        # Beat 0 & 1: Headline + rho_T = rho_S + rho_G density bridge card
        self.play_for_beat(0, FadeIn(headline), total_beats=11, frac=1.00)
        self.play_for_beat(1, FadeIn(cards[0]), total_beats=11, frac=1.00)

        # Beat 2 & 3: Main MSG continuum flow stress equation
        self.play_for_beat(2, Write(eq_bot), total_beats=11, frac=1.00)
        self.play_for_beat(3, Indicate(eq_bot[2], color=self.highlight()), total_beats=11, frac=1.00)

        # Beat 4, 5 & 6: Intrinsic length scale ell = 18 alpha_T^2 (mu / sigma_Y)^2 b (~1-10 um)
        self.play_for_beat(4, FadeIn(cards[1]), total_beats=11, frac=1.00)
        self.play_for_beat(5, Indicate(cards[1][2], color=self.highlight()), total_beats=11, frac=1.00)
        self.play_for_beat(6, FadeIn(cards[2]), total_beats=11, frac=1.00)

        # Beat 7 & 8: Left size-effect frame + classical flat dashed line (H >> ell)
        self.play_for_beat(7, FadeIn(fr_l), FadeIn(xl_lab), FadeIn(yl_lab), Create(v_ell), FadeIn(ell_tag), total_beats=11, frac=1.00)
        self.play_for_beat(8, Create(c_loc), FadeIn(leg_l[1]), total_beats=11, frac=1.00)

        # Beat 9: Steep smaller-is-stronger MSG climb when H <= ell!
        self.play_for_beat(9, Create(c_msg), FadeIn(leg_l[0]), total_beats=11, frac=1.00)

        # Beat 10: Smooth fade out into Scene 12 (Mean-Field Homogenization)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_l), FadeOut(xl_lab), FadeOut(yl_lab),
            FadeOut(v_ell), FadeOut(ell_tag), FadeOut(c_loc), FadeOut(c_msg), FadeOut(leg_l),
            FadeOut(cards), FadeOut(eq_bot),
        )


# ---------------------------------------------------------------------------
# Scene 12: Mean-Field Homogenization (Sachs, Taylor, VPSC) (11 beats)
# ---------------------------------------------------------------------------

class MeanFieldHomogenizationScene(SciVidScene):
    scene_id = "s12_mean_field_homogenization"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Create, DOWN, FadeIn, FadeOut, Indicate, LEFT, ManimColor,
            MathTex, RIGHT, RoundedRectangle, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Taylor and Sachs bound self-consistent polycrystal response")
        headline.to_edge(UP, buff=0.34)

        hom = polycrystal_homogenization(n_grains=48, eps_max=0.18, n_steps=80, seed=42)
        eps = hom["eps"]
        y_hi = float(np.max(hom["sigma_taylor"]) * 1.14)

        # Left 4-spine polycrystal stress-strain plot
        ax_l, _, fr_l = _make_plot_axes(
            self, center=(-3.25, 0.30, 0.0), x_len=5.45, y_len=3.65,
            x_range=(0.0, 0.18, 0.045), y_range=(0.0, y_hi, y_hi / 4.0),
        )
        xl_lab = MathTex(r"\text{Macro strain }\bar{\varepsilon}", font_size=26, color=self.ink()).next_to(fr_l, DOWN, buff=0.10)
        yl_lab = MathTex(r"\bar{\sigma}\;[\mathrm{MPa}]", font_size=26, color=self.ink()).next_to(fr_l, UP, buff=0.10)

        def curve_m(ys, col, sw=4.0):
            pts = [ax_l.c2p(float(e), float(np.clip(s, 0.0, y_hi * 0.98))) for e, s in zip(eps, ys)]
            return VMobject(color=col, stroke_width=sw).set_points_as_corners(pts)

        c_tay = curve_m(hom["sigma_taylor"], self.accent_alt(), 4.0)
        c_vpsc = curve_m(hom["sigma_vpsc"], ManimColor("#4ADE80"), 4.2)
        c_sac = curve_m(hom["sigma_sachs"], self.accent(), 4.0)

        leg_l = VGroup(
            _math_legend_entry(self, rf"\text{{Taylor }}\;(M={hom['M_taylor']:.2f})", self.accent_alt(), font_size=21),
            _math_legend_entry(self, rf"\text{{VPSC }}\;(M={hom['M_vpsc']:.2f})", ManimColor("#4ADE80"), font_size=21),
            _math_legend_entry(self, rf"\text{{Sachs }}\;(M={hom['M_sachs']:.2f})", self.accent(), font_size=21),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.10).move_to(ax_l.c2p(0.118, y_hi * 0.24))

        # Right column: 3 model assumption cards
        specs = [
            ("Taylor (Upper Bound)", r"\mathbf{L}_g = \bar{\mathbf{L}}\;\;(\text{5 slip systems})", self.accent_alt(), 1.62),
            ("VPSC (Self-Consistent)", r"\text{Eshelby inclusion in effective medium}", ManimColor("#4ADE80"), 0.28),
            ("Sachs (Lower Bound)", r"\boldsymbol{\sigma}_g = \bar{\boldsymbol{\sigma}}\;\;(\text{1 softest plane})", self.accent(), -1.06),
        ]
        cards = VGroup()
        for t_s, e_s, col, cy in specs:
            box = RoundedRectangle(
                corner_radius=0.12, width=5.55, height=1.12,
                fill_color=ManimColor("#161E2E"), fill_opacity=0.95,
                stroke_color=col, stroke_width=2.0,
            ).move_to([3.20, cy, 0.0])
            t_m = self.make_text(t_s, color=col).scale(0.58).move_to([3.20, cy + 0.30, 0.0])
            e_m = MathTex(e_s, font_size=24, color=self.ink()).move_to([3.20, cy - 0.18, 0.0])
            cards.add(VGroup(box, t_m, e_m))

        eq_vpsc = VGroup(
            MathTex(r"\dot{\boldsymbol{\varepsilon}}_g - \bar{\dot{\boldsymbol{\varepsilon}}}", font_size=34, color=ManimColor("#4ADE80")),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex(r"-\tilde{\mathbf{M}} : (\boldsymbol{\sigma}_g - \bar{\boldsymbol{\sigma}})", font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.26)

        # Beat 0 & 1: Headline + left polycrystal frame
        self.play_for_beat(0, FadeIn(headline), total_beats=11, frac=1.00)
        self.play_for_beat(1, FadeIn(fr_l), FadeIn(xl_lab), FadeIn(yl_lab), total_beats=11, frac=1.00)

        # Beat 2 & 3: Sachs iso-stress lower bound card + teal curve
        self.play_for_beat(2, FadeIn(cards[2]), total_beats=11, frac=1.00)
        self.play_for_beat(3, Create(c_sac), FadeIn(leg_l[2]), total_beats=11, frac=1.00)

        # Beat 4 & 5: Taylor iso-strain upper bound card + coral curve
        self.play_for_beat(4, FadeIn(cards[0]), total_beats=11, frac=1.00)
        self.play_for_beat(5, Create(c_tay), FadeIn(leg_l[0]), total_beats=11, frac=1.00)

        # Beat 6 & 7: Emphasize wide gap between Taylor upper and Sachs lower bounds
        self.play_for_beat(6, Indicate(c_tay, color=self.accent_alt(), scale_factor=1.0), Indicate(c_sac, color=self.accent(), scale_factor=1.0), total_beats=11, frac=1.00)
        self.play_for_beat(7, Indicate(cards[0], color=self.accent_alt()), total_beats=11, frac=1.00)

        # Beat 8 & 9: VPSC Eshelby self-consistent card, green intermediate curve & bottom equation!
        self.play_for_beat(8, FadeIn(cards[1]), Write(eq_vpsc), total_beats=11, frac=1.00)
        self.play_for_beat(9, Create(c_vpsc), FadeIn(leg_l[1]), total_beats=11, frac=1.00)

        # Beat 10: Smooth fade out into Scene 13 (Full-Field 3D CPFEM RVE)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_l), FadeOut(xl_lab), FadeOut(yl_lab),
            FadeOut(c_tay), FadeOut(c_vpsc), FadeOut(c_sac), FadeOut(leg_l),
            FadeOut(cards), FadeOut(eq_vpsc),
        )


# ---------------------------------------------------------------------------
# Scene 13: 3D Multi-Grain Polycrystalline CPFEM RVE Cube (12 beats)
# ---------------------------------------------------------------------------

class FullFieldCpfemRve3DScene(SciVid3DScene):
    scene_id = "s13_full_field_cpfem_rve_3d"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            DEGREES, DOWN, FadeIn, FadeOut, Indicate, Line, ManimColor,
            MathTex, OUT, Polygon, RIGHT, Rotate, Transform, UP, VGroup,
        )

        self.set_camera_orientation(phi=60 * DEGREES, theta=-48 * DEGREES)

        headline = self.make_text("Full-field 3D polycrystals resolve grain-boundary stress hotspots")
        headline.to_edge(UP, buff=0.34)

        cx, cy, cz = -1.80, 0.0, 0.0
        side = 3.05
        ctr = np.array([cx, cy, cz], dtype=float)
        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.25)

        rve = build_3d_polycrystal_rve(n_div=4, n_grains=14, seed=17, macro_stress_mpa=260.0)
        nd = rve["n_div"]
        gid = rve["grain_id"]
        vm = rve["vm_stress"]
        vm_lo, vm_hi = rve["vm_min"], rve["vm_max"]

        # Different crisp orientation colors for the 14 grains before loading
        grain_palette = [
            "#3B82F6", "#58C4DD", "#4ADE80", "#F7C948", "#FB923C", "#A78BFA", "#38BDF8",
            "#2DD4BF", "#F472B6", "#60A5FA", "#86EFAC", "#FCD34D", "#818CF8", "#34D399",
        ]

        rve_side = 1.68
        step = rve_side / float(nd)
        h_rve = 0.5 * rve_side

        def build_rve_exterior(color_mode="grain"):
            grp = VGroup()
            for ix in range(nd):
                for iy in range(nd):
                    for iz in range(nd):
                        g_val = int(gid[ix, iy, iz])
                        v_val = float(vm[ix, iy, iz])
                        t_vm = (v_val - vm_lo) / max(1e-6, vm_hi - vm_lo)
                        col_hex = grain_palette[g_val % len(grain_palette)] if color_mode == "grain" else _heat_hex(t_vm)
                        x0 = -h_rve + ix * step
                        y0 = -h_rve + iy * step
                        z0 = -h_rve + iz * step
                        x1, y1, z1 = x0 + step, y0 + step, z0 + step

                        # Add only exterior boundary quads of the 3x3x3 RVE cube (54 total quads, ultra-fast!)
                        quads = []
                        if ix == 0:
                            quads.append(([x0, y0, z0], [x0, y1, z0], [x0, y1, z1], [x0, y0, z1]))
                        if ix == nd - 1:
                            quads.append(([x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]))
                        if iy == 0:
                            quads.append(([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]))
                        if iy == nd - 1:
                            quads.append(([x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]))
                        if iz == 0:
                            quads.append(([x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]))
                        if iz == nd - 1:
                            quads.append(([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]))

                        for p0, p1, p2, p3 in quads:
                            poly = Polygon(
                                ctr + np.array(p0), ctr + np.array(p1), ctr + np.array(p2), ctr + np.array(p3),
                                fill_color=ManimColor(col_hex), fill_opacity=0.88,
                                stroke_color=ManimColor("#101724"), stroke_width=1.3,
                            )
                            poly.set_shade_in_3d(False)
                            grp.add(poly)
            return grp

        rve_grains = build_rve_exterior("grain")
        rve_stress = build_rve_exterior("stress")

        # Pure-vector 3D tensile loading arrows pulling top & bottom faces
        arr_top = _vec_arrow3d(ctr + np.array([0.0, 0.0, h_rve + 0.08]), ctr + np.array([0.0, 0.0, h_rve + 0.56]),
                               color=self.accent_alt(), stroke_width=4.6)
        arr_bot = _vec_arrow3d(ctr + np.array([0.0, 0.0, -h_rve - 0.08]), ctr + np.array([0.0, 0.0, -h_rve - 0.56]),
                               color=self.accent_alt(), stroke_width=4.6)

        # Right fixed-in-frame HUD (strictly split stroke_hud vs text_hud!)
        hud_rve = MathTex(rf"\text{{3D RVE: }}{rve['n_unique_grains']}\text{{ FCC grains}}", font_size=29, color=self.accent()).move_to([3.55, 2.02, 0.0])
        hud_ori = MathTex(r"\text{Grain-by-grain } \mathbf{Q}_g, \; \mathbb{C}_g", font_size=26, color=self.ink()).move_to([3.55, 1.32, 0.0])

        # Stroked colorbar swatches for von Mises stress scale
        sw_lo = Line([1.50, 0.42, 0.0], [2.05, 0.42, 0.0], color=ManimColor(_heat_hex(0.08)), stroke_width=6.0)
        tx_lo = MathTex(rf"\text{{Low }}\sigma_{{\mathrm{{vM}}}} \approx {vm_lo:.0f}\;\mathrm{{MPa}}", font_size=24, color=self.accent()).next_to(sw_lo, RIGHT, buff=0.16)

        sw_mid = Line([1.50, -0.18, 0.0], [2.05, -0.18, 0.0], color=ManimColor(_heat_hex(0.55)), stroke_width=6.0)
        tx_mid = MathTex(rf"\text{{Macro avg }} \approx {rve['vm_mean']:.0f}\;\mathrm{{MPa}}", font_size=24, color=self.highlight()).next_to(sw_mid, RIGHT, buff=0.16)

        sw_hi = Line([1.50, -0.78, 0.0], [2.05, -0.78, 0.0], color=ManimColor(_heat_hex(0.96)), stroke_width=6.0)
        tx_hi = MathTex(rf"\text{{Hotspot }} \approx {vm_hi:.0f}\;\mathrm{{MPa}}", font_size=24, color=self.accent_alt()).next_to(sw_hi, RIGHT, buff=0.16)

        ratio_tag = MathTex(rf"\sigma_{{\max}} / \bar{{\sigma}} = {vm_hi / rve['vm_mean']:.2f}\times", font_size=30, color=self.accent_alt()).move_to([3.55, -1.62, 0.0])

        eq_bot = VGroup(
            MathTex(r"\int_{\Omega_0} \mathbf{P} : \nabla_0 \delta\mathbf{u}\,\mathrm{d}V_0", font_size=34, color=self.accent()),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex(r"\int_{\partial\Omega_t} \bar{\mathbf{t}} \cdot \delta\mathbf{u}\,\mathrm{d}S_0", font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.26)

        stroke_hud = [sw_lo, sw_mid, sw_hi]
        text_hud = [headline, hud_rve, hud_ori, tx_lo, tx_mid, tx_hi, ratio_tag, eq_bot]
        self.add_fixed_in_frame_mobjects(*stroke_hud, *text_hud)
        for m in stroke_hud:
            m.set_fill(opacity=0.0)
            m.set_stroke(opacity=0.0)
        for m in text_hud:
            m.set_opacity(0.0)

        world_grp = VGroup(cube, rve_grains)
        pre_rot_1 = 0.20
        pre_rot_2 = 0.22

        # Beat 0 & 1: Headline + 1:1:1 wireframe cube, then reveal 3D multi-grain RVE on Beat 1
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(cube), total_beats=12, frac=1.00)
        self.play_for_beat(1, FadeIn(rve_grains), hud_rve.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 2 & 3: Gentle 3D rotation inspecting individual grains + orientation label
        self.play_for_beat(2, Rotate(world_grp, angle=pre_rot_1, axis=OUT, about_point=ctr), total_beats=12, frac=1.00)
        self.play_for_beat(3, hud_ori.animate.set_opacity(1.0), Rotate(world_grp, angle=pre_rot_2, axis=OUT, about_point=ctr), total_beats=12, frac=1.00)

        # Beat 4 & 5: Total-Lagrangian CPFEM weak form equation at bottom
        self.play_for_beat(4, eq_bot.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(5, Indicate(eq_bot, color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 6: Apply external tensile traction arrows to top & bottom RVE faces
        self.play_for_beat(6, FadeIn(arr_top), FadeIn(arr_bot), total_beats=12, frac=1.00)
        world_grp.add(arr_top, arr_bot)

        # Beat 7: Transform grain-ID colors -> real grain-by-grain von Mises stress hotspot map!
        rve_stress.rotate(pre_rot_1 + pre_rot_2, axis=OUT, about_point=ctr)
        self.play_for_beat(
            7, Transform(rve_grains, rve_stress),
            sw_lo.animate.set_stroke(opacity=1.0), tx_lo.animate.set_opacity(1.0),
            sw_mid.animate.set_stroke(opacity=1.0), tx_mid.animate.set_opacity(1.0),
            sw_hi.animate.set_stroke(opacity=1.0), tx_hi.animate.set_opacity(1.0),
            total_beats=12, frac=1.00)

        # Beat 8 & 9: Show hotspot stress spike ratio + smooth 3D rotation exposing grain-boundary peaks!
        self.play_for_beat(8, ratio_tag.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(9, Rotate(world_grp, angle=0.52, axis=OUT, about_point=ctr), total_beats=12, frac=1.00)

        # Beat 10: Second rotation + highlight hotspot ratio
        self.play_for_beat(10, Rotate(world_grp, angle=0.38, axis=OUT, about_point=ctr), Indicate(ratio_tag, color=self.accent_alt()), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Scene 14 (FFT Spectral & Implicit Update)
        self.fade_out_at_end(
            FadeOut(world_grp),
            *[m.animate.set_stroke(opacity=0.0) for m in stroke_hud],
            *[m.animate.set_opacity(0.0) for m in text_hud],
        )


# ---------------------------------------------------------------------------
# Scene 14: Lippmann-Schwinger FFT Spectral Solver & Implicit Exponential Update (12 beats)
# ---------------------------------------------------------------------------

class FftSpectralImplicitScene(SciVidScene):
    scene_id = "s14_fft_spectral_and_implicit_update"
    default_duration_s = 86.0

    def construct(self):
        from manim import (
            Create, DashedVMobject, DOWN, FadeIn, FadeOut, Indicate, LEFT,
            ManimColor, MathTex, RIGHT, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("FFT solves periodic grains and exponentials lock volume")
        headline.to_edge(UP, buff=0.34)

        fft_res = fft_lippmann_schwinger_1d(n_grid=64, contrast=3.5, n_iters=18)
        kba_res = implicit_exp_stress_update(gamma_load=0.05, dt=0.05, m_sens=0.05)

        # Left 4-spine log-log chart: O(M log M) FFT vs O(M^1.65) FEM matrix scaling across 16^3 .. 128^3
        log_M = np.log10(fft_res["M_vox"])
        log_fft = np.log10(fft_res["cost_fft_rel"])
        log_fem = np.log10(fft_res["cost_fem_rel"])
        y_hi_l = float(np.max(log_fem) * 1.12)

        ax_l, _, fr_l = _make_plot_axes(
            self, center=(-3.30, 0.30, 0.0), x_len=5.35, y_len=3.65,
            x_range=(3.4, 6.5, 1.0), y_range=(-0.2, y_hi_l, 1.5),
        )
        xl_lab = MathTex(r"\log_{10} M\;\text{(3D voxels)}", font_size=26, color=self.ink()).next_to(fr_l, DOWN, buff=0.10)
        yl_lab = MathTex(r"\log_{10}(\text{relative cost})", font_size=26, color=self.ink()).next_to(fr_l, UP, buff=0.10)

        c_fem = VMobject(color=self.accent_alt(), stroke_width=4.0).set_points_as_corners(
            [ax_l.c2p(float(x), float(np.clip(y, -0.15, y_hi_l * 0.98))) for x, y in zip(log_M, log_fem)])
        c_fft = VMobject(color=ManimColor("#4ADE80"), stroke_width=4.2).set_points_as_corners(
            [ax_l.c2p(float(x), float(np.clip(y, -0.15, y_hi_l * 0.98))) for x, y in zip(log_M, log_fft)])

        leg_l = VGroup(
            _math_legend_entry(self, r"\text{Sparse FEM}", self.accent_alt(), font_size=21),
            _math_legend_entry(self, r"\text{FFT }\mathcal{O}(M\log M)", ManimColor("#4ADE80"), font_size=21),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.10).move_to(ax_l.c2p(4.45, y_hi_l * 0.80))

        # Right 4-spine semi-log chart: Implicit Newton stress residual + |det(F^p) - 1|
        ax_r, _, fr_r = _make_plot_axes(
            self, center=(3.20, 0.30, 0.0), x_len=5.35, y_len=3.65,
            x_range=(0.0, 12.0, 3.0), y_range=(-15.5, 0.2, 5.0),
        )
        xr_lab = MathTex(r"\text{Step / Newton iter}", font_size=26, color=self.ink()).next_to(fr_r, DOWN, buff=0.10)
        yr_lab = MathTex(r"\log_{10}(\text{error})", font_size=26, color=self.ink()).next_to(fr_r, UP, buff=0.10)

        n_newt = np.arange(len(kba_res["newton_res"]), dtype=float)
        c_newt = VMobject(color=self.highlight(), stroke_width=4.0).set_points_as_corners(
            [ax_r.c2p(float(k), float(np.clip(np.log10(r), -15.2, 0.0))) for k, r in zip(n_newt, kba_res["newton_res"])])

        n_inc = np.arange(1, len(kba_res["det_err_exp_hist"]) + 1, dtype=float)
        c_eul = DashedVMobject(
            VMobject(color=self.accent_alt(), stroke_width=3.6).set_points_as_corners(
                [ax_r.c2p(float(k), float(np.clip(np.log10(e), -15.2, 0.0))) for k, e in zip(n_inc, kba_res["det_err_eul_hist"])]),
            num_dashes=26,
        )
        c_exp = VMobject(color=ManimColor("#4ADE80"), stroke_width=4.0).set_points_as_corners(
            [ax_r.c2p(float(k), float(np.clip(np.log10(e), -15.2, 0.0))) for k, e in zip(n_inc, kba_res["det_err_exp_hist"])])

        leg_r = VGroup(
            _math_legend_entry(self, r"\text{Euler }|\det\mathbf{F}^p - 1|", self.accent_alt(), font_size=20),
            _math_legend_entry(self, r"\text{Newton }|\mathbf{R}_S|", self.highlight(), font_size=20),
            _math_legend_entry(self, r"\exp\text{ map }|\det\mathbf{F}^p - 1|", ManimColor("#4ADE80"), font_size=20),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.10).move_to(ax_r.c2p(6.5, -8.2))

        eq_ls = VGroup(
            MathTex(r"\mathbf{F}(\mathbf{x})", font_size=33, color=self.accent()),
            MathTex("=", font_size=33, color=self.ink()),
            MathTex(r"\bar{\mathbf{F}} - \boldsymbol{\Gamma}^0 * \bigl(\mathbf{P}(\mathbf{F}) - \mathbb{C}^0 : \mathbf{F}\bigr)",
                    font_size=33, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.26)

        eq_exp = VGroup(
            MathTex(r"\mathbf{F}^p_{n+1}", font_size=34, color=ManimColor("#4ADE80")),
            MathTex("=", font_size=34, color=self.ink()),
            MathTex(r"\exp\!\left(\Delta t \sum_{\alpha} \dot{\gamma}^\alpha_{n+1}\,\mathbf{P}^\alpha\right)\mathbf{F}^p_n",
                    font_size=34, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.22)

        # Beat 0 & 1: Headline + Lippmann-Schwinger spectral equation
        self.play_for_beat(0, FadeIn(headline), total_beats=12, frac=1.00)
        self.play_for_beat(1, Write(eq_ls), total_beats=12, frac=1.00)

        # Beat 2: Emphasize reference stiffness C^0 & FFT Green convolution
        self.play_for_beat(2, Indicate(eq_ls[2], color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 3 & 4: Left log-log 3D voxel scaling chart (FFT O(M log M) beating FEM!)
        self.play_for_beat(3, FadeIn(fr_l), FadeIn(xl_lab), FadeIn(yl_lab), Create(c_fem), FadeIn(leg_l[0]), total_beats=12, frac=1.00)
        self.play_for_beat(4, Create(c_fft), FadeIn(leg_l[1]), total_beats=12, frac=1.00)

        # Beat 5 & 6: Transition to local integration -> right frame + Euler volume drift curve
        self.play_for_beat(5, FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), total_beats=12, frac=1.00)
        self.play_for_beat(6, Create(c_eul), FadeIn(leg_r[0]), total_beats=12, frac=1.00)

        # Beat 7: Swap bottom equation cleanly (frac=0.35 -> 1.00) -> KBA volume-preserving exponential map!
        self.play_for_beat(7, FadeOut(eq_ls), total_beats=12, frac=0.35)
        self.play_for_beat(7, Write(eq_exp), total_beats=12, frac=1.00)

        # Beat 8: Highlight det(exp(traceless)) = 1 exact conservation
        self.play_for_beat(8, Indicate(eq_exp, color=ManimColor("#4ADE80")), total_beats=12, frac=1.00)

        # Beat 9 & 10: Plot real quadratic Newton stress drop + machine-zero exponential volume error!
        self.play_for_beat(9, Create(c_newt), FadeIn(leg_r[1]), total_beats=12, frac=1.00)
        self.play_for_beat(10, Create(c_exp), FadeIn(leg_r[2]), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Scene 15 (Selector & Recap)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_l), FadeOut(xl_lab), FadeOut(yl_lab),
            FadeOut(c_fem), FadeOut(c_fft), FadeOut(leg_l),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab),
            FadeOut(c_eul), FadeOut(c_newt), FadeOut(c_exp), FadeOut(leg_r),
            FadeOut(eq_exp),
        )


# ---------------------------------------------------------------------------
# Scene 15: 4-Stage Crystal Plasticity Selector, Roadmap & URL-Free Closing (10 beats)
# ---------------------------------------------------------------------------

class CpSelectorRecapScene(SciVidScene):
    scene_id = "s15_cp_selector_and_recap"
    default_duration_s = 68.0

    def construct(self):
        from manim import (
            Arrow, FadeIn, FadeOut, ManimColor, MathTex, RoundedRectangle, UP, VGroup,
        )

        headline = self.make_text("Pick slip physics, hardening, scale, and solver")
        headline.to_edge(UP, buff=0.34)

        step_xs = [-4.65, -1.55, 1.55, 4.65]

        # ---- Part A (Beats 0..4): 4-Stage Crystal Plasticity Model Selector ----
        step_specs = [
            ("1. Lattice Slip", r"\text{FCC / BCC / Twin}", self.accent()),
            ("2. Hardening", r"g^\alpha,\; \rho,\; \chi^\alpha", self.highlight()),
            ("3. Size Scale", r"D / \ell \to \text{GND}", ManimColor("#4ADE80")),
            ("4. Solver", r"\text{VPSC / FFT / FEM}", self.accent_alt()),
        ]
        step_cards = VGroup()
        step_borders = []
        step_arrows = VGroup()
        for idx, ((st_title, st_math, col), sx) in enumerate(zip(step_specs, step_xs)):
            box = RoundedRectangle(
                corner_radius=0.14, width=2.68, height=1.35,
                fill_color=ManimColor("#161E2E"), fill_opacity=0.95,
                stroke_color=ManimColor("#3A4760"), stroke_width=2.0,
            ).move_to([sx, 1.55, 0.0])
            t_m = self.make_text(st_title, color=col).scale(0.62).move_to([sx, 1.88, 0.0])
            m_m = MathTex(st_math, font_size=24, color=self.ink()).move_to([sx, 1.24, 0.0])
            step_borders.append((box, col))
            step_cards.add(VGroup(box, t_m, m_m))
            if idx < 3:
                arr = Arrow(
                    [sx + 1.38, 1.55, 0.0], [step_xs[idx + 1] - 1.38, 1.55, 0.0],
                    buff=0.02, color=self.ink(), stroke_width=2.6, max_tip_length_to_length_ratio=0.45,
                )
                step_arrows.add(arr)

        mat_specs = [
            ("FCC Metals", r"\{111\}\langle 110\rangle", "Voce or KM", self.accent()),
            ("BCC Steels", r"\text{Non-Schmid}", "Peierls + Core", self.highlight()),
            ("Micro Parts", r"D \lesssim \ell", "Nye GND / MSG", ManimColor("#4ADE80")),
            ("Polycrystals", r"\det\mathbf{F}^p = 1", "FFT or CPFEM", self.accent_alt()),
        ]
        mat_cards = VGroup()
        for (m_name, m_eq, m_sol, col), sx in zip(mat_specs, step_xs):
            box = RoundedRectangle(
                corner_radius=0.14, width=2.76, height=2.05,
                fill_color=ManimColor("#141C2B"), fill_opacity=0.95,
                stroke_color=col, stroke_width=1.8,
            ).move_to([sx, -1.05, 0.0])
            n_m = self.make_text(m_name, color=self.ink()).scale(0.62).move_to([sx, -0.45, 0.0])
            e_m = MathTex(m_eq, font_size=26, color=col).move_to([sx, -1.05, 0.0])
            s_m = self.make_text(m_sol, color=ManimColor("#B8C7DC")).scale(0.56).move_to([sx, -1.66, 0.0])
            mat_cards.add(VGroup(box, n_m, e_m, s_m))

        # ---- Part B (Beats 5..9): 4-Stage Roadmap + URL-Free Closing Studio Card ----
        stage_specs = [
            ("1. Kinematics & Flow", self.accent()),
            ("2. Hardening & Defects", self.highlight()),
            ("3. Gradients & GNDs", ManimColor("#4ADE80")),
            ("4. VPSC, FEM & FFT", self.accent_alt()),
        ]
        road_cards = VGroup()
        road_borders = []
        for (r_title, col), sx in zip(stage_specs, step_xs):
            box = RoundedRectangle(
                corner_radius=0.14, width=2.84, height=1.65,
                fill_color=ManimColor("#161E2E"), fill_opacity=0.95,
                stroke_color=ManimColor("#3A4760"), stroke_width=2.0,
            ).move_to([sx, 0.90, 0.0])
            t_m = self.make_text(r_title, color=col).scale(0.52).move_to(box.get_center())
            road_borders.append((box, col))
            road_cards.add(VGroup(box, t_m))

        cta_box = RoundedRectangle(
            corner_radius=0.14, width=11.4, height=1.06,
            fill_color=ManimColor("#141E30"), fill_opacity=0.95,
            stroke_color=self.highlight(), stroke_width=2.6,
        ).move_to([0.0, -1.25, 0.0])
        cta_txt = self.make_text("Hands-on Crystal Plasticity Studio (21 Slides)", color=self.highlight()).scale(0.86).move_to(cta_box.get_center())
        footer = self.make_text("Hands-on studio and open-source code linked below", color=self.accent()).scale(0.86).move_to([0.0, -2.60, 0.0])

        # Beat 0: Headline + 4-stage model selector chain
        self.play_for_beat(0, FadeIn(headline), FadeIn(step_cards), FadeIn(step_arrows), total_beats=10, frac=1.00)

        # Beat 1: Highlight Step 1 (Lattice Slip) + reveal 4 material cards
        self.play_for_beat(1, step_borders[0][0].animate.set_stroke(step_borders[0][1], width=3.8), FadeIn(mat_cards), total_beats=10, frac=1.00)

        # Beat 2: Highlight Step 2 (Hardening Physics)
        self.play_for_beat(
            2,
            step_borders[0][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            step_borders[1][0].animate.set_stroke(step_borders[1][1], width=3.8),
            total_beats=10, frac=1.00)

        # Beat 3: Highlight Step 3 (Size Scale D / ell)
        self.play_for_beat(
            3,
            step_borders[1][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            step_borders[2][0].animate.set_stroke(step_borders[2][1], width=3.8),
            total_beats=10, frac=1.00)

        # Beat 4: Highlight Step 4 (Polycrystal Solver)
        self.play_for_beat(
            4,
            step_borders[2][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            step_borders[3][0].animate.set_stroke(step_borders[3][1], width=3.8),
            total_beats=10, frac=1.00)

        # Beat 5: Swap cleanly to 4-stage roadmap (split frac avoids parent+child clash!)
        self.play_for_beat(5, FadeOut(step_cards), FadeOut(step_arrows), FadeOut(mat_cards), FadeIn(road_cards), total_beats=10, frac=0.50)
        self.play_for_beat(5, road_borders[0][0].animate.set_stroke(road_borders[0][1], width=3.8), total_beats=10, frac=1.00)

        # Beat 6: Highlight Stage 2 (Hardening & Defects)
        self.play_for_beat(
            6,
            road_borders[0][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            road_borders[1][0].animate.set_stroke(road_borders[1][1], width=3.8),
            total_beats=10, frac=1.00)

        # Beat 7: Highlight Stages 3 & 4
        self.play_for_beat(
            7,
            road_borders[1][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            road_borders[2][0].animate.set_stroke(road_borders[2][1], width=3.8),
            road_borders[3][0].animate.set_stroke(road_borders[3][1], width=3.8),
            total_beats=10, frac=1.00)

        # Beat 8: Reset roadmap borders + reveal gold URL-free Studio banner and footer pointing below
        self.play_for_beat(
            8,
            road_borders[2][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            road_borders[3][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            FadeIn(cta_box), FadeIn(cta_txt), FadeIn(footer),
            total_beats=10, frac=1.00)

        # Beat 9: Warm sign-off hold then smooth fade out
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(road_cards), FadeOut(cta_box), FadeOut(cta_txt), FadeOut(footer),
        )
