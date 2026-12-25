"""Part III Manim scenes (s11 through s15): Strain Energy Density, 3D Plane Stress vs.
Plane Strain, Navier-Cauchy & Airy Potential, 3D Side-by-Side Euler-Bernoulli Beam &
Kirsch Hole, and 3-Pillar Elasticity Roadmap Recap."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from el_solvers import (
    _div_hex,
    _frame_axes,
    _make_cube_wireframe,
    _make_plot_axes,
    _math_legend_entry,
    _vec_arrow3d,
    airy_field_2d,
    cantilever_3d_beam_mesh,
    kirsch_hole_stress,
    plane_stress_vs_plane_strain,
    strain_energy_split,
)


# ---------------------------------------------------------------------------
# Scene 11: Strain Energy Density W = 1/2 sigma:eps = W_vol + W_dist (11 beats)
# ---------------------------------------------------------------------------

class StrainEnergyDensityScene(SciVidScene):
    scene_id = "s11_strain_energy_density"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Axes, Create, Dot, DOWN, FadeIn, FadeOut, Indicate, LEFT,
            Line, ManimColor, MathTex, Polygon, Rectangle, RIGHT, UP, VGroup, Write,
        )

        headline = self.make_text("Reversible elastic work splits into volume and shape")
        headline.to_edge(UP, buff=0.34)

        # Left framed linear stress-strain ramp with shaded elastic energy triangle W
        ax_l, _, fr_l = _make_plot_axes(
            self, center=(-3.20, 0.42, 0.0), x_len=5.1, y_len=3.65,
            x_range=(0.0, 1.15, 0.25), y_range=(0.0, 1.15, 0.25),
            include_ticks=False,
        )
        xl_lab = MathTex(r"\varepsilon", font_size=28, color=self.ink()).next_to(fr_l, DOWN, buff=0.10)
        y_ax_lab = MathTex(r"\sigma", font_size=28, color=self.ink()).next_to(fr_l, LEFT, buff=0.16)
        yl_lab = MathTex(r"\sigma = E\varepsilon", font_size=28, color=self.ink()).next_to(fr_l, UP, buff=0.10)

        p_orig = ax_l.c2p(0.0, 0.0)
        p_top = ax_l.c2p(0.95, 0.95)
        p_foot = ax_l.c2p(0.95, 0.0)
        ramp_line = Line(p_orig, p_top, color=self.accent(), stroke_width=4.6)
        tri_W = Polygon(p_orig, p_foot, p_top, fill_color=self.accent(), fill_opacity=0.28, stroke_width=0.0)
        dot_state = Dot(p_top, radius=0.09, color=self.highlight())
        lbl_W = MathTex(r"W = \tfrac{1}{2}\sigma\varepsilon", font_size=28, color=self.highlight()).move_to(ax_l.c2p(0.66, 0.28))

        # Right framed two-part bar chart: real volumetric vs distortional energy split!
        e_hyd = strain_energy_split(np.diag([100.0, 100.0, 100.0]), E=200e3, nu=0.30)
        e_uni = strain_energy_split(np.diag([100.0, 0.0, 0.0]), E=200e3, nu=0.30)
        e_shr = strain_energy_split(np.array([[0.0, 80.0, 0.0], [80.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), E=200e3, nu=0.30)

        ax_r = Axes(
            x_range=[0.0, 3.0, 1.0], y_range=[0.0, 1.18, 0.25],
            x_length=5.2, y_length=3.65,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False},
        ).move_to([3.25, 0.42, 0.0])
        fr_r = _frame_axes(self, ax_r, (0.0, 3.0), (0.0, 1.18), 2.1)
        yr_lab = MathTex(r"\text{Share of } W", font_size=27, color=self.ink()).next_to(fr_r, UP, buff=0.10)

        def make_split_bar(slot_x, vf, df, name, sub_tex=None):
            y0 = ax_r.c2p(slot_x, 0.0)[1]
            y_full = ax_r.c2p(slot_x, 1.0)[1]
            h_tot = y_full - y0
            h_d = max(0.0, h_tot * float(df))
            h_v = max(0.0, h_tot * float(vf))
            xc = ax_r.c2p(slot_x, 0.0)[0]
            bw = 0.78
            parts = []
            if h_d > 0.02:
                parts.append(Rectangle(width=bw, height=h_d, fill_color=self.accent_alt(), fill_opacity=0.86, stroke_color=self.ink(), stroke_width=1.2).move_to([xc, y0 + 0.5 * h_d, 0.0]))
            if h_v > 0.02:
                parts.append(Rectangle(width=bw, height=h_v, fill_color=self.accent(), fill_opacity=0.86, stroke_color=self.ink(), stroke_width=1.2).move_to([xc, y0 + h_d + 0.5 * h_v, 0.0]))
            cap = self.make_text(name, color=self.ink()).scale(0.56).move_to([xc, y0 - 0.26, 0.0])
            pct = MathTex(rf"{100.0 * df:.0f}\%\text{{ shape}}", font_size=20, color=self.highlight()).move_to([xc, y_full + 0.24, 0.0])
            parts.extend([cap, pct])
            if sub_tex:
                parts.append(MathTex(sub_tex, font_size=20, color=ManimColor("#9BB2D0")).move_to([xc, y0 - 0.56, 0.0]))
            return VGroup(*parts)

        bar_hyd = make_split_bar(0.55, e_hyd["vol_frac"], e_hyd["dist_frac"], "Hydro.")
        bar_uni = make_split_bar(1.50, e_uni["vol_frac"], e_uni["dist_frac"], "Uniaxial", sub_tex=r"(\nu = 0.3)")
        bar_shr = make_split_bar(2.45, e_shr["vol_frac"], e_shr["dist_frac"], "Shear")

        leg_r = VGroup(
            _math_legend_entry(self, r"W_{\mathrm{vol}}\text{ (volume)}", self.accent(), font_size=22),
            _math_legend_entry(self, r"W_{\mathrm{dist}}\text{ (shape)}", self.accent_alt(), font_size=22),
        ).arrange(RIGHT, buff=0.32).move_to([3.25, -2.42, 0.0])

        eq_W = MathTex(
            r"W(\boldsymbol{\varepsilon}) = \frac{1}{2}\,\boldsymbol{\sigma}:\boldsymbol{\varepsilon} = W_{\mathrm{vol}} + W_{\mathrm{dist}}",
            font_size=33, color=self.ink(),
        ).to_edge(DOWN, buff=0.28)
        eq_split = MathTex(
            r"W_{\mathrm{vol}} = \frac{p^2}{2K}, \qquad W_{\mathrm{dist}} = G\,\mathbf{e}:\mathbf{e} = \frac{\sigma_{\mathrm{vM}}^2}{6G}",
            font_size=32, color=self.highlight(),
        ).to_edge(DOWN, buff=0.28)

        # Beat 0 & 1: Headline + stress-strain frame + elastic ramp & shaded triangle W
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr_l), FadeIn(xl_lab), FadeIn(y_ax_lab), FadeIn(yl_lab), total_beats=11, frac=1.00)
        self.play_for_beat(1, Create(ramp_line), FadeIn(tri_W), FadeIn(dot_state), Write(lbl_W), total_beats=11, frac=1.00)

        # Beat 2 & 3: Tensor contraction equation + reversible unloading slide back and up
        self.play_for_beat(2, Write(eq_W), total_beats=11, frac=1.00)
        self.play_for_beat(3, dot_state.animate.move_to(ax_l.c2p(0.28, 0.28)), total_beats=11, frac=0.50)
        self.play_for_beat(3, dot_state.animate.move_to(p_top), total_beats=11, frac=1.00)

        # Beat 4 & 5: Reveal right bar frame + volumetric vs shape split equation
        self.play_for_beat(4, FadeIn(fr_r), FadeIn(yr_lab), FadeIn(leg_r), total_beats=11, frac=1.00)
        self.play_for_beat(5, FadeOut(eq_W), total_beats=11, frac=0.35)
        self.play_for_beat(5, Write(eq_split), total_beats=11, frac=1.00)

        # Beat 6 & 7: Highlight distortional energy & von Mises link
        self.play_for_beat(6, FadeIn(bar_hyd), FadeIn(bar_uni), total_beats=11, frac=1.00)
        self.play_for_beat(7, FadeIn(bar_shr), total_beats=11, frac=1.00)

        # Beat 8 & 9: Emphasize 100% volume vs 100% shape bars & von Mises yielding link
        self.play_for_beat(8, Indicate(bar_hyd, color=self.accent()), Indicate(bar_shr, color=self.accent_alt()), total_beats=11, frac=1.00)
        self.play_for_beat(9, Indicate(eq_split, color=self.highlight()), total_beats=11, frac=1.00)

        # Beat 10: Smooth fade out into Scene 12 (3D Plane Stress vs. Plane Strain)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_l), FadeOut(xl_lab), FadeOut(y_ax_lab), FadeOut(yl_lab),
            FadeOut(ramp_line), FadeOut(tri_W), FadeOut(dot_state), FadeOut(lbl_W),
            FadeOut(fr_r), FadeOut(yr_lab), FadeOut(bar_hyd), FadeOut(bar_uni), FadeOut(bar_shr),
            FadeOut(leg_r), FadeOut(eq_split),
        )


# ---------------------------------------------------------------------------
# Scene 12: 3D Side-by-Side Plane Stress vs. Plane Strain in 1:1:1 Cubes (12 beats)
# ---------------------------------------------------------------------------

class PlaneStressVsStrain3DScene(SciVid3DScene):
    scene_id = "s12_plane_stress_vs_strain"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            DEGREES, DOWN, FadeIn, FadeOut, Indicate, ManimColor, MathTex,
            OUT, Polygon, Rotate, Transform, UP, VGroup,
        )

        # Level side-by-side 1:1:1 3D cubes camera orientation
        self.set_camera_orientation(phi=60 * DEGREES, theta=-90 * DEGREES)

        headline = self.make_text("Thin plates thin freely while thick walls lock")
        headline.to_edge(UP, buff=0.34)

        ps_pe = plane_stress_vs_plane_strain(sxx=140.0, syy=60.0, txy=0.0, E=200e3, nu=0.30)
        cube_s = 2.50
        c_left = np.array([-3.20, 0.0, 0.16])
        c_right = np.array([3.20, 0.0, 0.16])
        cub_l = _make_cube_wireframe(center=tuple(c_left), side=cube_s, color="#8FA4C2", stroke_width=1.25)
        cub_r = _make_cube_wireframe(center=tuple(c_right), side=cube_s, color="#8FA4C2", stroke_width=1.25)

        def build_3d_slab(center, hx, hy, hz, col_main, col_side, op=0.84):
            cx, cy, cz = center
            verts = [
                np.array([cx + sx * hx, cy + sy * hy, cz + sz * hz])
                for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)
            ]
            # 6 faces of rectangular 3D block
            faces_idx = [
                (0, 1, 3, 2), (4, 5, 7, 6),  # x = -hx, +hx
                (0, 1, 5, 4), (2, 3, 7, 6),  # y = -hy, +hy
                (0, 2, 6, 4), (1, 3, 7, 5),  # z = -hz, +hz
            ]
            grp = VGroup()
            for idx, (a, b, c_i, d) in enumerate(faces_idx):
                fc = col_main if idx >= 4 else col_side
                p = Polygon(
                    verts[a], verts[b], verts[c_i], verts[d],
                    fill_color=fc, fill_opacity=op,
                    stroke_color=self.ink(), stroke_width=1.1,
                )
                p.set_shade_in_3d(False)
                grp.add(p)
            return grp

        # Left cube: Thin plate (plane stress: stretches in x, pinches visibly thinner in z!)
        slab_ps_ref = build_3d_slab(c_left, 0.64, 0.58, 0.25, ManimColor("#4CA8C2"), ManimColor("#2E6E85"))
        slab_ps_def = build_3d_slab(c_left, 0.86, 0.64, 0.12, ManimColor("#58C4DD"), ManimColor("#368CA8"))

        # Tension pull arrows along +/- x and thinning pinch arrows along +/- z
        arr_ps_x = VGroup(
            _vec_arrow3d(c_left + [0.88, 0.0, 0.0], c_left + [1.22, 0.0, 0.0], color=self.accent_alt(), stroke_width=4.4, tip_len=0.14, tip_r=0.055),
            _vec_arrow3d(c_left + [-0.88, 0.0, 0.0], c_left + [-1.22, 0.0, 0.0], color=self.accent_alt(), stroke_width=4.4, tip_len=0.14, tip_r=0.055),
        )
        arr_ps_thin = VGroup(
            _vec_arrow3d(c_left + [0.0, 0.0, 0.56], c_left + [0.0, 0.0, 0.17], color=self.accent(), stroke_width=4.0, tip_len=0.13, tip_r=0.050),
            _vec_arrow3d(c_left + [0.0, 0.0, -0.56], c_left + [0.0, 0.0, -0.17], color=self.accent(), stroke_width=4.0, tip_len=0.13, tip_r=0.050),
        )

        # Right cube: Thick wall (plane strain: locked z thickness + gold reaction stress sigma_zz!)
        slab_pe_ref = build_3d_slab(c_right, 0.64, 0.58, 0.68, ManimColor("#3C689E"), ManimColor("#284B76"))
        slab_pe_def = build_3d_slab(c_right, 0.77, 0.62, 0.68, ManimColor("#4A88C8"), ManimColor("#306096"))

        # Rigid z-constraint caps at top & bottom faces
        cap_top = Polygon(
            c_right + [-0.94, -0.82, 0.71], c_right + [0.94, -0.82, 0.71],
            c_right + [0.94, 0.82, 0.71], c_right + [-0.94, 0.82, 0.71],
            fill_color=ManimColor("#9BB2D0"), fill_opacity=0.22, stroke_color=ManimColor("#9BB2D0"), stroke_width=1.4,
        )
        cap_bot = Polygon(
            c_right + [-0.94, -0.82, -0.71], c_right + [0.94, -0.82, -0.71],
            c_right + [0.94, 0.82, -0.71], c_right + [-0.94, 0.82, -0.71],
            fill_color=ManimColor("#9BB2D0"), fill_opacity=0.22, stroke_color=ManimColor("#9BB2D0"), stroke_width=1.4,
        )
        cap_top.set_shade_in_3d(False)
        cap_bot.set_shade_in_3d(False)
        pe_caps = VGroup(cap_top, cap_bot)

        arr_pe_x = VGroup(
            _vec_arrow3d(c_right + [0.79, 0.0, 0.0], c_right + [1.14, 0.0, 0.0], color=self.accent_alt(), stroke_width=4.4, tip_len=0.14, tip_r=0.055),
            _vec_arrow3d(c_right + [-0.79, 0.0, 0.0], c_right + [-1.14, 0.0, 0.0], color=self.accent_alt(), stroke_width=4.4, tip_len=0.14, tip_r=0.055),
        )
        arr_pe_szz = VGroup(
            _vec_arrow3d(c_right + [0.0, 0.0, 0.72], c_right + [0.0, 0.0, 1.16], color=self.highlight(), stroke_width=4.8, tip_len=0.15, tip_r=0.060),
            _vec_arrow3d(c_right + [0.0, 0.0, -0.72], c_right + [0.0, 0.0, -1.16], color=self.highlight(), stroke_width=4.8, tip_len=0.15, tip_r=0.060),
        )

        # Matched 20-deg yaw on both cubes so 3D depth pops cleanly while staying level
        yaw = 20 * DEGREES
        for obj in (cub_l, slab_ps_ref, slab_ps_def, arr_ps_x, arr_ps_thin):
            obj.rotate(yaw, axis=OUT, about_point=c_left)
        for obj in (cub_r, slab_pe_ref, slab_pe_def, pe_caps, arr_pe_x, arr_pe_szz):
            obj.rotate(yaw, axis=OUT, about_point=c_right)

        # Fixed-in-frame HUD labels & equations (all text/MathTex -> text_hud!)
        lbl_l = self.make_text("Plane Stress (Thin Plate)", color=self.accent()).scale(0.76).move_to([-3.20, 2.55, 0.0])
        lbl_r = self.make_text("Plane Strain (Thick Wall)", color=self.highlight()).scale(0.76).move_to([3.20, 2.55, 0.0])
        sub_l = MathTex(r"\sigma_{zz} = 0, \quad \varepsilon_{zz} = -\frac{\nu}{E}(\sigma_{xx}+\sigma_{yy})", font_size=24, color=self.accent()).move_to([-3.20, -2.35, 0.0])
        sub_r = MathTex(
            r"\varepsilon_{zz} = 0, \quad \sigma_{zz} = \nu(\sigma_{xx} + \sigma_{yy})",
            font_size=24, color=self.highlight(),
        ).move_to([3.20, -2.35, 0.0])

        eq_def = MathTex(
            r"\text{Plane stress: }\sigma_{zz} = 0, \qquad \text{Plane strain: }\varepsilon_{zz} = 0",
            font_size=32, color=self.ink(),
        ).to_edge(DOWN, buff=0.24)
        eq_eff = MathTex(
            rf"E_{{\mathrm{{eff}}}} = \frac{{E}}{{1-\nu^2}} = {ps_pe['stiff_ratio']:.2f}\,E, \qquad \nu_{{\mathrm{{eff}}}} = \frac{{\nu}}{{1-\nu}}",
            font_size=32, color=ManimColor("#4ADE80"),
        ).to_edge(DOWN, buff=0.24)

        text_hud = [headline, lbl_l, lbl_r, sub_l, sub_r, eq_def, eq_eff]
        self.add_fixed_in_frame_mobjects(*text_hud)
        for m in text_hud:
            m.set_opacity(0.0)

        # Beat 0 & 1: Headline + two level side-by-side 1:1:1 cubes on Beat 0, both slabs + labels on Beat 1
        self.play_for_beat(0, headline.animate.set_opacity(1.0), eq_def.animate.set_opacity(1.0), FadeIn(cub_l), FadeIn(cub_r), total_beats=12, frac=1.00)
        self.play_for_beat(1, FadeIn(slab_ps_ref), FadeIn(slab_pe_ref), lbl_l.animate.set_opacity(1.0), lbl_r.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 2, 3 & 4: Thin plate left -> stretch in x and pinch freely thinner along z!
        self.play_for_beat(2, Indicate(lbl_l, color=self.accent()), Indicate(slab_ps_ref, color=self.accent(), scale_factor=1.04), total_beats=12, frac=1.00)
        self.play_for_beat(3, Transform(slab_ps_ref, slab_ps_def), FadeIn(arr_ps_x), total_beats=12, frac=1.00)
        self.play_for_beat(4, FadeIn(arr_ps_thin), sub_l.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 5, 6 & 7: Thick wall right -> rigid caps lock eps_zz = 0 & create gold reaction stress sigma_zz!
        self.play_for_beat(5, FadeIn(pe_caps), Indicate(lbl_r, color=self.highlight()), total_beats=12, frac=1.00)
        self.play_for_beat(6, Transform(slab_pe_ref, slab_pe_def), FadeIn(arr_pe_x), total_beats=12, frac=1.00)
        self.play_for_beat(7, FadeIn(arr_pe_szz), sub_r.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 8: Synchronized 3D rotation of both level cubes + finish fading in E_eff well BEFORE hero (~75-80%)!
        grp_l = VGroup(cub_l, slab_ps_ref, arr_ps_x, arr_ps_thin)
        grp_r = VGroup(cub_r, slab_pe_ref, pe_caps, arr_pe_x, arr_pe_szz)
        self.play_for_beat(
            8,
            Rotate(grp_l, angle=0.32, axis=OUT, about_point=c_left),
            Rotate(grp_r, angle=0.32, axis=OUT, about_point=c_right),
            eq_def.animate.set_opacity(0.0),
            total_beats=12, frac=0.52, max_anim_s=1.40,
        )
        self.play_for_beat(
            8,
            Rotate(grp_l, angle=0.22, axis=OUT, about_point=c_left),
            Rotate(grp_r, angle=0.22, axis=OUT, about_point=c_right),
            eq_eff.animate.set_opacity(1.0),
            total_beats=12, frac=1.00, max_anim_s=1.20,
        )

        # Beat 9 & 10: Highlight already full-opacity E_eff & nu_eff while gently rotating both 3D cubes!
        self.play_for_beat(
            9,
            Indicate(eq_eff, color=ManimColor("#4ADE80")),
            Rotate(grp_l, angle=-0.26, axis=OUT, about_point=c_left),
            Rotate(grp_r, angle=-0.26, axis=OUT, about_point=c_right),
            total_beats=12, frac=1.00,
        )
        self.play_for_beat(
            10,
            Indicate(eq_eff, color=ManimColor("#4ADE80")),
            Rotate(grp_l, angle=0.26, axis=OUT, about_point=c_left),
            Rotate(grp_r, angle=0.26, axis=OUT, about_point=c_right),
            total_beats=12, frac=1.00,
        )

        # Beat 11: Smooth fade out into Scene 13 (Navier-Cauchy & Airy Potential)
        self.fade_out_at_end(
            FadeOut(grp_l), FadeOut(grp_r),
            *[m.animate.set_opacity(0.0) for m in text_hud],
        )


# ---------------------------------------------------------------------------
# Scene 13: Navier-Cauchy Vector PDE & 2D Biharmonic Airy Potential (12 beats)
# ---------------------------------------------------------------------------

class NavierCauchyAiryScene(SciVidScene):
    scene_id = "s13_navier_cauchy_airy"
    default_duration_s = 86.0

    def construct(self):
        from manim import (
            Arrow, Axes, DashedLine, DOWN, FadeIn, FadeOut, Indicate, LEFT,
            Line, ManimColor, MathTex, Rectangle, RIGHT,
            RoundedRectangle, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Biharmonic Airy potential solves two-dimensional elasticity exactly")
        headline.to_edge(UP, buff=0.34)

        # ---- Phase A (Beats 0..3): 3-Pillar Wiring Schematic -> Navier-Cauchy Displacement PDE ----
        p_specs = [
            ("Strain", r"\boldsymbol{\varepsilon}(\mathbf{u})", self.accent(), -4.25),
            ("Hooke", r"\boldsymbol{\sigma}(\boldsymbol{\varepsilon})", self.highlight(), 0.0),
            ("Balance", r"\nabla\cdot\boldsymbol{\sigma}+\mathbf{b}=\mathbf{0}", ManimColor("#4ADE80"), 4.25),
        ]
        pills = VGroup()
        for name, math_s, col, sx in p_specs:
            box = RoundedRectangle(
                corner_radius=0.14, width=3.20, height=1.28,
                fill_color=ManimColor("#141C2B"), fill_opacity=0.94, stroke_color=col, stroke_width=2.2,
            ).move_to([sx, 1.75, 0.0])
            t1 = self.make_text(name, color=col).scale(0.62).move_to([sx, 2.08, 0.0])
            t2 = MathTex(math_s, font_size=26, color=self.ink()).move_to([sx, 1.46, 0.0])
            pills.add(VGroup(box, t1, t2))
        arr_p1 = MathTex(r"\longrightarrow", font_size=34, color=self.ink()).move_to([-2.12, 1.75, 0.0])
        arr_p2 = MathTex(r"\longrightarrow", font_size=34, color=self.ink()).move_to([2.12, 1.75, 0.0])

        wire_nc = VGroup(
            Arrow([-4.25, 1.08, 0.0], [-1.90, 0.34, 0.0], buff=0.04, color=self.accent(), stroke_width=2.6, max_tip_length_to_length_ratio=0.14),
            Arrow([0.0, 1.08, 0.0], [0.0, 0.34, 0.0], buff=0.04, color=self.highlight(), stroke_width=2.6, max_tip_length_to_length_ratio=0.20),
            Arrow([4.25, 1.08, 0.0], [1.90, 0.34, 0.0], buff=0.04, color=ManimColor("#4ADE80"), stroke_width=2.6, max_tip_length_to_length_ratio=0.14),
        )
        nc_box = RoundedRectangle(
            corner_radius=0.14, width=11.60, height=1.34,
            fill_color=ManimColor("#141C2B"), fill_opacity=0.94, stroke_color=self.accent(), stroke_width=2.3,
        ).move_to([0.0, -0.36, 0.0])
        eq_nc = MathTex(
            r"\mu\,\nabla^2 \mathbf{u} + (\lambda + \mu)\,\nabla(\nabla\cdot\mathbf{u}) + \mathbf{b} = \mathbf{0}",
            font_size=35, color=self.accent(),
        ).move_to(nc_box.get_center())
        nc_sub_box = RoundedRectangle(
            corner_radius=0.12, width=8.60, height=0.82,
            fill_color=ManimColor("#162133"), fill_opacity=0.92, stroke_color=self.highlight(), stroke_width=1.8,
        ).move_to([0.0, -1.82, 0.0])
        nc_sub = self.make_text("Navier-Cauchy Displacement PDE (3D Finite Elements)", color=self.highlight()).scale(0.66).move_to(nc_sub_box.get_center())

        # ---- Phase B (Beats 4..7): Full-Canvas 2D Airy Shortcut Wiring Schematic (Zero Blank Void!) ----
        airy_top = VGroup(
            RoundedRectangle(
                corner_radius=0.14, width=5.60, height=1.02,
                fill_color=ManimColor("#141C2B"), fill_opacity=0.95, stroke_color=self.accent(), stroke_width=2.4,
            ).move_to([0.0, 1.92, 0.0]),
            MathTex(r"\text{Scalar Airy Potential }\phi(x, y)", font_size=30, color=self.accent()).move_to([0.0, 1.92, 0.0]),
        )
        airy_arrows = VGroup(
            Arrow([-1.40, 1.38, 0.0], [-4.25, 0.78, 0.0], buff=0.04, color=self.accent(), stroke_width=2.6, max_tip_length_to_length_ratio=0.12),
            Arrow([0.0, 1.38, 0.0], [0.0, 0.78, 0.0], buff=0.04, color=self.accent(), stroke_width=2.6, max_tip_length_to_length_ratio=0.24),
            Arrow([1.40, 1.38, 0.0], [4.25, 0.78, 0.0], buff=0.04, color=self.highlight(), stroke_width=2.6, max_tip_length_to_length_ratio=0.12),
        )
        airy_cards = VGroup()
        for math_s, col, sx in (
            (r"\sigma_{xx} = \frac{\partial^2 \phi}{\partial y^2}", self.accent_alt(), -4.25),
            (r"\sigma_{yy} = \frac{\partial^2 \phi}{\partial x^2}", self.accent(), 0.0),
            (r"\sigma_{xy} = -\frac{\partial^2 \phi}{\partial x\,\partial y}", self.highlight(), 4.25),
        ):
            bx = RoundedRectangle(
                corner_radius=0.14, width=3.55, height=1.22,
                fill_color=ManimColor("#141C2B"), fill_opacity=0.95, stroke_color=col, stroke_width=2.2,
            ).move_to([sx, 0.14, 0.0])
            mt = MathTex(math_s, font_size=28, color=col).move_to([sx, 0.14, 0.0])
            airy_cards.add(VGroup(bx, mt))

        airy_eq_card = VGroup(
            RoundedRectangle(
                corner_radius=0.14, width=5.60, height=1.08,
                fill_color=ManimColor("#13231E"), fill_opacity=0.94, stroke_color=ManimColor("#4ADE80"), stroke_width=2.2,
            ).move_to([-3.05, -1.48, 0.0]),
            MathTex(r"\nabla\cdot\boldsymbol{\sigma} = \mathbf{0}\;\;\text{(automatic)}", font_size=27, color=ManimColor("#4ADE80")).move_to([-3.05, -1.48, 0.0]),
        )
        airy_comp_card = VGroup(
            RoundedRectangle(
                corner_radius=0.14, width=5.60, height=1.08,
                fill_color=ManimColor("#231E14"), fill_opacity=0.94, stroke_color=self.highlight(), stroke_width=2.2,
            ).move_to([3.05, -1.48, 0.0]),
            MathTex(r"\text{Compatibility }\eta = 0 \implies \nabla^4\phi = 0", font_size=26, color=self.highlight()).move_to([3.05, -1.48, 0.0]),
        )

        # ---- Phase C (Beats 8..11): Exact Cantilever Heatmap (Root LEFT, Tip RIGHT!) + Right Stress Profiles ----
        field = airy_field_2d(case="cantilever", load_scale=1.0, nx=25, ny=13, L=4.0, c=1.0)
        # Flip x -> L - x so the clamped high-stress root is on the LEFT and free tip is on the RIGHT (matching s01 & s14!)
        sxx_plot = field["sxx"][:, ::-1]
        max_sxx = float(np.max(np.abs(sxx_plot)))

        rect_w, rect_h = 5.40, 2.75
        rc_l = np.array([-2.55, 0.35, 0.0])
        n_rows, n_cols = sxx_plot.shape[0] - 1, sxx_plot.shape[1] - 1
        cw, ch = rect_w / n_cols, rect_h / n_rows
        x0_m = rc_l[0] - 0.5 * rect_w
        y0_m = rc_l[1] - 0.5 * rect_h
        heat_grp = VGroup()
        for iy in range(n_rows):
            for ix in range(n_cols):
                val = 0.25 * (
                    sxx_plot[iy, ix] + sxx_plot[iy, ix + 1]
                    + sxx_plot[iy + 1, ix + 1] + sxx_plot[iy + 1, ix]
                ) / max(max_sxx, 1e-6)
                cell = Rectangle(
                    width=cw + 0.01, height=ch + 0.01,
                    fill_color=ManimColor(_div_hex(val)), fill_opacity=0.92, stroke_width=0.0,
                ).move_to([x0_m + (ix + 0.5) * cw, y0_m + (iy + 0.5) * ch, 0.0])
                heat_grp.add(cell)
        fr_m = Rectangle(width=rect_w, height=rect_h, color=self.ink(), stroke_width=2.1, fill_opacity=0.0).move_to(rc_l)
        neut_l = DashedLine([x0_m, rc_l[1], 0.0], [x0_m + rect_w, rc_l[1], 0.0], color=self.ink(), stroke_width=1.4)
        cut_x = x0_m + 0.30 * rect_w
        cut_line = DashedLine([cut_x, y0_m, 0.0], [cut_x, y0_m + rect_h, 0.0], color=self.highlight(), stroke_width=2.0)

        # Clamped left wall hatch + downward tip load arrow P on the right free tip
        wall_clamp = VGroup(
            Line([x0_m, y0_m - 0.14, 0.0], [x0_m, y0_m + rect_h + 0.14, 0.0], color=ManimColor("#9BB2D0"), stroke_width=4.0),
        )
        for hy in np.linspace(y0_m + 0.08, y0_m + rect_h - 0.08, 6):
            wall_clamp.add(Line([x0_m, float(hy), 0.0], [x0_m - 0.24, float(hy) - 0.20, 0.0], color=ManimColor("#9BB2D0"), stroke_width=1.8))

        tip_arr = Arrow(
            [x0_m + rect_w + 0.22, rc_l[1] + 0.55, 0.0],
            [x0_m + rect_w + 0.22, rc_l[1] - 0.45, 0.0],
            buff=0.0, color=self.accent_alt(), stroke_width=4.4,
        )
        tip_lbl = MathTex(r"P", font_size=26, color=self.accent_alt()).next_to(tip_arr, RIGHT, buff=0.08)
        tip_load = VGroup(tip_arr, tip_lbl)

        hdr_m = MathTex(r"\sigma_{xx}(x, y) = \frac{\partial^2\phi}{\partial y^2}\;\;(\text{Cantilever})", font_size=26, color=self.ink()).next_to(fr_m, UP, buff=0.14)
        phi_poly_tag = MathTex(r"\phi \propto \tfrac{1}{3} x y^3 - c^2 x y", font_size=24, color=self.accent()).next_to(fr_m, DOWN, buff=0.22)

        # Right framed cross-section profile showing linear sigma_xx(y) & parabolic sigma_xy(y)
        ax_p = Axes(
            x_range=[-1.15, 1.15, 0.5], y_range=[-1.05, 1.05, 0.5],
            x_length=3.90, y_length=2.75,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False},
        ).move_to([3.75, 0.35, 0.0])
        fr_p = _frame_axes(self, ax_p, (-1.15, 1.15), (-1.05, 1.05), 2.1)
        z_line = DashedLine(ax_p.c2p(0.0, -1.05), ax_p.c2p(0.0, 1.05), color=ManimColor("#7A8FA8"), stroke_width=1.4)
        y_lab_p = MathTex(r"y", font_size=25, color=self.ink()).next_to(fr_p, LEFT, buff=0.14)
        hdr_p = MathTex(r"\text{Cross-Section Profile } (y)", font_size=26, color=self.ink()).next_to(fr_p, UP, buff=0.14)

        ys_p = np.linspace(-1.0, 1.0, 41)
        c_sxx = VMobject(color=self.accent_alt(), stroke_width=4.0).set_points_as_corners(
            [ax_p.c2p(float(y), float(y)) for y in ys_p]
        )
        c_sxy = VMobject(color=self.highlight(), stroke_width=4.0).set_points_as_corners(
            [ax_p.c2p(float(1.0 - y * y), float(y)) for y in ys_p]
        )
        leg_p = VGroup(
            _math_legend_entry(self, r"\sigma_{xx}\text{ (linear)}", self.accent_alt(), font_size=22),
            _math_legend_entry(self, r"\sigma_{xy}\text{ (parabolic)}", self.highlight(), font_size=22),
        ).arrange(RIGHT, buff=0.28).next_to(fr_p, DOWN, buff=0.22)

        eq_bih = MathTex(
            r"\nabla^4 \phi = \frac{\partial^4 \phi}{\partial x^4} + 2\frac{\partial^4 \phi}{\partial x^2 \partial y^2} + \frac{\partial^4 \phi}{\partial y^4} = 0",
            font_size=31, color=self.ink(),
        ).to_edge(DOWN, buff=0.26)

        phase_a_items = [pills, arr_p1, arr_p2, wire_nc, nc_box, eq_nc, nc_sub_box, nc_sub]
        phase_b_items = [
            airy_top, airy_arrows,
            airy_cards[0][0], airy_cards[0][1],
            airy_cards[1][0], airy_cards[1][1],
            airy_cards[2][0], airy_cards[2][1],
            airy_eq_card, airy_comp_card,
        ]
        phase_c = VGroup(
            heat_grp, fr_m, wall_clamp, tip_load, neut_l, cut_line, hdr_m,
            fr_p, z_line, y_lab_p, hdr_p, c_sxx, c_sxy, leg_p,
        )

        # Beat 0 & 1: Headline + 3-pillar wiring schematic feeding Navier-Cauchy PDE
        self.play_for_beat(0, FadeIn(headline), FadeIn(pills), FadeIn(arr_p1), FadeIn(arr_p2), total_beats=12, frac=1.00)
        self.play_for_beat(1, FadeIn(wire_nc), FadeIn(nc_box), Write(eq_nc), total_beats=12, frac=1.00)

        # Beat 2 & 3: Emphasize Navier-Cauchy terms & 3D FEM foundation card
        self.play_for_beat(2, Indicate(eq_nc, color=self.accent()), total_beats=12, frac=1.00)
        self.play_for_beat(3, FadeIn(nc_sub_box), FadeIn(nc_sub), total_beats=12, frac=1.00)

        # Beat 4: Simultaneous crossfade Phase A -> Airy potential schematic (ZERO blank canvas!)
        self.play_for_beat(
            4,
            *[FadeOut(m) for m in phase_a_items],
            FadeIn(airy_top), FadeIn(airy_arrows), FadeIn(airy_cards[0][0]), FadeIn(airy_cards[1][0]), FadeIn(airy_cards[2][0]),
            total_beats=12, frac=1.00,
        )

        # Beat 5: Populate sigma_xx and sigma_yy cards from scalar potential phi
        self.play_for_beat(5, Write(airy_cards[0][1]), Write(airy_cards[1][1]), total_beats=12, frac=1.00)

        # Beat 6: Populate sigma_xy card + green automatic equilibrium card
        self.play_for_beat(6, Write(airy_cards[2][1]), FadeIn(airy_eq_card), total_beats=12, frac=1.00)

        # Beat 7: Reveal gold compatibility card asking what keeps stresses gap-free
        self.play_for_beat(7, FadeIn(airy_comp_card), Indicate(airy_comp_card[1], color=self.highlight()), total_beats=12, frac=1.00)

        # Beat 8: Write bottom biharmonic PDE & crossfade straight into FULL cantilever heatmap + right profiles BEFORE hero (~75-80%)!
        self.play_for_beat(8, Write(eq_bih), Indicate(airy_comp_card, color=self.highlight()), total_beats=12, frac=0.32, max_anim_s=1.40)
        self.play_for_beat(8, *[FadeOut(m) for m in phase_b_items], FadeIn(phase_c), total_beats=12, frac=1.00, max_anim_s=1.40)

        # Beat 9: Cantilever heatmap + profiles already 100% opaque -> add Airy polynomial tag & highlight root stress!
        self.play_for_beat(9, Write(phi_poly_tag), Indicate(fr_m, color=self.accent_alt()), total_beats=12, frac=1.00)

        # Beat 10: Spotlight linear sigma_xx(y) and parabolic sigma_xy(y) on right profile panel!
        self.play_for_beat(10, Indicate(c_sxx, color=self.accent_alt(), scale_factor=1.06), total_beats=12, frac=0.50)
        self.play_for_beat(10, Indicate(c_sxy, color=self.highlight(), scale_factor=1.06), total_beats=12, frac=1.00)

        # Beat 11: Hold full visual through scene end and fade out smoothly into Scene 14
        self.fade_out_at_end(FadeOut(headline), FadeOut(phase_c), FadeOut(phi_poly_tag), FadeOut(eq_bih))


# ---------------------------------------------------------------------------
# Scene 14: Level Side-by-Side 3D Euler-Bernoulli Beam & Kirsch Plate (12 beats)
# ---------------------------------------------------------------------------

class EulerBernoulliKirsch3DScene(SciVid3DScene):
    scene_id = "s14_euler_bernoulli_and_kirsch_3d"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            DEGREES, DOWN, FadeIn, FadeOut, Indicate, ManimColor, MathTex,
            OUT, Polygon, Rotate, Transform, UP, VGroup,
        )

        # Level side-by-side 1:1:1 3D cubes camera orientation (theta = -90*DEGREES!)
        self.set_camera_orientation(phi=60 * DEGREES, theta=-90 * DEGREES)

        headline = self.make_text("Beams bend linearly while holes triple peak stress")
        headline.to_edge(UP, buff=0.34)

        cube_s = 2.50
        c_left = np.array([-3.20, 0.0, 0.16])
        c_right = np.array([3.20, 0.0, 0.16])
        cub_l = _make_cube_wireframe(center=tuple(c_left), side=cube_s, color="#8FA4C2", stroke_width=1.25)
        cub_r = _make_cube_wireframe(center=tuple(c_right), side=cube_s, color="#8FA4C2", stroke_width=1.25)

        # ---- Left 1:1:1 Cube: Real 3D Euler-Bernoulli Bending Cantilever Beam ----
        beam = cantilever_3d_beam_mesh(length=1.90, width=0.48, height=0.42, tip_defl=0.40, nu=0.30, nx=10, nz=4)
        xs_b, zs_b = beam["xs"], beam["zs"]
        hw_b, hh_b = beam["half_w"], beam["half_h"]
        def_b, s_b = beam["deform_pt"], beam["stress_norm"]

        def build_eb_3d(scale=1.0, color_stress=True):
            grp = VGroup()
            for y_f in (-hw_b, hw_b):
                for ix in range(len(xs_b) - 1):
                    for iz in range(len(zs_b) - 1):
                        xm = 0.5 * (xs_b[ix] + xs_b[ix + 1])
                        zm = 0.5 * (zs_b[iz] + zs_b[iz + 1])
                        col = ManimColor(_div_hex(s_b(xm, zm))) if color_stress else ManimColor("#4A98B8")
                        p = Polygon(
                            c_left + def_b(xs_b[ix], y_f, zs_b[iz], scale=scale),
                            c_left + def_b(xs_b[ix + 1], y_f, zs_b[iz], scale=scale),
                            c_left + def_b(xs_b[ix + 1], y_f, zs_b[iz + 1], scale=scale),
                            c_left + def_b(xs_b[ix], y_f, zs_b[iz + 1], scale=scale),
                            fill_color=col, fill_opacity=0.90,
                            stroke_color=ManimColor("#101722"), stroke_width=0.60, stroke_opacity=0.55,
                        )
                        p.set_shade_in_3d(False)
                        grp.add(p)
            for z_f in (-hh_b, hh_b):
                for ix in range(len(xs_b) - 1):
                    xm = 0.5 * (xs_b[ix] + xs_b[ix + 1])
                    col = ManimColor(_div_hex(s_b(xm, z_f))) if color_stress else ManimColor("#58C4DD")
                    p = Polygon(
                        c_left + def_b(xs_b[ix], -hw_b, z_f, scale=scale),
                        c_left + def_b(xs_b[ix + 1], -hw_b, z_f, scale=scale),
                        c_left + def_b(xs_b[ix + 1], hw_b, z_f, scale=scale),
                        c_left + def_b(xs_b[ix], hw_b, z_f, scale=scale),
                        fill_color=col, fill_opacity=0.92,
                        stroke_color=ManimColor("#101722"), stroke_width=0.60, stroke_opacity=0.55,
                    )
                    p.set_shade_in_3d(False)
                    grp.add(p)
            return grp

        eb_flat = build_eb_3d(scale=0.0, color_stress=False)
        eb_bent = build_eb_3d(scale=1.0, color_stress=True)
        tip_p = c_left + def_b(xs_b[-1], 0.0, hh_b, scale=1.0)
        eb_load = _vec_arrow3d(tip_p + [0.0, 0.0, 0.58], tip_p + [0.0, 0.0, 0.04], color=self.accent_alt(), stroke_width=4.6, tip_len=0.16, tip_r=0.06)

        # ---- Right 1:1:1 Cube: Real 3D Stretched Kirsch Plate with Round Hole (glowing at 3 sigma_0!) ----
        a_hole = 0.27
        plate_half = 0.92
        z_top, z_bot = 0.13, -0.13
        n_th = 24
        n_r = 6
        ths = np.linspace(0.0, 2.0 * math.pi, n_th + 1)

        def outer_r(th):
            c_t = abs(math.cos(th))
            s_t = abs(math.sin(th))
            return plate_half / max(c_t, s_t, 1e-6)

        kirsch_grp = VGroup()
        for it in range(n_th):
            t0, t1 = float(ths[it]), float(ths[it + 1])
            tm = 0.5 * (t0 + t1)
            r_out0 = outer_r(t0)
            r_out1 = outer_r(t1)
            for ir in range(n_r):
                f0, f1 = ir / float(n_r), (ir + 1) / float(n_r)
                r00 = a_hole + f0 * (r_out0 - a_hole)
                r10 = a_hole + f1 * (r_out0 - a_hole)
                r11 = a_hole + f1 * (r_out1 - a_hole)
                r01 = a_hole + f0 * (r_out1 - a_hole)
                rm = 0.25 * (r00 + r10 + r11 + r01)
                ks = kirsch_hole_stress(rm, tm, a=a_hole, s0=1.0, beta=0.0)
                stt_val = float(ks["stt"])
                # Map [-1, 3] hoop stress cleanly into diverging [-1, 1] scale so 3 sigma_0 glows peak coral!
                norm_c = max(-1.0, min(1.0, stt_val / 2.85))
                col = ManimColor(_div_hex(norm_c))
                p00 = c_right + np.array([r00 * math.cos(t0), r00 * math.sin(t0), z_top])
                p10 = c_right + np.array([r10 * math.cos(t0), r10 * math.sin(t0), z_top])
                p11 = c_right + np.array([r11 * math.cos(t1), r11 * math.sin(t1), z_top])
                p01 = c_right + np.array([r01 * math.cos(t1), r01 * math.sin(t1), z_top])
                quad = Polygon(
                    p00, p10, p11, p01,
                    fill_color=col, fill_opacity=0.92,
                    stroke_color=ManimColor("#101722"), stroke_width=0.50, stroke_opacity=0.45,
                )
                quad.set_shade_in_3d(False)
                kirsch_grp.add(quad)
                # Inner cylindrical hole wall extruded from z_bot to z_top
                if ir == 0:
                    w_hole = Polygon(
                        c_right + np.array([a_hole * math.cos(t0), a_hole * math.sin(t0), z_bot]),
                        c_right + np.array([a_hole * math.cos(t1), a_hole * math.sin(t1), z_bot]),
                        p01, p00,
                        fill_color=col, fill_opacity=0.80,
                        stroke_color=ManimColor("#101722"), stroke_width=0.55,
                    )
                    w_hole.set_shade_in_3d(False)
                    kirsch_grp.add(w_hole)
                # Outer plate side skirt extruded from z_bot to z_top
                if ir == n_r - 1:
                    w_out = Polygon(
                        c_right + np.array([r10 * math.cos(t0), r10 * math.sin(t0), z_bot]),
                        c_right + np.array([r11 * math.cos(t1), r11 * math.sin(t1), z_bot]),
                        p11, p10,
                        fill_color=ManimColor("#2A4868"), fill_opacity=0.72,
                        stroke_color=ManimColor("#101722"), stroke_width=0.55,
                    )
                    w_out.set_shade_in_3d(False)
                    kirsch_grp.add(w_out)

        # Far-field uniaxial pulling arrows sigma_0 on left and right ends of Kirsch plate!
        kirsch_pulls = VGroup(
            _vec_arrow3d(c_right + [plate_half + 0.04, -0.38, 0.0], c_right + [plate_half + 0.38, -0.38, 0.0], color=self.accent_alt(), stroke_width=4.0, tip_len=0.13, tip_r=0.05),
            _vec_arrow3d(c_right + [plate_half + 0.04, 0.38, 0.0], c_right + [plate_half + 0.38, 0.38, 0.0], color=self.accent_alt(), stroke_width=4.0, tip_len=0.13, tip_r=0.05),
            _vec_arrow3d(c_right + [-plate_half - 0.04, -0.38, 0.0], c_right + [-plate_half - 0.38, -0.38, 0.0], color=self.accent_alt(), stroke_width=4.0, tip_len=0.13, tip_r=0.05),
            _vec_arrow3d(c_right + [-plate_half - 0.04, 0.38, 0.0], c_right + [-plate_half - 0.38, 0.38, 0.0], color=self.accent_alt(), stroke_width=4.0, tip_len=0.13, tip_r=0.05),
        )

        # Matched 18-deg yaw on both level cubes so 3D depth reads clearly!
        yaw = 18 * DEGREES
        for obj in (cub_l, eb_flat, eb_bent, eb_load):
            obj.rotate(yaw, axis=OUT, about_point=c_left)
        for obj in (cub_r, kirsch_grp, kirsch_pulls):
            obj.rotate(yaw, axis=OUT, about_point=c_right)

        # Fixed-in-frame HUD labels & focal equations (all text/MathTex -> text_hud!)
        lbl_l = self.make_text("Euler-Bernoulli Beam", color=self.accent()).scale(0.76).move_to([-3.20, 2.55, 0.0])
        lbl_r = self.make_text("Kirsch Plate (Round Hole)", color=self.accent_alt()).scale(0.76).move_to([3.20, 2.55, 0.0])
        tag_l = MathTex(r"EI\,w'''' = q, \quad I = \frac{bh^3}{12}", font_size=24, color=self.accent()).move_to([-3.20, -2.35, 0.0])
        tag_r = MathTex(r"K_t = \frac{\sigma_{\max}}{\sigma_0} = 3\;\;(\theta=\pm 90^\circ)", font_size=24, color=self.highlight()).move_to([3.20, -2.35, 0.0])

        eq_both = MathTex(
            r"\sigma_{xx} = -\frac{M(x)\,y}{I}, \qquad \sigma_{\theta\theta}(a, \theta) = \sigma_0(1 - 2\cos 2\theta)",
            font_size=31, color=self.ink(),
        ).to_edge(DOWN, buff=0.24)

        text_hud = [headline, lbl_l, lbl_r, tag_l, tag_r, eq_both]
        self.add_fixed_in_frame_mobjects(*text_hud)
        for m in text_hud:
            m.set_opacity(0.0)

        # Beat 0: Headline + both level side-by-side 1:1:1 cubes, beam, Kirsch plate & labels
        self.play_for_beat(
            0,
            headline.animate.set_opacity(1.0),
            FadeIn(cub_l), FadeIn(cub_r),
            FadeIn(eb_flat), FadeIn(kirsch_grp),
            lbl_l.animate.set_opacity(1.0), lbl_r.animate.set_opacity(1.0),
            total_beats=12, frac=1.00,
        )

        # Beat 1 & 2: Bend the 3D cantilever beam under tip load P + show EI w'''' = q & sigma = -My/I!
        self.play_for_beat(1, Transform(eb_flat, eb_bent), FadeIn(eb_load), Indicate(lbl_l, color=self.accent()), total_beats=12, frac=1.00)
        self.play_for_beat(2, tag_l.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        self.play_for_beat(3, eq_both.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 4: Gentle rotation of left beam showing coral tension top & deep blue compression bottom
        grp_l = VGroup(cub_l, eb_flat, eb_load)
        self.play_for_beat(4, Rotate(grp_l, angle=0.42, axis=OUT, about_point=c_left), total_beats=12, frac=1.00)

        # Beat 5 & 6: Spotlight right Kirsch plate + add pulling arrows & turn to show hole rim!
        self.play_for_beat(5, FadeIn(kirsch_pulls), Indicate(lbl_r, color=self.accent_alt()), total_beats=12, frac=1.00)
        grp_r = VGroup(cub_r, kirsch_grp, kirsch_pulls)
        self.play_for_beat(6, Rotate(grp_r, angle=0.28, axis=OUT, about_point=c_right), total_beats=12, frac=1.00)

        # Beat 7 & 8: Highlight Kirsch rim formula & reveal Kt = 3 hotspot tag
        self.play_for_beat(7, Indicate(eq_both, color=self.accent_alt()), total_beats=12, frac=1.00)
        self.play_for_beat(8, tag_r.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 9 & 10: Synchronized smooth rotation of both 3D cubes showcasing beam + glowing 3 sigma_0 crowns!
        self.play_for_beat(
            9,
            Rotate(grp_r, angle=0.42, axis=OUT, about_point=c_right),
            Indicate(tag_r, color=self.highlight()),
            total_beats=12, frac=1.00,
        )
        self.play_for_beat(
            10,
            Rotate(grp_l, angle=-0.32, axis=OUT, about_point=c_left),
            Rotate(grp_r, angle=0.35, axis=OUT, about_point=c_right),
            total_beats=12, frac=1.00,
        )

        # Beat 11: Smooth fade out into Scene 15 (3-Pillar Elasticity Roadmap & Closing)
        self.fade_out_at_end(
            FadeOut(grp_l), FadeOut(grp_r),
            *[m.animate.set_opacity(0.0) for m in text_hud],
        )


# ---------------------------------------------------------------------------
# Scene 15: 3-Pillar Elasticity Roadmap & URL-Free Closing Card (11 beats)
# ---------------------------------------------------------------------------

class ElasticityRoadmapRecapScene(SciVidScene):
    scene_id = "s15_elasticity_roadmap_recap"
    default_duration_s = 74.0

    def construct(self):
        from manim import (
            Arrow, FadeIn, FadeOut, Indicate, ManimColor, MathTex,
            RoundedRectangle, UP, VGroup, Write,
        )

        headline = self.make_text("Kinematics, balance, and laws close every problem")
        headline.to_edge(UP, buff=0.34)

        # 3-Pillar Elasticity Roadmap Cards (Kinematics -> Stress & Balance -> Laws & Solutions)
        pillar_specs = [
            ("1. Kinematics & Strain", r"\begin{gathered}\mathbf{u}(\mathbf{X}),\;\boldsymbol{\varepsilon},\;\boldsymbol{\omega}\\[2pt]\eta = 0\end{gathered}", self.accent(), -4.35),
            ("2. Stress & Balance", r"\begin{gathered}\mathbf{t}=\boldsymbol{\sigma}\mathbf{n},\;\boldsymbol{\sigma}=\boldsymbol{\sigma}^T\\[2pt]\nabla\cdot\boldsymbol{\sigma}+\mathbf{b}=\mathbf{0}\end{gathered}", self.highlight(), 0.0),
            ("3. Laws & Solutions", r"\begin{gathered}\text{Hooke},\;W=W_{\mathrm{vol}}+W_{\mathrm{dist}}\\[2pt]\nabla^4\phi=0,\;K_t=3\end{gathered}", ManimColor("#4ADE80"), 4.35),
        ]
        cards = VGroup()
        borders = []
        arrows = VGroup()
        xs_c = [-4.35, 0.0, 4.35]
        for idx, (title_s, math_s, col, sx) in enumerate(pillar_specs):
            box = RoundedRectangle(
                corner_radius=0.14, width=3.80, height=2.05,
                fill_color=ManimColor("#161E2E"), fill_opacity=0.95,
                stroke_color=ManimColor("#3A4760"), stroke_width=2.2,
            ).move_to([sx, 1.15, 0.0])
            t_m = self.make_text(title_s, color=col).scale(0.68).move_to([sx, 1.65, 0.0])
            m_m = MathTex(math_s, font_size=22, color=self.ink()).move_to([sx, 0.78, 0.0])
            borders.append((box, col))
            cards.add(VGroup(box, t_m, m_m))
            if idx < 2:
                arr = Arrow(
                    [xs_c[idx] + 1.94, 1.15, 0.0], [xs_c[idx + 1] - 1.94, 1.15, 0.0],
                    buff=0.02, color=self.ink(), stroke_width=2.8, max_tip_length_to_length_ratio=0.45,
                )
                arrows.add(arr)

        # Closing safety design equation connecting right back to Scene 01
        loop_eq = MathTex(
            r"\sigma_{\mathrm{vM}}(\mathbf{x}) \le \frac{\sigma_Y}{\mathrm{FS}}, \qquad |w_{\max}| \le w_{\mathrm{allow}}",
            font_size=32, color=self.accent_alt(),
        ).move_to([0.0, -0.55, 0.0])

        # URL-free closing banner & footer pointing to description links below
        cta_box = RoundedRectangle(
            corner_radius=0.14, width=11.4, height=0.98,
            fill_color=ManimColor("#141E30"), fill_opacity=0.95,
            stroke_color=self.highlight(), stroke_width=2.6,
        ).move_to([0.0, -1.72, 0.0])
        cta_txt = self.make_text("Hands-on Basic Elasticity Studio (18 Slides, 15 Labs)", color=self.highlight()).scale(0.84).move_to(cta_box.get_center())
        footer = self.make_text("Hands-on studio and open-source code linked below", color=self.accent()).scale(0.84).move_to([0.0, -2.86, 0.0])

        # Beat 0: Headline + all 3 pillar cards & connecting arrows
        self.play_for_beat(0, FadeIn(headline), FadeIn(cards), FadeIn(arrows), total_beats=11, frac=1.00)

        # Beat 1: Highlight Pillar 1 (Kinematics & Strain)
        self.play_for_beat(1, borders[0][0].animate.set_stroke(borders[0][1], width=4.0), total_beats=11, frac=1.00)

        # Beat 2 & 3: Highlight Pillar 2 (Stress, Symmetry, Mohr, Equilibrium)
        self.play_for_beat(
            2,
            borders[0][0].animate.set_stroke(ManimColor("#3A4760"), width=2.2),
            borders[1][0].animate.set_stroke(borders[1][1], width=4.0),
            total_beats=11, frac=1.00,
        )
        self.play_for_beat(3, Indicate(cards[1][2], color=self.highlight()), total_beats=11, frac=1.00)

        # Beat 4, 5 & 6: Highlight Pillar 3 (Hooke, Strain Energy, Plane Models, Airy, Beams & Kirsch)
        self.play_for_beat(
            4,
            borders[1][0].animate.set_stroke(ManimColor("#3A4760"), width=2.2),
            borders[2][0].animate.set_stroke(borders[2][1], width=4.0),
            total_beats=11, frac=1.00,
        )
        self.play_for_beat(5, Indicate(cards[2][2], color=ManimColor("#4ADE80")), total_beats=11, frac=1.00)
        self.play_for_beat(6, borders[2][0].animate.set_stroke(ManimColor("#3A4760"), width=2.2), total_beats=11, frac=1.00)

        # Beat 7: Bring back Scene 01 design safety criteria closing the full loop!
        self.play_for_beat(7, Write(loop_eq), total_beats=11, frac=1.00)

        # Beat 8 & 9: Reveal gold URL-free Studio banner & footer pointing to links below
        self.play_for_beat(8, FadeIn(cta_box), FadeIn(cta_txt), total_beats=11, frac=1.00)
        self.play_for_beat(9, FadeIn(footer), total_beats=11, frac=1.00)

        # Beat 10: Warm sign-off hold then smooth fade out
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(cards), FadeOut(arrows),
            FadeOut(loop_eq), FadeOut(cta_box), FadeOut(cta_txt), FadeOut(footer),
        )
