"""Part II Manim scenes (s06 through s10): Differential Index, Index 1/2/3 Noise Growth, Consistent ICs, 3D Hidden Constraints, Constraint Drift."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from dae_solvers import (
    SphericalPendulumSolver,
    _frame_axes,
    _make_cube_wireframe,
    _make_plot_axes,
    _make_sphere_wireframe,
    _math_legend_entry,
    _vec_arrow3d,
    index_noise_amplification,
    integrate_planar_pendulum_baumgarte,
    project_consistent_ic,
)


# ---------------------------------------------------------------------------
# Scene 06: Counting the Differential Index via Time Differentiations (12 beats)
# ---------------------------------------------------------------------------

class DifferentialIndexScene(SciVidScene):
    scene_id = "s06_differential_index"
    default_duration_s = 86.0

    def construct(self):
        from manim import (
            Arrow, Create, DOWN, FadeIn, FadeOut, Indicate, LEFT, ManimColor,
            MathTex, RIGHT, RoundedRectangle, UP, VGroup, Write,
        )

        headline = self.make_text("Differential index counts derivatives needed to reach ODEs")
        headline.to_edge(UP, buff=0.34)

        # Bottom formal definition (bold state vector \mathbf{y} avoids collision with Cartesian y)
        eq_def = MathTex(
            r"\nu = \min\Bigl\{k \in \mathbb{N}_0 \;\Big|\; \{F, \dot{F}, \dots, F^{(k)}\} = 0 \;\Rightarrow\; \dot{\mathbf{y}} = \Phi(t, \mathbf{y})\Bigr\}",
            font_size=30, color=self.ink()).to_edge(DOWN, buff=0.28)

        # Left reference index cards (nu = 0, 1, 2, 3) aligned cleanly with right ladder rows
        ref_specs = [
            (r"\nu = 0", "Standard ODE", self.accent()),
            (r"\nu = 1", "RC Circuit", ManimColor("#4ADE80")),
            (r"\nu = 2", "Incomp. Flow", self.highlight()),
            (r"\nu = 3", "Pendulum", self.accent_alt()),
        ]
        ref_cards = VGroup()
        row_ys = [2.04, 0.72, -0.60, -1.92]
        for (nu_tex, name_txt, col), ry in zip(ref_specs, row_ys):
            box = RoundedRectangle(
                corner_radius=0.12, width=3.55, height=0.72,
                fill_color=ManimColor("#161E2E"), fill_opacity=0.95,
                stroke_color=col, stroke_width=2.0).move_to([-4.55, ry, 0.0])
            nu_m = MathTex(nu_tex, font_size=30, color=col).move_to([-5.65, ry, 0.0])
            nm_m = self.make_text(name_txt, color=self.ink()).scale(0.60).next_to(nu_m, RIGHT, buff=0.24)
            ref_cards.add(VGroup(box, nu_m, nm_m))

        # Right differentiation ladder for rigid pendulum (k = 0 -> 1 -> 2 -> 3) with generous inter-box buff
        ladder_specs = [
            (r"k = 0:", r"x^2 + y^2 - L^2 = 0", r"\text{position only}", self.accent()),
            (r"k = 1:", r"x u + y v = 0", r"\text{velocity appears}", self.highlight()),
            (r"k = 2:", r"u^2 + v^2 - g_0 y - \tfrac{2\lambda}{m}L^2 = 0", r"\text{solves } \lambda", ManimColor("#4ADE80")),
            (r"k = 3:", r"\dot{\lambda} = -\tfrac{3 m g_0}{2 L^2}\, v", r"\text{explicit ODE}", self.accent_alt()),
        ]
        lad_cards = VGroup()
        lad_arrows = VGroup()
        for idx, ((k_tex, eq_tex, note_tex, col), ly) in enumerate(zip(ladder_specs, row_ys)):
            box = RoundedRectangle(
                corner_radius=0.12, width=8.25, height=0.72,
                fill_color=ManimColor("#161E2E"), fill_opacity=0.95,
                stroke_color=col, stroke_width=2.2).move_to([2.05, ly, 0.0])
            k_m = MathTex(k_tex, font_size=28, color=col).move_to([-1.40, ly, 0.0])
            eq_m = MathTex(eq_tex, font_size=27, color=self.ink()).move_to([1.65, ly, 0.0])
            nt_m = MathTex(note_tex, font_size=23, color=col).move_to([5.05, ly, 0.0])
            lad_cards.add(VGroup(box, k_m, eq_m, nt_m))
            if idx < 3:
                arr = Arrow(
                    [2.05, ly - 0.44, 0.0], [2.05, row_ys[idx + 1] + 0.44, 0.0],
                    buff=0.0, color=self.highlight(), stroke_width=3.2, max_tip_length_to_length_ratio=0.35)
                dt_lbl = MathTex(r"\tfrac{d}{dt}", font_size=22, color=self.highlight()).next_to(arr, RIGHT, buff=0.12)
                lad_arrows.add(VGroup(arr, dt_lbl))

        # Beat 0 & 1: Headline + formal differential index definition
        self.play_for_beat(0, FadeIn(headline), total_beats=12, frac=1.00)
        self.play_for_beat(1, Write(eq_def), total_beats=12, frac=1.00)

        # Beat 2 & 3: Standard ODE (nu = 0), RC Circuit (nu = 1), Incomp. Flow (nu = 2)
        self.play_for_beat(2, FadeIn(ref_cards[0]), total_beats=12, frac=1.00)
        self.play_for_beat(3, FadeIn(ref_cards[1]), FadeIn(ref_cards[2]), total_beats=12, frac=1.00)

        # Beat 4 & 5: Start rigid pendulum ladder at k = 0 + reveal nu = 3 Pendulum card
        self.play_for_beat(4, FadeIn(lad_cards[0]), FadeIn(ref_cards[3]), total_beats=12, frac=1.00)
        self.play_for_beat(5, Indicate(lad_cards[0][2], color=self.accent(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 6: First d/dt -> k = 1 velocity constraint x u + y v = 0
        self.play_for_beat(6, FadeIn(lad_arrows[0]), FadeIn(lad_cards[1]), total_beats=12, frac=1.00)

        # Beat 7: Second d/dt -> k = 2 acceleration constraint exposing lambda algebraically
        self.play_for_beat(7, FadeIn(lad_arrows[1]), FadeIn(lad_cards[2]), total_beats=12, frac=1.00)

        # Beat 8: Complete 4th row (k = 3 explicit ODE) before 72% hero mark, then highlight k = 2 solving lambda
        self.play_for_beat(8, FadeIn(lad_arrows[2]), FadeIn(lad_cards[3]), total_beats=12, frac=0.25)
        self.play_for_beat(8, Indicate(lad_cards[2][2], color=ManimColor("#4ADE80"), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 9: Emphasize needing lambda dot (highlight k = 2 note and final d/dt arrow)
        self.play_for_beat(
            9,
            Indicate(lad_cards[2][3], color=ManimColor("#4ADE80"), scale_factor=1.0),
            Indicate(lad_arrows[2], color=self.highlight(), scale_factor=1.0),
            total_beats=12, frac=1.00)

        # Beat 10: Emphasize third derivative k = 3 explicit ODE and nu = 3 Pendulum card
        self.play_for_beat(
            10,
            Indicate(lad_cards[3], color=self.accent_alt(), scale_factor=1.0),
            Indicate(ref_cards[3], color=self.accent_alt(), scale_factor=1.0),
            total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Scene 07 (Index 1 vs 2 vs 3)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(eq_def), FadeOut(ref_cards),
            FadeOut(lad_cards), FadeOut(lad_arrows))


# ---------------------------------------------------------------------------
# Scene 07: Index-1 vs. Index-2 vs. Index-3 Noise Growth Comparison (11 beats)
# ---------------------------------------------------------------------------

class IndexCompareScene(SciVidScene):
    scene_id = "s07_index_1_vs_2_vs_3"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Axes, Create, DashedVMobject, DOWN, FadeIn, FadeOut, Indicate,
            LEFT, ManimColor, MathTex, RIGHT, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Higher index differentiates noise and blows up errors")
        headline.to_edge(UP, buff=0.34)

        data = index_noise_amplification(amp=0.025, omega=10.0, t_end=3.0, n_pts=220)
        ts = data["t"]

        # Left column: 3 stacked framed mini-panels for Index 1, Index 2, Index 3 (extra vertical spacing + ticks only on bottom shared axis)
        panel_specs = [
            (r"\nu = 1:\; z_1 = q + \delta\;(1\times)", data["base1"], data["z1"], 1.5, ManimColor("#4ADE80"), 1.80),
            (r"\nu = 2:\; z_2 = \dot{q} + \dot{\delta}\;(\omega\times)", data["base2"], data["z2"], 2.3, self.highlight(), 0.05),
            (r"\nu = 3:\; z_3 = \ddot{q} + \ddot{\delta}\;(\omega^2\times)", data["base3"], data["z3"], 5.2, self.accent_alt(), -1.70),
        ]
        panels_grp = VGroup()
        curves_grp = VGroup()
        for p_idx, (title_tex, base_arr, pert_arr, ylim, col, cy) in enumerate(panel_specs):
            ax, _, fr = _make_plot_axes(
                self, center=(-2.95, cy, 0.0), x_len=6.1, y_len=1.04,
                x_range=(0.0, 3.0, 1.0), y_range=(-ylim, ylim, ylim),
                include_ticks=(p_idx == 2))
            lbl = MathTex(title_tex, font_size=24, color=col).next_to(fr, UP, buff=0.09)
            c_base = DashedVMobject(
                VMobject(color=ManimColor("#8FA4C2"), stroke_width=1.8).set_points_as_corners(
                    [ax.c2p(float(t), float(b)) for t, b in zip(ts, base_arr)]),
                num_dashes=26)
            c_pert = VMobject(color=col, stroke_width=3.2).set_points_as_corners(
                [ax.c2p(float(t), float(np.clip(p, -ylim * 0.96, ylim * 0.96))) for t, p in zip(ts, pert_arr)])
            panels_grp.add(VGroup(fr, lbl, c_base))
            curves_grp.add(c_pert)

        # Right: Framed log10(gain) vs frequency omega plot
        ax_r = Axes(
            x_range=[0.0, 24.0, 6.0], y_range=[-0.15, 2.95, 1.0],
            x_length=5.0, y_length=3.35,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([3.55, 0.45, 0.0])
        fr_r = _frame_axes(self, ax_r, (0.0, 24.0), (-0.15, 2.95), 2.0)
        xr_lab = MathTex(r"\omega\;\text{[rad/s]}", font_size=28, color=self.ink()).next_to(fr_r, DOWN, buff=0.12)
        yr_lab = MathTex(r"\log_{10}(\text{gain})", font_size=28, color=self.ink()).next_to(fr_r, UP, buff=0.10)

        ws = data["omega_grid"]
        g1_c = VMobject(color=ManimColor("#4ADE80"), stroke_width=3.8).set_points_as_corners(
            [ax_r.c2p(float(w), float(np.log10(g))) for w, g in zip(ws, data["gain1"])])
        g2_c = VMobject(color=self.highlight(), stroke_width=3.8).set_points_as_corners(
            [ax_r.c2p(float(w), float(np.log10(g))) for w, g in zip(ws, data["gain2"])])
        g3_c = VMobject(color=self.accent_alt(), stroke_width=3.8).set_points_as_corners(
            [ax_r.c2p(float(w), float(np.log10(g))) for w, g in zip(ws, data["gain3"])])

        g1_t = MathTex(r"1\times", font_size=24, color=ManimColor("#4ADE80")).move_to(ax_r.c2p(19.5, 0.25))
        g2_t = MathTex(r"\omega\times", font_size=24, color=self.highlight()).move_to(ax_r.c2p(19.5, 1.50))
        g3_t = MathTex(r"\omega^2\times", font_size=24, color=self.accent_alt()).move_to(ax_r.c2p(16.0, 2.68))

        # Bottom nilpotent equation -> ripple scaling swap
        eq_nil = MathTex(
            r"N\dot{y} + y = q(t), \quad N^\nu = 0 \;\implies\; y(t) = \sum_{k=0}^{\nu-1} (-N)^k q^{(k)}(t)",
            font_size=29, color=self.ink()).to_edge(DOWN, buff=0.28)
        eq_rip = MathTex(
            r"\delta(t) = A\sin(\omega t) \;\implies\; \text{error scales as } A\,\omega^{\nu - 1}",
            font_size=32, color=self.accent_alt()).to_edge(DOWN, buff=0.28)

        # Beat 0: Headline + three index panel frames
        self.play_for_beat(0, FadeIn(headline), FadeIn(panels_grp), total_beats=11, frac=1.00)

        # Beat 1 & 2: Nilpotent Jordan block equation at bottom
        self.play_for_beat(1, Write(eq_nil), total_beats=11, frac=1.00)
        self.play_for_beat(2, Indicate(eq_nil, color=self.highlight(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 3: Swap bottom equation cleanly to ripple amplification law
        self.play_for_beat(3, FadeOut(eq_nil), total_beats=11, frac=0.35)
        self.play_for_beat(3, Write(eq_rip), total_beats=11, frac=1.00)

        # Beat 4: Index-1 perturbed waveform (1x, tiny ripple)
        self.play_for_beat(4, Create(curves_grp[0]), total_beats=11, frac=1.00)

        # Beat 5 & 6: Index-2 perturbed waveform (omega x, 10x louder!)
        self.play_for_beat(5, Create(curves_grp[1]), total_beats=11, frac=1.00)
        self.play_for_beat(6, Indicate(curves_grp[1], color=self.highlight(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 7: Index-3 perturbed waveform (omega^2 x, huge distortion!)
        self.play_for_beat(7, Create(curves_grp[2]), total_beats=11, frac=1.00)

        # Beat 8: Right log-scale gain chart comparing 1x, omega, omega^2
        self.play_for_beat(
            8, FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab),
            Create(g1_c), FadeIn(g1_t), Create(g2_c), FadeIn(g2_t), Create(g3_c), FadeIn(g3_t),
            total_beats=11, frac=1.00)

        # Beat 9: Emphasize steep omega^2 blow-up
        self.play_for_beat(
            9, Indicate(g3_c, color=self.accent_alt(), scale_factor=1.0),
            Indicate(eq_rip, color=self.accent_alt(), scale_factor=1.0),
            total_beats=11, frac=1.00)

        # Beat 10: Fade out cleanly into Scene 08 (Consistent Initial Values)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(panels_grp), FadeOut(curves_grp),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab),
            FadeOut(g1_c), FadeOut(g1_t), FadeOut(g2_c), FadeOut(g2_t), FadeOut(g3_c), FadeOut(g3_t),
            FadeOut(eq_rip))


# ---------------------------------------------------------------------------
# Scene 08: Consistent Initial Values & Tangent Bundle Projection (11 beats)
# ---------------------------------------------------------------------------

class ConsistentInitialValuesScene(SciVidScene):
    scene_id = "s08_consistent_initial_values"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Arrow, Circle, Create, DashedLine, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, Line, ManimColor, MathTex, RIGHT, RoundedRectangle,
            UP, VGroup, Write,
        )

        headline = self.make_text("Valid starts lie on surface and tangent plane")
        headline.to_edge(UP, buff=0.34)

        # Real projection computed from dae_solvers
        proj = project_consistent_ic(x0=0.92, y0=-0.96, u0=1.45, v0=-0.38, L=1.0, m=1.0, g0=9.81)
        q0, v0 = proj["q0"], proj["v0"]
        qs, vs = proj["q_star"], proj["v_star"]

        # Left geometric diagram centered at (-2.95, 0.25)
        ctr = np.array([-2.95, 0.25, 0.0])
        R = 1.65

        def to_pt(vec2):
            return ctr + np.array([float(vec2[0]) * R, float(vec2[1]) * R, 0.0])

        ax_h = Line(ctr + [-R - 0.65, 0.0, 0.0], ctr + [R + 0.75, 0.0, 0.0], color=ManimColor("#4A5C78"), stroke_width=1.3)
        ax_v = Line(ctr + [0.0, -R - 0.65, 0.0], ctr + [0.0, R + 0.45, 0.0], color=ManimColor("#4A5C78"), stroke_width=1.3)
        circ = Circle(radius=R, color=self.accent(), stroke_width=3.6).move_to(ctr)
        circ_lbl = MathTex(r"g = 0", font_size=28, color=self.accent()).move_to(ctr + [-1.45, 1.48, 0.0])

        p_raw = to_pt(q0)
        p_star = to_pt(qs)

        # Tangent line at projected point q*
        t_dir = np.array([-qs[1], qs[0], 0.0])
        tan_line = DashedLine(p_star - t_dir * 1.45, p_star + t_dir * 1.45, color=ManimColor("#4ADE80"), stroke_width=2.4)

        v_scale = 0.65
        dot_raw = Dot(p_raw, radius=0.105, color=self.accent_alt())
        lbl_raw = MathTex(r"\mathbf{q}_0", font_size=30, color=self.accent_alt()).next_to(dot_raw, DOWN, buff=0.12)
        arr_v0 = Arrow(p_raw, p_raw + np.array([v0[0], v0[1], 0.0]) * v_scale, buff=0.0, color=self.accent_alt(), stroke_width=4.0)
        lbl_v0 = MathTex(r"\mathbf{v}_0", font_size=28, color=self.accent_alt()).next_to(arr_v0.get_end(), RIGHT, buff=0.08)

        proj_arr = Arrow(p_raw, p_star, buff=0.10, color=self.highlight(), stroke_width=3.8)
        dot_star = Dot(p_star, radius=0.105, color=ManimColor("#4ADE80"))
        lbl_star = MathTex(r"\mathbf{q}^*", font_size=30, color=ManimColor("#4ADE80")).next_to(dot_star, LEFT, buff=0.14)
        arr_vs = Arrow(p_star, p_star + np.array([vs[0], vs[1], 0.0]) * v_scale, buff=0.0, color=ManimColor("#4ADE80"), stroke_width=4.4)
        n_out = np.array([float(qs[0]), float(qs[1]), 0.0])
        n_out = n_out / max(1e-9, float(np.linalg.norm(n_out)))
        t_hat = np.array([-n_out[1], n_out[0], 0.0])
        lbl_vs = MathTex(r"\mathbf{v}^*", font_size=28, color=ManimColor("#4ADE80")).move_to(
            arr_vs.get_end() + 0.42 * n_out + 0.08 * t_hat)

        # Right panel: Residual cards & explicit projection formulas
        raw_card = RoundedRectangle(
            corner_radius=0.12, width=5.45, height=1.25,
            fill_color=ManimColor("#161E2E"), fill_opacity=0.95,
            stroke_color=self.accent_alt(), stroke_width=2.0).move_to([3.35, 1.75, 0.0])
        raw_txt = MathTex(
            rf"|g(\mathbf{{q}}_0)| = {proj['raw_g']:.2f}, \quad |\dot{{g}}_0| = {proj['raw_gd']:.2f}",
            font_size=27, color=self.accent_alt()).move_to(raw_card.get_center())

        eq_qproj = MathTex(r"\mathbf{q}^* = \frac{L}{\|\mathbf{q}_0\|}\,\mathbf{q}_0", font_size=34, color=self.highlight()).move_to([3.35, 0.45, 0.0])
        eq_vproj = MathTex(r"\mathbf{v}^* = \mathbf{v}_0 - \frac{\mathbf{v}_0 \cdot \mathbf{n}}{\|\mathbf{n}\|^2}\,\mathbf{n}", font_size=32, color=ManimColor("#4ADE80")).move_to([3.35, -0.70, 0.0])

        ok_card = RoundedRectangle(
            corner_radius=0.12, width=5.45, height=1.05,
            fill_color=ManimColor("#161E2E"), fill_opacity=0.95,
            stroke_color=ManimColor("#4ADE80"), stroke_width=2.0).move_to([3.35, -1.85, 0.0])
        ok_txt = MathTex(
            rf"|g^*| = 0, \quad |\dot{{g}}^*| = 0, \quad \lambda^* = {proj['lam_star']:.2f}",
            font_size=26, color=ManimColor("#4ADE80")).move_to(ok_card.get_center())

        eq_bot = MathTex(
            r"g(x_0, y_0) = 0, \qquad \nabla g(x_0, y_0) \cdot (u_0, v_0)^T = 0",
            font_size=33, color=self.ink()).to_edge(DOWN, buff=0.28)

        # Beat 0 & 1: Headline + circle manifold + bottom consistency laws
        self.play_for_beat(0, FadeIn(headline), FadeIn(ax_h), FadeIn(ax_v), Create(circ), FadeIn(circ_lbl), total_beats=11, frac=1.00)
        self.play_for_beat(1, Write(eq_bot), total_beats=11, frac=1.00)

        # Beat 2 & 3: Off-manifold initial guess q0 & nonzero violation card
        self.play_for_beat(2, FadeIn(dot_raw), FadeIn(lbl_raw), total_beats=11, frac=1.00)
        self.play_for_beat(3, FadeIn(raw_card), FadeIn(raw_txt), total_beats=11, frac=1.00)

        # Beat 4 & 5: Inconsistent outward-leaking velocity arrow v0 violating g_dot = 0
        self.play_for_beat(4, Create(arr_v0), FadeIn(lbl_v0), total_beats=11, frac=1.00)
        self.play_for_beat(5, Indicate(arr_v0, color=self.accent_alt(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 6: Tangent bundle line T M at nearest circle point
        self.play_for_beat(6, Create(tan_line), total_beats=11, frac=1.00)

        # Beat 7: Radial projection q0 -> q* onto circle
        self.play_for_beat(7, Create(proj_arr), FadeIn(dot_star), FadeIn(lbl_star), Write(eq_qproj), total_beats=11, frac=1.00)

        # Beat 8: Orthogonal tangent velocity projection v0 -> v*
        self.play_for_beat(8, Create(arr_vs), FadeIn(lbl_vs), Write(eq_vproj), total_beats=11, frac=1.00)

        # Beat 9: Consistent card showing |g*| = 0, |g_dot*| = 0, unique lambda*
        self.play_for_beat(9, FadeIn(ok_card), FadeIn(ok_txt), total_beats=11, frac=1.00)

        # Beat 10: Fade out cleanly into 3D Hidden Constraints (s09)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(ax_h), FadeOut(ax_v), FadeOut(circ), FadeOut(circ_lbl),
            FadeOut(dot_raw), FadeOut(lbl_raw), FadeOut(arr_v0), FadeOut(lbl_v0),
            FadeOut(tan_line), FadeOut(proj_arr), FadeOut(dot_star), FadeOut(lbl_star),
            FadeOut(arr_vs), FadeOut(lbl_vs), FadeOut(raw_card), FadeOut(raw_txt),
            FadeOut(eq_qproj), FadeOut(eq_vproj), FadeOut(ok_card), FadeOut(ok_txt), FadeOut(eq_bot))


# ---------------------------------------------------------------------------
# Scene 09: 3D Nested Hidden Constraints (Manifold, Tangent Plane & Normal Force) (12 beats)
# ---------------------------------------------------------------------------

class HiddenConstraints3DScene(SciVid3DScene):
    scene_id = "s09_hidden_constraints_3d"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            Create, DEGREES, Dot3D, DOWN, FadeIn, FadeOut, Indicate, Line,
            ManimColor, MathTex, OUT, Polygon, RIGHT, Rotate, UP, VGroup, VMobject,
        )

        self.set_camera_orientation(phi=60 * DEGREES, theta=-48 * DEGREES)

        headline = self.make_text("Position, tangent velocity, and normal force lock together")
        headline.to_edge(UP, buff=0.34)

        cx, cy, cz = -1.75, 0.0, 0.0
        side = 3.05
        cube_center = np.array([cx, cy, cz])
        R = 0.92
        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.25)
        sphere = _make_sphere_wireframe(center=(cx, cy, cz), radius=R, color="#4A98B8", stroke_width=1.2, stroke_opacity=0.45)

        def to_world(q_vec):
            return cube_center + np.asarray(q_vec, dtype=float) * R

        # Exact spherical pendulum snapshot for 3D geometry
        solver = SphericalPendulumSolver(length=1.0, mass=1.0, gravity=9.81)
        sol = solver.integrate_exact(theta0=1.05, phi0=-0.55, dtheta0=0.0, dphi0=2.10, t_end=3.8, dt=0.02)
        idx0 = 18
        q_pos = sol["q"][idx0]
        v_vel = sol["v"][idx0]
        p_bob = to_world(q_pos)

        orbit = VMobject(color=ManimColor("#4ADE80"), stroke_width=3.2, stroke_opacity=0.72)
        orbit.set_points_as_corners([to_world(qv) for qv in sol["q"]])

        # Orthonormal basis for 3D translucent tangent plane G(q) v = 0 at p_bob
        n_hat = q_pos / max(1e-9, float(np.linalg.norm(q_pos)))
        t1 = v_vel / max(1e-9, float(np.linalg.norm(v_vel)))
        t2 = np.cross(n_hat, t1)
        t2 = t2 / max(1e-9, float(np.linalg.norm(t2)))
        hp = 0.62
        plane_pts = [
            p_bob + hp * t1 + hp * t2,
            p_bob - hp * t1 + hp * t2,
            p_bob - hp * t1 - hp * t2,
            p_bob + hp * t1 - hp * t2,
        ]
        tan_plane = Polygon(
            *plane_pts,
            fill_color=self.accent(), fill_opacity=0.26,
            stroke_color=self.accent(), stroke_width=2.2)
        tan_plane.set_shade_in_3d(False)

        piv_dot = Dot3D(point=cube_center, radius=0.055, color=self.ink())
        rod = Line(cube_center, p_bob, color=self.ink(), stroke_width=2.8)
        bob_dot = Dot3D(point=p_bob, radius=0.095, color=self.highlight())

        # Pure-vector 3D arrows (fast vector lines only)
        vel_arr = _vec_arrow3d(p_bob, p_bob + t1 * 0.72, color=self.accent(), stroke_width=4.6)
        fc_arr = _vec_arrow3d(p_bob, p_bob - n_hat * 0.74, color=self.accent_alt(), stroke_width=4.8)
        grav_arr = _vec_arrow3d(p_bob, p_bob + np.array([0.0, 0.0, -0.58]), color=self.highlight(), stroke_width=4.2)

        # Right fixed-in-frame HUD (strictly split stroke_hud vs text_hud!)
        m0_eq = MathTex(r"\mathcal{M}_0:\; g(\mathbf{q}) = \|\mathbf{q}\|^2 - L^2 = 0", font_size=28, color=self.accent()).move_to([3.55, 1.95, 0.0])
        m1_eq = MathTex(r"\mathcal{M}_1:\; \dot{g} = G(\mathbf{q})\mathbf{v} = 0", font_size=28, color=ManimColor("#4ADE80")).move_to([3.55, 1.05, 0.0])
        m2_eq = MathTex(r"\mathcal{M}_2:\; \ddot{g} = 0 \;\Rightarrow\; \lambda(\mathbf{q}, \mathbf{v})", font_size=28, color=self.accent_alt()).move_to([3.55, 0.15, 0.0])

        sw_v = Line([1.35, -0.80, 0.0], [1.85, -0.80, 0.0], color=self.accent(), stroke_width=4.6)
        tx_v = MathTex(r"\mathbf{v}\;\text{(tangent plane)}", font_size=26, color=self.accent()).next_to(sw_v, RIGHT, buff=0.18)

        sw_f = Line([1.35, -1.45, 0.0], [1.85, -1.45, 0.0], color=self.accent_alt(), stroke_width=4.6)
        tx_f = MathTex(r"-2\lambda\mathbf{q}\;\text{(normal)}", font_size=26, color=self.accent_alt()).next_to(sw_f, RIGHT, buff=0.18)

        eq_nest = MathTex(
            r"\mathcal{M}_0 = \{g = 0\} \;\supset\; \mathcal{M}_1 = \{g = \dot{g} = 0\} \;\supset\; \mathcal{M}_2 = \{g = \dot{g} = \ddot{g} = 0\}",
            font_size=28, color=self.ink()).to_edge(DOWN, buff=0.30)

        stroke_hud = [sw_v, sw_f]
        text_hud = [headline, m0_eq, m1_eq, m2_eq, tx_v, tx_f, eq_nest]
        self.add_fixed_in_frame_mobjects(*stroke_hud, *text_hud)
        for m in stroke_hud:
            m.set_fill(opacity=0.0)
            m.set_stroke(opacity=0.0)
        for m in text_hud:
            m.set_opacity(0.0)

        world_grp = VGroup(cube, sphere, piv_dot)

        # Beat 0: Headline + 1:1:1 wireframe cube
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(cube), FadeIn(piv_dot), total_beats=12, frac=1.00)

        # Beat 1: Primary position sphere M_0
        self.play_for_beat(1, FadeIn(sphere), Create(orbit), m0_eq.animate.set_opacity(1.0), total_beats=12, frac=1.00)
        world_grp.add(orbit)

        # Beat 2 & 3: Attach gold bob + translucent tangent plane M_1
        self.play_for_beat(2, FadeIn(rod), FadeIn(bob_dot), FadeIn(tan_plane), total_beats=12, frac=1.00)
        world_grp.add(rod, bob_dot, tan_plane)
        self.play_for_beat(3, m1_eq.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 4: Pure-vector tangent velocity arrow lying flat inside the tangent plane
        self.play_for_beat(
            4, FadeIn(vel_arr),
            sw_v.animate.set_stroke(opacity=1.0), tx_v.animate.set_opacity(1.0),
            total_beats=12, frac=1.00)
        world_grp.add(vel_arr)

        # Beat 5: Pure-vector normal constraint force arrow -2 lambda q pointing inward
        self.play_for_beat(
            5, FadeIn(fc_arr),
            sw_f.animate.set_stroke(opacity=1.0), tx_f.animate.set_opacity(1.0),
            total_beats=12, frac=1.00)
        world_grp.add(fc_arr)

        # Beat 6 & 7: Downward gravity arrow balancing radial force & smooth 3D rotation
        self.play_for_beat(6, FadeIn(grav_arr), total_beats=12, frac=1.00)
        world_grp.add(grav_arr)
        self.play_for_beat(7, Rotate(world_grp, angle=0.42, axis=OUT, about_point=cube_center), total_beats=12, frac=1.00)

        # Beat 8: Acceleration manifold M_2 equation
        self.play_for_beat(8, m2_eq.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 9: Reveal nested inclusion chain M_0 > M_1 > M_2 + second 3D rotation
        self.play_for_beat(
            9, eq_nest.animate.set_opacity(1.0),
            Rotate(world_grp, angle=0.45, axis=OUT, about_point=cube_center),
            total_beats=12, frac=1.00)

        # Beat 10: Highlight M_2 setting up the drift question
        self.play_for_beat(10, Indicate(m2_eq, color=self.accent_alt()), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Scene 10 (Constraint Drift)
        self.fade_out_at_end(
            FadeOut(world_grp),
            *[m.animate.set_stroke(opacity=0.0) for m in stroke_hud],
            *[m.animate.set_opacity(0.0) for m in text_hud])


# ---------------------------------------------------------------------------
# Scene 10: Constraint Drift in Naive Index-1 Pendulum (11 beats)
# ---------------------------------------------------------------------------

class ConstraintDriftScene(SciVidScene):
    scene_id = "s10_constraint_drift"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Axes, Circle, Create, DashedVMobject, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, ManimColor, MathTex, RIGHT, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("Differentiating constraints drops feedback and causes drift")
        headline.to_edge(UP, buff=0.34)

        # Real unstabilized index-1 drift simulations from dae_solvers
        sim_eu = integrate_planar_pendulum_baumgarte(alpha=0.0, beta=0.0, dr0=0.0, t_end=12.0, dt=0.025, method="euler")
        sim_hn = integrate_planar_pendulum_baumgarte(alpha=0.0, beta=0.0, dr0=0.0, t_end=12.0, dt=0.055, method="heun")
        sim_rk = integrate_planar_pendulum_baumgarte(alpha=0.0, beta=0.0, dr0=0.0, t_end=12.0, dt=0.055, method="rk4")

        # Left framed (x, y) orbit showing spiraling departure off r = L
        ax_l, _, fr_l = _make_plot_axes(
            self, center=(-3.35, 0.25, 0.0), x_len=5.1, y_len=4.15,
            x_range=(-1.65, 1.65, 0.55), y_range=(-1.65, 1.05, 0.55))
        xl_lab = MathTex(r"x", font_size=28, color=self.ink()).next_to(fr_l, DOWN, buff=0.10)
        yl_lab = MathTex(r"y", font_size=28, color=self.ink()).next_to(fr_l, LEFT, buff=0.12)

        # Exact circle r = 1 inside ax_l
        th_c = np.linspace(0.0, 2.0 * math.pi, 100)
        circ_pts = [ax_l.c2p(math.cos(t), math.sin(t)) for t in th_c]
        circ_exact = DashedVMobject(VMobject(color=self.accent(), stroke_width=2.8).set_points_as_corners(circ_pts), num_dashes=36)
        piv_dot = Dot(ax_l.c2p(0.0, 0.0), radius=0.07, color=self.ink())

        # Drifting Heun orbit clipped to plot frame
        drift_pts = [
            ax_l.c2p(float(x), float(y))
            for x, y in zip(sim_hn["x"], sim_hn["y"])
            if abs(float(x)) <= 1.60 and -1.60 <= float(y) <= 1.00
        ]
        drift_curve = VMobject(color=self.accent_alt(), stroke_width=3.2)
        drift_curve.set_points_as_corners(drift_pts)

        # Right framed semi-log plot: log10 |g(t)| for Euler, Heun, RK4
        ax_r = Axes(
            x_range=[0.0, 12.0, 3.0], y_range=[-7.2, 0.8, 2.0],
            x_length=5.55, y_length=3.75,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([3.15, 0.28, 0.0])
        fr_r = _frame_axes(self, ax_r, (0.0, 12.0), (-7.2, 0.8), 2.0)
        xr_lab = MathTex(r"t\;\text{[s]}", font_size=28, color=self.ink()).next_to(fr_r, DOWN, buff=0.10)
        yr_lab = MathTex(r"\log_{10} |g(t)|", font_size=28, color=self.ink()).next_to(fr_r, UP, buff=0.10)

        def log_curve(sol, col, sw=3.6):
            pts = [
                ax_r.c2p(float(t), float(np.clip(np.log10(max(1e-12, g)), -7.0, 0.65)))
                for t, g in zip(sol["t"][1:], sol["g_err"][1:])
            ]
            vm = VMobject(color=col, stroke_width=sw)
            vm.set_points_as_corners(pts)
            return vm

        c_eu = log_curve(sim_eu, self.accent_alt(), 3.6)
        c_hn = log_curve(sim_hn, self.highlight(), 3.6)
        c_rk = log_curve(sim_rk, self.accent(), 3.6)

        leg_r = VGroup(
            _math_legend_entry(self, r"\text{Euler}", self.accent_alt(), font_size=24),
            _math_legend_entry(self, r"\text{Heun (RK2)}", self.highlight(), font_size=24),
            _math_legend_entry(self, r"\text{RK4}", self.accent(), font_size=24),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to(ax_r.c2p(9.10, -5.65))

        # Bottom equation: 2x2 double-zero eigenvalue system -> quadratic drift formula
        eq_sys = MathTex(
            r"\frac{d}{dt}\begin{pmatrix} g \\ \dot{g} \end{pmatrix} = \begin{pmatrix} 0 & 1 \\ 0 & 0 \end{pmatrix}\begin{pmatrix} g \\ \dot{g} \end{pmatrix} + \begin{pmatrix} 0 \\ r_h(t) \end{pmatrix}",
            font_size=28, color=self.ink()).to_edge(DOWN, buff=0.22)
        eq_quad = MathTex(
            r"\ddot{g} = r_h(t) \;\implies\; g(t) = g(0) + \dot{g}(0)\, t + \mathcal{O}(h^p\, t^2)",
            font_size=31, color=self.accent_alt()).to_edge(DOWN, buff=0.28)

        # Beat 0 & 1: Headline + left circle frame + exact circle r = L
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr_l), FadeIn(xl_lab), FadeIn(yl_lab), Create(circ_exact), FadeIn(piv_dot), total_beats=11, frac=1.00)
        self.play_for_beat(1, Indicate(circ_exact, color=self.accent(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 2 & 3: Drifting Heun spiral peeling off the circle
        self.play_for_beat(2, Create(drift_curve), total_beats=11, frac=1.00)
        self.play_for_beat(3, Indicate(drift_curve, color=self.accent_alt(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 4 & 5: Error dynamics matrix with double zero root, then reveal right semi-log frame
        self.play_for_beat(4, Write(eq_sys), total_beats=11, frac=1.00)
        self.play_for_beat(5, Indicate(eq_sys, color=self.highlight(), scale_factor=1.0), total_beats=11, frac=0.50)
        self.play_for_beat(5, FadeIn(fr_r), FadeIn(xr_lab), FadeIn(yr_lab), total_beats=11, frac=1.00)

        # Beat 6: Plot Euler & Heun climbing drift curves on right chart
        self.play_for_beat(
            6, Create(c_eu), FadeIn(leg_r[0]), Create(c_hn), FadeIn(leg_r[1]),
            total_beats=11, frac=1.00)

        # Beat 7: Finish RK4 curve + swap bottom equation cleanly -> O(h^p t^2) BEFORE 72% hero mark
        self.play_for_beat(7, FadeOut(eq_sys), Create(c_rk), FadeIn(leg_r[2]), total_beats=11, frac=0.30)
        self.play_for_beat(7, Write(eq_quad), total_beats=11, frac=0.70)
        self.play_for_beat(7, Indicate(eq_quad, color=self.accent_alt(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 8: Highlight quadratic drift scaling O(h^p t^2)
        self.play_for_beat(8, Indicate(eq_quad, color=self.highlight(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 9: Highlight Euler, Heun, and RK4 climbing log-drift curves in spoken order
        self.play_for_beat(
            9, Indicate(c_eu, color=self.accent_alt(), scale_factor=1.0),
            Indicate(leg_r[0], color=self.accent_alt(), scale_factor=1.0),
            total_beats=11, frac=0.33)
        self.play_for_beat(
            9, Indicate(c_hn, color=self.highlight(), scale_factor=1.0),
            Indicate(leg_r[1], color=self.highlight(), scale_factor=1.0),
            total_beats=11, frac=0.66)
        self.play_for_beat(
            9, Indicate(c_rk, color=self.accent(), scale_factor=1.0),
            Indicate(leg_r[2], color=self.accent(), scale_factor=1.0),
            total_beats=11, frac=1.00)

        # Beat 10: Smooth fade out into Part III (Baumgarte Stabilization)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_l), FadeOut(xl_lab), FadeOut(yl_lab),
            FadeOut(circ_exact), FadeOut(piv_dot), FadeOut(drift_curve),
            FadeOut(fr_r), FadeOut(xr_lab), FadeOut(yr_lab),
            FadeOut(c_eu), FadeOut(c_hn), FadeOut(c_rk), FadeOut(leg_r), FadeOut(eq_quad))
