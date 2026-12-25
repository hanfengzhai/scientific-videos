"""Part II Manim scenes (s06 through s10): Reference Map, Gauss Quadrature, Element K^e, Assembly & BCs."""

import math
import numpy as np

from scivid.manim_runner import SciVidScene
from fem_solvers import (
    _frame_axes,
    _make_bar_axes,
    degree5_exact_integral,
    degree5_poly,
    gauss_rule,
    solve_1d_bar_bcs,
)


# ---------------------------------------------------------------------------
# Scene 06: Reference Element Map & Jacobian J = h_e / 2 (12 beats)
# ---------------------------------------------------------------------------

class ReferenceMapScene(SciVidScene):
    scene_id = "s06_reference_map"
    default_duration_s = 76.0

    def construct(self):
        from manim import (
            Axes, Brace, Create, CurvedArrow, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, Line, MathTex, RIGHT, Transform, UP, VGroup, Write)

        headline = self.make_text("One master interval handles every element")
        headline.to_edge(UP, buff=0.38)

        # Irregular physical 1D mesh on top-left
        mesh_y = 1.65
        m_pts = [-5.4, -4.1, -2.1, -0.7, 0.8]
        mesh_line = Line([m_pts[0], mesh_y, 0.0], [m_pts[-1], mesh_y, 0.0], color=self.ink(), stroke_width=3.0)
        mesh_dots = VGroup(*[Dot([x, mesh_y, 0.0], radius=0.085, color=self.ink()) for x in m_pts])
        elem_seg = Line([m_pts[1], mesh_y, 0.0], [m_pts[2], mesh_y, 0.0], color=self.highlight(), stroke_width=6.0)
        x1_lab = self.make_math("x_1", color=self.highlight()).next_to([m_pts[1], mesh_y, 0.0], UP, buff=0.18)
        x2_lab = self.make_math("x_2", color=self.highlight()).next_to([m_pts[2], mesh_y, 0.0], UP, buff=0.18)
        he_brace = Brace(elem_seg, DOWN, color=self.highlight())
        he_lab = self.make_math("h_e = x_2 - x_1", color=self.highlight()).next_to(he_brace, DOWN, buff=0.08)

        # Beat 0: Irregular 1D mesh with highlighted element [x_1, x_2]
        self.play_for_beat(0, FadeIn(headline), Create(mesh_line), FadeIn(mesh_dots), Create(elem_seg), FadeIn(x1_lab), FadeIn(x2_lab), FadeIn(he_brace), FadeIn(he_lab), frac=1.00)

        # Beat 1: Parent interval frame on bottom-left
        p_ax = Axes(
            x_range=[-1.0, 1.0, 1.0], y_range=[-0.12, 1.20, 0.5],
            x_length=4.8, y_length=2.3,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([-2.95, -1.20, 0.0])
        p_fr = _frame_axes(self, p_ax, (-1.0, 1.0), (-0.12, 1.20), 2.0)
        xi_m1 = self.make_math("-1", color=self.accent()).next_to(p_ax.c2p(-1.0, -0.12), DOWN, buff=0.12)
        xi_p1 = self.make_math("+1", color=self.accent()).next_to(p_ax.c2p(1.0, -0.12), DOWN, buff=0.12)
        xi_mid = self.make_math(r"\xi", color=self.accent()).next_to(p_ax.c2p(0.0, -0.12), DOWN, buff=0.12)
        self.play_for_beat(1, FadeIn(p_fr), frac=1.00)

        # Beat 2: Label parent coordinate xi in [-1, 1]
        p_seg = Line(p_ax.c2p(-1.0, 0.0), p_ax.c2p(1.0, 0.0), color=self.accent(), stroke_width=4.6)
        self.play_for_beat(2, Create(p_seg), FadeIn(xi_m1), FadeIn(xi_p1), FadeIn(xi_mid), frac=1.00)

        # Beat 3: Linear parent shapes N1(xi) = (1-xi)/2 and N2(xi) = (1+xi)/2
        n1_line = p_ax.plot(lambda s: 0.5 * (1.0 - s), x_range=[-1.0, 1.0], color=self.highlight(), stroke_width=3.8)
        n2_line = p_ax.plot(lambda s: 0.5 * (1.0 + s), x_range=[-1.0, 1.0], color=self.accent_alt(), stroke_width=3.8)
        n1_lab = MathTex(r"\hat{N}_1", font_size=32, color=self.highlight()).move_to(p_ax.c2p(-0.55, 0.96))
        n2_lab = MathTex(r"\hat{N}_2", font_size=32, color=self.accent_alt()).move_to(p_ax.c2p(0.55, 0.96))
        map_arr = CurvedArrow(p_ax.c2p(0.85, 1.25), [m_pts[2] - 0.15, mesh_y - 0.18, 0.0], angle=0.35, color=self.accent(), stroke_width=3.2)
        self.play_for_beat(3, Create(n1_line), Create(n2_line), FadeIn(n1_lab), FadeIn(n2_lab), Create(map_arr), frac=1.00)

        # Beat 4: Write x(xi) mapping formula cleanly on right panel
        eq_map = MathTex(r"x(\xi) = \frac{1-\xi}{2} x_1 + \frac{1+\xi}{2} x_2", font_size=36, color=self.ink()).move_to([3.45, 1.45, 0.0])
        self.play_for_beat(4, Write(eq_map), frac=1.00)

        # Beat 5: Check endpoints xi=-1 -> x1, xi=+1 -> x2
        d_m1 = Dot(p_ax.c2p(-1.0, 0.0), radius=0.095, color=self.highlight())
        d_p1 = Dot(p_ax.c2p(1.0, 0.0), radius=0.095, color=self.accent_alt())
        self.play_for_beat(5, FadeIn(d_m1), FadeIn(d_p1), Indicate(x1_lab, color=self.highlight()), Indicate(x2_lab, color=self.accent_alt()), frac=1.00)

        # Beat 6: Stretch physical element wider to illustrate Jacobian scaling
        elem_wide = Line([m_pts[1] - 0.35, mesh_y, 0.0], [m_pts[2] + 0.55, mesh_y, 0.0], color=self.highlight(), stroke_width=6.0)
        self.play_for_beat(6, Transform(elem_seg, elem_wide), frac=1.00)

        # Beat 7: Jacobian J = dx / dxi = h_e / 2
        eq_jac = MathTex(r"J = \frac{dx}{d\xi} = \frac{h_e}{2}", font_size=40, color=self.highlight()).move_to([3.45, 0.42, 0.0])
        self.play_for_beat(7, Write(eq_jac), frac=1.00)

        # Beat 8: Length & chain-rule slope scaling
        eq_chain = MathTex(r"dx = J\,d\xi, \qquad \frac{d}{dx} = \frac{1}{J}\frac{d}{d\xi}", font_size=34, color=self.accent()).move_to([3.45, -0.58, 0.0])
        self.play_for_beat(8, Write(eq_chain), frac=1.00)

        # Beat 9: Pullback element stiffness integral onto [-1, 1]
        eq_pull = MathTex(
            r"K^e_{ab} = \int_{-1}^{1} k_e \left(\frac{1}{J}\hat{N}_a'\right)\!\left(\frac{1}{J}\hat{N}_b'\right) J\, d\xi",
            font_size=34, color=self.ink()).to_edge(DOWN, buff=0.30)
        self.play_for_beat(9, Write(eq_pull), frac=1.00)

        # Beat 10: One 1/J cancels J -> leaves 1/J outside!
        eq_simp = MathTex(
            r"K^e_{ab} = \frac{1}{J} \int_{-1}^{1} k_e\, \hat{N}_a'(\xi)\, \hat{N}_b'(\xi)\, d\xi",
            font_size=36, color=self.highlight()).to_edge(DOWN, buff=0.30)
        self.play_for_beat(10, Transform(eq_pull, eq_simp), frac=1.00)

        # Beat 11: Clean handoff into Gauss quadrature on [-1, 1]
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(mesh_line), FadeOut(mesh_dots), FadeOut(elem_seg),
            FadeOut(x1_lab), FadeOut(x2_lab), FadeOut(he_brace), FadeOut(he_lab),
            FadeOut(p_fr), FadeOut(p_seg), FadeOut(xi_m1), FadeOut(xi_p1), FadeOut(xi_mid),
            FadeOut(n1_line), FadeOut(n2_line), FadeOut(n1_lab), FadeOut(n2_lab), FadeOut(map_arr),
            FadeOut(d_m1), FadeOut(d_p1), FadeOut(eq_map), FadeOut(eq_jac), FadeOut(eq_chain), FadeOut(eq_pull))


# ---------------------------------------------------------------------------
# Scene 07: Gauss Quadrature on [-1, 1] (11 beats)
# ---------------------------------------------------------------------------

class GaussQuadratureScene(SciVidScene):
    scene_id = "s07_gauss_quadrature"
    default_duration_s = 76.0

    def construct(self):
        from manim import (
            Axes, Create, Dot, DOWN, FadeIn, FadeOut, Indicate, Line,
            ManimColor, MathTex, Polygon, Transform, UP, VGroup, Write)

        headline = self.make_text("A few smart points integrate polynomials cleanly")
        headline.to_edge(UP, buff=0.38)

        ax = Axes(
            x_range=[-1.0, 1.0, 0.5], y_range=[0.0, 1.65, 0.5],
            x_length=7.0, y_length=3.9,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([-2.15, -0.02, 0.0])
        fr = _frame_axes(self, ax, (-1.0, 1.0), (0.0, 1.65), 2.1)
        t_m1 = self.make_math("-1", color=self.ink()).next_to(ax.c2p(-1.0, 0.0), DOWN, buff=0.14)
        t_0 = self.make_math("0", color=self.ink()).next_to(ax.c2p(0.0, 0.0), DOWN, buff=0.14)
        t_p1 = self.make_math("+1", color=self.ink()).next_to(ax.c2p(1.0, 0.0), DOWN, buff=0.14)

        curve = ax.plot(degree5_poly, x_range=[-1.0, 1.0], color=self.accent(), stroke_width=4.2)
        xs_fill = np.linspace(-1.0, 1.0, 90)
        area_poly = Polygon(
            ax.c2p(-1.0, 0.0), *[ax.c2p(x, degree5_poly(x)) for x in xs_fill], ax.c2p(1.0, 0.0),
            fill_color=self.accent(), fill_opacity=0.22, stroke_width=0.0)
        g_lab = MathTex(r"g(\xi)", font_size=34, color=self.accent()).move_to(ax.c2p(-0.68, 1.40))

        # Beat 0: Framed [-1, 1] plot of degree-5 polynomial g(xi)
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr), FadeIn(t_m1), FadeIn(t_0), FadeIn(t_p1), FadeIn(area_poly), Create(curve), FadeIn(g_lab), frac=1.00)

        # Beat 1 & 2: Gauss quadrature formula
        eq_g = MathTex(r"\int_{-1}^{1} g(\xi)\, d\xi \approx \sum_{q=1}^{n_q} w_q\, g(\xi_q)", font_size=38, color=self.ink()).to_edge(DOWN, buff=0.34)
        exact_val = degree5_exact_integral()
        exact_tag = MathTex(rf"\text{{Exact}} = {exact_val:.4f}", font_size=34, color=self.ink()).move_to([4.05, 1.45, 0.0])
        self.play_for_beat(1, Write(eq_g), frac=1.00)
        self.play_for_beat(2, FadeIn(exact_tag), frac=1.00)

        # Beat 3 & 4: Exactness rule deg g <= 2 n_q - 1
        deg_tag = MathTex(r"\deg g \le 2n_q - 1", font_size=36, color=self.highlight()).move_to([4.05, 0.65, 0.0])
        self.play_for_beat(3, Indicate(eq_g, color=self.highlight()), frac=1.00)
        self.play_for_beat(4, Write(deg_tag), frac=1.00)

        def make_gauss_visual(n_q, color):
            pts, wts = gauss_rule(n_q)
            grp = VGroup()
            est = 0.0
            for xi, w in zip(pts, wts):
                yv = degree5_poly(float(xi))
                est += float(w) * yv
                stem = Line(ax.c2p(float(xi), 0.0), ax.c2p(float(xi), yv), color=color, stroke_width=4.0)
                dot = Dot(ax.c2p(float(xi), yv), radius=0.095, color=color)
                grp.add(stem, dot)
            err = abs(est - exact_val)
            readout = MathTex(
                rf"n_q = {n_q}:\;\; {est:.4f}",
                font_size=34, color=color).move_to([4.05, -0.25, 0.0])
            err_txt = MathTex(
                rf"\text{{Error}} = {err:.4f}" if err > 1e-6 else r"\text{Exact! } (\text{Error} = 0)",
                font_size=32, color=color).move_to([4.05, -1.00, 0.0])
            return grp, readout, err_txt

        # Beat 5: n_q = 1 midpoint rule
        g1, r1, e1 = make_gauss_visual(1, self.accent_alt())
        self.play_for_beat(5, FadeIn(g1), Write(r1), Write(e1), frac=1.00)

        # Beat 6: n_q = 2 cubic-exact rule
        g2, r2, e2 = make_gauss_visual(2, self.highlight())
        self.play_for_beat(6, FadeOut(g1), FadeIn(g2), Transform(r1, r2), Transform(e1, e2), frac=1.00)

        # Beat 7 & 8: n_q = 3 degree-5 exact rule (hits Exact = 2.0200 with 0.0000 error!)
        g3, r3, e3 = make_gauss_visual(3, ManimColor("#4ADE80"))
        self.play_for_beat(7, FadeOut(g2), FadeIn(g3), Transform(r1, r3), Transform(e1, e3), frac=1.00)
        self.play_for_beat(8, Indicate(g3, color=ManimColor("#4ADE80")), Indicate(e1, color=ManimColor("#4ADE80")), frac=1.00)

        # Beat 9: Legendre polynomial roots & weight sum = 2
        wsum = MathTex(r"\sum_{q=1}^{n_q} w_q = 2", font_size=34, color=self.accent()).move_to([4.05, -1.72, 0.0])
        self.play_for_beat(9, Write(wsum), frac=1.00)

        # Beat 10: Clean handoff into Element Stiffness Matrix (s08)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr), FadeOut(t_m1), FadeOut(t_0), FadeOut(t_p1),
            FadeOut(area_poly), FadeOut(curve), FadeOut(g_lab), FadeOut(g3),
            FadeOut(eq_g), FadeOut(exact_tag), FadeOut(deg_tag), FadeOut(r1), FadeOut(e1), FadeOut(wsum))


# ---------------------------------------------------------------------------
# Scene 08: Element Stiffness Matrix K^e (P1 2x2 vs P2 3x3 & Rigid Mode) (12 beats)
# ---------------------------------------------------------------------------

class ElementStiffnessScene(SciVidScene):
    scene_id = "s08_element_stiffness"
    default_duration_s = 82.0

    def construct(self):
        from manim import (
            Axes, Create, Dot, DOWN, FadeIn, FadeOut, Indicate, Line,
            ManimColor, MathTex, Transform, UP, VGroup, Write)

        headline = self.make_text("Each element builds one tiny stiffness block")
        headline.to_edge(UP, buff=0.38)

        # Left framed element box showing 1D element [x_1, x_2]
        ax = Axes(
            x_range=[0.0, 1.0, 0.5], y_range=[-0.15, 1.25, 0.5],
            x_length=5.4, y_length=3.5,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([-3.25, 0.05, 0.0])
        fr = _frame_axes(self, ax, (0.0, 1.0), (-0.15, 1.25), 2.0)
        bar0 = Line(ax.c2p(0.12, 0.25), ax.c2p(0.88, 0.78), color=self.accent(), stroke_width=5.0)
        d1 = Dot(ax.c2p(0.12, 0.25), radius=0.095, color=self.highlight())
        d2 = Dot(ax.c2p(0.88, 0.78), radius=0.095, color=self.highlight())
        el_lab = MathTex(r"h_e,\; k_e", font_size=34, color=self.highlight()).next_to(fr, DOWN, buff=0.14)

        # Beat 0: Single linear 2-node element
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr), Create(bar0), FadeIn(d1), FadeIn(d2), FadeIn(el_lab), frac=1.00)

        # Beat 1: Gradient vector B = (1/h_e) [-1, +1]
        eq_b = MathTex(r"\mathbf{B} = \frac{1}{h_e}\begin{bmatrix} -1 & 1 \end{bmatrix}", font_size=38, color=self.accent()).move_to([3.15, 1.45, 0.0])
        self.play_for_beat(1, Write(eq_b), frac=1.00)

        # Beat 2: Constant B^T B integrated cleanly by 1 Gauss point
        eq_int = MathTex(r"\mathbf{K}^e = \int_{x_1}^{x_2} k_e\, \mathbf{B}^T\mathbf{B}\, dx", font_size=36, color=self.ink()).to_edge(DOWN, buff=0.34)
        self.play_for_beat(2, Write(eq_int), frac=1.00)

        # Beat 3 & 4: Classic 2x2 P1 element stiffness block K^e
        eq_ke = MathTex(
            r"\mathbf{K}^e = \frac{k_e}{h_e}\begin{bmatrix} 1 & -1 \\ -1 & 1 \end{bmatrix}",
            font_size=42, color=self.highlight()).move_to([3.15, 0.05, 0.0])
        self.play_for_beat(3, Write(eq_ke), frac=1.00)
        self.play_for_beat(4, Indicate(eq_ke, color=self.highlight()), frac=1.00)

        # Beat 5: Shorter h_e or higher k_e -> stiffer!
        stiff_note = MathTex(r"\text{Stiffness} \propto \frac{k_e}{h_e}", font_size=34, color=self.accent()).move_to([3.15, -1.35, 0.0])
        self.play_for_beat(5, Write(stiff_note), frac=1.00)

        # Beat 6, 7 & 8: Rigid floating mode! Both nodes lift up equally -> flat bar, K^e 1 = 0!
        bar_flat_lo = Line(ax.c2p(0.12, 0.35), ax.c2p(0.88, 0.35), color=self.accent_alt(), stroke_width=5.0)
        d1_lo = Dot(ax.c2p(0.12, 0.35), radius=0.095, color=self.accent_alt())
        d2_lo = Dot(ax.c2p(0.88, 0.35), radius=0.095, color=self.accent_alt())
        bar_flat_hi = Line(ax.c2p(0.12, 0.92), ax.c2p(0.88, 0.92), color=self.accent_alt(), stroke_width=5.0)
        d1_hi = Dot(ax.c2p(0.12, 0.92), radius=0.095, color=self.accent_alt())
        d2_hi = Dot(ax.c2p(0.88, 0.92), radius=0.095, color=self.accent_alt())
        rigid_eq = MathTex(r"\mathbf{K}^e \begin{bmatrix} 1 \\ 1 \end{bmatrix} = \begin{bmatrix} 0 \\ 0 \end{bmatrix}", font_size=36, color=self.accent_alt()).move_to([3.15, -1.35, 0.0])
        self.play_for_beat(6, Transform(bar0, bar_flat_lo), Transform(d1, d1_lo), Transform(d2, d2_lo), frac=1.00)
        self.play_for_beat(7, FadeOut(stiff_note), Write(rigid_eq), frac=1.00)
        self.play_for_beat(8, Transform(bar0, bar_flat_hi), Transform(d1, d1_hi), Transform(d2, d2_hi), frac=1.00)

        # Beat 9 & 10: Quadratic P2 curved 3-node element + 3x3 K^e_P2 block!
        p2_curve = ax.plot(lambda x: 0.25 + 1.8 * (x - 0.12) - 1.65 * ((x - 0.12) ** 2), x_range=[0.12, 0.88], color=ManimColor("#4ADE80"), stroke_width=4.8)
        d_m = Dot(ax.c2p(0.50, 0.25 + 1.8 * 0.38 - 1.65 * (0.38 ** 2)), radius=0.095, color=self.highlight())
        d1_p2 = Dot(ax.c2p(0.12, 0.25), radius=0.095, color=self.highlight())
        d2_p2 = Dot(ax.c2p(0.88, 0.25 + 1.8 * 0.76 - 1.65 * (0.76 ** 2)), radius=0.095, color=self.highlight())
        p2_lab = self.make_text("Quadratic P2 (3 nodes)", color=ManimColor("#4ADE80")).next_to(fr, UP, buff=0.14)
        eq_p2 = MathTex(
            r"\mathbf{K}^e_{P_2} = \frac{k_e}{3 h_e}\begin{bmatrix} 7 & -8 & 1 \\ -8 & 16 & -8 \\ 1 & -8 & 7 \end{bmatrix}",
            font_size=38, color=ManimColor("#4ADE80")).move_to([3.15, 0.15, 0.0])
        self.play_for_beat(9, FadeOut(bar0), Create(p2_curve), Transform(d1, d1_p2), Transform(d2, d2_p2), FadeIn(d_m), FadeIn(p2_lab), frac=1.00)
        self.play_for_beat(10, FadeOut(eq_b), FadeOut(eq_ke), FadeOut(rigid_eq), Write(eq_p2), frac=1.00)

        # Beat 11: Clean handoff into Local-to-Global Assembly (s09)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr), FadeOut(p2_curve), FadeOut(d1), FadeOut(d2), FadeOut(d_m),
            FadeOut(el_lab), FadeOut(p2_lab), FadeOut(eq_p2), FadeOut(eq_int))


# ---------------------------------------------------------------------------
# Scene 09: Element-to-Global Scatter-Add Assembly (12 beats)
# ---------------------------------------------------------------------------

class AssemblyScene(SciVidScene):
    scene_id = "s09_local_global_assembly"
    default_duration_s = 82.0

    def construct(self):
        from manim import (
            Create, Dot, DOWN, FadeIn, FadeOut, Indicate, LEFT, Line,
            ManimColor, MathTex, RIGHT, Square, Transform, UP, VGroup, Write)

        headline = self.make_text("Element blocks scatter and add into K")
        headline.to_edge(UP, buff=0.38)

        # Left: 4 color-coded elements sharing 5 global nodes (0..4)
        e_colors = [self.accent(), self.highlight(), self.accent_alt(), ManimColor("#4ADE80")]
        bx = np.linspace(-5.8, -1.2, 5)
        by = 0.75
        e_segs = VGroup(*[Line([bx[k], by, 0.0], [bx[k + 1], by, 0.0], color=e_colors[k], stroke_width=7.0) for k in range(4)])
        n_dots = VGroup(*[Dot([x, by, 0.0], radius=0.095, color=self.ink()) for x in bx])
        n_labs = VGroup(*[self.make_math(str(k), color=self.ink()).next_to([bx[k], by, 0.0], DOWN, buff=0.18) for k in range(5)])
        e_labs = VGroup(*[self.make_math(f"e={k+1}", color=e_colors[k]).next_to([0.5 * (bx[k] + bx[k + 1]), by, 0.0], UP, buff=0.22) for k in range(4)])

        # Beat 0: 4-element bar with 5 global nodes
        self.play_for_beat(0, FadeIn(headline), Create(e_segs), FadeIn(n_dots), FadeIn(n_labs), FadeIn(e_labs), frac=1.00)

        # Beat 1: Assembly operator A equation at bottom
        eq_asm = MathTex(
            r"\mathbf{K} = \overset{N_e}{\underset{e=1}{\mathbf{A}}}\, \mathbf{K}^e, \qquad K_{I,J} \mathrel{+}= K^e_{a,b}",
            font_size=38, color=self.ink()).to_edge(DOWN, buff=0.32)
        self.play_for_beat(1, Write(eq_asm), frac=1.00)

        # Beat 2 & 3: Location map LM(e, a) -> global I
        lm_txt = MathTex(r"I = \mathrm{LM}(e, a),\quad J = \mathrm{LM}(e, b)", font_size=32, color=self.highlight()).move_to([-3.50, -0.75, 0.0])
        self.play_for_beat(2, Write(lm_txt), frac=1.00)
        self.play_for_beat(3, Indicate(lm_txt, color=self.highlight()), frac=1.00)

        # Right: 5x5 global stiffness matrix grid
        cell = 0.74
        gx0, gy0 = 1.65, 1.55
        grid_cells = {}
        grid_vals = {}
        grid_grp = VGroup()
        val_state = np.zeros((5, 5), dtype=int)
        for r in range(5):
            for c in range(5):
                sq = Square(side_length=cell - 0.04)
                sq.move_to([gx0 + c * cell, gy0 - r * cell, 0.0])
                sq.set_fill(ManimColor("#161F30"), opacity=0.90)
                sq.set_stroke(ManimColor("#3A4760"), width=1.2)
                txt = MathTex("0", font_size=30, color=ManimColor("#5E6F88")).move_to(sq.get_center())
                grid_cells[(r, c)] = sq
                grid_vals[(r, c)] = txt
                grid_grp.add(sq, txt)
        k_title = MathTex(r"\mathbf{K}\;\;(5 \times 5)", font_size=34, color=self.ink()).next_to(grid_grp, UP, buff=0.16)

        def scatter_element(e_idx):
            col = e_colors[e_idx]
            anims = [Indicate(e_segs[e_idx], color=col)]
            local = ((0, 0, 1), (0, 1, -1), (1, 0, -1), (1, 1, 1))
            for a, b, dv in local:
                r, c = e_idx + a, e_idx + b
                val_state[r, c] += dv
                v = val_state[r, c]
                lbl = "1" if v == 1 else ("-1" if v == -1 else ("2" if v == 2 else str(v)))
                fill_c = self.highlight() if v == 2 else col
                old_t = grid_vals[(r, c)]
                new_t = MathTex(lbl, font_size=32, color=self.ink()).move_to(grid_cells[(r, c)].get_center())
                grid_vals[(r, c)] = new_t
                grid_grp.remove(old_t)
                grid_grp.add(new_t)
                anims.append(grid_cells[(r, c)].animate.set_fill(fill_c, opacity=0.42).set_stroke(fill_c, width=2.2))
                anims.append(FadeOut(old_t))
                anims.append(FadeIn(new_t))
            return anims

        # Beat 4: Reveal empty 5x5 K and scatter Element 1 into (0..1, 0..1)
        self.play_for_beat(4, FadeIn(grid_grp), FadeIn(k_title), frac=0.35)
        self.play_for_beat(4, *scatter_element(0), frac=1.00)

        # Beat 5 & 6: Scatter Element 2 -> shared diagonal (1, 1) sums 1 + 1 = 2!
        self.play_for_beat(5, *scatter_element(1), frac=1.00)
        self.play_for_beat(6, Indicate(grid_cells[(1, 1)], color=self.highlight(), scale_factor=1.18), Indicate(n_dots[1], color=self.highlight(), scale_factor=1.5), frac=1.00)

        # Beat 7: Scatter Element 3 then Element 4 sequentially -> complete tridiagonal band!
        self.play_for_beat(7, *scatter_element(2), frac=0.50)
        self.play_for_beat(7, *scatter_element(3), frac=1.00)

        # Beat 8: Highlight dark off-band zero entries staying 0
        self.play_for_beat(8, Indicate(grid_cells[(0, 4)], color=self.accent()), Indicate(grid_cells[(4, 0)], color=self.accent()), frac=1.00)

        # Beat 9: Highlight interior row [-1, 2, -1] matching finite difference pattern
        row_box = VGroup(grid_cells[(2, 1)], grid_cells[(2, 2)], grid_cells[(2, 3)])
        fdm_tag = MathTex(r"[-1,\; +2,\; -1]", font_size=34, color=self.accent()).move_to([-3.50, -1.55, 0.0])
        self.play_for_beat(9, Indicate(row_box, color=self.accent()), Write(fdm_tag), frac=1.00)

        # Beat 10: Warning: every row still sums to zero (floating mode!)
        flt_tag = MathTex(r"\mathbf{K}\mathbf{1} = \mathbf{0}\;\;(\text{free float})", font_size=34, color=self.accent_alt()).move_to([-3.50, -1.55, 0.0])
        self.play_for_beat(10, Transform(fdm_tag, flt_tag), frac=1.00)

        # Beat 11: Clean handoff into Essential & Natural BCs (s10)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(e_segs), FadeOut(n_dots), FadeOut(n_labs), FadeOut(e_labs),
            FadeOut(lm_txt), FadeOut(fdm_tag), FadeOut(eq_asm), FadeOut(grid_grp), FadeOut(k_title))


# ---------------------------------------------------------------------------
# Scene 10: Essential (Dirichlet Lifting) & Natural (Neumann Flux) BCs (12 beats)
# ---------------------------------------------------------------------------

class BoundaryConditionsScene(SciVidScene):
    scene_id = "s10_boundary_conditions"
    default_duration_s = 84.0

    def construct(self):
        from manim import (
            Arrow, Create, Dot, DOWN, FadeIn, FadeOut, Indicate, LEFT, Line,
            ManimColor, MathTex, RIGHT, Square, Transform, UP, VGroup, Write)

        headline = self.make_text("Pin one end and add flux to solve")
        headline.to_edge(UP, buff=0.38)

        sol = solve_1d_bar_bcs(n_elem=4, k_val=1.0, f_const=2.0, g0=0.35, q_bar=0.80)
        xs, u_vec = sol["xs"], sol["u"]

        # Left: Framed 1D bar curve plot
        ax, _, framed_ax = _make_bar_axes(self, center=(-2.85, -0.02, 0.0), x_len=5.8, y_len=3.8, y_range=(0.0, 2.35, 0.5))
        x0_l = self.make_math("0", color=self.ink()).next_to(ax.c2p(0.0, 0.0), DOWN, buff=0.14)
        xL_l = self.make_math("L", color=self.ink()).next_to(ax.c2p(1.0, 0.0), DOWN, buff=0.14)

        # Beat 0: Framed 1D bar + boundary term reminder
        eq_bc = MathTex(r"u(0) = g_0, \qquad k\, u'(L) = \bar{q}", font_size=38, color=self.ink()).to_edge(DOWN, buff=0.32)
        self.play_for_beat(0, FadeIn(headline), FadeIn(framed_ax), FadeIn(x0_l), FadeIn(xL_l), Write(eq_bc), frac=1.00)

        # Beat 1: Essential Dirichlet pin at x = 0: u(0) = g_0
        pin_dot = Dot(ax.c2p(0.0, u_vec[0]), radius=0.105, color=self.accent_alt())
        g0_lab = MathTex(r"g_0", font_size=34, color=self.accent_alt()).next_to(pin_dot, RIGHT, buff=0.14)
        self.play_for_beat(1, FadeIn(pin_dot), FadeIn(g0_lab), frac=1.00)

        # Beat 2 & 3: Natural Neumann flux arrow at x = L: k u'(L) = q_bar (enters f directly)
        flux_arr = Arrow(ax.c2p(0.82, u_vec[-1]), ax.c2p(1.00, u_vec[-1]), buff=0.0, color=self.highlight(), stroke_width=4.6)
        q_lab = MathTex(r"\bar{q}", font_size=36, color=self.highlight()).next_to(flux_arr, UP, buff=0.10)
        # Right: 4x4 schematic matrix K + RHS f
        cell = 0.68
        mx0, my0 = 1.65, 1.35
        k_vals = [
            ["1", "-1", "0", "0"],
            ["-1", "2", "-1", "0"],
            ["0", "-1", "2", "-1"],
            ["0", "0", "-1", "1"],
        ]
        f_vals = ["f_0", "f_1", "f_2", r"f_3 + \bar{q}"]
        m_sq, m_tx, f_sq, f_tx = {}, {}, {}, {}
        mat_grp = VGroup()
        for r in range(4):
            for c in range(4):
                sq = Square(side_length=cell - 0.04).move_to([mx0 + c * cell, my0 - r * cell, 0.0])
                sq.set_fill(ManimColor("#1A2638"), opacity=0.90).set_stroke(ManimColor("#3E4D68"), width=1.2)
                tx = MathTex(k_vals[r][c], font_size=26, color=self.ink()).move_to(sq.get_center())
                m_sq[(r, c)], m_tx[(r, c)] = sq, tx
                mat_grp.add(sq, tx)
            fs = Square(side_length=cell - 0.04).move_to([mx0 + 4.75 * cell, my0 - r * cell, 0.0])
            fs.set_fill(ManimColor("#1A2638"), opacity=0.90).set_stroke(self.accent(), width=1.4)
            ft = MathTex(f"f_{r}", font_size=26, color=self.accent()).move_to(fs.get_center())
            f_sq[r], f_tx[r] = fs, ft
            mat_grp.add(fs, ft)
        k_hdr = MathTex(r"\mathbf{K}", font_size=34, color=self.ink()).move_to([mx0 + 1.5 * cell, my0 + 0.62, 0.0])
        f_hdr = MathTex(r"\mathbf{f}", font_size=34, color=self.accent()).move_to([mx0 + 4.75 * cell, my0 + 0.62, 0.0])
        self.play_for_beat(2, Create(flux_arr), FadeIn(q_lab), FadeIn(mat_grp), FadeIn(k_hdr), FadeIn(f_hdr), frac=1.00)
        f3_new = MathTex(r"+\bar{q}", font_size=26, color=self.highlight()).move_to(f_sq[3].get_center())
        self.play_for_beat(3, f_sq[3].animate.set_stroke(self.highlight(), width=2.4), Transform(f_tx[3], f3_new), frac=1.00)

        # Beat 4 & 5: Highlight row 0 and column 0 symmetry warning
        row0 = VGroup(*[m_sq[(0, c)] for c in range(4)])
        col0 = VGroup(*[m_sq[(r, 0)] for r in range(4)])
        self.play_for_beat(4, row0.animate.set_fill(self.accent_alt(), opacity=0.32), frac=1.00)
        self.play_for_beat(5, col0.animate.set_fill(self.accent_alt(), opacity=0.32), frac=1.00)

        # Beat 6: Lift column 0 into RHS: f_tilde_i = f_i - K_{i,0} g_0
        lift_eq = MathTex(r"\tilde{f}_i = f_i - K_{i,0}\, g_0", font_size=32, color=self.highlight()).move_to([mx0 + 2.3 * cell, my0 - 3.95 * cell, 0.0])
        f1_lift = MathTex(r"\tilde{f}_1", font_size=28, color=self.highlight()).move_to(f_sq[1].get_center())
        self.play_for_beat(6, Write(lift_eq), Transform(f_tx[1], f1_lift), f_sq[1].animate.set_stroke(self.highlight(), width=2.4), frac=1.00)

        # Beat 7: Zero row 0 & col 0, set K_{0,0} = 1, and set f_tilde_0 = g_0 -> symmetric K_tilde!
        zero_anims = [
            Transform(m_tx[(0, 1)], MathTex("0", font_size=26, color=ManimColor("#5E6F88")).move_to(m_sq[(0, 1)].get_center())),
            Transform(m_tx[(1, 0)], MathTex("0", font_size=26, color=ManimColor("#5E6F88")).move_to(m_sq[(1, 0)].get_center())),
            m_sq[(0, 0)].animate.set_fill(ManimColor("#4ADE80"), opacity=0.45),
            Transform(f_tx[0], MathTex("g_0", font_size=28, color=ManimColor("#4ADE80")).move_to(f_sq[0].get_center())),
            Transform(k_hdr, MathTex(r"\tilde{\mathbf{K}}", font_size=34, color=ManimColor("#4ADE80")).move_to(k_hdr.get_center())),
            Transform(f_hdr, MathTex(r"\tilde{\mathbf{f}}", font_size=34, color=ManimColor("#4ADE80")).move_to(f_hdr.get_center())),
        ]
        self.play_for_beat(7, *zero_anims, frac=1.00)

        # Beat 8: Solve K_tilde u = f_tilde -> draw solved FEM bar curve u_h(x) on left!
        uh_segs = VGroup(*[
            Line(ax.c2p(xs[k], u_vec[k]), ax.c2p(xs[k + 1], u_vec[k + 1]), color=self.accent(), stroke_width=4.8)
            for k in range(len(xs) - 1)
        ])
        uh_dots = VGroup(*[Dot(ax.c2p(xs[k], u_vec[k]), radius=0.088, color=self.highlight()) for k in range(1, len(xs))])
        self.play_for_beat(8, Create(uh_segs), FadeIn(uh_dots), frac=1.00)

        # Beat 9 & 10: Recover exact support reaction R_0 = (K_raw u - f_raw)_0 at x = 0!
        r0_eq = MathTex(r"R_0 = (\mathbf{K}_{\text{raw}}\mathbf{u} - \mathbf{f}_{\text{raw}})_0", font_size=30, color=self.accent_alt()).move_to(lift_eq.get_center())
        r0_arr = Arrow(ax.c2p(0.0, u_vec[0] + 0.65), ax.c2p(0.0, u_vec[0] + 0.05), buff=0.0, color=self.accent_alt(), stroke_width=4.6)
        r0_lab = MathTex(r"R_0", font_size=34, color=self.accent_alt()).next_to(r0_arr, RIGHT, buff=0.10)
        self.play_for_beat(9, Transform(lift_eq, r0_eq), frac=1.00)
        self.play_for_beat(10, Create(r0_arr), FadeIn(r0_lab), frac=1.00)

        # Beat 11: Clean handoff into Part III (2D Linear Triangles in 3D!)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(framed_ax), FadeOut(x0_l), FadeOut(xL_l),
            FadeOut(pin_dot), FadeOut(g0_lab), FadeOut(flux_arr), FadeOut(q_lab),
            FadeOut(uh_segs), FadeOut(uh_dots), FadeOut(r0_arr), FadeOut(r0_lab),
            FadeOut(mat_grp), FadeOut(k_hdr), FadeOut(f_hdr), FadeOut(lift_eq), FadeOut(eq_bc))
