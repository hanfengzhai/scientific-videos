"""Part I Manim scenes (s01 through s05): Curved Shapes, Weak Form, IBP, Hats & Galerkin."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from fem_solvers import (
    _frame_axes,
    _heat_hex,
    _legend_entry,
    _make_bar_axes,
    bar_exact,
    kirsch_hoop_stress,
    smoothed_kink,
)


# ---------------------------------------------------------------------------
# Scene 01: 3D Stretched Plate with Circular Hole -> Staircase vs. FEM Mesh (12 beats)
# ---------------------------------------------------------------------------

class CurvedShapesScene(SciVid3DScene):
    scene_id = "s01_curved_shapes"
    default_duration_s = 84.0

    def construct(self):
        from manim import (
            Arrow, Circle, Create, DEGREES, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, Line, ManimColor, MathTex, Polygon, RIGHT,
            Square, Transform, UP, VGroup, Write)

        self.set_camera_orientation(phi=54 * DEGREES, theta=-62 * DEGREES)

        # Build genuine 3D radial-angular mesh over square plate [-1.6, 1.6]^2 with circular hole r = 0.56
        half_w = 1.65
        hole_r = 0.56
        n_ang = 24
        n_rad = 6

        def outer_pt(theta):
            ct, st = math.cos(theta), math.sin(theta)
            scale = half_w / max(abs(ct), abs(st), 1e-9)
            return scale * ct, scale * st

        def build_plate_mesh(lift_scale=0.0, show_edges=True):
            tris = VGroup()
            rings = []
            for ir in range(n_rad + 1):
                frac = (ir / float(n_rad)) ** 1.35
                pts = []
                for ia in range(n_ang):
                    th = (ia / float(n_ang)) * 2.0 * math.pi
                    ox, oy = outer_pt(th)
                    ix, iy = hole_r * math.cos(th), hole_r * math.sin(th)
                    x = ix + frac * (ox - ix)
                    y = iy + frac * (oy - iy)
                    s_val = kirsch_hoop_stress(x / half_w, y / half_w, hole_r=hole_r / half_w, sigma0=1.0)
                    s_norm = max(0.0, min(1.0, (s_val + 0.5) / 3.5))
                    z = lift_scale * s_norm - 0.15
                    pts.append((np.array([x, y, z]), s_norm))
                rings.append(pts)
            for ir in range(n_rad):
                for ia in range(n_ang):
                    inext = (ia + 1) % n_ang
                    p00, v00 = rings[ir][ia]
                    p10, v10 = rings[ir + 1][ia]
                    p11, v11 = rings[ir + 1][inext]
                    p01, v01 = rings[ir][inext]
                    for verts, vals in (((p00, p10, p11), (v00, v10, v11)),
                                        ((p00, p11, p01), (v00, v11, v01))):
                        vm = sum(vals) / 3.0
                        poly = Polygon(
                            verts[0], verts[1], verts[2],
                            fill_color=ManimColor(_heat_hex(vm)),
                            fill_opacity=0.92,
                            stroke_color=ManimColor("#E6EDF7") if show_edges else ManimColor("#101722"),
                            stroke_width=0.95 if show_edges else 0.35,
                            stroke_opacity=0.65 if show_edges else 0.30,
                        )
                        poly.set_shade_in_3d(False)
                        tris.add(poly)
            return tris

        plate_flat = build_plate_mesh(lift_scale=0.0, show_edges=False)
        plate_lifted = build_plate_mesh(lift_scale=0.88, show_edges=False)
        plate_tri_2d = build_plate_mesh(lift_scale=0.0, show_edges=True).shift(LEFT * 1.45)

        # Pull arrows along +x and -x on 3D plate
        pull_arrows = VGroup(
            Arrow([-2.55, 0.75, -0.15], [-1.80, 0.75, -0.15], buff=0.0, color=self.highlight(), stroke_width=4.0),
            Arrow([-2.55, -0.75, -0.15], [-1.80, -0.75, -0.15], buff=0.0, color=self.highlight(), stroke_width=4.0),
            Arrow([1.80, 0.75, -0.15], [2.55, 0.75, -0.15], buff=0.0, color=self.highlight(), stroke_width=4.0),
            Arrow([1.80, -0.75, -0.15], [2.55, -0.75, -0.15], buff=0.0, color=self.highlight(), stroke_width=4.0),
        )
        # Swap left arrows so they pull outward (-x)
        pull_arrows = VGroup(
            Arrow([-1.80, 0.75, -0.15], [-2.55, 0.75, -0.15], buff=0.0, color=self.highlight(), stroke_width=4.0),
            Arrow([-1.80, -0.75, -0.15], [-2.55, -0.75, -0.15], buff=0.0, color=self.highlight(), stroke_width=4.0),
            Arrow([1.80, 0.75, -0.15], [2.55, 0.75, -0.15], buff=0.0, color=self.highlight(), stroke_width=4.0),
            Arrow([1.80, -0.75, -0.15], [2.55, -0.75, -0.15], buff=0.0, color=self.highlight(), stroke_width=4.0),
        )

        headline = self.make_text("Curved holes break simple square grids")
        headline.to_edge(UP, buff=0.38)
        self.add_fixed_in_frame_mobjects(headline)
        headline.set_opacity(0.0)

        # Beat 0: Rotating 3D stretched plate with round center hole
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(plate_flat), FadeIn(pull_arrows), frac=1.00)

        # Beat 1: Stress glows brightest (3 sigma_0) on top and bottom rim
        peak_tag = MathTex(r"\sigma_{\max} = 3\sigma_0", font_size=40, color=self.accent_alt())
        peak_tag.move_to([4.55, 1.35, 0.0])
        self.add_fixed_in_frame_mobjects(peak_tag)
        peak_tag.set_opacity(0.0)
        self.play_for_beat(1, Transform(plate_flat, plate_lifted), peak_tag.animate.set_opacity(1.0), frac=1.00)

        # Beat 2: Highlight top and bottom rim hot spots
        rim_top = Dot([0.0, hole_r, 0.73], radius=0.095, color=self.highlight())
        rim_bot = Dot([0.0, -hole_r, 0.73], radius=0.095, color=self.highlight())
        self.play_for_beat(2, FadeIn(rim_top), FadeIn(rim_bot), frac=0.45)
        self.play_for_beat(2, Indicate(rim_top, scale_factor=1.45), Indicate(rim_bot, scale_factor=1.45), frac=1.00)

        # Beat 3: Reveal balance PDE -div(k grad u) = f in Omega
        eq_pde = MathTex(
            r"-\nabla \cdot (", r"k", r"\,", r"\nabla", r"u", r") =", r"f", r"\;\;\text{in }\Omega",
            font_size=40, color=self.ink())
        eq_pde[1].set_color(self.highlight())
        eq_pde[3].set_color(self.accent_alt())
        eq_pde[4].set_color(self.accent())
        eq_pde[6].set_color(self.accent_alt())
        eq_pde.to_edge(DOWN, buff=0.36)
        self.add_fixed_in_frame_mobjects(eq_pde)
        self.play_for_beat(3, Write(eq_pde), frac=1.00)

        # Beat 4: Explain u, k, f
        self.play_for_beat(4, Indicate(eq_pde[4], color=self.accent()), Indicate(eq_pde[1], color=self.highlight()), Indicate(eq_pde[6], color=self.accent_alt()), frac=1.00)

        # Beat 5: Explain nabla
        self.play_for_beat(5, Indicate(eq_pde[3], color=self.accent_alt()), frac=1.00)

        # Beat 6: Switch cleanly to top-down 2D view & show jagged Cartesian stair-step grid!
        self.move_camera(phi=0 * DEGREES, theta=-90 * DEGREES, run_time=0.9)
        cart_group = VGroup()
        n_g = 11
        cell = (2.0 * half_w) / n_g
        for i in range(n_g):
            for j in range(n_g):
                xc = -half_w + (i + 0.5) * cell
                yc = -half_w + (j + 0.5) * cell
                if xc * xc + yc * yc >= hole_r * hole_r:
                    sq = Square(side_length=cell * 0.98)
                    sq.move_to([xc - 1.45, yc, 0.0])
                    near_hole = math.sqrt(xc * xc + yc * yc) < hole_r + 1.15 * cell
                    sq.set_fill(ManimColor("#FC6255") if near_hole else ManimColor("#2A4B7C"), opacity=0.65)
                    sq.set_stroke(ManimColor("#ECF2F8"), width=0.9, opacity=0.55)
                    cart_group.add(sq)
        true_ring = Circle(radius=hole_r, color=self.highlight(), stroke_width=3.2).move_to([-1.45, 0.0, 0.05])
        grid_lab = self.make_text("Square grid", color=self.accent_alt()).move_to([3.55, 0.85, 0.0])
        self.add_fixed_in_frame_mobjects(grid_lab)
        grid_lab.set_opacity(0.0)
        self.play_for_beat(
            6,
            FadeOut(plate_flat), FadeOut(pull_arrows), FadeOut(rim_top), FadeOut(rim_bot),
            peak_tag.animate.set_opacity(0.0),
            FadeIn(cart_group), Create(true_ring), grid_lab.animate.set_opacity(1.0),
            frac=1.00)

        # Beat 7: Show E_Omega = O(h) error tag
        err_h = MathTex(r"E_\Omega = \mathcal{O}(h)", font_size=40, color=self.accent_alt()).move_to([3.55, -0.05, 0.0])
        self.add_fixed_in_frame_mobjects(err_h)
        self.play_for_beat(7, Write(err_h), frac=1.00)

        # Beat 8: Swap to body-fitted triangular mesh hugging the hole!
        tri_lab = self.make_text("Body-fitted FEM", color=self.accent()).move_to([3.55, 0.85, 0.0])
        self.add_fixed_in_frame_mobjects(tri_lab)
        tri_lab.set_opacity(0.0)
        self.play_for_beat(
            8,
            FadeOut(cart_group), FadeIn(plate_tri_2d),
            grid_lab.animate.set_opacity(0.0), tri_lab.animate.set_opacity(1.0),
            frac=1.00)

        # Beat 9: E_Omega drops to O(h^2)
        err_h2 = MathTex(r"E_\Omega = \mathcal{O}(h^2)", font_size=40, color=self.accent()).move_to([3.55, -0.05, 0.0])
        self.add_fixed_in_frame_mobjects(err_h2)
        err_h2.set_opacity(0.0)
        self.play_for_beat(9, FadeOut(err_h), err_h2.animate.set_opacity(1.0), frac=1.00)

        # Beat 10: Pulse triangles as integral pieces
        self.play_for_beat(10, Indicate(plate_tri_2d, color=self.highlight(), scale_factor=1.02), frac=1.00)

        # Beat 11: Smooth visual handoff to 1D bar interval [0, L]
        ax_1d, _, framed_1d = _make_bar_axes(self, center=(-2.10, -0.05, 0.0), x_len=7.2, y_len=3.9, y_range=(-0.15, 1.45, 0.5))
        self.add_fixed_in_frame_mobjects(framed_1d)
        framed_1d.set_opacity(0.0)
        self.fade_out_at_end(
            FadeOut(plate_tri_2d), FadeOut(true_ring), FadeOut(eq_pde),
            FadeOut(headline), FadeOut(tri_lab), FadeOut(err_h2),
            framed_1d.animate.set_opacity(1.0))


# ---------------------------------------------------------------------------
# Scene 02: Strong Form vs. Weak Form (11 beats)
# ---------------------------------------------------------------------------

class StrongVsWeakScene(SciVidScene):
    scene_id = "s02_strong_vs_weak"
    default_duration_s = 76.0

    def construct(self):
        from manim import (
            Create, DashedLine, DOWN, FadeIn, FadeOut, Indicate, LEFT,
            MathTex, Polygon, RIGHT, Transform, UP, VGroup, Write)

        ax, _, framed_ax = _make_bar_axes(self, center=(-2.10, -0.05, 0.0), x_len=7.2, y_len=3.9, y_range=(-0.75, 1.35, 0.5))
        self.add(framed_ax)

        headline = self.make_text("Weighting the error turns PDEs into integrals")
        headline.to_edge(UP, buff=0.38)
        x0_lab = self.make_math("0", color=self.ink()).next_to(ax.c2p(0.0, -0.75), DOWN, buff=0.14)
        xL_lab = self.make_math("L", color=self.ink()).next_to(ax.c2p(1.0, -0.75), DOWN, buff=0.14)
        zero_line = DashedLine(ax.c2p(0.0, 0.0), ax.c2p(1.0, 0.0), color=self.ink(), stroke_width=1.4, stroke_opacity=0.45)
        u_curve = ax.plot(bar_exact, x_range=[0.0, 1.0], color=self.accent(), stroke_width=4.2)

        # Beat 0: Headline + smooth bar curve u(x) on [0, L]
        self.play_for_beat(0, FadeIn(headline), FadeIn(x0_lab), FadeIn(xL_lab), FadeIn(zero_line), Create(u_curve), frac=1.00)

        # Beat 1: Strong law -u''(x) = f(x)
        eq_strong = MathTex(r"-u''(x) = f(x)", font_size=40, color=self.ink()).move_to([4.10, 1.48, 0.0])
        self.play_for_beat(1, Write(eq_strong), frac=1.00)

        # Beat 2: Indicate u(x) height & bend
        self.play_for_beat(2, Indicate(u_curve, color=self.accent()), frac=1.00)

        # Beat 3: Residual R(x) = -u''(x) - f(x)
        eq_res = MathTex(r"R(x) = -u''(x) - f(x)", font_size=36, color=self.accent_alt()).move_to([4.10, 0.65, 0.0])
        self.play_for_beat(3, Write(eq_res), frac=1.00)

        # Beat 4: Exact solution has R = 0 everywhere
        eq_zero = MathTex(r"R(x) \equiv 0", font_size=38, color=self.highlight()).move_to([4.10, -0.22, 0.0])
        self.play_for_beat(4, Write(eq_zero), frac=1.00)

        # Beat 5: Weighted integral + test function v_1(x) = sin(pi x)
        eq_weak = MathTex(r"\int_0^L R(x)\, v(x)\, dx = 0", font_size=40, color=self.ink()).to_edge(DOWN, buff=0.36)
        v1_curve = ax.plot(lambda x: 0.90 * math.sin(math.pi * x), x_range=[0.0, 1.0], color=self.highlight(), stroke_width=3.6)
        leg_v = _legend_entry(self, "Test v(x)", self.highlight()).move_to([3.95, -1.78, 0.0])
        self.play_for_beat(5, FadeOut(u_curve), Write(eq_weak), Create(v1_curve), FadeIn(leg_v), frac=1.00)

        # Beat 6: Wavy nonzero residual R(x) = 0.65 sin(2 pi x) with equal + and - lobes!
        r_wave = ax.plot(lambda x: 0.62 * math.sin(2.0 * math.pi * x), x_range=[0.0, 1.0], color=self.accent_alt(), stroke_width=3.8)
        leg_r = _legend_entry(self, "Error R(x)", self.accent_alt()).next_to(leg_v, UP, buff=0.28, aligned_edge=LEFT)
        self.play_for_beat(6, Create(r_wave), FadeIn(leg_r), FadeOut(eq_zero), frac=1.00)

        # Beat 7: Shade R(x)*v1(x) lobes (+ left cyan, - right coral) cancelling to 0!
        xs_l = np.linspace(0.0, 0.5, 40)
        xs_r = np.linspace(0.5, 1.0, 40)
        pts_l = [ax.c2p(0.0, 0.0)] + [ax.c2p(x, 0.62 * math.sin(2.0 * math.pi * x) * math.sin(math.pi * x)) for x in xs_l] + [ax.c2p(0.5, 0.0)]
        pts_r = [ax.c2p(0.5, 0.0)] + [ax.c2p(x, 0.62 * math.sin(2.0 * math.pi * x) * math.sin(math.pi * x)) for x in xs_r] + [ax.c2p(1.0, 0.0)]
        lobe_pos = Polygon(*pts_l, fill_color=self.accent(), fill_opacity=0.45, stroke_width=0.0)
        lobe_neg = Polygon(*pts_r, fill_color=self.accent_alt(), fill_opacity=0.45, stroke_width=0.0)
        cancel_tag = MathTex(r"\int R\,v_1\,dx = 0", font_size=36, color=self.accent_alt()).move_to([4.10, -0.22, 0.0])
        self.play_for_beat(7, FadeIn(lobe_pos), FadeIn(lobe_neg), Write(cancel_tag), frac=1.00)

        # Beat 8: Switch to v_2(x) = sin(2 pi x) -> product R*v2 > 0 everywhere! Catching the error!
        v2_curve = ax.plot(lambda x: 0.72 * math.sin(2.0 * math.pi * x), x_range=[0.0, 1.0], color=self.highlight(), stroke_width=3.6)
        xs_all = np.linspace(0.0, 1.0, 80)
        pts_all = [ax.c2p(0.0, 0.0)] + [ax.c2p(x, 0.58 * (math.sin(2.0 * math.pi * x) ** 2)) for x in xs_all] + [ax.c2p(1.0, 0.0)]
        lobe_caught = Polygon(*pts_all, fill_color=self.accent(), fill_opacity=0.50, stroke_width=0.0)
        forall_tag = MathTex(r"\forall\, v \in V", font_size=38, color=self.highlight()).next_to(eq_weak, RIGHT, buff=0.35)
        caught_tag = MathTex(r"\int R\,v_2\,dx > 0", font_size=36, color=self.accent()).move_to([4.10, -0.22, 0.0])
        self.play_for_beat(
            8,
            Transform(v1_curve, v2_curve),
            FadeOut(lobe_pos), FadeOut(lobe_neg), FadeIn(lobe_caught),
            Transform(cancel_tag, caught_tag), Write(forall_tag),
            frac=1.00)

        # Beat 9: Collapse R(x) smoothly down to 0 line
        flat_r = ax.plot(lambda x: 0.0, x_range=[0.0, 1.0], color=self.accent(), stroke_width=4.0)
        self.play_for_beat(9, Transform(r_wave, flat_r), FadeOut(lobe_caught), FadeOut(v1_curve), frac=1.00)

        # Beat 10: Bridge cleanly into s03 (integration by parts)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(eq_strong), FadeOut(eq_res), FadeOut(cancel_tag),
            FadeOut(leg_v), FadeOut(leg_r), FadeOut(eq_weak), FadeOut(forall_tag),
            FadeOut(r_wave), FadeOut(zero_line), FadeOut(x0_lab), FadeOut(xL_lab), FadeOut(framed_ax))


# ---------------------------------------------------------------------------
# Scene 03: Integration by Parts & Weak Slopes in H^1 (12 beats)
# ---------------------------------------------------------------------------

class IntegrationByPartsScene(SciVidScene):
    scene_id = "s03_integration_by_parts"
    default_duration_s = 82.0

    def construct(self):
        from manim import (
            Axes, Create, DOWN, FadeIn, FadeOut, Indicate, LEFT, MathTex,
            RIGHT, Transform, UP, VGroup, Write)

        headline = self.make_text("Sharing slopes lets cornered shapes work")
        headline.to_edge(UP, buff=0.38)

        # Beat 0: Starting weighted residual with conductivity k
        eq_start = MathTex(r"\int_0^L \bigl(-(k\,u')' - f\bigr)\, v\, dx = 0", font_size=40, color=self.ink())
        eq_start.move_to([0.0, 1.65, 0.0])
        self.play_for_beat(0, FadeIn(headline), Write(eq_start), frac=1.00)

        # Beat 1: Highlight heavy 2nd derivative on u vs 0 on v
        self.play_for_beat(1, Indicate(eq_start, color=self.accent_alt()), frac=1.00)

        # Beat 2: Integration by parts -> symmetric left side int k u' v' dx
        eq_lhs = MathTex(r"\int_0^L k\, u'(x)\, v'(x)\, dx", font_size=36, color=self.accent())
        eq_p0 = MathTex(r"\int_0^L k\, u'(x)\, v'(x)\, dx", font_size=36, color=self.accent())
        eq_p1 = MathTex(r"=", font_size=36, color=self.ink())
        eq_p2 = MathTex(r"\int_0^L f(x)\, v(x)\, dx", font_size=36, color=self.ink())
        eq_p3 = MathTex(r"+ \bigl[k\, u'\, v\bigr]_0^L", font_size=36, color=self.highlight())
        eq_full = VGroup(eq_p0, eq_p1, eq_p2, eq_p3).arrange(RIGHT, buff=0.26)
        eq_full.to_edge(DOWN, buff=0.34)
        eq_lhs.move_to(eq_full[0].get_center())
        self.play_for_beat(2, FadeOut(eq_start), Write(eq_lhs), frac=1.00)

        # Beat 3: Reveal full weak form with load integral and boundary flux term
        self.play_for_beat(3, FadeOut(eq_lhs), FadeIn(eq_full[0]), Write(eq_full[1]), Write(eq_full[2]), Write(eq_full[3]), frac=1.00)

        # Beat 4: Build 3 clean framed panels (u(x) tent, u'(x) slope step, u''(x) spike!)
        ax_u = Axes(x_range=[0.0, 1.0, 0.5], y_range=[-0.1, 1.0, 0.5], x_length=3.3, y_length=2.8,
                    axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}).move_to([-4.25, 0.35, 0.0])
        ax_du = Axes(x_range=[0.0, 1.0, 0.5], y_range=[-2.0, 2.0, 1.0], x_length=3.3, y_length=2.8,
                     axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}).move_to([-0.20, 0.35, 0.0])
        ax_d2 = Axes(x_range=[0.0, 1.0, 0.5], y_range=[-40.0, 6.0, 20.0], x_length=3.3, y_length=2.8,
                     axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}).move_to([3.85, 0.35, 0.0])

        fr_u = _frame_axes(self, ax_u, (0.0, 1.0), (-0.1, 1.0), 1.9)
        fr_du = _frame_axes(self, ax_du, (0.0, 1.0), (-2.0, 2.0), 1.9)
        fr_d2 = _frame_axes(self, ax_d2, (0.0, 1.0), (-40.0, 6.0), 1.9)

        lab_u = self.make_math("u(x)", color=self.highlight()).next_to(fr_u, UP, buff=0.14)
        lab_du = self.make_math("u'(x)", color=self.accent()).next_to(fr_du, UP, buff=0.14)
        lab_d2 = self.make_math("u''(x)", color=self.accent_alt()).next_to(fr_d2, UP, buff=0.14)

        def kink_curves(eps):
            cu = ax_u.plot(lambda x: smoothed_kink(x, eps=eps)[0], x_range=[0.0, 1.0], color=self.highlight(), stroke_width=3.8)
            cdu = ax_du.plot(lambda x: smoothed_kink(x, eps=eps)[1], x_range=[0.0, 1.0], color=self.accent(), stroke_width=3.8)
            cd2 = ax_d2.plot(lambda x: max(-39.5, smoothed_kink(x, eps=eps)[2]), x_range=[0.0, 1.0], color=self.accent_alt(), stroke_width=3.8)
            return cu, cdu, cd2

        cu0, cdu0, cd20 = kink_curves(0.14)
        self.play_for_beat(
            4,
            FadeIn(fr_u), FadeIn(fr_du), FadeIn(fr_d2),
            FadeIn(lab_u), FadeIn(lab_du), FadeIn(lab_d2),
            Create(cu0), Create(cdu0), Create(cd20),
            frac=1.00)

        # Beat 5: Tighten bend eps: 0.14 -> 0.055
        cu1, cdu1, cd21 = kink_curves(0.055)
        self.play_for_beat(5, Transform(cu0, cu1), Transform(cdu0, cdu1), Transform(cd20, cd21), frac=1.00)

        # Beat 6: Tighten bend eps: 0.055 -> 0.018 -> u'' spikes off the bottom!
        cu2, cdu2, cd22 = kink_curves(0.018)
        spike_tag = MathTex(r"|u''| \to \infty", font_size=32, color=self.accent_alt()).move_to(ax_d2.c2p(0.24, -22.0))
        self.play_for_beat(6, Transform(cu0, cu2), Transform(cdu0, cdu2), Transform(cd20, cd22), FadeIn(spike_tag), frac=1.00)

        # Beat 7: Meanwhile u'(x) stays a calm bounded step with finite energy!
        calm_tag = MathTex(r"\int (u')^2 dx < \infty", font_size=30, color=self.accent()).next_to(fr_du, DOWN, buff=0.14)
        self.play_for_beat(7, Indicate(cdu0, color=self.accent()), FadeIn(calm_tag), frac=1.00)

        # Beat 8: Sobolev energy space H^1(0, L)
        h1_tag = MathTex(r"u \in H^1(0, L)", font_size=34, color=self.highlight()).next_to(fr_u, DOWN, buff=0.14)
        self.play_for_beat(8, FadeIn(h1_tag), frac=0.55)
        self.play_for_beat(8, Indicate(h1_tag, color=self.highlight()), frac=1.00)

        # Beat 9: Symmetric energy form a(u, v) = a(v, u)
        sym_tag = MathTex(r"a(u, v) = a(v, u)", font_size=32, color=self.accent()).next_to(fr_d2, DOWN, buff=0.14)
        self.play_for_beat(9, FadeIn(sym_tag), Indicate(eq_full[0], color=self.accent(), scale_factor=1.06), frac=1.00)

        # Beat 10: Highlight legal sharp tent inside H^1
        self.play_for_beat(10, Indicate(cu0, color=self.highlight()), frac=1.00)

        # Beat 11: Clean bridge into s04_hat_functions
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(eq_full),
            FadeOut(fr_u), FadeOut(fr_du), FadeOut(fr_d2),
            FadeOut(lab_u), FadeOut(lab_du), FadeOut(lab_d2),
            FadeOut(cu0), FadeOut(cdu0), FadeOut(cd20),
            FadeOut(spike_tag), FadeOut(calm_tag), FadeOut(h1_tag), FadeOut(sym_tag))


# ---------------------------------------------------------------------------
# Scene 04: Piecewise Hat Functions & Kronecker Delta (11 beats)
# ---------------------------------------------------------------------------

class HatFunctionsScene(SciVidScene):
    scene_id = "s04_hat_functions"
    default_duration_s = 76.0

    def construct(self):
        from manim import (
            Create, DashedVMobject, Dot, DOWN, FadeIn, FadeOut, Indicate,
            LEFT, Line, ManimColor, MathTex, Polygon, RIGHT, UP, VGroup, Write)

        ax, _, framed_ax = _make_bar_axes(self, center=(-2.10, -0.05, 0.0), x_len=7.2, y_len=3.9, y_range=(-0.10, 1.38, 0.5))
        headline = self.make_text("Simple small hats build any curve")
        headline.to_edge(UP, buff=0.38)

        n_el = 5
        xs = np.linspace(0.0, 1.0, n_el + 1)
        node_dots = VGroup(*[Dot(ax.c2p(x, 0.0), radius=0.075, color=self.ink()) for x in xs])
        node_labs = VGroup(
            self.make_math("x_0", color=self.ink()).next_to(ax.c2p(0.0, -0.10), DOWN, buff=0.14),
            self.make_math("x_i", color=self.highlight()).next_to(ax.c2p(xs[2], -0.10), DOWN, buff=0.14),
            self.make_math("x_N", color=self.ink()).next_to(ax.c2p(1.0, -0.10), DOWN, buff=0.14),
        )

        # Beat 0: Framed bar divided into N=5 pieces with nodes
        self.play_for_beat(0, FadeIn(headline), FadeIn(framed_ax), FadeIn(node_dots), FadeIn(node_labs), frac=1.00)

        # Helper to draw hat phi_i scaled by weight w
        def make_hat(idx, weight=1.0, color=None, stroke_width=4.0):
            pts = []
            for k, xv in enumerate(xs):
                yv = weight if k == idx else 0.0
                pts.append(ax.c2p(xv, yv))
            segs = VGroup(*[Line(pts[k], pts[k + 1], color=color, stroke_width=stroke_width) for k in range(len(pts) - 1)])
            return segs

        hat2 = make_hat(2, 1.0, self.highlight(), 4.6)
        phi_tag = self.make_math(r"\phi_i(x)", color=self.highlight()).move_to(ax.c2p(xs[2] + 0.12, 1.08))

        # Beat 1: Highlight hat phi_i rising linearly to 1 at node i
        self.play_for_beat(1, Create(hat2), FadeIn(phi_tag), frac=1.00)

        # Beat 2: Emphasize flat zero tails past two touching elements
        tail_r = Line(ax.c2p(xs[3], 0.0), ax.c2p(1.0, 0.0), color=self.accent_alt(), stroke_width=5.0)
        self.play_for_beat(2, Indicate(tail_r, color=self.accent_alt()), frac=0.55)
        self.play_for_beat(2, FadeOut(tail_r), frac=1.00)

        # Beat 3: Kronecker delta rule phi_i(x_j) = delta_ij
        eq_kron = MathTex(r"\phi_i(x_j) = \delta_{ij}", font_size=40, color=self.highlight()).move_to([4.05, 0.95, 0.0])
        self.play_for_beat(3, Write(eq_kron), frac=1.00)

        # Beat 4: Scale all interior hats by nodal values u_i and write sum formula
        u_vals = [bar_exact(x) for x in xs]
        scaled_hats = VGroup()
        hat_colors = [self.accent(), self.highlight(), self.accent(), self.accent_alt()]
        for idx, col in zip((1, 2, 3, 4), hat_colors):
            scaled_hats.add(make_hat(idx, u_vals[idx], col, 2.8))
        eq_sum = MathTex(r"u_h(x) = \sum_{i=0}^{N} u_i\, \phi_i(x)", font_size=40, color=self.ink()).to_edge(DOWN, buff=0.34)
        self.play_for_beat(4, FadeOut(hat2), FadeOut(phi_tag), FadeIn(scaled_hats), Write(eq_sum), frac=1.00)

        # Beat 5: Place glowing node dots (x_i, u_i) at hat peaks
        peak_dots = VGroup(*[Dot(ax.c2p(xs[k], u_vals[k]), radius=0.088, color=self.highlight()) for k in range(n_el + 1)])
        self.play_for_beat(5, FadeIn(peak_dots), frac=1.00)

        # Beat 6: Connect straight segments u_h(x) hugging dashed exact curve u(x)
        exact_c = DashedVMobject(ax.plot(bar_exact, x_range=[0.0, 1.0], color=self.ink(), stroke_width=2.6), num_dashes=32)
        uh_segs = VGroup(*[
            Line(ax.c2p(xs[k], u_vals[k]), ax.c2p(xs[k + 1], u_vals[k + 1]), color=self.accent(), stroke_width=4.6)
            for k in range(n_el)
        ])
        leg_u = _legend_entry(self, "Exact curve", self.ink()).move_to([3.95, -0.05, 0.0])
        leg_uh = _legend_entry(self, "FEM hat sum", self.accent()).next_to(leg_u, DOWN, buff=0.26, aligned_edge=LEFT)
        self.play_for_beat(6, Create(exact_c), Create(uh_segs), FadeIn(leg_u), FadeIn(leg_uh), frac=1.00)

        # Beat 7: Continuous pieces live safely in H^1
        h1_ok = MathTex(r"u_h \in H^1(0, L)", font_size=36, color=self.accent()).move_to([4.05, -1.30, 0.0])
        self.play_for_beat(7, Write(h1_ok), frac=1.00)

        # Beat 8: Highlight local overlap of phi_2 with ONLY neighbors phi_1 and phi_3
        ov_l = Polygon(ax.c2p(xs[1], 0.0), ax.c2p(0.5 * (xs[1] + xs[2]), 0.5), ax.c2p(xs[2], 0.0),
                       fill_color=self.highlight(), fill_opacity=0.45, stroke_width=0.0)
        ov_r = Polygon(ax.c2p(xs[2], 0.0), ax.c2p(0.5 * (xs[2] + xs[3]), 0.5), ax.c2p(xs[3], 0.0),
                       fill_color=self.highlight(), fill_opacity=0.45, stroke_width=0.0)
        hat1_u = make_hat(1, 1.0, self.accent(), 3.6)
        hat2_u = make_hat(2, 1.0, self.highlight(), 4.2)
        hat3_u = make_hat(3, 1.0, self.accent(), 3.6)
        self.play_for_beat(
            8,
            FadeOut(scaled_hats), FadeOut(uh_segs), FadeOut(exact_c), FadeOut(peak_dots),
            FadeIn(hat1_u), FadeIn(hat2_u), FadeIn(hat3_u), FadeIn(ov_l), FadeIn(ov_r),
            frac=1.00)

        # Beat 9: Faraway hat phi_4 never meets phi_1 -> zero overlap!
        hat4_u = make_hat(4, 1.0, self.accent_alt(), 3.6)
        zero_ov = MathTex(r"a(\phi_1, \phi_4) = 0", font_size=36, color=self.accent_alt()).move_to([4.05, 0.95, 0.0])
        self.play_for_beat(9, FadeOut(eq_kron), FadeIn(hat4_u), Write(zero_ov), frac=1.00)

        # Beat 10: Bridge cleanly into s05_galerkin_projection
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(framed_ax), FadeOut(node_dots), FadeOut(node_labs),
            FadeOut(hat1_u), FadeOut(hat2_u), FadeOut(hat3_u), FadeOut(hat4_u),
            FadeOut(ov_l), FadeOut(ov_r), FadeOut(eq_sum), FadeOut(leg_u), FadeOut(leg_uh),
            FadeOut(h1_ok), FadeOut(zero_ov))


# ---------------------------------------------------------------------------
# Scene 05: Galerkin Projection & Right-Angle Energy Orthogonality (12 beats)
# ---------------------------------------------------------------------------

class GalerkinProjectionScene(SciVidScene):
    scene_id = "s05_galerkin_projection"
    default_duration_s = 78.0

    def construct(self):
        from manim import (
            Arrow, Create, DashedLine, DOWN, FadeIn, FadeOut, Indicate,
            LEFT, Line, ManimColor, MathTex, Polygon, RIGHT, UP, VGroup, Write)

        headline = self.make_text("Galerkin turns weak energy into Ku equals f")
        headline.to_edge(UP, buff=0.38)

        # Tilted plane V_h representing hat subspace on the left
        floor = Polygon(
            [-5.6, -1.55, 0.0], [-0.4, -1.55, 0.0], [0.8, 0.35, 0.0], [-4.4, 0.35, 0.0],
            fill_color=ManimColor("#1B263B"), fill_opacity=0.88,
            stroke_color=self.accent(), stroke_width=2.4)
        vh_lab = MathTex(r"V_h = \mathrm{span}\{\phi_1, \dots, \phi_n\}", font_size=32, color=self.accent())
        vh_lab.move_to([-2.40, -1.98, 0.0])

        # Beat 0: Headline + hat space V_h floor
        self.play_for_beat(0, FadeIn(headline), FadeIn(floor), FadeIn(vh_lab), frac=1.00)

        # Beat 1: Choose both u_h and v_h in V_h
        pick_eq = MathTex(r"u_h,\; v_h \in V_h", font_size=38, color=self.highlight()).move_to([3.75, 1.85, 0.0])
        self.play_for_beat(1, Write(pick_eq), frac=1.00)

        # Beat 2: Weak energy form a(u_h, v_h)
        eq_gal = MathTex(r"a(u_h, v_h)", r"=", r"\ell(v_h)", font_size=40, color=self.ink()).move_to([3.75, 0.95, 0.0])
        eq_gal[0].set_color(self.accent())
        eq_gal[2].set_color(self.highlight())
        self.play_for_beat(2, Write(eq_gal[0]), frac=1.00)

        # Beat 3: Complete load rule l(v_h)
        self.play_for_beat(3, Write(eq_gal[1]), Write(eq_gal[2]), frac=1.00)

        # Beat 4: Matrix system K u = f
        eq_ku = MathTex(r"\mathbf{K}\mathbf{u} = \mathbf{f}", font_size=46, color=self.highlight()).move_to([3.75, -0.05, 0.0])
        self.play_for_beat(4, Write(eq_ku), frac=0.55)
        self.play_for_beat(4, Indicate(eq_ku, color=self.highlight()), frac=1.00)

        # Beat 5: Entries K_ij and f_i
        eq_ent = MathTex(r"K_{ij} = a(\phi_j, \phi_i), \quad f_i = \ell(\phi_i)", font_size=30, color=self.ink()).move_to([3.75, -0.95, 0.0])
        self.play_for_beat(5, Write(eq_ent), frac=1.00)

        # Beat 6: Symmetry & positive definite badge
        eq_sym = MathTex(r"\mathbf{K}^T = \mathbf{K} \succ 0", font_size=34, color=self.accent()).move_to([3.75, -1.72, 0.0])
        self.play_for_beat(6, Write(eq_sym), frac=1.00)

        # Beat 7: Exact vector u rising above the floor V_h
        orig = np.array([-4.15, -0.95, 0.0])
        tip_uh = np.array([-0.95, -0.40, 0.0])
        tip_u = np.array([-0.95, 1.95, 0.0])
        arr_u = Arrow(orig, tip_u, buff=0.0, color=self.ink(), stroke_width=4.6)
        lab_u = self.make_math("u", color=self.ink()).next_to(arr_u.get_center(), UP + LEFT, buff=0.10)
        self.play_for_beat(7, Create(arr_u), FadeIn(lab_u), frac=1.00)

        # Beat 8: Galerkin orthogonality equation at bottom
        eq_orth = MathTex(r"a(u - u_h,\; v_h) = 0 \quad (\forall\, v_h \in V_h)", font_size=38, color=self.highlight()).to_edge(DOWN, buff=0.32)
        self.play_for_beat(8, Write(eq_orth), frac=1.00)

        # Beat 9: Drop perpendicular error arrow e = u - u_h straight down onto u_h with 90-deg square!
        arr_uh = Arrow(orig, tip_uh, buff=0.0, color=self.accent(), stroke_width=4.6)
        lab_uh = self.make_math("u_h", color=self.accent()).next_to(arr_uh.get_center(), DOWN, buff=0.14)
        err_line = DashedLine(tip_uh, tip_u, color=self.accent_alt(), stroke_width=4.2, dash_length=0.12)
        lab_e = MathTex(r"e = u - u_h", font_size=34, color=self.accent_alt()).next_to(err_line, RIGHT, buff=0.16)
        # Right-angle square aligned with floor tangent direction (u_h -> orig) and vertical +y
        d_floor = (orig - tip_uh) / np.linalg.norm(orig - tip_uh) * 0.28
        d_up = np.array([0.0, 0.28, 0.0])
        rt_sq = VGroup(
            Line(tip_uh + d_floor, tip_uh + d_floor + d_up, color=self.highlight(), stroke_width=2.6),
            Line(tip_uh + d_up, tip_uh + d_floor + d_up, color=self.highlight(), stroke_width=2.6),
        )
        self.play_for_beat(9, Create(arr_uh), FadeIn(lab_uh), Create(err_line), FadeIn(lab_e), FadeIn(rt_sq), frac=1.00)

        # Beat 10: Pythagorean energy split
        pyth = MathTex(r"\|u\|_E^2 = \|u_h\|_E^2 + \|u - u_h\|_E^2", font_size=34, color=self.accent()).move_to([3.75, -0.05, 0.0])
        self.play_for_beat(10, FadeOut(eq_ku), FadeOut(eq_ent), FadeOut(eq_sym), Write(pyth), Indicate(rt_sq, color=self.highlight()), frac=1.00)

        # Beat 11: Clean fadeout into Part II (Reference Element Map)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(floor), FadeOut(vh_lab),
            FadeOut(arr_u), FadeOut(lab_u), FadeOut(arr_uh), FadeOut(lab_uh),
            FadeOut(err_line), FadeOut(lab_e), FadeOut(rt_sq),
            FadeOut(pick_eq), FadeOut(eq_gal), FadeOut(pyth), FadeOut(eq_orth))
