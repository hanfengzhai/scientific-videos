"""Part I Manim scenes (s01 through s04): 3D Three Lenses, Shared Model BVP, FDM Stencils & FVM Balance."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from cmp_solvers import (
    _frame_axes,
    _heat_hex,
    _legend_entry,
    _make_bar_axes,
    _make_cube_wireframe,
    curved_hole_geometry_comparison,
    eval_exact_1d,
    solve_fdm_1d,
    solve_fvm_1d,
)


# ---------------------------------------------------------------------------
# Scene 01: 3D Curved Plate With Hole -> FDM Points, FVM Boxes & FEM Triangles (13 beats)
# ---------------------------------------------------------------------------

class ThreeLenses3DScene(SciVid3DScene):
    scene_id = "s01_three_lenses_3d"
    default_duration_s = 90.0

    def construct(self):
        from manim import (
            DEGREES, Dot3D, DOWN, FadeIn, FadeOut,
            Indicate, ManimColor, MathTex, Polygon,
            RoundedRectangle, UP, UpdateFromAlphaFunc, VGroup, ValueTracker)

        self.set_camera_orientation(phi=56 * DEGREES, theta=-58 * DEGREES)

        headline = self.make_text("Three methods split one shape differently")
        headline.to_edge(UP, buff=0.38)
        self.add_fixed_in_frame_mobjects(headline)
        headline.set_opacity(0.0)

        # Start 1:1:1 wireframe cube centered at origin; shift left cleanly when method cards enter
        cx, cy, cz = 0.0, 0.0, 0.0
        side = 3.20
        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.15)
        scale = 0.44 * side
        z_bot = cz - 0.18
        z_top = cz + 0.14
        comp = curved_hole_geometry_comparison(res=8, hole_r=0.46)

        def plate_temp(x, y):
            r = math.hypot(x, y)
            ang = math.atan2(y, x)
            val = 0.50 + 0.34 * math.exp(-1.6 * max(0.0, r - 0.46)) * (0.65 + 0.35 * math.cos(2.0 * ang - 0.6))
            return max(0.08, min(0.96, val))

        def build_smooth_plate():
            grp = VGroup()
            nodes = comp["fem"]["nodes"]
            for tri in comp["fem"]["tris"]:
                pts = []
                avg = 0.0
                for nid in tri:
                    x, y = nodes[nid]
                    t_v = plate_temp(x, y)
                    avg += t_v / 3.0
                    pts.append(np.array([cx + x * scale, cy + y * scale, z_bot + 0.32 * t_v]))
                poly = Polygon(
                    pts[0], pts[1], pts[2],
                    fill_color=ManimColor(_heat_hex(avg)), fill_opacity=0.90,
                    stroke_color=ManimColor("#101722"), stroke_width=0.35, stroke_opacity=0.25)
                poly.set_shade_in_3d(False)
                grp.add(poly)
            return grp

        def build_fdm_points():
            grp = VGroup()
            n_g = 9
            h_g = 2.0 / (n_g - 1)
            for j in range(n_g):
                for i in range(n_g):
                    x = -1.0 + i * h_g
                    y = -1.0 + j * h_g
                    if x * x + y * y < 0.46 * 0.46:
                        continue
                    t_v = plate_temp(x, y)
                    pt = np.array([cx + x * scale, cy + y * scale, z_top + 0.30 * t_v])
                    dot = Dot3D(point=pt, radius=0.060, color=self.highlight(), resolution=(3, 4))
                    dot.set_shade_in_3d(False)
                    grp.add(dot)
            return grp

        def build_fvm_boxes():
            grp = VGroup()
            for poly_info in comp["fvm"]["polys"]:
                verts = poly_info["verts"]
                cx_p = sum(v[0] for v in verts) / len(verts)
                cy_p = sum(v[1] for v in verts) / len(verts)
                t_v = plate_temp(cx_p, cy_p)
                z_cap = z_bot + 0.42 * t_v
                top_pts = [np.array([cx + v[0] * scale, cy + v[1] * scale, z_cap]) for v in verts]
                cap = Polygon(
                    *top_pts,
                    fill_color=ManimColor("#58C4DD") if poly_info["is_cut"] else ManimColor("#2E7D96"),
                    fill_opacity=0.80 if poly_info["is_cut"] else 0.62,
                    stroke_color=ManimColor("#D8F3FA"), stroke_width=1.35)
                cap.set_shade_in_3d(False)
                grp.add(cap)
            return grp

        def build_fem_triangles():
            grp = VGroup()
            nodes = comp["fem"]["nodes"]
            for tri in comp["fem"]["tris"]:
                pts = []
                avg = 0.0
                for nid in tri:
                    x, y = nodes[nid]
                    t_v = plate_temp(x, y)
                    avg += t_v / 3.0
                    pts.append(np.array([cx + x * scale, cy + y * scale, z_bot + 0.36 * t_v]))
                poly = Polygon(
                    pts[0], pts[1], pts[2],
                    fill_color=ManimColor("#FC6255"), fill_opacity=0.28 + 0.42 * avg,
                    stroke_color=ManimColor("#FFE4E0"), stroke_width=1.20)
                poly.set_shade_in_3d(False)
                grp.add(poly)
            return grp

        def capture_opacity_targets(grp):
            return [
                (m, float(m.get_fill_opacity()), float(m.get_stroke_opacity()))
                for m in grp.family_members_with_points()
            ]

        def apply_opacity_scale(targets, alpha):
            a = max(0.0, min(1.0, float(alpha)))
            for m, f0, s0 in targets:
                m.set_fill(opacity=a * f0)
                m.set_stroke(opacity=a * s0)

        def fade_overlay_anim(grp, targets, start_a, end_a):
            return UpdateFromAlphaFunc(
                grp,
                lambda _m, alpha: apply_opacity_scale(targets, start_a + (end_a - start_a) * alpha),
                suspend_mobject_updating=False,
            )

        plate_base = build_smooth_plate()
        fdm_overlay = build_fdm_points()
        fvm_overlay = build_fvm_boxes()
        fem_overlay = build_fem_triangles()
        fdm_targets = capture_opacity_targets(fdm_overlay)
        fvm_targets = capture_opacity_targets(fvm_overlay)
        fem_targets = capture_opacity_targets(fem_overlay)

        # Right-side 2D fixed HUD badges (clean, spacious, zero overlap)
        def make_lens_card(name_str, sub_str, col, y_pos):
            box = RoundedRectangle(
                corner_radius=0.12, width=3.95, height=1.08,
                fill_color=ManimColor("#161D2B"), fill_opacity=0.92,
                stroke_color=col, stroke_width=2.2).move_to([4.10, y_pos, 0.0])
            t1 = self.make_text(name_str, color=col).scale(0.84).move_to([4.10, y_pos + 0.22, 0.0])
            t2 = self.make_text(sub_str, color=self.ink()).scale(0.68).move_to([4.10, y_pos - 0.22, 0.0])
            grp = VGroup(box, t1, t2)
            self.add_fixed_in_frame_mobjects(grp)
            grp.set_opacity(0.0)
            return grp

        card_fdm = make_lens_card("FDM", "Grid points", self.highlight(), 1.55)
        card_fvm = make_lens_card("FVM", "Control boxes", self.accent(), 0.15)
        card_fem = make_lens_card("FEM", "Fitted triangles", self.accent_alt(), -1.25)

        eq_pde = MathTex(
            r"-", r"\nabla \cdot", r"(", r"k", r"\,", r"\nabla", r"u", r") =", r"f",
            font_size=42, color=self.ink()).to_edge(DOWN, buff=0.34)
        eq_pde[1].set_color(self.accent())
        eq_pde[3].set_color(self.highlight())
        eq_pde[5].set_color(self.accent())
        eq_pde[6].set_color(self.accent_alt())
        eq_pde[8].set_color(self.highlight())
        self.add_fixed_in_frame_mobjects(eq_pde)
        eq_pde.set_opacity(0.0)

        # Track pure screen-left offset in rotating camera coordinates so cube never drifts into right cards
        shift_tracker = ValueTracker(0.0)
        self.add(shift_tracker)
        cur_offset = [np.zeros(3)]
        tracked_3d = [cube, plate_base]

        def sync_screen_left(_dt):
            s = float(shift_tracker.get_value())
            th = float(self.camera.get_theta())
            target = np.array([s * math.sin(th), -s * math.cos(th), 0.0])
            delta = target - cur_offset[0]
            if float(np.linalg.norm(delta)) > 1e-9:
                for mobj in tracked_3d:
                    mobj.shift(delta)
                cur_offset[0] = target

        # Beat 0: Centered 3D curved metal plate with circular center hole -> start continuous ambient orbit
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(cube), FadeIn(plate_base), total_beats=13, frac=0.45)
        for mobj in (cube, plate_base, fdm_overlay, fvm_overlay, fem_overlay):
            mobj.add_updater(lambda _m: None)
        self.begin_ambient_camera_rotation(rate=0.055)
        self.add_updater(sync_screen_left)
        self.play_for_beat(0, total_beats=13, frac=1.00)

        # Beat 1: Reveal governing PDE -div(k grad u) = f while 3D cube orbits continuously at center
        self.play_for_beat(1, eq_pde.animate.set_opacity(1.0), total_beats=13, frac=1.00)

        # Beat 2: Synchronized highlights on u, k, and f as each term is explained
        self.play_for_beat(
            2, Indicate(eq_pde[6], color=ManimColor("#FFFFFF"), scale_factor=1.38),
            total_beats=13, frac=0.34, max_anim_s=1.20)
        self.play_for_beat(
            2, Indicate(eq_pde[3], color=ManimColor("#FFFFFF"), scale_factor=1.38),
            total_beats=13, frac=0.68, max_anim_s=1.20)
        self.play_for_beat(
            2, Indicate(eq_pde[8], color=ManimColor("#FFFFFF"), scale_factor=1.38),
            total_beats=13, frac=1.00, max_anim_s=1.20)

        # Beat 3: Synchronized highlights on gradient nabla and divergence nabla dot
        self.play_for_beat(
            3, Indicate(eq_pde[5], color=ManimColor("#FFFFFF"), scale_factor=1.38),
            total_beats=13, frac=0.45, max_anim_s=1.20)
        self.play_for_beat(
            3, Indicate(eq_pde[1], color=ManimColor("#FFFFFF"), scale_factor=1.38),
            total_beats=13, frac=1.00, max_anim_s=1.20)

        # Beat 4: Lens 1 - smoothly shift 3D cube left as FDM grid points and first card enter
        apply_opacity_scale(fdm_targets, 0.0)
        fdm_overlay.shift(cur_offset[0])
        self.add(fdm_overlay)
        tracked_3d.append(fdm_overlay)
        self.play_for_beat(
            4,
            shift_tracker.animate.set_value(1.55),
            fade_overlay_anim(fdm_overlay, fdm_targets, 0.0, 1.0),
            card_fdm.animate.set_opacity(1.0),
            total_beats=13, frac=1.00)

        # Beat 5: Continuous ambient orbit highlighting point stencil view
        self.play_for_beat(5, total_beats=13, frac=1.00)

        # Beat 6: Lens 2 - FVM control volume boxes
        apply_opacity_scale(fvm_targets, 0.0)
        fvm_overlay.shift(cur_offset[0])
        self.add(fvm_overlay)
        tracked_3d.append(fvm_overlay)
        self.play_for_beat(
            6,
            fade_overlay_anim(fdm_overlay, fdm_targets, 1.0, 0.0),
            fade_overlay_anim(fvm_overlay, fvm_targets, 0.0, 1.0),
            card_fdm.animate.set_opacity(0.45), card_fvm.animate.set_opacity(1.0),
            total_beats=13, frac=1.00)
        tracked_3d.remove(fdm_overlay)
        self.remove(fdm_overlay)

        # Beat 7: Continuous ambient orbit showing shared FVM cell walls
        self.play_for_beat(7, total_beats=13, frac=1.00)

        # Beat 8: Lens 3 - FEM body-fitted triangles hugging the hole
        apply_opacity_scale(fem_targets, 0.0)
        fem_overlay.shift(cur_offset[0])
        self.add(fem_overlay)
        tracked_3d.append(fem_overlay)
        self.play_for_beat(
            8,
            fade_overlay_anim(fvm_overlay, fvm_targets, 1.0, 0.0),
            fade_overlay_anim(fem_overlay, fem_targets, 0.0, 1.0),
            card_fvm.animate.set_opacity(0.45), card_fem.animate.set_opacity(1.0),
            total_beats=13, frac=1.00)
        tracked_3d.remove(fvm_overlay)
        self.remove(fvm_overlay)

        # Beat 9: Continuous ambient orbit of FEM triangles
        self.play_for_beat(9, total_beats=13, frac=1.00)

        # Beat 10: Illuminate all three lens cards equally side by side
        self.play_for_beat(
            10,
            card_fdm.animate.set_opacity(1.0),
            card_fvm.animate.set_opacity(1.0),
            card_fem.animate.set_opacity(1.0),
            total_beats=13, frac=1.00)

        # Beat 11: Final continuous 3D orbit posing our core comparison question
        self.play_for_beat(11, total_beats=13, frac=1.00)

        # Beat 12: Keep orbiting until fade start, stop ambient rotation cleanly, then hand off to 1D bar
        hold_until = self.cue_seconds() - 0.87
        if hold_until > self._used_s + 0.05:
            self.play_to(hold_until)
        self.stop_ambient_camera_rotation()
        self.remove_updater(sync_screen_left)
        for mobj in tracked_3d:
            mobj.clear_updaters()
        self.fade_out_at_end(
            FadeOut(cube), FadeOut(plate_base), FadeOut(fem_overlay),
            headline.animate.set_opacity(0.0), eq_pde.animate.set_opacity(0.0),
            card_fdm.animate.set_opacity(0.0), card_fvm.animate.set_opacity(0.0), card_fem.animate.set_opacity(0.0))


# ---------------------------------------------------------------------------
# Scene 02: Shared 1D Balance Model & Strong / Integral / Weak Forms (13 beats)
# ---------------------------------------------------------------------------

class SharedModelBvpScene(SciVidScene):
    scene_id = "s02_shared_model_bvp"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            Create, Dot, DOWN, FadeIn, FadeOut, Indicate, LEFT, Line,
            ManimColor, MathTex, RIGHT, RoundedRectangle, Transform, UP, VGroup, Write)

        headline = self.make_text("One balance law has three math views")
        headline.to_edge(UP, buff=0.38)

        ax, _, framed_ax = _make_bar_axes(self, center=(-2.55, 0.25, 0.0), x_len=6.4, y_len=3.5, y_range=(-0.10, 1.25, 0.5))
        x0_lab = self.make_math("0", color=self.ink()).scale(0.85).next_to(ax.c2p(0.0, -0.10), DOWN, buff=0.14)
        x_lab = self.make_math("x", color=self.ink()).scale(0.85).next_to(ax.c2p(0.5, -0.10), DOWN, buff=0.14)
        xL_lab = self.make_math("L", color=self.ink()).scale(0.85).next_to(ax.c2p(1.0, -0.10), DOWN, buff=0.14)
        u0_dot = Dot(ax.c2p(0.0, 0.0), radius=0.085, color=self.highlight())
        uL_dot = Dot(ax.c2p(1.0, 1.0), radius=0.085, color=self.highlight())
        u0_lab = self.make_math("u(0)", color=self.highlight()).scale(0.76).next_to(u0_dot, LEFT, buff=0.16)
        uL_lab = self.make_math("u(L)", color=self.highlight()).scale(0.76).next_to(uL_dot, LEFT, buff=0.18).shift(UP * 0.22)
        curve_pe0 = ax.plot(lambda x: eval_exact_1d("layer", x, pe=0.0)["u"], x_range=[0.0, 1.0], color=self.accent(), stroke_width=4.2)

        # Beat 0: Framed 1D bar [0, L] with x, u(0), u(L) labels and pulsed endpoint dots
        self.play_for_beat(
            0,
            FadeIn(headline), FadeIn(framed_ax), FadeIn(x0_lab), FadeIn(x_lab), FadeIn(xL_lab),
            FadeIn(u0_dot), FadeIn(uL_dot), FadeIn(u0_lab), FadeIn(uL_lab), Create(curve_pe0),
            total_beats=13, frac=0.55)
        self.play_for_beat(
            0,
            Indicate(u0_dot, color=self.highlight(), scale_factor=1.15),
            Indicate(uL_dot, color=self.highlight(), scale_factor=1.15),
            Indicate(u0_lab, color=self.highlight(), scale_factor=1.15),
            Indicate(uL_lab, color=self.highlight(), scale_factor=1.15),
            total_beats=13, frac=1.00)

        # Beat 1: Shared steady balance PDE showing both Leibniz form and -(k u')' = f(x) verbatim
        eq_lhs = MathTex(r"-\frac{d}{dx}\!\left(k\,\frac{du}{dx}\right)", font_size=36, color=self.accent())
        eq_eq1 = MathTex(r"=", font_size=36, color=self.ink())
        eq_prime = MathTex(r"-(k\,u')'", font_size=36, color=self.accent())
        eq_eq2 = MathTex(r"=", font_size=36, color=self.ink())
        eq_rhs = MathTex(r"f(x)", font_size=36, color=self.highlight())
        eq_bvp = VGroup(eq_lhs, eq_eq1, eq_prime, eq_eq2, eq_rhs).arrange(RIGHT, buff=0.20).to_edge(DOWN, buff=0.34)
        self.play_for_beat(1, Write(eq_lhs), total_beats=13, frac=0.48)
        self.play_for_beat(1, Write(eq_eq1), Write(eq_prime), Write(eq_eq2), Write(eq_rhs), total_beats=13, frac=1.00)

        # Beat 2: Highlight curve u(x), slope u' / du/dx and k, and source f(x)
        self.play_for_beat(2, Indicate(curve_pe0, color=self.accent(), scale_factor=1.05), total_beats=13, frac=0.34, max_anim_s=1.10)
        self.play_for_beat(
            2,
            Indicate(eq_prime, color=self.accent(), scale_factor=1.15),
            Indicate(eq_lhs, color=self.accent(), scale_factor=1.08),
            total_beats=13, frac=0.70, max_anim_s=1.10)
        self.play_for_beat(2, Indicate(eq_rhs, color=self.highlight(), scale_factor=1.18), total_beats=13, frac=1.00, max_anim_s=1.10)

        # Beat 3: Total flux q(x) = a u - k u' on right side
        eq_flux = MathTex(r"q(x) = a\,u - k\,u', \quad \frac{dq}{dx} = f", font_size=34, color=self.ink()).move_to([3.65, 1.55, 0.0])
        self.play_for_beat(3, Write(eq_flux), total_beats=13, frac=1.00)

        # Beat 4: Dimensionless Peclet number Pe = a L / k
        pe_tag = MathTex(r"\mathrm{Pe} = \frac{a\,L}{k} = 0", font_size=36, color=self.highlight()).move_to([3.65, 0.65, 0.0])
        self.play_for_beat(4, Write(pe_tag), total_beats=13, frac=1.00)

        # Beat 5: Morph curve sharply into boundary layer as Pe climbs 0 -> 24!
        curve_pe24 = ax.plot(lambda x: eval_exact_1d("layer", x, pe=24.0)["u"], x_range=[0.0, 1.0], color=self.accent_alt(), stroke_width=4.4)
        pe_tag_24 = MathTex(r"\mathrm{Pe} = \frac{a\,L}{k} = 24", font_size=36, color=self.accent_alt()).move_to([3.65, 0.65, 0.0])
        self.play_for_beat(5, Transform(curve_pe0, curve_pe24), Transform(pe_tag, pe_tag_24), total_beats=13, frac=1.00)

        # Beat 6: Clear right helper text to prepare three form cards
        self.play_for_beat(6, FadeOut(eq_flux), FadeOut(pe_tag), total_beats=13, frac=1.00)

        # Build 3 stacked cards on the right side for Strong (FDM), Integral (FVM), Weak (FEM)
        def make_form_card(tag_str, math_tex, col, y_pos):
            box = RoundedRectangle(
                corner_radius=0.10, width=5.55, height=1.24,
                fill_color=ManimColor("#161D2B"), fill_opacity=0.95,
                stroke_color=col, stroke_width=2.2).move_to([3.70, y_pos, 0.0])
            hdr = self.make_text(tag_str, color=col).scale(0.62).move_to([3.70, y_pos + 0.39, 0.0])
            eq = MathTex(math_tex, font_size=24, color=self.ink()).move_to([3.70, y_pos - 0.19, 0.0])
            return VGroup(box, hdr, eq)

        c_strong = make_form_card("Strong (FDM)", r"-k\,u'' + a\,u' = f", self.highlight(), 1.68)
        c_integ = make_form_card("Integral (FVM)", r"q(x_R) - q(x_L) = \int\nolimits_{x_L}^{x_R} f\,dx", self.accent(), 0.26)
        c_weak = make_form_card("Weak (FEM)", r"\int\nolimits_0^L (k u' v' + a u' v)\,dx = \int\nolimits_0^L f v\,dx", self.accent_alt(), -1.16)

        # Beat 7: Card 1 - Strong pointwise form + sample grid dots on plot
        dots_s = VGroup(*[Dot(ax.c2p(xv, eval_exact_1d("layer", xv, pe=24.0)["u"]), radius=0.068, color=self.highlight()) for xv in np.linspace(0.0, 1.0, 7)])
        self.play_for_beat(7, FadeIn(c_strong), FadeIn(dots_s), total_beats=13, frac=1.00)

        # Beat 8: Card 2 - Integral balance form + slice [x_L, x_R] highlight on plot
        vl = Line(ax.c2p(0.45, -0.10), ax.c2p(0.45, 1.25), color=self.accent(), stroke_width=2.2)
        vr = Line(ax.c2p(0.70, -0.10), ax.c2p(0.70, 1.25), color=self.accent(), stroke_width=2.2)
        self.play_for_beat(8, FadeIn(c_integ), FadeIn(vl), FadeIn(vr), total_beats=13, frac=1.00)

        # Beat 9: Card 3 - Weak form + smooth test curve v(x) vanishing at 0 and L
        v_curve = ax.plot(lambda x: 0.72 * math.sin(math.pi * x), x_range=[0.0, 1.0], color=self.accent_alt(), stroke_width=3.2)
        v_lab = self.make_math("v(x)", color=self.accent_alt()).scale(0.82).move_to(ax.c2p(0.32, 0.88))
        self.play_for_beat(9, FadeIn(c_weak), Create(v_curve), FadeIn(v_lab), total_beats=13, frac=1.00)

        # Beat 10: Emphasize v(0) = v(L) = 0 pins
        self.play_for_beat(10, Indicate(u0_dot, color=self.accent_alt()), Indicate(uL_dot, color=self.accent_alt()), total_beats=13, frac=1.00)

        # Beat 11: Pulse all three cards showing one physics -> three views
        self.play_for_beat(
            11,
            Indicate(c_strong[0], color=self.highlight()),
            Indicate(c_integ[0], color=self.accent()),
            Indicate(c_weak[0], color=self.accent_alt()),
            total_beats=13, frac=1.00)

        # Beat 12: Smooth handoff into Scene 03 (FDM point stencils)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(framed_ax), FadeOut(x0_lab), FadeOut(x_lab), FadeOut(xL_lab),
            FadeOut(u0_dot), FadeOut(uL_dot), FadeOut(u0_lab), FadeOut(uL_lab),
            FadeOut(curve_pe0), FadeOut(dots_s),
            FadeOut(vl), FadeOut(vr), FadeOut(v_curve), FadeOut(v_lab),
            FadeOut(c_strong), FadeOut(c_integ), FadeOut(c_weak),
            FadeOut(eq_lhs), FadeOut(eq_eq1), FadeOut(eq_prime), FadeOut(eq_eq2), FadeOut(eq_rhs))


# ---------------------------------------------------------------------------
# Scene 03: Finite Difference Point Stencils & Cell Peclet Wiggles (13 beats)
# ---------------------------------------------------------------------------

class FdmPointStencilsScene(SciVidScene):
    scene_id = "s03_fdm_point_stencils"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            Brace, Create, DashedVMobject, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, Line, ManimColor, MathTex, RIGHT, Transform, UP, VGroup, Write)

        headline = self.make_text("Grid dots swap slopes for simple differences")
        headline.to_edge(UP, buff=0.38)

        ax, _, framed_ax = _make_bar_axes(self, center=(-2.35, 0.10, 0.0), x_len=6.6, y_len=3.6, y_range=(-0.22, 1.32, 0.5))
        n_s = 8
        fdm_s = solve_fdm_1d("smooth", n_s)
        ex_smooth = DashedVMobject(
            ax.plot(lambda x: eval_exact_1d("smooth", x)["u"], x_range=[0.0, 1.0], color=self.ink(), stroke_width=2.4),
            num_dashes=30)
        stems = VGroup(*[Line(ax.c2p(x, 0.0), ax.c2p(x, u), color=self.highlight(), stroke_width=2.0, stroke_opacity=0.65) for x, u in zip(fdm_s["xs"], fdm_s["u"])])
        dots = VGroup(*[Dot(ax.c2p(x, u), radius=0.075, color=self.highlight()) for x, u in zip(fdm_s["xs"], fdm_s["u"])])
        x_base = Line(ax.c2p(0.0, 0.0), ax.c2p(1.0, 0.0), color=self.ink(), stroke_width=1.3, stroke_opacity=0.45)

        # Beat 0: Framed smooth FDM grid with gold vertical stems and nodes
        self.play_for_beat(0, FadeIn(headline), FadeIn(framed_ax), FadeIn(x_base), Create(ex_smooth), FadeIn(stems), FadeIn(dots), total_beats=13, frac=1.00)

        # Beat 1: Highlight 3 neighbor points x_{i-1}, x_i, x_{i+1} and spacing h
        i_mid = 3
        tri_dots = VGroup(dots[i_mid - 1], dots[i_mid], dots[i_mid + 1])
        h_seg = Line(ax.c2p(fdm_s["xs"][i_mid], 0.0), ax.c2p(fdm_s["xs"][i_mid + 1], 0.0), color=self.accent(), stroke_width=4.0)
        h_brace = Brace(h_seg, DOWN, color=self.accent())
        h_lbl = self.make_math("h", color=self.accent()).scale(0.85).next_to(h_brace, DOWN, buff=0.06)
        self.play_for_beat(1, Create(h_seg), FadeIn(h_brace), FadeIn(h_lbl), Indicate(tri_dots, color=self.accent()), total_beats=13, frac=1.00)

        # Beat 2: Centered first-slope formula on right panel
        eq_d1 = MathTex(r"u'(x_i) \approx \frac{u_{i+1} - u_{i-1}}{2h}", font_size=34, color=self.accent()).move_to([3.75, 1.45, 0.0])
        self.play_for_beat(2, Write(eq_d1), total_beats=13, frac=1.00)

        # Beat 3: Classic 3-point second derivative stencil at bottom
        eq_d2_l = MathTex(r"u''(x_i)", font_size=38, color=self.highlight())
        eq_d2_m = MathTex(r"\approx", font_size=38, color=self.ink())
        eq_d2_r = MathTex(r"\frac{u_{i-1} - 2u_i + u_{i+1}}{h^2}", font_size=38, color=self.highlight())
        eq_d2 = VGroup(eq_d2_l, eq_d2_m, eq_d2_r).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.32)
        self.play_for_beat(3, Write(eq_d2), total_beats=13, frac=1.00)

        # Beat 4: O(h^2) truncation error badge
        ord2_tag = MathTex(r"\text{Error} = \mathcal{O}(h^2)", font_size=34, color=self.highlight()).move_to([3.75, 0.45, 0.0])
        self.play_for_beat(4, Write(ord2_tag), total_beats=13, frac=1.00)

        # Beat 5: Fast tridiagonal stencil weights [-1, 2, -1]
        band_tag = MathTex(r"[-1,\; 2,\; -1] / h^2", font_size=34, color=self.ink()).move_to([3.75, -0.45, 0.0])
        self.play_for_beat(5, Write(band_tag), total_beats=13, frac=1.00)

        # Beat 6: Transition plot to high-Peclet layer test (Pe = 32, N = 10 -> Pe_h = 3.2 > 2!)
        pe_val = 32.0
        n_lay = 10
        fdm_cen = solve_fdm_1d("layer", n_lay, pe=pe_val, scheme="central")
        fdm_upw = solve_fdm_1d("layer", n_lay, pe=pe_val, scheme="upwind")
        ex_lay = DashedVMobject(
            ax.plot(lambda x: eval_exact_1d("layer", x, pe=pe_val)["u"], x_range=[0.0, 1.0], color=self.ink(), stroke_width=2.4),
            num_dashes=30)
        cen_lines = VGroup(*[
            Line(ax.c2p(fdm_cen["xs"][k], max(-0.20, min(1.30, fdm_cen["u"][k]))),
                 ax.c2p(fdm_cen["xs"][k + 1], max(-0.20, min(1.30, fdm_cen["u"][k + 1]))),
                 color=self.accent_alt(), stroke_width=3.8)
            for k in range(n_lay)
        ])
        cen_dots = VGroup(*[
            Dot(ax.c2p(x, max(-0.20, min(1.30, u))), radius=0.068, color=self.accent_alt())
            for x, u in zip(fdm_cen["xs"], fdm_cen["u"])
        ])
        self.play_for_beat(
            6,
            FadeOut(stems), FadeOut(dots), FadeOut(h_seg), FadeOut(h_brace), FadeOut(h_lbl),
            FadeOut(eq_d1), FadeOut(ord2_tag), FadeOut(band_tag),
            Transform(ex_smooth, ex_lay),
            total_beats=13, frac=1.00)

        # Beat 7: Reveal wild centered FDM zigzags ahead of steep layer!
        leg_ex = _legend_entry(self, "Exact", self.ink()).move_to([3.65, 1.55, 0.0])
        leg_cen = _legend_entry(self, "Central FDM", self.accent_alt()).next_to(leg_ex, DOWN, buff=0.26, aligned_edge=LEFT)
        self.play_for_beat(7, Create(cen_lines), FadeIn(cen_dots), FadeIn(leg_ex), FadeIn(leg_cen), total_beats=13, frac=1.00)

        # Beat 8: Cell Peclet criterion Pe_h = a h / k <= 2 (here 3.2 > 2!)
        peh_tag = MathTex(r"\mathrm{Pe}_h = \frac{a\,h}{k} = 3.2 > 2", font_size=34, color=self.accent_alt()).move_to([3.75, -0.40, 0.0])
        self.play_for_beat(8, Write(peh_tag), total_beats=13, frac=1.00)

        # Beat 9: Upwind FDM eliminates every wiggle immediately!
        upw_lines = VGroup(*[
            Line(ax.c2p(fdm_upw["xs"][k], fdm_upw["u"][k]), ax.c2p(fdm_upw["xs"][k + 1], fdm_upw["u"][k + 1]),
                 color=self.highlight(), stroke_width=4.0)
            for k in range(n_lay)
        ])
        upw_dots = VGroup(*[Dot(ax.c2p(x, u), radius=0.068, color=self.highlight()) for x, u in zip(fdm_upw["xs"], fdm_upw["u"])])
        leg_upw = _legend_entry(self, "Upwind FDM", self.highlight()).next_to(leg_cen, DOWN, buff=0.26, aligned_edge=LEFT)
        self.play_for_beat(9, Create(upw_lines), FadeIn(upw_dots), FadeIn(leg_upw), total_beats=13, frac=1.00)

        # Beat 10: Upwind numerical diffusion k_num = 0.5 a h, O(h)
        knum_tag = MathTex(r"k_{\mathrm{num}} = \tfrac{1}{2} a h, \;\; \mathcal{O}(h)", font_size=32, color=self.highlight()).move_to([3.75, -1.48, 0.0])
        self.play_for_beat(10, Write(knum_tag), total_beats=13, frac=1.00)

        # Beat 11: Point out missing built-in wall flux balance
        self.play_for_beat(11, Indicate(cen_lines, color=self.accent_alt()), Indicate(upw_lines, color=self.highlight()), total_beats=13, frac=1.00)

        # Beat 12: Clean fadeout into Scene 04 (FVM cell balance)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(framed_ax), FadeOut(x_base), FadeOut(ex_smooth),
            FadeOut(cen_lines), FadeOut(cen_dots), FadeOut(upw_lines), FadeOut(upw_dots),
            FadeOut(leg_ex), FadeOut(leg_cen), FadeOut(leg_upw),
            FadeOut(peh_tag), FadeOut(knum_tag), FadeOut(eq_d2))


# ---------------------------------------------------------------------------
# Scene 04: Finite Volume Cell Balance & Exact Telescoping Cancellation (13 beats)
# ---------------------------------------------------------------------------

class FvmCellBalanceScene(SciVidScene):
    scene_id = "s04_fvm_cell_balance"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            Arrow, Create, DashedVMobject, DOWN, FadeIn, FadeOut, Indicate,
            LEFT, Line, ManimColor, MathTex, Rectangle, RIGHT, UP, VGroup, Write)

        headline = self.make_text("Shared cell walls keep exact flux balance")
        headline.to_edge(UP, buff=0.38)

        n_c = 6
        fvm = solve_fvm_1d("smooth", n_c)
        ax, _, framed_ax = _make_bar_axes(self, center=(-2.35, 0.10, 0.0), x_len=6.6, y_len=3.6, y_range=(-0.10, 1.28, 0.5))
        ex_c = DashedVMobject(
            ax.plot(lambda x: eval_exact_1d("smooth", x)["u"], x_range=[0.0, 1.0], color=self.ink(), stroke_width=2.4),
            num_dashes=30)

        # Build N=6 genuine FVM control-volume cell average bars
        bars = VGroup()
        caps = VGroup()
        for i in range(n_c):
            p_bl = ax.c2p(fvm["faces"][i], 0.0)
            p_tr = ax.c2p(fvm["faces"][i + 1], fvm["u"][i])
            w_b = max(0.05, p_tr[0] - p_bl[0] - 0.04)
            h_b = max(0.04, p_tr[1] - p_bl[1])
            rect = Rectangle(
                width=w_b, height=h_b,
                fill_color=self.accent(), fill_opacity=0.30,
                stroke_color=self.accent(), stroke_width=1.8)
            rect.move_to([0.5 * (p_bl[0] + p_tr[0]), p_bl[1] + 0.5 * h_b, 0.0])
            cap = Line([p_bl[0] + 0.02, p_tr[1], 0.0], [p_tr[0] - 0.02, p_tr[1], 0.0], color=self.accent(), stroke_width=4.4)
            bars.add(rect)
            caps.add(cap)

        # Beat 0: Framed 1D bar with N=6 cyan FVM cells + dashed exact curve
        self.play_for_beat(0, FadeIn(headline), FadeIn(framed_ax), Create(ex_c), FadeIn(bars), FadeIn(caps), total_beats=13, frac=1.00)

        # Beat 1: Highlight cell i = 2 with cell average label u_bar_i and x_{i-1/2}, x_i ticks
        hi_cell = bars[2].copy().set_fill(self.highlight(), opacity=0.42).set_stroke(self.highlight(), width=2.8)
        ubar_tag = MathTex(r"\bar{u}_i", font_size=34, color=self.highlight()).next_to(caps[2], UP, buff=0.14)
        p_fl_bot = ax.c2p(fvm["faces"][2], -0.10)
        p_ci_bot = ax.c2p(fvm["centers"][2], -0.10)
        p_fr_bot = ax.c2p(fvm["faces"][3], -0.10)
        x_fl_tick = Line(p_fl_bot, p_fl_bot + DOWN * 0.11, color=self.highlight(), stroke_width=2.4)
        x_ci_tick = Line(p_ci_bot, p_ci_bot + DOWN * 0.11, color=self.ink(), stroke_width=2.0)
        x_fr_tick = Line(p_fr_bot, p_fr_bot + DOWN * 0.12, color=self.accent_alt(), stroke_width=2.6)
        x_fl_lab = MathTex(r"x_{i-1/2}", font_size=26, color=self.highlight()).next_to(x_fl_tick, DOWN, buff=0.08).shift(LEFT * 0.18)
        x_ci_lab = MathTex(r"x_i", font_size=26, color=self.ink()).next_to(x_ci_tick, DOWN, buff=0.08)
        x_fr_lab = MathTex(r"x_{i+1/2}", font_size=26, color=self.accent_alt()).next_to(x_fr_tick, DOWN, buff=0.08).shift(RIGHT * 0.18)
        self.play_for_beat(
            1, FadeIn(hi_cell), FadeIn(ubar_tag),
            FadeIn(x_fl_tick), FadeIn(x_ci_tick), FadeIn(x_fl_lab), FadeIn(x_ci_lab),
            total_beats=13, frac=1.00)

        # Beat 2: Left and right wall flux arrows with non-overlapping offset labels and canvas backdrops
        y_arr = ax.c2p(0.0, 0.46)[1]
        x_fl = ax.c2p(fvm["faces"][2], 0.0)[0]
        x_fr = ax.c2p(fvm["faces"][3], 0.0)[0]
        arr_l = Arrow([x_fl - 0.56, y_arr, 0.0], [x_fl + 0.08, y_arr, 0.0], buff=0.0, color=ManimColor("#FFE066"), stroke_width=4.0)
        arr_r = Arrow([x_fr - 0.08, y_arr, 0.0], [x_fr + 0.56, y_arr, 0.0], buff=0.0, color=ManimColor("#FF8A80"), stroke_width=4.0)
        fl_txt = MathTex(r"F_{i-1/2}", font_size=28, color=ManimColor("#FFE066"))
        fl_txt.next_to(arr_l, UP, buff=0.14)
        fl_txt.align_to(np.array([x_fl - 0.14, 0.0, 0.0]), RIGHT)
        fl_txt.add_background_rectangle(color=self.camera.background_color, opacity=0.90, buff=0.06)
        fl_txt.set_z_index(5)
        fr_txt = MathTex(r"F_{i+1/2}", font_size=28, color=ManimColor("#FF8A80"))
        fr_txt.next_to(arr_r, UP, buff=0.14)
        fr_txt.align_to(np.array([x_fr + 0.14, 0.0, 0.0]), LEFT)
        fr_txt.add_background_rectangle(color=self.camera.background_color, opacity=0.90, buff=0.06)
        fr_txt.set_z_index(5)
        self.play_for_beat(2, Create(arr_l), Create(arr_r), FadeIn(fl_txt), FadeIn(fr_txt), total_beats=13, frac=1.00)

        # Beat 3: Cell balance equation at bottom
        eq_l = MathTex(r"F_{i+1/2} - F_{i-1/2}", font_size=36, color=self.accent())
        eq_m = MathTex(r"=", font_size=36, color=self.ink())
        eq_r = MathTex(r"\int_{x_{i-1/2}}^{x_{i+1/2}} f(x)\,dx", font_size=36, color=self.highlight())
        eq_bal = VGroup(eq_l, eq_m, eq_r).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.32)
        self.play_for_beat(3, Write(eq_bal), total_beats=13, frac=1.00)

        # Beat 4: Numerical face flux formula on right panel
        eq_fnum = MathTex(
            r"F_{i+1/2} = a\,\bar{u}_{i+1/2} - k_{i+1/2}\frac{\bar{u}_{i+1}-\bar{u}_i}{h}",
            font_size=28, color=self.ink()).move_to([3.95, 1.62, 0.0])
        self.play_for_beat(4, Write(eq_fnum), total_beats=13, frac=1.00)

        # Beat 5: Look closely at shared interior wall x_{i+1/2} ONLY (clipped strictly inside inner plot box)
        wall_line = Line(ax.c2p(fvm["faces"][3], -0.06), ax.c2p(fvm["faces"][3], 1.24), color=self.accent_alt(), stroke_width=4.0)
        wall_line.set_z_index(2)
        self.play_for_beat(5, Create(wall_line), FadeIn(x_fr_tick), FadeIn(x_fr_lab), total_beats=13, frac=1.00)

        # Beat 6: Opposing +F / -F arrows cancel at shared interior wall x_{i+1/2}
        y_opp = ax.c2p(0.0, 0.24)[1]
        arr_opp = Arrow([x_fr + 0.56, y_opp, 0.0], [x_fr - 0.08, y_opp, 0.0], buff=0.0, color=self.accent(), stroke_width=4.0)
        pair_tag = MathTex(r"+F_{i+1/2} \;-\; F_{i+1/2} = 0", font_size=32, color=self.accent_alt()).move_to([3.95, 0.68, 0.0])
        self.play_for_beat(6, Create(arr_opp), Write(pair_tag), total_beats=13, frac=0.45)
        self.play_for_beat(
            6,
            Indicate(arr_r, color=ManimColor("#FF8A80"), scale_factor=1.18),
            Indicate(arr_opp, color=self.accent(), scale_factor=1.18),
            total_beats=13, frac=1.00)

        # Beat 7: Flash and cancel ALL interior walls, then highlight green outer walls & enlarged telescoping sum
        int_walls = VGroup(*[
            Line(ax.c2p(fvm["faces"][j], 0.0), ax.c2p(fvm["faces"][j], 1.18), color=self.accent_alt(), stroke_width=3.2)
            for j in range(1, n_c)
        ])
        outer_l = Line(ax.c2p(0.0, 0.0), ax.c2p(0.0, 1.20), color=ManimColor("#4ADE80"), stroke_width=4.8)
        outer_r = Line(ax.c2p(1.0, 0.0), ax.c2p(1.0, 1.20), color=ManimColor("#4ADE80"), stroke_width=4.8)
        eq_tele = VGroup(
            MathTex(r"\sum_{i=1}^{N}(F_{i+1/2}-F_{i-1/2})", font_size=32, color=ManimColor("#72F1B8")),
            MathTex(r"= F_{N+1/2} - F_{1/2}", font_size=32, color=ManimColor("#72F1B8")),
        ).arrange(DOWN, buff=0.14).move_to([3.95, -0.40, 0.0])
        self.play_for_beat(7, FadeOut(wall_line), FadeOut(arr_opp), FadeIn(int_walls), total_beats=13, frac=0.32)
        self.play_for_beat(7, FadeOut(int_walls), total_beats=13, frac=0.58)
        self.play_for_beat(7, Create(outer_l), Create(outer_r), Write(eq_tele), total_beats=13, frac=1.00)

        # Beat 8: Computed solver conservation error readout (~10^-15!)
        err_val = max(1e-16, fvm["conservation_error"])
        exp_n = int(math.floor(math.log10(err_val)))
        cons_tag = MathTex(rf"\text{{Balance error}} \approx 10^{{{exp_n}}}", font_size=32, color=ManimColor("#4ADE80")).move_to([3.95, -1.55, 0.0])
        self.play_for_beat(8, Write(cons_tag), total_beats=13, frac=1.00)

        # Beat 9: Pulse outer walls and green balance readout
        self.play_for_beat(
            9,
            Indicate(cons_tag, color=ManimColor("#4ADE80")),
            Indicate(outer_l, color=ManimColor("#4ADE80")),
            Indicate(outer_r, color=ManimColor("#4ADE80")),
            total_beats=13, frac=1.00)

        # Beat 10: Highlight stair-step top caps of FVM vs smooth exact curve
        self.play_for_beat(10, Indicate(caps, color=self.accent()), total_beats=13, frac=1.00)

        # Beat 11: Preview continuous curve built from weak energy
        self.play_for_beat(11, Indicate(ex_c, color=self.ink()), total_beats=13, frac=1.00)

        # Beat 12: Clean handoff into Scene 05 (FEM weak form & hats)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(framed_ax), FadeOut(ex_c), FadeOut(bars), FadeOut(caps),
            FadeOut(hi_cell), FadeOut(ubar_tag), FadeOut(arr_l), FadeOut(arr_r),
            FadeOut(fl_txt), FadeOut(fr_txt),
            FadeOut(x_fl_tick), FadeOut(x_ci_tick), FadeOut(x_fr_tick),
            FadeOut(x_fl_lab), FadeOut(x_ci_lab), FadeOut(x_fr_lab),
            FadeOut(outer_l), FadeOut(outer_r),
            FadeOut(eq_bal), FadeOut(eq_fnum), FadeOut(pair_tag), FadeOut(eq_tele), FadeOut(cons_tag))
