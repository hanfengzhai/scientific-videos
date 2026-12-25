"""Part III Manim scenes (s11 through s15): Rankine-Hugoniot Jump Law, Godunov Riemann Solver,
MUSCL Limiters & TVD Sweby Wedge, 3D Unstructured Polygonal Meshes, and FVM Recap Studio."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from fvm_solvers import (
    _frame_axes,
    _legend_entry,
    _make_bar_axes,
    _make_cube_wireframe,
    burgers_flux,
    burgers_godunov_flux,
    burgers_godunov_state,
    limiter_psi,
    muscl_test_profile,
    rankine_hugoniot_solution,
    skewed_hex_decomposition,
    solve_muscl_advection,
)


def _vec_arrow3d(start, end, color, stroke_width=4.6, tip_len=0.18, tip_r=0.065, **_kwargs):
    """Fast pure-vector 3D arrow (zero surface polygons, renders ~50x faster than Arrow3D)."""
    from manim import Line, VGroup
    p0 = np.asarray(start, dtype=float)
    p1 = np.asarray(end, dtype=float)
    v = p1 - p0
    L = float(np.linalg.norm(v))
    if L < 1e-6:
        return VGroup(Line(p0, p1, color=color, stroke_width=stroke_width))
    u = v / L
    ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, ref)
    e1 = e1 / max(1e-9, float(np.linalg.norm(e1)))
    e2 = np.cross(u, e1)
    tl = min(tip_len, 0.35 * L)
    base = p1 - tl * u
    parts = [Line(p0, p1, color=color, stroke_width=stroke_width)]
    for ang in (0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0):
        wing = base + tip_r * (math.cos(ang) * e1 + math.sin(ang) * e2)
        parts.append(Line(p1, wing, color=color, stroke_width=stroke_width * 0.92))
    return VGroup(*parts)


# ---------------------------------------------------------------------------
# Scene 11: Rankine-Hugoniot Jump Law & Rarefaction Fan (12 beats)
# ---------------------------------------------------------------------------

class RankineHugoniotScene(SciVidScene):
    scene_id = "s11_rankine_hugoniot"
    default_duration_s = 84.0

    def construct(self):
        from manim import (
            Axes, Create, DashedLine, DOWN, FadeIn, FadeOut, Indicate, Line,
            ManimColor, MathTex, Polygon, RIGHT, Transform, UP, VGroup, Write)

        headline = self.make_text("Integral balance locks the exact shock speed")
        headline.to_edge(UP, buff=0.38)

        # Left panel: Space-time (x, t) rays; Right panel: Wave snapshot u(x, t=0.6)
        ax_xt = Axes(
            x_range=[-1.6, 1.6, 0.8], y_range=[0.0, 1.0, 0.5],
            x_length=5.6, y_length=3.6,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([-3.25, 0.02, 0.0])
        fr_xt = _frame_axes(self, ax_xt, (-1.6, 1.6), (0.0, 1.0), 2.0)
        xt_title = self.make_text("Space-time (x, t)", color=self.ink()).scale(0.76).next_to(fr_xt, UP, buff=0.12)
        xt_zero = DashedLine(ax_xt.c2p(0.0, 0.0), ax_xt.c2p(0.0, 1.0), color=self.ink(), stroke_width=1.2, stroke_opacity=0.4)

        ax_u = Axes(
            x_range=[-1.6, 1.6, 0.8], y_range=[-0.8, 1.8, 0.6],
            x_length=5.2, y_length=3.6,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([3.20, 0.02, 0.0])
        fr_u = _frame_axes(self, ax_u, (-1.6, 1.6), (-0.8, 1.8), 2.0)
        u_title = MathTex(r"u(x,\, t = 0.6)", font_size=32, color=self.ink()).next_to(fr_u, UP, buff=0.12)

        # Beat 0: Headline + side-by-side space-time and snapshot frames
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr_xt), FadeIn(xt_title), FadeIn(xt_zero), FadeIn(fr_u), FadeIn(u_title), frac=1.00)

        # Beat 1: Shock case u_L = 1.4 > u_R = 0.2 -> colliding rays!
        u_l, u_r = 1.4, 0.2
        s_spd = 0.5 * (u_l + u_r)
        left_rays = VGroup()
        for x0 in (-1.45, -1.10, -0.75, -0.40, -0.15):
            t_hit = min(1.0, -x0 / (u_l - s_spd))
            left_rays.add(Line(ax_xt.c2p(x0, 0.0), ax_xt.c2p(x0 + u_l * t_hit, t_hit), color=self.accent(), stroke_width=2.2))
        right_rays = VGroup()
        for x0 in (0.15, 0.45, 0.75, 1.05, 1.35):
            t_hit = min(1.0, x0 / (s_spd - u_r))
            right_rays.add(Line(ax_xt.c2p(x0, 0.0), ax_xt.c2p(min(1.6, x0 + u_r * t_hit), t_hit), color=self.highlight(), stroke_width=2.2))
        self.play_for_beat(1, Create(left_rays), Create(right_rays), frac=1.00)

        # Beat 2: Bold red shock line x = s t + shock snapshot curve from real solver
        shock_ray = Line(ax_xt.c2p(0.0, 0.0), ax_xt.c2p(s_spd * 1.0, 1.0), color=self.accent_alt(), stroke_width=5.0)
        xs_grid = np.linspace(-1.6, 1.6, 120)
        rh_sh = rankine_hugoniot_solution(xs_grid, t=0.6, u_left=u_l, u_right=u_r)
        sh_pts = [ax_u.c2p(x, u) for x, u in zip(rh_sh["x"], rh_sh["u"])]
        wave_snap = VGroup(*[Line(sh_pts[i], sh_pts[i + 1], color=self.accent_alt(), stroke_width=4.2) for i in range(len(sh_pts) - 1)])
        self.play_for_beat(2, Create(shock_ray), Create(wave_snap), frac=1.00)

        # Beat 3: Bottom Rankine-Hugoniot jump law (clean VGroup around "=")
        eq_rh = VGroup(
            MathTex(r"s", font_size=36, color=self.accent_alt()),
            MathTex(r"=", font_size=36, color=self.ink()),
            MathTex(r"\frac{f(u_R) - f(u_L)}{u_R - u_L}", font_size=36, color=self.highlight()),
            MathTex(r"=", font_size=36, color=self.ink()),
            MathTex(r"\frac{[\![f(u)]\!]}{[\![u]\!]}", font_size=36, color=self.accent()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.28)
        self.play_for_beat(3, Write(eq_rh), frac=1.00)

        # Beat 4: Simplified Burgers speed s = (u_L + u_R)/2 = 0.80
        spd_note = MathTex(r"s = \frac{u_L + u_R}{2} = 0.80", font_size=30, color=self.accent_alt()).move_to(ax_u.c2p(0.58, 1.48))
        self.play_for_beat(4, Write(spd_note), frac=1.00)

        # Beat 5: Lax entropy condition f'(u_L) > s > f'(u_R)
        lax_note = MathTex(r"f'(u_L) > s > f'(u_R)", font_size=28, color=self.highlight()).move_to(ax_xt.c2p(-0.62, 0.84))
        self.play_for_beat(5, Write(lax_note), Indicate(shock_ray, color=self.accent_alt()), frac=1.00)

        # Beat 6: Non-conservative lagged speed comparison (dashed wrong ray)
        bad_ray = DashedLine(ax_xt.c2p(0.0, 0.0), ax_xt.c2p(0.50, 1.0), color=ManimColor("#F59E0B"), stroke_width=3.2)
        bad_lbl = self.make_text("Point lag", color=ManimColor("#F59E0B")).scale(0.58).move_to(ax_xt.c2p(0.15, 0.72))
        self.play_for_beat(6, Create(bad_ray), FadeIn(bad_lbl), frac=1.00)

        # Beat 7: Flip to rarefaction fan (u_L = -0.4 < u_R = 1.4) -> diverging rays!
        fl_u, fr_u_v = -0.4, 1.4
        f_left = VGroup(*[
            Line(ax_xt.c2p(x0, 0.0), ax_xt.c2p(max(-1.6, x0 + fl_u * 1.0), 1.0), color=self.accent(), stroke_width=2.2)
            for x0 in (-1.20, -0.85, -0.50, -0.18)
        ])
        f_right = VGroup(*[
            Line(ax_xt.c2p(x0, 0.0), ax_xt.c2p(min(1.6, x0 + fr_u_v * 1.0), 1.0), color=self.highlight(), stroke_width=2.2)
            for x0 in (0.18, 0.50, 0.85, 1.20)
        ])
        self.play_for_beat(
            7,
            FadeOut(left_rays), FadeOut(right_rays), FadeOut(shock_ray),
            FadeOut(bad_ray), FadeOut(bad_lbl), FadeOut(lax_note), FadeOut(spd_note),
            Create(f_left), Create(f_right), frac=1.00)

        # Beat 8: Open empty wedge between x = u_L t and x = u_R t
        wedge = Polygon(
            ax_xt.c2p(0.0, 0.0), ax_xt.c2p(fl_u, 1.0), ax_xt.c2p(fr_u_v, 1.0),
            fill_color=ManimColor("#4ADE80"), fill_opacity=0.22, stroke_color=ManimColor("#4ADE80"), stroke_width=2.0)
        self.play_for_beat(8, FadeIn(wedge), frac=1.00)

        # Beat 9: Fill wedge with rarefaction fan rays + smooth ramp snapshot u(x, t) = x/t!
        fan_rays = VGroup(*[
            Line(ax_xt.c2p(0.0, 0.0), ax_xt.c2p(fl_u + (fr_u_v - fl_u) * k / 6.0, 1.0), color=ManimColor("#4ADE80"), stroke_width=2.0)
            for k in range(1, 6)
        ])
        rh_fan = rankine_hugoniot_solution(xs_grid, t=0.6, u_left=fl_u, u_right=fr_u_v)
        fan_pts = [ax_u.c2p(x, u) for x, u in zip(rh_fan["x"], rh_fan["u"])]
        wave_fan = VGroup(*[Line(fan_pts[i], fan_pts[i + 1], color=ManimColor("#4ADE80"), stroke_width=4.4) for i in range(len(fan_pts) - 1)])
        self.play_for_beat(9, Create(fan_rays), Transform(wave_snap, wave_fan), frac=1.00)

        # Beat 10: Rarefaction formula u(x, t) = x/t inside wedge
        fan_eq = MathTex(r"u(x, t) = \frac{x}{t}", font_size=32, color=ManimColor("#4ADE80")).move_to(ax_u.c2p(-0.62, 1.25))
        self.play_for_beat(10, Write(fan_eq), frac=0.50)
        self.play_for_beat(10, Indicate(fan_eq, color=ManimColor("#4ADE80")), frac=1.00)

        # Beat 11: Clean handoff into Godunov Riemann Solver (s12)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_xt), FadeOut(xt_title), FadeOut(xt_zero),
            FadeOut(fr_u), FadeOut(u_title), FadeOut(f_left), FadeOut(f_right),
            FadeOut(wedge), FadeOut(fan_rays), FadeOut(wave_snap), FadeOut(fan_eq), FadeOut(eq_rh))


# ---------------------------------------------------------------------------
# Scene 12: Godunov Riemann Solver & Exact Face Flux F^G (12 beats)
# ---------------------------------------------------------------------------

class GodunovRiemannScene(SciVidScene):
    scene_id = "s12_godunov_riemann"
    default_duration_s = 84.0

    def construct(self):
        from manim import (
            Arrow, Axes, Circle, Create, DashedLine, Dot, DOWN, FadeIn, FadeOut,
            Indicate, Line, ManimColor, MathTex, Polygon, RIGHT, Transform, UP, VGroup, Write)

        headline = self.make_text("Face jumps give the exact Godunov flux")
        headline.to_edge(UP, buff=0.38)

        # Right panel: Two touching cells u_L, u_R separated by dashed wall x_{i+1/2}
        ax_c = Axes(
            x_range=[-1.0, 1.0, 1.0], y_range=[-1.4, 1.6, 1.0],
            x_length=4.6, y_length=3.4,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([3.45, 0.24, 0.0])
        fr_c = _frame_axes(self, ax_c, (-1.0, 1.0), (-1.4, 1.6), 2.0)
        zero_c = Line(ax_c.c2p(-1.0, 0.0), ax_c.c2p(1.0, 0.0), color=self.ink(), stroke_width=1.4, stroke_opacity=0.5)
        wall_c = DashedLine(ax_c.c2p(0.0, -1.4), ax_c.c2p(0.0, 1.6), color=self.highlight(), stroke_width=2.6)
        wall_lbl = MathTex(r"x_{i+1/2}", font_size=30, color=self.highlight()).next_to(fr_c, UP, buff=0.12)

        def cell_bars_pair(ul, ur):
            bl = Polygon(
                ax_c.c2p(-0.85, 0.0), ax_c.c2p(0.0, 0.0), ax_c.c2p(0.0, ul), ax_c.c2p(-0.85, ul),
                fill_color=self.accent(), fill_opacity=0.36, stroke_color=self.accent(), stroke_width=2.4)
            br = Polygon(
                ax_c.c2p(0.0, 0.0), ax_c.c2p(0.85, 0.0), ax_c.c2p(0.85, ur), ax_c.c2p(0.0, ur),
                fill_color=self.highlight(), fill_opacity=0.36, stroke_color=self.highlight(), stroke_width=2.4)
            tl = MathTex(rf"u_L={ul:.1f}", font_size=26, color=self.accent()).move_to(ax_c.c2p(-0.48, 1.36))
            tr = MathTex(rf"u_R={ur:.1f}", font_size=26, color=self.highlight()).move_to(ax_c.c2p(0.48, 1.36))
            return VGroup(bl, br, tl, tr)

        bars_pair = cell_bars_pair(1.2, -0.4)

        # Beat 0: Headline + two adjacent cells separated by wall x_{i+1/2}
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr_c), FadeIn(zero_c), Create(wall_c), FadeIn(wall_lbl), FadeIn(bars_pair), frac=1.00)

        # Beat 1: Label miniature Riemann problem across wall
        ray_t = MathTex(r"x/t = 0", font_size=26, color=self.highlight()).next_to(fr_c, DOWN, buff=0.12)
        self.play_for_beat(1, FadeIn(ray_t), frac=1.00)

        # Beat 2: Mark stationary wall state u^*
        ustar_lbl = MathTex(r"u^* = u^*(u_L, u_R)", font_size=30, color=ManimColor("#4ADE80")).move_to([-2.75, 1.55, 0.0])
        self.play_for_beat(2, Write(ustar_lbl), frac=1.00)

        # Beat 3: Bottom Godunov flux equation
        eq_god = VGroup(
            MathTex(r"F_{i+1/2}^{G}", font_size=38, color=ManimColor("#4ADE80")),
            MathTex(r"=", font_size=38, color=self.ink()),
            MathTex(r"f\bigl(u^*(u_L, u_R)\bigr)", font_size=38, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.30)
        self.play_for_beat(3, Write(eq_god), frac=1.00)

        # Beat 4: Left framed flux parabola f(u) = 0.5 u^2
        ax_p = Axes(
            x_range=[-1.6, 1.6, 0.8], y_range=[-0.10, 1.35, 0.5],
            x_length=5.9, y_length=3.4,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([-2.75, 0.24, 0.0])
        fr_p = _frame_axes(self, ax_p, (-1.6, 1.6), (-0.10, 1.35), 2.0)
        p_title = MathTex(r"f(u) = \tfrac{1}{2}u^2", font_size=32, color=self.ink()).next_to(fr_p, UP, buff=0.12)
        parab = ax_p.plot(lambda u: 0.5 * u * u, x_range=[-1.55, 1.55], color=self.ink(), stroke_width=2.6)
        self.play_for_beat(4, FadeOut(ustar_lbl), FadeIn(fr_p), FadeIn(p_title), Create(parab), frac=1.00)

        def parabola_case(ul, ur, col):
            u_star, _ = burgers_godunov_state(ul, ur)
            fg = burgers_godunov_flux(ul, ur)
            ulo, uhi = min(ul, ur), max(ul, ur)
            band = Polygon(
                ax_p.c2p(ulo, -0.10), ax_p.c2p(uhi, -0.10), ax_p.c2p(uhi, 1.35), ax_p.c2p(ulo, 1.35),
                fill_color=col, fill_opacity=0.16, stroke_width=0.0)
            arc = ax_p.plot(lambda u: 0.5 * u * u, x_range=[ulo, uhi], color=col, stroke_width=5.0)
            dl = Dot(ax_p.c2p(ul, burgers_flux(ul)), radius=0.085, color=self.accent())
            dr = Dot(ax_p.c2p(ur, burgers_flux(ur)), radius=0.085, color=self.highlight())
            ring = Circle(radius=0.15, color=ManimColor("#4ADE80"), stroke_width=3.6).move_to(ax_p.c2p(u_star, fg))
            utag = MathTex(rf"u^* = {u_star:.1f}", font_size=28, color=ManimColor("#4ADE80")).move_to(ax_p.c2p(0.0, 1.15))
            ftag = MathTex(rf"F^G = {fg:.2f}", font_size=28, color=ManimColor("#4ADE80")).move_to(ax_c.c2p(0.50, -1.08))
            ftag.add_background_rectangle(color=self.camera.background_color, opacity=0.90, buff=0.06)
            return VGroup(band, arc, dl, dr), ring, utag, ftag

        # Beat 5: Case 1 Right shock (u_L=1.2, u_R=-0.4, s=+0.4)
        case1_grp, ring_u, tag_u, tag_f = parabola_case(1.2, -0.4, self.accent_alt())
        self.play_for_beat(5, FadeIn(case1_grp), frac=1.00)

        # Beat 6: Select u* = 1.2 (max f) & glow flux arrow F^G = 0.72 across wall!
        f_arr = Arrow(ax_c.c2p(-0.42, -0.68), ax_c.c2p(0.42, -0.68), buff=0.0, color=ManimColor("#4ADE80"), stroke_width=4.8)
        self.play_for_beat(6, Create(ring_u), FadeIn(tag_u), Create(f_arr), FadeIn(tag_f), frac=1.00)

        # Beat 7: Clear stale shock readout FIRST, then flip to sonic rarefaction fan (u_L=-0.9, u_R=+1.1)
        bars_pair2 = cell_bars_pair(-0.9, 1.1)
        case2_grp, ring_u2, tag_u2, tag_f2 = parabola_case(-0.9, 1.1, self.accent())
        self.play_for_beat(7, FadeOut(ring_u), FadeOut(tag_u), FadeOut(tag_f), FadeOut(f_arr), frac=0.30)
        self.play_for_beat(7, Transform(bars_pair, bars_pair2), Transform(case1_grp, case2_grp), frac=1.00)

        # Beat 8: Reveal new ring at parabola bottom u* = 0.0 -> F^G = 0.00!
        self.play_for_beat(8, Create(ring_u2), FadeIn(tag_u2), FadeIn(tag_f2), frac=1.00)
        ring_u, tag_u, tag_f = ring_u2, tag_u2, tag_f2

        # Beat 9: Display compact min/max Godunov rule summary
        rule_tag = MathTex(r"\min f \;(u_L \le u_R),\;\;\max f \;(u_L > u_R)", font_size=26, color=self.highlight()).move_to([-2.75, -1.92, 0.0])
        self.play_for_beat(9, Write(rule_tag), frac=1.00)

        # Beat 10: First-order flat-cell limitation note replacing ray_t cleanly
        ord_tag = MathTex(r"\text{Flat cells: }\mathcal{O}(\Delta x)", font_size=28, color=self.accent_alt()).move_to([3.45, -1.92, 0.0])
        self.play_for_beat(10, Transform(ray_t, ord_tag), frac=1.00)

        # Beat 11: Clean handoff into MUSCL Slope Limiters & TVD (s13)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_c), FadeOut(zero_c), FadeOut(wall_c), FadeOut(wall_lbl),
            FadeOut(ray_t), FadeOut(bars_pair), FadeOut(fr_p), FadeOut(p_title), FadeOut(parab),
            FadeOut(case1_grp), FadeOut(ring_u), FadeOut(tag_u), FadeOut(tag_f),
            FadeOut(rule_tag), FadeOut(eq_god))


# ---------------------------------------------------------------------------
# Scene 13: MUSCL Linear Slopes, Limiters & TVD Sweby Diagram (13 beats)
# ---------------------------------------------------------------------------

class MusclLimitersScene(SciVidScene):
    scene_id = "s13_muscl_limiters"
    default_duration_s = 92.0

    def construct(self):
        from manim import (
            Axes, Create, DashedVMobject, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, Line, ManimColor, MathTex, Polygon, RIGHT,
            Transform, UP, VGroup, Write)

        headline = self.make_text("Limited linear slopes stay sharp and monotone")
        headline.to_edge(UP, buff=0.38)

        # Left framed advection domain plot (generous 0.70 gutter before right Sweby panel)
        ax, _, fr = _make_bar_axes(self, center=(-2.65, 0.12, 0.0), x_len=5.9, y_len=3.60, y_range=(-0.25, 1.30, 0.5))
        x0_l = self.make_math("0", color=self.ink()).next_to(ax.c2p(0.0, -0.25), DOWN, buff=0.12)
        x1_l = self.make_math("1", color=self.ink()).next_to(ax.c2p(1.0, -0.25), DOWN, buff=0.12)

        # Beat 0: Show flat bar vs tilted MUSCL linear ramp inside one highlighted cell
        flat_seg = Line(ax.c2p(0.32, 0.55), ax.c2p(0.68, 0.55), color=self.ink(), stroke_width=3.2)
        tilt_seg = Line(ax.c2p(0.32, 0.30), ax.c2p(0.68, 0.80), color=self.highlight(), stroke_width=4.6)
        mid_dot = Dot(ax.c2p(0.50, 0.55), radius=0.085, color=self.accent())
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr), FadeIn(x0_l), FadeIn(x1_l), Create(flat_seg), Create(tilt_seg), FadeIn(mid_dot), frac=1.00)

        # Beat 1: Bottom MUSCL linear reconstruction equation
        eq_muscl = VGroup(
            MathTex(r"u_{i+1/2}^{L}", font_size=36, color=self.highlight()),
            MathTex(r"=", font_size=36, color=self.ink()),
            MathTex(r"\bar{u}_i + \frac{1}{2}\,\psi(r_i)\,(\bar{u}_i - \bar{u}_{i-1})", font_size=36, color=self.accent()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.28)
        self.play_for_beat(1, Write(eq_muscl), frac=1.00)

        # Beat 2: Consecutive slope ratio r_i on right panel
        eq_ri = MathTex(r"r_i = \frac{\bar{u}_{i+1} - \bar{u}_i}{\bar{u}_i - \bar{u}_{i-1}}", font_size=34, color=self.ink()).move_to([3.55, 1.35, 0.0])
        self.play_for_beat(2, Write(eq_ri), frac=1.00)

        # Beat 3: Smooth ramp r ~ 1 vs peak r <= 0
        r_note = MathTex(r"\text{Smooth: } r \approx 1,\quad \text{Peak: } r \le 0", font_size=26, color=self.highlight()).move_to([3.55, 0.35, 0.0])
        self.play_for_beat(3, Write(r_note), frac=1.00)

        # Run genuine 84-cell MUSCL advection for Godunov, Unlimited, Van Leer, Superbee
        sim_god = solve_muscl_advection(n_cells=84, n_steps=60, cfl=0.5, scheme="godunov")
        sim_unl = solve_muscl_advection(n_cells=84, n_steps=60, cfl=0.5, scheme="unlimited")
        sim_vl = solve_muscl_advection(n_cells=84, n_steps=60, cfl=0.5, scheme="vanleer")
        sim_sb = solve_muscl_advection(n_cells=84, n_steps=60, cfl=0.5, scheme="superbee")

        def adv_polyline(sim_dict, color):
            pts = [ax.c2p(x, max(-0.24, min(1.28, u))) for x, u in zip(sim_dict["centers"], sim_dict["u"])]
            return VGroup(*[Line(pts[i], pts[i + 1], color=color, stroke_width=4.0) for i in range(len(pts) - 1)])

        ex_pts = [ax.c2p(x, u) for x, u in zip(sim_god["centers"], sim_god["u_exact"])]
        ex_adv = VGroup(*[Line(ex_pts[i], ex_pts[i + 1], color=self.ink(), stroke_width=2.2, stroke_opacity=0.65) for i in range(len(ex_pts) - 1)])

        # Beat 4: Reveal square pulse + smooth hump benchmark profile
        self.play_for_beat(4, FadeOut(flat_seg), FadeOut(tilt_seg), FadeOut(mid_dot), Create(ex_adv), frac=1.00)

        # Beat 5: First-order Godunov (psi = 0) -> smeared corners, zero overshoots
        num_curve = adv_polyline(sim_god, self.accent())
        sch_lbl = self.make_text("Godunov (1st order)", color=self.accent()).scale(0.76).next_to(fr, UP, buff=0.12)
        self.play_for_beat(5, Create(num_curve), FadeIn(sch_lbl), frac=1.00)

        # Beat 6: Unlimited linear slope (psi = 1) -> sharp red overshoots & undershoots!
        unl_curve = adv_polyline(sim_unl, self.accent_alt())
        unl_lbl = self.make_text("Unlimited (overshoots)", color=self.accent_alt()).scale(0.76).next_to(fr, UP, buff=0.12)
        self.play_for_beat(6, Transform(num_curve, unl_curve), Transform(sch_lbl, unl_lbl), frac=1.00)

        # Beat 7: TVD stability criterion on right panel
        eq_tvd = MathTex(r"\mathrm{TV}(u^{n+1}) \le \mathrm{TV}(u^n)", font_size=32, color=ManimColor("#4ADE80")).move_to([3.55, -0.55, 0.0])
        self.play_for_beat(7, Write(eq_tvd), frac=1.00)

        # Beat 8: Swap right panel cleanly to real framed Sweby TVD wedge chart!
        ax_sw = Axes(
            x_range=[-0.5, 4.0, 1.0], y_range=[-0.15, 2.30, 0.5],
            x_length=4.9, y_length=3.60,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([3.45, 0.12, 0.0])
        fr_sw = _frame_axes(self, ax_sw, (-0.5, 4.0), (-0.15, 2.30), 2.0)
        sw_title = self.make_text("Sweby TVD wedge", color=self.ink()).scale(0.76).next_to(fr_sw, UP, buff=0.12)
        r_ax_l = self.make_math("r", color=self.ink()).next_to(fr_sw, DOWN, buff=0.12)
        sw_wedge = Polygon(
            ax_sw.c2p(0.0, 0.0), ax_sw.c2p(0.5, 1.0), ax_sw.c2p(1.0, 1.0),
            ax_sw.c2p(2.0, 2.0), ax_sw.c2p(4.0, 2.0), ax_sw.c2p(4.0, 1.0),
            ax_sw.c2p(1.0, 1.0), ax_sw.c2p(0.0, 0.0),
            fill_color=ManimColor("#4ADE80"), fill_opacity=0.26,
            stroke_color=ManimColor("#4ADE80"), stroke_width=1.8)
        pt_11 = Dot(ax_sw.c2p(1.0, 1.0), radius=0.075, color=self.ink())
        self.play_for_beat(
            8,
            FadeOut(eq_ri), FadeOut(r_note), FadeOut(eq_tvd),
            FadeIn(fr_sw), FadeIn(sw_title), FadeIn(r_ax_l), FadeIn(sw_wedge), FadeIn(pt_11),
            frac=1.00)

        # Beat 9: Highlight psi(r) = 0 flat floor for r <= 0
        neg_zero = Line(ax_sw.c2p(-0.5, 0.0), ax_sw.c2p(0.0, 0.0), color=self.accent_alt(), stroke_width=5.0)
        self.play_for_beat(9, Create(neg_zero), frac=0.50)
        self.play_for_beat(9, Indicate(neg_zero, color=self.accent_alt()), frac=1.00)

        # Beat 10: Plot Minmod, Van Leer, and Superbee curves inside Sweby wedge!
        rs_sw = np.linspace(0.0, 4.0, 90)
        def lim_curve(name, col):
            pts = [ax_sw.c2p(r, limiter_psi(name, r)) for r in rs_sw]
            return VGroup(*[Line(pts[i], pts[i + 1], color=col, stroke_width=3.6) for i in range(len(pts) - 1)])

        c_mm = lim_curve("minmod", self.highlight())
        c_vl = lim_curve("vanleer", self.accent())
        c_sb = lim_curve("superbee", ManimColor("#4ADE80"))
        l_mm = MathTex(r"\text{Minmod}", font_size=22, color=self.highlight()).move_to(ax_sw.c2p(3.15, 0.78))
        l_vl = MathTex(r"\text{Van Leer}", font_size=22, color=self.accent()).move_to(ax_sw.c2p(3.10, 1.36))
        l_sb = MathTex(r"\text{Superbee}", font_size=22, color=ManimColor("#4ADE80")).move_to(ax_sw.c2p(3.05, 2.15))
        self.play_for_beat(10, Create(c_mm), Create(c_vl), Create(c_sb), FadeIn(l_mm), FadeIn(l_vl), FadeIn(l_sb), frac=1.00)

        # Beat 11: Transform left advection curve smoothly -> Van Leer -> Superbee (sharp & TVD!)
        vl_curve = adv_polyline(sim_vl, self.accent())
        sb_curve = adv_polyline(sim_sb, ManimColor("#4ADE80"))
        sb_lbl = self.make_text("Superbee (TVD sharp)", color=ManimColor("#4ADE80")).scale(0.76).next_to(fr, UP, buff=0.12)
        self.play_for_beat(11, Transform(num_curve, vl_curve), frac=0.45)
        self.play_for_beat(11, Transform(num_curve, sb_curve), Transform(sch_lbl, sb_lbl), frac=1.00)

        # Beat 12: Clean handoff into 3D Unstructured Polygonal Meshes (s14)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr), FadeOut(x0_l), FadeOut(x1_l), FadeOut(sch_lbl),
            FadeOut(ex_adv), FadeOut(num_curve), FadeOut(fr_sw), FadeOut(sw_title), FadeOut(r_ax_l),
            FadeOut(sw_wedge), FadeOut(pt_11), FadeOut(neg_zero),
            FadeOut(c_mm), FadeOut(c_vl), FadeOut(c_sb), FadeOut(l_mm), FadeOut(l_vl), FadeOut(l_sb), FadeOut(eq_muscl))


# ---------------------------------------------------------------------------
# Scene 14: 3D Unstructured Prismatic Polygonal Cells & Skewness Split (12 beats)
# ---------------------------------------------------------------------------

class UnstructuredPolygonsScene(SciVid3DScene):
    scene_id = "s14_unstructured_polygons"
    default_duration_s = 84.0

    def construct(self):
        from manim import (
            Arrow3D, DEGREES, DOWN, FadeIn, FadeOut, Indicate, ManimColor,
            MathTex, OUT, Polygon, RIGHT, Rotate, Transform, UP, VGroup, Write)

        self.set_camera_orientation(phi=56 * DEGREES, theta=-62 * DEGREES)

        headline = self.make_text("Face splits fix skewness on any polygon")
        headline.to_edge(UP, buff=0.38)
        self.add_fixed_in_frame_mobjects(headline)
        headline.set_opacity(0.0)

        # 1:1:1 3D wireframe cube shifted left in world space
        cx, cy, cz = -1.75, -0.05, 0.0
        cube = _make_cube_wireframe(center=(cx, cy, cz), side=3.20, color="#8FA4C2", stroke_width=1.2)

        def build_prism(verts_2d, col_hex, op=0.42, z_lo=-0.55, z_hi=0.55, scale=0.68):
            grp = VGroup()
            pts_b = [np.array([cx + p[0] * scale, cy + p[1] * scale, cz + z_lo]) for p in verts_2d]
            pts_t = [np.array([cx + p[0] * scale, cy + p[1] * scale, cz + z_hi]) for p in verts_2d]
            bot = Polygon(*pts_b, fill_color=ManimColor(col_hex), fill_opacity=op * 0.7, stroke_color=ManimColor("#ECF2F8"), stroke_width=1.2)
            top = Polygon(*pts_t, fill_color=ManimColor(col_hex), fill_opacity=op, stroke_color=ManimColor("#ECF2F8"), stroke_width=1.6)
            bot.set_shade_in_3d(False)
            top.set_shade_in_3d(False)
            grp.add(bot, top)
            n = len(verts_2d)
            for i in range(n):
                j = (i + 1) % n
                side = Polygon(
                    pts_b[i], pts_b[j], pts_t[j], pts_t[i],
                    fill_color=ManimColor(col_hex), fill_opacity=op * 0.85,
                    stroke_color=ManimColor("#ECF2F8"), stroke_width=1.2)
                side.set_shade_in_3d(False)
                grp.add(side)
            return grp

        dec0 = skewed_hex_decomposition(skew=0.0, face_idx=0)
        dec1 = skewed_hex_decomposition(skew=0.48, face_idx=0)
        sc = 0.68

        def to3d(pt2, z=0.62):
            return np.array([cx + float(pt2[0]) * sc, cy + float(pt2[1]) * sc, cz + z])

        prism_p0 = build_prism(dec0["inner"], "#34A8CC", op=0.48)
        prism_n0 = build_prism(dec0["neighbor"], "#F7C948", op=0.32)
        prism_p1 = build_prism(dec1["inner"], "#34A8CC", op=0.48)
        prism_n1 = build_prism(dec1["neighbor"], "#F7C948", op=0.32)

        sf_arr0 = _vec_arrow3d(to3d(dec0["face_mid"]), to3d(dec0["face_mid"] + 0.90 * dec0["sf"]), color=self.accent_alt())
        dpn_arr0 = _vec_arrow3d(to3d(dec0["centroid_p"]), to3d(dec0["centroid_n"]), color=self.ink())

        sf_arr1 = _vec_arrow3d(to3d(dec1["face_mid"]), to3d(dec1["face_mid"] + 0.90 * dec1["sf"]), color=self.accent_alt())
        dpn_arr1 = _vec_arrow3d(to3d(dec1["centroid_p"]), to3d(dec1["centroid_n"]), color=self.ink())
        ef_arr1 = _vec_arrow3d(to3d(dec1["face_mid"]), to3d(dec1["face_mid"] + 0.90 * dec1["ef"]), color=ManimColor("#4ADE80"))
        tf_arr1 = _vec_arrow3d(to3d(dec1["face_mid"] + 0.90 * dec1["ef"]), to3d(dec1["face_mid"] + 0.90 * dec1["sf"]), color=self.highlight())

        # Beat 0: Headline + 1:1:1 wireframe cube
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(cube), frac=1.00)

        # Beat 1: Reveal 3D owner prism P and neighbor prism N
        pn_tag = MathTex(r"\text{Cells } P \text{ and } N", font_size=34, color=self.accent()).move_to([3.55, 1.80, 0.0])
        self.add_fixed_in_frame_mobjects(pn_tag)
        pn_tag.set_opacity(0.0)
        self.play_for_beat(1, FadeIn(prism_p0), FadeIn(prism_n0), pn_tag.animate.set_opacity(1.0), frac=1.00)

        # Beat 2: Draw face-area vector S_f = |f| n_f on shared face
        sf_tag = MathTex(r"\mathbf{S}_f = |f|\,\mathbf{n}_f", font_size=32, color=self.accent_alt()).move_to([3.55, 1.00, 0.0])
        self.add_fixed_in_frame_mobjects(sf_tag)
        sf_tag.set_opacity(0.0)
        self.play_for_beat(2, FadeIn(sf_arr0), sf_tag.animate.set_opacity(1.0), frac=1.00)

        # Beat 3: Draw centroid connector d_PN aligned straight with S_f
        self.play_for_beat(3, FadeIn(dpn_arr0), frac=1.00)

        # Beat 4: Orthogonal angle readout theta_f = 0.0 deg
        th_tag = MathTex(r"\theta_f = 0.0^\circ\;\;(\text{orthogonal})", font_size=30, color=ManimColor("#4ADE80")).move_to([3.55, 0.18, 0.0])
        self.add_fixed_in_frame_mobjects(th_tag)
        th_tag.set_opacity(0.0)
        self.play_for_beat(4, th_tag.animate.set_opacity(1.0), frac=1.00)

        # Beat 5: Shear 3D prisms to skew = 0.48 -> d_PN tilts away from S_f!
        th_skew = MathTex(rf"\theta_f = {dec1['theta_deg']:.1f}^\circ\;\;(\text{{skewed}})", font_size=30, color=self.accent_alt()).move_to([3.55, 0.18, 0.0])
        self.add_fixed_in_frame_mobjects(th_skew)
        th_skew.set_opacity(0.0)
        self.play_for_beat(
            5,
            Transform(prism_p0, prism_p1), Transform(prism_n0, prism_n1),
            Transform(sf_arr0, sf_arr1), Transform(dpn_arr0, dpn_arr1),
            th_tag.animate.set_opacity(0.0), th_skew.animate.set_opacity(1.0),
            frac=1.00)

        # Beat 6: Highlight non-orthogonality error risk
        self.play_for_beat(6, Indicate(th_skew, color=self.accent_alt()), frac=1.00)

        # Beat 7: Over-relaxed face split S_f = E_f + T_f at bottom + draw E_f and T_f 3D arrows!
        eq_split = VGroup(
            MathTex(r"\mathbf{S}_f", font_size=38, color=self.accent_alt()),
            MathTex(r"=", font_size=38, color=self.ink()),
            MathTex(r"\mathbf{E}_f", font_size=38, color=ManimColor("#4ADE80")),
            MathTex(r"+", font_size=38, color=self.ink()),
            MathTex(r"\mathbf{T}_f", font_size=38, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.30)
        self.add_fixed_in_frame_mobjects(eq_split)
        self.play_for_beat(7, FadeIn(ef_arr1), FadeIn(tf_arr1), Write(eq_split), frac=1.00)

        # Beat 8: Orthogonal component formula E_f on right HUD
        eq_ef = MathTex(r"\mathbf{E}_f = \frac{|\mathbf{S}_f|^2}{\mathbf{d}_{PN}\cdot\mathbf{S}_f}\,\mathbf{d}_{PN}", font_size=30, color=ManimColor("#4ADE80")).move_to([3.55, -0.72, 0.0])
        self.add_fixed_in_frame_mobjects(eq_ef)
        eq_ef.set_opacity(0.0)
        self.play_for_beat(8, eq_ef.animate.set_opacity(1.0), frac=1.00)

        # Beat 9: Face gradient formula splitting matrix part E_f and cross-diffusion part T_f
        eq_grad = MathTex(r"(\nabla u)_f\cdot\mathbf{S}_f = |\mathbf{E}_f|\frac{\bar{u}_N-\bar{u}_P}{|\mathbf{d}_{PN}|} + \overline{\nabla u}_f\cdot\mathbf{T}_f", font_size=24, color=self.ink()).move_to([3.55, -1.62, 0.0])
        self.add_fixed_in_frame_mobjects(eq_grad)
        eq_grad.set_opacity(0.0)
        self.play_for_beat(9, eq_grad.animate.set_opacity(1.0), frac=1.00)

        # Beat 10: Gentle 3D rotation + closed-cell conservation check ||sum S_f|| = 0
        all_3d = VGroup(cube, prism_p0, prism_n0, sf_arr0, dpn_arr0, ef_arr1, tf_arr1)
        cs_val = float(dec1["closed_sum_norm"])
        if cs_val <= 1e-18:
            cs_tex = "0"
        else:
            m_c, e_c = f"{cs_val:.1e}".split("e")
            cs_tex = rf"{m_c} \times 10^{{{int(e_c)}}}"
        chk_tag = MathTex(rf"\left\|\sum \mathbf{{S}}_f\right\| = {cs_tex}", font_size=28, color=ManimColor("#4ADE80")).move_to([3.55, -2.35, 0.0])
        self.add_fixed_in_frame_mobjects(chk_tag)
        chk_tag.set_opacity(0.0)
        self.play_for_beat(10, Rotate(all_3d, angle=0.38, axis=OUT, about_point=np.array([cx, cy, cz])), chk_tag.animate.set_opacity(1.0), frac=1.00)

        # Beat 11: Clean handoff into Full FVM Recap & Studio CTA (s15)
        self.fade_out_at_end(
            FadeOut(all_3d),
            headline.animate.set_opacity(0.0), pn_tag.animate.set_opacity(0.0),
            sf_tag.animate.set_opacity(0.0), th_skew.animate.set_opacity(0.0),
            eq_ef.animate.set_opacity(0.0), eq_grad.animate.set_opacity(0.0),
            chk_tag.animate.set_opacity(0.0), eq_split.animate.set_opacity(0.0))


# ---------------------------------------------------------------------------
# Scene 15: Full FVM 4-Stage Roadmap & URL-Free Closing Studio Card (10 beats)
# ---------------------------------------------------------------------------

class FvmRecapCtaScene(SciVidScene):
    scene_id = "s15_tvd_and_recap"
    default_duration_s = 64.0

    def construct(self):
        from manim import (
            Arrow, FadeIn, FadeOut, Line, ManimColor, Polygon,
            Rectangle, RoundedRectangle, UP, VGroup)

        headline = self.make_text("Explore the full eighteen-slide finite volume studio")
        headline.to_edge(UP, buff=0.40)

        # 4 clean pipeline cards matching house style (ZERO URLs!)
        card_specs = [
            ("Balance", self.accent()),
            ("Fluxes", self.highlight()),
            ("Shocks", self.accent_alt()),
            ("TVD & Meshes", ManimColor("#4ADE80")),
        ]
        card_xs = [-4.65, -1.55, 1.55, 4.65]
        cards = VGroup()
        borders = []
        for idx, ((title_txt, col), cx) in enumerate(zip(card_specs, card_xs)):
            box = RoundedRectangle(
                corner_radius=0.14, width=2.82, height=2.45,
                fill_color=ManimColor("#161D2B"), fill_opacity=0.95,
                stroke_color=ManimColor("#3A4760"), stroke_width=2.0)
            box.move_to([cx, 0.62, 0.0])
            cy_fig = 0.96
            if idx == 0:
                # Control volume box with inflow/outflow arrows
                mini = VGroup(
                    Rectangle(width=0.92, height=0.76, fill_color=col, fill_opacity=0.25, stroke_color=col, stroke_width=2.4).move_to([cx, cy_fig, 0.0]),
                    Arrow([cx - 1.05, cy_fig, 0.0], [cx - 0.50, cy_fig, 0.0], buff=0.0, color=ManimColor("#4ADE80"), stroke_width=3.2),
                    Arrow([cx + 0.50, cy_fig, 0.0], [cx + 1.05, cy_fig, 0.0], buff=0.0, color=self.accent_alt(), stroke_width=3.2),
                )
            elif idx == 1:
                # Harmonic kinked curve & upwind boundary layer icon
                mini = VGroup(
                    Line([cx - 0.85, cy_fig - 0.40, 0.0], [cx + 0.85, cy_fig - 0.40, 0.0], color=self.ink(), stroke_width=1.4),
                    Line([cx - 0.85, cy_fig - 0.40, 0.0], [cx - 0.85, cy_fig + 0.40, 0.0], color=self.ink(), stroke_width=1.4),
                    Line([cx - 0.80, cy_fig - 0.36, 0.0], [cx, cy_fig - 0.22, 0.0], color=col, stroke_width=3.2),
                    Line([cx, cy_fig - 0.22, 0.0], [cx + 0.80, cy_fig + 0.36, 0.0], color=col, stroke_width=3.2),
                )
            elif idx == 2:
                # Sharp Burgers shock step & Riemann arrow icon
                mini = VGroup(
                    Line([cx - 0.88, cy_fig + 0.30, 0.0], [cx + 0.05, cy_fig + 0.30, 0.0], color=col, stroke_width=3.4),
                    Line([cx + 0.05, cy_fig + 0.30, 0.0], [cx + 0.05, cy_fig - 0.30, 0.0], color=col, stroke_width=3.4),
                    Line([cx + 0.05, cy_fig - 0.30, 0.0], [cx + 0.88, cy_fig - 0.30, 0.0], color=col, stroke_width=3.4),
                    Arrow([cx - 0.55, cy_fig + 0.02, 0.0], [cx - 0.06, cy_fig + 0.02, 0.0], buff=0.0, color=self.highlight(), stroke_width=2.8),
                )
            else:
                # Unstructured hexagon polygon icon
                hex_pts = [
                    [cx + 0.54 * math.cos(k * math.pi / 3.0), cy_fig + 0.46 * math.sin(k * math.pi / 3.0), 0.0]
                    for k in range(6)
                ]
                mini = VGroup(
                    Polygon(*hex_pts, fill_color=col, fill_opacity=0.25, stroke_color=col, stroke_width=2.4),
                    Arrow([cx + 0.42, cy_fig + 0.24, 0.0], [cx + 0.88, cy_fig + 0.46, 0.0], buff=0.0, color=self.highlight(), stroke_width=2.8),
                )
            lbl = self.make_text(title_txt, color=self.ink()).scale(0.74).move_to([cx, -0.22, 0.0])
            borders.append((box, col))
            cards.add(VGroup(box, mini, lbl))

        cta_box = RoundedRectangle(
            corner_radius=0.14, width=11.0, height=1.10,
            fill_color=ManimColor("#141E30"), fill_opacity=0.95,
            stroke_color=self.highlight(), stroke_width=2.8).move_to([0.0, -1.78, 0.0])
        cta_txt = self.make_text("Hands-on Finite Volume Studio (18 Slides, 16 Labs)", color=self.highlight()).scale(0.90).move_to(cta_box.get_center())
        footer = self.make_text("Hands-on studio and open-source code linked below", color=self.accent()).scale(0.90).move_to([0.0, -2.92, 0.0])

        # Beat 0: Headline + 4 pipeline cards
        self.play_for_beat(0, FadeIn(headline), FadeIn(cards), frac=1.00)

        # Beat 1 & 2: Highlight Stage 1 (Balance & Telescoping Conservation)
        self.play_for_beat(1, borders[0][0].animate.set_stroke(borders[0][1], width=4.2), frac=1.00)
        self.play_for_beat(2, borders[0][0].animate.set_stroke(self.highlight(), width=3.8), frac=1.00)

        # Beat 3: Highlight Stage 2 (Fluxes)
        self.play_for_beat(
            3,
            borders[0][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            borders[1][0].animate.set_stroke(borders[1][1], width=4.2),
            frac=1.00)

        # Beat 4: Highlight Stage 3 (Shocks)
        self.play_for_beat(
            4,
            borders[1][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            borders[2][0].animate.set_stroke(borders[2][1], width=4.2),
            frac=1.00)

        # Beat 5: Highlight Stage 4 (TVD & Meshes)
        self.play_for_beat(
            5,
            borders[2][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            borders[3][0].animate.set_stroke(borders[3][1], width=4.2),
            frac=1.00)

        # Beat 6: Reset Stage 4 border & reveal gold studio CTA box
        self.play_for_beat(
            6,
            borders[3][0].animate.set_stroke(ManimColor("#3A4760"), width=2.0),
            FadeIn(cta_box), FadeIn(cta_txt), frac=1.00)

        # Beat 7: Reveal clean URL-free footer pointing to description below
        self.play_for_beat(7, FadeIn(footer), frac=1.00)

        # Beat 8: Gentle accent pulse on CTA border
        self.play_for_beat(8, cta_box.animate.set_stroke(self.accent(), width=3.6), frac=1.00)

        # Beat 9: Calm hold through warm sign-off then clean fade-out at end
        self.fade_out_at_end(FadeOut(headline), FadeOut(cards), FadeOut(cta_box), FadeOut(cta_txt), FadeOut(footer))
