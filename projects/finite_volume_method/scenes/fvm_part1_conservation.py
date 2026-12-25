"""Part I Manim scenes (s01 through s05): Conservation & Shocks, Control Volume Balance,
Gauss Divergence Theorem, Cell Averages & Faces, and Telescoping Conservation."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from fvm_solvers import (
    _cool_hex,
    _frame_axes,
    _heat_hex,
    _legend_entry,
    _make_bar_axes,
    _make_cube_wireframe,
    check_polygon_divergence,
    check_telescoping_conservation,
    compute_cell_averages,
    fvm_wave_profile,
    integrate_control_volume_balance,
    solve_burgers_step_compare,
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
# Scene 01: 3D Control Volume Box with Face Fluxes + Moving Shock (12 beats)
# ---------------------------------------------------------------------------

class ConservationShocksScene(SciVid3DScene):
    scene_id = "s01_conservation_shocks"
    default_duration_s = 84.0

    def construct(self):
        from manim import (
            Arrow, Arrow3D, Create, DEGREES, DashedVMobject, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, Line, ManimColor, MathTex, OUT, Polygon, Prism, RIGHT,
            Rotate, Transform, UP, VGroup, Write)

        self.set_camera_orientation(phi=58 * DEGREES, theta=-56 * DEGREES)

        headline = self.make_text("Balanced face fluxes lock moving shocks")
        headline.to_edge(UP, buff=0.38)
        self.add_fixed_in_frame_mobjects(headline)
        headline.set_opacity(0.0)

        # 1:1:1 3D wireframe cube enclosing a 3D control volume with moving shock wall
        cube = _make_cube_wireframe(center=(0.0, 0.0, 0.0), side=3.20, color="#8FA4C2", stroke_width=1.2)

        def build_shock_box(split_frac=0.42):
            bx = 2.40
            by = 1.50
            bz = 1.50
            w_l = max(0.25, bx * float(split_frac))
            w_r = max(0.25, bx - w_l)
            x_left = -0.5 * bx
            p_left = Prism(dimensions=[w_l, by, bz])
            p_left.move_to([x_left + 0.5 * w_l, 0.0, 0.0])
            p_left.set_fill(ManimColor("#FC6255"), opacity=0.74)
            p_left.set_stroke(ManimColor("#F7C948"), width=1.4, opacity=0.85)
            p_right = Prism(dimensions=[w_r, by, bz])
            p_right.move_to([x_left + w_l + 0.5 * w_r, 0.0, 0.0])
            p_right.set_fill(ManimColor("#34A8CC"), opacity=0.52)
            p_right.set_stroke(ManimColor("#ECF2F8"), width=1.1, opacity=0.70)
            shock_x = x_left + w_l
            wall = Polygon(
                [shock_x, -0.5 * by, -0.5 * bz], [shock_x, 0.5 * by, -0.5 * bz],
                [shock_x, 0.5 * by, 0.5 * bz], [shock_x, -0.5 * by, 0.5 * bz],
                fill_color=ManimColor("#F7C948"), fill_opacity=0.82,
                stroke_color=ManimColor("#FFF3B0"), stroke_width=2.4)
            wall.set_shade_in_3d(False)
            return VGroup(p_left, p_right, wall)

        box_0 = build_shock_box(split_frac=0.18)
        box_1 = build_shock_box(split_frac=0.76)
        box_2 = build_shock_box(split_frac=0.84)

        flux_in = VGroup(
            _vec_arrow3d([-2.25, -0.35, 0.25], [-1.25, -0.35, 0.25], color=self.highlight()),
            _vec_arrow3d([-2.25, 0.35, -0.25], [-1.25, 0.35, -0.25], color=self.highlight()),
        )
        flux_out = VGroup(
            _vec_arrow3d([1.25, -0.35, 0.25], [2.15, -0.35, 0.25], color=self.accent()),
            _vec_arrow3d([1.25, 0.35, -0.25], [2.15, 0.35, -0.25], color=self.accent()),
        )

        # Beat 0: Headline + 1:1:1 wireframe cube + 3D fluid control volume with shock
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(cube), FadeIn(box_0), frac=0.45)
        self.begin_ambient_camera_rotation(rate=0.055)
        self.play_for_beat(0, frac=1.00)

        # Beat 1: Glowing face flux arrows + smooth shock sweep across the ENTIRE beat
        self.play_for_beat(1, FadeIn(flux_in), FadeIn(flux_out), frac=0.22)
        self.play_for_beat(1, Transform(box_0, box_1), frac=1.00, max_anim_s=None)

        # Beat 2: Continued smooth 3D orbit + shock cresting & glowing face balance
        cv_3d = VGroup(cube, box_0, flux_in, flux_out)
        self.play_for_beat(
            2,
            Transform(box_0, box_2),
            Indicate(flux_in, color=self.highlight(), scale_factor=1.04),
            Indicate(flux_out, color=self.accent(), scale_factor=1.04),
            frac=1.00, max_anim_s=2.4)

        # Beat 3: Bottom Burgers conservation law (split cleanly around "=")
        pde_lhs = MathTex(
            r"\frac{\partial u}{\partial t}", r"+",
            r"\frac{\partial}{\partial x}\!\left(", r"\frac{1}{2}u^2", r"\right)",
            font_size=38, color=self.ink())
        pde_lhs[0].set_color(self.accent())
        pde_lhs[3].set_color(self.highlight())
        eq_pde = VGroup(pde_lhs, MathTex("=", font_size=38, color=self.ink()), MathTex("0", font_size=38, color=self.ink())).arrange(RIGHT, buff=0.24)
        eq_pde.to_edge(DOWN, buff=0.32)
        self.add_fixed_in_frame_mobjects(eq_pde)
        self.play_for_beat(3, Write(eq_pde), frac=1.00)

        # Beat 4: Indicate u, x, t part
        self.play_for_beat(4, Indicate(pde_lhs[0], color=self.accent()), frac=1.00)

        # Beat 5: Indicate physical flux f(u) = 1/2 u^2
        self.play_for_beat(5, Indicate(pde_lhs[3], color=self.highlight()), frac=1.00)

        # Beat 6: Switch cleanly to top-down 2D view & show non-conservative point form
        self.stop_ambient_camera_rotation()
        self.move_camera(phi=0 * DEGREES, theta=-90 * DEGREES, run_time=0.85)
        eq_non = MathTex(r"u_t + u\, u_x = 0", font_size=36, color=self.accent_alt()).move_to([3.85, 1.55, 0.0])
        self.add_fixed_in_frame_mobjects(eq_non)
        self.play_for_beat(6, FadeOut(cv_3d), Write(eq_non), frac=1.00)

        # Beat 7: Real 1D Burgers step comparison plot (exact dashed step x_s(t))
        sim = solve_burgers_step_compare(n_cells=60, t_target=0.55, x0=0.20, u_left=1.0, u_right=0.2)
        ax, _, fr = _make_bar_axes(self, center=(-2.15, 0.02, 0.0), x_len=7.2, y_len=3.9, y_range=(0.0, 1.22, 0.4))
        x0_l = self.make_math("0", color=self.ink()).next_to(ax.c2p(0.0, 0.0), DOWN, buff=0.12)
        x1_l = self.make_math("1", color=self.ink()).next_to(ax.c2p(1.0, 0.0), DOWN, buff=0.12)
        xs_ex = sim["xs_exact"]
        exact_path = VGroup(
            Line(ax.c2p(0.0, 1.0), ax.c2p(xs_ex, 1.0), color=self.ink(), stroke_width=2.6),
            Line(ax.c2p(xs_ex, 1.0), ax.c2p(xs_ex, 0.2), color=self.ink(), stroke_width=2.6),
            Line(ax.c2p(xs_ex, 0.2), ax.c2p(1.0, 0.2), color=self.ink(), stroke_width=2.6),
        )
        exact_dashed = VGroup(*[DashedVMobject(seg, num_dashes=max(8, int(seg.get_length() * 6))) for seg in exact_path])
        leg_ex = _legend_entry(self, "Exact shock", self.ink()).move_to([3.85, 0.65, 0.0])
        self.add_fixed_in_frame_mobjects(fr, x0_l, x1_l, exact_dashed, leg_ex)
        fr.set_fill(opacity=0.0)
        fr.set_stroke(opacity=0.0)
        for m in (x0_l, x1_l, exact_dashed, leg_ex):
            m.set_opacity(0.0)
        self.play_for_beat(
            7,
            fr.animate.set_stroke(opacity=1.0), x0_l.animate.set_opacity(1.0),
            x1_l.animate.set_opacity(1.0), exact_dashed.animate.set_opacity(1.0),
            leg_ex.animate.set_opacity(1.0), frac=1.00)

        # Beat 8: Red non-conservative point curve lagging visibly behind exact x_s(t)
        dx = sim["dx"]
        centers = sim["centers"]
        non_pts = [ax.c2p(centers[i], sim["u_non"][i]) for i in range(len(centers))]
        non_curve = VGroup(*[Line(non_pts[i], non_pts[i + 1], color=self.accent_alt(), stroke_width=4.0) for i in range(len(non_pts) - 1)])
        lag_arr = Arrow(ax.c2p(sim["pos_non"] + 0.01, 0.60), ax.c2p(xs_ex - 0.01, 0.60), buff=0.0, color=self.accent_alt(), stroke_width=3.6)
        leg_non = _legend_entry(self, "Point form", self.accent_alt()).next_to(leg_ex, DOWN, buff=0.26, aligned_edge=LEFT)
        self.add_fixed_in_frame_mobjects(non_curve, lag_arr, leg_non)
        for m in (non_curve, lag_arr, leg_non):
            m.set_opacity(0.0)
        self.play_for_beat(8, non_curve.animate.set_opacity(1.0), lag_arr.animate.set_opacity(1.0), leg_non.animate.set_opacity(1.0), frac=1.00)

        # Beat 9: Cyan conservative FVM curve locking straight onto exact shock front
        fvm_pts = [ax.c2p(centers[i], sim["u_fvm"][i]) for i in range(len(centers))]
        fvm_curve = VGroup(*[Line(fvm_pts[i], fvm_pts[i + 1], color=self.accent(), stroke_width=4.4) for i in range(len(fvm_pts) - 1)])
        leg_fvm = _legend_entry(self, "Conservative FVM", self.accent()).next_to(leg_non, DOWN, buff=0.26, aligned_edge=LEFT)
        self.add_fixed_in_frame_mobjects(fvm_curve, leg_fvm)
        for m in (fvm_curve, leg_fvm):
            m.set_opacity(0.0)
        self.play_for_beat(9, fvm_curve.animate.set_opacity(1.0), leg_fvm.animate.set_opacity(1.0), frac=1.00)

        # Beat 10: Exact shock speed readout s = 0.60
        spd_tag = MathTex(r"s = \frac{u_L + u_R}{2} = 0.60", font_size=34, color=self.highlight()).move_to([3.85, -1.52, 0.0])
        self.add_fixed_in_frame_mobjects(spd_tag)
        spd_tag.set_opacity(0.0)
        self.play_for_beat(10, spd_tag.animate.set_opacity(1.0), frac=0.50)
        self.play_for_beat(10, Indicate(spd_tag, color=self.highlight()), frac=1.00)

        # Beat 11: Clean handoff into Control Volume Balance (s02)
        self.fade_out_at_end(
            headline.animate.set_opacity(0.0), eq_pde.animate.set_opacity(0.0),
            eq_non.animate.set_opacity(0.0), fr.animate.set_stroke(opacity=0.0),
            x0_l.animate.set_opacity(0.0), x1_l.animate.set_opacity(0.0),
            exact_dashed.animate.set_opacity(0.0), non_curve.animate.set_opacity(0.0),
            lag_arr.animate.set_opacity(0.0), fvm_curve.animate.set_opacity(0.0),
            leg_ex.animate.set_opacity(0.0), leg_non.animate.set_opacity(0.0),
            leg_fvm.animate.set_opacity(0.0), spd_tag.animate.set_opacity(0.0))


# ---------------------------------------------------------------------------
# Scene 02: Control Volume Balance (Inflow, Outflow, Source & Storage) (11 beats)
# ---------------------------------------------------------------------------

class ControlVolumeBalanceScene(SciVidScene):
    scene_id = "s02_control_volume_balance"
    default_duration_s = 78.0

    def construct(self):
        from manim import (
            Arrow, Axes, Create, DOWN, FadeIn, FadeOut, Indicate, LEFT, Line,
            ManimColor, MathTex, Rectangle, RIGHT, Transform, UP, VGroup, Write)

        headline = self.make_text("Storage changes by face flow plus source")
        headline.to_edge(UP, buff=0.38)

        # Left control volume box Omega_i
        bx, by, bw, bh = -3.15, 0.12, 2.75, 2.75
        box_frame = Rectangle(width=bw, height=bh, color=self.ink(), stroke_width=2.8).move_to([bx, by, 0.0])
        box_title = MathTex(r"\Omega_i", font_size=36, color=self.ink()).next_to(box_frame, UP, buff=0.14)

        def make_fill(frac):
            h_f = max(0.08, min(1.0, float(frac)) * (bh - 0.08))
            rect = Rectangle(
                width=bw - 0.08, height=h_f,
                fill_color=self.accent(), fill_opacity=0.32,
                stroke_color=self.accent(), stroke_width=2.2)
            rect.move_to([bx, by - 0.5 * bh + 0.04 + 0.5 * h_f, 0.0])
            return rect

        fill_0 = make_fill(0.45)
        u_lbl = MathTex(r"u", font_size=36, color=self.accent()).move_to([bx, by - 0.35, 0.0])

        # Beat 0: Headline + control volume box Omega_i
        self.play_for_beat(0, FadeIn(headline), Create(box_frame), FadeIn(box_title), FadeIn(fill_0), FadeIn(u_lbl), frac=1.00)

        # Beat 1: Highlight storage interior (scale_factor=1.0 avoids touching Omega_i)
        self.play_for_beat(1, Indicate(box_frame, color=self.highlight(), scale_factor=1.0), frac=1.00)

        # Beat 2: Bottom balance equation (cleanly spaced with VGroup around "=")
        eq_lhs = MathTex(r"\frac{d}{dt}\int_{\Omega_i} u\, dV", font_size=38, color=self.accent())
        eq_eq = MathTex(r"=", font_size=38, color=self.ink())
        eq_flr = MathTex(r"F_L - F_R", font_size=38, color=self.highlight())
        eq_src = MathTex(r"+ \int_{\Omega_i} S\, dV", font_size=38, color=ManimColor("#4ADE80"))
        eq_full = VGroup(eq_lhs, eq_eq, eq_flr, eq_src).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.32)
        self.play_for_beat(2, Write(eq_lhs), frac=1.00)

        # Beat 3: Left inflow F_L (cyan) and right outflow F_R (coral)
        arr_l = Arrow([bx - 0.5 * bw - 1.55, by, 0.0], [bx - 0.5 * bw - 0.08, by, 0.0], buff=0.0, color=self.accent(), stroke_width=5.0)
        lab_fl = MathTex(r"F_L", font_size=34, color=self.accent()).next_to(arr_l, UP, buff=0.12)
        arr_r = Arrow([bx + 0.5 * bw + 0.08, by, 0.0], [bx + 0.5 * bw + 1.15, by, 0.0], buff=0.0, color=self.accent_alt(), stroke_width=5.0)
        lab_fr = MathTex(r"F_R", font_size=34, color=self.accent_alt()).next_to(arr_r, UP, buff=0.12)
        self.play_for_beat(3, Create(arr_l), FadeIn(lab_fl), Create(arr_r), FadeIn(lab_fr), Write(eq_eq), Write(eq_flr), frac=1.00)

        # Beat 4: Internal source S inside the box + source integral term
        src_badge = MathTex(r"+S", font_size=34, color=ManimColor("#4ADE80")).move_to([bx, by + 0.65, 0.0])
        self.play_for_beat(4, FadeIn(src_badge), Write(eq_src), frac=1.00)

        # Beat 5: Right framed storage chart u_bar(t) rising when F_L > F_R (real ODE solver)
        ax = Axes(
            x_range=[0.0, 2.0, 0.5], y_range=[0.0, 1.05, 0.5],
            x_length=4.8, y_length=2.85,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([3.45, -0.05, 0.0])
        fr = _frame_axes(self, ax, (0.0, 2.0), (0.0, 1.05), 2.0)
        ax_t = self.make_math("t", color=self.ink()).next_to(fr, DOWN, buff=0.12)
        ax_y = MathTex(r"\bar{u}_i(t)", font_size=32, color=self.accent()).next_to(fr, UP, buff=0.12)

        rise = integrate_control_volume_balance(f_in=2.4, f_out=1.6, source=0.0, u0=0.45, dt=0.05, n_steps=40, dx=4.0)
        pts_rise = [ax.c2p(t, u) for t, u in zip(rise["ts"], rise["u_bar"])]
        curve_u = VGroup(*[Line(pts_rise[k], pts_rise[k + 1], color=self.accent(), stroke_width=4.2) for k in range(len(pts_rise) - 1)])
        fill_hi = make_fill(float(rise["u_bar"][-1]))
        self.play_for_beat(5, FadeIn(fr), FadeIn(ax_t), FadeIn(ax_y), Create(curve_u), Transform(fill_0, fill_hi), frac=1.00)

        # Beat 6: Raise outflow F_R to match inflow -> steady flat curve!
        arr_r_bal = Arrow([bx + 0.5 * bw + 0.08, by, 0.0], [bx + 0.5 * bw + 1.55, by, 0.0], buff=0.0, color=self.accent_alt(), stroke_width=5.0)
        flat = integrate_control_volume_balance(f_in=2.4, f_out=2.4, source=0.0, u0=float(rise["u_bar"][-1]), dt=0.05, n_steps=40, dx=4.0)
        pts_flat = [ax.c2p(t, u) for t, u in zip(flat["ts"], flat["u_bar"])]
        curve_flat = VGroup(*[Line(pts_flat[k], pts_flat[k + 1], color=self.highlight(), stroke_width=4.2) for k in range(len(pts_flat) - 1)])
        self.play_for_beat(6, Transform(arr_r, arr_r_bal), Transform(curve_u, curve_flat), frac=1.00)

        # Beat 7: Steady balance readout d u_bar / dt = 0
        steady_tag = MathTex(r"\frac{d\bar{u}_i}{dt} = 0\;\;(\text{steady})", font_size=30, color=self.highlight()).move_to([3.45, 2.38, 0.0])
        self.play_for_beat(7, Write(steady_tag), frac=1.00)

        # Beat 8: Divide by cell measure |Omega_i| = dx -> cell-average rate ODE
        eq_ode = MathTex(
            r"\frac{d\bar{u}_i}{dt} = \frac{F_L - F_R}{\Delta x} + \bar{S}_i",
            font_size=32, color=self.accent()).move_to([3.45, 2.38, 0.0])
        self.play_for_beat(8, Transform(steady_tag, eq_ode), frac=1.00)

        # Beat 9: Highlight cell-average ODE & box balance cleanly
        self.play_for_beat(9, Indicate(steady_tag, color=self.highlight()), frac=1.00)

        # Beat 10: Clean handoff into 3D Gauss Divergence Theorem (s03)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(box_frame), FadeOut(box_title), FadeOut(fill_0),
            FadeOut(u_lbl), FadeOut(arr_l), FadeOut(lab_fl), FadeOut(arr_r), FadeOut(lab_fr),
            FadeOut(src_badge), FadeOut(fr), FadeOut(ax_t), FadeOut(ax_y), FadeOut(curve_u),
            FadeOut(steady_tag), FadeOut(eq_full))


# ---------------------------------------------------------------------------
# Scene 03: 3D Gauss Divergence Theorem (Volume Divergence -> Face Sums) (12 beats)
# ---------------------------------------------------------------------------

class GaussDivergenceScene(SciVid3DScene):
    scene_id = "s03_gauss_divergence"
    default_duration_s = 84.0

    def construct(self):
        from manim import (
            Arrow3D, DEGREES, DOWN, FadeIn, FadeOut, Indicate, ManimColor,
            MathTex, OUT, Prism, RIGHT, Rotate, Transform, UP, VGroup, Write)

        self.set_camera_orientation(phi=60 * DEGREES, theta=-52 * DEGREES)

        headline = self.make_text("Gauss turns volume divergence into face sums")
        headline.to_edge(UP, buff=0.38)
        self.add_fixed_in_frame_mobjects(headline)
        headline.set_opacity(0.0)

        # 1:1:1 3D wireframe cube shifted left in world space
        cx, cy, cz = -1.60, 0.0, 0.0
        cube = _make_cube_wireframe(center=(cx, cy, cz), side=3.15, color="#8FA4C2", stroke_width=1.2)
        cv_box = Prism(dimensions=[1.75, 1.75, 1.75]).move_to([cx, cy, cz])
        cv_box.set_fill(ManimColor("#34A8CC"), opacity=0.26)
        cv_box.set_stroke(ManimColor("#ECF2F8"), width=2.0, opacity=0.85)

        # Interior radial divergence arrows radiating from center
        in_dirs = [
            (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0),
            (0, 0, 1), (0, 0, -1), (0.7, 0.7, 0.2), (-0.7, -0.7, 0.2),
        ]
        div_small = VGroup(*[
            _vec_arrow3d(
                [cx + 0.14 * dx, cy + 0.14 * dy, cz + 0.14 * dz],
                [cx + 0.56 * dx, cy + 0.56 * dy, cz + 0.56 * dz],
                color=self.highlight())
            for dx, dy, dz in in_dirs
        ])
        div_big = VGroup(*[
            _vec_arrow3d(
                [cx + 0.16 * dx, cy + 0.16 * dy, cz + 0.16 * dz],
                [cx + 0.82 * dx, cy + 0.82 * dy, cz + 0.82 * dz],
                color=self.accent_alt())
            for dx, dy, dz in in_dirs
        ])

        # 6 face normal arrows n_f pointing out from the 6 faces of cv_box
        h_box = 0.875
        face_dirs = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
        norm_arrows = VGroup(*[
            _vec_arrow3d(
                [cx + h_box * dx, cy + h_box * dy, cz + h_box * dz],
                [cx + (h_box + 0.72) * dx, cy + (h_box + 0.72) * dy, cz + (h_box + 0.72) * dz],
                color=self.accent())
            for dx, dy, dz in face_dirs
        ])
        flux_arrows = VGroup(*[
            _vec_arrow3d(
                [cx + h_box * dx, cy + h_box * dy, cz + h_box * dz],
                [cx + (h_box + 1.05) * dx, cy + (h_box + 1.05) * dy, cz + (h_box + 1.05) * dz],
                color=ManimColor("#4ADE80"))
            for dx, dy, dz in face_dirs
        ])
        tang_arrow = _vec_arrow3d([cx - 0.55, cy, cz + h_box + 0.08], [cx + 0.55, cy, cz + h_box + 0.08], color=self.accent_alt())

        # Verify exact divergence check using real solver on unit square face projection
        sq_check = check_polygon_divergence(
            [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)],
            lambda x, y: (x + 0.35, y - 0.15), exact_div=2.0)

        # Beat 0: 1:1:1 wireframe cube + translucent 3D box Omega_i
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(cube), FadeIn(cv_box), frac=1.00)

        # Beat 1: Interior vector field q and divergence tag on right HUD
        tag_q = MathTex(r"\mathbf{q},\quad \nabla \cdot \mathbf{q} > 0", font_size=36, color=self.highlight()).move_to([3.55, 1.65, 0.0])
        self.add_fixed_in_frame_mobjects(tag_q)
        tag_q.set_opacity(0.0)
        self.play_for_beat(1, FadeIn(div_small), tag_q.animate.set_opacity(1.0), frac=1.00)

        # Beat 2: Expanding divergence source arrows inside volume
        self.play_for_beat(2, Transform(div_small, div_big), frac=1.00)

        # Beat 3: Bottom equation left side (volume divergence integral)
        eq_l = MathTex(r"\int_{\Omega_i} \nabla \cdot \mathbf{q}\, dV", font_size=36, color=self.highlight())
        eq_eq = MathTex(r"=", font_size=36, color=self.ink())
        eq_r = MathTex(r"\oint_{\partial\Omega_i} \mathbf{q}\cdot\mathbf{n}\, dA", font_size=36, color=self.accent())
        eq_gauss = VGroup(eq_l, eq_eq, eq_r).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.32)
        self.add_fixed_in_frame_mobjects(eq_gauss)
        eq_l.set_opacity(0.0)
        eq_eq.set_opacity(0.0)
        eq_r.set_opacity(0.0)
        self.play_for_beat(3, eq_l.animate.set_opacity(1.0), frac=1.00)

        # Beat 4: Complete Gauss surface integral on partial Omega_i
        self.play_for_beat(4, eq_eq.animate.set_opacity(1.0), eq_r.animate.set_opacity(1.0), cv_box.animate.set_stroke(self.accent(), width=3.0), frac=1.00)

        # Beat 5: Draw 6 face normals n_f pointing out from faces + rotate gently
        self.play_for_beat(5, FadeOut(div_small), FadeIn(norm_arrows), frac=0.55)
        scene_3d = VGroup(cube, cv_box, norm_arrows)
        self.play_for_beat(5, Rotate(scene_3d, angle=0.35, axis=OUT, about_point=np.array([cx, cy, cz])), frac=1.00)

        # Beat 6: Sideways tangential flow along wall gives zero dot product
        tag_tan = MathTex(r"\mathbf{q}_{\parallel}\cdot\mathbf{n} = 0", font_size=34, color=self.accent_alt()).move_to([3.55, 0.72, 0.0])
        self.add_fixed_in_frame_mobjects(tag_tan)
        tag_tan.set_opacity(0.0)
        self.play_for_beat(6, FadeIn(tang_arrow), tag_tan.animate.set_opacity(1.0), frac=1.00)

        # Beat 7: Convert boundary integral into discrete face sum sum (q_f . n_f)|f|
        eq_disc = VGroup(
            MathTex(r"\int_{\Omega_i} \nabla \cdot \mathbf{q}\, dV", font_size=34, color=self.highlight()),
            MathTex(r"\approx", font_size=34, color=self.ink()),
            MathTex(r"\sum_{f \in \partial\Omega_i} (\mathbf{q}_f \cdot \mathbf{n}_f)\, |f|", font_size=34, color=ManimColor("#4ADE80")),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.32)
        self.add_fixed_in_frame_mobjects(eq_disc)
        eq_disc.set_opacity(0.0)
        flux_arrows.rotate(0.35, axis=OUT, about_point=np.array([cx, cy, cz]))
        self.play_for_beat(
            7,
            FadeOut(tang_arrow), tag_tan.animate.set_opacity(0.0),
            FadeOut(norm_arrows), FadeIn(flux_arrows),
            eq_gauss.animate.set_opacity(0.0), eq_disc.animate.set_opacity(1.0),
            frac=1.00)

        # Beat 8: Smooth 3D rotation of glowing face flux vectors
        grp_flux = VGroup(cube, cv_box, flux_arrows)
        self.play_for_beat(8, Rotate(grp_flux, angle=0.45, axis=OUT, about_point=np.array([cx, cy, cz])), frac=1.00)

        # Beat 9: Face-area vector S_f = |f| n_f
        tag_sf = MathTex(r"\mathbf{S}_f = |f|\,\mathbf{n}_f", font_size=36, color=self.accent()).move_to([3.55, 0.55, 0.0])
        self.add_fixed_in_frame_mobjects(tag_sf)
        tag_sf.set_opacity(0.0)
        self.play_for_beat(9, tag_sf.animate.set_opacity(1.0), frac=1.00)

        # Beat 10: Closed cell geometric identity sum S_f = 0 + exact solver parity readout
        diff_val = float(sq_check["diff"])
        if diff_val <= 1e-18:
            diff_tex = "0"
        else:
            m_d, e_d = f"{diff_val:.1e}".split("e")
            diff_tex = rf"{m_d} \times 10^{{{int(e_d)}}}"
        tag_zero = MathTex(
            rf"\sum_{{f}} \mathbf{{S}}_f = \mathbf{{0}},\quad \text{{Diff}} = {diff_tex}",
            font_size=30, color=ManimColor("#4ADE80")).move_to([3.55, -0.55, 0.0])
        self.add_fixed_in_frame_mobjects(tag_zero)
        tag_zero.set_opacity(0.0)
        self.play_for_beat(10, tag_zero.animate.set_opacity(1.0), frac=0.50)
        self.play_for_beat(10, Indicate(tag_zero, color=ManimColor("#4ADE80")), frac=1.00)

        # Beat 11: Clean handoff into Cell Averages & Face Fluxes (s04)
        self.fade_out_at_end(
            FadeOut(grp_flux),
            headline.animate.set_opacity(0.0), tag_q.animate.set_opacity(0.0),
            tag_sf.animate.set_opacity(0.0), tag_zero.animate.set_opacity(0.0),
            eq_disc.animate.set_opacity(0.0))


# ---------------------------------------------------------------------------
# Scene 04: Cell Averages u_bar_i and Face Fluxes F_{i+1/2} (11 beats)
# ---------------------------------------------------------------------------

class CellAveragesFacesScene(SciVidScene):
    scene_id = "s04_cell_averages_faces"
    default_duration_s = 78.0

    def construct(self):
        from manim import (
            Arrow, Create, DashedLine, DOWN, FadeIn, FadeOut, Indicate,
            Line, ManimColor, MathTex, Polygon, RIGHT, Transform, UP, VGroup, Write)

        headline = self.make_text("Flat cell bars keep exact total area")
        headline.to_edge(UP, buff=0.38)

        ax, _, fr = _make_bar_axes(self, center=(-2.15, 0.02, 0.0), x_len=7.2, y_len=3.9, y_range=(0.0, 1.15, 0.5))
        x0_l = self.make_math("0", color=self.ink()).next_to(ax.c2p(0.0, 0.0), DOWN, buff=0.12)
        xL_l = self.make_math("L", color=self.ink()).next_to(ax.c2p(1.0, 0.0), DOWN, buff=0.12)
        wave = ax.plot(fvm_wave_profile, x_range=[0.0, 1.0], color=self.ink(), stroke_width=3.2)

        avg6 = compute_cell_averages(fvm_wave_profile, n_cells=6)
        avg12 = compute_cell_averages(fvm_wave_profile, n_cells=12)

        def build_bars(avg_data, fill_op=0.22):
            edges = avg_data["edges"]
            ubar = avg_data["u_bar"]
            bars = VGroup()
            caps = VGroup()
            divs = VGroup()
            for i in range(len(ubar)):
                p00 = ax.c2p(edges[i], 0.0)
                p10 = ax.c2p(edges[i + 1], 0.0)
                p11 = ax.c2p(edges[i + 1], ubar[i])
                p01 = ax.c2p(edges[i], ubar[i])
                bars.add(Polygon(p00, p10, p11, p01, fill_color=self.accent(), fill_opacity=fill_op, stroke_width=0.0))
                caps.add(Line(p01, p11, color=self.accent(), stroke_width=4.2))
                if i > 0:
                    divs.add(DashedLine(ax.c2p(edges[i], 0.0), ax.c2p(edges[i], 1.15), color=self.ink(), stroke_width=1.0, stroke_opacity=0.35))
            return bars, caps, divs

        bars6, caps6, divs6 = build_bars(avg6)
        bars12, caps12, divs12 = build_bars(avg12)

        # Beat 0: Framed 1D bar divided into 6 cells + smooth curve u(x)
        self.play_for_beat(0, FadeIn(headline), FadeIn(fr), FadeIn(x0_l), FadeIn(xL_l), FadeIn(divs6), Create(wave), frac=1.00)

        # Beat 1: Piecewise-constant cell-average bars u_bar_i
        self.play_for_beat(1, FadeIn(bars6), Create(caps6), frac=1.00)

        # Beat 2: Integral definition of cell average on right panel
        eq_avg = MathTex(
            r"\bar{u}_i^n = \frac{1}{\Delta x}\int_{x_{i-1/2}}^{x_{i+1/2}} u\, dx",
            font_size=34, color=self.accent()).move_to([3.75, 1.35, 0.0])
        self.play_for_beat(2, Write(eq_avg), frac=1.00)

        # Beat 3: Shade exact red excess (u > u_bar) & blue shortage (u < u_bar) pieces cancelling!
        cancel_polys = VGroup()
        for i in range(6):
            ea, eb = avg6["edges"][i], avg6["edges"][i + 1]
            ub = avg6["u_bar"][i]
            subs = 12
            for s in range(subs):
                xa = ea + (s / float(subs)) * (eb - ea)
                xb = ea + ((s + 1) / float(subs)) * (eb - ea)
                um = fvm_wave_profile(0.5 * (xa + xb))
                col = self.accent_alt() if um >= ub else ManimColor("#4A90E2")
                y_lo, y_hi = min(um, ub), max(um, ub)
                cancel_polys.add(Polygon(
                    ax.c2p(xa, y_lo), ax.c2p(xb, y_lo), ax.c2p(xb, y_hi), ax.c2p(xa, y_hi),
                    fill_color=col, fill_opacity=0.42, stroke_width=0.0))
        self.play_for_beat(3, FadeIn(cancel_polys), frac=1.00)

        # Beat 4: Double cell count N = 6 -> 12 while keeping exact area
        n_tag = MathTex(r"N = 6 \to 12", font_size=34, color=self.highlight()).move_to([3.75, 0.35, 0.0])
        self.play_for_beat(
            4,
            FadeOut(cancel_polys), FadeOut(divs6), FadeIn(divs12),
            Transform(bars6, bars12), Transform(caps6, caps12), Write(n_tag),
            frac=1.00)

        # Beat 5: Exact area conservation sum u_bar_i dx = int u dx
        area_tag = MathTex(
            rf"\sum \bar{{u}}_i \Delta x = {avg12['total_discrete']:.3f}",
            font_size=34, color=ManimColor("#4ADE80")).move_to([3.75, -0.55, 0.0])
        self.play_for_beat(5, Write(area_tag), frac=1.00)

        # Beat 6: Highlight one target cell i (cell 3) with left and right face flux arrows
        idx_c = 3
        e_l, e_r = avg12["edges"][idx_c], avg12["edges"][idx_c + 1]
        u_c = avg12["u_bar"][idx_c]
        hi_bar = Polygon(
            ax.c2p(e_l, 0.0), ax.c2p(e_r, 0.0), ax.c2p(e_r, u_c), ax.c2p(e_l, u_c),
            fill_color=self.highlight(), fill_opacity=0.45, stroke_color=self.highlight(), stroke_width=2.6)
        arr_fl = Arrow(ax.c2p(e_l - 0.14, 0.52), ax.c2p(e_l + 0.01, 0.52), buff=0.0, color=ManimColor("#4ADE80"), stroke_width=4.2)
        arr_fr = Arrow(ax.c2p(e_r - 0.01, 0.52), ax.c2p(e_r + 0.16, 0.52), buff=0.0, color=ManimColor("#FF7B6E"), stroke_width=4.2)
        fl_txt = MathTex(r"F_{i-1/2}", font_size=28, color=ManimColor("#4ADE80")).next_to(arr_fl, UP, buff=0.10).shift([-0.14, 0.0, 0.0])
        fl_txt.add_background_rectangle(color=self.camera.background_color, opacity=0.88, buff=0.06)
        fr_txt = MathTex(r"F_{i+1/2}", font_size=28, color=ManimColor("#FF7B6E")).next_to(arr_fr, UP, buff=0.10).shift([0.16, 0.0, 0.0])
        fr_txt.add_background_rectangle(color=self.camera.background_color, opacity=0.88, buff=0.06)
        self.play_for_beat(6, FadeIn(hi_bar), Create(arr_fl), Create(arr_fr), FadeIn(fl_txt), FadeIn(fr_txt), frac=1.00)

        # Beat 7: Core FVM update equation at bottom (clean VGroup around "=")
        upd_l = MathTex(r"\bar{u}_i^{n+1}", font_size=38, color=self.highlight())
        upd_eq = MathTex(r"=", font_size=38, color=self.ink())
        upd_r = MathTex(r"\bar{u}_i^n - \frac{\Delta t}{\Delta x}\bigl(F_{i+1/2} - F_{i-1/2}\bigr)", font_size=38, color=self.ink())
        eq_upd = VGroup(upd_l, upd_eq, upd_r).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.30)
        self.play_for_beat(7, Write(eq_upd), frac=1.00)

        # Beat 8: Indicate left & right face flux arrows
        self.play_for_beat(8, Indicate(arr_fl, color=ManimColor("#4ADE80")), Indicate(arr_fr, color=self.accent_alt()), frac=1.00)

        # Beat 9: Right outflow > left inflow -> cell bar drops smoothly!
        u_drop = max(0.18, u_c - 0.24)
        hi_bar_drop = Polygon(
            ax.c2p(e_l, 0.0), ax.c2p(e_r, 0.0), ax.c2p(e_r, u_drop), ax.c2p(e_l, u_drop),
            fill_color=self.accent_alt(), fill_opacity=0.48, stroke_color=self.accent_alt(), stroke_width=2.6)
        self.play_for_beat(9, Transform(hi_bar, hi_bar_drop), frac=1.00)

        # Beat 10: Clean handoff into Telescoping Conservation (s05)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr), FadeOut(x0_l), FadeOut(xL_l), FadeOut(wave),
            FadeOut(bars6), FadeOut(caps6), FadeOut(divs12), FadeOut(hi_bar),
            FadeOut(arr_fl), FadeOut(arr_fr), FadeOut(fl_txt), FadeOut(fr_txt),
            FadeOut(eq_avg), FadeOut(n_tag), FadeOut(area_tag), FadeOut(eq_upd))


# ---------------------------------------------------------------------------
# Scene 05: Telescoping Conservation (Interior Fluxes Cancel to Zero) (11 beats)
# ---------------------------------------------------------------------------

class TelescopingConservationScene(SciVidScene):
    scene_id = "s05_telescoping_conservation"
    default_duration_s = 78.0

    def construct(self):
        from manim import (
            Arrow, Create, DOWN, FadeIn, FadeOut, Indicate, LEFT, Line,
            ManimColor, MathTex, Rectangle, RIGHT, UP, VGroup, Write)

        headline = self.make_text("Shared interior fluxes cancel to exact zero")
        headline.to_edge(UP, buff=0.38)

        tel = check_telescoping_conservation([2.4, 1.8, 2.7, 1.5, 2.1, 1.2])
        fluxes = tel["fluxes"]
        n_cells = 5
        cw = 1.84
        ch = 1.44
        cy = 0.02
        x_start = -0.5 * n_cells * cw

        cells = VGroup()
        cell_lbls = VGroup()
        face_xs = [x_start + i * cw for i in range(n_cells + 1)]
        for i in range(n_cells):
            xc = x_start + (i + 0.5) * cw
            rect = Rectangle(
                width=cw - 0.06, height=ch,
                fill_color=self.accent(), fill_opacity=0.16,
                stroke_color=self.ink(), stroke_width=2.2).move_to([xc, cy, 0.0])
            lbl = self.make_text(f"Cell {i + 1}", color=self.ink()).scale(0.68).move_to([xc, cy, 0.0])
            cells.add(rect)
            cell_lbls.add(lbl)

        # Beat 0: Headline + 5 connected cells
        self.play_for_beat(0, FadeIn(headline), Create(cells), FadeIn(cell_lbls), frac=1.00)

        # Beat 1: Highlight shared wall F_{3/2} between Cell 1 and Cell 2
        wall1 = Line([face_xs[1], cy - 0.5 * ch, 0.0], [face_xs[1], cy + 0.5 * ch, 0.0], color=self.highlight(), stroke_width=6.0)
        f32_lab = MathTex(r"F_{3/2} = 1.8", font_size=30, color=self.highlight()).move_to([face_xs[1], cy + 0.5 * ch + 0.92, 0.0])
        self.play_for_beat(1, Create(wall1), FadeIn(f32_lab), frac=1.00)

        # Beat 2: Red -1.8 leaving Cell 1 on top
        out1 = Arrow([face_xs[1] - 0.62, cy + 0.5 * ch + 0.34, 0.0], [face_xs[1] - 0.04, cy + 0.5 * ch + 0.34, 0.0], buff=0.0, color=self.accent_alt(), stroke_width=3.6)
        out1_t = MathTex(r"-1.8", font_size=26, color=self.accent_alt()).next_to(out1, LEFT, buff=0.08)
        self.play_for_beat(2, Create(out1), FadeIn(out1_t), frac=1.00)

        # Beat 3: Cyan +1.8 entering Cell 2 on bottom
        in2 = Arrow([face_xs[1] + 0.04, cy - 0.5 * ch - 0.34, 0.0], [face_xs[1] + 0.62, cy - 0.5 * ch - 0.34, 0.0], buff=0.0, color=ManimColor("#4ADE80"), stroke_width=3.6)
        in2_t = MathTex(r"+1.8", font_size=26, color=ManimColor("#4ADE80")).next_to(in2, RIGHT, buff=0.08)
        self.play_for_beat(3, Create(in2), FadeIn(in2_t), frac=1.00)

        # Beat 4: Draw remaining interior paired fluxes & write telescoping sum equation at bottom
        other_pairs = VGroup()
        for k in range(2, n_cells):
            fx = face_xs[k]
            fv = fluxes[k]
            a_top = Arrow([fx - 0.56, cy + 0.5 * ch + 0.34, 0.0], [fx - 0.04, cy + 0.5 * ch + 0.34, 0.0], buff=0.0, color=self.accent_alt(), stroke_width=3.2)
            t_top = MathTex(f"-{fv:.1f}", font_size=24, color=self.accent_alt()).next_to(a_top, LEFT, buff=0.06)
            a_bot = Arrow([fx + 0.04, cy - 0.5 * ch - 0.34, 0.0], [fx + 0.56, cy - 0.5 * ch - 0.34, 0.0], buff=0.0, color=ManimColor("#4ADE80"), stroke_width=3.2)
            t_bot = MathTex(f"+{fv:.1f}", font_size=24, color=ManimColor("#4ADE80")).next_to(a_bot, RIGHT, buff=0.06)
            other_pairs.add(a_top, t_top, a_bot, t_bot)

        eq_tel = VGroup(
            MathTex(r"\sum_{i=1}^{N}\bigl(F_{i+1/2} - F_{i-1/2}\bigr)", font_size=36, color=self.ink()),
            MathTex(r"=", font_size=36, color=self.ink()),
            MathTex(r"F_{N+1/2} - F_{1/2}", font_size=36, color=self.highlight()),
        ).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.30)
        self.play_for_beat(4, FadeIn(other_pairs), Write(eq_tel), frac=1.00)

        # Beat 5: Cancel every interior face pair cleanly with red diagonal strikes + "= 0" badges
        cancels = VGroup()
        for k in range(1, n_cells):
            fx = face_xs[k]
            s1 = Line([fx - 0.24, cy + 0.5 * ch + 0.16, 0.0], [fx + 0.24, cy + 0.5 * ch + 0.56, 0.0], color=self.accent_alt(), stroke_width=3.2)
            s2 = Line([fx - 0.24, cy - 0.5 * ch - 0.56, 0.0], [fx + 0.24, cy - 0.5 * ch - 0.16, 0.0], color=self.accent_alt(), stroke_width=3.2)
            z_tag = MathTex("= 0", font_size=24, color=self.highlight()).move_to([fx, cy + 0.5 * ch + 0.92, 0.0])
            cancels.add(s1, s2, z_tag)
        self.play_for_beat(5, FadeOut(f32_lab), Create(cancels), frac=1.00)

        # Beat 6: Highlight surviving outer domain fluxes F_{1/2} and F_{N+1/2}
        arr_in = Arrow([face_xs[0] - 1.25, cy, 0.0], [face_xs[0] - 0.10, cy, 0.0], buff=0.0, color=ManimColor("#4ADE80"), stroke_width=5.2)
        lab_in = MathTex(r"F_{1/2}=2.4", font_size=26, color=ManimColor("#4ADE80")).next_to(arr_in, UP, buff=0.18).shift([-0.15, 0.0, 0.0])
        arr_out = Arrow([face_xs[-1] + 0.10, cy, 0.0], [face_xs[-1] + 1.25, cy, 0.0], buff=0.0, color=self.accent_alt(), stroke_width=5.2)
        lab_out = MathTex(r"F_{N+1/2}=1.2", font_size=26, color=self.accent_alt()).next_to(arr_out, UP, buff=0.18).shift([0.32, 0.0, 0.0])
        self.play_for_beat(6, Create(arr_in), FadeIn(lab_in), Create(arr_out), FadeIn(lab_out), frac=1.00)

        # Beat 7: Total discrete mass M^n = sum u_bar_i dx above chain
        mass_def = MathTex(r"M^n = \sum_{i=1}^{N} \bar{u}_i^n\,\Delta x", font_size=30, color=self.accent()).move_to([-3.40, 2.48, 0.0])
        self.play_for_beat(7, Write(mass_def), frac=1.00)

        # Beat 8: Global mass update M^{n+1} = M^n - dt (F_{N+1/2} - F_{1/2})
        mass_upd = MathTex(r"M^{n+1} = M^n - \Delta t\bigl(F_{N+1/2} - F_{1/2}\bigr)", font_size=30, color=self.highlight()).move_to([2.40, 2.48, 0.0])
        self.play_for_beat(8, Write(mass_upd), frac=1.00)

        # Beat 9: Machine-zero interior conservation error readout
        err_val = float(tel["conservation_err"])
        if err_val <= 1e-18:
            err_tex = "0"
        else:
            m_e, e_e = f"{err_val:.1e}".split("e")
            err_tex = rf"{m_e} \times 10^{{{int(e_e)}}}"
        err_tag = MathTex(rf"\text{{Interior sum}} = {tel['interior_sum']:.1f},\quad \text{{Err}} = {err_tex}", font_size=30, color=ManimColor("#4ADE80")).move_to([0.0, -1.88, 0.0])
        self.play_for_beat(9, FadeIn(err_tag), frac=0.50)
        self.play_for_beat(9, Indicate(err_tag, color=ManimColor("#4ADE80")), frac=1.00)

        # Beat 10: Clean handoff into Part II (Diffusive Fluxes, s06)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(cells), FadeOut(cell_lbls), FadeOut(wall1),
            FadeOut(out1), FadeOut(out1_t), FadeOut(in2), FadeOut(in2_t),
            FadeOut(other_pairs), FadeOut(cancels), FadeOut(arr_in), FadeOut(lab_in),
            FadeOut(arr_out), FadeOut(lab_out), FadeOut(mass_def), FadeOut(mass_upd),
            FadeOut(err_tag), FadeOut(eq_tel))
