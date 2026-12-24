import math
import numpy as np

from scivid.manim_runner import SciVidScene


def _rod_temp(x):
    return 0.35 + 1.45 * math.sin(math.pi * x) + 0.35 * math.sin(2.0 * math.pi * x) + 0.25 * x


def _slope_curve(x):
    return 0.55 + 0.26 * (x ** 2) + 0.14 * math.sin(1.4 * x)


def _slope_deriv(x):
    return 0.52 * x + 0.196 * math.cos(1.4 * x)


def _ftcs_frames(r, n_nodes=25, n_steps=18):
    x = np.linspace(0.0, 1.0, n_nodes)
    u = np.exp(-((x - 0.5) ** 2) / 0.018)
    u[0] = 0.0
    u[-1] = 0.0
    # Add tiny machine-like Nyquist perturbation so r > 0.5 exhibits clean sawtooth growth.
    if r > 0.5:
        u[1:-1] += 0.018 * ((-1.0) ** np.arange(1, n_nodes - 1))
    history = [u.copy()]
    for _ in range(n_steps):
        u_next = u.copy()
        u_next[1:-1] = u[1:-1] + r * (u[:-2] - 2.0 * u[1:-1] + u[2:])
        u_next[0] = 0.0
        u_next[-1] = 0.0
        u = np.clip(u_next, -1.65, 1.65)
        history.append(u.copy())
    return x, history


def _relax_2d_states(n=6):
    # Initial sharp central heat spike -> glowing steady-state 2D Laplace/Poisson relaxation.
    u0 = np.zeros((n, n), dtype=float)
    u0[2:4, 2:4] = 1.0
    source = np.zeros((n, n), dtype=float)
    source[2:4, 2:4] = 1.60
    states = [u0.copy()]
    u = u0.copy()
    for step in range(24):
        u_new = u.copy()
        for i in range(1, n - 1):
            for j in range(1, n - 1):
                u_new[i, j] = 0.25 * (
                    u[i - 1, j] + u[i + 1, j] + u[i, j - 1] + u[i, j + 1] + source[i, j])
        u = u_new
        if step in (1, 5, 23):
            peak = max(1e-9, float(np.max(u)))
            states.append(np.clip(u / peak, 0.0, 1.0))
    return states


def _heat_hex(val):
    v = max(0.0, min(1.0, float(val)))
    # Smooth navy -> cyan -> gold -> coral colormap matching slate_3b1b.
    stops = [
        (0.00, (24, 34, 52)),
        (0.35, (40, 118, 152)),
        (0.70, (247, 201, 72)),
        (1.00, (252, 98, 85)),
    ]
    for idx in range(len(stops) - 1):
        t0, c0 = stops[idx]
        t1, c1 = stops[idx + 1]
        if v <= t1:
            a = (v - t0) / max(1e-9, t1 - t0)
            rgb = [int(round(c0[k] + a * (c1[k] - c0[k]))) for k in range(3)]
            return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"
    return "#FC6255"


class RodDiscretizationScene(SciVidScene):
    scene_id = "s01_rod_problem"
    default_duration_s = 18.0

    def construct(self):
        from manim import (
            Axes, Brace, Create, DashedLine, Dot, DOWN, FadeIn, LEFT, Line,
            Rectangle, RIGHT, UP, VGroup, Write, ManimColor)

        headline = self.make_text("Replace derivatives with grid arithmetic")
        headline.to_edge(UP, buff=0.55)

        axes = Axes(
            x_range=[0.0, 1.0, 0.2],
            y_range=[0.0, 2.3, 0.5],
            x_length=9.2,
            y_length=3.1,
            axis_config={
                "color": self.ink(), "stroke_width": 2.2,
                "include_numbers": False, "include_tip": False},
        )
        axes.move_to([0.0, 1.05, 0.0])

        curve = axes.plot(_rod_temp, x_range=[0.0, 1.0], color=self.accent(), stroke_width=4.5)
        u_lab = self.make_math("u(x)", color=self.accent())
        u_lab.next_to(axes.c2p(0.24, _rod_temp(0.24)), UP + LEFT, buff=0.22)

        # Heated physical metal rod directly beneath the x-axis.
        n_cells = 8
        rod_segments = VGroup()
        x0 = axes.c2p(0.0, 0.0)[0]
        x1 = axes.c2p(1.0, 0.0)[0]
        rod_y = axes.c2p(0.0, 0.0)[1] - 0.62
        seg_w = (x1 - x0) / n_cells
        for idx in range(n_cells):
            xc = (idx + 0.5) / n_cells
            val = (_rod_temp(xc) - 0.25) / 1.85
            rect = Rectangle(
                width=seg_w, height=0.38,
                stroke_color=self.ink(), stroke_width=1.4)
            rect.set_fill(ManimColor(_heat_hex(val)), opacity=0.90)
            rect.move_to([x0 + (idx + 0.5) * seg_w, rod_y, 0.0])
            rod_segments.add(rect)

        nodes = VGroup()
        stems = VGroup()
        samples = VGroup()
        for idx in range(n_cells + 1):
            xv = idx / n_cells
            p_rod = [x0 + idx * seg_w, rod_y, 0.0]
            p_axis = axes.c2p(xv, 0.0)
            p_val = axes.c2p(xv, _rod_temp(xv))
            nodes.add(Dot(p_rod, radius=0.075, color=self.highlight()))
            stems.add(DashedLine(p_axis, p_val, color=self.highlight(), stroke_width=2.0, dash_length=0.10))
            samples.add(Dot(p_val, radius=0.075, color=self.highlight()))

        brace = Brace(
            Line([x0 + 3 * seg_w, rod_y - 0.24, 0.0], [x0 + 4 * seg_w, rod_y - 0.24, 0.0]),
            DOWN, color=self.highlight())
        h_lab = self.make_math("h", color=self.highlight())
        h_lab.next_to(brace, DOWN, buff=0.14)

        ui_lab = self.make_math("u_i", color=self.highlight())
        ui_lab.next_to(axes.c2p(0.5, _rod_temp(0.5)), UP + RIGHT, buff=0.20)

        pde = self.make_math(r"-\alpha u''(x) = q(x)", color=self.ink())
        pde.to_edge(DOWN, buff=0.45)

        self.play_timed(FadeIn(headline), Create(axes), FadeIn(rod_segments), base_s=1.3)
        self.play_timed(Create(curve), FadeIn(u_lab), Write(pde), base_s=1.4)
        self.play_timed(FadeIn(nodes), Create(stems), FadeIn(samples), base_s=1.5)
        self.play_timed(FadeIn(brace), FadeIn(h_lab), FadeIn(ui_lab), base_s=1.2)
        self.pad_to_cue()


class CentralStencilScene(SciVidScene):
    scene_id = "s02_central_stencil"
    default_duration_s = 20.0

    def construct(self):
        from manim import (
            Axes, Create, DashedLine, Dot, DOWN, FadeIn, LEFT, Line, RIGHT,
            UP, ValueTracker, VGroup, Write, always_redraw)

        headline = self.make_text("Symmetric steps cancel the linear error")
        headline.to_edge(UP, buff=0.55)

        axes = Axes(
            x_range=[-0.4, 3.4, 1.0],
            y_range=[0.0, 3.6, 1.0],
            x_length=7.4,
            y_length=4.1,
            axis_config={
                "color": self.ink(), "stroke_width": 2.2,
                "include_numbers": False, "include_tip": False},
        )
        axes.move_to([-2.15, -0.05, 0.0])

        curve = axes.plot(_slope_curve, x_range=[-0.15, 3.15], color=self.ink(), stroke_width=4.0)

        x_mid = 1.55
        y_mid = _slope_curve(x_mid)
        slope = _slope_deriv(x_mid)
        h_tracker = ValueTracker(1.22)

        tan_line = Line(
            axes.c2p(x_mid - 1.15, y_mid - 1.15 * slope),
            axes.c2p(x_mid + 1.15, y_mid + 1.15 * slope),
            color=self.highlight(), stroke_width=4.0)

        fwd_line = always_redraw(lambda: Line(
            axes.c2p(x_mid, y_mid),
            axes.c2p(x_mid + h_tracker.get_value(), _slope_curve(x_mid + h_tracker.get_value())),
            color=self.accent_alt(), stroke_width=4.5, z_index=4))

        cen_line = always_redraw(lambda: Line(
            axes.c2p(x_mid - h_tracker.get_value(), _slope_curve(x_mid - h_tracker.get_value())),
            axes.c2p(x_mid + h_tracker.get_value(), _slope_curve(x_mid + h_tracker.get_value())),
            color=self.accent(), stroke_width=4.5, z_index=3))

        pts = always_redraw(lambda: VGroup(
            Dot(axes.c2p(x_mid - h_tracker.get_value(), _slope_curve(x_mid - h_tracker.get_value())),
                radius=0.085, color=self.accent()),
            Dot(axes.c2p(x_mid, y_mid), radius=0.095, color=self.highlight()),
            Dot(axes.c2p(x_mid + h_tracker.get_value(), _slope_curve(x_mid + h_tracker.get_value())),
                radius=0.085, color=self.accent_alt()),
            DashedLine(
                axes.c2p(x_mid, 0.0), axes.c2p(x_mid, y_mid),
                color=self.highlight(), stroke_width=1.8, dash_length=0.10)))

        xi_lab = self.make_math("x_i", color=self.highlight())
        xi_lab.next_to(axes.c2p(x_mid, 0.0), DOWN, buff=0.22)

        # Clean right-hand column: color-coded text labels (zero bullet dots!) + central formula.
        tag_tan = self.make_text("Exact tangent", color=self.highlight())
        tag_fwd = self.make_math(r"\mathrm{Forward}\;\; \mathcal{O}(h)", color=self.accent_alt())
        tag_cen = self.make_math(r"\mathrm{Central}\;\; \mathcal{O}(h^2)", color=self.accent())
        eq = self.make_math(r"D_0 u_i = \frac{u_{i+1} - u_{i-1}}{2h}", color=self.accent())

        right_col = VGroup(tag_tan, tag_fwd, tag_cen, eq).arrange(DOWN, aligned_edge=LEFT, buff=0.46)
        right_col.move_to([4.05, 0.05, 0.0])

        self.play_timed(FadeIn(headline), Create(axes), Create(curve), base_s=1.3)
        self.play_timed(Create(tan_line), FadeIn(pts), FadeIn(xi_lab), FadeIn(tag_tan), base_s=1.3)
        self.play_timed(Create(fwd_line), FadeIn(tag_fwd), base_s=1.2)
        self.play_timed(Create(cen_line), FadeIn(tag_cen), Write(eq), base_s=1.5)
        self.play_timed(h_tracker.animate.set_value(0.62), base_s=2.2)
        self.pad_to_cue()


class TridiagonalBvpScene(SciVidScene):
    scene_id = "s03_tridiagonal_bvp"
    default_duration_s = 20.0

    def construct(self):
        from manim import (
            Create, Dot, DOWN, FadeIn, LEFT, Line, RIGHT, RoundedRectangle,
            Square, UP, VGroup, Write)

        headline = self.make_text("Local curvature builds a tridiagonal system")
        headline.to_edge(UP, buff=0.55)

        # Left side: 1D 6-node chain (boundary nodes 0 and 5, interior nodes 1..4).
        chain_y = 0.55
        xs = [-5.5 + 0.92 * k for k in range(6)]
        wire = Line([xs[0], chain_y, 0.0], [xs[-1], chain_y, 0.0], color=self.ink(), stroke_width=3.0)
        node_dots = VGroup()
        for idx, xv in enumerate(xs):
            col = self.ink() if idx in (0, 5) else self.accent()
            node_dots.add(Dot([xv, chain_y, 0.0], radius=0.11, color=col))

        stencil_box = RoundedRectangle(
            width=2.45, height=1.25, corner_radius=0.18,
            color=self.highlight(), stroke_width=3.5)
        stencil_box.set_fill(self.highlight(), opacity=0.12)
        stencil_box.move_to([xs[1], chain_y, 0.0])

        w_left = self.make_math("1", color=self.highlight())
        w_mid = self.make_math("-2", color=self.accent_alt())
        w_right = self.make_math("1", color=self.highlight())
        weights = VGroup(w_left, w_mid, w_right)
        w_left.move_to([xs[0], chain_y + 0.92, 0.0])
        w_mid.move_to([xs[1], chain_y + 0.92, 0.0])
        w_right.move_to([xs[2], chain_y + 0.92, 0.0])
        stencil_grp = VGroup(stencil_box, weights)

        chain_label = self.make_text("Three-point stencil", color=self.highlight())
        chain_label.move_to([-3.2, -0.85, 0.0])

        # Right side: 4x4 sparse tridiagonal matrix grid.
        n = 4
        cell = 0.86
        mat_cx, mat_cy = 3.25, 0.35
        grid_cells = VGroup()
        row_groups = []
        for r in range(n):
            row_grp = VGroup()
            for c in range(n):
                cx = mat_cx + (c - 1.5) * cell
                cy = mat_cy + (1.5 - r) * cell
                sq = Square(side_length=cell * 0.92, stroke_color=self.ink(), stroke_width=1.4)
                sq.move_to([cx, cy, 0.0])
                if r == c:
                    sq.set_fill(self.accent(), opacity=0.28)
                    val = self.make_math("2", color=self.accent())
                    val.move_to([cx, cy, 0.0])
                    row_grp.add(val)
                elif abs(r - c) == 1:
                    sq.set_fill(self.highlight(), opacity=0.20)
                    val = self.make_math("-1", color=self.highlight())
                    val.move_to([cx, cy, 0.0])
                    row_grp.add(val)
                else:
                    sq.set_fill(self.ink(), opacity=0.04)
                grid_cells.add(sq)
            row_groups.append(row_grp)

        sys_label = self.make_math(r"A \mathbf{u} = \mathbf{f}", color=self.accent())
        sys_label.next_to(grid_cells, UP, buff=0.35)

        eq = self.make_math(r"D^{2} u_i = \frac{u_{i-1} - 2 u_i + u_{i+1}}{h^{2}}", color=self.ink())
        eq.to_edge(DOWN, buff=0.52)

        self.play_timed(FadeIn(headline), Create(wire), FadeIn(node_dots), FadeIn(chain_label), base_s=1.2)
        self.play_timed(FadeIn(grid_cells), FadeIn(sys_label), Write(eq), base_s=1.3)
        self.play_timed(FadeIn(stencil_grp), FadeIn(row_groups[0]), base_s=1.1)
        for step in range(1, 4):
            dx = xs[step + 1] - xs[step]
            self.play_timed(
                stencil_grp.animate.shift(RIGHT * dx),
                FadeIn(row_groups[step]),
                base_s=1.0)
        self.pad_to_cue()


class FivePointGridScene(SciVidScene):
    scene_id = "s04_2d_compass"
    default_duration_s = 20.0

    def construct(self):
        from manim import (
            DOWN, FadeIn, LEFT, Line, ManimColor, RIGHT, Square, UP, VGroup, Write)

        headline = self.make_text("Five neighbors couple every interior node")
        headline.to_edge(UP, buff=0.55)

        n = 6
        cell = 0.78
        cx0, cy0 = -2.75, -0.20
        states = _relax_2d_states(n=n)

        squares = [[None for _ in range(n)] for _ in range(n)]
        grid_grp = VGroup()
        for i in range(n):
            for j in range(n):
                sq = Square(side_length=cell * 0.94, stroke_color=self.ink(), stroke_width=1.4)
                sq.move_to([cx0 + (j - (n - 1) / 2.0) * cell, cy0 + ((n - 1) / 2.0 - i) * cell, 0.0])
                sq.set_fill(ManimColor(_heat_hex(states[0][i, j])), opacity=0.88)
                squares[i][j] = sq
                grid_grp.add(sq)

        def make_cross(ci, cj):
            p_c = squares[ci][cj].get_center()
            arms = VGroup()
            for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                p_n = squares[ci + di][cj + dj].get_center()
                arms.add(Line(p_c, p_n, color=self.highlight(), stroke_width=5.0))
                box = Square(side_length=cell * 0.94, color=self.highlight(), stroke_width=4.0)
                box.move_to(p_n)
                arms.add(box)
            cbox = Square(side_length=cell * 0.94, color=self.accent_alt(), stroke_width=5.0)
            cbox.move_to(p_c)
            arms.add(cbox)
            return arms

        cross = make_cross(2, 2)

        # Clean right-hand explanation stack (all same font_size, minimal text, zero overlaps).
        eq = self.make_math(r"-\nabla_h^{2} u_{i,j} = f_{i,j}", color=self.accent())
        note1 = self.make_math(r"\mathrm{Center:}\;-4", color=self.accent_alt())
        note2 = self.make_math(r"\mathrm{Neighbors:}\;+1", color=self.highlight())
        right_col = VGroup(eq, note1, note2).arrange(DOWN, aligned_edge=LEFT, buff=0.58)
        right_col.move_to([3.15, -0.15, 0.0])

        self.play_timed(FadeIn(headline), FadeIn(grid_grp), base_s=1.2)
        self.play_timed(FadeIn(cross), Write(eq), base_s=1.3)
        self.play_timed(FadeIn(note1), FadeIn(note2), base_s=1.1)
        self.play_timed(cross.animate.shift(RIGHT * cell), base_s=1.0)
        self.play_timed(cross.animate.shift(DOWN * cell), base_s=1.0)

        # Smoothly relax the 2D plate toward steady state.
        for state in states[1:]:
            anims = []
            for i in range(n):
                for j in range(n):
                    anims.append(
                        squares[i][j].animate.set_fill(ManimColor(_heat_hex(state[i, j])), opacity=0.90))
            self.play_timed(*anims, base_s=1.1)
        self.pad_to_cue()


class ExplicitStabilityScene(SciVidScene):
    scene_id = "s05_ftcs_stability"
    default_duration_s = 22.0

    def construct(self):
        from manim import (
            Axes, Create, DOWN, FadeIn, LEFT, RIGHT, Transform, UP, VGroup, Write)

        headline = self.make_text("Explicit steps fail above one half")
        headline.to_edge(UP, buff=0.55)

        ax_left = Axes(
            x_range=[0.0, 1.0, 0.5],
            y_range=[-1.5, 1.5, 1.0],
            x_length=5.4,
            y_length=3.6,
            axis_config={
                "color": self.ink(), "stroke_width": 2.0,
                "include_numbers": False, "include_tip": False},
        )
        ax_right = Axes(
            x_range=[0.0, 1.0, 0.5],
            y_range=[-1.5, 1.5, 1.0],
            x_length=5.4,
            y_length=3.6,
            axis_config={
                "color": self.ink(), "stroke_width": 2.0,
                "include_numbers": False, "include_tip": False},
        )
        ax_left.move_to([-3.35, -0.08, 0.0])
        ax_right.move_to([3.35, -0.08, 0.0])

        lab_left = self.make_math(r"r = 0.40", color=self.accent())
        lab_right = self.make_math(r"r = 0.55", color=self.accent_alt())
        lab_left.next_to(ax_left, UP, buff=0.22)
        lab_right.next_to(ax_right, UP, buff=0.22)

        x_vals, hist_ok = _ftcs_frames(0.40, n_nodes=25, n_steps=16)
        _, hist_bad = _ftcs_frames(0.55, n_nodes=25, n_steps=16)

        def make_poly(ax, u_arr, color):
            return ax.plot_line_graph(
                x_values=x_vals, y_values=u_arr,
                add_vertex_dots=False, line_color=color, stroke_width=4.0)

        curve_ok = make_poly(ax_left, hist_ok[0], self.accent())
        curve_bad = make_poly(ax_right, hist_bad[0], self.accent_alt())

        eq = self.make_math(r"r = \frac{\alpha \Delta t}{\Delta x^{2}} \le \frac{1}{2}", color=self.highlight())
        eq.to_edge(DOWN, buff=0.45)

        self.play_timed(
            FadeIn(headline), Create(ax_left), Create(ax_right),
            FadeIn(lab_left), FadeIn(lab_right), base_s=1.3)
        self.play_timed(Create(curve_ok), Create(curve_bad), Write(eq), base_s=1.3)

        for idx in (3, 7, 11, 14, 16):
            next_ok = make_poly(ax_left, hist_ok[idx], self.accent())
            next_bad = make_poly(ax_right, hist_bad[idx], self.accent_alt())
            self.play_timed(
                Transform(curve_ok, next_ok),
                Transform(curve_bad, next_bad),
                base_s=0.95)
        self.pad_to_cue()


class FourierStabilityScene(SciVidScene):
    scene_id = "s06_implicit_cfl"
    default_duration_s = 22.0

    def construct(self):
        from manim import (
            Axes, Create, DashedLine, DOWN, FadeIn, LEFT, RIGHT, UP, VGroup, Write)

        headline = self.make_text("Implicit updates damp every high frequency")
        headline.to_edge(UP, buff=0.55)

        axes = Axes(
            x_range=[0.0, math.pi, math.pi / 2.0],
            y_range=[-1.55, 1.25, 0.5],
            x_length=7.0,
            y_length=4.4,
            axis_config={
                "color": self.ink(), "stroke_width": 2.2,
                "include_numbers": False, "include_tip": False},
        )
        axes.move_to([-2.05, -0.25, 0.0])

        # Dashed stability lines at G = +1 and G = -1.
        bound_hi = DashedLine(
            axes.c2p(0.0, 1.0), axes.c2p(math.pi, 1.0),
            color=self.ink(), stroke_width=2.0, dash_length=0.14)
        bound_lo = DashedLine(
            axes.c2p(0.0, -1.0), axes.c2p(math.pi, -1.0),
            color=self.accent_alt(), stroke_width=2.4, dash_length=0.14)

        tick_p1 = self.make_math("+1", color=self.ink()).next_to(axes.c2p(0.0, 1.0), LEFT, buff=0.22)
        tick_m1 = self.make_math("-1", color=self.accent_alt()).next_to(axes.c2p(0.0, -1.0), LEFT, buff=0.22)
        tick_pi = self.make_math(r"\pi", color=self.ink()).next_to(axes.c2p(math.pi, -1.55), DOWN, buff=0.16)
        x_lab = self.make_math(r"\theta", color=self.ink()).next_to(axes.c2p(math.pi / 2.0, -1.55), DOWN, buff=0.16)

        r_val = 0.62
        g_ftcs = axes.plot(
            lambda th: 1.0 - 4.0 * r_val * (math.sin(th / 2.0) ** 2),
            x_range=[0.0, math.pi], color=self.accent_alt(), stroke_width=4.5)
        g_be = axes.plot(
            lambda th: 1.0 / (1.0 + 4.0 * r_val * (math.sin(th / 2.0) ** 2)),
            x_range=[0.0, math.pi], color=self.accent(), stroke_width=4.5)
        g_cn = axes.plot(
            lambda th: (1.0 - 2.0 * r_val * (math.sin(th / 2.0) ** 2))
            / (1.0 + 2.0 * r_val * (math.sin(th / 2.0) ** 2)),
            x_range=[0.0, math.pi], color=self.highlight(), stroke_width=4.5)

        # Clean right-hand curve tags + stability equation (zero dots, uniform font size).
        lab_be = self.make_text("Backward Euler", color=self.accent())
        lab_cn = self.make_text("Crank-Nicolson", color=self.highlight())
        lab_ex = self.make_text("Explicit FTCS", color=self.accent_alt())
        eq = self.make_math(r"|G(\theta)| \le 1", color=self.ink())

        col = VGroup(lab_be, lab_cn, lab_ex, eq).arrange(DOWN, aligned_edge=LEFT, buff=0.48)
        col.move_to([4.15, -0.15, 0.0])

        self.play_timed(
            FadeIn(headline), Create(axes),
            Create(bound_hi), Create(bound_lo),
            FadeIn(tick_p1), FadeIn(tick_m1), FadeIn(tick_pi), FadeIn(x_lab),
            base_s=1.4)
        self.play_timed(Create(g_ftcs), FadeIn(lab_ex), base_s=1.4)
        self.play_timed(Create(g_be), FadeIn(lab_be), base_s=1.3)
        self.play_timed(Create(g_cn), FadeIn(lab_cn), Write(eq), base_s=1.5)
        self.pad_to_cue()


class InteractiveToolCtaScene(SciVidScene):
    scene_id = "s07_cta"
    default_duration_s = 15.0

    def construct(self):
        from manim import DOWN, FadeIn, VGroup, Write

        takeaway = self.make_text("Try the live interactive labs")
        web_top = self.make_text("hanfengzhai.com/file/teaching/tools/", color=self.accent())
        web_bot = self.make_text("finite-difference-method/", color=self.accent())
        web_group = VGroup(web_top, web_bot).arrange(DOWN, buff=0.20)
        code_line = self.make_text("github.com/hanfengzhai/scientific-videos", color=self.highlight())
        stack = VGroup(takeaway, web_group, code_line).arrange(DOWN, buff=0.65)
        stack.move_to([0.0, 0.0, 0.0])

        self.play_timed(FadeIn(takeaway), base_s=0.9)
        self.play_timed(Write(web_top), Write(web_bot), base_s=1.3)
        self.play_timed(Write(code_line), base_s=1.1)
        self.pad_to_cue()
