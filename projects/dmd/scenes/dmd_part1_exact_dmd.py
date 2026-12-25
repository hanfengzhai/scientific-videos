"""Part I Manim scenes (s01 through s05): Mixed Space-Time 3D, POD/FFT vs DMD, Snapshots & SVD, Reduced Operator & Exact Modes, Unit Circle & Nyquist."""

import math
import numpy as np

from scivid.manim_runner import SciVid3DScene, SciVidScene
from dmd_solvers import (
    _coolwarm_hex,
    _frame_axes,
    _legend_entry,
    _make_cube_wireframe,
    _make_plot_axes,
    _math_legend_entry,
    _sci_tex,
    mixed_spacetime_modes,
    noisy_lowrank_snapshots,
    nyquist_aliasing_demo,
)


# ---------------------------------------------------------------------------
# Scene 01: 3D Mixed Space-Time Wavefield Decomposing into Two DMD Modes (12 beats)
# ---------------------------------------------------------------------------

class MixedSpacetimeScene(SciVid3DScene):
    scene_id = "s01_mixed_spacetime_3d"
    default_duration_s = 88.0

    def construct(self):
        from manim import (
            DEGREES, DOWN, FadeIn, FadeOut, Indicate, ManimColor,
            MathTex, OUT, Polygon, RIGHT, UP, VGroup,
        )

        self.set_camera_orientation(phi=58 * DEGREES, theta=-54 * DEGREES)

        headline = self.make_text("Mixed waves untangle into simple single-rate modes")
        headline.to_edge(UP, buff=0.34)

        rot0 = self.camera.generate_rotation_matrix()
        center_v = rot0.T @ np.array([-2.15, 0.06, 0.0])
        cx, cy, cz = float(center_v[0]), float(center_v[1]), float(center_v[2])
        side = 2.90
        half = 0.5 * side
        cube = _make_cube_wireframe(center=(cx, cy, cz), side=side, color="#8FA4C2", stroke_width=1.4)

        # Smooth wave resolution (>= 6 samples/cycle on Mode 2) eliminates polygonal shards
        data = mixed_spacetime_modes(n_x=21, n_t=25, dt=0.14)
        x_vals, t_vals = data["x"], data["t"]
        x_lo, x_hi = float(x_vals[0]), float(x_vals[-1])
        t_lo, t_hi = float(t_vals[0]), float(t_vals[-1])
        mix_scale = max(1e-6, float(np.max(np.abs(data["X_full"]))))
        m1_scale = max(1e-6, float(np.max(np.abs(data["U1"]))))
        m2_scale = max(1e-6, float(np.max(np.abs(data["U2"]))))

        def map_xtu(xv, tv, uv, scale, z_off=0.0, z_amp=0.36):
            nx = (xv - x_lo) / max(1e-9, x_hi - x_lo)
            ny = (tv - t_lo) / max(1e-9, t_hi - t_lo)
            px = cx + (nx - 0.5) * (side * 0.86)
            py = cy + (ny - 0.5) * (side * 0.86)
            pz = cz + z_off + max(-1.0, min(1.0, uv / scale)) * z_amp
            return np.array([px, py, pz])

        def build_surface(field, scale, z_off=0.0, z_amp=0.36, tint=None):
            surf = VGroup()
            nx_n, nt_n = field.shape
            for i in range(nx_n - 1):
                for j in range(nt_n - 1):
                    v00 = float(field[i, j])
                    v10 = float(field[i + 1, j])
                    v11 = float(field[i + 1, j + 1])
                    v01 = float(field[i, j + 1])
                    p00 = map_xtu(x_vals[i], t_vals[j], v00, scale, z_off=z_off, z_amp=z_amp)
                    p10 = map_xtu(x_vals[i + 1], t_vals[j], v10, scale, z_off=z_off, z_amp=z_amp)
                    p11 = map_xtu(x_vals[i + 1], t_vals[j + 1], v11, scale, z_off=z_off, z_amp=z_amp)
                    p01 = map_xtu(x_vals[i], t_vals[j + 1], v01, scale, z_off=z_off, z_amp=z_amp)
                    v_avg = 0.25 * (v00 + v10 + v11 + v01) / scale
                    col = ManimColor(tint) if tint is not None else ManimColor(_coolwarm_hex(v_avg))
                    op = 0.90 if tint is None else 0.86
                    poly = Polygon(
                        p00, p10, p11, p01,
                        fill_color=col, fill_opacity=op,
                        stroke_color=ManimColor("#101722"), stroke_width=0.45, stroke_opacity=0.38)
                    poly.set_shade_in_3d(False)
                    surf.add(poly)
            return surf

        # Strictly disjoint z-slabs inside [-1.45, +1.45] with zero overlap or z-fighting:
        # surf_mix starts centered at z_off=+0.20, then lifts to z_off=+0.88 (+0.48..+1.28) on Beat 3;
        # surf_m1 sits in [-0.30, +0.26]; surf_m2 sits in [-1.22, -0.66].
        surf_mix = build_surface(data["X_full"], mix_scale, z_off=0.20, z_amp=0.40)
        surf_m1 = build_surface(data["U1"], m1_scale, z_off=-0.02, z_amp=0.28, tint="#58C4DD")
        surf_m2 = build_surface(data["U2"], m2_scale, z_off=-0.94, z_amp=0.28, tint="#FC6255")

        # Screen-space (x, t, u) labels pinned strictly OUTSIDE the rotated 3D cube silhouette (zero occlusion)
        x_edge = MathTex("x", font_size=34, color=self.ink()).move_to([-3.45, -2.28, 0.0])
        t_edge = MathTex("t", font_size=34, color=self.highlight()).move_to([-0.75, -2.28, 0.0])
        u_edge = MathTex("u", font_size=34, color=self.accent()).move_to([-4.55, 0.15, 0.0])
        edge_lbls = [x_edge, t_edge, u_edge]

        # Fixed-in-frame right HUD readouts (alpha growth/decay with explicit units, no sigma collision)
        ax_hud = MathTex(r"(x,\; t,\; u)", font_size=34, color=self.ink()).move_to([3.85, 2.05, 0.0])
        m1_hud = MathTex(
            rf"\text{{Mode 1: }} f_1 = {data['f1']:.2f}\,\mathrm{{Hz}},\; \alpha_1 = {data['sigma1']:.2f}\,\mathrm{{s}}^{{-1}}",
            font_size=26, color=self.accent()).move_to([3.85, 1.15, 0.0])
        m2_hud = MathTex(
            rf"\text{{Mode 2: }} f_2 = {data['f2']:.2f}\,\mathrm{{Hz}},\; \alpha_2 = {data['sigma2']:.2f}\,\mathrm{{s}}^{{-1}}",
            font_size=26, color=self.accent_alt()).move_to([3.85, 0.30, 0.0])
        sum_hud = MathTex(r"u(x, t) = u_1(x, t) + u_2(x, t)", font_size=28, color=self.highlight()).move_to([3.85, -0.58, 0.0])

        # Split 0-indexed modal sum formula for exact beat-synced symbol highlights
        eq_lhs = MathTex(r"\mathbf{x}_k", font_size=38, color=self.accent())
        eq_sgn = MathTex(r"\approx", font_size=38, color=self.ink())
        eq_sum = MathTex(r"\sum_{j=1}^{r}", font_size=38, color=self.ink())
        eq_phi = MathTex(r"\boldsymbol{\phi}_j", font_size=38, color=self.accent())
        eq_mu = MathTex(r"\mu_j^k", font_size=38, color=self.highlight())
        eq_b = MathTex(r"b_j", font_size=38, color=self.accent_alt())
        eq_bot = VGroup(eq_lhs, eq_sgn, eq_sum, eq_phi, eq_mu, eq_b).arrange(RIGHT, buff=0.18).to_edge(DOWN, buff=0.30)

        text_hud = [headline, ax_hud, m1_hud, m2_hud, sum_hud, eq_bot]
        self.add_fixed_in_frame_mobjects(*text_hud, *edge_lbls)
        for m in text_hud + edge_lbls:
            m.set_opacity(0.0)

        # Smooth continuous 3D orbit around cube's own vertical axis (camera.frame_center stays [0,0,0]!)
        spin_objs = [cube, surf_mix, surf_m1, surf_m2]
        spin_active = [True]

        def _spin_3d(dt):
            if spin_active[0] and dt > 0.0:
                ang = -0.045 * dt
                for mobj in spin_objs:
                    mobj.rotate(ang, axis=OUT, about_point=center_v)

        self.add_updater(_spin_3d)
        self._ambient_active = True

        # Beat 0: Headline + 1:1:1 cube + mixed waving surface (continuous orbit active)
        self.play_for_beat(0, headline.animate.set_opacity(1.0), FadeIn(cube), FadeIn(surf_mix), total_beats=12, frac=1.00)

        # Beat 1: Reveal projected (x, t, u) cube-edge labels + right HUD tag
        self.play_for_beat(
            1, ax_hud.animate.set_opacity(1.0),
            *[lbl.animate.set_opacity(1.0) for lbl in edge_lbls],
            total_beats=12, frac=1.00)

        # Beat 2: Continuous rotation inspecting tangled mixed space-time ridges
        self.play_for_beat(2, total_beats=12, frac=1.00)

        # Beat 3: Lift mixed sheet smoothly to upper slab opening clean space for component layers below
        spin_active[0] = False
        self.play_for_beat(3, surf_mix.animate.shift(OUT * 0.68), total_beats=12, frac=0.68)
        spin_active[0] = True
        self.play_for_beat(3, total_beats=12, frac=1.00)

        # Beat 4: Reveal Mode 1 blue slow-decaying surface in middle slab
        self.play_for_beat(4, FadeIn(surf_m1), m1_hud.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 5: Reveal Mode 2 coral fast-decaying surface in bottom slab
        self.play_for_beat(5, FadeIn(surf_m2), m2_hud.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 6: Reveal superposition relation while all three clean layers rotate smoothly
        self.play_for_beat(6, sum_hud.animate.set_opacity(1.0), total_beats=12, frac=1.00)

        # Beat 7: Reveal modal superposition formula and highlight x_k
        self.play_for_beat(7, eq_bot.animate.set_opacity(1.0), total_beats=12, frac=0.65)
        self.play_for_beat(7, Indicate(eq_lhs, color=self.accent(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 8: Highlight phi_j and b_j as spoken
        self.play_for_beat(
            8,
            Indicate(eq_phi, color=self.accent(), scale_factor=1.0),
            Indicate(eq_b, color=self.accent_alt(), scale_factor=1.0),
            total_beats=12, frac=1.00)

        # Beat 9: Highlight mu_j^k as spoken
        self.play_for_beat(9, Indicate(eq_mu, color=self.highlight(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 10: Smooth continuous closing rotation before Scene 02
        self.play_for_beat(10, total_beats=12, frac=1.00)

        # Beat 11: Stop orbit cleanly before smooth fade out into Scene 02
        spin_active[0] = False
        self.remove_updater(_spin_3d)
        self._ambient_active = False
        self.fade_out_at_end(
            FadeOut(cube), FadeOut(surf_mix), FadeOut(surf_m1), FadeOut(surf_m2),
            *[lbl.animate.set_opacity(0.0) for lbl in edge_lbls],
            *[m.animate.set_opacity(0.0) for m in text_hud])


# ---------------------------------------------------------------------------
# Scene 02: Why POD and FFT Fall Short Alone vs. DMD (11 beats)
# ---------------------------------------------------------------------------

class PodFftVsDmdScene(SciVidScene):
    scene_id = "s02_pod_fft_vs_dmd"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Create, DashedLine, DashedVMobject, DOWN, FadeIn, FadeOut,
            Indicate, ManimColor, MathTex, RIGHT, UP, VGroup, VMobject, Write,
        )

        headline = self.make_text("DMD pairs each spatial shape with one rate")
        headline.to_edge(UP, buff=0.34)

        # Dense >= 300-point curves and zero-padded continuous FFT spectrum (zero polygonal corners)
        n_t_dense = 320
        t_span = 5.04
        dt_dense = t_span / float(n_t_dense - 1)
        data = mixed_spacetime_modes(n_x=48, n_t=n_t_dense, dt=dt_dense)
        t_v = data["t"]
        t_hi = float(t_v[-1])

        # Left panel: POD Mode 1 with +25% top/bottom headroom
        ax_pod, _, fr_pod = _make_plot_axes(
            self, center=(-4.45, 0.30, 0.0), x_len=3.65, y_len=3.25,
            x_range=(0.0, t_hi, 1.5), y_range=(-2.00, 2.00, 1.0))
        hdr_pod = self.make_text("POD Mode 1", color=self.accent_alt()).scale(0.76).next_to(fr_pod, UP, buff=0.14)
        xl_pod = MathTex(r"t\;[\mathrm{s}]", font_size=26, color=self.ink()).next_to(fr_pod, DOWN, buff=0.14)

        probe_sig = data["X_full"][24]
        mix_scale = max(1e-6, float(np.max(np.abs(probe_sig))))
        mix_pts = [ax_pod.c2p(float(tv), 1.08 * float(yv) / mix_scale) for tv, yv in zip(t_v, probe_sig)]
        c_mix = DashedVMobject(VMobject(color=self.ink(), stroke_width=2.2, stroke_opacity=0.65).set_points_as_corners(mix_pts), num_dashes=48)

        pod_scale = max(1e-6, float(np.max(np.abs(data["pod_time1"]))))
        pod_pts = [ax_pod.c2p(float(tv), 1.12 * float(yv) / pod_scale) for tv, yv in zip(t_v, data["pod_time1"])]
        c_pod = VMobject(color=self.accent_alt(), stroke_width=3.6).set_points_as_corners(pod_pts)
        pod_note = self.make_text("Mixed rates", color=self.accent_alt()).scale(0.66).move_to(ax_pod.c2p(0.50 * t_hi, -1.64))

        # Center panel: Zero-padded smooth FFT amplitude vs frequency with >= 20% headroom + numeric f1, f2
        f_max = 2.0
        n_fft = 16384
        fft_f = np.fft.rfftfreq(n_fft, d=dt_dense)
        fft_a = np.abs(np.fft.rfft(probe_sig, n=n_fft)) / float(n_t_dense)
        mask_f = fft_f <= f_max
        fft_max = max(1e-6, float(np.max(fft_a[mask_f])))
        ax_fft, _, fr_fft = _make_plot_axes(
            self, center=(0.0, 0.30, 0.0), x_len=3.65, y_len=3.25,
            x_range=(0.0, f_max, 0.5), y_range=(-0.08, 1.55, 0.5))
        hdr_fft = self.make_text("Probe FFT", color=self.highlight()).scale(0.76).next_to(fr_fft, UP, buff=0.14)
        fft_pts = [ax_fft.c2p(float(fv), 0.96 * float(av) / fft_max) for fv, av in zip(fft_f[mask_f], fft_a[mask_f])]
        c_fft = VMobject(color=self.highlight(), stroke_width=3.6).set_points_as_corners(fft_pts)
        fft_note = self.make_text("No shape or decay", color=self.highlight()).scale(0.62).move_to(ax_fft.c2p(1.00, 1.35))

        f1_guide = DashedLine(ax_fft.c2p(data["f1"], -0.08), ax_fft.c2p(data["f1"], 1.04), color=self.accent(), stroke_width=1.6, dash_length=0.08)
        f2_guide = DashedLine(ax_fft.c2p(data["f2"], -0.08), ax_fft.c2p(data["f2"], 0.86), color=ManimColor("#4ADE80"), stroke_width=1.6, dash_length=0.08)
        fft_guides = VGroup(f1_guide, f2_guide)
        f1_lab = MathTex(rf"f_1={data['f1']:.2f}", font_size=21, color=self.accent()).next_to(ax_fft.c2p(data["f1"], -0.08), DOWN, buff=0.14)
        f2_lab = MathTex(rf"f_2={data['f2']:.2f}", font_size=21, color=ManimColor("#4ADE80")).next_to(ax_fft.c2p(data["f2"], -0.08), DOWN, buff=0.14)
        xl_fft = MathTex(r"f\;[\mathrm{Hz}]", font_size=24, color=self.ink()).next_to(fr_fft, DOWN, buff=0.52)

        # Right panel: DMD clean single-frequency decaying wave components with +25% headroom
        ax_dmd, _, fr_dmd = _make_plot_axes(
            self, center=(4.45, 0.30, 0.0), x_len=3.65, y_len=3.25,
            x_range=(0.0, t_hi, 1.5), y_range=(-2.00, 2.00, 1.0))
        hdr_dmd = self.make_text("Exact DMD", color=ManimColor("#4ADE80")).scale(0.76).next_to(fr_dmd, UP, buff=0.14)
        xl_dmd = MathTex(r"t\;[\mathrm{s}]", font_size=26, color=self.ink()).next_to(fr_dmd, DOWN, buff=0.14)

        y1_clean = 1.10 * np.exp(data["sigma1"] * t_v) * np.cos(2.0 * math.pi * data["f1"] * t_v)
        y2_clean = 0.84 * np.exp(data["sigma2"] * t_v) * np.cos(2.0 * math.pi * data["f2"] * t_v + 0.4)
        c_d1 = VMobject(color=self.accent(), stroke_width=3.6).set_points_as_corners([ax_dmd.c2p(float(tv), float(yv)) for tv, yv in zip(t_v, y1_clean)])
        c_d2 = VMobject(color=ManimColor("#4ADE80"), stroke_width=3.2).set_points_as_corners([ax_dmd.c2p(float(tv), float(yv)) for tv, yv in zip(t_v, y2_clean)])
        dmd_note = self.make_text("One rate per mode", color=ManimColor("#4ADE80")).scale(0.62).move_to(ax_dmd.c2p(0.50 * t_hi, -1.64))

        # Split bottom equation using alpha_j (consistent with s01 and s05, no collision with s03 sigma_j)
        eq_lhs = MathTex(r"\mu_j", font_size=38, color=self.accent())
        eq_eq = MathTex(r"=", font_size=38, color=self.ink())
        eq_rhs = MathTex(r"e^{(\alpha_j + i\,2\pi f_j)\Delta t}", font_size=38, color=self.highlight())
        eq_bot = VGroup(eq_lhs, eq_eq, eq_rhs).arrange(RIGHT, buff=0.24).to_edge(DOWN, buff=0.30)

        # Beat 0: Immediately display headline + mixed signal trace + POD & FFT frames (zero empty start!)
        self.play_for_beat(
            0, FadeIn(headline), FadeIn(fr_pod), FadeIn(hdr_pod), FadeIn(xl_pod),
            Create(c_mix), FadeIn(fr_fft), FadeIn(hdr_fft), FadeIn(xl_fft),
            total_beats=11, frac=1.00)

        # Beat 1: Focus on POD panel on the left
        self.play_for_beat(1, Indicate(hdr_pod, color=self.accent_alt(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 2: Immediately animate red POD Mode 1 waveform synced to speech
        self.play_for_beat(2, FadeOut(c_mix), Create(c_pod), total_beats=11, frac=1.00)

        # Beat 3: Show mixed-rate label on POD Mode 1
        self.play_for_beat(3, FadeIn(pod_note), Indicate(c_pod, color=self.accent_alt(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 4: Emphasize POD mode mixing
        self.play_for_beat(4, Indicate(pod_note, color=self.highlight(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 5: Draw smooth zero-padded FFT spectrum in center panel
        self.play_for_beat(5, Indicate(hdr_fft, color=self.highlight(), scale_factor=1.0), Create(c_fft), total_beats=11, frac=1.00)

        # Beat 6: Reveal numeric frequency peak labels f1, f2 and decay limitation note
        self.play_for_beat(6, FadeIn(fft_guides), FadeIn(f1_lab), FadeIn(f2_lab), FadeIn(fft_note), total_beats=11, frac=1.00)

        # Beat 7: Highlight FFT smearing
        self.play_for_beat(7, Indicate(c_fft, color=self.highlight(), scale_factor=1.0), Indicate(fft_note, color=self.highlight(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 8 & 9: Right DMD panel with separated pure decaying waves + bottom mu_j formula
        self.play_for_beat(8, FadeIn(fr_dmd), FadeIn(hdr_dmd), FadeIn(xl_dmd), Create(c_d1), Create(c_d2), FadeIn(dmd_note), total_beats=11, frac=1.00)
        self.play_for_beat(9, Write(eq_bot), total_beats=11, frac=1.00)

        # Beat 10: Smooth fade out into Scene 03
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_pod), FadeOut(hdr_pod), FadeOut(xl_pod), FadeOut(c_pod), FadeOut(pod_note),
            FadeOut(fr_fft), FadeOut(hdr_fft), FadeOut(xl_fft), FadeOut(c_fft), FadeOut(fft_guides),
            FadeOut(f1_lab), FadeOut(f2_lab), FadeOut(fft_note),
            FadeOut(fr_dmd), FadeOut(hdr_dmd), FadeOut(xl_dmd), FadeOut(c_d1), FadeOut(c_d2), FadeOut(dmd_note),
            FadeOut(eq_bot))


# ---------------------------------------------------------------------------
# Scene 03: Shifted Snapshot Pairs X, X' and Low-Rank SVD Threshold (11 beats)
# ---------------------------------------------------------------------------

class SnapshotPairsSvdScene(SciVidScene):
    scene_id = "s03_snapshot_pairs_svd"
    default_duration_s = 80.0

    def construct(self):
        from manim import (
            Create, DashedLine, Dot, DOWN, FadeIn, FadeOut, Indicate, LEFT,
            Line, ManimColor, MathTex, Rectangle, RIGHT, UP, VGroup, Write,
        )

        headline = self.make_text("Shifted snapshots and SVD filter sensor noise")
        headline.to_edge(UP, buff=0.34)

        # Left side: Widened 0-indexed snapshot matrices X = [x_0..x_{m-1}] and X' = [x_1..x_m]
        def make_snapshot_matrix(cols, center, accent_col, lbl_tex):
            grp = VGroup()
            cw, ch = 0.64, 2.35
            gap = 0.05
            for idx, c_txt in enumerate(cols):
                r = Rectangle(
                    width=cw, height=ch,
                    fill_color=accent_col, fill_opacity=0.22 + 0.08 * (idx % 3),
                    stroke_color=accent_col, stroke_width=1.8).move_to([center[0] + (idx - 1.5) * (cw + gap), center[1], 0.0])
                t = MathTex(c_txt, font_size=22, color=self.ink()).move_to(r.get_center())
                grp.add(r, t)
            lbl = MathTex(lbl_tex, font_size=34, color=accent_col).next_to(grp, UP, buff=0.16)
            return VGroup(grp, lbl)

        mat_x = make_snapshot_matrix([r"\mathbf{x}_0", r"\mathbf{x}_1", r"\cdots", r"\mathbf{x}_{m-1}"], (-5.25, 0.35), self.accent(), r"\mathbf{X}")
        mat_xp = make_snapshot_matrix([r"\mathbf{x}_1", r"\mathbf{x}_2", r"\cdots", r"\mathbf{x}_m"], (-1.35, 0.35), self.highlight(), r"\mathbf{X}'")
        map_arr = MathTex(r"\xrightarrow{\mathbf{A}}", font_size=36, color=self.ink()).move_to([-3.30, 0.35, 0.0])

        # Right side: Real singular-value spectrum with Gavish-Donoho threshold tau + rank cutoff r = 4
        noisy = noisy_lowrank_snapshots(n_x=40, n_t=48, dt=0.08, noise_std=0.055, seed=7)
        s_vals = noisy["S"][:16]
        tau = noisy["gd"]["tau"]
        r_cut = noisy["gd"]["rank"]
        s_max = float(s_vals[0]) * 1.15

        ax_s, _, fr_s = _make_plot_axes(
            self, center=(3.65, 0.25, 0.0), x_len=5.15, y_len=3.45,
            x_range=(0.5, 16.5, 4.0), y_range=(0.0, s_max, max(1.0, round(s_max / 3.0))))
        s_hdr = self.make_text("Singular Values", color=self.ink()).scale(0.74).next_to(fr_s, UP, buff=0.14)
        xs_lab = MathTex(r"\text{Index } j", font_size=28, color=self.ink()).next_to(fr_s, DOWN, buff=0.12)
        ys_lab = MathTex(r"\sigma_j", font_size=32, color=self.ink()).next_to(fr_s, LEFT, buff=0.18)

        sig_stems = VGroup()
        sig_dots = VGroup()
        for idx, sv in enumerate(s_vals, start=1):
            is_sig = sv > tau
            col = ManimColor("#4ADE80") if is_sig else self.accent_alt()
            p_bot = ax_s.c2p(float(idx), 0.0)
            p_top = ax_s.c2p(float(idx), float(sv))
            sig_stems.add(Line(p_bot, p_top, color=col, stroke_width=4.2 if is_sig else 2.6))
            sig_dots.add(Dot(p_top, radius=0.075 if is_sig else 0.055, color=col))

        tau_line = DashedLine(ax_s.c2p(0.5, tau), ax_s.c2p(16.5, tau), color=self.highlight(), stroke_width=2.6)
        tau_tag = MathTex(r"\tau = \omega(\beta)\sigma_{\mathrm{med}}", font_size=26, color=self.highlight()).move_to(ax_s.c2p(11.3, tau + 0.16 * s_max))
        r_line = DashedLine(ax_s.c2p(float(r_cut) + 0.5, 0.0), ax_s.c2p(float(r_cut) + 0.5, s_max), color=ManimColor("#4ADE80"), stroke_width=2.2)
        r_tag = MathTex(rf"r = {r_cut}", font_size=26, color=ManimColor("#4ADE80")).move_to(ax_s.c2p(float(r_cut) + 2.4, 0.85 * s_max))

        # Split bottom equations (never crossfaded at same y-position)
        eq_lin = VGroup(
            MathTex(r"\mathbf{X}'", font_size=36, color=self.highlight()),
            MathTex(r"\approx", font_size=36, color=self.ink()),
            MathTex(r"\mathbf{A}\mathbf{X}, \quad \mathbf{A} = \mathbf{X}'\mathbf{X}^+", font_size=36, color=self.accent()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.30)

        eq_svd = VGroup(
            MathTex(r"\mathbf{X}", font_size=36, color=self.accent()),
            MathTex(r"\approx", font_size=36, color=self.ink()),
            MathTex(r"\mathbf{U}_r \boldsymbol{\Sigma}_r \mathbf{V}_r^*", font_size=36, color=ManimColor("#4ADE80")),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.30)

        # Beat 0 & 1: Headline + snapshot matrix X
        self.play_for_beat(0, FadeIn(headline), FadeIn(mat_x), total_beats=11, frac=1.00)
        self.play_for_beat(1, Indicate(mat_x[0], color=self.accent(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 2 & 3: Partner shifted matrix X' and column-pair arrow A
        self.play_for_beat(2, FadeIn(mat_xp), total_beats=11, frac=1.00)
        self.play_for_beat(3, Write(map_arr), total_beats=11, frac=1.00)

        # Beat 4 & 5: Best-fit propagator equation X' ~ A X and A = X' X^+
        self.play_for_beat(4, Write(eq_lin), total_beats=11, frac=1.00)
        self.play_for_beat(5, Indicate(eq_lin[2], color=self.accent(), scale_factor=1.0), total_beats=11, frac=1.00)

        # Beat 6 & 7: Reveal singular value spectrum showing clean elbow + noisy tail
        self.play_for_beat(6, FadeIn(fr_s), FadeIn(s_hdr), FadeIn(xs_lab), FadeIn(ys_lab), total_beats=11, frac=1.00)
        self.play_for_beat(7, Create(sig_stems), FadeIn(sig_dots), total_beats=11, frac=1.00)

        # Beat 8: Swap bottom equation cleanly AND draw Gavish-Donoho cutoff + r = 4 line before hero capture
        self.play_for_beat(8, FadeOut(eq_lin), total_beats=11, frac=0.28)
        self.play_for_beat(8, Write(eq_svd), Create(tau_line), FadeIn(tau_tag), Create(r_line), FadeIn(r_tag), total_beats=11, frac=1.00)

        # Beat 9: Highlight Gavish-Donoho cutoff tau and rank cutoff r = 4 as spoken
        self.play_for_beat(
            9,
            Indicate(tau_tag, color=self.highlight(), scale_factor=1.0),
            Indicate(r_tag, color=ManimColor("#4ADE80"), scale_factor=1.0),
            total_beats=11, frac=1.00)

        # Beat 10: Smooth fade out into Scene 04
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(mat_x), FadeOut(mat_xp), FadeOut(map_arr),
            FadeOut(fr_s), FadeOut(s_hdr), FadeOut(xs_lab), FadeOut(ys_lab),
            FadeOut(sig_stems), FadeOut(sig_dots),
            FadeOut(tau_line), FadeOut(tau_tag), FadeOut(r_line), FadeOut(r_tag), FadeOut(eq_svd))


# ---------------------------------------------------------------------------
# Scene 04: Reduced r x r Operator A_tilde, Eigenpairs & Exact vs Projected Modes (12 beats)
# ---------------------------------------------------------------------------

class ReducedOperatorModesScene(SciVidScene):
    scene_id = "s04_reduced_operator_modes"
    default_duration_s = 86.0

    def construct(self):
        from manim import (
            Arrow, DOWN, FadeIn, FadeOut, Indicate, LEFT, Line, ManimColor,
            MathTex, Rectangle, RIGHT, Square, Tex, UP, VGroup, Write,
        )

        headline = Tex(
            r"Projecting $\mathbf{A}$ builds exact modes from $r$ eigenpairs",
            font_size=self.font_size, color=self.ink()
        ).to_edge(UP, buff=0.34)

        noisy = noisy_lowrank_snapshots(n_x=40, n_t=48, dt=0.08, noise_std=0.055, seed=7)
        dmd = noisy["dmd"]

        # Left visual: Huge n x n matrix A shrinking via U_r^* A U_r to tiny r x r A_tilde
        big_box = Square(side_length=2.45, fill_color=self.accent_alt(), fill_opacity=0.16, stroke_color=self.accent_alt(), stroke_width=2.2).move_to([-4.35, 0.35, 0.0])
        big_lbl = MathTex(r"\mathbf{A} \in \mathbb{R}^{n \times n}", font_size=28, color=self.accent_alt()).move_to(big_box.get_center())

        proj_shaft = Arrow([-2.92, 0.35, 0.0], [-1.32, 0.35, 0.0], buff=0.0, color=self.ink(), stroke_width=2.8, max_tip_length_to_length_ratio=0.18)
        proj_lbl = MathTex(r"\mathbf{U}_r^*\mathbf{A}\mathbf{U}_r", font_size=26, color=self.ink()).next_to(proj_shaft, UP, buff=0.14)
        proj_arr = VGroup(proj_shaft, proj_lbl)

        small_box = Square(side_length=1.18, fill_color=self.accent(), fill_opacity=0.34, stroke_color=self.accent(), stroke_width=2.6).move_to([-0.55, 0.35, 0.0])
        small_lbl = MathTex(r"\tilde{\mathbf{A}}", font_size=34, color=self.ink()).move_to(small_box.get_center())
        small_dim = MathTex(r"r \times r", font_size=26, color=self.accent()).next_to(small_box, DOWN, buff=0.16)

        # Right visual: Exact vs Projected eigen-residual bar comparison with explicit 10^{-15}..10^0 y-ticks
        ax_r, _, fr_r = _make_plot_axes(
            self, center=(3.85, 0.35, 0.0), x_len=4.65, y_len=3.35,
            x_range=(0.0, 3.0, 3.0), y_range=(-16.0, 0.8, 5.0))
        yr_lab = MathTex(r"\|\mathbf{A}\boldsymbol{\phi}-\mu\boldsymbol{\phi}\|/\|\boldsymbol{\phi}\|", font_size=24, color=self.ink()).next_to(fr_r, UP, buff=0.14)

        y_ticks_r = VGroup()
        for exp_v in (-15, -10, -5, 0):
            pt_y = ax_r.c2p(0.0, float(exp_v))
            y_ticks_r.add(Line(pt_y, pt_y + LEFT * 0.09, color=self.ink(), stroke_width=1.6))
            y_ticks_r.add(MathTex(rf"10^{{{exp_v}}}", font_size=21, color=self.ink()).next_to(pt_y, LEFT, buff=0.14))

        ex_res = max(1e-15, float(np.mean(dmd["exact_residuals"])))
        pr_res = max(1e-15, float(np.mean(dmd["proj_residuals"])))
        bar_ex_y = max(-15.2, min(0.0, math.log10(ex_res)))
        bar_pr_y = max(-15.2, min(0.0, math.log10(pr_res)))

        def make_log_bar(x_c, y_val, raw_val, col, tag_tex):
            p_b = ax_r.c2p(x_c, -16.0)
            p_t = ax_r.c2p(x_c, y_val)
            h_bar = max(0.22, float(p_t[1] - p_b[1]))
            rect = Rectangle(
                width=0.95, height=h_bar,
                fill_color=col, fill_opacity=0.68, stroke_color=col, stroke_width=2.2
            ).move_to([p_b[0], p_b[1] + 0.5 * h_bar, 0.0])
            tag = MathTex(tag_tex, font_size=24, color=col).next_to(fr_r, DOWN, buff=0.14).set_x(p_b[0])
            val_t = MathTex(_sci_tex(raw_val), font_size=21, color=self.ink()).next_to(rect, UP, buff=0.10)
            return VGroup(rect, tag, val_t)

        bar_exact = make_log_bar(0.95, bar_ex_y, ex_res, ManimColor("#4ADE80"), r"\boldsymbol{\Phi}_{\mathrm{exact}}")
        bar_proj = make_log_bar(2.05, bar_pr_y, pr_res, self.highlight(), r"\boldsymbol{\Phi}_{\mathrm{proj}}")

        # Staged bottom equations with individually highlightable symbols (zero scale_factor jumps)
        eq_atilde = VGroup(
            MathTex(r"\tilde{\mathbf{A}}", font_size=36, color=self.accent()),
            MathTex(r"=", font_size=36, color=self.ink()),
            MathTex(r"\mathbf{U}_r^*\mathbf{X}'\mathbf{V}_r\boldsymbol{\Sigma}_r^{-1}", font_size=36, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.30)

        eq_eig_at = MathTex(r"\tilde{\mathbf{A}}", font_size=35, color=self.accent())
        eq_eig_w = MathTex(r"\mathbf{W}", font_size=35, color=self.accent())
        eq_eig_eq = MathTex(r"=", font_size=35, color=self.ink())
        eq_eig_w2 = MathTex(r"\mathbf{W}", font_size=35, color=self.accent())
        eq_eig_lam = MathTex(r"\boldsymbol{\Lambda},\quad \boldsymbol{\Lambda}=\mathrm{diag}(\mu_1,\dots,\mu_r)", font_size=33, color=self.highlight())
        eq_eig = VGroup(eq_eig_at, eq_eig_w, eq_eig_eq, eq_eig_w2, eq_eig_lam).arrange(RIGHT, buff=0.14).to_edge(DOWN, buff=0.30)

        eq_phi = VGroup(
            MathTex(r"\boldsymbol{\Phi}_{\mathrm{exact}}", font_size=35, color=ManimColor("#4ADE80")),
            MathTex(r"=", font_size=35, color=self.ink()),
            MathTex(r"\mathbf{X}'\mathbf{V}_r\boldsymbol{\Sigma}_r^{-1}\mathbf{W}", font_size=35, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.30)

        # Beat 0 & 1: Headline + huge n x n operator A -> projected tiny r x r A_tilde
        self.play_for_beat(0, FadeIn(headline), FadeIn(big_box), FadeIn(big_lbl), total_beats=12, frac=1.00)
        self.play_for_beat(1, FadeIn(proj_arr), FadeIn(small_box), FadeIn(small_lbl), FadeIn(small_dim), total_beats=12, frac=1.00)

        # Beat 2: Write A_tilde formula & pulse compact operator
        self.play_for_beat(2, Write(eq_atilde), Indicate(small_box, color=self.accent(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 3: Pulse projection arrow and compact A_tilde (keep right panel clean until eigen-lifting on Beat 7)
        self.play_for_beat(
            3,
            Indicate(proj_lbl, color=self.highlight(), scale_factor=1.06),
            Indicate(small_box, color=self.accent(), scale_factor=1.06),
            total_beats=12, frac=1.00)

        # Beat 4: Swap to A_tilde W = W Lambda and pulse Lambda visibly on its exact spoken beat
        self.play_for_beat(4, FadeOut(eq_atilde), total_beats=12, frac=0.28)
        self.play_for_beat(4, Write(eq_eig), total_beats=12, frac=0.68)
        self.play_for_beat(4, Indicate(eq_eig_lam, color=self.highlight(), scale_factor=1.08), total_beats=12, frac=1.00)

        # Beat 5: Pulse W visibly right on Beat 5 (zero 1-beat lag!)
        self.play_for_beat(
            5,
            Indicate(eq_eig_w, color=self.highlight(), scale_factor=1.10),
            Indicate(eq_eig_w2, color=self.highlight(), scale_factor=1.10),
            Indicate(small_box, color=self.highlight(), scale_factor=1.06),
            total_beats=12, frac=1.00)

        # Beat 6: Pulse A_tilde and giant n-by-n operator A visibly right on Beat 6
        self.play_for_beat(
            6,
            Indicate(small_lbl, color=self.highlight(), scale_factor=1.10),
            Indicate(big_lbl, color=self.highlight(), scale_factor=1.08),
            Indicate(eq_eig_lam, color=self.highlight(), scale_factor=1.06),
            total_beats=12, frac=1.00)

        # Beat 7: Swap cleanly to Exact DMD mode lifting formula AND reveal right eigen-residual axes
        self.play_for_beat(7, FadeOut(eq_eig), total_beats=12, frac=0.30)
        self.play_for_beat(7, Write(eq_phi), FadeIn(fr_r), FadeIn(y_ticks_r), FadeIn(yr_lab), total_beats=12, frac=1.00)

        # Beat 8: Highlight lifting formula AND populate BOTH bars before 72% hero capture mark
        self.play_for_beat(8, Indicate(eq_phi[2], color=self.highlight(), scale_factor=1.0), total_beats=12, frac=0.35)
        self.play_for_beat(8, FadeIn(bar_exact), FadeIn(bar_proj), total_beats=12, frac=0.72)
        self.play_for_beat(8, total_beats=12, frac=1.00)

        # Beat 9: Highlight Exact DMD machine-zero bar as spoken
        self.play_for_beat(
            9,
            Indicate(bar_exact[0], color=ManimColor("#4ADE80"), scale_factor=1.0),
            Indicate(bar_exact[2], color=ManimColor("#4ADE80"), scale_factor=1.0),
            total_beats=12, frac=1.00)

        # Beat 10: Highlight Projected DMD baseline bar as spoken
        self.play_for_beat(
            10,
            Indicate(bar_proj[0], color=self.highlight(), scale_factor=1.0),
            Indicate(bar_proj[2], color=self.highlight(), scale_factor=1.0),
            total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Scene 05
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(big_box), FadeOut(big_lbl), FadeOut(proj_arr),
            FadeOut(small_box), FadeOut(small_lbl), FadeOut(small_dim),
            FadeOut(fr_r), FadeOut(y_ticks_r), FadeOut(yr_lab), FadeOut(bar_exact), FadeOut(bar_proj), FadeOut(eq_phi))


# ---------------------------------------------------------------------------
# Scene 05: Complex Unit Circle, Continuous Rates & Nyquist Aliasing (12 beats)
# ---------------------------------------------------------------------------

class UnitCircleNyquistScene(SciVidScene):
    scene_id = "s05_unit_circle_nyquist"
    default_duration_s = 90.0

    def construct(self):
        from manim import (
            Axes, Create, DashedLine, Dot, DOWN, FadeIn, FadeOut,
            Indicate, LEFT, Line, ManimColor, MathTex, RIGHT, UP, VGroup,
            VMobject, Write,
        )

        headline = self.make_text("Unit-circle poles give continuous rates and Nyquist bounds")
        headline.to_edge(UP, buff=0.34)

        # Left framed plot: Widened complex z-plane [-1.60, 1.60] with Re(mu)/Im(mu) labels and interior poles
        ax_z = Axes(
            x_range=[-1.60, 1.60, 0.5], y_range=[-1.60, 1.60, 0.5],
            x_length=4.4, y_length=4.0,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([-3.35, 0.18, 0.0])
        fr_z = _frame_axes(self, ax_z, (-1.60, 1.60), (-1.60, 1.60), 2.1)
        z_re = Line(ax_z.c2p(-1.60, 0.0), ax_z.c2p(1.60, 0.0), color=self.ink(), stroke_width=1.2, stroke_opacity=0.45)
        z_im = Line(ax_z.c2p(0.0, -1.60), ax_z.c2p(0.0, 1.60), color=self.ink(), stroke_width=1.2, stroke_opacity=0.45)
        z_hdr = MathTex(r"\text{Discrete } \mu_j", font_size=30, color=self.ink()).next_to(fr_z, UP, buff=0.12)
        z_xlab = MathTex(r"\mathrm{Re}(\mu)", font_size=24, color=self.ink()).next_to(fr_z, DOWN, buff=0.14)
        z_ylab = MathTex(r"\mathrm{Im}(\mu)", font_size=24, color=self.ink()).next_to(fr_z, LEFT, buff=0.14)
        unit_c = VMobject(color=self.highlight(), stroke_width=2.8).set_points_as_corners(
            [ax_z.c2p(math.cos(th), math.sin(th)) for th in np.linspace(0.0, 2.0 * math.pi, 160)])

        # Three well-separated poles across distinct quadrants; |mu|<1 sits well inside circle (>= 32 px clear of arc)
        p_dec = ax_z.c2p(0.38, -0.26)
        p_neu = ax_z.c2p(1.00 * math.cos(2.20), 1.00 * math.sin(2.20))
        p_gro = ax_z.c2p(1.18 * math.cos(0.55), 1.18 * math.sin(0.55))
        d_dec = Dot(p_dec, radius=0.095, color=self.accent())
        d_neu = Dot(p_neu, radius=0.095, color=ManimColor("#4ADE80"))
        d_gro = Dot(p_gro, radius=0.095, color=self.accent_alt())
        lbl_dec = MathTex(r"|\mu|<1", font_size=23, color=self.accent()).next_to(d_dec, DOWN, buff=0.10)
        lbl_neu = MathTex(r"|\mu|=1", font_size=23, color=ManimColor("#4ADE80")).next_to(d_neu, UP, buff=0.10)
        lbl_gro = MathTex(r"|\mu|>1", font_size=23, color=self.accent_alt()).move_to(ax_z.c2p(0.86, 1.04))

        # Top-right framed plot: Continuous s-plane omega = alpha + i 2 pi f
        ax_s = Axes(
            x_range=[-3.0, 2.0, 1.0], y_range=[-4.5, 4.5, 1.5],
            x_length=5.6, y_length=1.88,
            axis_config={"stroke_width": 0.0, "include_numbers": False, "include_tip": False, "include_ticks": False}
        ).move_to([2.90, 1.32, 0.0])
        fr_s = _frame_axes(self, ax_s, (-3.0, 2.0), (-4.5, 4.5), 2.1)
        s_re = Line(ax_s.c2p(-3.0, 0.0), ax_s.c2p(2.0, 0.0), color=self.ink(), stroke_width=1.1, stroke_opacity=0.45)
        s_im = DashedLine(ax_s.c2p(0.0, -4.5), ax_s.c2p(0.0, 4.5), color=self.highlight(), stroke_width=2.2)
        s_hdr = MathTex(r"\text{Continuous } \omega_j = \alpha_j + i\,2\pi f_j", font_size=26, color=self.ink()).next_to(fr_s, UP, buff=0.10)
        ds_dec = Dot(ax_s.c2p(-1.6, 2.1), radius=0.088, color=self.accent())
        ds_neu = Dot(ax_s.c2p(0.0, 3.0), radius=0.088, color=ManimColor("#4ADE80"))
        ds_gro = Dot(ax_s.c2p(1.1, 1.5), radius=0.088, color=self.accent_alt())
        stab_tag = MathTex(r"\alpha < 0\text{ stable}", font_size=24, color=self.accent()).move_to(ax_s.c2p(-1.65, -2.5))

        # Bottom-right framed plot: Full Nyquist aliasing panel with 5% horizontal padding so endpoint dots clear borders
        nyq = nyquist_aliasing_demo(dt=0.25, f_true=2.80, t_end=2.0)
        ax_n, _, fr_n = _make_plot_axes(
            self, center=(2.90, -1.16, 0.0), x_len=5.6, y_len=1.88,
            x_range=(-0.10, 2.10, 0.5), y_range=(-1.40, 1.40, 1.0))
        n_hdr = MathTex(r"\text{Aliasing above } f_{\mathrm{Nyq}}", font_size=26, color=self.accent_alt()).next_to(fr_n, UP, buff=0.10)
        c_true = VMobject(color=self.accent_alt(), stroke_width=2.6).set_points_as_corners(
            [ax_n.c2p(float(t), float(y)) for t, y in zip(nyq["t_dense"], nyq["y_true"])])
        c_alias = VMobject(color=self.accent(), stroke_width=3.6).set_points_as_corners(
            [ax_n.c2p(float(t), float(y)) for t, y in zip(nyq["t_dense"], nyq["y_alias"])])
        samp_dots = VGroup(*[Dot(ax_n.c2p(float(t), float(y)), radius=0.082, color=self.highlight()) for t, y in zip(nyq["t_samp"], nyq["y_samp"])])

        # Split bottom equations
        eq_omega = VGroup(
            MathTex(r"\omega_j", font_size=36, color=self.accent()),
            MathTex(r"=", font_size=36, color=self.ink()),
            MathTex(r"\frac{\ln \mu_j}{\Delta t} = \alpha_j + i\,2\pi f_j", font_size=36, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.28)

        eq_nyq = VGroup(
            MathTex(r"f_{\mathrm{Nyq}}", font_size=36, color=self.accent_alt()),
            MathTex(r"=", font_size=36, color=self.ink()),
            MathTex(r"\frac{1}{2\Delta t}", font_size=36, color=self.highlight()),
        ).arrange(RIGHT, buff=0.22).to_edge(DOWN, buff=0.28)

        # Beat 0 & 1: Headline + complex z-plane + unit circle
        self.play_for_beat(
            0, FadeIn(headline), FadeIn(fr_z), FadeIn(z_re), FadeIn(z_im),
            FadeIn(z_hdr), FadeIn(z_xlab), FadeIn(z_ylab), Create(unit_c),
            total_beats=12, frac=1.00)
        self.play_for_beat(1, Indicate(unit_c, color=self.highlight(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 2, 3, 4: Reveal decaying (|mu|<1), neutral (|mu|=1), and growing (|mu|>1) poles
        self.play_for_beat(2, FadeIn(d_dec), FadeIn(lbl_dec), total_beats=12, frac=1.00)
        self.play_for_beat(3, FadeIn(d_neu), FadeIn(lbl_neu), total_beats=12, frac=1.00)
        self.play_for_beat(4, FadeIn(d_gro), FadeIn(lbl_gro), total_beats=12, frac=1.00)

        # Beat 5: Highlight phase angle radius on neutral pole
        rad_line = Line(ax_z.c2p(0.0, 0.0), p_neu, color=ManimColor("#4ADE80"), stroke_width=2.6)
        self.play_for_beat(5, Create(rad_line), total_beats=12, frac=1.00)

        # Beat 6 & 7: Reveal logarithmic map omega_j = ln(mu_j)/dt and top-right continuous s-plane
        self.play_for_beat(6, Write(eq_omega), total_beats=12, frac=1.00)
        self.play_for_beat(7, FadeIn(fr_s), FadeIn(s_re), FadeIn(s_im), FadeIn(s_hdr), FadeIn(ds_dec), FadeIn(ds_neu), FadeIn(ds_gro), total_beats=12, frac=1.00)

        # Beat 8: Highlight stable left half-plane AND render complete aliasing panel before 72% hero capture mark
        self.play_for_beat(8, FadeIn(stab_tag), Indicate(ds_dec, color=self.accent(), scale_factor=1.0), total_beats=12, frac=0.38)
        self.play_for_beat(8, FadeIn(fr_n), FadeIn(n_hdr), Create(c_true), FadeIn(samp_dots), Create(c_alias), total_beats=12, frac=0.72)
        self.play_for_beat(8, total_beats=12, frac=1.00)

        # Beat 9: Swap bottom equation cleanly to Nyquist limit f_Nyq = 1 / (2 dt) + highlight sample dots
        self.play_for_beat(9, FadeOut(eq_omega), total_beats=12, frac=0.30)
        self.play_for_beat(9, Write(eq_nyq), Indicate(samp_dots, color=self.highlight(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 10: Pulse coral fast wave, sample dots, and folded blue aliased wave synced to speech
        self.play_for_beat(10, Indicate(c_true, color=self.accent_alt(), scale_factor=1.0), total_beats=12, frac=0.45)
        self.play_for_beat(10, Indicate(samp_dots, color=self.highlight(), scale_factor=1.0), Indicate(c_alias, color=self.accent(), scale_factor=1.0), total_beats=12, frac=1.00)

        # Beat 11: Smooth fade out into Part II (Scene 06)
        self.fade_out_at_end(
            FadeOut(headline), FadeOut(fr_z), FadeOut(z_re), FadeOut(z_im),
            FadeOut(z_hdr), FadeOut(z_xlab), FadeOut(z_ylab), FadeOut(unit_c),
            FadeOut(rad_line), FadeOut(d_dec), FadeOut(d_neu), FadeOut(d_gro),
            FadeOut(lbl_dec), FadeOut(lbl_neu), FadeOut(lbl_gro),
            FadeOut(fr_s), FadeOut(s_re), FadeOut(s_im), FadeOut(s_hdr),
            FadeOut(ds_dec), FadeOut(ds_neu), FadeOut(ds_gro), FadeOut(stab_tag),
            FadeOut(fr_n), FadeOut(n_hdr), FadeOut(c_true), FadeOut(c_alias), FadeOut(samp_dots), FadeOut(eq_nyq))
