from scivid.manim_runner import SciVid3DScene, SciVidScene


class HookSizePuzzleScene(SciVidScene):
    scene_id = "s01_hook"
    default_duration_s = 20.0

    def construct(self):
        from manim import DOWN, FadeIn, RIGHT, Rectangle, Rotate, UP, VGroup

        headline = self.make_text("Why does the tiny foil trap more")
        headline.to_edge(DOWN, buff=0.55)
        thick = Rectangle(width=3.4, height=1.15, color=self.accent(), stroke_width=6)
        thick.set_fill(self.accent(), opacity=0.18)
        foil = Rectangle(width=3.4, height=0.28, color=self.highlight(), stroke_width=6)
        foil.set_fill(self.highlight(), opacity=0.22)
        pair = VGroup(thick, foil).arrange(RIGHT, buff=1.2)
        pair.move_to([0.0, 0.15, 0.0])
        thick_label = self.make_text("Thick bar", color=self.accent())
        foil_label = self.make_text("Micron foil", color=self.highlight())
        thick_label.next_to(thick, UP, buff=0.35)
        foil_label.next_to(foil, UP, buff=0.35)
        self.play_timed(FadeIn(headline), FadeIn(thick), FadeIn(foil), base_s=1.0)
        self.play_timed(FadeIn(thick_label), FadeIn(foil_label), base_s=0.8)
        self.play_timed(
            Rotate(thick, angle=0.18), Rotate(foil, angle=0.42),
            foil.animate.set_fill(self.highlight(), opacity=0.72),
            base_s=1.4)
        self.pad_to_cue()


class TrapDensityMorphScene(SciVidScene):
    scene_id = "s03_msg_traps"
    default_duration_s = 55.0

    def construct(self):
        from manim import DOWN, FadeIn, MathTex, ReplacementTransform, UP, VGroup, Write

        headline = self.make_text("Strain gradients add hydrogen traps")
        headline.to_edge(UP, buff=0.55)
        taylor = self.make_math(r"\tau = \alpha \mu b \sqrt{\rho}", color=self.accent())
        flow = self.make_math(
            r"\sigma_e = \sigma_Y \sqrt{f^{2}(\varepsilon_e) + l\eta}",
            color=self.accent())
        traps = MathTex(
            r"N_{\mathrm{T}} = \frac{", r"\chi", r"}{", r"l",
            r"b^{2}}\bigl(f^{2}(\varepsilon_e) + ", r"l", r"\eta", r"\bigr)",
            font_size=self.font_size, color=self.ink())
        traps[1].set_color(self.highlight())
        traps[3].set_color(self.accent())
        traps[5].set_color(self.accent())
        traps[6].set_color(self.accent_alt())
        taylor.move_to([0.0, 0.35, 0.0])
        flow.move_to([0.0, 0.35, 0.0])
        traps.move_to([0.0, 0.35, 0.0])
        lab_chi = self.make_text("trap sites", color=self.highlight())
        lab_len = self.make_text("material length", color=self.accent())
        lab_grad = self.make_text("strain gradient", color=self.accent_alt())
        labels = VGroup(lab_chi, lab_len, lab_grad).arrange(DOWN, buff=0.28)
        labels.next_to(traps, DOWN, buff=0.55)
        self.play_timed(FadeIn(headline), Write(taylor), base_s=1.1)
        self.play_timed(ReplacementTransform(taylor, flow), base_s=1.3)
        self.play_timed(ReplacementTransform(flow, traps), base_s=1.3)
        self.play_timed(FadeIn(lab_chi), FadeIn(lab_len), FadeIn(lab_grad), base_s=1.0)
        self.pad_to_cue()


class ThreeGeometries3DScene(SciVid3DScene):
    scene_id = "s05_geometries"
    default_duration_s = 65.0

    def construct(self):
        from manim import (
            DEGREES, DOWN, FadeIn, LEFT, RIGHT, UP, Cylinder, Prism, Sphere, VGroup)

        self.set_camera_orientation(phi=68 * DEGREES, theta=-42 * DEGREES)
        box_t = self.make_unit_box(side=2.4).shift(LEFT * 3.3)
        box_b = self.make_unit_box(side=2.4)
        box_v = self.make_unit_box(side=2.4).shift(RIGHT * 3.3)
        axes_t = self.make_equal_axes(half_span=1.2, axis_length=2.4).shift(LEFT * 3.3)
        axes_b = self.make_equal_axes(half_span=1.2, axis_length=2.4)
        axes_v = self.make_equal_axes(half_span=1.2, axis_length=2.4).shift(RIGHT * 3.3)
        wire = Cylinder(
            radius=0.42, height=1.7, direction=[0.0, 0.0, 1.0],
            fill_opacity=0.28, stroke_width=2.0, color=self.accent())
        wire.shift(LEFT * 3.3)
        foil = Prism(dimensions=[1.7, 1.15, 0.22])
        foil.set_fill(self.highlight(), opacity=0.32)
        foil.set_stroke(self.highlight(), width=2.0)
        void = Sphere(radius=0.72, fill_opacity=0.28, stroke_width=2.0, color=self.accent_alt())
        void.shift(RIGHT * 3.3)
        cap = self.make_text("Uptake grows as size shrinks")
        lab_t = self.make_text("Thin wire", color=self.accent())
        lab_b = self.make_text("Thin foil", color=self.highlight())
        lab_v = self.make_text("Spherical void", color=self.accent_alt())
        cap.to_edge(DOWN, buff=0.45)
        lab_t.to_corner(UP + LEFT)
        lab_b.to_edge(UP, buff=0.45)
        lab_v.to_corner(UP + RIGHT)
        self.add_fixed_in_frame_mobjects(cap, lab_t, lab_b, lab_v)
        boxes = VGroup(box_t, box_b, box_v, axes_t, axes_b, axes_v)
        self.play_timed(FadeIn(boxes), FadeIn(cap), base_s=1.1)
        self.play_timed(FadeIn(wire), FadeIn(lab_t), base_s=1.0)
        self.play_timed(FadeIn(foil), FadeIn(lab_b), base_s=1.0)
        self.play_timed(FadeIn(void), FadeIn(lab_v), base_s=1.0)
        self.play_timed(
            wire.animate.scale(0.62).set_fill(self.accent(), opacity=0.62),
            foil.animate.scale(0.62).set_fill(self.highlight(), opacity=0.68),
            void.animate.scale(0.62).set_fill(self.accent_alt(), opacity=0.62),
            base_s=1.4)
        self.begin_ambient_camera_rotation(rate=0.07)
        self.wait_timed(base_s=2.0)
        self.stop_ambient_camera_rotation()
        self.pad_to_cue()


class ClosingCtaScene(SciVidScene):
    scene_id = "s07_cta"
    default_duration_s = 25.0

    def construct(self):
        from manim import DOWN, FadeIn, Write

        takeaway = self.make_text("Smaller samples trap more hydrogen")
        web = self.make_text("hanfengzhai.github.io/HydrogenMSG.html", color=self.accent())
        code = self.make_text("github.com/hanfengzhai/HydrogenMSG", color=self.highlight())
        takeaway.to_edge(DOWN, buff=1.55)
        web.next_to(takeaway, direction=-DOWN, buff=0.45)
        code.next_to(web, direction=-DOWN, buff=0.35)
        self.play_timed(FadeIn(takeaway), base_s=0.8)
        self.play_timed(Write(web), base_s=1.0)
        self.play_timed(Write(code), base_s=1.0)
        self.pad_to_cue()
