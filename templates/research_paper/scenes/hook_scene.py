from scivid.manim_runner import SciVid3DScene, SciVidScene


class HookScene(SciVidScene):
    scene_id = "s01_hook"
    default_duration_s = 20.0

    def construct(self):
        from manim import DOWN, FadeIn, RIGHT, Square, Transform, VGroup

        headline = self.make_text("A shrinking sample grows stronger")
        headline.to_edge(DOWN, buff=0.55)
        big = Square(side_length=2.6, color=self.accent(), stroke_width=6)
        small = Square(side_length=1.3, color=self.highlight(), stroke_width=6)
        pair = VGroup(big, small).arrange(RIGHT, buff=1.1)
        pair.next_to(headline, direction=-DOWN, buff=0.7)
        self.play_timed(FadeIn(headline), FadeIn(big), base_s=1.0)
        self.play_timed(Transform(big, small.move_to(big.get_center())), base_s=1.4)
        self.pad_to_cue()


class EvidenceScene(SciVid3DScene):
    scene_id = "s04_evidence"
    default_duration_s = 90.0

    def construct(self):
        from manim import DEGREES, DOWN, FadeIn, LEFT, Write

        self.set_camera_orientation(phi=68 * DEGREES, theta=-42 * DEGREES)
        box = self.make_unit_box(side=4.0)
        axes = self.make_equal_axes(half_span=2.0, axis_length=4.0)
        label = self.make_text("The 3D field matches the test")
        label.to_corner(DOWN + LEFT)
        self.add_fixed_in_frame_mobjects(label)
        self.play_timed(FadeIn(box), FadeIn(axes), base_s=1.2)
        self.play_timed(Write(label), base_s=0.8)
        self.begin_ambient_camera_rotation(rate=0.08)
        self.wait_timed(base_s=2.0)
        self.stop_ambient_camera_rotation()
        self.pad_to_cue()
