from scivid.manim_runner import SciVid3DScene, SciVidScene


class PuzzleScene(SciVidScene):
    scene_id = "s01_hook"
    default_duration_s = 20.0

    def construct(self):
        from manim import DOWN, FadeIn, LEFT, RIGHT, Arrow, Circle, VGroup

        headline = self.make_text("Why does this integral flip sign")
        headline.to_edge(DOWN, buff=0.55)
        loop = Circle(radius=1.5, color=self.accent(), stroke_width=6)
        fwd = Arrow(LEFT, RIGHT, color=self.highlight(), buff=0).next_to(loop, RIGHT, buff=0.4)
        back = Arrow(RIGHT, LEFT, color=self.accent_alt(), buff=0).next_to(loop, LEFT, buff=0.4)
        group = VGroup(loop, fwd, back)
        group.next_to(headline, direction=-DOWN, buff=0.6)
        self.play_timed(FadeIn(headline), FadeIn(loop), base_s=1.0)
        self.play_timed(FadeIn(fwd), FadeIn(back), base_s=1.0)
        self.pad_to_cue()


class IntuitionScene(SciVidScene):
    scene_id = "s02_intuition"
    default_duration_s = 80.0

    def construct(self):
        from manim import DOWN, FadeIn, Write

        headline = self.make_text("The sign follows the boundary walk")
        headline.to_edge(DOWN, buff=0.55)
        self.play_timed(FadeIn(headline), base_s=0.8)
        note = self.make_text("Walk once around the rim", color=self.accent())
        note.next_to(headline, direction=-DOWN, buff=0.6)
        self.play_timed(Write(note), base_s=1.0)
        self.pad_to_cue()


class GeometryScene(SciVid3DScene):
    scene_id = "s03_geometry"
    default_duration_s = 100.0

    def construct(self):
        from manim import DEGREES, DOWN, FadeIn, LEFT, Surface
        import numpy as np

        self.set_camera_orientation(phi=70 * DEGREES, theta=-40 * DEGREES)
        box = self.make_unit_box(side=4.0)
        axes = self.make_equal_axes(half_span=2.0, axis_length=4.0)

        def patch(u, v):
            return np.array([u, v, 0.25 * (u * u + v * v) - 0.6])

        surface = Surface(
            patch, u_range=[-1.4, 1.4], v_range=[-1.4, 1.4],
            fill_opacity=0.55, checkerboard_colors=[self.accent(), self.highlight()])
        label = self.make_text("The surface sits in a cube")
        label.to_corner(DOWN + LEFT)
        self.add_fixed_in_frame_mobjects(label)
        self.play_timed(FadeIn(box), FadeIn(axes), base_s=1.2)
        self.play_timed(FadeIn(surface), FadeIn(label), base_s=1.2)
        self.begin_ambient_camera_rotation(rate=0.07)
        self.wait_timed(base_s=2.0)
        self.stop_ambient_camera_rotation()
        self.pad_to_cue()
