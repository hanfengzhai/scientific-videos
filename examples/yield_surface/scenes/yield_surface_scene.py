from scivid.manim_runner import SciVid3DScene, SciVidScene


class YieldIdeaScene(SciVidScene):
    scene_id = "s02_surface"
    default_duration_s = 30.0

    def construct(self):
        from manim import DOWN, FadeIn, Circle, Square, VGroup

        headline = self.make_text("A yield surface splits the stresses")
        headline.to_edge(DOWN, buff=0.55)
        inside = Circle(radius=1.35, color=self.accent(), stroke_width=6)
        box = Square(side_length=3.4, color=self.ink(), stroke_width=3)
        pair = VGroup(box, inside)
        pair.next_to(headline, direction=-DOWN, buff=0.55)
        self.play_timed(FadeIn(headline), FadeIn(box), base_s=0.9)
        self.play_timed(FadeIn(inside), base_s=1.0)
        self.pad_to_cue()


class YieldCompareScene(SciVid3DScene):
    scene_id = "s05_compare"
    default_duration_s = 50.0

    def construct(self):
        from manim import (
            DEGREES, DOWN, FadeIn, LEFT, RIGHT, Cylinder, Line3D)
        import numpy as np

        self.set_camera_orientation(phi=68 * DEGREES, theta=-48 * DEGREES)
        box = self.make_unit_box(side=4.0)
        axes = self.make_equal_axes(half_span=2.0, axis_length=4.0)
        hydro = np.array([1.0, 1.0, 1.0], dtype=float)
        hydro = hydro / np.linalg.norm(hydro)
        cylinder = Cylinder(
            radius=1.15, height=3.2, direction=hydro,
            fill_opacity=0.18, stroke_width=2.0, color=self.accent())
        hexagon = self._tresca_prism(radius=1.15, height=3.2, axis=hydro)
        axis_line = Line3D(
            start=-1.8 * hydro, end=1.8 * hydro, color=self.highlight(), thickness=0.02)
        label_vm = self.make_text("von Mises cylinder", color=self.accent())
        label_tr = self.make_text("Tresca hexagon", color=self.accent_alt())
        caption = self.make_text("Cylinder versus hexagon in 3D")
        label_vm.to_corner(DOWN + LEFT)
        label_tr.to_corner(DOWN + RIGHT)
        caption.to_edge(DOWN, buff=0.35)
        self.add_fixed_in_frame_mobjects(label_vm, label_tr, caption)
        self.play_timed(FadeIn(box), FadeIn(axes), FadeIn(axis_line), base_s=1.1)
        self.play_timed(FadeIn(cylinder), FadeIn(label_vm), base_s=1.2)
        self.play_timed(FadeIn(hexagon), FadeIn(label_tr), FadeIn(caption), base_s=1.2)
        self.begin_ambient_camera_rotation(rate=0.08)
        self.wait_timed(base_s=2.2)
        self.stop_ambient_camera_rotation()
        self.pad_to_cue()

    def _tresca_prism(self, radius, height, axis):
        from manim import Polygon, VGroup
        import numpy as np

        axis = np.asarray(axis, dtype=float)
        axis = axis / np.linalg.norm(axis)
        helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(axis, helper)
        e1 = e1 / np.linalg.norm(e1)
        e2 = np.cross(axis, e1)
        e2 = e2 / np.linalg.norm(e2)
        half = 0.5 * float(height)
        bottom = []
        top = []
        for i in range(6):
            ang = np.pi / 6.0 + i * np.pi / 3.0
            radial = float(radius) * (np.cos(ang) * e1 + np.sin(ang) * e2)
            bottom.append(radial - half * axis)
            top.append(radial + half * axis)
        faces = VGroup()
        for i in range(6):
            j = (i + 1) % 6
            face = Polygon(bottom[i], bottom[j], top[j], top[i])
            face.set_fill(self.accent_alt(), opacity=0.22)
            face.set_stroke(self.accent_alt(), width=2.0)
            faces.add(face)
        cap_b = Polygon(*bottom)
        cap_t = Polygon(*top)
        for cap in (cap_b, cap_t):
            cap.set_fill(self.accent_alt(), opacity=0.18)
            cap.set_stroke(self.accent_alt(), width=2.0)
            faces.add(cap)
        return faces
