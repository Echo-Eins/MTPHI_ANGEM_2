"""Небольшие проверки геометрии и рендера без открытия окна"""

import math
import unittest
import numpy as np
from mesh import make_torus
from methods import draw_wireframe, draw_solid, draw_gouraud, draw_zbuffer, draw_rays
from raster import Canvas
from scene import MAIN_CUBE, SECOND_CUBE, TORUS, make_camera, build_faces, clip_line
from transforms import Matrix4, rot_y, translate


class RenderTests(unittest.TestCase):
    def setUp(self):
        self.camera = make_camera(240, 180)

    def render(self, draw, objects, angle, camera=None):
        camera = camera or self.camera
        canvas = Canvas(camera.width, camera.height)
        draw(canvas, objects, angle, camera)
        self.assertFalse(np.isnan(canvas.depth).any())
        return canvas

    def test_matrix_order(self):
        point = np.array([1, 0, 0, 1])
        matrix = translate(2, 0, 0) @ rot_y(math.pi / 2)
        np.testing.assert_allclose(matrix @ point, [2, 0, -1, 1], atol=1e-12)
        np.testing.assert_allclose((Matrix4.identity() @ matrix).rows, matrix.rows)

    def test_mesh(self):
        self.assertEqual(len(MAIN_CUBE.mesh.vertices), 8)
        self.assertEqual(len(MAIN_CUBE.mesh.triangles), 12)
        self.assertEqual(len(MAIN_CUBE.mesh.edges), 12)
        for u, v in [(16, 8), (64, 32)]:
            mesh = make_torus(u, v)
            self.assertEqual(len(mesh.vertices), u * v)
            self.assertEqual(len(mesh.triangles), 2 * u * v)
            for triangle in mesh.triangles:
                a, b, c = [mesh.vertices[i] for i in triangle.indices]
                cross = np.cross(b.position[:3] - a.position[:3], c.position[:3] - a.position[:3])
                self.assertGreater(np.dot(cross, a.normal), 0)
            np.testing.assert_allclose([np.linalg.norm(vertex.normal) for vertex in mesh.vertices], 1)

    def test_clipping(self):
        camera = make_camera(240, 180, (0, 0, 2))
        self.assertIsNone(camera.to_screen(np.array([0, 0, 3, 1])))
        self.assertIsNone(camera.to_screen(np.array([0, 0, 2, 1])))
        self.assertIsNone(clip_line(np.array([0, 0, 1, -1]), np.array([0, 0, 2, -2])))
        for angle in np.linspace(0, 2 * math.pi, 16, endpoint=False):
            self.render(draw_wireframe, [MAIN_CUBE], angle, camera)
            self.render(draw_solid, [MAIN_CUBE], angle, camera)
            for face in build_faces([MAIN_CUBE], angle, camera):
                self.assertTrue(np.isfinite(face.screen).all())
                self.assertTrue((face.inverse_w > 0).all())
        # Камера внутри куба: часть рёбер действительно пересекает плоскость камеры.
        inside = make_camera(240, 180, (0, 0, 0.8))
        self.render(draw_wireframe, [MAIN_CUBE], 0.6, inside)
        self.render(draw_zbuffer, [MAIN_CUBE], 0.6, inside)

    def test_levels(self):
        for draw, obj in [(draw_wireframe, MAIN_CUBE), (draw_solid, MAIN_CUBE),
                          (draw_gouraud, MAIN_CUBE), (draw_gouraud, TORUS)]:
            canvas = self.render(draw, [obj], 0.6)
            self.assertTrue(canvas.pixels.any())
        flat = self.render(draw_zbuffer, [MAIN_CUBE], 0.6)
        smooth = self.render(draw_gouraud, [MAIN_CUBE], 0.6)
        self.assertFalse(np.array_equal(flat.pixels, smooth.pixels))

    def test_depth_against_rays(self):
        for objects in [[MAIN_CUBE], [MAIN_CUBE, SECOND_CUBE]]:
            for angle in np.linspace(0, 2 * math.pi, 12, endpoint=False):
                z = self.render(draw_zbuffer, objects, angle)
                rays = self.render(draw_rays, objects, angle)
                np.testing.assert_array_equal(z.pixels, rays.pixels)


if __name__ == '__main__':
    unittest.main()
