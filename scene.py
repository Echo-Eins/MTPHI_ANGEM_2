"""Сцена, камера и преобразование вершин из меша в экранные координаты"""

from dataclasses import dataclass
import math
import numpy as np
from mesh import make_cube, make_torus
from transforms import look_at, perspective, rot_x, rot_y, scale, translate, normalize

WIDTH, HEIGHT = 800, 600
CAMERA_POSITION = (0, 0, 5)
FOV = 60
NEAR, FAR = 0.1, 100.0
TILT = math.radians(20)
ROTATION_STEP = 0.02
MANUAL_STEP = 0.05
FPS = 60
BACKGROUND = (0, 0, 0)
LIGHT = normalize(np.array([-1.0, 1.0, 2.0]))
AMBIENT = 0.3
CUBE_COLORS = [(230, 60, 60), (240, 150, 40), (240, 220, 60),
               (70, 200, 90), (60, 120, 240), (170, 90, 220)]

VERTICES = np.array([
    [-1, -1, -1, 1], [1, -1, -1, 1], [1, 1, -1, 1], [-1, 1, -1, 1],
    [-1, -1,  1, 1], [1, -1,  1, 1], [1, 1,  1, 1], [-1, 1,  1, 1],
], dtype=float)

EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]

# Обход вершин даёт нормаль наружу. Порядок граней нужен hit_cube:
# сначала пара по X, затем по Y и Z, в каждой паре минус перед плюсом.
FACES = [
    (0, 4, 7, 3), (5, 1, 2, 6),
    (0, 1, 5, 4), (7, 6, 2, 3),
    (1, 0, 3, 2), (4, 5, 6, 7),
]


class Object3D:
    def __init__(self, mesh, center=(0, 0, 0), size=1, speed=1, tilt=TILT):
        self.mesh = mesh
        self.center = center
        self.size = size
        self.speed = speed
        self.tilt = tilt

    def rotation(self, angle):
        # Сначала постоянный наклон, затем вращение вокруг мировой Oy.
        return rot_y(angle * self.speed) @ rot_x(self.tilt)

    def model_matrix(self, angle):
        scaling = scale(self.size, self.size, self.size)
        return translate(*self.center) @ self.rotation(angle) @ scaling

    def inverse_model_matrix(self, angle):
        inv_size = 1 / self.size
        undo_scale = scale(inv_size, inv_size, inv_size)
        undo_shift = translate(*(-np.array(self.center)))
        return undo_scale @ self.rotation(angle).T @ undo_shift


class Cube(Object3D):
    def __init__(self, center, size, colors, speed=1, tilt=TILT):
        super().__init__(make_cube(VERTICES, FACES, EDGES, colors), center, size, speed, tilt)
        self.colors = colors


class Camera:
    def __init__(self, position, forward, up, fov_deg, width, height):
        self.position = np.array(position, dtype=float)
        self.width, self.height = width, height
        self.fov_deg = fov_deg
        self.view_matrix = look_at(position, forward, up)
        self.projection_matrix = perspective(fov_deg, width / height, NEAR, FAR)
        self._rays = None

    def to_screen(self, point):
        clip = self.projection_matrix @ self.view_matrix @ point
        if clip[3] <= 0 or clip[2] < -clip[3]:
            return None
        return self.project_clip(clip)

    def project_clip(self, clip):
        x, y, z, w = clip[:4]
        if w <= 0:
            raise ValueError('Нельзя проецировать точку за камерой')
        x, y, z = x / w, y / w, z / w
        return np.array([(x + 1) * self.width / 2,
                         (1 - y) * self.height / 2, z])

    def pixel_rays(self):
        if self._rays is None:
            xs, ys = np.meshgrid(np.arange(self.width) + 0.5,
                                 np.arange(self.height) + 0.5)
            tangent = math.tan(math.radians(self.fov_deg) / 2)
            x = (2 * xs / self.width - 1) * tangent * self.width / self.height
            y = (1 - 2 * ys / self.height) * tangent
            directions = np.stack([x, y, -np.ones_like(x)], axis=-1)
            # Здесь направления записаны строками, поэтому справа стоит поворот камеры.
            directions = directions @ self.view_matrix.rows[:3, :3]

            def points_at(distance):
                points = self.position + distance * directions
                return np.concatenate([points, np.ones_like(x)[..., None]], axis=-1)

            self._rays = points_at(NEAR), points_at(FAR)
        return self._rays


def shade(color, normal):
    cosine = max(0.0, float(np.dot(normal, LIGHT)))
    return np.array(color, dtype=float) * (AMBIENT + (1 - AMBIENT) * cosine)


# В clip-координатах видимый объём задаётся шестью неравенствами w ± x/y/z >= 0.
CLIP_PLANES = [(axis, sign) for axis in range(3) for sign in (1, -1)]


def plane_distance(point, plane):
    axis, sign = plane
    return point[3] + sign * point[axis]


def clip_polygon(points):
    """Обрезает многоугольник по границам видимой области до деления на w."""
    points = list(points)
    for plane in CLIP_PLANES:
        if not points:
            break
        result = []
        previous = points[-1]
        prev_distance = plane_distance(previous, plane)
        for current in points:
            distance = plane_distance(current, plane)
            if (distance >= 0) != (prev_distance >= 0):
                t = prev_distance / (prev_distance - distance)
                result.append(previous + t * (current - previous))
            if distance >= 0:
                result.append(current)
            previous, prev_distance = current, distance
        points = result
    return points


def clip_line(a, b):
    for plane in CLIP_PLANES:
        da, db = plane_distance(a, plane), plane_distance(b, plane)
        if da < 0 and db < 0:
            return None
        if (da < 0) != (db < 0):
            point = a + da / (da - db) * (b - a)
            if da < 0:
                a = point
            else:
                b = point
    return a, b


def transform_mesh(obj, angle, camera):
    model_matrix = obj.model_matrix(angle)
    mvp = camera.projection_matrix @ camera.view_matrix @ model_matrix
    world = [model_matrix @ vertex.position for vertex in obj.mesh.vertices]
    clip = [mvp @ vertex.position for vertex in obj.mesh.vertices]
    # Здесь масштаб равномерный, поэтому для нормали достаточно поворота.
    rotation = obj.rotation(angle).rows[:3, :3]
    normals = [normalize(rotation @ vertex.normal) for vertex in obj.mesh.vertices]
    return world, clip, normals


@dataclass
class Face:
    world: np.ndarray
    screen: np.ndarray
    normal: np.ndarray
    color: np.ndarray
    depth: float
    inverse_w: np.ndarray


def build_faces(objects, angle, camera, lighting='flat', cull=False):
    faces = []
    for obj in objects:
        world, clip, normals = transform_mesh(obj, angle, camera)
        for triangle in obj.mesh.triangles:
            indices = triangle.indices
            a, b, c = (world[i][:3] for i in indices)
            normal = normalize(np.cross(b - a, c - a))
            if cull and np.dot(normal, camera.position - a) <= 0:
                continue
            if lighting == 'gouraud':
                colors = [shade(triangle.color, normals[i]) for i in indices]
            else:
                color = shade(triangle.color, normal) if lighting == 'flat' else triangle.color
                colors = [color] * 3
            # При отсечении цвет новой вершины вычисляется вместе с её координатами.
            points = clip_polygon([np.concatenate((clip[i], color))
                                   for i, color in zip(indices, colors)])
            if len(points) < 3:
                continue
            faces.append(Face(np.array([a, b, c]),
                              np.array([camera.project_clip(p) for p in points]),
                              normal, np.array([p[4:] for p in points]),
                              sum(clip[i][3] for i in indices) / 3,
                              np.array([1 / p[3] for p in points])))
    return faces


def make_camera(width=WIDTH, height=HEIGHT, position=CAMERA_POSITION):
    return Camera(position, -np.array(position, dtype=float), (0, 1, 0), FOV, width, height)


CAMERA = make_camera()
MAIN_CUBE = Cube((0, 0, 0), 1, CUBE_COLORS)
SECOND_CUBE = Cube((1.3, 0.9, 0.3), 0.55, [(235, 235, 235)] * 6, speed=1.1)
TORUS_TILT = math.radians(35)
TORUS = Object3D(make_torus(), size=0.8, tilt=TORUS_TILT)
