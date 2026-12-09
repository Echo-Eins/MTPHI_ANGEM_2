"""Режимы рендера"""

import numpy as np
from raster import draw_line, fill_polygon
from scene import build_faces, transform_mesh, clip_line, shade, FACES, VERTICES, TORUS
from transforms import normalize

WIRE_COLOR = (0, 255, 0)


def draw_wireframe(canvas, objects, angle, camera):
    for obj in objects:
        _, clip, _ = transform_mesh(obj, angle, camera)
        for a, b in obj.mesh.edges:
            segment = clip_line(clip[a], clip[b])
            if segment is None:
                continue
            p, q = (camera.project_clip(point) for point in segment)
            x0, x1 = (min(canvas.width - 1, max(0, round(v))) for v in (p[0], q[0]))
            y0, y1 = (min(canvas.height - 1, max(0, round(v))) for v in (p[1], q[1]))
            draw_line(canvas, x0, y0, x1, y1, WIRE_COLOR)


def draw_faces(canvas, faces, depth_test=False, smooth=False):
    for face in faces:
        if smooth:
            fill_polygon(canvas, face.screen, face.color, depth_test, face.inverse_w)
        else:
            fill_polygon(canvas, face.screen, face.color[0], depth_test)


def draw_solid(canvas, objects, angle, camera):
    faces = build_faces(objects, angle, camera, lighting='none', cull=True)
    draw_faces(canvas, faces, depth_test=True)


def draw_gouraud(canvas, objects, angle, camera):
    faces = build_faces(objects, angle, camera, lighting='gouraud', cull=True)
    draw_faces(canvas, faces, depth_test=True, smooth=True)


def draw_torus(canvas, objects, angle, camera):
    draw_gouraud(canvas, [TORUS], angle, camera)


def draw_backface_culling(canvas, objects, angle, camera):
    draw_faces(canvas, build_faces(objects, angle, camera, cull=True))


def draw_painter(canvas, objects, angle, camera):
    faces = build_faces(objects, angle, camera)
    faces.sort(key=lambda face: face.depth, reverse=True)
    draw_faces(canvas, faces)


def draw_zbuffer(canvas, objects, angle, camera):
    draw_faces(canvas, build_faces(objects, angle, camera), depth_test=True)


def draw_depth(canvas, cubes, angle, camera):
    draw_zbuffer(canvas, cubes, angle, camera)
    drawn = np.isfinite(canvas.depth)
    canvas.pixels[:] = 0
    if drawn.any():
        z = canvas.depth[drawn]
        near, far = z.min(), z.max()
        brightness = 1 - (z - near) / max(far - near, 1e-12)
        gray = (60 + 195 * brightness).astype(np.uint8)
        canvas.pixels[drawn] = gray[:, None]


def hit_cube(start, direction):
    """Возвращает ближайшее пересечение луча с поверхностью куба и номер грани.

    Координаты куба лежат от −1 до 1 по каждой оси. При промахе t = inf.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        t_minus = (-1 - start) / direction
        t_plus = (1 - start) / direction

    parallel = direction == 0
    outside = np.any(parallel & (np.abs(start) > 1), axis=-1)
    t_minus = np.where(parallel, -np.inf, t_minus)
    t_plus = np.where(parallel, np.inf, t_plus)
    # Внутри куба должны одновременно выполняться ограничения по всем трём осям.
    t_in = np.minimum(t_minus, t_plus)
    t_out = np.maximum(t_minus, t_plus)
    t_enter = t_in.max(axis=-1)
    t_exit = t_out.min(axis=-1)
    hit = ~outside & (t_enter <= t_exit) & (t_exit >= 0)

    from_inside = t_enter < 0
    # Если луч начинается внутри куба, видна грань, через которую он выходит.
    axis = np.where(from_inside, t_out.argmin(axis=-1), t_in.argmax(axis=-1))
    axis_direction = np.take_along_axis(direction, axis[..., None], axis=-1)[..., 0]
    positive_side = np.where(from_inside, axis_direction > 0, axis_direction < 0)
    face = 2 * axis + positive_side
    t = np.where(from_inside, t_exit, t_enter)
    return np.where(hit, t, np.inf), face


def draw_rays(canvas, cubes, angle, camera):
    near_points, far_points = camera.pixel_rays()
    nearest = np.full((canvas.height, canvas.width), np.inf)
    for cube in cubes:
        to_local = cube.inverse_model_matrix(angle).rows.T
        start = (near_points @ to_local)[..., :3]
        end = (far_points @ to_local)[..., :3]
        t, face = hit_cube(start, end - start)
        rotation = cube.rotation(angle).rows[:3, :3]
        colors = []
        for corners, color in zip(FACES, cube.colors):
            a, b, c = (VERTICES[i][:3] for i in corners[:3])
            normal = normalize(np.cross(b - a, c - a))
            colors.append(shade(color, rotation @ normal))
        colors = np.rint(colors).astype(np.uint8)
        closer = (t < nearest) & (t <= 1)
        nearest[closer] = t[closer]
        canvas.pixels[closer] = colors[face[closer]]


MODES = [
    ("Каркас", draw_wireframe),
    ("Непрозрачный куб", draw_solid),
    ("Gouraud", draw_gouraud),
    ("Тор", draw_torus),
    ("Только culling", draw_backface_culling),
    ("Алгоритм художника", draw_painter),
    ("Z-buffer / flat shading", draw_zbuffer),
    ("Трассировка лучей", draw_rays),
    ("Содержимое z-buffer", draw_depth),
]
