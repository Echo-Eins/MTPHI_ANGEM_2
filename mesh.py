"""Геометрия объектов. Индексы треугольников ссылаются на общие вершины"""

from dataclasses import dataclass
import math
import numpy as np
from transforms import normalize

TORUS_R, TORUS_r = 2.0, 0.7
TORUS_U, TORUS_V = 64, 32
COARSE_U, COARSE_V = 16, 8
TORUS_COLOR = (70, 180, 230)


@dataclass
class Vertex:
    position: np.ndarray
    normal: np.ndarray


@dataclass
class Triangle:
    indices: tuple
    color: tuple


@dataclass
class Mesh:
    vertices: list
    triangles: list
    edges: list


def make_cube(positions, faces, edges, colors):
    triangles = []
    normals = np.zeros((len(positions), 3))
    for face, color in zip(faces, colors):
        a, b, c = (positions[i][:3] for i in face[:3])
        normal = normalize(np.cross(b - a, c - a))
        # Каждая грань вносит нормаль один раз, независимо от диагонали.
        for i in face:
            normals[i] += normal
        triangles.extend([Triangle((face[0], face[1], face[2]), color),
                          Triangle((face[0], face[2], face[3]), color)])
    vertices = [Vertex(p, normalize(n)) for p, n in zip(positions, normals)]
    return Mesh(vertices, triangles, edges)


def make_torus(u_count=TORUS_U, v_count=TORUS_V):
    if u_count < 3 or v_count < 3:
        raise ValueError('Нужно хотя бы три разбиения по каждой оси')
    vertices, triangles, edges = [], [], []
    for i in range(u_count):
        u = 2 * math.pi * i / u_count
        for j in range(v_count):
            v = 2 * math.pi * j / v_count
            cu, su = math.cos(u), math.sin(u)
            cv, sv = math.cos(v), math.sin(v)
            radius = TORUS_R + TORUS_r * cv
            position = np.array([radius * cu, radius * su, TORUS_r * sv, 1])
            normal = np.array([cu * cv, su * cv, sv])
            vertices.append(Vertex(position, normal))
    for i in range(u_count):
        for j in range(v_count):
            # Остаток от деления замыкает сетку без дублирования шва.
            a = i * v_count + j
            b = ((i + 1) % u_count) * v_count + j
            c = ((i + 1) % u_count) * v_count + (j + 1) % v_count
            d = i * v_count + (j + 1) % v_count
            triangles.extend([Triangle((a, b, c), TORUS_COLOR),
                              Triangle((a, c, d), TORUS_COLOR)])
            edges.extend([(a, b), (a, d)])
    return Mesh(vertices, triangles, edges)
