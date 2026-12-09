"""Матрицы 4×4. Векторы считаем столбцами, поэтому порядок — P · V · M"""

import math
import numpy as np


class Matrix4:
    def __init__(self, rows):
        self.rows = np.array(rows, dtype=float)

    @staticmethod
    def identity():
        return Matrix4([[1, 0, 0, 0], [0, 1, 0, 0],
                        [0, 0, 1, 0], [0, 0, 0, 1]])

    def multiply(self, other):
        result = [[0.0] * 4 for _ in range(4)]
        for row in range(4):
            for col in range(4):
                result[row][col] = sum(self.rows[row, k] * other.rows[k, col]
                                       for k in range(4))
        return Matrix4(result)

    def transform(self, vector):
        return np.array([sum(self.rows[row, k] * vector[k] for k in range(4))
                         for row in range(4)])

    def __matmul__(self, other):
        if isinstance(other, Matrix4):
            return self.multiply(other)
        return self.transform(other)

    @property
    def T(self):
        return Matrix4(self.rows.T)


def normalize(vector):
    length = math.sqrt(float(np.dot(vector, vector)))
    return vector / length if length else vector.copy()


def translate(tx, ty, tz):
    matrix = Matrix4.identity()
    matrix.rows[:3, 3] = (tx, ty, tz)
    return matrix


def scale(sx, sy, sz):
    return Matrix4([[sx, 0, 0, 0], [0, sy, 0, 0],
                    [0, 0, sz, 0], [0, 0, 0, 1]])


def rot_x(angle):
    c, s = math.cos(angle), math.sin(angle)
    return Matrix4([[1, 0, 0, 0], [0, c, -s, 0],
                    [0, s, c, 0], [0, 0, 0, 1]])


def rot_y(angle):
    c, s = math.cos(angle), math.sin(angle)
    return Matrix4([[c, 0, s, 0], [0, 1, 0, 0],
                    [-s, 0, c, 0], [0, 0, 0, 1]])


def rot_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return Matrix4([[c, -s, 0, 0], [s, c, 0, 0],
                    [0, 0, 1, 0], [0, 0, 0, 1]])


def look_at(position, forward, up):
    forward = normalize(np.array(forward, dtype=float))
    right = normalize(np.cross(forward, up))
    camera_up = np.cross(right, forward)
    rotation = Matrix4.identity()
    rotation.rows[:3, :3] = [right, camera_up, -forward]
    return rotation @ translate(*(-np.array(position)))


def perspective(fov_deg, aspect, near, far):
    tangent = math.tan(math.radians(fov_deg) / 2)
    return Matrix4([[1 / (aspect * tangent), 0, 0, 0],
                    [0, 1 / tangent, 0, 0],
                    [0, 0, -(far + near) / (far - near),
                     -2 * far * near / (far - near)],
                    [0, 0, -1, 0]])
