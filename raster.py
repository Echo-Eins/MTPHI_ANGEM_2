"""Рисование отрезков и треугольников по пикселям."""

import math

import numpy as np


class Canvas:
    """Цвет и глубина каждого пикселя кадра."""

    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.pixels = np.zeros((height, width, 3), dtype=np.uint8)
        self.depth = np.full((height, width), np.inf)

    def clear(self, color):
        self.pixels[:] = color
        self.depth[:] = np.inf

    def put_pixel(self, x, y, color):
        if 0 <= x < self.width and 0 <= y < self.height:
            self.pixels[y, x] = color


def draw_line(canvas, x0, y0, x1, y1, color):
    """Рисует отрезок по алгоритму Брезенхэма."""
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy

    while True:
        canvas.put_pixel(x0, y0, color)
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy


def edge(ax, ay, bx, by, px, py):
    """Удвоенная площадь треугольника ABP. Знак указывает сторону от A→B."""
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)


def fill_triangle(canvas, p0, p1, p2, color, depth_test=False, inverse_w=None):
    """Закрашивает треугольник по экранным координатам и глубине его вершин."""
    (x0, y0, z0), (x1, y1, z1), (x2, y2, z2) = p0, p1, p2

    area = edge(x0, y0, x1, y1, x2, y2)
    if area == 0:
        return

    left = max(math.floor(min(x0, x1, x2)), 0)
    right = min(math.ceil(max(x0, x1, x2)), canvas.width - 1)
    top = max(math.floor(min(y0, y1, y2)), 0)
    bottom = min(math.ceil(max(y0, y1, y2)), canvas.height - 1)
    if left > right or top > bottom:
        return

    xs, ys = np.meshgrid(np.arange(left, right + 1) + 0.5,
                         np.arange(top, bottom + 1) + 0.5)

    w0 = edge(x1, y1, x2, y2, xs, ys) / area
    w1 = edge(x2, y2, x0, y0, xs, ys) / area
    w2 = edge(x0, y0, x1, y1, xs, ys) / area
    inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)

    pixels = canvas.pixels[top:bottom + 1, left:right + 1]

    if depth_test:
        z = w0 * z0 + w1 * z1 + w2 * z2
        depth = canvas.depth[top:bottom + 1, left:right + 1]
        inside &= z < depth
        depth[inside] = z[inside]

    if inverse_w is None:
        pixels[inside] = np.rint(color).clip(0, 255).astype(np.uint8)
    else:
        # После проекции дальние вершины влияют на цвет слабее. Поправка равна 1/w.
        weights = np.stack([w0[inside], w1[inside], w2[inside]], axis=-1)
        weights *= inverse_w
        weights /= weights.sum(axis=-1, keepdims=True)
        rgb = weights @ np.asarray(color)
        pixels[inside] = np.rint(rgb).clip(0, 255).astype(np.uint8)


def fill_polygon(canvas, points, color, depth_test=False, inverse_w=None):
    """Разбивает выпуклый многоугольник на треугольники с общей первой вершиной."""
    for i in range(1, len(points) - 1):
        if inverse_w is None:
            fill_triangle(canvas, points[0], points[i], points[i + 1], color, depth_test)
        else:
            indices = [0, i, i + 1]
            fill_triangle(canvas, points[0], points[i], points[i + 1],
                          color[indices], depth_test, inverse_w[indices])
