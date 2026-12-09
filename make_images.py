"""Экспорт кадров и GIF. Не требует открывать окно Pygame"""

import argparse
import math
from pathlib import Path
from time import perf_counter
from PIL import Image
from methods import (draw_wireframe, draw_solid, draw_gouraud, draw_zbuffer,
                     draw_backface_culling, draw_painter, draw_rays, draw_depth)
from mesh import make_torus, COARSE_U, COARSE_V
from raster import Canvas
from scene import (MAIN_CUBE, SECOND_CUBE, TORUS, Object3D, make_camera,
                   BACKGROUND, TORUS_TILT)

FRAME_COUNT = 60
EXPORT_WIDTH, EXPORT_HEIGHT = 480, 360
GIF_FPS = 20
FOLDER = Path(__file__).parent / 'output'
COMPARE_ANGLE = 0.6

LEVELS = {
    1: (draw_wireframe, [MAIN_CUBE]),
    2: (draw_solid, [MAIN_CUBE]),
    3: (draw_gouraud, [MAIN_CUBE]),
    4: (draw_gouraud, [TORUS]),
}


def render(draw, objects, angle, camera):
    canvas = Canvas(camera.width, camera.height)
    canvas.clear(BACKGROUND)
    draw(canvas, objects, angle, camera)
    return Image.fromarray(canvas.pixels)


def export_level(level, frame_count, camera):
    draw, objects = LEVELS[level]
    folder = FOLDER / f'level_{level}'
    frames_folder = folder / 'frames'
    frames_folder.mkdir(parents=True, exist_ok=True)
    for old in frames_folder.glob('frame_*.png'):
        old.unlink()
    frames = []
    start = perf_counter()
    angle_step = 2 * math.pi / frame_count
    for frame_number in range(frame_count):
        image = render(draw, objects, frame_number * angle_step, camera)
        image.save(frames_folder / f'frame_{frame_number:04d}.png')
        frames.append(image)
    frames[0].save(folder / 'animation.gif', save_all=True, append_images=frames[1:],
                   duration=round(1000 / GIF_FPS), loop=0, disposal=2)
    elapsed = perf_counter() - start
    triangles = sum(len(obj.mesh.triangles) for obj in objects)
    print(f'Уровень {level}: {frame_count} кадров, {triangles} треугольников, '
          f'{elapsed / frame_count:.3f} с/кадр (с сохранением)', flush=True)


def comparisons(camera):
    folder = FOLDER / 'comparison'
    folder.mkdir(parents=True, exist_ok=True)
    coarse = Object3D(make_torus(COARSE_U, COARSE_V), size=TORUS.size, tilt=TORUS_TILT)
    for name, draw, objects in [
        ('cube_wireframe', draw_wireframe, [MAIN_CUBE]),
        ('cube_solid', draw_solid, [MAIN_CUBE]),
        ('cube_flat', draw_zbuffer, [MAIN_CUBE]),
        ('cube_gouraud', draw_gouraud, [MAIN_CUBE]),
        ('torus_coarse', draw_gouraud, [coarse]),
        ('torus_fine', draw_gouraud, [TORUS]),
        ('two_culling', draw_backface_culling, [MAIN_CUBE, SECOND_CUBE]),
        ('two_painter', draw_painter, [MAIN_CUBE, SECOND_CUBE]),
        ('two_zbuffer', draw_zbuffer, [MAIN_CUBE, SECOND_CUBE]),
        ('two_rays', draw_rays, [MAIN_CUBE, SECOND_CUBE]),
        ('two_depth', draw_depth, [MAIN_CUBE, SECOND_CUBE]),
    ]:
        render(draw, objects, COMPARE_ANGLE, camera).save(folder / f'{name}.png')


def main():
    parser = argparse.ArgumentParser(description='Сохранение кадров лабораторной №2')
    parser.add_argument('--level', type=int, choices=range(1, 5), help='Без параметра — все уровни')
    parser.add_argument('--frames', type=int, default=FRAME_COUNT)
    args = parser.parse_args()
    if args.frames < 2:
        parser.error('Нужно не менее двух кадров')
    camera = make_camera(EXPORT_WIDTH, EXPORT_HEIGHT)
    for level in ([args.level] if args.level else LEVELS):
        export_level(level, args.frames, camera)
    comparisons(camera)


if __name__ == '__main__':
    main()
