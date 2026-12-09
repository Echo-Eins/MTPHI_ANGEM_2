"""Окно Pygame и управление вращением."""

import pygame

from methods import MODES
from raster import Canvas
from scene import (CAMERA, HEIGHT, MAIN_CUBE, SECOND_CUBE, WIDTH,
                   BACKGROUND, ROTATION_STEP, MANUAL_STEP, FPS)

MODE_KEYS = [pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4, pygame.K_5,
             pygame.K_6, pygame.K_7, pygame.K_8, pygame.K_9]


def show(screen, canvas):
    # В Canvas первый индекс — строка (y), а Pygame ждёт x.
    pygame.surfarray.blit_array(screen, canvas.pixels.swapaxes(0, 1))


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    clock = pygame.time.Clock()
    canvas = Canvas(WIDTH, HEIGHT)

    mode = 0
    cubes = [MAIN_CUBE]
    angle = 0.0
    paused = False

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in MODE_KEYS[:len(MODES)]:
                    mode = MODE_KEYS.index(event.key)
                elif event.key == pygame.K_c:
                    cubes = [MAIN_CUBE] if len(cubes) == 2 else [MAIN_CUBE, SECOND_CUBE]
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_RIGHT:
                    angle += MANUAL_STEP
                elif event.key == pygame.K_LEFT:
                    angle -= MANUAL_STEP
                elif event.key == pygame.K_ESCAPE:
                    running = False

        name, draw = MODES[mode]
        canvas.clear(BACKGROUND)
        draw(canvas, cubes, angle, CAMERA)
        show(screen, canvas)
        pygame.display.flip()

        pygame.display.set_caption(
            f"{mode + 1}. {name} | {clock.get_fps():.0f} кадр/с | "
            f"1–{len(MODES)} — способ, C — второй куб, пробел — пауза, ←/→ — повернуть"
        )

        if not paused:
            angle += ROTATION_STEP
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
