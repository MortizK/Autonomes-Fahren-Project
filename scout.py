import argparse
from pathlib import Path

import cv2
import gymnasium as gym
import numpy as np
import pygame
import pygame.gfxdraw


MIN_ZOOM = 0.2
MAX_ZOOM = 8.0
ZOOM_STEP = 1.15
PAN_SPEED = 120.0
GRASS_DIM = 16.666666666666664
GRASS_TILES = range(-20, 20, 2)


def track_bounds(env) -> tuple[float, float, float, float]:
    points = [
        point
        for polygon, _ in env.unwrapped.road_poly
        for point in polygon
    ]
    return (
        min(point[0] for point in points),
        max(point[0] for point in points),
        min(point[1] for point in points),
        max(point[1] for point in points),
    )


def fit_scale(bounds: tuple[float, float, float, float], size: tuple[int, int]) -> float:
    min_x, max_x, min_y, max_y = bounds
    width, height = size
    return min(
        width * 0.9 / (max_x - min_x),
        height * 0.9 / (max_y - min_y),
    )


def world_to_screen(
    point: tuple[float, float],
    camera_x: float,
    camera_y: float,
    scale: float,
    size: tuple[int, int],
) -> tuple[int, int]:
    width, height = size
    return (
        round((point[0] - camera_x) * scale + width / 2),
        round(height / 2 - (point[1] - camera_y) * scale),
    )


def draw_polygon(
    surface: pygame.Surface,
    polygon,
    color: tuple[int, int, int],
    camera_x: float,
    camera_y: float,
    scale: float,
) -> None:
    size = surface.get_size()
    points = [
        world_to_screen(point, camera_x, camera_y, scale, size)
        for point in polygon
    ]
    if len(points) < 3:
        return

    xs, ys = zip(*points)
    if max(xs) < 0 or min(xs) >= size[0] or max(ys) < 0 or min(ys) >= size[1]:
        return

    pygame.gfxdraw.filled_polygon(surface, points, color)
    pygame.gfxdraw.aapolygon(surface, points, color)


def draw_car(
    surface: pygame.Surface,
    env,
    camera_x: float,
    camera_y: float,
    scale: float,
) -> None:
    for obj in env.unwrapped.car.drawlist:
        color = tuple(int(channel * 255) for channel in obj.color)
        for fixture in obj.fixtures:
            polygon = [
                fixture.body.transform * vertex for vertex in fixture.shape.vertices
            ]
            points = [
                world_to_screen(
                    (point[0], point[1]),
                    camera_x,
                    camera_y,
                    scale,
                    surface.get_size(),
                )
                for point in polygon
            ]
            if len(points) >= 3:
                pygame.gfxdraw.filled_polygon(surface, points, color)
                pygame.gfxdraw.aapolygon(surface, points, color)


def render_track(
    surface: pygame.Surface,
    env,
    camera_x: float,
    camera_y: float,
    scale: float,
) -> None:
    raw_env = env.unwrapped
    surface.fill(raw_env.bg_color)

    for x in GRASS_TILES:
        for y in GRASS_TILES:
            left = GRASS_DIM * x
            bottom = GRASS_DIM * y
            grass_patch = [
                (left + GRASS_DIM, bottom),
                (left, bottom),
                (left, bottom + GRASS_DIM),
                (left + GRASS_DIM, bottom + GRASS_DIM),
            ]
            draw_polygon(
                surface,
                grass_patch,
                tuple(raw_env.grass_color),
                camera_x,
                camera_y,
                scale,
            )

    for polygon, color in raw_env.road_poly:
        draw_polygon(
            surface,
            polygon,
            tuple(int(channel) for channel in color),
            camera_x,
            camera_y,
            scale,
        )

    draw_car(surface, env, camera_x, camera_y, scale)


def save_picture(
    env,
    seed: int,
    size: tuple[int, int],
    camera_x: float,
    camera_y: float,
    scale: float,
) -> Path:
    output_dir = Path(__file__).resolve().parent / "data" / "debug"
    output_dir.mkdir(parents=True, exist_ok=True)

    scene = pygame.Surface(size)
    render_track(scene, env, camera_x, camera_y, scale)
    rgb_image = pygame.surfarray.array3d(scene).swapaxes(0, 1).copy()
    image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)

    index = 1
    while True:
        output_path = output_dir / f"scout_seed_{seed}_{index:03d}.png"
        if not output_path.exists():
            break
        index += 1

    if not cv2.imwrite(str(output_path), image):
        raise OSError(f"Could not write image to {output_path}")

    print(f"Saved {image.shape[1]}x{image.shape[0]} image to {output_path}")
    return output_path


def run_scout(seed: int, domain_randomize: bool, fullscreen: bool = True) -> None:
    pygame.init()
    env = gym.make(
        "CarRacing-v3",
        render_mode="rgb_array",
        domain_randomize=domain_randomize,
    )

    try:
        env.reset(seed=seed)
        if fullscreen:
            screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        else:
            screen = pygame.display.set_mode((1280, 800))

        size = screen.get_size()
        bounds = track_bounds(env)
        base_scale = fit_scale(bounds, size)
        min_x, max_x, min_y, max_y = bounds
        camera_x = (min_x + max_x) / 2
        camera_y = (min_y + max_y) / 2
        zoom = 1.0
        font = pygame.font.Font(None, 28)
        clock = pygame.time.Clock()
        pygame.display.set_caption(
            f"CarRacing Scout | Seed {seed} | WASD: move camera | "
            "Wheel: zoom | P: save | R: reset | Esc: quit"
        )
        running = True

        while running:
            elapsed = min(clock.tick(60) / 1000, 0.1)
            scale = base_scale * zoom

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_p:
                        save_picture(
                            env, seed, size, camera_x, camera_y, scale
                        )
                    elif event.key == pygame.K_r:
                        camera_x = (min_x + max_x) / 2
                        camera_y = (min_y + max_y) / 2
                        zoom = 1.0
                    elif event.key == pygame.K_F11:
                        pygame.display.toggle_fullscreen()
                        size = screen.get_size()
                        base_scale = fit_scale(bounds, size)
                elif event.type == pygame.MOUSEWHEEL:
                    mouse_x, mouse_y = pygame.mouse.get_pos()
                    world_x = camera_x + (mouse_x - size[0] / 2) / scale
                    world_y = camera_y - (mouse_y - size[1] / 2) / scale
                    zoom = min(MAX_ZOOM, max(MIN_ZOOM, zoom * ZOOM_STEP**event.y))
                    scale = base_scale * zoom
                    camera_x = world_x - (mouse_x - size[0] / 2) / scale
                    camera_y = world_y + (mouse_y - size[1] / 2) / scale

            keys = pygame.key.get_pressed()
            horizontal = int(keys[pygame.K_d]) - int(keys[pygame.K_a])
            vertical = int(keys[pygame.K_w]) - int(keys[pygame.K_s])
            camera_x += horizontal * PAN_SPEED * elapsed / scale
            camera_y += vertical * PAN_SPEED * elapsed / scale
            camera_x = min(max(camera_x, min_x - 40), max_x + 40)
            camera_y = min(max(camera_y, min_y - 40), max_y + 40)

            render_track(screen, env, camera_x, camera_y, scale)
            status = font.render(
                f"Seed {seed} | Zoom {zoom:.2f}x | WASD move | Wheel zoom | "
                "P save | R reset | F11 fullscreen | Esc quit",
                True,
                (255, 255, 255),
                (0, 0, 0),
            )
            screen.blit(status, (12, 12))
            pygame.display.flip()
    finally:
        env.close()
        pygame.quit()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scout a CarRacing track using a fullscreen world-space camera."
    )
    parser.add_argument("--seed", type=int, default=197453)
    parser.add_argument("--domain_randomize", action="store_true")
    parser.add_argument("--windowed", action="store_true")
    args = parser.parse_args()
    run_scout(args.seed, args.domain_randomize, fullscreen=not args.windowed)


if __name__ == "__main__":
    main()
