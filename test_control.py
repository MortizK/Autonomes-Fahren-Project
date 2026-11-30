import argparse

import cv2
import gymnasium as gym
import numpy as np

from env_wrapper import CarRacingEnvWrapper
from input_controller import InputController
from lane_detection import LaneDetection
from lateral_control import LateralControl
from longitudinal_control import LongitudinalControl
from path_planning import PathPlanning


def _draw_debug_view(
    image: np.ndarray,
    trajectory: list,
    source: str,
    speed: float,
    target_speed: float,
    steering: float,
    throttle: float,
    brake: float,
) -> np.ndarray:
    frame = cv2.cvtColor(np.asarray(image, dtype=np.uint8).copy(), cv2.COLOR_RGB2BGR)
    points = np.asarray(trajectory, dtype=float).reshape(-1, 2)
    points = points[np.isfinite(points).all(axis=1)]

    if len(points) > 1:
        points = np.rint(points).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(frame, [points], False, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(frame, tuple(points[0, 0]), 1, (0, 0, 255), -1)

    height, width = frame.shape[:2]
    frame = cv2.resize(
        frame,
        (width * 6, height * 6),
        interpolation=cv2.INTER_NEAREST,
    )
    status = (
        f"{source}  speed {speed:.1f}/{target_speed:.1f}  "
        f"steer {steering:+.2f}  gas {throttle:.2f}  brake {brake:.2f}"
    )
    cv2.putText(
        frame,
        status,
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return frame


def run(env, input_controller: InputController, source: str, seed: int | None) -> None:
    lane_detection = LaneDetection()
    path_planning = PathPlanning()
    lateral_control = LateralControl()
    longitudinal_control = LongitudinalControl()

    while not input_controller.quit:
        if seed is None:
            seed = int(np.random.randint(0, int(1e6)))
        print(f"seed: {seed:06d}  source: {source}")
        state_image, info = env.reset(seed=seed)
        total_reward = 0.0
        lateral_control.reset()
        longitudinal_control.reset()

        while not input_controller.quit:
            if source == "info":
                trajectory = info["trajectory"]
                debug_image = state_image
            else:
                left, right = lane_detection.detect(state_image)
                trajectory, _ = path_planning.plan(left, right)
                debug_image = lane_detection.debug_image

            steering = lateral_control.control(trajectory, info["speed"])
            target_speed = longitudinal_control.predict_target_speed(trajectory)
            throttle, brake = longitudinal_control.control(
                info["speed"], target_speed, steering
            )

            debug_view = _draw_debug_view(
                debug_image,
                trajectory,
                source,
                info["speed"],
                target_speed,
                steering,
                throttle,
                brake,
            )
            cv2.imshow("Control Test - centerline", debug_view)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                input_controller.quit = True
            elif key == ord(" "):
                input_controller.skip = True

            input_controller.update()
            if input_controller.quit or input_controller.skip:
                input_controller.skip = False
                break

            state_image, reward, done, truncated, info = env.step(
                [steering, throttle, brake]
            )
            total_reward += reward
            if done or truncated:
                break

        print(f"reward: {total_reward:.2f}")
        seed = None if seed is None else seed + 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Drive with both controllers and display the selected centerline."
    )
    parser.add_argument(
        "--source",
        choices=("info", "pipeline"),
        default="info",
        help="'info' uses the ground-truth trajectory; 'pipeline' uses lane detection and path planning.",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--no_display",
        action="store_true",
        help="disable the Gymnasium window; the OpenCV debug view remains visible.",
    )
    parser.add_argument("--domain_randomize", action="store_true")
    args = parser.parse_args()

    render_mode = "rgb_array" if args.no_display else "human"
    env = CarRacingEnvWrapper(
        gym.make(
            "CarRacing-v3",
            render_mode=render_mode,
            domain_randomize=args.domain_randomize,
        )
    )
    input_controller = InputController()

    try:
        run(env, input_controller, args.source, args.seed)
    finally:
        env.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
