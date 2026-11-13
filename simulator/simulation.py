import argparse
import logging
import math
import random
from collections.abc import Sequence
from typing import cast

import gymnasium as gym
import highway_env
import numpy as np
from config import LANE_WIDTH, LANES, TARGET_SPEEDS
from highway_env.envs.common.abstract import AbstractEnv
from highway_env.road.road import Road
from highway_env.vehicle.behavior import IDMVehicle
from highway_env.vehicle.kinematics import Vehicle
from highway_env.vehicle.objects import Obstacle
from matplotlib import pyplot as plt
from obstacle import AnimalObstacle, StopAndGoObstacle
from solver import POMCP, Action, idle_biased_policy, uniform_policy

logger = logging.getLogger(__name__)

# knobs for the simulation
NUM_EPISODES = 2
NUM_STEPS = 1000
POSN_X_NOISE = 1
POSN_Y_NOISE = 1
VEL_X_NOISE = 0.05
VEL_Y_NOISE = 0.05
NUM_OTHER_VEHICLES = 10
SENSOR_RANGE = 50  # each vehicle only detects objects within this distance (x)

MAX_STATIC_OBSTACLES = 3
MAX_DYNAMIC_OBSTACLES = 3

RESPAWN_EVERY_N_TIMESTEPS = 10
OFF_SCREEN_X_DISTANCE: int = 50
OFF_SCREEN_Y_DISTANCE: int = 10

MAX_TIMESTEPS_STUCK = 20

MAX_ANIMAL_X_VEL = 5
MAX_ANIMAL_Y_VEL = 5


# NOTE: I generated this function with Claude
# By default, the agents are placed far apart in the simulation when multiple agents are used
# this function moves them closer together, so it more closely resembles our desired "fleet"
def place_agents_together(
    base_env: AbstractEnv,
    spacing: float = 20.0,
    same_lane: bool = True,
    clear: float = 30.0,
) -> None:
    road = cast(Road, base_env.road)
    agents = base_env.controlled_vehicles
    x0 = float(agents[0].position[0])
    lane0 = int(agents[0].lane_index[2])

    for i, v in enumerate(agents):
        lane_id = lane0 if same_lane else (lane0 + i) % LANES
        index = ("0", "1", lane_id)
        lane = road.network.get_lane(index)
        v.position = np.array(lane.position(x0 - i * spacing, 0.0), dtype=float)
        v.heading = lane.heading_at(x0 - i * spacing)
        v.speed = float(agents[0].speed)
        v.lane_index = v.target_lane_index = index
        v.lane = lane

    lo, hi = x0 - (len(agents) - 1) * spacing - clear, x0 + clear
    keep = lambda o: o in agents or not (lo < o.position[0] < hi)
    road.vehicles[:] = [v for v in road.vehicles if keep(v)]
    road.objects[:] = [o for o in road.objects if keep(o)]


def make_env(controlled_vehicles: int = 1) -> gym.Env:
    env = gym.make(
        "highway-v0",
        config={
            "screen_width": 1800,
            "screen_height": 300,
            "scaling": 5,
            "centering_position": [
                0.15,
                0.5,
            ],
            "lanes_count": LANES,
            "vehicles_count": NUM_OTHER_VEHICLES,
            "controlled_vehicles": controlled_vehicles,
            "observation": {
                "type": "MultiAgentObservation",
                "observation_config": {
                    "type": "Kinematics",
                    "vehicles_count": NUM_OTHER_VEHICLES,
                    # names the features used in observation
                    # here, we observe whether or not grid is occupied, as well as
                    # motion features (velocity and angle)
                    "features": ["presence", "x", "y", "vx", "vy", "cos_h", "sin_h"],
                    "features_range": {
                        "x": [-100, 100],
                        "y": [-100, 100],
                        "vx": [-20, 20],
                        "vy": [-20, 20],
                    },
                    "normalize": False,
                    "include_obstacles": True,
                    "absolute": True,  # TODO: absolute or relative?
                },
            },
            # DiscreteMetaAction is middle layer between discrete and continuous
            "action": {
                "type": "MultiAgentAction",
                "action_config": {
                    "type": "DiscreteMetaAction",
                    "target_speeds": TARGET_SPEEDS,
                },
            },
        },
        render_mode="human",
    )
    return env


def add_noise(
    observations: Sequence[np.ndarray], rng: np.random.Generator
) -> list[np.ndarray]:
    noisy_observations = []
    for observation in observations:
        obs = observation.copy()

        # sensor range: objects farther than SENSOR_RANGE (along x) are not detected
        dx = np.abs(obs[1:, 1] - obs[0, 1])
        obs[1:, 0] = np.where(dx > SENSOR_RANGE, 0.0, obs[1:, 0])

        # row 0 is the agent itself, so it is skipped here
        # as we assume the agent knows exactly where itself is
        # presence (column 0) is 1 for real, detected objects and 0 for empty or undetected rows
        valid_obs = obs[1:, 0] > 0.5
        valid_idx = np.where(valid_obs)[0] + 1
        added_noise = np.array(
            [
                POSN_X_NOISE,
                POSN_Y_NOISE,
                VEL_X_NOISE,
                VEL_Y_NOISE,
            ]
        )
        obs[valid_idx, 1:5] += rng.normal(0.0, added_noise, size=(len(valid_idx), 4))
        noisy_observations.append(obs)
    return noisy_observations


def get_live_static_obstacles(road: Road) -> int:
    """Returns count of obstacles"""
    return sum(isinstance(o, Obstacle) for o in road.objects)


def get_live_dynamic_obstacles(road: Road) -> int:
    """Returns count of obstacles"""
    return sum(isinstance(v, AnimalObstacle) for v in road.vehicles)


def add_obstacles(env: AbstractEnv, rng: np.random.Generator) -> None:
    road = cast(Road, env.road)
    base_vehicle_x = float(env.controlled_vehicles[0].position[0])

    available_static = MAX_STATIC_OBSTACLES - get_live_static_obstacles(road)
    available_dynamic = MAX_DYNAMIC_OBSTACLES - get_live_dynamic_obstacles(road)

    if available_static > 0:
        # this randomly generates from 1 up to MAX_STATIC_OBSTACLES obstacles
        # these look like red rectangles in the simulation
        logger.debug(f"{available_static=}")
        logger.debug(f"get_live_static_obstacles={get_live_static_obstacles(road)}")
        for _ in range(int(rng.integers(1, available_static + 1))):
            lane = road.network.get_lane(("0", "1", int(rng.integers(LANES))))
            road.objects.append(
                Obstacle(road, lane.position(base_vehicle_x + rng.uniform(100, 300), 0))
            )
        logger.debug(f"get_live_static_obstacles={get_live_static_obstacles(road)}")

    if available_dynamic > 0:
        logger.debug(f"{available_dynamic=}")
        logger.debug(f"get_live_dynamic_obstacles={get_live_dynamic_obstacles(road)}")
        # this randomly generates from 1 up to MAX_DYNAMIC_OBSTACLES obstacles
        for _ in range(int(rng.integers(1, available_dynamic + 1))):
            animal_or_vehicle = int(rng.integers(1, 3))

            if animal_or_vehicle == 1:
                road.vehicles.append(
                    AnimalObstacle(
                        road,
                        [
                            base_vehicle_x + rng.uniform(100, 300),
                            rng.uniform(0.0, (LANES - 1) * LANE_WIDTH),
                        ],  # TODO: best way to generate starting posn?
                        float(rng.integers(-1 * MAX_ANIMAL_X_VEL, MAX_ANIMAL_X_VEL)),
                        float(rng.integers(-1 * MAX_ANIMAL_Y_VEL, MAX_ANIMAL_Y_VEL)),
                        rng,
                    )
                )
            else:
                lane = road.network.get_lane(
                    ("0", "1", LANES - 1)
                )  # must be in rightmost lane
                x_velocity = rng.integers(TARGET_SPEEDS[-1] * 0.7, TARGET_SPEEDS[-1])
                road.vehicles.append(
                    StopAndGoObstacle(
                        road,
                        lane.position(base_vehicle_x + rng.uniform(100, 300), 0),
                        float(x_velocity),
                        10,  # stop interval (timesteps between stops)
                        20,  # stop time (timesteps vehicle stops for)
                        float(x_velocity) * 0.1,
                    )
                )

        logger.debug(f"get_live_dynamic_obstacles={get_live_dynamic_obstacles(road)}")


def cleanup_obstacles(env: AbstractEnv) -> None:
    """Removes all offscreen objects, dictated by OFF_SCREEN_X_DISTANCE and OFF_SCREEN_Y_DISTANCE"""

    road = cast(Road, env.road)
    min_vehicle_x_position = min(v.position[0] for v in env.controlled_vehicles)

    for o in list(road.objects):
        if (o.position[0] < min_vehicle_x_position - OFF_SCREEN_X_DISTANCE) or abs(
            o.position[1]
        ) > OFF_SCREEN_Y_DISTANCE:
            road.objects.remove(o)

    for v in list(road.vehicles):
        if v in env.controlled_vehicles:
            continue

        if (v.position[0] < min_vehicle_x_position - OFF_SCREEN_X_DISTANCE) or abs(
            v.position[1]
        ) > OFF_SCREEN_Y_DISTANCE:
            road.vehicles.remove(v)


def describe_ahead(
    env: AbstractEnv, vehicle: Vehicle, max_distance: float = 100
) -> str:
    """Debug summary of everything within max_distance ahead of vehicle"""
    road = cast(Road, env.road)
    entries = []
    for o in road.objects + road.vehicles:
        if o in env.controlled_vehicles:
            continue
        dx = o.position[0] - vehicle.position[0]
        if 0 < dx < max_distance:
            lane = round(o.position[1] / LANE_WIDTH)
            entries.append((dx, f"{type(o).__name__} {dx:.0f}m {lane=}"))
    return "".join(f"\n{text}" for _, text in sorted(entries)) or " nothing"


def run_simulation(env: gym.Env, seed: int) -> None:
    observations, info = env.reset(seed=seed)
    base_env = cast(AbstractEnv, env.unwrapped)
    rng = np.random.default_rng(seed)

    place_agents_together(base_env)
    simulation_terminated = False
    timestep = 0

    # Track whether any vehicles are stuck, and if so, end the simulation
    # each list item is the last x position, and the number of steps since update
    last_x_posns: list[tuple[float, int]] = [
        (v.position[0], 0) for v in base_env.controlled_vehicles
    ]

    planner = POMCP(
        env=env,
        rollout_policy=idle_biased_policy,
        seed=seed,
        observation_noise=[POSN_X_NOISE, POSN_Y_NOISE, VEL_X_NOISE, VEL_Y_NOISE],
    )

    while not simulation_terminated:
        cleanup_obstacles(base_env)

        if timestep % RESPAWN_EVERY_N_TIMESTEPS == 0:
            add_obstacles(base_env, rng)

        observations = base_env.observation_type.observe()
        noisy_obs = add_noise(observations, rng)
        actions = tuple(
            planner.plan(noisy_obs[i]) for i in range(len(base_env.controlled_vehicles))
        )

        for i, v in enumerate(base_env.controlled_vehicles):
            logger.debug(
                f"t={timestep} car{i} x={v.position[0]:.0f} lane={v.lane_index[2]} "
                f"speed={v.speed:.1f} action={Action(actions[i]).name}"
            )
            logger.debug(f"ahead of car{i}: {describe_ahead(base_env, v)}")

            # update location tracking - TODO determine appropriate threshold
            if abs(last_x_posns[i][0] - v.position[0]) <= 0.01:
                last_x_posns[i] = (v.position[0], last_x_posns[i][1] + 1)
            else:
                last_x_posns[i] = (v.position[0], 0)

            if last_x_posns[i][1] >= MAX_TIMESTEPS_STUCK:
                print("SIMULATION TERMINATED (vehicle stuck)")
                simulation_terminated = True

        observations, reward, terminated, truncated, info = env.step(actions)

        # TODO: terminate when any vehicles crash, or just the lead one?
        if (
            any(v.crashed for v in base_env.controlled_vehicles)
            or timestep >= NUM_STEPS
        ):
            simulation_terminated = True
            print("SIMULATION TERMINATED")

        timestep += 1


def main() -> None:
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s %(name)s %(levelname)s: %(message)s",
        handlers=[
            logging.FileHandler("simulation.log", mode="w"),
            logging.StreamHandler(),
        ],
    )
    logging.getLogger("solver").setLevel(
        logging.ERROR
    )  # mute solver logger.debug prints

    parser = argparse.ArgumentParser(description="Multi-Autonomous Vehicle Simulation")
    parser.add_argument(
        "--controlled_vehicles",
        type=int,
        default=1,
        help="Number of autonomous vehicles in the simulation",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=random.randint(0, 10**6),
        help="Random seed to run the simulation with",
    )

    args = parser.parse_args()
    env = make_env(controlled_vehicles=args.controlled_vehicles)
    seed = args.seed
    print(f"Starting base {seed=}")

    for episode in range(NUM_EPISODES):
        print(f"Starting {episode=}, sim seed={seed + episode}")
        run_simulation(env, seed + episode)

    env.close()


if __name__ == "__main__":
    main()
