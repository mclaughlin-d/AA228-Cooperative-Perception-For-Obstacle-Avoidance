import argparse
import copy
import logging
import math
import random
from dataclasses import dataclass, field
from typing import cast

import gymnasium as gym
import numpy as np
from common import (
    LANE_WIDTH,
    LANES,
    STOP_AND_GO_ACCEL_FACTOR,
    TARGET_SPEEDS,
    AgentMetrics,
    add_action_to_metric,
    print_metric,
)
from highway_env.envs.common.abstract import AbstractEnv
from highway_env.road.road import Road
from highway_env.vehicle.kinematics import Vehicle
from highway_env.vehicle.objects import Obstacle
from obstacle import AnimalObstacle, StopAndGoObstacle
from belief import FactoredBelief
from motion import ConstantVelocityMotion
from perception import GaussianObservation, body_id, sense, share, true_state
from scenario import START_SPEED, Scenario, blockage_scenario
from solver import POMCP, Action, idle_biased_policy

logger = logging.getLogger(__name__)

# knobs for the simulation
NUM_EPISODES = 2
NUM_STEPS = 1000
SCENARIO_TIME_LIMIT = 60  # timesteps before a scenario episode is abandoned
NUM_OTHER_VEHICLES = 0

MAX_STATIC_OBSTACLES = 3
MAX_DYNAMIC_OBSTACLES = 3

RESPAWN_EVERY_N_TIMESTEPS = 10
OFF_SCREEN_X_DISTANCE: int = 50
OFF_SCREEN_Y_DISTANCE: int = 10

MAX_TIMESTEPS_STUCK = 20

MAX_ANIMAL_X_VEL = 5
MAX_ANIMAL_Y_VEL = 5

episode_metrics = []


# NOTE: I generated this function with Claude
# By default, the agents are placed far apart in the simulation when multiple agents are used
# this function moves them closer together, so it more closely resembles our desired "fleet"
def place_agents_together(
    base_env: AbstractEnv,
    spacing: float = 20.0,
    same_lane: bool = True,
    clear: float = 30.0,
    start_lane: int | None = None,
) -> None:
    road = cast(Road, base_env.road)
    agents = base_env.controlled_vehicles
    x0 = float(agents[0].position[0])
    lane0 = int(agents[0].lane_index[2]) if start_lane is None else start_lane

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


def make_env(
    controlled_vehicles: int = 1, render_mode: str | None = "human"
) -> gym.Env:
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
            "offscreen_rendering": render_mode != "human",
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
        render_mode=render_mode,
    )
    return env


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
                        float(x_velocity) * STOP_AND_GO_ACCEL_FACTOR,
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


def setup_scenario(
    env: AbstractEnv, scenario: Scenario, rng: np.random.Generator
) -> float:
    """Places the platoon and the scenario's obstacles, returns the x position of the goal line"""
    place_agents_together(env, spacing=scenario.spacing, start_lane=scenario.start_lane)
    road = cast(Road, env.road)
    for v in env.controlled_vehicles:
        v.speed = v.target_speed = START_SPEED
        v.speed_index = v.speed_to_index(START_SPEED)
    x0 = float(env.controlled_vehicles[0].position[0])

    for distance, lane_id in scenario.static_obstacles:
        lane = road.network.get_lane(("0", "1", lane_id))
        road.objects.append(Obstacle(road, lane.position(x0 + distance, 0)))

    for distance, y, x_velocity, y_velocity in scenario.animals:
        # back the animal up so that it is at (distance, y) when the lead vehicle would get there
        arrival_time = distance / START_SPEED
        position = [
            x0 + distance - x_velocity * arrival_time,
            y - y_velocity * arrival_time,
        ]
        road.vehicles.append(
            AnimalObstacle(road, position, x_velocity, y_velocity, rng)
        )

    return x0 + scenario.goal_distance


@dataclass
class EpisodeResult:
    crashed: list[bool]
    reached_goal: list[bool]
    # one entry per timestep, each holding one value per agent
    speeds: list[np.ndarray] = field(default_factory=list)
    actions: list[tuple[Action, ...]] = field(default_factory=list)
    frames: list[np.ndarray] = field(default_factory=list)


def record_state(env: gym.Env, result: EpisodeResult) -> None:
    base_env = cast(AbstractEnv, env.unwrapped)
    agents = base_env.controlled_vehicles
    result.speeds.append(np.array([v.speed for v in agents]))
    if env.render_mode == "rgb_array":
        result.frames.append(env.render())


def run_simulation(
    env: gym.Env,
    seed: int,
    scenario: Scenario | None = None,
    share_information: bool = False,
    calculate_metrics: bool = False,
) -> EpisodeResult:
    observations, info = env.reset(seed=seed)
    base_env = cast(AbstractEnv, env.unwrapped)
    rng = np.random.default_rng(seed)

    if scenario is None:
        place_agents_together(base_env)
        goal_x = math.inf
        max_steps = NUM_STEPS
    else:
        goal_x = setup_scenario(base_env, scenario, rng)
        max_steps = SCENARIO_TIME_LIMIT
    simulation_terminated = False
    timestep = 0

    # Track whether any vehicles are stuck, and if so, end the simulation
    # each list item is the last x position, and the number of steps since update
    last_x_posns: list[tuple[float, int]] = [
        (v.position[0], 0) for v in base_env.controlled_vehicles
    ]

    # Track metrics for each agent
    metrics: list[AgentMetrics] = [AgentMetrics() for _ in base_env.controlled_vehicles]
    speed_sums: list[float] = [0.0 for _ in base_env.controlled_vehicles]
    max_speeds: list[float] = [0.0 for _ in base_env.controlled_vehicles]
    start_x: list[float] = [v.position[0] for v in base_env.controlled_vehicles]

    planner = POMCP(
        env=env,
        rollout_policy=idle_biased_policy,
        seed=seed,
    )

    agents = base_env.controlled_vehicles

    sensor = GaussianObservation()

    # One belief per agent, kept across timesteps. Its own rng, so the world
    # (sensor noise, spawning) is identical with and without sharing.
    belief_rng = np.random.default_rng(seed + 1)
    beliefs = [
        FactoredBelief(ConstantVelocityMotion(), sensor, belief_rng) for _ in agents
    ]

    result = EpisodeResult(
        crashed=[False] * len(agents), reached_goal=[False] * len(agents)
    )
    record_state(env, result)

    while not simulation_terminated:
        if scenario is None:
            cleanup_obstacles(base_env)

        if scenario is None and timestep % RESPAWN_EVERY_N_TIMESTEPS == 0:
            add_obstacles(base_env, rng)

        detections = sense(base_env, sensor, rng)
        if share_information:
            detections = share(base_env, sensor, detections)
        road = cast(Road, base_env.road)
        truth = {body_id(b): true_state(b) for b in road.vehicles + road.objects}
        for i, (belief, d) in enumerate(zip(beliefs, detections)):
            belief.update(d, planner.dt)
            belief.log_state(f"t={timestep} car{i}", truth, d)
        actions = tuple(
            planner.plan(true_state(v), belief) for v, belief in zip(agents, beliefs)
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

        result.actions.append(actions)
        record_state(env, result)
        result.crashed = [bool(v.crashed) for v in agents]
        result.reached_goal = [bool(v.position[0] >= goal_x) for v in agents]

        if calculate_metrics:
            for i, v in enumerate(base_env.controlled_vehicles):
                if metrics[i].reached_goal:
                    continue  # stop calculating metrics when the goal is reached
                add_action_to_metric(metrics[i], actions[i])
                metrics[i].timesteps_driving += 1
                metrics[i].crashed = result.crashed[i]
                metrics[i].reached_goal = result.reached_goal[i]
                metrics[i].distance = v.position[0] - start_x[i]
                speed_sums[i] += v.speed
                max_speeds[i] = max(max_speeds[i], v.speed)

        # TODO: terminate when any vehicles crash, or just the lead one?
        if (
            any(v.crashed for v in base_env.controlled_vehicles)
            or all(result.reached_goal)
            or timestep >= max_steps
        ):
            simulation_terminated = True
            print("SIMULATION TERMINATED")

        timestep += 1

    if calculate_metrics:
        for i, v in enumerate(base_env.controlled_vehicles):
            metrics[i].max_speed = max_speeds[i]
            metrics[i].mean_speed = speed_sums[i] / metrics[i].timesteps_driving

        episode_metrics.append(copy.deepcopy(metrics))
    return result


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
    parser.add_argument(
        "--blockage",
        action="store_true",
        help="Run the fixed blockage scenario instead of randomly respawning obstacles",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Agents share their detections with each other",
    )
    parser.add_argument(
        "--print_metrics",
        action="store_true",
        help="Print metrics for each agent in the simulation",
    )

    args = parser.parse_args()
    scenario = blockage_scenario() if args.blockage else None
    num_agents = scenario.num_agents if scenario else args.controlled_vehicles
    env = make_env(controlled_vehicles=num_agents)
    seed = args.seed
    print(f"Starting base {seed=}")

    for episode in range(NUM_EPISODES):
        print(f"Starting {episode=}, sim seed={seed + episode}")
        run_simulation(
            env,
            seed + episode,
            scenario,
            share_information=args.share,
            calculate_metrics=args.print_metrics,
        )

    if args.print_metrics is True:
        for i, metrics in enumerate(episode_metrics):
            print()
            print()
            print(f"EPISODE {i} metrics:")
            for i, metric in enumerate(metrics):
                print()
                print_metric(metric, i)

    env.close()


if __name__ == "__main__":
    main()
