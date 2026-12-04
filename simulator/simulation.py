import argparse
import copy
import logging
import math
import random
from collections import deque
from dataclasses import dataclass, field, replace
from typing import cast

import gymnasium as gym
import numpy as np
from belief import FactoredBelief
from belief_overlay import BeliefOverlay, attach, detach
from common import (
    DECISION_PERIOD,
    LANE_WIDTH,
    SENSOR_FREQUENCY,
    SIMULATION_FREQUENCY,
    STOP_AND_GO_ACCEL_FACTOR,
    TARGET_SPEEDS,
    AgentMetrics,
    DelayType,
    Detection,
    add_action_to_metric,
    convert_to_delaytype,
    print_metric,
)
from highway_env.envs.common.abstract import AbstractEnv
from highway_env.road.road import Road
from highway_env.vehicle.kinematics import Vehicle
from highway_env.vehicle.objects import Obstacle
from motion import ConstantVelocityMotion
from obstacle import AnimalObstacle, StopAndGoObstacle
from perception import GaussianObservation, body_id, sense, share, true_state
from roads import (
    ROADS,
    RouteFrame,
    detection_to_road_frame,
    num_lanes,
    prepare_road,
    speed_limit,
    to_road_frame,
)
from rule_policy import RuleBasedPolicy
from scenario import Scenario, blockage_scenario, highway_scenario
from solver import POMCP, Action, idle_biased_policy

logger = logging.getLogger(__name__)

# knobs for the simulation
NUM_EPISODES = 2

OFF_SCREEN_X_DISTANCE: int = 50
OFF_SCREEN_Y_DISTANCE: int = 10

MAX_TIMESTEPS_STUCK = 20

TICKS_PER_DECISION = round(SENSOR_FREQUENCY * DECISION_PERIOD)  # sensor ticks per decision
assert SIMULATION_FREQUENCY % SENSOR_FREQUENCY == 0, "sensor ticks must land on physics frames"

UNIFORM_DELAY_TICKS = 1  # UNIFORM: delay by this many ticks TODO make command-line arg
MAX_RANDOM_DELAY_TICKS = 3  # RANDOM: delay is drawn from {0, ..., this}
METERS_PER_DELAY_TICK = 25.0  # DISTANCE: +1 tick of delay per this many metres apart

# Stream labels: each source of randomness gets its own generator, default_rng([seed, label]),
# so streams are independent of each other and of neighbouring seeds (unlike seed + k).
# The world generator is default_rng(seed) itself. Changing a label changes that stream.
RNG_COMMS = 1  # packet delays
RNG_BELIEF = 2  # particle filters
RNG_PLANNER = 3  # POMCP rollouts
RNG_SENSOR = 4  # detection and self-report noise

episode_metrics = []

# Receiver vehicle ID (index in list of controlled vehicles) -> queue of
# (deliver_at timestep, Detection) packets, in send order
packet_queues: dict[int, deque[tuple[int, Detection]]] = {}
# Receiver vehicle ID -> sender vehicle ID -> newest Detection received from that sender
latest_received: dict[int, dict[int, Detection]] = {}


# NOTE: I generated this function with Claude
# By default, the agents are placed far apart in the simulation when multiple agents are used
# this function moves them closer together, so it more closely resembles our desired "fleet"
def place_agents_together(
    base_env: AbstractEnv, scenario: Scenario, clear: float = 30.0
) -> None:
    road = cast(Road, base_env.road)
    agents = base_env.controlled_vehicles
    spacing = scenario.spacing
    frame = RouteFrame(base_env)
    s0 = frame.to_road(agents[0].position)[0]
    lane_id = min(scenario.start_lane, num_lanes(base_env) - 1)

    for i, v in enumerate(agents):
        s = s0 - i * spacing
        index = frame.lane_index_at(s, lane_id)
        v.position = frame.to_world(s, lane_id * LANE_WIDTH)
        v.heading = frame.heading_at(s)
        v.speed = float(agents[0].speed)
        v.lane_index = v.target_lane_index = index
        v.lane = road.network.get_lane(index)
        v.route = frame.route_from(s, lane_id)

    lo, hi = s0 - (len(agents) - 1) * spacing - clear, s0 + clear
    keep = lambda o: o in agents or not (lo < frame.to_road(o.position)[0] < hi)
    road.vehicles[:] = [v for v in road.vehicles if keep(v)]
    road.objects[:] = [o for o in road.objects if keep(o)]


def make_env(scenario: Scenario, render_mode: str | None = "human") -> gym.Env:
    road = scenario.road
    env = gym.make(
        ROADS[road].env_id,
        config={
            "screen_width": ROADS[road].screen_size[0],
            "screen_height": ROADS[road].screen_size[1],
            "scaling": 5,
            "centering_position": list(ROADS[road].centering_position),
            **scenario.env_config(),
            # one env step per sensor reading; the planner decides every DECISION_PERIOD
            "simulation_frequency": SIMULATION_FREQUENCY,
            "policy_frequency": SENSOR_FREQUENCY,
            "offscreen_rendering": render_mode != "human",
            "observation": {
                "type": "MultiAgentObservation",
                "observation_config": {
                    "type": "Kinematics",
                    "vehicles_count": scenario.num_traffic_vehicles,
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
    env.unwrapped.road_spec = ROADS[road]
    return env


def get_live_static_obstacles(road: Road) -> int:
    """Returns count of obstacles"""
    return sum(isinstance(o, Obstacle) for o in road.objects)


def get_live_dynamic_obstacles(road: Road) -> int:
    """Returns count of obstacles"""
    return sum(isinstance(v, AnimalObstacle) for v in road.vehicles)


def add_obstacles(
    env: AbstractEnv, scenario: Scenario, rng: np.random.Generator
) -> None:
    road = cast(Road, env.road)
    lanes = num_lanes(env)
    frame = RouteFrame(env)
    base_vehicle_s = frame.to_road(env.controlled_vehicles[0].position)[0]

    available_static = scenario.max_static_obstacles - get_live_static_obstacles(road)
    available_dynamic = scenario.max_dynamic_obstacles - get_live_dynamic_obstacles(
        road
    )

    # a static obstacle would block single-lane roads for good
    if available_static > 0 and lanes > 1:
        # this randomly generates from 1 up to max_static_obstacles obstacles
        # these look like red rectangles in the simulation
        logger.debug(f"{available_static=}")
        logger.debug(f"get_live_static_obstacles={get_live_static_obstacles(road)}")
        for _ in range(int(rng.integers(1, available_static + 1))):
            lane_id = int(rng.integers(lanes))
            road.objects.append(
                Obstacle(
                    road,
                    frame.to_world(
                        base_vehicle_s + rng.uniform(*scenario.obstacle_spawn_distance),
                        lane_id * LANE_WIDTH,
                    ),
                )
            )
        logger.debug(f"get_live_static_obstacles={get_live_static_obstacles(road)}")

    if available_dynamic > 0:
        logger.debug(f"{available_dynamic=}")
        logger.debug(f"get_live_dynamic_obstacles={get_live_dynamic_obstacles(road)}")
        # this randomly generates from 1 up to max_dynamic_obstacles obstacles
        for _ in range(int(rng.integers(1, available_dynamic + 1))):
            animal_or_vehicle = int(rng.integers(1, 3))

            if animal_or_vehicle == 1:
                s = base_vehicle_s + rng.uniform(*scenario.obstacle_spawn_distance)
                position = frame.to_world(
                    s, rng.uniform(0.0, (lanes - 1) * LANE_WIDTH)
                )  # TODO: best way to generate starting posn?
                velocity = frame.velocity_to_world(
                    s,
                    np.array(
                        [
                            float(
                                rng.integers(
                                    -scenario.max_animal_x_vel,
                                    scenario.max_animal_x_vel,
                                )
                            ),
                            float(
                                rng.integers(
                                    -scenario.max_animal_y_vel,
                                    scenario.max_animal_y_vel,
                                )
                            ),
                        ]
                    ),
                )
                road.vehicles.append(
                    AnimalObstacle(
                        road, position, float(velocity[0]), float(velocity[1]), rng
                    )
                )
            else:
                x_velocity = rng.integers(TARGET_SPEEDS[-1] * 0.7, TARGET_SPEEDS[-1])
                road.vehicles.append(
                    StopAndGoObstacle(
                        road,
                        frame.to_world(
                            base_vehicle_s
                            + rng.uniform(*scenario.obstacle_spawn_distance),
                            (lanes - 1) * LANE_WIDTH,  # must be in rightmost lane
                        ),
                        float(x_velocity),
                        2 / 3,  # stop interval (seconds between stops)
                        4 / 3,  # stop time (seconds vehicle stops for)
                        float(x_velocity) * STOP_AND_GO_ACCEL_FACTOR,
                    )
                )

        logger.debug(f"get_live_dynamic_obstacles={get_live_dynamic_obstacles(road)}")


def cleanup_obstacles(env: AbstractEnv) -> None:
    """Removes all offscreen objects, dictated by OFF_SCREEN_X_DISTANCE and OFF_SCREEN_Y_DISTANCE"""

    road = cast(Road, env.road)
    frame = RouteFrame(env)
    min_vehicle_s = min(frame.to_road(v.position)[0] for v in env.controlled_vehicles)

    def offscreen(body) -> bool:
        s, d = frame.to_road(body.position)
        return (
            s < min_vehicle_s - OFF_SCREEN_X_DISTANCE or abs(d) > OFF_SCREEN_Y_DISTANCE
        )

    for o in list(road.objects):
        if offscreen(o):
            road.objects.remove(o)

    for v in list(road.vehicles):
        if v in env.controlled_vehicles:
            continue

        if offscreen(v):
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
    env: AbstractEnv, scenario: Scenario, rng: np.random.Generator, speed: float
) -> float:
    """Places the platoon and the scenario's obstacles, returns the goal's distance along the route"""
    place_agents_together(env, scenario)
    road = cast(Road, env.road)
    for v in env.controlled_vehicles:
        v.speed = v.target_speed = speed
        v.speed_index = v.speed_to_index(speed)
    frame = RouteFrame(env)
    s0 = frame.to_road(env.controlled_vehicles[0].position)[0]

    lanes = num_lanes(env)
    for distance, lane_id in scenario.static_obstacles:
        if lane_id >= lanes:
            continue
        road.objects.append(
            Obstacle(road, frame.to_world(s0 + distance, lane_id * LANE_WIDTH))
        )

    for distance, y, x_velocity, y_velocity in scenario.animals:
        # back the animal up so that it is at (distance, y) when the lead vehicle would get there
        arrival_time = distance / speed
        target = frame.to_world(s0 + distance, y)
        velocity = frame.velocity_to_world(
            s0 + distance, np.array([x_velocity, y_velocity])
        )
        road.vehicles.append(
            AnimalObstacle(
                road,
                target - velocity * arrival_time,
                float(velocity[0]),
                float(velocity[1]),
                rng,
            )
        )

    for distance, lane_id, x_velocity in scenario.stop_and_go:
        if lane_id >= lanes:
            continue
        road.vehicles.append(
            StopAndGoObstacle(
                road,
                frame.to_world(s0 + distance, lane_id * LANE_WIDTH),
                float(x_velocity),
                10,  # stop interval (timesteps between stops)
                20,  # stop time (timesteps vehicle stops for)
                float(x_velocity) * STOP_AND_GO_ACCEL_FACTOR,
            )
        )

    return s0 + scenario.goal_distance


@dataclass
class EpisodeResult:
    crashed: list[bool]
    reached_goal: list[bool]
    # one entry per timestep, each holding one value per agent
    speeds: list[np.ndarray] = field(default_factory=list)
    actions: list[tuple[Action, ...]] = field(default_factory=list)
    frames: list[np.ndarray] = field(default_factory=list)


def reset_comms(num_agents: int) -> None:
    """Clears every packet queue; call at the start of each episode"""
    global packet_queues, latest_received
    packet_queues = {i: deque() for i in range(num_agents)}
    latest_received = {i: {} for i in range(num_agents)}


def sample_delay(
    delay_type: DelayType,
    sender: Vehicle,
    receiver: Vehicle,
    rng: np.random.Generator,
) -> int:
    """Delay, in sensor ticks, of one packet from sender to receiver"""
    # the delay constants are in decision steps; packets are sent every sensor tick
    if delay_type == DelayType.NONE:
        return 0
    if delay_type == DelayType.UNIFORM:
        return UNIFORM_DELAY_TICKS * TICKS_PER_DECISION
    if delay_type == DelayType.RANDOM:
        return int(rng.integers(0, MAX_RANDOM_DELAY_TICKS + 1)) * TICKS_PER_DECISION
    if delay_type == DelayType.DISTANCE:
        distance = float(np.linalg.norm(sender.position - receiver.position))
        return math.ceil(distance / METERS_PER_DELAY_TICK) * TICKS_PER_DECISION
    raise ValueError(f"Unknown delay type {delay_type}")


def enqueue_observations(
    detections: list[Detection],
    timestep: int,
    delay_type: DelayType,
    agents: list[Vehicle],
    rng: np.random.Generator,
) -> None:
    """
    Broadcasts each agent's detections to every other agent. Packets keep the timestamp
    sense() gave them (when the detection was taken), which share() uses to age them.
    """
    for sender, packet in enumerate(detections):
        for receiver in range(len(agents)):
            if receiver == sender:
                continue
            # TODO: packet drops would go here, e.g. `if rng.random() < drop_prob: continue`
            delay = sample_delay(delay_type, agents[sender], agents[receiver], rng)
            packet_queues[receiver].append((timestep + delay, packet))


def dequeue_observations(
    receiver: int, timestep: int, own_detection: Detection
) -> list[Detection]:
    """
    Delivers every packet due by this timestep and returns what the receiver knows:
    one Detection per agent, ordered by vehicle_id. The receiver's own entry is its
    fresh detection, each teammate's is their newest packet if it arrived this timestep,
    or an empty Detection otherwise, so the belief never counts the same packet twice.
    """
    latest = latest_received[receiver]
    fresh: set[int] = set()
    pending: deque[tuple[int, Detection]] = deque()
    for deliver_at, packet in packet_queues[receiver]:
        if deliver_at > timestep:
            pending.append((deliver_at, packet))
            continue
        # with RANDOM or DISTANCE delays an older packet can arrive after a newer one
        sender = packet.vehicle_id
        if sender not in latest or packet.timestamp > latest[sender].timestamp:
            latest[sender] = packet
            fresh.add(sender)
    packet_queues[receiver] = pending

    available = []
    for sender in range(len(packet_queues)):
        if sender == receiver:
            available.append(own_detection)
        elif sender in fresh:
            available.append(latest[sender])
        else:
            available.append(
                Detection(
                    vehicle_id=sender,
                    object_ids=[],
                    obs_states=np.empty((0, 4)),
                    obs_stddevs=np.empty((0, 4)),
                    timestamp=-1,
                )
            )
    return available


def record_state(env: gym.Env, result: EpisodeResult) -> None:
    base_env = cast(AbstractEnv, env.unwrapped)
    agents = base_env.controlled_vehicles
    result.speeds.append(np.array([v.speed for v in agents]))
    if env.render_mode == "rgb_array":
        result.frames.append(env.render())


def run_simulation(
    env: gym.Env,
    seed: int,
    scenario: Scenario,
    share_information: bool = False,
    delay_type: DelayType = DelayType.NONE,
    calculate_metrics: bool = False,
    policy: str = "pomcp",
    formation: bool = False,
    show_beliefs: bool = False,
    playback_speed: float = 1.0,
) -> EpisodeResult:
    observations, info = env.reset(seed=seed)
    base_env = cast(AbstractEnv, env.unwrapped)
    # world: scenario setup, obstacle spawning, animal motion. Kept apart from sensor
    # noise, whose draw count depends on what the agents see (and so on their actions),
    # so the world stays the same with and without sharing.
    rng = np.random.default_rng(seed)
    prepare_road(base_env)
    frame = RouteFrame(base_env)
    speed = speed_limit(base_env)
    for v in base_env.controlled_vehicles:
        v.target_speeds = np.array(
            [s for s in TARGET_SPEEDS if s <= speed], dtype=float
        )
    sensor_rng = np.random.default_rng([seed, RNG_SENSOR])

    goal_s = setup_scenario(base_env, scenario, rng, speed)
    # slower roads get proportionally more time
    max_steps = math.ceil(scenario.max_timesteps * TARGET_SPEEDS[-1] / speed)
    simulation_terminated = False
    timestep = 0

    reset_comms(len(base_env.controlled_vehicles))
    # separate generator, so delay sampling doesn't shift the sensor-noise sequence
    comms_rng = np.random.default_rng([seed, RNG_COMMS])

    # Track whether any vehicles are stuck, and if so, end the simulation
    # each list item is the last x position, and the number of steps since update
    last_x_posns: list[tuple[float, int]] = [
        (frame.to_road(v.position)[0], 0) for v in base_env.controlled_vehicles
    ]

    # Track metrics for each agent
    metrics: list[AgentMetrics] = [AgentMetrics() for _ in base_env.controlled_vehicles]
    speed_sums: list[float] = [0.0 for _ in base_env.controlled_vehicles]
    max_speeds: list[float] = [0.0 for _ in base_env.controlled_vehicles]
    start_s: list[float] = [
        frame.to_road(v.position)[0] for v in base_env.controlled_vehicles
    ]

    # with formation off, teammates are treated like any other vehicle
    teammates = (
        {body_id(v) for v in base_env.controlled_vehicles} if formation else set()
    )
    if policy == "rule":
        planner = RuleBasedPolicy(
            dt=DECISION_PERIOD,
            lanes=num_lanes(base_env),
            max_speed=speed,
            teammates=teammates,
            spacing=scenario.spacing,
        )
    else:
        planner = POMCP(
            env=env,
            rollout_policy=idle_biased_policy,
            seed=[seed, RNG_PLANNER],
            max_speed=speed,
            reward=scenario.reward,
            teammates=teammates,
            spacing=scenario.spacing if formation else None,
        )

    agents = base_env.controlled_vehicles

    sensor = GaussianObservation()

    # One belief per agent, kept across timesteps. Its own rng, so belief sampling
    # doesn't shift the world or sensor streams.
    belief_rng = np.random.default_rng([seed, RNG_BELIEF])
    beliefs = [
        FactoredBelief(
            ConstantVelocityMotion(), sensor, belief_rng, owner_id=body_id(v)
        )
        for v in agents
    ]

    result = EpisodeResult(
        crashed=[False] * len(agents), reached_goal=[False] * len(agents)
    )
    record_state(env, result)

    # draws every agent's belief particles on the rendered frames
    overlay = None
    if show_beliefs and env.render_mode is not None:
        env.render()  # makes sure the viewer exists
        overlay = BeliefOverlay(base_env, playback_speed)
        attach(overlay)

    tick = 0  # sensor ticks; comms timestamps and delays count these
    idle = (Action.IDLE,) * len(agents)

    def observe(tick: int) -> None:
        """Sense, share and update every belief for one sensor tick"""
        # the beliefs and planner work along the route: [s, d, vs, vd]. Converted before
        # sharing, so delayed reports are aged along the road and fused on its axes
        detections = [
            detection_to_road_frame(frame, d)
            for d in sense(base_env, sensor, sensor_rng, tick)
        ]
        if share_information:
            enqueue_observations(detections, tick, delay_type, agents, comms_rng)
            # share() fuses a view for every agent; receiver j keeps entry j
            detections = [
                share(
                    base_env,
                    sensor,
                    dequeue_observations(j, tick, detections[j]),
                    tick,
                )[j]
                for j in range(len(agents))
            ]
        road = cast(Road, base_env.road)
        truth = {
            body_id(b): to_road_frame(frame, true_state(b))
            for b in road.vehicles + road.objects
        }
        for i, (belief, d) in enumerate(zip(beliefs, detections)):
            belief.update(d, 1.0 / SENSOR_FREQUENCY)
            belief.log_state(f"t={timestep} tick={tick} car{i}", truth, d)
        if overlay is not None:
            overlay.update(beliefs, frame)

    while not simulation_terminated:
        if scenario.spawn_random_obstacles:
            cleanup_obstacles(base_env)

        if (
            scenario.spawn_random_obstacles
            and timestep % scenario.respawn_every_n_timesteps == 0
        ):
            add_obstacles(base_env, scenario, rng)

        observe(tick)
        actions = tuple(
            planner.plan(to_road_frame(frame, true_state(v)), belief)
            for v, belief in zip(agents, beliefs)
        )

        for i, v in enumerate(base_env.controlled_vehicles):
            logger.debug(
                f"t={timestep} car{i} x={v.position[0]:.0f} lane={v.lane_index[2]} "
                f"speed={v.speed:.1f} action={Action(actions[i]).name}"
            )
            logger.debug(f"ahead of car{i}: {describe_ahead(base_env, v)}")

            # update location tracking - TODO determine appropriate threshold
            s = frame.to_road(v.position)[0]
            if abs(last_x_posns[i][0] - s) <= 0.01:
                last_x_posns[i] = (s, last_x_posns[i][1] + 1)
            else:
                last_x_posns[i] = (s, 0)

            if last_x_posns[i][1] >= MAX_TIMESTEPS_STUCK:
                print("SIMULATION TERMINATED (vehicle stuck)")
                simulation_terminated = True

        # the action is sent once; IDLE keeps the lane or speed change it started going
        for k in range(TICKS_PER_DECISION):
            env.step(actions if k == 0 else idle)
            tick += 1
            # the last tick is observed at the top of the next decision
            if k < TICKS_PER_DECISION - 1:
                observe(tick)

        result.actions.append(actions)
        record_state(env, result)
        result.crashed = [bool(v.crashed) for v in agents]
        result.reached_goal = [
            bool(frame.to_road(v.position)[0] >= goal_s) for v in agents
        ]

        if calculate_metrics:
            for i, v in enumerate(base_env.controlled_vehicles):
                if metrics[i].reached_goal:
                    continue  # stop calculating metrics when the goal is reached
                add_action_to_metric(metrics[i], actions[i])
                metrics[i].timesteps_driving += 1
                metrics[i].crashed = result.crashed[i]
                metrics[i].reached_goal = result.reached_goal[i]
                metrics[i].distance = frame.to_road(v.position)[0] - start_s[i]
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
        speeds = np.array(result.speeds)  # (timesteps + 1, agents)
        dt = DECISION_PERIOD
        for i, v in enumerate(base_env.controlled_vehicles):
            metrics[i].max_speed = max_speeds[i]
            metrics[i].mean_speed = speed_sums[i] / metrics[i].timesteps_driving
            # only up to the goal, like the other metrics
            own = speeds[: metrics[i].timesteps_driving + 1, i]
            accel = np.diff(own) / dt
            jerk = np.diff(accel) / dt
            metrics[i].speed_var = float(np.var(own[5:])) if own.size > 5 else 0.0
            metrics[i].accel_var = float(np.var(accel)) if accel.size else 0.0
            metrics[i].jerk_var = float(np.var(jerk)) if jerk.size else 0.0

        episode_metrics.append(copy.deepcopy(metrics))
    if overlay is not None:
        detach(overlay)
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
        "--road",
        choices=list(ROADS),
        default="straight",
        help="Road geometry to drive on",
    )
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
    parser.add_argument(
        "--delay_type",
        default="none",
        help="Type of delay. Options are ('none', 'uniform', 'random', 'distance').",
    )
    parser.add_argument(
        "--policy",
        choices=["pomcp", "rule"],
        default="pomcp",
        help="Decision maker for every agent",
    )
    parser.add_argument(
        "--formation",
        action="store_true",
        help="Fleet vehicles keep the scenario's spacing, stay in the leader's lane and avoid passing teammates",
    )
    parser.add_argument(
        "--show_beliefs",
        action="store_true",
        help="Draw every agent's belief particles, one colour per agent",
    )
    parser.add_argument(
        "--playback_speed",
        type=float,
        default=1.0,
        help="With --show_beliefs: 1.0 plays the window in real time, 0.5 at half speed",
    )

    args = parser.parse_args()
    if args.blockage:
        scenario = blockage_scenario()
    else:
        scenario = replace(highway_scenario(), num_agents=args.controlled_vehicles)
    scenario = replace(scenario, road=args.road)
    env = make_env(scenario)
    seed = args.seed
    print(f"Starting base {seed=}")

    for episode in range(NUM_EPISODES):
        print(f"Starting {episode=}, sim seed={seed + episode}")
        run_simulation(
            env,
            seed + episode,
            scenario,
            share_information=args.share,
            delay_type=convert_to_delaytype(args.delay_type),
            calculate_metrics=args.print_metrics,
            policy=args.policy,
            formation=args.formation,
            show_beliefs=args.show_beliefs,
            playback_speed=args.playback_speed,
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
