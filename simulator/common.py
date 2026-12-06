"""Shared settings"""

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

LANE_WIDTH = 4.0  # meters; highway-env StraightLane.DEFAULT_WIDTH
TARGET_SPEEDS = [0, 5, 10, 15, 20, 25, 30]  # m/s; DiscreteMetaAction speed levels
DECISION_PERIOD = 1.0  # s between planner decisions
SIMULATION_FREQUENCY = 20  # Hz; physics
SENSOR_FREQUENCY = 10  # Hz; sensing and belief updates, must divide SIMULATION_FREQUENCY

# stop-and-go vehicles accelerate and brake at this fraction of their cruising speed, per second
STOP_AND_GO_ACCEL_FACTOR = 0.1


class Action(IntEnum):
    LANE_LEFT = 0
    IDLE = 1
    LANE_RIGHT = 2
    FASTER = 3
    SLOWER = 4


class DelayType(IntEnum):
    NONE = 0  # No delay applied
    UNIFORM = 1  # All observations are delayed for same number of timesteps
    RANDOM = 2  # Random delay is applied
    DISTANCE = 3  # Delay proportional to distance is applied


@dataclass
class Detection:
    vehicle_id: int  # ID of the vehicle making the observations
    object_ids: list[int]  # list of observed bodies (UUIDs)
    obs_states: np.ndarray  # list of observations (indexes match with object_ids)
    obs_stddevs: (
        np.ndarray
    )  # stddevs of each observation (indexes match with object_ids)
    timestamp: int  # simulation timestep the detection was made


# action -> (speed index change (vx), lane change (vy))
ACTION_EFFECTS = {
    Action.LANE_LEFT: (0, -1),
    Action.LANE_RIGHT: (0, 1),
    Action.FASTER: (1, 0),
    Action.SLOWER: (-1, 0),
    Action.IDLE: (0, 0),
}


@dataclass
class AgentMetrics:
    distance: float = 0.0  # distance traveled, in meters
    max_speed: float = 0.0
    mean_speed: float = 0.0
    crashed: bool = False
    reached_goal: bool = False
    timesteps_driving: int = 0
    num_lane_left: int = 0
    num_lane_right: int = 0
    num_idle: int = 0
    num_faster: int = 0
    num_slower: int = 0
    speed_var: float = 0.0  # (m/s)^2
    accel_var: float = 0.0  # (m/s^2)^2
    jerk_var: float = 0.0  # (m/s^3)^2


def add_action_to_metric(metric: AgentMetrics, action: Action):
    if action == Action.LANE_LEFT:
        metric.num_lane_left += 1
    elif action == Action.IDLE:
        metric.num_idle += 1
    elif action == Action.LANE_RIGHT:
        metric.num_lane_right += 1
    elif action == Action.FASTER:
        metric.num_faster += 1
    elif action == Action.SLOWER:
        metric.num_slower += 1


def print_metric(metric: AgentMetrics, idx: int):
    print(f"-- Metrics for Agent {idx} --")

    print("Travel metrics:")
    print(f"\tdistance: {metric.distance:.2f} m")
    print(f"\tmax_speed: {metric.max_speed:.2f} m/s")
    print(f"\tmean_speed: {metric.mean_speed:.2f} m/s")
    print(f"\ttimesteps: {metric.timesteps_driving}")

    print("Goal metrics:")
    print(f"\tReached goal: {metric.reached_goal}")
    print(f"\tCrashed: {metric.crashed}")

    print("Decision metrics:")
    print(f"\tlane left: {metric.num_lane_left}")
    print(f"\tlane right: {metric.num_lane_right}")
    print(f"\tidle: {metric.num_idle}")
    print(f"\tfaster: {metric.num_faster}")
    print(f"\tslower: {metric.num_slower}")

    print("Comfort metrics:")
    print(f"\tspeed variance: {metric.speed_var:.2f} (m/s)^2")
    print(f"\tacceleration variance: {metric.accel_var:.2f} (m/s^2)^2")
    print(f"\tjerk variance: {metric.jerk_var:.2f} (m/s^3)^2")


def convert_to_delaytype(delay_type_str: str) -> DelayType:
    if delay_type_str == "uniform":
        return DelayType.UNIFORM
    if delay_type_str == "random":
        return DelayType.RANDOM
    if delay_type_str == "distance":
        return DelayType.DISTANCE

    # incorrect strings default to 'none'
    return DelayType.NONE
