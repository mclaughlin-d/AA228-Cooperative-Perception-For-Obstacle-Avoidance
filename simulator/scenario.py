"""
Fixed, reproducible test scenarios

Generate a random test set with:
    python scenario.py --count 50 --seed 0 --out scenarios.json
"""
# NOTE: I generated this code with Claude
# This code is used to structure our test scenarios, so it is relevant to setting
# up experiments, but does not impact the POMCP development or the success of our
# solution.

import argparse
import json
import math
from dataclasses import asdict, dataclass, field

import numpy as np
from common import TARGET_SPEEDS
from fleet import (
    FORMATION_WEIGHT,
    LANE_WIDTH,
    PASS_PENALTY,
    REJOIN_REWARD,
    Fleet,
)
from roads import ROADS

# m/s; the platoon cruises at top speed, otherwise followers break formation to overtake the lead
START_SPEED = float(TARGET_SPEEDS[-1])


@dataclass
class Scenario:
    name: str
    num_agents: int = 3
    spacing: float = 20.0  # metres between consecutive agents
    start_lane: int = 1
    road: str = "straight"  # key of roads.ROADS
    num_traffic_vehicles: int = 0  # other cars driving the same way
    spawn_random_obstacles: bool = False
    # random obstacle spawning, used when spawn_random_obstacles is on
    max_static_obstacles: int = 3
    max_dynamic_obstacles: int = 3  # animals and stop-and-go cars
    respawn_every_n_timesteps: int = 10
    # (min, max) meters ahead of the lead vehicle that obstacles appear
    obstacle_spawn_distance: tuple[float, float] = (100.0, 300.0)
    max_animal_x_vel: int = 5
    max_animal_y_vel: int = 5
    # (metres ahead of the lead vehicle's start, lane)
    static_obstacles: list[tuple[float, int]] = field(default_factory=list)
    # (metres ahead of the lead vehicle's start, y, vx, vy) at the moment the lead would arrive at START_SPEED
    animals: list[tuple[float, float, float, float]] = field(default_factory=list)
    # (metres ahead of the lead vehicle's start, lane, cruising speed) of vehicles that repeatedly stop and go
    stop_and_go: list[tuple[float, int, float]] = field(default_factory=list)
    # the episode ends once every agent is this far past the lead vehicle's start
    goal_distance: float = 300.0
    max_timesteps: int = 60  # timesteps before the episode is abandoned

    def env_config(self) -> dict:
        """The highway-env settings this scenario needs; scenarios with equal configs can share an env"""
        return {
            "lanes_count": ROADS[self.road].lanes,
            "vehicles_count": self.num_traffic_vehicles,
            "controlled_vehicles": self.num_agents,
        }

    def formation_reward(self, before: Fleet, after: Fleet) -> float:
        """
        Fleet terms of one imagined step: a penalty per teammate passed, a reward per lane
        moved towards the leader's lane (and the same penalty per lane away from it), and a
        penalty for being off the formation gap behind the nearest teammate ahead, in any lane.
        The leader has no teammate ahead, so only passing applies.

        before, after: ego's teammates ahead before and after the step
        """
        reward = -PASS_PENALTY * max(before.ahead - after.ahead, 0)
        if before.lanes_to_leader is not None and after.lanes_to_leader is not None:
            reward += REJOIN_REWARD * (before.lanes_to_leader - after.lanes_to_leader)
        # nearest teammate ahead in any lane, so changing lanes can't escape the gap penalty
        if after.gap is not None:
            reward -= FORMATION_WEIGHT * min(abs(after.gap - self.spacing) / self.spacing, 1.0)
        return reward

    def reward(
        self,
        ego: np.ndarray,
        prev_lane: int,
        crashed: bool,
        fleet_before: Fleet | None = None,
        fleet_after: Fleet | None = None,
    ) -> float:
        """
        The planner's reward for one imagined step.

        ego: this vehicle's [x, y, vx, vy] after the step
        prev_lane: its lane before the step
        crashed: whether the step crashed
        fleet_before, fleet_after: its teammates ahead before and after the step;
            given only when the formation terms apply
        """
        if crashed:
            return -20.0
        lane = round(ego[1] / LANE_WIDTH)
        slow_penalty = -0.5 if ego[2] < 10 else 0.0
        speed_reward = ego[2] / TARGET_SPEEDS[-1]
        lane_change_reward = -0.1 * abs(lane - prev_lane)
        reward = float(slow_penalty + speed_reward + lane_change_reward)

        if fleet_before is not None and fleet_after is not None:
            reward += self.formation_reward(fleet_before, fleet_after)
        return reward


def blockage_scenario(distance: float = 150.0) -> Scenario:
    """The platoon's lane and the lane to its right are blocked, so every agent has to move left"""
    return Scenario(name="blockage", static_obstacles=[(distance, 1), (distance, 2)])


def highway_scenario() -> Scenario:
    """One-way highway where random obstacles keep appearing ahead; runs until max_timesteps"""
    return Scenario(
        name="highway",
        spawn_random_obstacles=True,
        goal_distance=math.inf,
        max_timesteps=1000,
    )


def random_scenario(
    rng: np.random.Generator, name: str, road: str = Scenario.road
) -> Scenario:
    lanes = ROADS[road].lanes
    static_obstacles = []
    distance = rng.uniform(100.0, 150.0)
    for _ in range(int(rng.integers(1, 4))):
        # every blockage leaves at least one lane open, so single-lane roads get none
        if lanes > 1:
            blocked = rng.choice(lanes, size=int(rng.integers(1, lanes)), replace=False)
            static_obstacles += [
                (round(float(distance), 1), int(lane)) for lane in sorted(blocked)
            ]
            distance += rng.uniform(80.0, 150.0)

    animals = [
        (
            round(float(rng.uniform(100.0, distance)), 1),
            round(float(rng.uniform(0.0, (lanes - 1) * LANE_WIDTH)), 1),
            float(rng.integers(-5, 6)),
            float(rng.integers(-5, 6)),
        )
        for _ in range(int(rng.integers(0, 3)))
    ]

    return Scenario(
        name=name,
        road=road,
        num_agents=int(rng.integers(2, 5)),
        spacing=round(float(rng.uniform(15.0, 40.0)), 1),
        start_lane=int(rng.integers(lanes)),
        static_obstacles=static_obstacles,
        animals=animals,
        goal_distance=round(float(distance), 1),
    )


def save_scenarios(scenarios: list[Scenario], path: str) -> None:
    with open(path, "w") as f:
        json.dump([asdict(s) for s in scenarios], f, indent=1)


def load_scenarios(path: str) -> list[Scenario]:
    """Fields missing from the file (older test sets) take their Scenario defaults"""
    scenarios = []
    with open(path) as f:
        for s in json.load(f):
            # JSON stores tuples as lists
            s["static_obstacles"] = [tuple(o) for o in s["static_obstacles"]]
            s["animals"] = [tuple(a) for a in s["animals"]]
            s["stop_and_go"] = [tuple(v) for v in s.get("stop_and_go", [])]
            s.pop("num_lanes", None)  # now set by the road
            if "obstacle_spawn_distance" in s:
                s["obstacle_spawn_distance"] = tuple(s["obstacle_spawn_distance"])
            scenarios.append(Scenario(**s))
    return scenarios


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a random test set of scenarios"
    )
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="scenarios.json")
    parser.add_argument("--road", choices=list(ROADS), default="straight")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    scenarios = [
        random_scenario(rng, f"random_{args.seed}_{i}", args.road)
        for i in range(args.count)
    ]
    save_scenarios(scenarios, args.out)
    print(f"Wrote {len(scenarios)} scenarios to {args.out}")


if __name__ == "__main__":
    main()
