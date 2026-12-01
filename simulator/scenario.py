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

from common import LANES, LANE_WIDTH, TARGET_SPEEDS

# m/s; the platoon cruises at top speed, otherwise followers break formation to overtake the lead
START_SPEED = float(TARGET_SPEEDS[-1])


@dataclass
class Scenario:
    name: str
    num_agents: int = 3
    spacing: float = 20.0  # metres between consecutive agents
    start_lane: int = 1
    num_lanes: int = 3  # lanes on the road
    num_traffic_vehicles: int = 0  # other cars driving the same way
    num_oncoming_vehicles: int = 0  # oncoming cars in the leftmost lane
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
    # (metres ahead of the lead vehicle's start, lane) of a stop-and-go car
    stop_and_go_vehicle: tuple[float, int] | None = None
    # the episode ends once every agent is this far past the lead vehicle's start;
    # None ends it once every agent is past every obstacle
    goal_distance: float | None = 300.0
    max_timesteps: int = 60  # timesteps before the episode is abandoned

    def reward(self, ego: np.ndarray, prev_lane: int, crashed: bool) -> float:
        """
        The planner's reward for one imagined step.

        ego: this vehicle's [x, y, vx, vy] after the step
        prev_lane: its lane before the step
        crashed: whether the step crashed
        """
        if crashed:
            return -20.0
        lane = round(ego[1] / LANE_WIDTH)
        slow_penalty = -0.5 if ego[2] < 10 else 0.0
        speed_reward = ego[2] / TARGET_SPEEDS[-1]
        lane_change_reward = -0.1 * abs(lane - prev_lane)
        return float(slow_penalty + speed_reward + lane_change_reward)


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


def stop_and_go_scenario() -> Scenario:
    """Two lanes, a stop-and-go car ahead and oncoming traffic; ends once it is passed"""
    return Scenario(
        name="stopgo",
        num_lanes=2,
        num_oncoming_vehicles=3,
        stop_and_go_vehicle=(80.0, 1),
        goal_distance=None,
        max_timesteps=300,
    )


def random_scenario(rng: np.random.Generator, name: str) -> Scenario:
    static_obstacles = []
    distance = rng.uniform(100.0, 150.0)
    for _ in range(int(rng.integers(1, 4))):
        # every blockage leaves at least one lane open
        blocked = rng.choice(LANES, size=int(rng.integers(1, LANES)), replace=False)
        static_obstacles += [
            (round(float(distance), 1), int(lane)) for lane in sorted(blocked)
        ]
        distance += rng.uniform(80.0, 150.0)

    animals = [
        (
            round(float(rng.uniform(100.0, distance)), 1),
            round(float(rng.uniform(0.0, (LANES - 1) * LANE_WIDTH)), 1),
            float(rng.integers(-5, 6)),
            float(rng.integers(-5, 6)),
        )
        for _ in range(int(rng.integers(0, 3)))
    ]

    return Scenario(
        name=name,
        num_agents=int(rng.integers(2, 5)),
        spacing=round(float(rng.uniform(15.0, 40.0)), 1),
        start_lane=int(rng.integers(LANES)),
        static_obstacles=static_obstacles,
        animals=animals,
        goal_distance=round(float(distance), 1),
    )


def save_scenarios(scenarios: list[Scenario], path: str) -> None:
    with open(path, "w") as f:
        json.dump([asdict(s) for s in scenarios], f, indent=1)


def load_scenarios(path: str) -> list[Scenario]:
    with open(path) as f:
        return [
            Scenario(
                **{
                    **s,
                    "static_obstacles": [tuple(o) for o in s["static_obstacles"]],
                    "animals": [tuple(a) for a in s["animals"]],
                    "obstacle_spawn_distance": tuple(
                        s.get("obstacle_spawn_distance", (100.0, 300.0))
                    ),
                    "stop_and_go_vehicle": (
                        tuple(s["stop_and_go_vehicle"])
                        if s.get("stop_and_go_vehicle")
                        else None
                    ),
                }
            )
            for s in json.load(f)
        ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a random test set of scenarios"
    )
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="scenarios.json")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    scenarios = [
        random_scenario(rng, f"random_{args.seed}_{i}") for i in range(args.count)
    ]
    save_scenarios(scenarios, args.out)
    print(f"Wrote {len(scenarios)} scenarios to {args.out}")


if __name__ == "__main__":
    main()
