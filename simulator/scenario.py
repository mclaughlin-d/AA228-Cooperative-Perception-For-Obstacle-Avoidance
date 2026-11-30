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
from dataclasses import asdict, dataclass, field

import numpy as np

from common import LANES, LANE_WIDTH, TARGET_SPEEDS
from roads import ROADS

# m/s; the platoon cruises at top speed, otherwise followers break formation to overtake the lead
START_SPEED = float(TARGET_SPEEDS[-1])


@dataclass
class Scenario:
    name: str
    num_agents: int = 3
    spacing: float = 20.0  # metres between consecutive agents
    start_lane: int = 1
    # (metres ahead of the lead vehicle's start, lane)
    static_obstacles: list[tuple[float, int]] = field(default_factory=list)
    # (metres ahead of the lead vehicle's start, y, vx, vy) at the moment the lead would arrive at START_SPEED
    animals: list[tuple[float, float, float, float]] = field(default_factory=list)
    # the episode ends once every agent is this far past the lead vehicle's start
    goal_distance: float = 300.0


def blockage_scenario(distance: float = 150.0) -> Scenario:
    """The platoon's lane and the lane to its right are blocked, so every agent has to move left"""
    return Scenario(name="blockage", static_obstacles=[(distance, 1), (distance, 2)])


def random_scenario(
    rng: np.random.Generator, name: str, lanes: int = LANES
) -> Scenario:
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
    with open(path) as f:
        return [
            Scenario(
                **{
                    **s,
                    "static_obstacles": [tuple(o) for o in s["static_obstacles"]],
                    "animals": [tuple(a) for a in s["animals"]],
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
    parser.add_argument("--road", choices=list(ROADS), default="straight")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    lanes = ROADS[args.road].lanes
    scenarios = [
        random_scenario(rng, f"random_{args.seed}_{i}", lanes)
        for i in range(args.count)
    ]
    save_scenarios(scenarios, args.out)
    print(f"Wrote {len(scenarios)} scenarios to {args.out}")


if __name__ == "__main__":
    main()
