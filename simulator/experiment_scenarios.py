"""
Scenario sets that isolate one obstacle class each, for comparing sharing across obstacle types

    python experiment_scenarios.py --roads straight two-way --count 50 --out ../scenarios/obstacles
        writes <family>_<road>.json for every family and road

Families:
    static       blocked lanes only
    animals      animals with random motion only
    stop_and_go  one vehicle in the platoon's lane that repeatedly stops and goes
    mixed        all three
"""
# NOTE: I generated this code with Claude
# It is purely non-behavioral, used for the purposes of running experiments.

import argparse
import os
from dataclasses import replace

import numpy as np

from common import LANE_WIDTH
from roads import ROADS
from scenario import Scenario, random_scenario, save_scenarios

FAMILIES = ["static", "animals", "stop_and_go", "mixed"]


def random_animals(rng: np.random.Generator, lanes: int, start: float, end: float) -> list[tuple[float, float, float, float]]:
    return [
        (
            round(float(rng.uniform(start, end)), 1),
            round(float(rng.uniform(0.0, (lanes - 1) * LANE_WIDTH)), 1),
            float(rng.integers(-5, 6)),
            float(rng.integers(-5, 6)),
        )
        for _ in range(int(rng.integers(1, 4)))
    ]


def random_stop_and_go(rng: np.random.Generator, lane: int) -> list[tuple[float, int, float]]:
    return [(round(float(rng.uniform(60.0, 120.0)), 1), lane, round(float(rng.uniform(10.0, 20.0)), 1))]


def family_scenario(rng: np.random.Generator, name: str, road: str, family: str) -> Scenario:
    base = random_scenario(rng, name, road)
    lanes = ROADS[road].lanes
    goal = max(base.goal_distance, 200.0)
    if family == "static":
        return replace(base, animals=[])
    if family == "animals":
        return replace(base, static_obstacles=[], animals=random_animals(rng, lanes, 100.0, goal), goal_distance=goal)
    if family == "stop_and_go":
        return replace(base, static_obstacles=[], animals=[], stop_and_go=random_stop_and_go(rng, base.start_lane), goal_distance=goal)
    if family == "mixed":
        return replace(base, stop_and_go=random_stop_and_go(rng, base.start_lane), goal_distance=goal)
    raise ValueError(f"Unknown family {family}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Writes one scenario set per obstacle family and road")
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    parser.add_argument("--roads", nargs="+", choices=list(ROADS), default=["straight"])
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="../scenarios/obstacles")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    for f, family in enumerate(FAMILIES):
        if family not in args.families:
            continue
        for road in args.roads:
            if family in ("static", "mixed") and ROADS[road].lanes == 1:
                print(f"Skipping {family} on {road}: single-lane roads get no static obstacles")
                continue
            rng = np.random.default_rng([args.seed, f, list(ROADS).index(road)])
            scenarios = [family_scenario(rng, f"{family}_{road}_{i}", road, family) for i in range(args.count)]
            path = os.path.join(args.out, f"{family}_{road}.json")
            save_scenarios(scenarios, path)
            print(f"Wrote {len(scenarios)} scenarios to {path}")


if __name__ == "__main__":
    main()
