"""
Generates the results comparing information sharing against no sharing

    python generate_results.py
        runs the blockage scenario in both modes and saves every rendered frame and an
        animation of each run

    python scenario.py --count 50 --seed 0 --out scenarios.json
    python generate_results.py --scenarios scenarios.json
        also runs every scenario in both modes and saves the outcomes and a summary as csv

    python generate_results.py --scenarios scenarios.json --policies pomcp rule
        does the above for both the POMCP solver and the rule-based policy
"""
# NOTE: I generated this code with Claude
# It is purely non-behavioral, used for the purposes of interpreting the results.

import argparse
import math
import os
from dataclasses import replace

import gymnasium as gym
import numpy as np
import pandas as pd
from PIL import Image
from scenario import Scenario, blockage_scenario, load_scenarios
import simulation
from common import AgentMetrics
from roads import ROADS, speed_limit
from simulation import EpisodeResult, make_env, run_simulation
from solver import Action

MODES = [(False, "No sharing"), (True, "Sharing")]

LANE_CHANGES = (Action.LANE_LEFT, Action.LANE_RIGHT)


def run_blockage(
    seed: int, policy: str, road: str, formation: bool, show_beliefs: bool = False
) -> dict[bool, EpisodeResult]:
    scenario = replace(blockage_scenario(), road=road)
    env = make_env(scenario, render_mode="rgb_array")
    results = {
        sharing: run_simulation(
            env,
            seed,
            scenario,
            share_information=sharing,
            policy=policy,
            formation=formation,
            show_beliefs=show_beliefs,
        )
        for sharing, _ in MODES
    }
    env.close()
    return results


def save_blockage_visuals(
    seed: int,
    out: str,
    policy: str,
    road: str,
    formation: bool,
    show_beliefs: bool = False,
) -> None:
    """One image per timestep and one animation for each mode"""
    os.makedirs(out, exist_ok=True)
    results = run_blockage(seed, policy, road, formation, show_beliefs)
    for sharing, _ in MODES:
        prefix = "blockage" if road == "straight" else f"blockage_{road}"
        suffix = ("_formation" if formation else "") + (
            "_beliefs" if show_beliefs else ""
        )
        name = f"{prefix}_{policy}{suffix}_{'sharing' if sharing else 'no_sharing'}"
        frames = [Image.fromarray(frame) for frame in results[sharing].frames]
        frames[0].save(
            os.path.join(out, f"{name}.gif"),
            save_all=True,
            append_images=frames[1:],
            duration=500,
            loop=0,
        )
        for timestep, frame in enumerate(frames):
            frame.save(os.path.join(out, f"{name}_t{timestep:02d}.png"))
    print(f"Saved frames and animations to {out}")


def ideal_timesteps(scenario: Scenario, agent: int, speed: float) -> int:
    """Fewest planner timesteps for an agent to reach the goal, driving at the road's speed limit throughout"""
    return math.ceil((scenario.goal_distance + agent * scenario.spacing) / speed)


def summarize(
    result: EpisodeResult, metrics: list[AgentMetrics], scenario: Scenario, speed: float
) -> dict:
    """Episode-level outcome; the episode ends at the first crash, so per-agent outcomes after it are unknown"""
    actions = np.array(result.actions)
    delays = [
        m.timesteps_driving - ideal_timesteps(scenario, i, speed)
        if m.reached_goal
        else None
        for i, m in enumerate(metrics)
    ]
    arrived = [d for d in delays if d is not None]
    all_arrived = len(arrived) == len(metrics)
    last_ideal = ideal_timesteps(scenario, len(metrics) - 1, speed)
    return {
        "success": all(result.reached_goal) and not any(result.crashed),
        "crashed": any(result.crashed),
        "timeout": not all(result.reached_goal) and not any(result.crashed),
        "crashed_agents": " ".join(str(i) for i, c in enumerate(result.crashed) if c),
        "timesteps": len(result.actions),
        "lane_changes_per_agent": float(
            np.isin(actions, LANE_CHANGES).sum(axis=0).mean()
        ),
        "slower_actions_per_agent": float(
            (actions == Action.SLOWER).sum(axis=0).mean()
        ),
        "mean_speed": float(np.mean(result.speeds)),
        "speed_var": float(np.mean([m.speed_var for m in metrics])),
        "accel_var": float(np.mean([m.accel_var for m in metrics])),
        "jerk_var": float(np.mean([m.jerk_var for m in metrics])),
        "delay_per_agent": " ".join("-" if d is None else str(d) for d in delays),
        "distance_per_agent": " ".join(
            "-" if m.reached_goal else f"{m.distance:.1f}" for m in metrics
        ),
        "mean_delay": float(np.mean(arrived)) if arrived else np.nan,
        "fleet_delay": (
            max(m.timesteps_driving for m in metrics) - last_ideal
            if all_arrived
            else np.nan
        ),
    }


def evaluate(
    scenarios: list[Scenario],
    seeds: int,
    road: str | None = None,
    policies: tuple[str, ...] = ("pomcp",),
    formation: bool = False,
) -> list[dict]:
    """road: run every scenario on this road instead of its own"""
    envs: dict[tuple, gym.Env] = {}
    rows = []
    for scenario in scenarios:
        if road is not None:
            scenario = replace(scenario, road=road)
        key = (scenario.road, *scenario.env_config().items())
        if key not in envs:
            envs[key] = make_env(scenario, render_mode=None)
        env = envs[key]
        for seed in range(seeds):
            for policy in policies:
                for share_information in (False, True):
                    result = run_simulation(
                        env,
                        seed,
                        scenario,
                        share_information,
                        calculate_metrics=True,
                        policy=policy,
                        formation=formation,
                    )
                    rows.append(
                        {
                            "scenario": scenario.name,
                            "seed": seed,
                            "policy": policy,
                            "formation": formation,
                            "road": scenario.road,
                            "sharing": share_information,
                            "num_agents": scenario.num_agents,
                            **summarize(
                                result,
                                simulation.episode_metrics[-1],
                                scenario,
                                speed_limit(env.unwrapped),
                            ),
                        }
                    )
        print(f"Finished {scenario.name}", flush=True)
    for env in envs.values():
        env.close()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Sharing vs. no sharing results")
    parser.add_argument(
        "--seed", type=int, default=0, help="Seed of the blockage scenario run"
    )
    parser.add_argument(
        "--out", default="../figures", help="Folder for the frames and animations"
    )
    parser.add_argument("--scenarios", help="Scenario file to compare both modes on")
    parser.add_argument(
        "--seeds", type=int, default=1, help="Seeds to run per scenario"
    )
    parser.add_argument(
        "--road",
        choices=list(ROADS),
        help="Run every scenario on this road instead of its own; the blockage visuals default to straight",
    )
    parser.add_argument(
        "--csv",
        default="results.csv",
        help="Where the outcome of every episode is saved",
    )
    parser.add_argument(
        "--summary", default="summary.csv", help="Where the averages per mode are saved"
    )
    parser.add_argument(
        "--policies",
        nargs="+",
        choices=["pomcp", "rule"],
        default=["pomcp"],
        help="Decision makers to compare",
    )
    parser.add_argument(
        "--formation",
        action="store_true",
        help="Fleet vehicles keep the scenario's spacing, stay in the leader's lane and avoid passing teammates",
    )
    parser.add_argument(
        "--show_beliefs",
        action="store_true",
        help="Draw every agent's belief particles on the saved frames and animations",
    )
    args = parser.parse_args()

    for policy in args.policies:
        save_blockage_visuals(
            args.seed,
            args.out,
            policy,
            args.road or "straight",
            args.formation,
            args.show_beliefs,
        )

    if args.scenarios:
        results = pd.DataFrame(
            evaluate(
                load_scenarios(args.scenarios),
                args.seeds,
                args.road,
                args.policies,
                args.formation,
            )
        )
        results.to_csv(args.csv, index=False)
        by_mode = results.groupby(["road", "policy", "formation", "sharing"])
        summary = by_mode[
            [
                "success",
                "crashed",
                "timeout",
                "lane_changes_per_agent",
                "mean_speed",
                "speed_var",
                "accel_var",
                "jerk_var",
                "mean_delay",
                "fleet_delay",
            ]
        ].mean()
        summary.insert(0, "episodes", by_mode.size())
        summary.to_csv(args.summary)
        print(f"Wrote {args.csv} and {args.summary}")


if __name__ == "__main__":
    main()
