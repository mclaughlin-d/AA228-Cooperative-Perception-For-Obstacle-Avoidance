"""
Main experiment: runs every condition of an experiment on every scenario and seed, and saves
the outcome of each episode and agent for analysis.py.

    for road in straight curved two-way; do
        python scenario.py --road $road --count 50 --seed 0 --out ../scenarios/$road.json
    done
    python sweep.py main --scenarios ../scenarios/*.json --seeds 3

Each finished episode is appended to <out>/results.jsonl, so an interrupted sweep resumes
where it stopped, and added conditions or scenarios only run the new episodes.
"""
# NOTE: I generated this code with Claude
# It is purely non-behavioral, used for the purposes of running experiments and interpreting the results.

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import contextlib
import io
import json
import logging
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace

import gymnasium as gym

import simulation
from common import convert_to_delaytype
from generate_results import ideal_timesteps, summarize
from roads import speed_limit
from scenario import Scenario, load_scenarios
from simulation import make_env, run_simulation


@dataclass(frozen=True)
class Condition:
    name: str
    share_information: bool
    delay_type: str = "none"
    uniform_delay_ticks: int = simulation.UNIFORM_DELAY_TICKS
    num_agents: int | None = None  # None keeps the scenario's own
    policy: str = "pomcp"


NO_SHARING = Condition("no sharing", False)
SHARING = Condition("sharing", True)

EXPERIMENTS: dict[str, list[Condition]] = {
    "main": [
        NO_SHARING,
        SHARING,
        Condition("uniform delay", True, "uniform"),
        Condition("random delay", True, "random"),
        Condition("distance delay", True, "distance"),
    ],
    "obstacles": [NO_SHARING, SHARING],
    # 0 and 1 s come from main; the report pairs these with main's no sharing runs
    "delay_magnitude": [Condition(f"uniform delay {t} s", True, "uniform", t) for t in (2, 4, 6)],
    "fleet_size": [
        Condition(f"{n} agent{'s' if n > 1 else ''}, {'sharing' if share else 'no sharing'}", share, num_agents=n)
        for n in (1, 3, 5, 10)
        for share in (False, True)
        if not (share and n == 1)
    ],
}


def job_key(condition: str, scenario_set: str, scenario: str, seed: int) -> str:
    return f"{condition}|{scenario_set}|{scenario}|{seed}"


_envs: dict[str, gym.Env] = {}


def _init_worker() -> None:
    warnings.filterwarnings("ignore")
    logging.basicConfig(level=logging.WARNING)


def _env_for(scenario: Scenario) -> gym.Env:
    """One env per worker per env config, reused across episodes"""
    key = json.dumps({"road": scenario.road, **scenario.env_config()}, sort_keys=True)
    if key not in _envs:
        _envs[key] = make_env(scenario, render_mode=None)
    return _envs[key]


def run_job(condition: Condition, scenario: Scenario, seed: int, scenario_set: str) -> dict:
    """One episode -> one record holding the episode outcome and a row per agent"""
    if condition.num_agents is not None:
        scenario = replace(scenario, num_agents=condition.num_agents)
    record = {
        **asdict(condition),
        "condition": condition.name,
        "num_agents": scenario.num_agents,
        "scenario_set": scenario_set,
        "road": scenario.road,
        "scenario": scenario.name,
        "seed": seed,
    }
    del record["name"]
    start = time.perf_counter()
    try:
        env = _env_for(scenario)
        simulation.UNIFORM_DELAY_TICKS = condition.uniform_delay_ticks
        with contextlib.redirect_stdout(io.StringIO()):
            result = run_simulation(
                env,
                seed,
                scenario,
                share_information=condition.share_information,
                delay_type=convert_to_delaytype(condition.delay_type),
                calculate_metrics=True,
                policy=condition.policy,
            )
        metrics = simulation.episode_metrics.pop()
        speed = speed_limit(env.unwrapped)
        record["episode"] = summarize(result, metrics, scenario, speed)
        record["agents"] = []
        for i, m in enumerate(metrics):
            ideal = ideal_timesteps(scenario, i, speed)
            record["agents"].append(
                {
                    "agent": i,
                    "role": "lead" if i == 0 else "follower",
                    **asdict(m),
                    "ideal_timesteps": ideal,
                    "delay": m.timesteps_driving - ideal if m.reached_goal else None,
                }
            )
    except Exception:
        record["error"] = traceback.format_exc()
    record["wall_seconds"] = round(time.perf_counter() - start, 2)
    return record


def read_done_keys(path: str) -> set[str]:
    """Keys of episodes that finished without error; a partly written last line is ignored"""
    done = set()
    if not os.path.exists(path):
        return done
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" not in r:
                done.add(job_key(r["condition"], r["scenario_set"], r["scenario"], r["seed"]))
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description="Runs an experiment's conditions over scenarios and seeds")
    parser.add_argument("experiment", choices=list(EXPERIMENTS))
    parser.add_argument("--scenarios", nargs="+", required=True, help="Scenario files from scenario.py")
    parser.add_argument("--seeds", type=int, default=3, help="Seeds per scenario and condition")
    parser.add_argument("--out", help="Folder for results.jsonl (default: ../results/<experiment>)")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="Parallel processes; 1 runs inline")
    args = parser.parse_args()

    out = args.out or os.path.join("..", "results", args.experiment)
    os.makedirs(out, exist_ok=True)
    results_path = os.path.join(out, "results.jsonl")
    conditions = EXPERIMENTS[args.experiment]
    scenarios = [
        (os.path.splitext(os.path.basename(path))[0], s) for path in args.scenarios for s in load_scenarios(path)
    ]
    done = read_done_keys(results_path)
    jobs = [
        (c, s, seed, scenario_set)
        for scenario_set, s in scenarios
        for seed in range(args.seeds)
        for c in conditions
        if job_key(c.name, scenario_set, s.name, seed) not in done
    ]
    print(f"{len(conditions)} conditions x {len(scenarios)} scenarios x {args.seeds} seeds: "
          f"{len(done)} done, {len(jobs)} to run")

    start = time.perf_counter()
    errors = 0
    with open(results_path, "a") as results:

        def save(record: dict, finished: int) -> None:
            nonlocal errors
            results.write(json.dumps(record, default=float) + "\n")
            results.flush()
            if "error" in record:
                errors += 1
                print(f"\nERROR {record['condition']} {record['scenario']} seed {record['seed']}\n{record['error']}")
            eta = (time.perf_counter() - start) / finished * (len(jobs) - finished)
            print(f"\r{finished}/{len(jobs)} episodes, {errors} errors, ETA {eta / 60:.0f} min", end="", flush=True)

        if args.workers == 1:
            _init_worker()
            for n, job in enumerate(jobs, 1):
                save(run_job(*job), n)
        else:
            with ProcessPoolExecutor(args.workers, initializer=_init_worker) as pool:
                futures = [pool.submit(run_job, *job) for job in jobs]
                for n, future in enumerate(as_completed(futures), 1):
                    save(future.result(), n)
    print(f"\nWrote {results_path}")


if __name__ == "__main__":
    main()
