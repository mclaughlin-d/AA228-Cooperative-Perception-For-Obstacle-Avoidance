"""
Main experiment: runs every condition of a grid on every scenario and seed, and saves the
raw outcome of each episode and agent for analysis.py.

    for road in straight curved two-way; do
        python scenario.py --road $road --count 50 --seed 0 --out ../scenarios/$road.json
    done
    python sweep.py --scenarios ../scenarios/*.json --seeds 3 --grid main --out ../results/main

A condition is a set of run_simulation keyword arguments, Scenario field overrides
(scenario.<field>) and module constants (<module>.<constant>). Grids are presets in GRIDS,
or a JSON file mapping each of these to the values to sweep. Each finished episode is appended
to results.jsonl, so an interrupted sweep resumes where it stopped and a grown grid or
scenario set only runs the new episodes.
"""
# NOTE: I generated this code with Claude
# It is purely non-behavioral, used for the purposes of running experiments and interpreting the results.

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import contextlib
import hashlib
import importlib
import inspect
import io
import itertools
import json
import logging
import subprocess
import sys
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, fields, replace
from datetime import datetime
from typing import Any, Callable

import gymnasium as gym

import simulation
from common import convert_to_delaytype
from generate_results import ideal_timesteps, summarize
from roads import speed_limit
from scenario import Scenario, load_scenarios
from simulation import make_env, run_simulation

Condition = dict[str, Any]

DELAY_TYPES = ["none", "uniform", "random", "distance"]

SCENARIO_PREFIX = "scenario."

DELAY_CONSTANTS = {
    "simulation.UNIFORM_DELAY_TICKS": "uniform",
    "simulation.MAX_RANDOM_DELAY_TICKS": "random",
    "simulation.METERS_PER_DELAY_TICK": "distance",
}

GRIDS: dict[str, dict[str, list]] = {
    "main": {"share_information": [False, True], "delay_type": DELAY_TYPES},
    "sharing": {"share_information": [False, True]},
    "delay_magnitude": {
        "share_information": [False, True],
        "delay_type": ["none", "uniform"],
        "simulation.UNIFORM_DELAY_TICKS": [1, 2, 3, 4, 6],
    },
    "fleet_size": {"share_information": [False, True], "scenario.num_agents": [1, 3, 5, 10]},
    "traffic": {"share_information": [False, True], "scenario.num_traffic_vehicles": [0, 10]},
}

CONVERTERS: dict[str, Callable[[Any], Any]] = {"delay_type": convert_to_delaytype}

FIXED_ARGS = {"calculate_metrics": True}


def is_valid(condition: Condition, grid: dict[str, list]) -> bool:
    """Drops combinations that are duplicates of another condition"""
    sharing = condition.get("share_information", False)
    delay_type = condition.get("delay_type", "none") if sharing else "none"
    if not sharing and condition.get("delay_type", "none") != "none":
        return False
    for key, used_by in DELAY_CONSTANTS.items():
        if key in condition and delay_type != used_by and condition[key] != grid[key][0]:
            return False
    if sharing and condition.get(f"{SCENARIO_PREFIX}num_agents", 2) == 1:
        return False
    return True


def expand_grid(grid: dict[str, list]) -> list[Condition]:
    names = list(grid)
    conditions = [dict(zip(names, values)) for values in itertools.product(*grid.values())]
    return [c for c in conditions if is_valid(c, grid)]


def split_condition(condition: Condition) -> tuple[dict, dict, dict]:
    """-> (run_simulation arguments, Scenario field overrides, module constant overrides)"""
    run_args, scenario_args, constants = {}, {}, {}
    for key, value in condition.items():
        if key.startswith(SCENARIO_PREFIX):
            scenario_args[key.removeprefix(SCENARIO_PREFIX)] = value
        elif "." in key:
            constants[key] = value
        else:
            run_args[key] = CONVERTERS.get(key, lambda v: v)(value)
    return run_args, scenario_args, constants


def check_grid(grid: dict[str, list]) -> None:
    """
    Fails before any work starts if the grid names something that doesn't exist. Keys are
    run_simulation arguments, scenario.<Scenario field>, or <module>.<constant>.
    """
    run_args, scenario_args, constants = split_condition({k: v[0] for k, v in grid.items()})
    accepted = set(inspect.signature(run_simulation).parameters)
    if unknown := set(run_args) - accepted:
        raise ValueError(f"run_simulation has no argument(s) {sorted(unknown)}; it takes {sorted(accepted)}")
    scenario_fields = {f.name for f in fields(Scenario)}
    if unknown := set(scenario_args) - scenario_fields:
        raise ValueError(f"Scenario has no field(s) {sorted(unknown)}; it has {sorted(scenario_fields)}")
    for key in constants:
        module, name = key.rsplit(".", 1)
        if not hasattr(importlib.import_module(module), name):
            raise ValueError(f"{module} has no constant {name}")


@contextlib.contextmanager
def patched_constants(constants: dict[str, Any]):
    """Sets module constants for one episode and restores them afterwards"""
    saved = []
    try:
        for key, value in constants.items():
            module, name = key.rsplit(".", 1)
            target = importlib.import_module(module)
            saved.append((target, name, getattr(target, name)))
            setattr(target, name, value)
        yield
    finally:
        for target, name, value in reversed(saved):
            setattr(target, name, value)


def load_grid(name_or_path: str) -> dict[str, list]:
    if name_or_path in GRIDS:
        return GRIDS[name_or_path]
    with open(name_or_path) as f:
        return json.load(f)


def job_key(condition: Condition, scenario: Scenario, seed: int) -> str:
    return json.dumps(
        {"condition": condition, "road": scenario.road, "scenario": scenario.name, "seed": seed},
        sort_keys=True,
    )


def git_state() -> dict:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}


def file_hash(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:12]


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


def run_job(condition: Condition, scenario: Scenario, seed: int, scenario_set: str, provenance: dict) -> dict:
    """One episode -> one record holding the episode outcome and a row per agent"""
    key = job_key(condition, scenario, seed)
    run_args, scenario_args, constants = split_condition(condition)
    scenario = replace(scenario, **scenario_args)
    record = {
        "key": key,
        **condition,
        "road": scenario.road,
        "scenario": scenario.name,
        "scenario_set": scenario_set,
        "seed": seed,
        "num_agents": scenario.num_agents,
        **provenance,
    }
    start = time.perf_counter()
    try:
        env = _env_for(scenario)
        with contextlib.redirect_stdout(io.StringIO()), patched_constants(constants):
            result = run_simulation(env, seed, scenario, **FIXED_ARGS, **run_args)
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
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" not in record:
                done.add(record["key"])
    return done


def write_meta(out: str, entry: dict) -> None:
    """meta.json keeps one entry per invocation, so mixed-commit results can be traced"""
    path = os.path.join(out, "meta.json")
    runs = []
    if os.path.exists(path):
        with open(path) as f:
            runs = json.load(f)
    runs.append(entry)
    with open(path, "w") as f:
        json.dump(runs, f, indent=1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Runs the experiment grid over scenarios and seeds")
    parser.add_argument("--scenarios", nargs="+", required=True, help="Scenario files from scenario.py")
    parser.add_argument("--seeds", type=int, default=3, help="Seeds per scenario and condition")
    parser.add_argument("--grid", default="main", help=f"Preset ({', '.join(GRIDS)}) or JSON file")
    parser.add_argument("--out", default="../results/main", help="Folder for results.jsonl and meta.json")
    parser.add_argument("--workers", type=int, default=os.cpu_count(), help="Parallel processes; 1 runs inline")
    parser.add_argument("--limit", type=int, help="Run at most this many episodes, for quick checks")
    args = parser.parse_args()

    grid = load_grid(args.grid)
    check_grid(grid)
    conditions = expand_grid(grid)
    scenarios = [
        (os.path.splitext(os.path.basename(path))[0], s) for path in args.scenarios for s in load_scenarios(path)
    ]

    os.makedirs(args.out, exist_ok=True)
    results_path = os.path.join(args.out, "results.jsonl")
    provenance = git_state()
    if provenance["dirty"]:
        print("WARNING: uncommitted changes; results are tagged with the last commit only", file=sys.stderr)

    done = read_done_keys(results_path)
    jobs = [
        (c, s, seed, scenario_set)
        for scenario_set, s in scenarios
        for seed in range(args.seeds)
        for c in conditions
        if job_key(c, s, seed) not in done
    ][: args.limit]

    write_meta(
        args.out,
        {
            "started": datetime.now().isoformat(timespec="seconds"),
            "argv": sys.argv,
            "grid": grid,
            "conditions": len(conditions),
            "scenario_files": {p: file_hash(p) for p in args.scenarios},
            "already_done": len(done),
            "queued": len(jobs),
            **provenance,
        },
    )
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
                print(f"ERROR {record['key']}\n{record['error']}", file=sys.stderr)
            elapsed = time.perf_counter() - start
            eta = elapsed / finished * (len(jobs) - finished)
            print(f"\r{finished}/{len(jobs)} episodes, {errors} errors, ETA {eta / 60:.0f} min", end="", flush=True)

        if args.workers == 1:
            _init_worker()
            for n, job in enumerate(jobs, 1):
                save(run_job(*job, provenance), n)
        else:
            with ProcessPoolExecutor(args.workers, initializer=_init_worker) as pool:
                futures = [pool.submit(run_job, *job, provenance) for job in jobs]
                for n, future in enumerate(as_completed(futures), 1):
                    save(future.result(), n)
    print(f"\nWrote {results_path}")


if __name__ == "__main__":
    main()
