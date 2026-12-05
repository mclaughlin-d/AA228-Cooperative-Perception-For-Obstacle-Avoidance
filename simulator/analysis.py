"""
Report tables and figures from the sweeps run by sweep.py

    python analysis.py ../results

reads <results>/{main,delay_magnitude,obstacles,fleet_size}/results.jsonl and writes to <results>/report/:
    <experiment>_table.csv            the report's table: outcome rates and driving metrics per condition
    <experiment>_outcome_change       change in success, crash and timeout rates with information sharing on
    <experiment>_driving_change       change in delay per agent, mean speed and speed variance with sharing on
    curved_road_table.csv             the curved road, quoted in the text
(figures as png and pdf)

Broadcast delay and obstacle class pool the straight and two-way roads; fleet size runs on the straight road.
"""
# NOTE: I generated this code with Claude
# It is purely non-behavioral, used for the purposes of interpreting the results.

import argparse
import json
import os

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

PAIR_KEYS = ["scenario_set", "road", "scenario", "seed", "num_agents", "policy"]
OUTCOMES = ["success", "crashed", "timeout"]
DRIVING = [("mean_delay", "Delay per agent", "s"), ("mean_speed", "Mean speed", "m/s"),
           ("speed_var", "Speed variance", "m²/s²")]
POOLED_ROADS = ["straight", "two-way"]
POOLED = "straight_and_two-way"

ROAD_NAMES = {"straight": "Straight road", "curved": "Curved road", "two-way": "Two-way road",
              POOLED: "Straight and two-way roads"}
OBSTACLE_NAMES = {"static": "Static", "animals": "Animal", "stop_and_go": "Stop-and-go vehicle"}
DELAY_ORDER = ["no sharing", "sharing", *[f"uniform delay {t} s" for t in (1, 2, 4, 6)], "random delay",
               "distance delay"]
FLEET_ORDER = [f"{n} agent{'s' if n > 1 else ''}, {s}" for n in (1, 3, 5, 10) for s in ("no sharing", "sharing")]
CONDITION_NAMES = {
    "no sharing": "Information sharing off",
    "sharing": "Information sharing on",
    "random delay": "Random delay",
    "distance delay": "Distance-based delay",
}

BACKGROUND = "white"
TEXT = "black"
TEXT_SECONDARY = "dimgray"
GRID = "gainsboro"
SERIES = ["royalblue", "darkorange", "mediumpurple"]
STATUS = {"success": "forestgreen", "timeout": "gold", "crashed": "firebrick"}

plt.rcParams.update(
    {
        "figure.facecolor": BACKGROUND,
        "axes.facecolor": BACKGROUND,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT,
        "axes.titlecolor": TEXT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "font.size": 9,
        "legend.frameon": False,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def load(results_dir: str) -> pd.DataFrame:
    """results.jsonl -> one row per episode"""
    episodes = []
    with open(os.path.join(results_dir, "results.jsonl")) as f:
        for line in f:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" in record:
                continue
            base = {k: v for k, v in record.items() if k not in ("episode", "agents", "wall_seconds")}
            episodes.append({**base, **record["episode"]})
    return pd.DataFrame(episodes).drop_duplicates(["condition", *PAIR_KEYS], keep="last")


def pool_roads(episodes: pd.DataFrame) -> pd.DataFrame:
    """Straight and two-way rows under one set per obstacle class, or POOLED for the plain road files"""
    episodes = episodes[episodes["road"].isin(POOLED_ROADS)]
    obstacle = episodes["scenario_set"].str.rsplit("_", n=1).str[0]
    plain = episodes["scenario_set"] == episodes["road"]
    return episodes.assign(scenario_set=obstacle.where(~plain, POOLED))


def summary(episodes: pd.DataFrame, sets: list[str], order: list[str]) -> pd.DataFrame:
    rows = []
    for scenario_set in sets:
        for condition in order:
            g = episodes[(episodes["scenario_set"] == scenario_set) & (episodes["condition"] == condition)]
            if len(g):
                rows.append({"scenario_set": scenario_set, "condition": condition, "episodes": len(g),
                             **{m: g[m].mean() for m in OUTCOMES}, **{m: g[m].mean() for m, _, _ in DRIVING}})
    return pd.DataFrame(rows)


def paired(episodes: pd.DataFrame, sets: list[str], order: list[str]) -> pd.DataFrame:
    """Each sharing condition minus no sharing on the same worlds; driving metrics over pairs where both are defined"""
    base = episodes[~episodes["share_information"]]
    merged = episodes[episodes["share_information"]].merge(base, on=PAIR_KEYS, suffixes=("", "_base"))
    rows = []
    for scenario_set in sets:
        for condition in order:
            g = merged[(merged["scenario_set"] == scenario_set) & (merged["condition"] == condition)]
            if not len(g):
                continue
            row = {"scenario_set": scenario_set, "condition": condition, "pairs": len(g)}
            for m in OUTCOMES:
                row[f"{m}_diff"] = g[m].mean() - g[f"{m}_base"].mean()
            for m, _, _ in DRIVING:
                both = g[[m, f"{m}_base"]].dropna()
                row[f"{m}_diff"] = (both[m] - both[f"{m}_base"]).mean()
            rows.append(row)
    return pd.DataFrame(rows)


def set_label(scenario_set: str) -> str:
    return ROAD_NAMES.get(scenario_set) or OBSTACLE_NAMES[scenario_set]


def condition_label(condition: str) -> str:
    if condition in CONDITION_NAMES:
        return CONDITION_NAMES[condition]
    if condition.startswith("uniform delay "):
        return f"Fixed delay, {condition.removeprefix('uniform delay ')}"
    agents, _, sharing = condition.partition(", ")
    return f"{agents}, {CONDITION_NAMES[sharing].lower()}"


def change_label(condition: str) -> str:
    """Row label in change figures, where every row is already "information sharing on" """
    if condition == "sharing":
        return "No delay"
    if condition.endswith(", sharing"):
        return condition.removesuffix(", sharing")
    return condition_label(condition)


def row_labels(table: pd.DataFrame) -> list[str]:
    """Conditions when there is one set, else the sets (one condition each)"""
    if table["scenario_set"].nunique() == 1:
        return [change_label(c) for c in table["condition"]]
    return [set_label(s) for s in table["scenario_set"]]


TOP_MARGIN, BOTTOM_MARGIN = 0.9, 0.6  # inches


def figure(rows: int, width: float, title: str, row_height: float, columns: int) -> tuple[plt.Figure, np.ndarray]:
    height = row_height * rows + 0.15 + TOP_MARGIN + BOTTOM_MARGIN
    fig, axes = plt.subplots(1, columns, figsize=(width, height), squeeze=False)
    fig.subplots_adjust(top=1 - TOP_MARGIN / height, bottom=BOTTOM_MARGIN / height, wspace=0.25)
    fig.text(0.0, 1 - 0.1 / height, title, ha="left", va="top", fontsize=11, fontweight="bold")
    return fig, axes[0]


def style(ax: plt.Axes, labels: list[str]) -> None:
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.invert_yaxis()
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def change_bars(ax: plt.Axes, table: pd.DataFrame, series: list[tuple[str, str, str]], scale: float, fmt: str) -> None:
    """One bar per series and row, labelled with its change"""
    y = np.arange(len(table))
    height = 0.8 / len(series)
    for j, (column, label, color) in enumerate(series):
        values = table[column].to_numpy() * scale
        bars = ax.barh(y + (j - (len(series) - 1) / 2) * height, values, height=height * 0.9, color=color, label=label)
        ax.bar_label(bars, labels=[fmt.format(round(v, 1) + 0.0) for v in values], padding=2, fontsize=7, color=TEXT)
    ax.axvline(0, color=TEXT_SECONDARY, linewidth=1)
    ax.margins(x=0.45)


def save(fig: plt.Figure, out: str, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)


def plot_outcome_change(table: pd.DataFrame, out: str, name: str, title: str, basis: str) -> None:
    fig, (ax,) = figure(len(table), 6.5, f"{title}: Change with information sharing on", 0.6, 1)
    series = [(f"{m}_diff", m.capitalize(), STATUS[m]) for m in ("success", "crashed", "timeout")]
    change_bars(ax, table, series, 100, "{:+.0f} pp")
    style(ax, row_labels(table))
    ax.set_xlabel(f"% of simulations with sharing on minus % with sharing off ({basis})")
    ax.legend(ncol=3, loc="lower right", bbox_to_anchor=(1, 1.02), labelcolor=TEXT, fontsize=8)
    save(fig, out, f"{name}_outcome_change")


def plot_driving_change(table: pd.DataFrame, out: str, name: str, title: str, basis: str) -> None:
    fig, axes = figure(len(table), 6.5, f"{title}: Change with information sharing on", 0.3, len(DRIVING))
    for k, (ax, (metric, label, unit)) in enumerate(zip(axes, DRIVING)):
        change_bars(ax, table, [(f"{metric}_diff", label, SERIES[k])], 1, "{:+.1f} s" if unit == "s" else "{:+.1f}")
        style(ax, row_labels(table))
        ax.tick_params(labelleft=k == 0)
        ax.set_xlabel(f"{label} ({unit})")
    fig.text(0.5, 0.0, f"Mean with sharing on minus mean with sharing off ({basis})", ha="center", va="bottom",
             fontsize=9, color=TEXT)
    save(fig, out, f"{name}_driving_change")


def report_table(table: pd.DataFrame) -> pd.DataFrame:
    """Percentages for outcomes, one decimal for driving metrics"""
    out = pd.DataFrame({"Scenario": table["scenario_set"].map(set_label),
                        "Condition": table["condition"].map(condition_label)})
    for m in OUTCOMES:
        out[f"{m.capitalize()} (% of simulations)"] = [f"{v:.0%}" for v in table[m]]
    for m, label, unit in DRIVING:
        out[f"{label} ({unit})"] = [f"{v:.1f}" for v in table[m]]
    return out


def report(results_root: str) -> None:
    out = os.path.join(results_root, "report")
    os.makedirs(out, exist_ok=True)
    main_runs = load(os.path.join(results_root, "main"))
    main_runs = main_runs.assign(condition=main_runs["condition"].replace({"uniform delay": "uniform delay 1 s"}))
    magnitude = load(os.path.join(results_root, "delay_magnitude"))
    magnitude = magnitude[~magnitude["condition"].isin(main_runs["condition"])]
    delay = pd.concat([main_runs, magnitude], ignore_index=True)
    experiments = [
        ("fleet_size", "Fleet size", load(os.path.join(results_root, "fleet_size")), ["straight"], FLEET_ORDER,
         "straight road"),
        ("broadcast_delay", "Information broadcast delay", pool_roads(delay), [POOLED], DELAY_ORDER,
         "straight and two-way roads"),
        ("obstacle_class", "Obstacle class", pool_roads(load(os.path.join(results_root, "obstacles"))),
         list(OBSTACLE_NAMES), ["no sharing", "sharing"], "straight and two-way roads"),
    ]
    for name, title, episodes, sets, order, roads in experiments:
        table = summary(episodes, sets, order)
        report_table(table).to_csv(os.path.join(out, f"{name}_table.csv"), index=False)
        changes = paired(episodes, sets, order)
        basis = f"{changes['pairs'].max()} simulations per bar, {roads}"
        plot_outcome_change(changes, out, name, title, basis)
        plot_driving_change(changes, out, name, title, basis)
    curved = summary(main_runs, ["curved"], ["no sharing", "sharing"])
    report_table(curved).to_csv(os.path.join(out, "curved_road_table.csv"), index=False)
    print(f"report -> {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Report tables and figures from the sweeps")
    parser.add_argument("results", help="Folder holding the main, delay_magnitude, obstacles and fleet_size sweeps")
    report(parser.parse_args().results)


if __name__ == "__main__":
    main()
