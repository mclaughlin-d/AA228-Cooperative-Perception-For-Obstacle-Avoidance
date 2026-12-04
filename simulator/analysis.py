"""
Tables and figures for sweeps run by sweep.py

    python analysis.py ../results/main ../results/obstacles

writes to <results>/analysis/:
    summary.csv   success, crash and timeout rates, and comfort (speed, acceleration and jerk variance)
    paired.csv    change in each rate from no sharing on the same worlds (scenario, seed, fleet size, policy)
    roles.csv     lead vs. follower crash rate
    roles_paired.csv   change in lead and follower crash rate from no sharing
    episodes.csv, agents.csv   flat raw data
    <figure>_outcomes, <figure>_crashed_agents_by_role                 rates per condition
    <figure>_outcome_change, <figure>_crashed_agents_change            change with information sharing on
    (figures as png and pdf, labelled as in the report)

Tables are split by scenario file, plus "all" pooling every file.
"""
# NOTE: I generated this code with Claude
# It is purely non-behavioral, used for the purposes of interpreting the results.

import argparse
import json
import os

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from sweep import EXPERIMENTS

PAIR_KEYS = ["scenario_set", "scenario", "seed", "num_agents", "policy"]
OUTCOMES = ["success", "crashed", "timeout"]
COMFORT = ["speed_var", "accel_var", "jerk_var"]
ORDER = list(dict.fromkeys(c.name for conditions in EXPERIMENTS.values() for c in conditions))

BACKGROUND = "white"
TEXT = "black"
TEXT_SECONDARY = "dimgray"
GRID = "gainsboro"
SERIES = ["royalblue", "darkorange", "seagreen"]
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


def load(results_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """results.jsonl -> (one row per episode, one row per agent)"""
    episodes, agents = [], []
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
            agents += [{**base, **a} for a in record["agents"]]
    episodes_df = pd.DataFrame(episodes).drop_duplicates(["condition", *PAIR_KEYS], keep="last")
    agents_df = pd.DataFrame(agents).drop_duplicates(["condition", *PAIR_KEYS, "agent"], keep="last")
    return episodes_df, agents_df


def with_all(df: pd.DataFrame) -> pd.DataFrame:
    """Adds a copy of every row under scenario_set "all" when there are several scenario files"""
    if df["scenario_set"].nunique() == 1:
        return df
    return pd.concat([df, df.assign(scenario_set="all")], ignore_index=True)


SET_ORDER = ["static", "animals", "stop_and_go", "mixed", "straight", "curved", "two-way"]


def set_rank(scenario_set: str) -> tuple:
    """Obstacle classes and roads in the order the report lists them"""
    parts = [scenario_set] if scenario_set in SET_ORDER else scenario_set.rsplit("_", 1)
    return (*[SET_ORDER.index(p) if p in SET_ORDER else len(SET_ORDER) for p in parts], scenario_set)


def in_order(table: pd.DataFrame) -> pd.DataFrame:
    sets = sorted(set(table["scenario_set"]) - {"all"}, key=set_rank) + ["all"]
    conditions = ORDER + sorted(set(table["condition"]) - set(ORDER))
    rank = table["scenario_set"].map(sets.index) * len(conditions) + table["condition"].map(conditions.index)
    return table.assign(_rank=rank).sort_values("_rank", kind="stable").drop(columns="_rank").reset_index(drop=True)


def outcome_summary(episodes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (scenario_set, condition), g in with_all(episodes).groupby(["scenario_set", "condition"]):
        crashes = g.loc[g["crashed"], "crashed_agents"].astype(str).str.split().str.len()
        rows.append(
            {
                "scenario_set": scenario_set,
                "condition": condition,
                "episodes": len(g),
                **{outcome: g[outcome].mean() for outcome in OUTCOMES},
                "multi_agent_crash_share": (crashes > 1).mean() if len(crashes) else np.nan,
                "lane_changes_per_agent": g["lane_changes_per_agent"].mean(),
                "slower_actions_per_agent": g["slower_actions_per_agent"].mean(),
                **{m: g[m].mean() for m in COMFORT if m in g},
            }
        )
    return in_order(pd.DataFrame(rows))


def paired_comparison(episodes: pd.DataFrame) -> pd.DataFrame:
    """Each sharing condition minus no sharing, on the same worlds"""
    base = episodes[~episodes["share_information"]]
    merged = episodes[episodes["share_information"]].merge(base, on=PAIR_KEYS, suffixes=("", "_base"))
    rows = []
    for (scenario_set, condition), g in with_all(merged).groupby(["scenario_set", "condition"]):
        row = {
            "scenario_set": scenario_set,
            "condition": condition,
            "baseline": g["condition_base"].iloc[0],
            "pairs": len(g),
        }
        for outcome in OUTCOMES:
            row[f"{outcome}_diff"] = g[outcome].mean() - g[f"{outcome}_base"].mean()
        rows.append(row)
    return in_order(pd.DataFrame(rows))


def role_comparison(agents: pd.DataFrame) -> pd.DataFrame:
    """Change in each role's crash rate from no sharing, on the same worlds and agents"""
    base = agents[~agents["share_information"]]
    merged = agents[agents["share_information"]].merge(base, on=[*PAIR_KEYS, "agent"], suffixes=("", "_base"))
    rows = []
    for (scenario_set, condition, role), g in with_all(merged).groupby(["scenario_set", "condition", "role"]):
        rows.append(
            {
                "scenario_set": scenario_set,
                "condition": condition,
                "role": role,
                "agents": len(g),
                "crashed_diff": g["crashed"].mean() - g["crashed_base"].mean(),
            }
        )
    return in_order(pd.DataFrame(rows))


def role_summary(agents: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (scenario_set, condition, role), g in with_all(agents).groupby(["scenario_set", "condition", "role"]):
        rows.append(
            {
                "scenario_set": scenario_set,
                "condition": condition,
                "role": role,
                "agents": len(g),
                "crashed": g["crashed"].mean(),
                "reached_goal": g["reached_goal"].mean(),
            }
        )
    return in_order(pd.DataFrame(rows))


FIGURES = {
    "main": [
        ("road_geometry", "Road geometry", ["no sharing", "sharing"]),
        ("broadcast_delay", "Information broadcast delay",
         ["no sharing", "sharing", "uniform delay", "random delay", "distance delay"]),
    ],
    "fleet_size": [("fleet_size", "Fleet size", None)],
    "delay_magnitude": [("fixed_delay_value", "Fixed broadcast delay value", None)],
    "obstacles": [("obstacle_class", "Obstacle class", None)],
}
ROAD_NAMES = {"straight": "Straight road", "curved": "Curved road", "two-way": "Two-way road"}
OBSTACLE_NAMES = {"static": "Static", "animals": "Animal", "stop_and_go": "Stop-and-go vehicle"}
CONDITION_NAMES = {
    "no sharing": "Information sharing off",
    "sharing": "Information sharing on",
    "uniform delay": "Fixed delay",
    "random delay": "Random delay",
    "distance delay": "Distance-based delay",
}


def set_label(scenario_set: str) -> str | None:
    """Panel title for a road or an obstacle class and road; None for sets the report doesn't define"""
    if scenario_set in ROAD_NAMES:
        return ROAD_NAMES[scenario_set]
    obstacle, _, road = scenario_set.rpartition("_")
    if obstacle not in OBSTACLE_NAMES or road not in ROAD_NAMES:
        return None
    return f"{OBSTACLE_NAMES[obstacle]}, {ROAD_NAMES[road].lower()}"


def condition_label(condition: str) -> str:
    if condition in CONDITION_NAMES:
        return CONDITION_NAMES[condition]
    if condition.startswith("uniform delay "):
        return f"Fixed delay, {condition.removeprefix('uniform delay ')}"
    agents, _, sharing = condition.partition(", ")
    return f"{agents}, {CONDITION_NAMES.get(sharing, sharing).lower()}"


def change_label(condition: str) -> str:
    """Row label in change figures, where every row is already "information sharing on" """
    if condition == "sharing":
        return "No delay"
    if condition.endswith(", sharing"):
        return condition.removesuffix(", sharing")
    return condition_label(condition)


def change_panels(table: pd.DataFrame) -> list[tuple[str, pd.DataFrame, list[str]]]:
    """One panel with a row per road or obstacle class when each has a single condition, else a panel each"""
    if table.groupby("scenario_set")["condition"].nunique().max() == 1:
        return [("", table, [set_label(s) for s in table["scenario_set"]])]
    return [
        (set_label(s), table[table["scenario_set"] == s],
         [change_label(c) for c in table.loc[table["scenario_set"] == s, "condition"]])
        for s in dict.fromkeys(table["scenario_set"])
    ]


def panels(table: pd.DataFrame) -> list[tuple[str, pd.DataFrame, list[str]]]:
    return [
        (set_label(s), table[table["scenario_set"] == s],
         [condition_label(c) for c in table.loc[table["scenario_set"] == s, "condition"]])
        for s in dict.fromkeys(table["scenario_set"])
    ]


def style(ax: plt.Axes, title: str, labels: list[str]) -> None:
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_title(title, loc="left", fontsize=9, fontweight="bold")
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


TOP_MARGIN, BOTTOM_MARGIN, PANEL_GAP = 0.9, 0.6, 0.55  # inches


def save(fig: plt.Figure, out: str, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)


def figure(table: pd.DataFrame, width: float, title: str, grouping=panels, row_height: float = 0.3) -> tuple[plt.Figure, np.ndarray, list]:
    groups = grouping(table)
    panel_height = row_height * max(len(rows) for _, rows, _ in groups) + 0.15
    height = len(groups) * panel_height + (len(groups) - 1) * PANEL_GAP + TOP_MARGIN + BOTTOM_MARGIN
    fig, axes = plt.subplots(len(groups), 1, figsize=(width, height), squeeze=False, sharex="col")
    fig.subplots_adjust(top=1 - TOP_MARGIN / height, bottom=BOTTOM_MARGIN / height, hspace=PANEL_GAP / panel_height)
    fig.text(0.0, 1 - 0.1 / height, title, ha="left", va="top", fontsize=11, fontweight="bold")
    return fig, axes[:, 0], groups


def plot_outcomes(summary: pd.DataFrame, out: str, name: str, title: str, basis: str) -> None:
    """100% bar per condition: success, timeout, crashed"""
    fig, axes, groups = figure(summary, 6.5, f"{title}: Simulation outcomes")
    for ax, (panel_title, panel, labels) in zip(axes, groups):
        y = np.arange(len(panel))
        left = np.zeros(len(panel))
        for outcome, label in (("success", "Success"), ("timeout", "Timeout"), ("crashed", "Crashed")):
            widths = panel[outcome].to_numpy()
            ax.barh(y, widths, left=left, height=0.6, color=STATUS[outcome], edgecolor=BACKGROUND, linewidth=2,
                    label=label)
            for yi, l, w in zip(y, left, widths):
                if w >= 0.08:
                    ax.text(l + w / 2, yi, f"{w:.0%}", ha="center", va="center", fontsize=7,
                            color=TEXT if outcome == "timeout" else BACKGROUND)
            left += widths
        style(ax, panel_title, labels)
        ax.grid(False)
    axes[-1].set_xlim(0, 1)
    axes[-1].xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    axes[-1].set_xlabel(f"% of simulations ({basis})")
    axes[0].legend(ncol=3, loc="lower right", bbox_to_anchor=(1, 1.02), labelcolor=TEXT, fontsize=8)
    save(fig, out, f"{name}_outcomes")


def plot_roles(roles: pd.DataFrame, out: str, name: str, title: str, basis: str) -> None:
    """Share of crashed agents among lead vehicles and among follower vehicles"""
    wide = roles.pivot_table(index=["scenario_set", "condition"], columns="role", values="crashed", sort=False)
    wide = in_order(wide.reset_index())
    fig, axes, groups = figure(wide, 6.5, f"{title}: Crashed agents by role")
    for ax, (panel_title, panel, labels) in zip(axes, groups):
        y = np.arange(len(panel))
        for j, (role, label) in enumerate((("lead", "Lead vehicle"), ("follower", "Follower vehicles"))):
            values = panel[role].to_numpy() * 100 if role in panel else np.full(len(panel), np.nan)
            bars = ax.barh(y + (j - 0.5) * 0.36, np.nan_to_num(values), height=0.34, color=SERIES[j], label=label)
            ax.bar_label(bars, labels=["" if np.isnan(v) else f"{v:.0f}%" for v in values], padding=2, fontsize=7,
                         color=TEXT)
        style(ax, panel_title, labels)
    axes[-1].set_xlabel(f"% of agents that crashed ({basis})")
    axes[-1].margins(x=0.08)
    axes[0].legend(ncol=2, loc="lower right", bbox_to_anchor=(1, 1.02), labelcolor=TEXT, fontsize=8)
    save(fig, out, f"{name}_crashed_agents_by_role")


def grouped_change_bars(ax: plt.Axes, panel: pd.DataFrame, series: list[tuple[str, str, str]]) -> None:
    """One bar per series and row, labelled with its change in percentage points"""
    y = np.arange(len(panel))
    height = 0.8 / len(series)
    for j, (column, label, color) in enumerate(series):
        values = panel[column].to_numpy() * 100
        bars = ax.barh(y + (j - (len(series) - 1) / 2) * height, values, height=height * 0.9, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v:+.0f} pp" for v in values], padding=2, fontsize=7, color=TEXT)
    ax.axvline(0, color=TEXT_SECONDARY, linewidth=1)
    ax.margins(x=0.15)


def plot_outcome_change(paired: pd.DataFrame, out: str, name: str, title: str, basis: str) -> None:
    fig, axes, groups = figure(paired, 6.5, f"{title}: Change with information sharing on", change_panels, 0.6)
    series = [("success_diff", "Success", STATUS["success"]), ("crashed_diff", "Crashed", STATUS["crashed"]),
              ("timeout_diff", "Timeout", STATUS["timeout"])]
    for ax, (panel_title, panel, labels) in zip(axes, groups):
        grouped_change_bars(ax, panel, series)
        style(ax, panel_title, labels)
    axes[-1].set_xlabel(f"% of simulations with sharing on minus % with sharing off ({basis})")
    axes[0].legend(ncol=3, loc="lower right", bbox_to_anchor=(1, 1.02), labelcolor=TEXT, fontsize=8)
    save(fig, out, f"{name}_outcome_change")


def plot_role_change(role_paired: pd.DataFrame, out: str, name: str, title: str, basis: str) -> None:
    wide = role_paired.pivot_table(index=["scenario_set", "condition"], columns="role", values="crashed_diff", sort=False)
    wide = in_order(wide.reset_index())
    fig, axes, groups = figure(wide, 6.5, f"{title}: Change in crashed agents with information sharing on",
                               change_panels, 0.45)
    series = [("lead", "Lead vehicle", SERIES[0]), ("follower", "Follower vehicles", SERIES[1])]
    for ax, (panel_title, panel, labels) in zip(axes, groups):
        grouped_change_bars(ax, panel, [s for s in series if s[0] in panel])
        style(ax, panel_title, labels)
    axes[-1].set_xlabel(f"% of agents that crashed with sharing on minus with sharing off ({basis})")
    axes[0].legend(ncol=2, loc="lower right", bbox_to_anchor=(1, 1.02), labelcolor=TEXT, fontsize=8)
    save(fig, out, f"{name}_crashed_agents_change")


def report_rows(table: pd.DataFrame, conditions: list[str] | None) -> pd.DataFrame:
    """Rows the report defines: named roads and obstacle classes, no pooled rows, the figure's conditions"""
    keep = table["scenario_set"].map(set_label).notna()
    if conditions is not None:
        keep &= table["condition"].isin(conditions)
    return table[keep]


def analyse(results_dir: str) -> None:
    out = os.path.join(results_dir, "analysis")
    os.makedirs(out, exist_ok=True)
    episodes, agents = load(results_dir)
    summary, paired, roles = outcome_summary(episodes), paired_comparison(episodes), role_summary(agents)
    role_paired = role_comparison(agents)
    for name, table in [("episodes", episodes), ("agents", agents), ("summary", summary), ("paired", paired),
                        ("roles", roles), ("roles_paired", role_paired)]:
        table.to_csv(os.path.join(out, f"{name}.csv"), index=False)
    sweep = os.path.basename(os.path.normpath(results_dir))
    scenarios = episodes.groupby("scenario_set")["scenario"].nunique().max()
    basis = f"{scenarios} scenarios \u00d7 {episodes['seed'].nunique()} seeds per bar"
    for name, title, conditions in FIGURES.get(sweep, [(sweep, sweep, None)]):
        plot_outcomes(report_rows(summary, conditions), out, name, title, basis)
        plot_roles(report_rows(roles, conditions), out, name, title, basis)
        plot_outcome_change(report_rows(paired, conditions), out, name, title, basis)
        plot_role_change(report_rows(role_paired, conditions), out, name, title, basis)
    print(f"{results_dir}: {len(episodes)} episodes -> {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tables and figures for sweeps")
    parser.add_argument("results", nargs="+", help="Sweep folders holding results.jsonl")
    for results_dir in parser.parse_args().results:
        analyse(results_dir)


if __name__ == "__main__":
    main()
