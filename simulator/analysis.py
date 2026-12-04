"""
Tables and figures for sweeps run by sweep.py

    python analysis.py ../results/main ../results/obstacles

writes to <results>/analysis/:
    summary.csv   success, crash and timeout rates, and comfort (speed, acceleration and jerk variance)
    paired.csv    change in each rate from no sharing on the same worlds (scenario, seed, fleet size, policy)
    roles.csv     lead vs. follower crash rate
    episodes.csv, agents.csv   flat raw data
    outcomes, paired, roles    figures, png and pdf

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


def in_order(table: pd.DataFrame) -> pd.DataFrame:
    sets = sorted(set(table["scenario_set"]) - {"all"}) + ["all"]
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


def panels(table: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    return [(s, table[table["scenario_set"] == s]) for s in dict.fromkeys(table["scenario_set"])]


def style(ax: plt.Axes, title: str, labels: list[str]) -> None:
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_title(title, loc="left", fontsize=9)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig: plt.Figure, out: str, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)


def figure(table: pd.DataFrame, columns: int, width: float) -> tuple[plt.Figure, np.ndarray, list]:
    groups = panels(table)
    rows = max(len(p) for _, p in groups)
    fig, axes = plt.subplots(
        len(groups), columns, figsize=(width, (0.3 * rows + 0.5) * len(groups) + 0.4), squeeze=False, sharex="col"
    )
    return fig, axes, groups


def plot_outcomes(summary: pd.DataFrame, out: str) -> None:
    """100% bar per condition: success, timeout, crash"""
    fig, axes, groups = figure(summary, 1, 6)
    for ax, (title, panel) in zip(axes[:, 0], groups):
        y = np.arange(len(panel))
        left = np.zeros(len(panel))
        for outcome in ("success", "timeout", "crashed"):
            widths = panel[outcome].to_numpy()
            ax.barh(y, widths, left=left, height=0.6, color=STATUS[outcome], edgecolor=BACKGROUND, linewidth=2,
                    label=outcome)
            for yi, l, w in zip(y, left, widths):
                if w >= 0.08:
                    ax.text(l + w / 2, yi, f"{w:.0%}", ha="center", va="center", fontsize=7,
                            color=TEXT if outcome == "timeout" else BACKGROUND)
            left += widths
        style(ax, title, list(panel["condition"]))
        ax.grid(False)
    axes[-1, 0].set_xlim(0, 1)
    axes[-1, 0].xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    axes[-1, 0].set_xlabel("Share of episodes")
    axes[0, 0].legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.1), labelcolor=TEXT)
    save(fig, out, "outcomes")


def plot_paired(paired: pd.DataFrame, out: str) -> None:
    """Change in success and crash rate from no sharing on the same worlds"""
    fig, axes, groups = figure(paired, 2, 8)
    for row, (title, panel) in zip(axes, groups):
        for ax, outcome in zip(row, ("success", "crashed")):
            diff = panel[f"{outcome}_diff"].to_numpy() * 100
            ax.axvline(0, color=TEXT_SECONDARY, linewidth=1)
            ax.barh(np.arange(len(panel)), diff, height=0.6, color=SERIES[0])
            style(ax, title, list(panel["condition"]) if ax is row[0] else [""] * len(panel))
    axes[-1, 0].set_xlabel("Success rate minus no sharing (percentage points)")
    axes[-1, 1].set_xlabel("Crash rate minus no sharing (percentage points)")
    save(fig, out, "paired")


def plot_roles(roles: pd.DataFrame, out: str) -> None:
    """Crash rate of the lead and of followers, pooled over scenario files"""
    pooled = roles[roles["scenario_set"] == roles["scenario_set"].iloc[-1]]
    conditions = list(dict.fromkeys(pooled["condition"]))
    fig, ax = plt.subplots(figsize=(5, 0.35 * len(conditions) + 0.9))
    for j, role in enumerate(["lead", "follower"]):
        r = pooled[pooled["role"] == role].set_index("condition").reindex(conditions)
        ax.barh(np.arange(len(conditions)) + (j - 0.5) * 0.36, r["crashed"] * 100, height=0.34, color=SERIES[j],
                label="followers" if role == "follower" else role)
    style(ax, pooled["scenario_set"].iloc[0], conditions)
    ax.set_xlabel("Agents that crashed (%)")
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1.08), labelcolor=TEXT)
    save(fig, out, "roles")


def analyse(results_dir: str) -> None:
    out = os.path.join(results_dir, "analysis")
    os.makedirs(out, exist_ok=True)
    episodes, agents = load(results_dir)
    summary, paired, roles = outcome_summary(episodes), paired_comparison(episodes), role_summary(agents)
    for name, table in [("episodes", episodes), ("agents", agents), ("summary", summary), ("paired", paired), ("roles", roles)]:
        table.to_csv(os.path.join(out, f"{name}.csv"), index=False)
    plot_outcomes(summary, out)
    plot_paired(paired, out)
    plot_roles(roles, out)
    print(f"{results_dir}: {len(episodes)} episodes -> {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tables and figures for sweeps")
    parser.add_argument("results", nargs="+", help="Sweep folders holding results.jsonl")
    for results_dir in parser.parse_args().results:
        analyse(results_dir)


if __name__ == "__main__":
    main()
