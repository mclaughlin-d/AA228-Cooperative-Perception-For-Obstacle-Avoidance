"""
Analyses the episodes saved by sweep.py: outcome rates per condition, sharing's effect on
the same worlds (paired by road, scenario and seed), and lead vs. follower delay.

    python analysis.py --results ../results/main --out ../results/main/analysis

Conditions are read from the records, so new grid arguments need no changes here. The
baseline is given as argument=value pairs; every other condition is compared with it on
the same worlds, holding fixed every argument the baseline itself varies in (fleet size,
policy, ...), or the arguments given with --pair-within.
"""
# NOTE: I generated this code with Claude
# It is purely non-behavioral, used for the purposes of interpreting the results.

import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

WORLD = ["road", "scenario", "seed"]

DELAY_CONSTANTS = {
    "simulation.UNIFORM_DELAY_TICKS": ("uniform", "s"),
    "simulation.MAX_RANDOM_DELAY_TICKS": ("random", "s max"),
    "simulation.METERS_PER_DELAY_TICK": ("distance", "m per s"),
}

SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894"]
STATUS = {"success": "#0aac23", "timeout": "#fbb315", "crashed": "#dc3c3d"}

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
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


def load(results_dir: str, commit: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame, list[str], dict[str, list]]:
    """results.jsonl -> (one row per episode, one row per agent, condition column names, grid value order)"""
    episodes, agents, condition_keys = [], [], []
    errors = 0
    with open(os.path.join(results_dir, "results.jsonl")) as f:
        for line in f:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" in record:
                errors += 1
                continue
            if commit and not record["commit"].startswith(commit):
                continue
            condition = json.loads(record["key"])["condition"]
            condition_keys += [k for k in condition if k not in condition_keys]
            base = {k: record[k] for k in [*condition, *WORLD, "num_agents", "commit", "dirty"]}
            base["scenario_set"] = record.get("scenario_set", "")
            episodes.append({**base, **record["episode"]})
            agents += [{**base, **a} for a in record["agents"]]
    episodes_df, agents_df = pd.DataFrame(episodes), pd.DataFrame(agents)
    if errors:
        print(f"WARNING: skipped {errors} errored episodes", file=sys.stderr)
    if episodes_df["commit"].nunique() > 1 or episodes_df["dirty"].any():
        print(
            "WARNING: results come from several commits or uncommitted code; "
            f"pass --commit to keep one: {sorted(episodes_df['commit'].str[:8].unique())}",
            file=sys.stderr,
        )
    episodes_df = episodes_df.drop_duplicates([*condition_keys, *WORLD], keep="last")
    agents_df = agents_df.drop_duplicates([*condition_keys, *WORLD, "agent"], keep="last")
    grid = grid_order(results_dir)
    condition_keys = sorted(condition_keys, key=lambda k: list(grid).index(k) if k in grid else len(grid))
    for df in (episodes_df, agents_df):
        df["condition"] = condition_labels(df, condition_keys)
    return episodes_df, agents_df, condition_keys, grid


def condition_labels(df: pd.DataFrame, condition_keys: list[str]) -> pd.Series:
    """Readable label from the condition arguments that vary in this dataset"""
    varying = [k for k in condition_keys if df[k].nunique() > 1]

    def label(row: pd.Series) -> str:
        parts = []
        for k in varying:
            v = row[k]
            if k == "share_information":
                parts.append("sharing" if v else "no sharing")
            elif k == "delay_type":
                if row.get("share_information", True):
                    magnitude = next(
                        (f" {row[c]} {unit}" for c, (used_by, unit) in DELAY_CONSTANTS.items() if c in varying and used_by == v),
                        "",
                    )
                    parts.append(f"{v} delay{magnitude}" if v != "none" else "no delay")
            elif k in DELAY_CONSTANTS:
                continue
            elif k == "scenario.num_agents":
                parts.append(f"{v} agent{'s' if v != 1 else ''}")
            elif k == "scenario.num_traffic_vehicles":
                parts.append(f"{v} traffic vehicles")
            elif k.startswith("scenario."):
                parts.append(f"{k.removeprefix('scenario.')}={v}")
            else:
                parts.append(f"{k}={v}")
        return ", ".join(parts) or "all"

    return df.apply(label, axis=1)


def grid_order(results_dir: str) -> dict[str, list]:
    """Each argument's values in the order the sweep grids listed them"""
    path = os.path.join(results_dir, "meta.json")
    order: dict[str, list] = {}
    if os.path.exists(path):
        with open(path) as f:
            for run in json.load(f):
                for k, values in run["grid"].items():
                    order.setdefault(k, [])
                    order[k] += [v for v in values if v not in order[k]]
    return order


def condition_order(df: pd.DataFrame, condition_keys: list[str], order: dict[str, list]) -> list[str]:
    """Conditions in grid order, so plots and tables agree"""
    def rank(k: str, v) -> int:
        values = order.get(k, [])
        return values.index(v) if v in values else len(values)

    ranks = df[condition_keys].apply(lambda row: tuple(rank(k, row[k]) for k in condition_keys), axis=1)
    return list(df.assign(_rank=ranks).sort_values(["_rank", *condition_keys], kind="stable")["condition"].drop_duplicates())


def parse_assignments(pairs: list[str]) -> dict[str, object]:
    """["share_information=false", "policy=rule"] -> {"share_information": False, "policy": "rule"}"""
    parsed = {}
    for pair in pairs:
        key, value = pair.split("=", 1)
        parsed[key] = json.loads(value) if value.lower() in ("true", "false", "null") or value[:1].isdigit() else value
    return parsed


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (centre - half, centre + half)


def bootstrap_mean(values: np.ndarray, rng: np.random.Generator, n_boot: int = 5000) -> tuple[float, float, float]:
    """Mean and 95% percentile bootstrap interval"""
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return (np.nan, np.nan, np.nan)
    means = rng.choice(values, size=(n_boot, len(values))).mean(axis=1)
    return (float(values.mean()), *np.percentile(means, [2.5, 97.5]))


def mcnemar_p(only_baseline: int, only_treatment: int) -> float:
    """Exact two-sided McNemar test on the discordant pairs"""
    n = only_baseline + only_treatment
    if n == 0:
        return 1.0
    k = min(only_baseline, only_treatment)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def outcome_summary(episodes: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    rows = []
    for keys, group in episodes.groupby([*by, "condition"], sort=False):
        n = len(group)
        successes = int(group["success"].sum())
        low, high = wilson(successes, n)
        rows.append(
            {
                **dict(zip([*by, "condition"], keys)),
                "episodes": n,
                "success": successes / n,
                "success_low": low,
                "success_high": high,
                "crashed": group["crashed"].mean(),
                "timeout": group["timeout"].mean(),
                "fleet_delay_if_success": group.loc[group["success"], "fleet_delay"].mean(),
                "mean_delay": group["mean_delay"].mean(),
                "lane_changes_per_agent": group["lane_changes_per_agent"].mean(),
                "mean_speed": group["mean_speed"].mean(),
            }
        )
    return pd.DataFrame(rows)


def paired_comparison(
    episodes: pd.DataFrame,
    baseline: dict[str, object],
    condition_keys: list[str],
    pair_within: list[str] | None,
    metrics: list[str],
    by: list[str],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Each condition against the baseline on the same worlds: metric differences and success flips"""
    is_baseline = np.logical_and.reduce([episodes[k] == v for k, v in baseline.items()])
    base = episodes[is_baseline]
    if pair_within is None:
        pair_within = [k for k in condition_keys if k not in baseline and base[k].nunique() > 1]
    keys = [*WORLD, *pair_within]
    if base.duplicated(keys).any():
        clashing = [c for c in base.columns if c in episodes.columns and base[c].nunique() > 1 and c not in keys]
        raise ValueError(f"Several baseline episodes per world; add the arguments that differ to --pair-within (candidates: {clashing})")
    merged = episodes[~is_baseline].merge(base, on=keys, suffixes=("", "_base"))
    rows = []
    for group_keys, group in merged.groupby([*by, *pair_within, "condition"], sort=False):
        group_keys = group_keys if isinstance(group_keys, tuple) else (group_keys,)
        row = dict(zip([*by, *pair_within, "condition"], group_keys))
        row["baseline"] = group["condition_base"].iloc[0]
        row["pairs"] = len(group)
        only_base = int((group["success_base"] & ~group["success"]).sum())
        only_treat = int((~group["success_base"] & group["success"]).sum())
        row.update(
            {
                "success_diff": group["success"].mean() - group["success_base"].mean(),
                "success_only_baseline": only_base,
                "success_only_condition": only_treat,
                "success_mcnemar_p": mcnemar_p(only_base, only_treat),
                "crash_diff": group["crashed"].mean() - group["crashed_base"].mean(),
            }
        )
        for metric in metrics:
            diff = (group[metric] - group[f"{metric}_base"]).to_numpy(dtype=float)
            mean, low, high = bootstrap_mean(diff, rng)
            row.update({f"{metric}_diff": mean, f"{metric}_low": low, f"{metric}_high": high,
                        f"{metric}_pairs": int((~np.isnan(diff)).sum())})
        rows.append(row)
    return pd.DataFrame(rows), pair_within


def role_summary(agents: pd.DataFrame, by: list[str], rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for keys, group in agents.groupby([*by, "condition", "role"], sort=False):
        mean, low, high = bootstrap_mean(group["delay"].to_numpy(dtype=float), rng)
        rows.append(
            {
                **dict(zip([*by, "condition", "role"], keys)),
                "agents": len(group),
                "reached_goal": group["reached_goal"].mean(),
                "crashed": group["crashed"].mean(),
                "delay": mean,
                "delay_low": low,
                "delay_high": high,
            }
        )
    return pd.DataFrame(rows)


def facets(df: pd.DataFrame, by: list[str]) -> list[tuple[str, pd.DataFrame]]:
    if not by:
        return [("", df)]
    return [(", ".join(map(str, k if isinstance(k, tuple) else (k,))), g) for k, g in df.groupby(by, sort=False)]


def save(fig: plt.Figure, out: str, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)


def plot_outcomes(summary: pd.DataFrame, order: list[str], by: list[str], out: str) -> None:
    """100% bar per condition: success, timeout, crash"""
    panels = facets(summary, by)
    fig, axes = plt.subplots(len(panels), 1, figsize=(6, 0.35 * len(order) * len(panels) + 0.8), squeeze=False, sharex=True)
    for ax, (title, panel) in zip(axes[:, 0], panels):
        panel = panel.set_index("condition").reindex([c for c in order if c in set(panel["condition"])])
        y = np.arange(len(panel))
        left = np.zeros(len(panel))
        for outcome in ("success", "timeout", "crashed"):
            widths = panel[outcome].to_numpy()
            ax.barh(y, widths, left=left, height=0.6, color=STATUS[outcome], edgecolor=SURFACE, linewidth=2, label=outcome)
            for yi, l, w in zip(y, left, widths):
                if w >= 0.08:
                    ax.text(l + w / 2, yi, f"{w:.0%}", ha="center", va="center", fontsize=7,
                            color="#0b0b0b" if outcome == "timeout" else SURFACE)
            left += widths
        ax.set_yticks(y, panel.index)
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=9)
        ax.tick_params(length=0)
    axes[-1, 0].set_xlim(0, 1)
    axes[-1, 0].xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    axes[-1, 0].set_xlabel("Share of episodes")
    axes[0, 0].legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.15), labelcolor=TEXT)
    save(fig, out, "outcomes")


def plot_paired(paired: pd.DataFrame, metric: str, order: list[str], by: list[str], out: str, unit: str) -> None:
    """Mean paired difference from the baseline with its 95% interval; left of zero is better for delays"""
    panels = facets(paired, by)
    fig, axes = plt.subplots(len(panels), 1, figsize=(6, 0.35 * len(order) * len(panels) + 0.8), squeeze=False, sharex=True)
    for ax, (title, panel) in zip(axes[:, 0], panels):
        panel = panel.set_index("condition").reindex([c for c in order if c in set(panel["condition"])])
        y = np.arange(len(panel))
        ax.axvline(0, color=TEXT_SECONDARY, linewidth=1)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        mean = panel[f"{metric}_diff"].to_numpy()
        err = np.vstack([mean - panel[f"{metric}_low"], panel[f"{metric}_high"] - mean])
        ax.errorbar(mean, y, xerr=err, fmt="o", color=SERIES[0], ecolor=SERIES[0], elinewidth=2, capsize=0, markersize=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.5)
        for yi, (m, n) in enumerate(zip(mean, panel[f"{metric}_pairs"])):
            ax.annotate(f"n={n}", (1.01, yi), xycoords=("axes fraction", "data"), ha="left", va="center",
                        fontsize=7, color=TEXT_SECONDARY)
        ax.set_yticks(y, panel.index)
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=9)
        ax.tick_params(length=0)
    baseline = paired["baseline"].iloc[0]
    axes[-1, 0].set_xlabel(f"{metric} minus {baseline} on the same world ({unit}), mean and 95% CI")
    save(fig, out, f"paired_{metric}")


def plot_roles(roles: pd.DataFrame, order: list[str], by: list[str], out: str, unit: str) -> None:
    """Delay of agents that reached the goal, lead vs. followers; a missing dot means no agent of that role arrived"""
    panels = facets(roles, by)
    fig, axes = plt.subplots(len(panels), 1, figsize=(6, 0.5 * len(order) * len(panels) + 0.8), squeeze=False, sharex=True)
    role_names = ["lead", "follower"]
    for ax, (title, panel) in zip(axes[:, 0], panels):
        present = [c for c in order if c in set(panel["condition"])]
        y = np.arange(len(present))
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for j, role in enumerate(role_names):
            rows = panel[panel["role"] == role].set_index("condition").reindex(present)
            mean = rows["delay"].to_numpy()
            err = np.vstack([mean - rows["delay_low"], rows["delay_high"] - mean])
            offset = (j - 0.5) * 0.3
            ax.errorbar(mean, y + offset, xerr=err, fmt="o", color=SERIES[j], ecolor=SERIES[j], elinewidth=2,
                        markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.5, label=role)
        ax.set_yticks(y, present)
        ax.invert_yaxis()
        ax.set_title(title, loc="left", fontsize=9)
        ax.tick_params(length=0)
    axes[-1, 0].set_xlabel(f"Delay of agents that reached the goal ({unit}), mean and 95% CI")
    axes[0, 0].legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1.15), labelcolor=TEXT)
    save(fig, out, "role_delay")


def main() -> None:
    parser = argparse.ArgumentParser(description="Summaries, paired comparisons and figures from a sweep")
    parser.add_argument("--results", default="../results/main", help="Folder holding results.jsonl")
    parser.add_argument("--out", help="Folder for tables and figures (default: <results>/analysis)")
    parser.add_argument("--by", nargs="*", default=["road"], help="Columns to split every table and figure by")
    parser.add_argument("--baseline", nargs="+", default=["share_information=false"], help="argument=value pairs")
    parser.add_argument("--pair-within", nargs="*", help="Arguments held fixed when pairing (default: those the baseline varies in)")
    parser.add_argument("--metrics", nargs="+", default=["fleet_delay", "mean_delay"], help="Episode columns to compare")
    parser.add_argument("--commit", help="Keep only results from this commit (prefix)")
    parser.add_argument("--unit", default="timesteps", help="Unit of the delay metrics, for axis labels")
    parser.add_argument("--seed", type=int, default=0, help="Bootstrap seed")
    args = parser.parse_args()

    out = args.out or os.path.join(args.results, "analysis")
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    episodes, agents, condition_keys, grid = load(args.results, args.commit)
    order = condition_order(episodes, condition_keys, grid)
    print(f"{len(episodes)} episodes, conditions: {order}")

    summary = outcome_summary(episodes, args.by)
    paired, pair_within = paired_comparison(
        episodes, parse_assignments(args.baseline), condition_keys, args.pair_within, args.metrics, args.by, rng
    )
    roles = role_summary(agents, args.by, rng)
    episodes.to_csv(os.path.join(out, "episodes.csv"), index=False)
    agents.to_csv(os.path.join(out, "agents.csv"), index=False)
    summary.to_csv(os.path.join(out, "summary.csv"), index=False)
    paired.to_csv(os.path.join(out, "paired.csv"), index=False)
    roles.to_csv(os.path.join(out, "roles.csv"), index=False)

    plot_outcomes(summary, order, args.by, out)
    for metric in args.metrics:
        plot_paired(paired, metric, order, args.by + pair_within, out, args.unit)
    plot_roles(roles, order, args.by, out, args.unit)
    print(f"Wrote tables and figures to {out}")


if __name__ == "__main__":
    main()
