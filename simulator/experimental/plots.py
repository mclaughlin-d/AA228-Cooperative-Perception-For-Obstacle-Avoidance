"""
Annotated figures for the blockage scenario: each car's path with the distance at which it
starts its lane change, and the rendered frames around the lane change side by side

Run from simulator/:
    python -m experimental.plots --seed 0 --out ../figures
"""
import argparse
import os
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

import simulation
from common import LANES, LANE_WIDTH
from generate_results import MODES
from scenario import Scenario, blockage_scenario
from simulation import make_env, run_simulation

# Colors for figures
SURFACE = "white"
TEXT = "black"
TEXT_SECONDARY = "dimgray"
MUTED = "gray"
GRID = "gainsboro"
CAR_COLORS = ["royalblue", "tomato", "mediumseagreen"]
CAR_NAMES = ["Lead", "Follower 1", "Follower 2"]

OBSTACLE_SIZE = 2.0  # metres; highway-env Obstacle
FRAME_SCALE = 5  # pixels per metre in the rendered frames
FRAMES_SHOWN = 3


@dataclass
class Recording:
    """What the figures need from one episode"""
    # agent positions at every simulation step (finer than the planner's timestep)
    paths: list[np.ndarray] = field(default_factory=list)
    # one entry per timestep, each holding one value per agent
    positions: list[np.ndarray] = field(default_factory=list)
    target_lanes: list[list[int]] = field(default_factory=list)
    obstacle_positions: list[np.ndarray] = field(default_factory=list)
    frames: list[np.ndarray] = field(default_factory=list)
    crashed: list[bool] = field(default_factory=list)


class Recorder(gym.Wrapper):
    """Records agent paths and target lanes while run_simulation drives the environment"""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self.recording = Recording()

    def record_timestep(self) -> None:
        agents = self.unwrapped.controlled_vehicles
        self.recording.positions.append(np.array([v.position for v in agents]))
        self.recording.target_lanes.append([int(v.target_lane_index[2]) for v in agents])

    def reset(self, **kwargs):
        observation = self.env.reset(**kwargs)
        self.recording = recording = Recording()
        road = self.unwrapped.road
        agents = self.unwrapped.controlled_vehicles
        road_step = road.step

        def step_and_record_path(dt: float) -> None:
            road_step(dt)
            recording.paths.append(np.array([v.position for v in agents]))

        road.step = step_and_record_path
        return observation

    def step(self, action):
        if not self.recording.positions:
            # the platoon and obstacles are only placed after reset, so the start is recorded here
            self.recording.obstacle_positions = [o.position.copy() for o in self.unwrapped.road.objects]
            self.record_timestep()
        result = self.env.step(action)
        self.record_timestep()
        return result


def run_recorded(
    env: Recorder, seed: int, scenario: Scenario | None = None, share_information: bool = False
) -> Recording:
    result = run_simulation(env, seed, scenario, share_information)
    env.recording.frames = result.frames
    env.recording.crashed = result.crashed
    return env.recording


def lane_change_start(result: Recording, agent: int) -> int:
    """First timestep at which the agent is told to leave its starting lane"""
    lanes = [lanes[agent] for lanes in result.target_lanes]
    return next(t for t, lane in enumerate(lanes) if lane != lanes[0]) - 1


def plot_paths(results: dict[bool, Recording], path: str) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 4.2), sharex=True, facecolor=SURFACE)
    for ax, (sharing, title) in zip(axes, MODES):
        result = results[sharing]
        blockage_x = min(p[0] for p in result.obstacle_positions)
        ax.set_facecolor(SURFACE)

        for lane in range(LANES + 1):
            ax.axhline((lane - 0.5) * LANE_WIDTH, color=GRID, linewidth=1, zorder=0)
        for obstacle in result.obstacle_positions:
            ax.add_patch(
                Rectangle(
                    (blockage_x - obstacle[0] + OBSTACLE_SIZE / 2, obstacle[1] - OBSTACLE_SIZE / 2),
                    -OBSTACLE_SIZE,
                    OBSTACLE_SIZE,
                    color=TEXT_SECONDARY,
                    zorder=2,
                )
            )

        paths = np.array(result.paths)
        decisions = np.array(result.positions)
        for agent in reversed(range(paths.shape[1])):
            color = CAR_COLORS[agent]
            ax.plot(
                blockage_x - paths[:, agent, 0], paths[:, agent, 1],
                color=color, linewidth=2, zorder=3, label=CAR_NAMES[agent],
            )
            start = lane_change_start(result, agent)
            gap = blockage_x - decisions[start, agent, 0]
            y = decisions[start, agent, 1]
            ax.plot(
                gap, y, "o", color=color, markersize=8,
                markeredgecolor=SURFACE, markeredgewidth=2, zorder=4,
            )
            label_y = y + 2.2 + 1.5 * agent
            ax.plot([gap, gap], [y + 0.5, label_y - 0.5], color=MUTED, linewidth=1, zorder=1)
            ax.text(
                gap, label_y, f"{CAR_NAMES[agent]}: {gap:.0f} m",
                color=TEXT, fontsize=8, ha="center", va="center",
            )

        ax.text(0, (LANES - 0.5) * LANE_WIDTH + 0.6, "blockage", color=TEXT_SECONDARY, fontsize=8, ha="center", va="top")
        ax.set_title(title, loc="left", color=TEXT, fontsize=10, fontweight="bold")
        ax.set_xlim(120, -40)
        ax.set_ylim((LANES - 0.5) * LANE_WIDTH + 2.2, -0.5 * LANE_WIDTH)
        ax.set_yticks([lane * LANE_WIDTH for lane in range(LANES)], ["left lane", "middle lane", "right lane"])
        ax.tick_params(colors=TEXT_SECONDARY, labelsize=8, length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)

    axes[0].legend(
        loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=3, frameon=False,
        fontsize=8, labelcolor=TEXT_SECONDARY, handlelength=1.5, borderaxespad=0.2, reverse=True,
    )
    axes[1].set_xlabel("Distance to blockage (m). Dots mark where each car starts its lane change.", color=TEXT_SECONDARY, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def crop(frame: np.ndarray, lead_y: float, spacing: float, num_agents: int, ahead: float = 60) -> np.ndarray:
    """Keeps the platoon and the road ahead; the view puts the lead vehicle at 15% of the width, mid-height"""
    height, width = frame.shape[:2]
    lead_x = int(0.15 * width)
    left = max(lead_x - int((spacing * (num_agents - 1) + 10) * FRAME_SCALE), 0)
    right = lead_x + int(ahead * FRAME_SCALE)
    road_center = height // 2 + int(((LANES - 1) * LANE_WIDTH / 2 - lead_y) * FRAME_SCALE)
    half_height = int(LANES * LANE_WIDTH * FRAME_SCALE * 0.75)
    return frame[road_center - half_height : road_center + half_height, left:right]


def plot_frames(results: dict[bool, Recording], spacing: float, path: str) -> None:
    fig, axes = plt.subplots(FRAMES_SHOWN, 2, figsize=(7.0, 2.6), facecolor=SURFACE)
    for column, (sharing, title) in enumerate(MODES):
        result = results[sharing]
        first = lane_change_start(result, 0)
        for row in range(FRAMES_SHOWN):
            ax = axes[row, column]
            lead_y = result.positions[first + row][0][1]
            ax.imshow(crop(result.frames[first + row], lead_y, spacing, len(result.crashed)))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if column == 0:
                label = "detection" if row == 0 else f"+{row} s"
                ax.set_ylabel(label, color=TEXT_SECONDARY, fontsize=8)
        axes[0, column].set_title(title, loc="left", color=TEXT, fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


# moments of one run with randomly respawning obstacles (two agents) that show an agent going around an obstacle
AVOIDANCE_SEED = 1
AVOIDANCE_EXAMPLES = {21: "Passing a stop-and-go vehicle", 27: "Avoiding a static obstacle"}


def plot_avoidance_examples(path: str) -> None:
    simulation.NUM_STEPS = max(AVOIDANCE_EXAMPLES)
    env = Recorder(make_env(controlled_vehicles=2, render_mode="rgb_array"))
    result = run_recorded(env, AVOIDANCE_SEED)
    env.close()

    fig, axes = plt.subplots(1, len(AVOIDANCE_EXAMPLES), figsize=(7.0, 1.3), facecolor=SURFACE)
    for ax, (timestep, title) in zip(axes, AVOIDANCE_EXAMPLES.items()):
        lead_y = result.positions[timestep][0][1]
        ax.imshow(crop(result.frames[timestep], lead_y, spacing=40.0, num_agents=2, ahead=70))
        ax.set_title(title, loc="left", color=TEXT, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Annotated blockage scenario figures")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="../figures")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    scenario = blockage_scenario()
    env = Recorder(make_env(scenario.num_agents, render_mode="rgb_array"))
    results = {
        sharing: run_recorded(env, args.seed, scenario, share_information=sharing)
        for sharing, _ in MODES
    }
    env.close()
    for sharing, title in MODES:
        result = results[sharing]
        blockage_x = min(p[0] for p in result.obstacle_positions)
        gaps = [
            blockage_x - result.positions[lane_change_start(result, agent)][agent][0]
            for agent in range(scenario.num_agents)
        ]
        print(
            f"{title}: crashed={result.crashed}, lane change started "
            + ", ".join(f"{name} {gap:.0f} m" for name, gap in zip(CAR_NAMES, gaps))
            + " before the blockage"
        )

    plot_paths(results, os.path.join(args.out, "sharing_paths.png"))
    plot_frames(results, scenario.spacing, os.path.join(args.out, "sharing_frames.png"))
    plot_avoidance_examples(os.path.join(args.out, "avoidance_examples.png"))
    print(f"Saved figures to {args.out}")


if __name__ == "__main__":
    main()
