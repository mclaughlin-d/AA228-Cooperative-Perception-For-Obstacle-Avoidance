"""
Adapted from https://github.com/eleurent/rl-agents/blob/master/rl_agents/agents/tree_search/mcts.py
"""

import logging
from collections.abc import Callable, Sequence

import numpy as np
from belief import FactoredBelief, MotionModel
from common import ACTION_EFFECTS, LANE_WIDTH, TARGET_SPEEDS, Action
from motion import ConstantVelocityMotion
from roads import num_lanes

logger = logging.getLogger(__name__)


LANE_CHANGE_TIME = 1.0  # seconds to move one lane (one step)
SUBSTEPS = 5
CRASH_DX = 5.0
CRASH_DY = 2.0
LOOKAHEAD_X = 30.0

FORMATION_WEIGHT = 0.5  # up to -0.5 per step for being far off the formation gap
PASS_PENALTY = 2.0  # per teammate overtaken in one step
REJOIN_REWARD = 0.3  # per lane moved towards the leader's lane (the same is lost per lane away)


def uniform_policy(state, observation):
    return np.arange(len(Action)), np.ones(len(Action)) / len(Action)


def idle_biased_policy(state, observation):
    p = np.full(len(Action), 0.1)
    p[Action.IDLE] = 0.6
    return np.arange(len(Action)), p


class POMCP:
    """
    POMCP planner: Monte-Carlo Tree Search over particles sampled from the belief,
    with the tree branching on actions and observation buckets.
    """

    def __init__(
        self,
        env,
        rollout_policy,
        seed,
        reward: Callable[[np.ndarray, int, bool], float],
        config=None,
        max_speed=TARGET_SPEEDS[-1],
        motion: MotionModel | None = None,
        teammates=frozenset(),
        spacing: float | None = None,
    ):
        """
            New POMCP instance.

        :param config: the mcts configuration. Use default if None.
        :param rollout_policy: the rollout policy used to estimate the value of a leaf node
        :param reward: reward(ego after the step, lane before the step, crashed) of one
            imagined step; the scenario's reward
        :param motion: how other objects move during planning. Default: the beliefs'
            constant-velocity model without noise, so rollouts stay deterministic
        """
        self.config = {
            "episodes": 100,
            "gamma": 0.8,
            "horizon": 5,
            "exploration_c": 10,
            "closed_loop": True,
        }
        self.env = env
        self.np_random = np.random.default_rng(seed)
        self.rollout_policy = rollout_policy
        self.reward = reward
        self.teammates = list(teammates)  # body_ids of every controlled vehicle
        self.spacing = spacing  # formation gap between teammates; None: no formation terms
        self.lanes = num_lanes(env.unwrapped)
        self.motion = (
            motion if motion is not None else ConstantVelocityMotion(np.zeros(4))
        )
        self.speeds = [v for v in TARGET_SPEEDS if v <= max_speed]
        self.actions = (
            list(Action) if self.lanes > 1 else [Action.IDLE, Action.FASTER, Action.SLOWER]
        ) # with a single lane, the planner only chooses speeds

        self.dt = (
            1.0 / env.unwrapped.config["policy_frequency"]
        )  # how many seconds each step covers

    def reset(self):
        self.root = MCTSNode(parent=None, planner=self)

    def run(self, state, observation):
        """
            Run an iteration of Monte-Carlo Tree Search, starting from a given state

        :param state: the initial environment state
        :param observation: the corresponding observation
        """
        node = self.root
        total_reward = 0
        depth = 0
        terminal = False
        while depth < self.config["horizon"] and node.children and not terminal:
            action = node.sampling_rule(c=self.config["exploration_c"])
            observation, reward, terminal, truncated, _ = self.step(state, action)
            total_reward += self.config["gamma"] ** depth * reward
            node_observation = observation if self.config["closed_loop"] else None
            node = node.get_child(action, observation=node_observation)
            depth += 1

        if (
            not node.children
            and depth < self.config["horizon"]
            and (not terminal or node == self.root)
        ):
            node.expand(self.actions)

        if not terminal:
            total_reward = self.evaluate(state, observation, total_reward, depth=depth)
        node.update_branch(total_reward)

    def evaluate(self, state, observation, total_reward=0, depth=0):
        """
            Run the rollout policy to yield a sample of the value of being in a given state.

        :param state: the leaf state.
        :param observation: the corresponding observation.
        :param total_reward: the initial total reward accumulated until now
        :param depth: the initial simulation depth
        :return: the total reward of the rollout trajectory
        """
        for h in range(depth, self.config["horizon"]):
            actions, probabilities = self.rollout_policy(state, observation)
            action = self.np_random.choice(actions, 1, p=np.array(probabilities))[0]
            observation, reward, terminal, truncated, _ = self.step(state, action)
            total_reward += self.config["gamma"] ** h * reward
            if np.all(terminal) or np.all(truncated):
                break
        return total_reward

    def plan(self, ego: np.ndarray, belief: FactoredBelief) -> Action:
        """
        ego: this vehicle's own [x, y, vx, vy], known exactly
        belief: this vehicle's belief about every other object
        """
        self.reset()
        for i in range(self.config["episodes"]):
            if (i + 1) % 10 == 0:
                logger.debug("{} / {}".format(i + 1, self.config["episodes"]))
            # Each episode starts from one draw of the world (history MCTS: s ~ b)
            others, ids = belief.sample(ego, with_ids=True)
            self.run((ego.copy(), others, np.isin(ids, self.teammates)), None)
        return self.root.selection_rule()

    def step(self, state, action: Action):
        """
        Advance one particle by a timestep

        ego = [x, y, vx, vy]
        objects = N x [x, y, vx, vy]
        is_teammate = N flags, True for the other controlled vehicles
        """
        ego, objects, is_teammate = state
        teammates_ahead = int(np.sum(objects[is_teammate, 0] > ego[0]))
        lanes_to_leader = self.lanes_to_leader(ego, objects, is_teammate)

        d_speed_idx, d_lane = ACTION_EFFECTS[Action(action)]

        # ego only stores actual speed, not the target speed level
        # find the nearest level, then step up/down one and clamp to the list
        speed_idx = int(
            np.argmin(np.abs(np.asarray(self.speeds) - ego[2]))
        )  # nearest target speed
        speed_idx = min(max(speed_idx + d_speed_idx, 0), len(self.speeds) - 1)
        ego[2] = self.speeds[speed_idx]

        # lane change
        max_y = (self.lanes - 1) * LANE_WIDTH
        lane = round(ego[1] / LANE_WIDTH)
        target_lane = min(max(lane + d_lane, 0), self.lanes - 1)
        ego[3] = (target_lane - lane) * LANE_WIDTH / LANE_CHANGE_TIME

        crashed = False
        for _ in range(SUBSTEPS):
            ego[0:2] += ego[2:4] * self.dt / SUBSTEPS
            # in place: state holds this array
            objects[:] = self.motion.propagate(
                objects, self.dt / SUBSTEPS, self.np_random
            )
            dx = objects[:, 0] - ego[0]
            dy = objects[:, 1] - ego[1]
            if np.any((np.abs(dx) < CRASH_DX) & (np.abs(dy) < CRASH_DY)):
                crashed = True
                break

        # finish lane change
        ego[1] = np.clip(round(ego[1] / LANE_WIDTH) * LANE_WIDTH, 0.0, max_y)
        ego[3] = 0.0

        reward = self.reward(ego, lane, crashed)
        if self.spacing is not None and not crashed:
            reward += self.formation_reward(
                ego, objects, is_teammate, teammates_ahead, lanes_to_leader
            )

        # observation bucket: is each lane blocked within LOOKAHEAD_X ahead?
        dx = objects[:, 0] - ego[0]
        ahead = (dx > 0) & (dx < LOOKAHEAD_X)
        lane_of = np.rint(objects[:, 1] / LANE_WIDTH)
        obs_bucket = tuple(
            bool(np.any(ahead & (lane_of == l))) for l in range(self.lanes)
        )

        # From gym env.step() -> observation, reward, terminal, truncated, _
        return obs_bucket, reward, crashed, False, {}

    def lanes_to_leader(self, ego, objects, is_teammate):
        """Lanes between ego and the frontmost teammate ahead; None if no teammate is ahead"""
        teammates = objects[is_teammate]
        dx = teammates[:, 0] - ego[0]
        if not np.any(dx > 0):
            return None
        leader = teammates[np.argmax(dx)]
        return abs(int(np.rint(leader[1] / LANE_WIDTH)) - round(ego[1] / LANE_WIDTH))

    def formation_reward(self, ego, objects, is_teammate, teammates_ahead, lanes_before):
        """
        Fleet terms of one imagined step: a penalty per teammate passed, a reward per lane
        moved towards the leader's lane (and the same penalty per lane away from it), and a
        penalty for being off the formation gap behind the nearest teammate ahead, in any lane.
        The leader has no teammate ahead, so only passing applies.

        teammates_ahead: teammates ahead of ego before the step
        lanes_before: lanes between ego and the leader before the step
        """
        teammates = objects[is_teammate]
        dx = teammates[:, 0] - ego[0]
        reward = -PASS_PENALTY * max(teammates_ahead - int(np.sum(dx > 0)), 0)
        lanes_after = self.lanes_to_leader(ego, objects, is_teammate)
        if lanes_before is not None and lanes_after is not None:
            reward += REJOIN_REWARD * (lanes_before - lanes_after)
        # nearest teammate ahead in any lane, so changing lanes can't escape the gap penalty
        ahead = dx[dx > 0]
        if ahead.size:
            reward -= FORMATION_WEIGHT * min(
                abs(ahead.min() - self.spacing) / self.spacing, 1.0
            )
        return reward


class Node:
    def __init__(self, parent: "Node | None", planner: POMCP) -> None:
        self.parent = parent
        self.planner = planner
        self.children: dict = {}
        self.count = 0
        self.value = 0.0

    def all_argmax(self, x: Sequence[float]) -> np.ndarray:
        return np.flatnonzero(np.asarray(x) == np.max(x))

    def random_argmax(self, x: Sequence[float], rng: np.random.Generator) -> int:
        return int(rng.choice(self.all_argmax(x)))


class MCTSNode(Node):
    K = 1.0
    """ The value function first-order filter gain"""

    def __init__(self, parent, planner):
        super(MCTSNode, self).__init__(parent, planner)
        self.value = 0

    def selection_rule(self) -> Action:
        if not self.children:
            return None
        # Tie best counts by best value
        actions = list(self.children.keys())
        counts = self.all_argmax([self.children[a].count for a in actions])
        return actions[
            max(counts, key=(lambda i: self.children[actions[i]].get_value()))
        ]

    def sampling_rule(self, c: float):
        """
            Select an action to explore from this node, using the UCB1 selection strategy.

        :param c: the UCB1 exploration constant, positive or zero
        :return: the selected action
        """
        if self.children:
            actions = list(self.children.keys())
            # Randomly tie best candidates with respect to selection strategy
            indexes = [self.children[a].selection_strategy(c) for a in actions]
            return actions[self.random_argmax(indexes, self.planner.np_random)]
        else:
            return None

    def expand(self, actions: Sequence[Action]):
        """
            Expand a leaf node by creating a new child for each action.

        :param actions: the actions to create children for
        """
        for action in actions:
            if action not in self.children:
                self.children[action] = type(self)(self, self.planner)

    def update(self, total_reward):
        """
            Update the visit count and value of this node, given a sample of total reward.

        :param total_reward: the total reward obtained through a trajectory passing by this node
        """
        self.count += 1
        self.value += self.K / self.count * (total_reward - self.value)

    def update_branch(self, total_reward):
        """
            Update the whole branch from this node to the root with the total reward of the corresponding trajectory.

        :param total_reward: the total reward obtained through a trajectory passing by this node
        """
        self.update(total_reward)
        if self.parent:
            self.parent.update_branch(total_reward)

    def get_child(self, action, observation=None):
        child = self.children[action]
        if observation is not None:
            if str(observation) not in child.children:
                child.children[str(observation)] = MCTSNode(
                    parent=child, planner=self.planner
                )
            child = child.children[str(observation)]
        return child

    def selection_strategy(self, c: float) -> float:
        """UCB1: value plus an exploration bonus that grows until the action is retried."""
        if not self.parent:
            return self.get_value()
        if self.count == 0:
            return np.inf  # always try an untried action first
        return self.get_value() + c * np.sqrt(np.log(self.parent.count) / self.count)

    def get_value(self):
        return self.value
