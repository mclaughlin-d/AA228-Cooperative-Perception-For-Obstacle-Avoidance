""" 
Adapted from https://github.com/eleurent/rl-agents/blob/master/rl_agents/agents/tree_search/mcts.py
"""
import logging
import numpy as np
from collections.abc import Sequence
from enum import IntEnum

from config import LANES, LANE_WIDTH, TARGET_SPEEDS

logger = logging.getLogger(__name__)


class Action(IntEnum):
    LANE_LEFT = 0
    IDLE = 1
    LANE_RIGHT = 2
    FASTER = 3
    SLOWER = 4

# action -> (speed index change (vx), lane change (vy))
ACTION_EFFECTS = {
    Action.LANE_LEFT:  ( 0, -1),
    Action.LANE_RIGHT: ( 0,  1),
    Action.FASTER:     ( 1,  0),
    Action.SLOWER:     (-1,  0),
    Action.IDLE:       ( 0,  0),
}

LANE_CHANGE_TIME = 1.0  # seconds to move one lane (one step)
SUBSTEPS = 5
CRASH_DX = 5.0
CRASH_DY = 2.0
LOOKAHEAD_X = 30.0

def observation_to_particle(obs: np.ndarray, noise, rng: np.random.Generator):
    ego = obs[0, 1:5].astype(float).copy()                    # this vehicle: x, y, vx, vy
    others = obs[1:][obs[1:, 0] > 0.5][:, 1:5].astype(float)  # rows with presence > 0.5
    others = others + rng.normal(0.0, noise, size=others.shape)
    return ego, others

def uniform_policy(state, observation):
    return np.arange(len(Action)), np.ones(len(Action)) / len(Action)


class POMCP:
    """
       POMCP planner: Monte-Carlo Tree Search over particles sampled from the belief,
       with the tree branching on actions and observation buckets.
    """
    def __init__(self, env, prior_policy, rollout_policy, seed, observation_noise, config=None):
        """
            New POMCP instance.

        :param config: the mcts configuration. Use default if None.
        :param prior_policy: the prior policy used when expanding and selecting nodes
        :param rollout_policy: the rollout policy used to estimate the value of a leaf node
        """
        self.config = {
            "episodes": 100,
            "gamma": 0.8,
            "horizon" : 5,
            "temperature": 10,
            "closed_loop": True
        }
        self.env = env
        self.np_random = np.random.default_rng(seed)
        self.prior_policy = prior_policy
        self.rollout_policy = rollout_policy
        self.observation_noise = observation_noise

        self.dt = 1.0 / env.unwrapped.config["policy_frequency"] # how many seconds each step covers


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
        while depth < self.config['horizon'] and node.children and not terminal:
            action = node.sampling_rule(temperature=self.config['temperature'])
            observation, reward, terminal, truncated, _ = self.step(state, action)
            total_reward += self.config["gamma"] ** depth * reward
            node_observation = observation if self.config["closed_loop"] else None
            node = node.get_child(action, observation=node_observation)
            depth += 1

        if not node.children \
                and depth < self.config['horizon'] \
                and (not terminal or node == self.root):
            node.expand(self.prior_policy(state, observation))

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

    def plan(self, observation):
        self.reset()
        for i in range(self.config['episodes']):
            if (i+1) % 10 == 0:
                logger.debug('{} / {}'.format(i+1, self.config['episodes']))
            particle = observation_to_particle(observation, self.observation_noise, self.np_random)
            self.run(particle, None)
        return self.root.selection_rule()

    def step(self, state, action: Action):
        """
        Advance one particle by a timestep

        ego = [x, y, vx, vy]
        objects = N x [x, y, vx, vy]
        """
        ego, objects = state

        d_speed_idx, d_lane = ACTION_EFFECTS[Action(action)]

        # ego only stores actual speed, not the target speed level
        # find the nearest level, then step up/down one and clamp to the list
        speed_idx = int(np.argmin(np.abs(np.asarray(TARGET_SPEEDS) - ego[2])))  # nearest target speed
        speed_idx = min(max(speed_idx + d_speed_idx, 0), len(TARGET_SPEEDS) - 1)
        ego[2] = TARGET_SPEEDS[speed_idx]

        # lane change
        max_y = (LANES - 1) * LANE_WIDTH
        lane = round(ego[1] / LANE_WIDTH)
        target_lane = min(max(lane + d_lane, 0), LANES - 1)
        ego[3] = (target_lane - lane) * LANE_WIDTH / LANE_CHANGE_TIME

        crashed = False
        for _ in range(SUBSTEPS):
            ego[0:2] += ego[2:4] * self.dt / SUBSTEPS
            objects[:, 0:2] += objects[:, 2:4] * self.dt / SUBSTEPS
            dx = objects[:, 0] - ego[0]
            dy = objects[:, 1] - ego[1]
            if np.any((np.abs(dx) < CRASH_DX) & (np.abs(dy) < CRASH_DY)):
                crashed = True
                break

        # finish lane change
        ego[1] = np.clip(round(ego[1] / LANE_WIDTH) * LANE_WIDTH, 0.0, max_y)
        ego[3] = 0.0

        # compute reward
        if crashed:
            reward = -3
        else:
            speed_reward = ego[2] / TARGET_SPEEDS[-1]
            lane_change_reward = -0.1 * abs(target_lane - lane)
            reward = float(speed_reward + lane_change_reward)


        # observation bucket: is each lane blocked within LOOKAHEAD_X ahead?
        dx = objects[:, 0] - ego[0]
        ahead = (dx > 0) & (dx < LOOKAHEAD_X)
        lane_of = np.rint(objects[:, 1] / LANE_WIDTH)
        obs_bucket = tuple(bool(np.any(ahead & (lane_of == l))) for l in range(LANES))
        
        # From gym env.step() -> observation, reward, terminal, truncated, _
        return obs_bucket, reward, crashed, False, {}


class Node:
    def __init__(self, parent: Node | None, planner: POMCP) -> None:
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

    def __init__(self, parent, planner, prior=1):
        super(MCTSNode, self).__init__(parent, planner)
        self.value = 0
        self.prior = prior

    def selection_rule(self):
        if not self.children:
            return None
        # Tie best counts by best value
        actions = list(self.children.keys())
        counts = self.all_argmax([self.children[a].count for a in actions])
        return actions[max(counts, key=(lambda i: self.children[actions[i]].get_value()))]

    def sampling_rule(self, temperature=None):
        """
            Select an action from the node.
            - if exploration is wanted with some temperature, follow the selection strategy.
            - else, select the action with maximum visit count

        :param temperature: the exploration parameter, positive or zero
        :return: the selected action
        """
        if self.children:
            actions = list(self.children.keys())
            # Randomly tie best candidates with respect to selection strategy
            indexes = [self.children[a].selection_strategy(temperature) for a in actions]
            return actions[self.random_argmax(indexes, self.planner.np_random)]
        else:
            return None

    def expand(self, actions_distribution):
        """
            Expand a leaf node by creating a new child for each available action.

        :param actions_distribution: the list of available actions and their prior probabilities
        """
        actions, probabilities = actions_distribution
        for i in range(len(actions)):
            if actions[i] not in self.children:
                self.children[actions[i]] = type(self)(self, self.planner, probabilities[i])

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
                child.children[str(observation)] = MCTSNode(parent=child, planner=self.planner, prior=0)
            child = child.children[str(observation)]
        return child

    def selection_strategy(self, temperature):
        """
            Select an action according to its value, prior probability and visit count.

        :param temperature: the exploration parameter, positive or zero.
        :return: the selected action with maximum value and exploration bonus.
        """
        if not self.parent:
            return self.get_value()

        # return self.value + temperature * self.prior * np.sqrt(np.log(self.parent.count) / self.count)
        return self.get_value() + temperature * len(self.parent.children) * self.prior/(self.count+1)


    def get_value(self):
        return self.value