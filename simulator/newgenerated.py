"""
Adaptive Online-Learning POMCP for HighwayEnv
=============================================

Single autonomous vehicle navigating around:
    - Random static obstacles
    - Dynamic vehicles
    - Other moving agents

Research features:
    1. Single-agent POMDP decision-making.
    2. Particle-based belief over multiple obstacles.
    3. Gaussian observation noise.
    4. Probabilistic obstacle classification.
    5. Online ego transition learning.
    6. Dynamic obstacle motion estimation.
    7. POMCP-based action selection.
    8. Forward trajectory prediction.
    9. Goal-oriented reward function.
    10. Online adaptation from real environment transitions.

Install:
    pip install highway-env gymnasium numpy pygame

Run:
    python highway_adaptive_pomcp.py

IMPORTANT:
This is an experimental simulation baseline, not a validated
autonomous-driving controller.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Optional
import math

import gymnasium as gym
import highway_env  # noqa: F401
import numpy as np

from highway_env.vehicle.behavior import IDMVehicle
from highway_env.vehicle.objects import Obstacle


# ============================================================
# SETTINGS
# ============================================================

SEED = 17

LANE_WIDTH = 4.0
DT = 1.0

SENSOR_RANGE = 100.0
POSITION_NOISE = 0.8
VELOCITY_NOISE = 0.5

N_PARTICLES = 100
MAX_OBSTACLES = 12

POMCP_SIMULATIONS = 2000
POMCP_HORIZON = 5

DISCOUNT = 0.95
EXPLORATION = 1.5

MAX_MODEL_SAMPLES = 5000
MIN_MODEL_SAMPLES = 5

GOAL_DISTANCE = 1350.0

N_PARTICLES = 100

POMCP_SIMULATIONS = 1000

POMCP_HORIZON = 5

DISCOUNT = 0.95

EXPLORATION = 1.5

MAX_MODEL_SAMPLES = 5000

MIN_MODEL_SAMPLES = 5

GOAL_DISTANCE = 1350.0


# ------------------------------------------------------------
# Obstacle classes
# ------------------------------------------------------------

STATIC = 0
DYNAMIC_VEHICLE = 1
UNKNOWN_DYNAMIC = 2

OBSTACLE_CLASSES = {
    STATIC: "STATIC",
    DYNAMIC_VEHICLE: "DYNAMIC_VEHICLE",
    UNKNOWN_DYNAMIC: "UNKNOWN_DYNAMIC",
}


# ------------------------------------------------------------
# High-level actions
# ------------------------------------------------------------

ACTIONS = tuple(range(10))

ACTION_NAMES = {
    0: "MAINTAIN_SPEED",
    1: "COMFORTABLE_ACCELERATION",
    2: "AGGRESSIVE_ACCELERATION",
    3: "COMFORTABLE_DECELERATION",
    4: "AGGRESSIVE_DECELERATION",
    5: "LANE_CHANGE_LEFT",
    6: "AGGRESSIVE_LANE_CHANGE_LEFT",
    7: "LANE_CHANGE_RIGHT",
    8: "AGGRESSIVE_LANE_CHANGE_RIGHT",
    9: "ABORT_LANE_CHANGE",
}

# Translation into HighwayEnv DiscreteMetaAction.
#
# 0 = LANE_LEFT
# 1 = IDLE
# 2 = LANE_RIGHT
# 3 = FASTER
# 4 = SLOWER

NATIVE_ACTION = {
    0: 1,
    1: 3,
    2: 3,
    3: 4,
    4: 4,
    5: 0,
    6: 0,
    7: 2,
    8: 2,
    9: 1,
}

# Aggressive acceleration/deceleration use longer macro-actions.
# HighwayEnv lane changes are discrete, so their comfortable and
# aggressive variants currently share the same native action.

ACTION_DURATION = {action: 1 for action in ACTIONS}


# ACTION_DURATION = {
#     0: 1,
#     1: 1,
#     2: 2,
#     3: 1,
#     4: 2,
#     5: 1,
#     6: 1,
#     7: 1,
#     8: 1,
#     9: 1,
# }


# ============================================================
# ENVIRONMENT CONFIGURATION
# ============================================================

CONFIG = {
    "lanes_count": 3,
    "controlled_vehicles": 1,
    "vehicles_count": 8,
    "vehicles_density": 0.3,
    "duration": 1500,
    "simulation_frequency": 15,
    "policy_frequency": 1,
    "screen_width": 1200,
    "screen_height": 450,
    "scaling": 5.5,
    "show_trajectories": True,
    "collision_reward": -1,
    "right_lane_reward": 0.0,
    "high_speed_reward": 0.2,
    "lane_change_reward": 0.0,
    "observation": {
        "type": "Kinematics",
        "vehicles_count": 20,
        "features": [
            "presence",
            "x",
            "y",
            "vx",
            "vy",
        ],
        "absolute": True,
        "normalize": False,
        "see_behind": True,
        "include_obstacles": True,
        "order": "sorted",
    },
    "action": {
        "type": "DiscreteMetaAction",
    },
}


# ============================================================
# DATA STRUCTURES
# ============================================================


@dataclass
class ObstacleTrack:
    track_id: int

    x: float
    y: float

    vx: float
    vy: float

    class_probabilities: np.ndarray

    last_seen: int

    previous_x: float
    previous_y: float

    def position(self):

        return np.array([self.x, self.y], dtype=float)

    def velocity(self):

        return np.array([self.vx, self.vy], dtype=float)


# ============================================================
# OBSERVATION PROCESSING
# ============================================================


def add_observation_noise(observation, rng):

    noisy = np.asarray(observation, dtype=float).copy()

    if noisy.ndim != 2 or noisy.shape[1] < 5:
        raise ValueError(f"Expected observation shape (N,5+), got {noisy.shape}")

    if len(noisy) > 1:
        valid = noisy[1:, 0] > 0.5

        count = int(valid.sum())

        if count:
            noisy[1:, 1][valid] += rng.normal(0, POSITION_NOISE, count)

            noisy[1:, 2][valid] += rng.normal(0, POSITION_NOISE, count)

            noisy[1:, 3][valid] += rng.normal(0, VELOCITY_NOISE, count)

            noisy[1:, 4][valid] += rng.normal(0, VELOCITY_NOISE, count)

    return noisy


def extract_ego_state(observation):

    ego = observation[0]

    return np.asarray(
        [
            ego[1],
            ego[2],
            ego[3],
            ego[4],
        ],
        dtype=float,
    )


# ============================================================
# OBSTACLE TRACKING AND CLASSIFICATION
# ============================================================


class ObstacleTracker:
    def __init__(self):

        self.tracks = []

        self.next_id = 0

        self.max_track_distance = 15.0

    def update(self, observation, step):

        # Remove tracks that have not been observed recently.
        self.tracks = [track for track in self.tracks if step - track.last_seen <= 3]

        detected = []

        for row in observation[1:]:
            presence, x, y, vx, vy = row[:5]

            if presence < 0.5:
                continue

            if abs(x - observation[0, 1]) > SENSOR_RANGE:
                continue

            detected.append(np.asarray([x, y, vx, vy], dtype=float))

        updated_tracks = []

        used_tracks = set()

        for detection in detected:
            x, y, vx, vy = detection

            best_track = None
            best_distance = float("inf")

            for track in self.tracks:
                if track.track_id in used_tracks:
                    continue

                distance = np.linalg.norm(detection[:2] - track.position())

                if distance < best_distance:
                    best_distance = distance
                    best_track = track

            if best_track is not None and best_distance < self.max_track_distance:
                track = best_track

                displacement = np.linalg.norm(
                    detection[:2] - np.array([track.previous_x, track.previous_y])
                )

                measured_speed = np.linalg.norm([vx, vy])

                # Class likelihoods based on motion evidence.
                #
                # These are intentionally simple initial models.
                # More sophisticated classification can be learned
                # from larger datasets.

                if displacement < 0.8 and measured_speed < 0.8:
                    likelihood = np.array([0.90, 0.03, 0.07])

                elif measured_speed > 1.5:
                    likelihood = np.array([0.03, 0.90, 0.07])

                else:
                    likelihood = np.array([0.20, 0.30, 0.50])

                probabilities = track.class_probabilities * likelihood

                probabilities /= probabilities.sum()

                track.class_probabilities = probabilities

                track.previous_x = track.x
                track.previous_y = track.y

                track.x = float(x)
                track.y = float(y)

                track.vx = float(vx)
                track.vy = float(vy)

                track.last_seen = step

                used_tracks.add(track.track_id)

            else:
                track = ObstacleTrack(
                    track_id=self.next_id,
                    x=float(x),
                    y=float(y),
                    vx=float(vx),
                    vy=float(vy),
                    class_probabilities=np.array([0.33, 0.33, 0.34]),
                    last_seen=step,
                    previous_x=float(x),
                    previous_y=float(y),
                )

                self.next_id += 1

            updated_tracks.append(track)

        # Retain recently lost tracks briefly.
        for track in self.tracks:
            if track.track_id not in used_tracks:
                if step - track.last_seen <= 2:
                    updated_tracks.append(track)

        self.tracks = updated_tracks

        return self.to_array()

    """
    def to_array(self):

        result = np.zeros((MAX_OBSTACLES, 6), dtype=float)

        for i, track in enumerate(self.tracks[:MAX_OBSTACLES]):
            class_id = int(np.argmax(track.class_probabilities))

            result[i] = [
                1.0,
                track.x,
                track.y,
                track.vx,
                track.vy,
                class_id,
            ]

        return result
    """

    def to_array(self):

        result = np.zeros((MAX_OBSTACLES, 6), dtype=float)

        # Sort by distance from the ego vehicle.
        # The ego position is obtained from the latest tracks'
        # observations indirectly, so use the most recent ego
        # position stored by the tracker.

        tracks = sorted(self.tracks, key=lambda t: t.x)

        for i, track in enumerate(tracks[:MAX_OBSTACLES]):
            class_id = int(np.argmax(track.class_probabilities))

            result[i] = [1.0, track.x, track.y, track.vx, track.vy, class_id]

        return result


# ============================================================
# WORLD STATE
# ============================================================

STATE_SIZE = 4 + MAX_OBSTACLES * 6


def create_world_state(observation, obstacle_array):

    ego = extract_ego_state(observation)

    state = np.zeros(STATE_SIZE, dtype=float)

    state[:4] = ego

    state[4:] = obstacle_array.flatten()

    return state


def get_ego(state):

    return state[:4]


def get_obstacles(state):

    return state[4:].reshape(MAX_OBSTACLES, 6)


# ============================================================
# PARTICLE BELIEF
# ============================================================


class ParticleBelief:
    def __init__(self, rng):

        self.rng = rng

        self.particles = np.zeros((N_PARTICLES, STATE_SIZE), dtype=float)

        self.weights = np.ones(N_PARTICLES) / N_PARTICLES

        self.initialised = False

    def initialise(self, state):

        self.particles = np.repeat(state[None, :], N_PARTICLES, axis=0)

        self._add_noise()

        self.weights.fill(1.0 / N_PARTICLES)

        self.initialised = True

    def _add_noise(self):

        self.particles[:, 0] += self.rng.normal(0, 0.2, N_PARTICLES)

        self.particles[:, 1] += self.rng.normal(0, 0.2, N_PARTICLES)

        self.particles[:, 2] += self.rng.normal(0, 0.15, N_PARTICLES)

        self.particles[:, 3] += self.rng.normal(0, 0.15, N_PARTICLES)

        for particle in self.particles:
            obstacles = get_obstacles(particle)

            for obstacle in obstacles:
                if obstacle[0] < 0.5:
                    continue

                obstacle[1] += self.rng.normal(0, 0.8)
                obstacle[2] += self.rng.normal(0, 0.8)

                obstacle[3] += self.rng.normal(0, 0.3)
                obstacle[4] += self.rng.normal(0, 0.3)

                if self.rng.random() < 0.1:
                    obstacle[5] = self.rng.choice(
                        [STATIC, DYNAMIC_VEHICLE, UNKNOWN_DYNAMIC]
                    )

    def update(self, observed_state, model=None, previous_action=None):

        if not self.initialised:
            self.initialise(observed_state)

            return

        # ------------------------------------------------
        # 1. PREDICTION
        # ------------------------------------------------

        if model is not None and previous_action is not None:
            predicted = np.asarray(
                [model.sample(particle, previous_action) for particle in self.particles]
            )

        else:
            predicted = self.particles.copy()

        # ------------------------------------------------
        # 2. OBSERVATION LIKELIHOOD
        # ------------------------------------------------

        errors = predicted - observed_state[None, :]

        # Ego measurement likelihood.
        ego_error = np.sum(
            (errors[:, :4] / np.array([1.0, 1.0, 0.5, 0.5])) ** 2, axis=1
        )

        # Obstacle measurement likelihood.
        obstacle_error = np.zeros(N_PARTICLES)

        for i in range(N_PARTICLES):
            predicted_obs = get_obstacles(predicted[i])

            observed_obs = get_obstacles(observed_state)

            valid = (predicted_obs[:, 0] > 0.5) & (observed_obs[:, 0] > 0.5)

            if valid.any():
                position_error = np.sum(
                    (predicted_obs[valid, 1:3] - observed_obs[valid, 1:3]) ** 2
                )

                velocity_error = np.sum(
                    (predicted_obs[valid, 3:5] - observed_obs[valid, 3:5]) ** 2
                )

                class_error = np.sum(predicted_obs[valid, 5] != observed_obs[valid, 5])

                obstacle_error[i] = (
                    position_error / 4.0 + velocity_error + class_error * 2.0
                )

        # ------------------------------------------------
        # 3. WEIGHT UPDATE
        # ------------------------------------------------

        log_weights = (
            np.log(self.weights + 1e-300) - 0.5 * ego_error - 0.5 * obstacle_error
        )

        log_weights -= np.max(log_weights)

        weights = np.exp(log_weights)

        if weights.sum() <= 1e-300:
            self.initialise(observed_state)

            return

        self.weights = weights / weights.sum()

        # ------------------------------------------------
        # 4. RESAMPLING
        # ------------------------------------------------

        effective_particles = 1.0 / np.sum(self.weights**2)

        if effective_particles < N_PARTICLES * 0.7:
            indices = self.rng.choice(
                N_PARTICLES, size=N_PARTICLES, replace=True, p=self.weights
            )

            self.particles = predicted[indices].copy()

            self.weights.fill(1.0 / N_PARTICLES)

        else:
            self.particles = predicted

        # ------------------------------------------------
        # 5. REJUVENATION
        # ------------------------------------------------

        self._add_noise()

    def sample(self):

        index = self.rng.choice(N_PARTICLES, p=self.weights)

        return self.particles[index].copy()


"""
class ParticleBelief:
    def __init__(self, rng):

        self.rng = rng

        self.particles = np.zeros((N_PARTICLES, STATE_SIZE), dtype=float)

    def initialise(self, state):

        for i in range(N_PARTICLES):
            particle = state.copy()

            # Ego state uncertainty.
            particle[0] += self.rng.normal(0, 0.2)
            particle[1] += self.rng.normal(0, 0.2)

            particle[2] += self.rng.normal(0, 0.1)
            particle[3] += self.rng.normal(0, 0.1)

            obstacles = get_obstacles(particle)

            for obstacle in obstacles:
                if obstacle[0] < 0.5:
                    continue

                # Position uncertainty.
                obstacle[1] += self.rng.normal(0, 1.0)
                obstacle[2] += self.rng.normal(0, 1.0)

                # Velocity uncertainty.
                obstacle[3] += self.rng.normal(0, 0.5)
                obstacle[4] += self.rng.normal(0, 0.5)

                # Sample obstacle class from its current
                # classification belief.
                #
                # The tracker supplies the most likely class;
                # the particle introduces classification ambiguity.

                class_id = int(obstacle[5])

                if self.rng.random() < 0.15:
                    class_id = int(
                        self.rng.choice([STATIC, DYNAMIC_VEHICLE, UNKNOWN_DYNAMIC])
                    )

                obstacle[5] = class_id

            self.particles[i] = particle

    def update(self, observed_state):

        # Rejuvenate particles around the new noisy observation.
        #
        # This is a bootstrap-style observation update baseline.
        # It does not yet implement a full Bayesian data-association
        # filter for persistent obstacle identities.

        self.initialise(observed_state)

    def sample(self):

        index = self.rng.integers(0, len(self.particles))

        return self.particles[index].copy()
"""

# ============================================================
# ONLINE TRANSITION MODEL
# ============================================================


class OnlineTransitionModel:
    def __init__(self, rng):

        self.rng = rng

        self.data = defaultdict(list)

        self.total_samples = 0

    def add(self, state, action, next_state):

        bucket = self.data[int(action)]

        bucket.append((state.copy(), next_state.copy()))

        if len(bucket) > MAX_MODEL_SAMPLES:
            del bucket[: len(bucket) - MAX_MODEL_SAMPLES]

        self.total_samples += 1

    def distance(self, a, b):

        ego_scale = np.array([30.0, 4.0, 8.0, 3.0])

        ego_cost = np.sum(((a[:4] - b[:4]) / ego_scale) ** 2)

        obs_a = get_obstacles(a)
        obs_b = get_obstacles(b)

        valid_a = obs_a[:, 0] > 0.5
        valid_b = obs_b[:, 0] > 0.5

        if valid_a.any() and valid_b.any():
            # Compare sorted obstacle configurations.
            oa = obs_a[valid_a]
            ob = obs_b[valid_b]

            count = min(len(oa), len(ob))

            obstacle_cost = (
                np.mean(np.sum((oa[:count, 1:5] - ob[:count, 1:5]) ** 2, axis=1))
                / 100.0
            )

        else:
            obstacle_cost = 0.0

        return ego_cost + obstacle_cost

    def prior(self, state, action):

        result = state.copy()

        ego = get_ego(result)

        x, y, vx, vy = ego

        acceleration = {
            0: 0.0,
            1: 1.0,
            2: 2.5,
            3: -1.0,
            4: -2.5,
            5: 0.0,
            6: 0.0,
            7: 0.0,
            8: 0.0,
            9: 0.0,
        }[action]

        old_vx = vx

        vx = max(0.0, vx + acceleration * DT)

        # Lane-change prior.
        if action in (5, 6):
            y += LANE_WIDTH

        elif action in (7, 8):
            y -= LANE_WIDTH

        x += vx * DT

        ego[:] = [x, y, vx, vy]

        obstacles = get_obstacles(result)

        for obstacle in obstacles:
            if obstacle[0] < 0.5:
                continue

            class_id = int(obstacle[5])

            if class_id == STATIC:
                continue

            obstacle[1] += obstacle[3] * DT
            obstacle[2] += obstacle[4] * DT

            if class_id == UNKNOWN_DYNAMIC:
                obstacle[1] += self.rng.normal(0, 1.0)

                obstacle[2] += self.rng.normal(0, 0.5)

        return result

    def sample(self, state, action):

        bucket = self.data[int(action)]

        if len(bucket) < MIN_MODEL_SAMPLES:
            return self.prior(state, action)

        before = np.asarray([item[0] for item in bucket])

        distances = np.asarray([self.distance(s, state) for s in before])

        nearest = np.argsort(distances)[: min(7, len(bucket))]

        weights = 1.0 / (distances[nearest] + 0.05)

        weights /= weights.sum()

        selected = int(self.rng.choice(nearest, p=weights))

        observed_before, observed_after = bucket[selected]

        # Begin with a physical prior.
        result = self.prior(state, action)

        # Learn the ego transition residual.
        learned_ego_delta = observed_after[:4] - observed_before[:4]

        result[:4] = state[:4] + learned_ego_delta

        # Keep the simulated ego speed nonnegative.
        result[2] = max(0.0, result[2])

        # Preserve current obstacle identities and propagate
        # their motion using the physical motion model.
        #
        # This avoids copying obstacle positions from an
        # unrelated historical scenario.

        return result


"""
class OnlineTransitionModel:
    def __init__(self, rng):

        self.rng = rng

        self.data = defaultdict(list)

        self.total_samples = 0

        self.max_samples = MAX_MODEL_SAMPLES

    def add(self, state, action, next_state):

        bucket = self.data[int(action)]

        bucket.append((state.copy(), next_state.copy()))

        if len(bucket) > self.max_samples:
            del bucket[: len(bucket) - self.max_samples]

        self.total_samples += 1

    def distance(self, a, b):

        # Compare ego states and approximate obstacle configuration.

        ego_cost = np.sum(((a[:4] - b[:4]) / np.array([30.0, 4.0, 8.0, 3.0])) ** 2)

        obs_a = get_obstacles(a)
        obs_b = get_obstacles(b)

        valid_a = obs_a[:, 0] > 0.5
        valid_b = obs_b[:, 0] > 0.5

        # The obstacle layout is represented compactly here.
        # Full persistent identity matching is handled separately
        # by the obstacle tracker.

        if valid_a.any() and valid_b.any():
            xa = np.mean(obs_a[valid_a, 1:3], axis=0)
            xb = np.mean(obs_b[valid_b, 1:3], axis=0)

            obstacle_cost = np.sum(((xa - xb) / 30.0) ** 2)

        else:
            obstacle_cost = 0.0

        return ego_cost + obstacle_cost

    def prior(self, state, action):

        next_state = state.copy()

        ego = get_ego(next_state)

        x, y, vx, vy = ego

        # Simplified ego kinematic model.

        acceleration = {
            0: 0.0,
            1: 1.0,
            2: 2.5,
            3: -1.0,
            4: -2.5,
            5: 0.0,
            6: 0.0,
            7: 0.0,
            8: 0.0,
            9: 0.0,
        }[action]

        vx = max(0.0, vx + acceleration * DT)

        if action in (5, 6):
            y += LANE_WIDTH

        elif action in (7, 8):
            y -= LANE_WIDTH

        x += vx * DT

        ego[:] = [
            x,
            y,
            vx,
            vy,
        ]

        obstacles = get_obstacles(next_state)

        for obstacle in obstacles:
            if obstacle[0] < 0.5:
                continue

            obstacle_class = int(obstacle[5])

            if obstacle_class == STATIC:
                # Static obstacles remain in place.
                continue

            # Constant-velocity approximation.
            obstacle[1] += obstacle[3] * DT
            obstacle[2] += obstacle[4] * DT

            # Unknown agents have additional motion uncertainty.
            if obstacle_class == UNKNOWN_DYNAMIC:
                obstacle[1] += self.rng.normal(0, 1.0)
                obstacle[2] += self.rng.normal(0, 0.5)

        return next_state

    def sample(self, state, action):

        bucket = self.data[int(action)]

        if len(bucket) < MIN_MODEL_SAMPLES:
            return self.prior(state, action)

        before = np.asarray([item[0] for item in bucket])

        distances = np.asarray([self.distance(s, state) for s in before])

        nearest = np.argsort(distances)[: min(7, len(bucket))]

        weights = 1.0 / (distances[nearest] + 0.05)

        weights /= weights.sum()

        selected = self.rng.choice(nearest, p=weights)

        observed_before, observed_after = bucket[selected]

        # Learn the ego transition from actual experience.
        #
        # Obstacle motion is propagated using the current particle's
        # obstacle state to avoid copying unrelated obstacle layouts.

        result = self.prior(state, action)

        learned_delta = observed_after[:4] - observed_before[:4]

        result[:4] = state[:4] + learned_delta

        return result
"""

# ============================================================
# REWARD FUNCTION
# ============================================================

COLLISION_REWARD = -200.0
GOAL_REWARD = 200.0


def check_collision(state):

    ego = get_ego(state)

    ego_x, ego_y, ego_vx, ego_vy = ego

    obstacles = get_obstacles(state)

    for obstacle in obstacles:
        if obstacle[0] < 0.5:
            continue

        ox, oy, ovx, ovy = obstacle[1:5]

        dx = ox - ego_x
        dy = oy - ego_y

        # Relative velocity.
        relative_vx = ovx - ego_vx
        relative_vy = ovy - ego_vy

        # Current collision.
        if abs(dx) < 5.0 and abs(dy) < 2.2:
            return True

        # Predict future collision.
        relative_speed_sq = relative_vx**2 + relative_vy**2

        if relative_speed_sq < 0.01:
            continue

        # Time of closest approach.
        t = -(dx * relative_vx + dy * relative_vy) / relative_speed_sq

        t = np.clip(t, 0.0, 3.0)

        future_dx = dx + relative_vx * t
        future_dy = dy + relative_vy * t

        if abs(future_dx) < 5.0 and abs(future_dy) < 2.5:
            return True

    return False


def terminal_or_reward(previous_state, next_state, action, goal_x):

    ego_before = get_ego(previous_state)
    ego_after = get_ego(next_state)

    old_x = ego_before[0]

    x, y, vx, vy = ego_after

    # Collision is checked AFTER the transition.
    if check_collision(next_state):
        return COLLISION_REWARD

    # Reaching the destination is terminal.
    if x >= goal_x:
        return GOAL_REWARD

    # Actual progress toward destination.
    progress = max(0.0, x - old_x)

    reward = 5.0 * progress

    # Time penalty.
    reward -= 2.0

    # Penalize unnecessary lane changes.
    if action in (5, 6, 7, 8):
        reward -= 2.0

    # Encourage reasonable speed.
    if vx < 8:
        reward -= 3.0

    elif vx > 15:
        reward += 1.0

    obstacles = get_obstacles(next_state)

    # Collision-risk penalty.
    for obstacle in obstacles:
        if obstacle[0] < 0.5:
            continue

        dx = obstacle[1] - x

        dy = abs(obstacle[2] - y)

        if dx <= 0 or dx > 50:
            continue

        if dy < 2.5:
            if dx < 8:
                reward -= 50

            elif dx < 15:
                reward -= 20

            elif dx < 30:
                reward -= 8

    return reward


"""

def terminal_or_reward(state, action, goal_x):

    ego = get_ego(state)

    x, y, vx, vy = ego

    if check_collision(state):
        return COLLISION_REWARD

    if x >= goal_x:
        return GOAL_REWARD

    obstacles = get_obstacles(state)

    # Progress toward destination.
    reward = 2.0 * max(0.0, vx)

    # Penalize additional time spent.
    reward -= 1.0

    # Penalize unnecessary lateral movement.
    if action in (5, 6, 7, 8):
        reward -= 1.0

    # Small preference for maintaining reasonable speed.
    if vx > 15:
        reward += 1.0

    # Evaluate forward collision risk.
    for obstacle in obstacles:
        if obstacle[0] < 0.5:
            continue

        dx = obstacle[1] - x
        dy = abs(obstacle[2] - y)

        if dx <= 0 or dx > 50:
            continue

        if dy < 2.5:
            if dx < 8:
                reward -= 40

            elif dx < 15:
                reward -= 15

            elif dx < 30:
                reward -= 5

    return reward
"""

# ============================================================
# POMCP TREE
# ============================================================


class TreeNode:
    def __init__(self):

        self.visits = 0

        self.action_visits = {a: 0 for a in ACTIONS}

        self.action_values = {a: 0.0 for a in ACTIONS}

        self.children = {}


# ============================================================
# POMCP PLANNER
# ============================================================


class POMCPPlanner:
    def __init__(self, model, rng, goal_x):

        self.model = model

        self.rng = rng

        self.goal_x = goal_x

    def select_action(self, node):

        unexplored = [a for a in ACTIONS if node.action_visits[a] == 0]

        if unexplored:
            return int(self.rng.choice(unexplored))

        log_n = math.log(max(1, node.visits))

        return max(
            ACTIONS,
            key=lambda a: (
                node.action_values[a]
                + EXPLORATION * math.sqrt(log_n / node.action_visits[a])
            ),
        )

    def rollout(self, state, depth):

        if depth <= 0:
            return 0.0

        ego = get_ego(state)

        x, y, vx, vy = ego

        obstacles = get_obstacles(state)

        dangerous = False

        for obstacle in obstacles:
            if obstacle[0] < 0.5:
                continue

            dx = obstacle[1] - x
            dy = abs(obstacle[2] - y)

            if 0 < dx < 40 and dy < 2.5:
                dangerous = True
                break

        # Conservative heuristic rollout.
        if dangerous:
            if vx > 12:
                action = 3

            else:
                action = 5

        else:
            action = 0

        next_state = self.model.sample(state, action)

        reward = terminal_or_reward(state, next_state, action, self.goal_x)

        if reward <= COLLISION_REWARD:
            return reward

        if reward >= GOAL_REWARD:
            return reward

        return reward + DISCOUNT * self.rollout(next_state, depth - 1)

    def simulate(self, state, node, depth):

        if depth <= 0:
            return 0.0

        action = self.select_action(node)

        next_state = self.model.sample(state, action)

        # Evaluate the successor state.
        reward = terminal_or_reward(state, next_state, action, self.goal_x)

        if reward <= COLLISION_REWARD:
            total = reward

        elif reward >= GOAL_REWARD:
            total = reward

        else:
            ego = get_ego(next_state)

            obstacles = get_obstacles(next_state)

            forward = obstacles[(obstacles[:, 0] > 0.5) & (obstacles[:, 1] > ego[0])]

            # Use several nearby obstacles in the observation key.
            if len(forward):
                forward = sorted(forward, key=lambda o: o[1] - ego[0])

                nearest = forward[:3]

                obstacle_key = tuple(
                    (
                        int((o[1] - ego[0]) // 10),
                        int((o[2] - ego[1]) // LANE_WIDTH),
                        int(o[5]),
                    )
                    for o in nearest
                )

            else:
                obstacle_key = ()

            obs_key = (int(round(ego[1] / LANE_WIDTH)), int(ego[2] // 5), obstacle_key)

            key = (action, obs_key)

            if key not in node.children:
                node.children[key] = TreeNode()

                future = self.rollout(next_state, depth - 1)

            else:
                future = self.simulate(next_state, node.children[key], depth - 1)

            total = reward + DISCOUNT * future

        # Update UCB statistics.
        node.visits += 1

        node.action_visits[action] += 1

        n = node.action_visits[action]

        node.action_values[action] += (total - node.action_values[action]) / n

        return total

    def plan(self, particles):

        root = TreeNode()

        for _ in range(POMCP_SIMULATIONS):
            index = self.rng.integers(len(particles))

            state = particles[index].copy()

            self.simulate(state, root, POMCP_HORIZON)

        return max(ACTIONS, key=lambda a: root.action_values[a])


# ============================================================
# AGENT
# ============================================================


def safety_shield(action, state):

    ego = get_ego(state)

    ego_x, ego_y, ego_vx, ego_vy = ego

    obstacles = get_obstacles(state)

    speed = max(0.0, ego_vx)

    reaction_time = 1.0
    braking_acceleration = 5.0
    safety_margin = 6.0

    stopping_distance = (
        speed * reaction_time + speed**2 / (2 * braking_acceleration) + safety_margin
    )

    def lane_is_clear(target_y):

        for obstacle in obstacles:
            if obstacle[0] < 0.5:
                continue

            ox, oy, ovx, ovy = obstacle[1:5]

            dx = ox - ego_x

            dy = abs(oy - target_y)

            # Check occupancy of the target lane.
            if -8 < dx < 35 and dy < 2.5:
                return False

        return True

    # Check whether the requested lane change is safe.
    if action in (5, 6):
        target_y = ego_y + LANE_WIDTH

        if not lane_is_clear(target_y):
            return 4

    elif action in (7, 8):
        target_y = ego_y - LANE_WIDTH

        if not lane_is_clear(target_y):
            return 4

    # Check the current lane.
    emergency = False

    for obstacle in obstacles:
        if obstacle[0] < 0.5:
            continue

        ox, oy, ovx, ovy = obstacle[1:5]

        dx = ox - ego_x

        dy = abs(oy - ego_y)

        if dx <= 0 or dy >= 2.5:
            continue

        closing_speed = ego_vx - ovx

        if closing_speed <= 0:
            continue

        ttc = dx / max(closing_speed, 0.1)

        if ttc < 2.5 or dx < stopping_distance:
            emergency = True

            break

    if emergency:
        # Attempt a safe lane change before braking.
        if lane_is_clear(ego_y + LANE_WIDTH):
            return 5

        if lane_is_clear(ego_y - LANE_WIDTH):
            return 7

        return 4

    return action


"""

def safety_shield(action, state):

    ego = get_ego(state)

    ego_x, ego_y, ego_vx, ego_vy = ego

    obstacles = get_obstacles(state)

    # Conservative assumptions.
    reaction_time = 1.5
    braking_acceleration = 4.0
    safety_margin = 8.0

    speed = max(0.0, ego_vx)

    stopping_distance = (
        speed * reaction_time + speed**2 / (2.0 * braking_acceleration) + safety_margin
    )

    emergency = False
    nearby_lane_blockage = False

    for obstacle in obstacles:
        if obstacle[0] < 0.5:
            continue

        ox, oy, ovx, ovy = obstacle[1:5]

        dx = ox - ego_x
        dy = abs(oy - ego_y)

        # Same-lane obstacle.
        if dy < 2.5 and dx > 0:
            closing_speed = ego_vx - ovx

            if closing_speed > 0:
                ttc = dx / max(closing_speed, 0.1)

                if ttc < 2.5 or dx < stopping_distance:
                    emergency = True

        # Obstacle close to an adjacent lane.
        if 0 < dx < 30 and 2.0 < dy < 6.5:
            nearby_lane_blockage = True

    # Emergency braking takes priority.
    if emergency:
        return 4

    # Avoid unnecessary lane changes near other vehicles.
    if action in (5, 6, 7, 8):
        if nearby_lane_blockage:
            return 4

    return action

"""


class AdaptivePOMCPAgent:
    def __init__(self, seed, goal_x):

        self.rng = np.random.default_rng(seed)

        self.model = OnlineTransitionModel(self.rng)

        self.belief = ParticleBelief(self.rng)

        self.planner = POMCPPlanner(self.model, self.rng, goal_x)

        self.goal_x = goal_x

        self.previous_state = None

        self.previous_action = None

        self.current_state = None

        self.initialised = False

    def observe_and_learn(self, state):

        self.belief.update(
            observed_state=state, model=self.model, previous_action=self.previous_action
        )

        self.current_state = state.copy()

    def choose_action(self):

        action = self.planner.plan(self.belief.particles)

        action = safety_shield(action, self.current_state)

        self.previous_state = self.current_state.copy()

        self.previous_action = int(action)

        return int(action)

    # def choose_action(self):

    #     action = self.planner.plan(self.belief.particles)

    #     # Safety override for an imminent same-lane collision.
    #     #
    #     # This is a conservative simulation guard, not a substitute
    #     # for a formally verified safety controller.

    #     ego = get_ego(self.current_state)

    #     obstacles = get_obstacles(self.current_state)

    #     for obstacle in obstacles:
    #         if obstacle[0] < 0.5:
    #             continue

    #         dx = obstacle[1] - ego[0]

    #         dy = abs(obstacle[2] - ego[1])

    #         if 0 < dx < 10 and dy < 2.5:
    #             action = 3

    #             break

    #     self.previous_state = self.current_state.copy()

    #     self.previous_action = int(action)

    #     return int(action)


# ============================================================
# RANDOM SCENARIO GENERATION
# ============================================================


def generate_random_obstacles(base_env, seed):

    rng = np.random.default_rng(seed)

    road = base_env.road

    ego = base_env.controlled_vehicles[0]

    ego_x = float(ego.position[0])

    static_count = int(rng.integers(1, 3))

    dynamic_count = int(rng.integers(1, 2))

    static_positions = rng.choice(
        np.arange(100, 300, 20), size=static_count, replace=False
    )

    static_info = []

    dynamic_info = []

    # --------------------------------------------------------
    # STATIC OBSTACLES
    # --------------------------------------------------------

    for longitudinal in static_positions:
        lane_id = int(rng.integers(0, 3))

        lane_index = ("0", "1", lane_id)

        lane = road.network.get_lane(lane_index)

        position = lane.position(ego_x + float(longitudinal), 0)

        obstacle = Obstacle(road, position)

        road.objects.append(obstacle)

        static_info.append({"distance": float(longitudinal), "lane": lane_id})

    # --------------------------------------------------------
    # DYNAMIC VEHICLES
    # --------------------------------------------------------

    for _ in range(dynamic_count):
        longitudinal = float(rng.uniform(100, 300))

        lane_id = int(rng.integers(0, 3))

        speed = float(rng.uniform(10, 25))

        lane_index = ("0", "1", lane_id)

        vehicle = IDMVehicle.make_on_lane(
            road, lane_index, longitudinal=ego_x + longitudinal, speed=speed
        )

        road.vehicles.append(vehicle)

        dynamic_info.append({"distance": longitudinal, "lane": lane_id, "speed": speed})

    print("\n========== SCENARIO ==========")

    print("Static obstacles:")

    for item in static_info:
        print(item)

    print("\nDynamic vehicles:")

    for item in dynamic_info:
        print(item)

    print("==============================\n")

    return static_info, dynamic_info


# ============================================================
# ENVIRONMENT
# ============================================================


def create_env():

    return gym.make("highway-v0", config=CONFIG, render_mode="human")


# ============================================================
# EPISODE STATISTICS
# ============================================================


@dataclass
class EpisodeStatistics:
    steps: int = 0

    collisions: int = 0

    goal_reached: bool = False

    total_reward: float = 0.0

    distance_travelled: float = 0.0

    lane_changes: int = 0

    def display(self, model_samples):

        print("\n========== EPISODE SUMMARY ==========")

        print("Steps:", self.steps)

        print("Goal reached:", self.goal_reached)

        print("Collisions:", self.collisions)

        print("Total reward:", round(self.total_reward, 2))

        print("Distance travelled:", round(self.distance_travelled, 2))

        print("Lane changes:", self.lane_changes)

        print("Learned transitions:", model_samples)

        print("=====================================\n")


# ============================================================
# MAIN EXECUTION
# ============================================================


def run(seed=SEED):

    env = create_env()

    rng = np.random.default_rng(seed)

    statistics = EpisodeStatistics()

    try:
        observation, info = env.reset(seed=seed)

        base_env = env.unwrapped

        # Generate random obstacles after reset.
        generate_random_obstacles(base_env, seed)

        # Refresh observations after adding obstacles.
        observation = base_env.observation_type.observe()

        ego = extract_ego_state(observation)

        start_x = float(ego[0])

        goal_x = start_x + GOAL_DISTANCE

        print("Starting position:", start_x)

        print("Goal position:", goal_x)

        agent = AdaptivePOMCPAgent(seed + 100, goal_x)

        tracker = ObstacleTracker()

        step = 0

        terminated = False

        truncated = False

        previous_x = start_x

        while not (terminated or truncated):
            # ------------------------------------------------
            # 1. OBSERVATION
            # ------------------------------------------------

            noisy_observation = add_observation_noise(observation, rng)

            # ------------------------------------------------
            # 2. OBSTACLE TRACKING
            # ------------------------------------------------

            obstacle_array = tracker.update(noisy_observation, step)

            # ------------------------------------------------
            # 3. BUILD STATE
            # ------------------------------------------------

            state = create_world_state(noisy_observation, obstacle_array)

            # ------------------------------------------------
            # 4. UPDATE BELIEF
            # ------------------------------------------------

            agent.observe_and_learn(state)

            # ------------------------------------------------
            # 5. POMCP DECISION
            # ------------------------------------------------

            high_level_action = agent.choose_action()

            # Safety shield has already been applied.
            native_action = NATIVE_ACTION[high_level_action]

            print(
                f"\nStep {step:04d} | "
                f"Action: {ACTION_NAMES[high_level_action]} | "
                f"Obstacles: {len(tracker.tracks)} | "
                f"Model samples: {agent.model.total_samples}"
            )

            # ------------------------------------------------
            # 6. EXECUTE ONE ENVIRONMENT STEP
            # ------------------------------------------------

            old_state = state.copy()

            observation, reward, terminated, truncated, info = env.step(native_action)

            step += 1

            # ------------------------------------------------
            # 7. PROCESS NEW OBSERVATION
            # ------------------------------------------------

            noisy_observation = add_observation_noise(observation, rng)

            obstacle_array = tracker.update(noisy_observation, step)

            new_state = create_world_state(noisy_observation, obstacle_array)

            # ------------------------------------------------
            # 8. ONLINE MODEL LEARNING
            # ------------------------------------------------

            # Record the action actually executed.
            agent.model.add(old_state, high_level_action, new_state)

            # The next belief update will use this action.
            agent.previous_state = old_state.copy()

            agent.previous_action = high_level_action

            state = new_state

            agent.current_state = state.copy()

            # ------------------------------------------------
            # 9. STATISTICS
            # ------------------------------------------------

            ego = get_ego(state)

            current_x = float(ego[0])

            statistics.distance_travelled += max(0.0, current_x - previous_x)

            previous_x = current_x

            statistics.total_reward += float(reward)

            statistics.steps += 1

            if high_level_action in (5, 6, 7, 8):
                statistics.lane_changes += 1

            # ------------------------------------------------
            # 10. TERMINATION CONDITIONS
            # ------------------------------------------------

            if base_env.controlled_vehicles[0].crashed:
                statistics.collisions = 1

                terminated = True

            if current_x >= goal_x:
                statistics.goal_reached = True

                terminated = True

            # ------------------------------------------------
            # 11. DISPLAY
            # ------------------------------------------------

            if step % 10 == 0:
                print(
                    f"Position: ({ego[0]:.1f}, {ego[1]:.1f}) | "
                    f"Speed: {ego[2]:.1f} m/s | "
                    f"Progress: {ego[0] - start_x:.1f} m | "
                    f"Remaining: {goal_x - ego[0]:.1f} m | "
                    f"Samples: {agent.model.total_samples}"
                )

            env.render()

        # ----------------------------------------------------
        # FINAL RESULTS
        # ----------------------------------------------------

        if base_env.controlled_vehicles[0].crashed:
            statistics.collisions = 1

        statistics.display(agent.model.total_samples)

    finally:
        env.close()


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    run(seed=SEED)
