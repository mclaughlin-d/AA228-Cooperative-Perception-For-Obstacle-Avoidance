import gymnasium as gym
import highway_env
from matplotlib import pyplot as plt
import argparse
import math
import numpy as np
import random
from highway_env.vehicle.behavior import IDMVehicle
from highway_env.vehicle.objects import Obstacle
from highway_env.vehicle.kinematics import Vehicle

# knobs for the simulation
NUM_STEPS = 1000
POSN_X_NOISE = 0.05
POSN_Y_NOISE = 0.05
VEL_X_NOISE = 0.05
VEL_Y_NOISE = 0.05

LANES = 3

MAX_STATIC_OBSTACLES = 3
MAX_DYNAMIC_OBSTACLES = 3

MAX_ANIMAL_X_VEL = 15
MAX_ANIMAL_Y_VEL = 15


# extended from the Vehicle class
# implemented here: https://github.com/Farama-Foundation/HighwayEnv/blob/main/highway_env/vehicle/kinematics.py
class AnimalObstacle(Vehicle):
    LENGTH = 1  # length in meters
    WIDTH = 0.8  # width in meters

    def __init__(
        self,
        road,
        position,
        x_velocity,
        y_velocity,
    ):
        heading = math.atan2(y_velocity, x_velocity)
        speed = np.linalg.norm(np.array([x_velocity, y_velocity]))
        super().__init__(road, position, heading, speed)
        self.vel = np.array([x_velocity, y_velocity]).astype(float)

    def act(self, action=None):
        # don't need this as we don't need to make predictions for this
        pass

    def step(self, dt):
        # TODO: modify behavior to be more random/animal-like
        self.position = self.position + self.vel * dt
        self.on_state_update()


def make_env(controlled_vehicles=1):
    env = gym.make(
        "highway-v0",
        config={
            "screen_width": 1800,
            "screen_height": 300,
            "scaling": 2.5,
            "centering_position": [
                0.15,
                0.5,
            ],
            "lanes_count": LANES,
            "controlled_vehicles": controlled_vehicles,
            "observation": {
                "type": "MultiAgentObservation",
                "observation_config": {
                    "type": "Kinematics",
                    "vehicles_count": 15,
                    # names the features used in observation
                    # here, we observe whether or not grid is occupied, as well as
                    # motion features (velocity and angle)
                    "features": ["presence", "x", "y", "vx", "vy", "cos_h", "sin_h"],
                    "features_range": {
                        "x": [-100, 100],
                        "y": [-100, 100],
                        "vx": [-20, 20],
                        "vy": [-20, 20],
                    },
                    "normalize": False,
                    "include_obstacles": True,
                    "absolute": True,  # TODO: absolute or relative?
                },
            },
            # DiscreteMetaAction is middle layer between discrete and continuous
            "action": {
                "type": "MultiAgentAction",
                "action_config": {
                    "type": "DiscreteMetaAction",
                    "target_speeds": [0, 5, 10, 15, 20, 25, 30],
                },
            },
        },
        render_mode="human",
    )
    return env


def add_noise(observations, seed):
    noisy_observations = []
    for observation in observations:
        obs = observation.copy()
        rng = np.random.default_rng(seed)

        # row 0 is the agent itself, so it is skipped here
        # as we assume the agent knows exactly where itself is

        valid_obs = obs[1:, 0] > 0.5

        valid_idx = np.where(valid_obs)[0] + 1
        added_noise = np.array(
            [
                POSN_X_NOISE,
                POSN_Y_NOISE,
                VEL_X_NOISE,
                VEL_Y_NOISE,
            ]
        )
        obs[valid_idx, 1:5] += rng.normal(0.0, added_noise, size=(len(valid_idx), 4))
        noisy_observations.append(obs)
    return noisy_observations


def add_obstacles(base_env, seed):
    rng = np.random.default_rng(seed)
    road = base_env.road
    base_vehicle_x = float(base_env.controlled_vehicles[0].position[0])
    obstacle_posns = []  # TODO: use this to ensure obstacles don't stack

    # this randomly generates from 1 up to MAX_STATIC_OBSTACLES obstacles
    for _ in range(int(rng.integers(1, MAX_STATIC_OBSTACLES + 1))):
        lane = road.network.get_lane(("0", "1", int(rng.integers(LANES))))
        road.objects.append(
            Obstacle(road, lane.position(base_vehicle_x + rng.uniform(100, 300), 0))
        )
    # this randomly generates from 1 up to MAX_DYNAMIC_OBSTACLES obstacles
    for _ in range(int(rng.integers(1, MAX_DYNAMIC_OBSTACLES + 1))):
        road.vehicles.append(
            AnimalObstacle(
                road,
                [base_vehicle_x + 150, -2.0],  # TODO: best way to generate posn
                rng.integers(1, MAX_ANIMAL_X_VEL),
                rng.integers(1, MAX_ANIMAL_Y_VEL),
            )
        )


def policy(agent_idx, noisy_obs):
    return 1  # 1 = IDLE


def run_simulation(env, seed):

    observations, info = env.reset(seed=seed)

    base_env = env.unwrapped

    add_obstacles(base_env, seed)
    observations = base_env.observation_type.observe()

    simulation_terminated = False

    timestep = 0

    while not simulation_terminated:
        noisy_obs = add_noise(observations, seed)
        ego_state = noisy_obs[0]
        other_states = noisy_obs[1:]  # observations of other agents

        actions = tuple(
            policy(i, noisy_obs[i]) for i in range(len(base_env.controlled_vehicles))
        )
        observations, reward, terminated, truncated, info = env.step(actions)

        if any([v.crashed for v in base_env.controlled_vehicles]):
            simulation_terminated = True
            print("SIMULATION TERMINATED")

        timestep += 1


def main():

    parser = argparse.ArgumentParser(description="Multi-Autonomous Vehicle Simulation")

    parser.add_argument(
        "--controlled_vehicles",
        type=int,
        default=1,
        help="Number of autonomous vehicles in the simulation",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=random.seed(),
        help="Random seed to run the simulation with",
    )

    args = parser.parse_args()

    env = make_env(controlled_vehicles=args.controlled_vehicles)
    seed = args.seed

    run_simulation(env, seed)


if __name__ == "__main__":
    main()
