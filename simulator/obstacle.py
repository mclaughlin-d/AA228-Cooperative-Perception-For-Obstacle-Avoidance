import highway_env
from highway_env.road.road import Road
from highway_env.vehicle.kinematics import Vehicle
import math
from collections.abc import Sequence
import numpy as np
from enum import Enum


class AnimalObstacle(Vehicle):
    """
    An obstacle which is meant to behave like an Animal on the road.
    """

    LENGTH = 1  # length in meters
    WIDTH = 1  # width in meters

    def __init__(
        self,
        road: Road,
        position: Sequence[float],
        x_velocity: float,
        y_velocity: float,
    ) -> None:
        heading = math.atan2(y_velocity, x_velocity)
        speed = np.linalg.norm(np.array([x_velocity, y_velocity]))
        super().__init__(road, position, heading, speed)
        self.vel = np.array([x_velocity, y_velocity]).astype(float)

    def act(self, action: dict | str | None = None) -> None:
        # don't need this as we don't need to make predictions for this (not an 'agent')
        pass

    def step(self, dt: float) -> None:
        # TODO: modify behavior to be more random/animal-like
        # we can randomly change the velocity, add reversal behavior, etc
        self.position = self.position + self.vel * dt
        self.on_state_update()


class StopAndGoState(Enum):
    DRIVING = 1
    DECELERATING = 2
    STOPPED = 3
    ACCELERATING = 4


class StopAndGoObstacle(Vehicle):
    """
    An Obstacle which is meant to behave like a vehicle which stops frequently.
    """

    def __init__(
        self,
        road: Road,
        position: Sequence[float],
        x_velocity: float,
        stop_interval: int,
        stop_time: int,
        x_acceleration: float,
    ) -> None:
        heading = math.atan2(0, x_velocity)
        speed = np.linalg.norm(np.array([x_velocity, 0]))
        super().__init__(road, position, heading, speed)

        # velocity along the road
        self.vel = np.array([x_velocity, 0]).astype(float)
        self.x_vel_limit = x_velocity
        # how fast/slow the vehicle accelerates
        self.x_acceleration = x_acceleration
        # number of timesteps between stops
        self.stop_interval: int = stop_interval
        # last time this vehicle stopped
        self.last_stop_start_timestep: int = 0  # started decelerating
        self.last_stop_end_timestep: int = 0  # ended decelerating (full stop)
        # total timesteps the vehicle has been running for
        self.total_time: int = 0
        # number of timesteps to stop for
        self.stop_time = stop_time
        # state of the vehicle
        self.state: StopAndGoState = StopAndGoState.DRIVING

    def act(self, action: dict | str | None = None) -> None:
        pass

    def step(self, dt: float) -> None:
        self.total_time += 1

        if self.state == StopAndGoState.ACCELERATING:
            x_vel = max(self.x_vel_limit, self.vel[0] + self.x_acceleration * dt)
            self.vel = np.array([x_vel, 0]).astype(float)

            if x_vel == self.x_vel_limit:
                self.state = StopAndGoState.DRIVING

        elif self.state == StopAndGoState.DECELERATING:
            x_vel = max(0, self.vel[0] - self.x_acceleration * dt)
            self.vel = np.array([x_vel, 0]).astype(float)

            if x_vel == 0:
                self.state = StopAndGoState.STOPPED
                self.last_stop_end_timestep = self.total_time

        elif self.state == StopAndGoState.DRIVING:
            if (
                self.total_time - self.last_stop_end_timestep
            ) % self.stop_interval == 0:
                self.state = StopAndGoState.DECELERATING
                self.last_stop_start_timestep = self.total_time

        elif self.state == StopAndGoState.STOPPED:
            if (self.total_time - self.last_stop_end_timestep) >= self.stop_time:
                self.state = StopAndGoState.ACCELERATING

        self.position = self.position + self.vel * dt
