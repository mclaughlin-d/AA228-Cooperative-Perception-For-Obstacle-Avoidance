import highway_env
from highway_env.road.road import Road
from highway_env.vehicle.kinematics import Vehicle
import math
from collections.abc import Sequence
import numpy as np
from enum import Enum


TIME_EPSILON = 1e-9  # timers sum float frame lengths


class AnimalObstacle(Vehicle):
    """
    An obstacle which is meant to behave like an Animal on the road.
    """

    LENGTH = 1.5  # length in meters
    WIDTH = 1.5  # width in meters
    REACTION_DISTANCE = 6  # distance at which animal reacts to vehicle
    SPEED_CHANGE_FACTOR = 2  # factor by which speed increases (or decreases)
    BEHAVIOR_CHANGE_TIME = 1 / 3  # seconds an animal keeps its reaction

    def __init__(
        self,
        road: Road,
        position: Sequence[float],
        x_velocity: float,
        y_velocity: float,
        rng: np.random.Generator,
    ) -> None:
        heading = math.atan2(y_velocity, x_velocity)
        speed = np.linalg.norm(np.array([x_velocity, y_velocity]))
        super().__init__(road, position, heading, speed)

        self.default_speed = self.speed
        self.default_heading = self.heading
        self.total_time = 0
        self.last_time_reacted = None
        self.rng = rng
        self.reacting = False

    def act(self, action: dict | str | None = None) -> None:
        # don't need this as we don't need to make predictions for this (not an 'agent')
        pass

    def _modify_behavior_if_close(self) -> None:
        nearby_vehicles = [
            v
            for v in self.road.vehicles
            if v is not self
            and np.linalg.norm(v.position - self.position) < self.REACTION_DISTANCE
        ]

        if len(nearby_vehicles) == 0:
            return

        action = self.rng.integers(0, 3)
        if action == 0:  # stop
            self.speed = 0
        elif action == 1:  # speed up
            self.speed = self.default_speed * self.SPEED_CHANGE_FACTOR
        elif action == 2:  # reverse direction
            self.heading = self.default_heading + math.pi

        self.last_time_reacted = self.total_time
        self.reacting = True

    def step(self, dt: float) -> None:
        self.total_time += dt  # seconds
        if not self.reacting:
            self._modify_behavior_if_close()
        else:
            if (
                self.last_time_reacted is not None
                and self.total_time - self.last_time_reacted
                >= self.BEHAVIOR_CHANGE_TIME - TIME_EPSILON
            ):
                self.speed = self.default_speed
                self.heading = self.default_heading
                self.last_time_reacted = None
                self.reacting = False

        self.position = self.position + self.velocity * dt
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
        stop_interval: float,
        stop_time: float,
        x_acceleration: float,
    ) -> None:
        heading = math.atan2(0, x_velocity)
        speed = np.linalg.norm(np.array([x_velocity, 0]))
        super().__init__(road, position, heading, speed)

        # velocity along the road
        self.x_vel_limit = x_velocity
        # how fast/slow the vehicle accelerates
        self.x_acceleration = x_acceleration
        # seconds of driving between stops
        self.stop_interval = stop_interval
        # last time this vehicle stopped
        self.last_stop_start_timestep = 0.0  # started decelerating
        self.last_stop_end_timestep = 0.0  # ended decelerating (full stop)
        # seconds the vehicle has been running for
        self.total_time = 0.0
        # seconds to stop for
        self.stop_time = stop_time
        # state of the vehicle
        self.state: StopAndGoState = StopAndGoState.DRIVING

    def act(self, action: dict | str | None = None) -> None:
        pass

    def step(self, dt: float) -> None:
        self.total_time += dt

        if self.state == StopAndGoState.ACCELERATING:
            x_vel = min(self.x_vel_limit, self.speed + self.x_acceleration * dt)
            self.speed = x_vel

            if x_vel == self.x_vel_limit:
                self.state = StopAndGoState.DRIVING
                self.last_stop_end_timestep = self.total_time

        elif self.state == StopAndGoState.DECELERATING:
            x_vel = max(0, self.speed - self.x_acceleration * dt)
            self.speed = x_vel

            if x_vel == 0:
                self.state = StopAndGoState.STOPPED
                self.last_stop_start_timestep = self.total_time

        elif self.state == StopAndGoState.DRIVING:
            if (
                self.total_time - self.last_stop_end_timestep
                >= self.stop_interval - TIME_EPSILON
            ):
                self.state = StopAndGoState.DECELERATING
                self.last_stop_start_timestep = self.total_time

        elif self.state == StopAndGoState.STOPPED:
            if (
                self.total_time - self.last_stop_start_timestep
                >= self.stop_time - TIME_EPSILON
            ):
                self.state = StopAndGoState.ACCELERATING

        # follow the lane's heading, so the vehicle stays in its lane on curved roads
        self.heading = self.lane.heading_at(self.lane.local_coordinates(self.position)[0])
        self.position = self.position + self.velocity * dt
        self.on_state_update()
