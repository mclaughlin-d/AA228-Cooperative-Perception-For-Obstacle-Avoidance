from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from perception import Detections


class ObstacleFilter:
    """Particle filter: belief about one object"""

    def __init__(self, z: np.ndarray, sigma: np.ndarray) -> None:
        """z, sigma: first detection ([x,y,vx,vy] and its std dev)"""
        pass

    def predict(self, dt: float) -> None:
        pass

    def update(self, z: np.ndarray, sigma: np.ndarray) -> None:
        """
        z: [x,y,vx,vy]
        sigma: stdev
        """
        pass

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        pass


@dataclass
class Track:
    """The filter for one object, kept across timesteps"""

    filter: ObstacleFilter
    misses: int = 0  # consecutive timesteps without a detection


class FactoredBelief:
    """Agent's belief about all objects across timesteps"""

    def __init__(
        self,
        filter_factory: Callable[[np.ndarray, np.ndarray], ObstacleFilter],
        max_misses: int = 20,
    ) -> None:
        """
        filter_factory: (z, sigma) of the first detection -> a new filter
        max_misses: consecutive timesteps without a detection before a track is dropped
        """
        self.filter_factory = filter_factory
        self.max_misses = max_misses
        self.tracks: dict[int, Track] = {}

    def update(self, detections: Detections, dt: float) -> None:
        """Predict every track forward, then correct with this timestep's detections"""
        for track in self.tracks.values():
            track.filter.predict(dt)
            track.misses += 1

        for index, (z, sigma) in detections.items():
            if index in self.tracks:
                self.tracks[index].filter.update(z, sigma)
                self.tracks[index].misses = 0
            else:
                self.tracks[index] = Track(self.filter_factory(z, sigma))

        self.tracks = {
            i: t for i, t in self.tracks.items() if t.misses <= self.max_misses
        }

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        """One draw of every tracked object: (n, 4) rows of [x, y, vx, vy]"""
        if not self.tracks:
            return np.empty((0, 4))
        return np.array([t.filter.sample(rng) for t in self.tracks.values()])
