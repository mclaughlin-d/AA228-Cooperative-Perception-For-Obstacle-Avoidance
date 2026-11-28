import logging
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from perception import Detections

logger = logging.getLogger(__name__)


class ObstacleFilter:
    """
    Particle filter: belief about one object, as N particles of [x, y, vx, vy].
    Same motion model as the planner (solver.step): constant velocity.
    """

    # Floor on sensor std dev of [x, y, vx, vy] in the likelihood
    MIN_SIGMA = np.array([0.1, 0.1, 0.5, 0.5])
    # process noise std dev per sqrt(second) on [x, y, vx, vy]: motion the model misses
    PROCESS_NOISE = np.array([0.1, 0.1, 1.0, 1.0])
    INJECT_FRACTION = 0.05  # share of particles redrawn from each detection

    def __init__(
        self,
        z: np.ndarray,
        sigma: np.ndarray,
        rng: np.random.Generator,
        n_particles: int = 100,
    ) -> None:
        """z, sigma: first detection ([x,y,vx,vy] and its std dev)"""
        self.rng = rng
        self.n = n_particles
        self.particles = self._draw(z, sigma, self.n)

    def predict(self, dt: float) -> None:
        """Move every particle forward dt seconds: constant velocity, then process noise"""
        self.particles[:, 0:2] += self.particles[:, 2:4] * dt
        self.particles += self.rng.normal(
            0.0, self.PROCESS_NOISE * np.sqrt(dt), size=self.particles.shape
        )

    def update(self, z: np.ndarray, sigma: np.ndarray) -> None:
        """
        z: [x,y,vx,vy]
        sigma: stdev
        """
        w = self._weights(z, sigma)
        self._resample(w)
        self._inject(z, sigma)

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        """One particle; weights are uniform after resampling"""
        return self.particles[rng.integers(self.n)].copy()

    def mean(self) -> np.ndarray:
        """Belief mean of [x, y, vx, vy]"""
        return self.particles.mean(axis=0)

    def std(self) -> np.ndarray:
        """Belief std dev of [x, y, vx, vy]"""
        return self.particles.std(axis=0)

    def _draw(self, z: np.ndarray, sigma: np.ndarray, n: int) -> np.ndarray:
        """n particles drawn around a detection"""
        sigma = np.maximum(sigma, self.MIN_SIGMA)
        return z + self.rng.normal(0.0, sigma, size=(n, 4))

    def _weights(self, z: np.ndarray, sigma: np.ndarray) -> np.ndarray:
        """How well each particle matches z: Gaussian likelihood, normalized to sum to 1"""
        sigma = np.maximum(sigma, self.MIN_SIGMA)
        # log space, so tiny likelihoods don't underflow to 0
        log_w = -0.5 * np.sum(((self.particles - z) / sigma) ** 2, axis=1)
        w = np.exp(log_w - log_w.max())
        return w / w.sum()

    def _resample(self, w: np.ndarray) -> None:
        """Copy good particles, drop bad ones: draw N in proportion to weight w"""
        idx = self.rng.choice(self.n, size=self.n, p=w)
        self.particles = self.particles[idx]

    def _inject(self, z: np.ndarray, sigma: np.ndarray) -> None:
        """Replace a few random particles with fresh draws near the detection (against particle depletion)"""
        n_inject = int(self.INJECT_FRACTION * self.n)
        if n_inject > 0:
            slots = self.rng.choice(self.n, size=n_inject, replace=False)
            self.particles[slots] = self._draw(z, sigma, n_inject)


@dataclass
class Track:
    """The filter for one object, kept across timesteps"""

    filter: ObstacleFilter
    misses: int = 0  # consecutive timesteps without a detection


class FactoredBelief:
    """Agent's belief about all objects across timesteps"""

    def __init__(
        self,
        filter_factory: Callable[
            [np.ndarray, np.ndarray, np.random.Generator], ObstacleFilter
        ],
        rng: np.random.Generator,
        max_misses: int = 20,
    ) -> None:
        """
        filter_factory: (z, sigma, rng) of the first detection -> a new filter
        rng: shared by every filter, so runs are reproducible from the seed
        max_misses: consecutive timesteps without a detection before a track is dropped
        """
        self.filter_factory = filter_factory
        self.rng = rng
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
                self.tracks[index] = Track(self.filter_factory(z, sigma, self.rng))

        self.tracks = {
            i: t for i, t in self.tracks.items() if t.misses <= self.max_misses
        }

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        """One draw of every tracked object: (n, 4) rows of [x, y, vx, vy]"""
        if not self.tracks:
            return np.empty((0, 4))
        return np.array([t.filter.sample(rng) for t in self.tracks.values()])

    def log_state(
        self,
        label: str,
        truth: dict[int, np.ndarray],
        detections: Detections,
    ) -> None:
        """
        Debug: compare every track to the true state (which only the simulator knows).

        truth: body index -> true [x, y, vx, vy]
        detections: this timestep's detections, to compare the belief against a raw reading
        Per track: position error of the belief mean vs. the raw detection, the belief's
        position std, and whether the error is within 2 std (calibration).
        """
        if not logger.isEnabledFor(logging.DEBUG):
            return
        for index, track in sorted(self.tracks.items()):
            if index not in truth:
                continue
            mean_err = float(
                np.linalg.norm(track.filter.mean()[0:2] - truth[index][0:2])
            )
            std = float(np.linalg.norm(track.filter.std()[0:2]))
            det = (
                f"{np.linalg.norm(detections[index][0][0:2] - truth[index][0:2]):.2f}"
                if index in detections
                else "-"
            )
            logger.debug(
                f"{label} obj{index} misses={track.misses} "
                f"belief_err={mean_err:.2f} det_err={det} std={std:.2f} "
                f"within_2std={mean_err <= 2 * std}"
            )
