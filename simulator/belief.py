import logging
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from common import Detection
from perception import REAR_CUTOFF

logger = logging.getLogger(__name__)

N_PARTICLES = 100
INJECT_FRACTION = 0.05  # share of particles redrawn from each detection; 0 = plain 19.6


class MotionModel(Protocol):
    """How objects move between timesteps: the transition model T(s' | s)"""

    def propagate(
        self, particles: np.ndarray, dt: float, rng: np.random.Generator
    ) -> np.ndarray:
        """(n, 4) particles of [x, y, vx, vy] now -> (n, 4) particles dt seconds later"""
        ...


class ObservationModel(Protocol):
    """How detections relate to the true state: the observation model O(z | s)"""

    def log_likelihood(
        self, particles: np.ndarray, z: np.ndarray, sigma: np.ndarray
    ) -> np.ndarray:
        """(n,) log O(z | particle) for each of the (n, 4) particles, up to a constant"""
        ...

    def draw(
        self, z: np.ndarray, sigma: np.ndarray, n: int, rng: np.random.Generator
    ) -> np.ndarray:
        """(n, 4) states consistent with detection z"""
        ...


class ObstacleFilter:
    """
    Particle filter: belief about one object, as N particles of [x, y, vx, vy]
    (Kochenderfer et al., Algorithms for Decision Making, 19.6, with injection from 19.7).
    How objects move and how detections are scored come from the models passed in.
    """

    def __init__(
        self,
        z: np.ndarray,
        sigma: np.ndarray,
        motion: MotionModel,
        observation: ObservationModel,
        rng: np.random.Generator,
        n_particles: int = N_PARTICLES,
        inject_fraction: float = INJECT_FRACTION,
    ) -> None:
        """z, sigma: first detection ([x,y,vx,vy] and its std dev)"""
        self.motion = motion
        self.observation = observation
        self.rng = rng
        self.n = n_particles
        self.inject_fraction = inject_fraction
        self.particles = observation.draw(z, sigma, self.n, rng)

    def predict(self, dt: float) -> None:
        """Move every particle forward dt seconds through the motion model"""
        self.particles = self.motion.propagate(self.particles, dt, self.rng)

    def update(self, z: np.ndarray, sigma: np.ndarray) -> None:
        """
        z: [x,y,vx,vy]
        sigma: stdev
        """
        w = self._weights(z, sigma)
        self._resample(w)
        self._inject(z, sigma)

    def sample(self) -> np.ndarray:
        """One particle; weights are uniform after resampling"""
        return self.particles[self.rng.integers(self.n)].copy()

    def mean(self) -> np.ndarray:
        """Belief mean of [x, y, vx, vy]"""
        return self.particles.mean(axis=0)

    def std(self) -> np.ndarray:
        """Belief std dev of [x, y, vx, vy]"""
        return self.particles.std(axis=0)

    def _weights(self, z: np.ndarray, sigma: np.ndarray) -> np.ndarray:
        """How well each particle matches z, normalized to sum to 1"""
        log_w = self.observation.log_likelihood(self.particles, z, sigma)
        # subtract the max before exponentiating, so tiny likelihoods don't underflow to 0
        w = np.exp(log_w - log_w.max())
        return w / w.sum()

    def _resample(self, w: np.ndarray) -> None:
        """Copy good particles, drop bad ones: draw N in proportion to weight w"""
        idx = self.rng.choice(self.n, size=self.n, p=w)
        self.particles = self.particles[idx]

    def _inject(self, z: np.ndarray, sigma: np.ndarray) -> None:
        """Replace a few random particles with fresh draws near the detection (against particle depletion)"""
        n_inject = int(self.inject_fraction * self.n)
        if n_inject > 0:
            slots = self.rng.choice(self.n, size=n_inject, replace=False)
            self.particles[slots] = self.observation.draw(z, sigma, n_inject, self.rng)


@dataclass
class Track:
    """The filter for one object, kept across timesteps"""

    filter: ObstacleFilter
    misses: int = 0  # consecutive timesteps without a detection


class FactoredBelief:
    """Agent's belief about all objects across timesteps"""

    def __init__(
        self,
        motion: MotionModel,
        observation: ObservationModel,
        rng: np.random.Generator,
        owner_id: int | None = None,
        n_particles: int = N_PARTICLES,
        inject_fraction: float = INJECT_FRACTION,
        max_misses: int = 20,
    ) -> None:
        """
        motion, observation: the models every object's filter uses
        rng: shared by every filter, so runs are reproducible from the seed
        owner_id: body_id of the agent holding this belief. Its own row in a detection
            (its self-report) is skipped, so it never tracks itself as an obstacle
        n_particles, inject_fraction: settings for every object's filter
        max_misses: consecutive timesteps without a detection before a track is dropped
        """
        self.motion = motion
        self.observation = observation
        self.rng = rng
        self.owner_id = owner_id
        self.n_particles = n_particles
        self.inject_fraction = inject_fraction
        self.max_misses = max_misses
        self.tracks: dict[int, Track] = {}

    def update(self, detection: Detection, dt: float) -> None:
        """
        Predict every track forward, then correct with this timestep's detection.

        detection: what this agent knows this timestep, its own sensing or the fused
            shared view; object_ids[k] lines up with row k of obs_states / obs_stddevs
        """
        for track in self.tracks.values():
            track.filter.predict(dt)
            track.misses += 1

        for index, z, sigma in zip(
            detection.object_ids, detection.obs_states, detection.obs_stddevs
        ):
            if index == self.owner_id:
                continue
            if index in self.tracks:
                self.tracks[index].filter.update(z, sigma)
                self.tracks[index].misses = 0
            else:
                new_filter = ObstacleFilter(
                    z,
                    sigma,
                    self.motion,
                    self.observation,
                    self.rng,
                    self.n_particles,
                    self.inject_fraction,
                )
                self.tracks[index] = Track(new_filter)

        self.tracks = {
            i: t for i, t in self.tracks.items() if t.misses <= self.max_misses
        }

    def sample(
        self, ego: np.ndarray | None = None, with_ids: bool = False
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """
        One draw of every tracked object: (n, 4) rows of [x, y, vx, vy].

        ego: the planning vehicle's [x, y, vx, vy]. If given, objects drawn further than
            REAR_CUTOFF behind it are left out, since the planner ignores them.
        with_ids: also return the body_id of every row
        """
        ids = np.array(list(self.tracks), dtype=int)
        others = np.array([t.filter.sample() for t in self.tracks.values()]).reshape(-1, 4)
        if ego is not None:
            keep = others[:, 0] > ego[0] - REAR_CUTOFF
            others, ids = others[keep], ids[keep]
        return (others, ids) if with_ids else others

    def log_state(
        self,
        label: str,
        truth: dict[int, np.ndarray],
        detection: Detection,
    ) -> None:
        """
        Debug: compare every track to the true state (which only the simulator knows).

        truth: body_id -> true [x, y, vx, vy]
        detection: this timestep's detection, to compare the belief against a raw reading
        Per track: position error of the belief mean vs. the raw detection, the belief's
        position std, and whether the error is within 2 std (calibration).
        """
        if not logger.isEnabledFor(logging.DEBUG):
            return
        detected = dict(zip(detection.object_ids, detection.obs_states))
        for index, track in sorted(self.tracks.items()):
            if index not in truth:
                continue
            mean_err = float(
                np.linalg.norm(track.filter.mean()[0:2] - truth[index][0:2])
            )
            std = float(np.linalg.norm(track.filter.std()[0:2]))
            det = (
                f"{np.linalg.norm(detected[index][0:2] - truth[index][0:2]):.2f}"
                if index in detected
                else "-"
            )
            logger.debug(
                f"{label} obj{index} misses={track.misses} "
                f"belief_err={mean_err:.2f} det_err={det} std={std:.2f} "
                f"within_2std={mean_err <= 2 * std}"
            )
