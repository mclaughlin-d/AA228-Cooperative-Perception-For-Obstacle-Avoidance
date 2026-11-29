"""Sensor model and information sharing for the platoon"""

import numpy as np
from highway_env.envs.common.abstract import AbstractEnv
from highway_env.vehicle.objects import RoadObject
from shapely.geometry import LineString, Polygon

SENSOR_RANGE = 50.0  # each vehicle only detects objects within this distance
# noise std dev of [x, y, vx, vy] at SENSOR_RANGE; shrinks linearly as the object gets closer
NOISE_AT_MAX_RANGE = np.array([1.0, 1.0, 0.05, 0.05])
MIN_NOISE_SCALE = 0.1  # scale noise down as the object gets closer
REAR_CUTOFF = 10.0  # the planner ignores anything further behind than this
# belief setting, not sensor: floor on the std dev of [x, y, vx, vy] the belief scores
# detections with
MIN_SIGMA = np.array([0.1, 0.1, 0.5, 0.5])

# index of the object in road.vehicles + road.objects -> (state [x, y, vx, vy], noise std dev of each state component)
Detections = dict[int, tuple[np.ndarray, np.ndarray]]


class GaussianObservation:
    """
    The Gaussian noise model, in one place. A detection is the true state plus Gaussian
    noise whose std dev sigma grows linearly with distance.

    Sensor side (how the world produces detections): observe, fuse.
    Belief side (how the agent scores detections): log_likelihood, draw.
    """

    def __init__(
        self,
        noise_at_max_range: np.ndarray = NOISE_AT_MAX_RANGE,
        min_noise_scale: float = MIN_NOISE_SCALE,
        min_sigma: np.ndarray = MIN_SIGMA,
    ) -> None:
        """
        noise_at_max_range, min_noise_scale: the sensor's noise (see module constants)
        min_sigma: belief side only. The belief trusts a detection at most this much:
            agents' own states come with sigma 0, and velocity's tiny sigma would
            otherwise collapse the particles
        """
        self.noise_at_max_range = noise_at_max_range
        self.min_noise_scale = min_noise_scale
        self.min_sigma = min_sigma

    def observe(
        self, state: np.ndarray, distance: float, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """A noisy detection (z, sigma) of a body with true state at this distance"""
        sigma = self.noise_at_max_range * max(
            distance / SENSOR_RANGE, self.min_noise_scale
        )
        return state + rng.normal(0.0, sigma), sigma

    def fuse(
        self, detections: list[tuple[np.ndarray, np.ndarray]]
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Combine detections of one body into one (z, sigma) by inverse-variance weighting,
        so precise detections count more. Per component of [x, y, vx, vy]:
            z = sum_i(z_i / sigma_i^2) / sum_i(1 / sigma_i^2),  sigma = sum_i(1 / sigma_i^2)^(-1/2)
        """
        states, sigmas = (np.array(a) for a in zip(*detections))
        w = 1.0 / sigmas**2
        return (w * states).sum(axis=0) / w.sum(axis=0), w.sum(axis=0) ** -0.5

    def log_likelihood(
        self, particles: np.ndarray, z: np.ndarray, sigma: np.ndarray
    ) -> np.ndarray:
        """(n,) log O(z | particle) for each of the (n, 4) particles, up to a constant"""
        sigma = np.maximum(sigma, self.min_sigma)
        return -0.5 * np.sum(((particles - z) / sigma) ** 2, axis=1)

    def draw(
        self, z: np.ndarray, sigma: np.ndarray, n: int, rng: np.random.Generator
    ) -> np.ndarray:
        """(n, 4) states drawn around detection z"""
        sigma = np.maximum(sigma, self.min_sigma)
        return z + rng.normal(0.0, sigma, size=(n, 4))


def true_state(body: RoadObject) -> np.ndarray:
    return np.array([*body.position, *body.velocity], dtype=float)


def is_occluded(
    observer: RoadObject,
    target: RoadObject,
    bodies: list[RoadObject],
    polygons: list[Polygon],
) -> bool:
    """True if another body blocks the line of sight to the target's center"""

    # Line between the observer and the target
    line_of_sight = LineString([observer.position, target.position])

    # Check if the line of sight intersects any other body's polygon
    # If yes, the target is occluded
    return any(
        line_of_sight.intersects(polygons[idx])
        for idx, b in enumerate(bodies)
        if b is not observer and b is not target
    )


def sense(
    env: AbstractEnv, sensor: GaussianObservation, rng: np.random.Generator
) -> list[Detections]:
    """Given the environment, returns the full list of detections, for all agents."""
    bodies = env.road.vehicles + env.road.objects
    all_detections = []

    body_polygons: list[Polygon] = [Polygon(b.polygon()) for b in bodies]

    for agent in env.controlled_vehicles:
        detections: Detections = {}
        for index, body in enumerate(bodies):
            if body is agent:
                # We skip the agent's own detection of itself, this function is
                # for sensing the environment.
                continue

            # Calculate the distance between the agent and the object
            distance = float(np.linalg.norm(body.position - agent.position))

            # Skip objects that are too far away to be detected or occluded
            if distance > SENSOR_RANGE or is_occluded(
                agent, body, bodies, body_polygons
            ):
                continue

            detections[index] = sensor.observe(true_state(body), distance, rng)
        all_detections.append(detections)
    return all_detections


def share(
    env: AbstractEnv, sensor: GaussianObservation, all_detections: list[Detections]
) -> list[Detections]:
    """
    Every agent receives the platoon's pooled detections. An object seen by multiple agents
    is fused (sensor.fuse), and each agent reports its own state exactly.
    """
    bodies = env.road.vehicles + env.road.objects
    fused: Detections = {}

    for index in range(len(bodies)):
        seen = [d[index] for d in all_detections if index in d]
        if seen:
            fused[index] = sensor.fuse(seen)

    # ASSUMPTION: the agent's own states have zero uncertainty. This can be an
    # interesting phenomenon to study in the report. We could also still model
    # uncertainty in the agent's by combining them with the detections from other agents.
    for agent in env.controlled_vehicles:
        fused[bodies.index(agent)] = (true_state(agent), np.zeros(4))

    return [
        {index: d for index, d in fused.items() if index != bodies.index(agent)}
        for agent in env.controlled_vehicles
    ]
