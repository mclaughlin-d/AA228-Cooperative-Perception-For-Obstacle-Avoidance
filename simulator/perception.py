"""Sensor model and information sharing for the platoon"""

import itertools

import numpy as np
from common import Detection
from highway_env.envs.common.abstract import AbstractEnv
from highway_env.vehicle.objects import RoadObject
from highway_env.road.road import RoadNetwork
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union
from shapely.prepared import PreparedGeometry, prep

SENSOR_RANGE = 50.0  # each vehicle only detects objects within this distance
# noise std dev of [x, y, vx, vy] at SENSOR_RANGE; shrinks linearly as the object gets closer
NOISE_AT_MAX_RANGE = np.array([1.0, 1.0, 0.05, 0.05])
MIN_NOISE_SCALE = 0.1  # scale noise down as the object gets closer
# Beyond the edges of the road the view is blocked (trees, buildings, terrain), so on a curve
# a line of sight that cuts across the inside of the bend is blocked. Metres past the outer
# lane edges that still count as open
ROADSIDE_CLEARANCE = 0.0
ROAD_OUTLINE_SPACING = 5.0  # metres between points sampled along each lane's edges
REAR_CUTOFF = 10.0  # the planner ignores anything further behind than this
# Ageing delayed reports in share(): random (white-noise) acceleration with this power
# spectral density, in m^2/s^3, along the road (s) and across it (d). Fitted from the
# growth of self-report velocity errors under random delays. Lane changes are sudden
# steps that no value here covers, so aged lateral positions stay somewhat overconfident.
ACCELERATION_NOISE_ALONG_ROAD = 1.2
ACCELERATION_NOISE_ACROSS_ROAD = 0.3
ACCELERATION_NOISE = np.array([ACCELERATION_NOISE_ALONG_ROAD, ACCELERATION_NOISE_ACROSS_ROAD])
# belief setting, not sensor: floor on the std dev of [x, y, vx, vy] the belief scores
# detections with
MIN_SIGMA = np.array([0.1, 0.1, 0.5, 0.5])
# std dev of an agent's estimate of its own [x, y, vx, vy] (GPS/odometry). Must be > 0:
# share() fuses self-reports by inverse variance
# Taken from RT3000 v2 specifications: https://support.oxts.com/hc/en-us/articles/115001155865-RT3000-v2-Online-Manual (Table 7)
# Position error: 0.01 m
# Total velocity stddev is 0.05 km/s RMS L1/L2 = = 0.0139
SELF_STATE_STDDEV = np.array([0.01, 0.01, 0.0139, 0.0139])

_next_body_id = itertools.count()


def body_id(body: RoadObject) -> int:
    """
    Stable id of a body, assigned on first use and never reused.

    Use this, not the body's position in road.vehicles + road.objects: that position
    shifts whenever obstacles are added or removed.
    """
    if not hasattr(body, "_body_id"):
        body._body_id = next(_next_body_id)
    return body._body_id


class GaussianObservation:
    """
    Gaussian noise model: a detection is the true state plus Gaussian noise whose
    std dev sigma grows linearly with distance.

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
        min_sigma: belief side only; floor on sigma when scoring detections. Handles
            agents' exact states (sigma 0) and keeps velocity's tiny sigma from
            collapsing the particles.
        """
        self.noise_at_max_range = noise_at_max_range
        self.min_noise_scale = min_noise_scale
        self.min_sigma = min_sigma

    def observe(
        self, state: np.ndarray, distance: float, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Noisy detection (z, sigma) of a body with this true state and distance"""
        sigma = self.noise_at_max_range * max(
            distance / SENSOR_RANGE, self.min_noise_scale
        )
        return state + rng.normal(0.0, sigma), sigma

    def fuse(
        self, detections: list[tuple[np.ndarray, np.ndarray]]
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Fuse several detections of one body into one (z, sigma) by inverse-variance
        weighting, so precise detections count more. Per component of [x, y, vx, vy],
        with w_i = 1 / sigma_i^2:
            z = sum_i(w_i z_i) / sum_i(w_i),   sigma = sum_i(w_i)^(-1/2)
        """
        states, sigmas = (np.array(a) for a in zip(*detections))
        w = 1.0 / sigmas**2
        return (w * states).sum(axis=0) / w.sum(axis=0), w.sum(axis=0) ** -0.5

    def log_likelihood(
        self, particles: np.ndarray, z: np.ndarray, sigma: np.ndarray
    ) -> np.ndarray:
        """(n,) log O(z | particle) for each of the (n, 4) particles, plus a constant"""
        sigma = np.maximum(sigma, self.min_sigma)
        return -0.5 * np.sum(((particles - z) / sigma) ** 2, axis=1)

    def draw(
        self, z: np.ndarray, sigma: np.ndarray, n: int, rng: np.random.Generator
    ) -> np.ndarray:
        """(n, 4) states drawn around detection z (initial and injected particles)"""
        sigma = np.maximum(sigma, self.min_sigma)
        return z + rng.normal(0.0, sigma, size=(n, 4))


def true_state(body: RoadObject) -> np.ndarray:
    return np.array([*body.position, *body.velocity], dtype=float)


def road_surface(network: RoadNetwork) -> tuple[Polygon, PreparedGeometry]:
    """Area of every lane in the network plus ROADSIDE_CLEARANCE, built once per network"""
    if not hasattr(network, "_road_surface"):
        pieces = []
        for lanes in (lanes for ends in network.graph.values() for lanes in ends.values()):
            for lane in lanes:
                s = np.linspace(0.0, lane.length, int(np.ceil(lane.length / ROAD_OUTLINE_SPACING)) + 1)
                half = [lane.width_at(x) / 2 + ROADSIDE_CLEARANCE for x in s]
                left = [lane.position(x, -h) for x, h in zip(s, half)]
                right = [lane.position(x, h) for x, h in zip(s, half)]
                pieces.append(Polygon(left + right[::-1]).buffer(0))
        surface = unary_union(pieces)
        network._road_surface = surface, prep(surface)
    return network._road_surface


def cuts_across_roadside(observer: RoadObject, target: RoadObject) -> bool:
    """True if the line of sight leaves the road and comes back onto it, as across the inside
    of a curve. Bodies beside the road, like an animal about to cross, stay in view"""
    line_of_sight = LineString([observer.position, target.position])
    surface, prepared = road_surface(observer.road.network)
    if prepared.covers(line_of_sight):
        return False
    off_road = line_of_sight.difference(surface)
    ends = [Point(observer.position), Point(target.position)]
    return any(
        all(piece.distance(end) > 1e-6 for end in ends)
        for piece in getattr(off_road, "geoms", [off_road])
    )


def is_occluded(
    observer: RoadObject,
    target: RoadObject,
    bodies: list[RoadObject],
    polygons: list[Polygon],
) -> bool:
    """True if another body, or the roadside on the inside of a curve, blocks the line of
    sight to the target's center"""

    # Line between the observer and the target
    line_of_sight = LineString([observer.position, target.position])

    if cuts_across_roadside(observer, target):
        return True

    # Check if the line of sight intersects any other body's polygon
    # If yes, the target is occluded
    return any(
        line_of_sight.intersects(polygons[idx])
        for idx, b in enumerate(bodies)
        if b is not observer and b is not target
    )


def sense(
    env: AbstractEnv,
    sensor: GaussianObservation,
    rng: np.random.Generator,
    timestep: int,
) -> list[Detection]:
    """Given the environment, returns the full list of detections, for all agents."""
    bodies = env.road.vehicles + env.road.objects
    all_detections = []

    body_polygons: list[Polygon] = [Polygon(b.polygon()) for b in bodies]

    for vehicle_id, agent in enumerate(env.controlled_vehicles):
        object_ids = []
        obs_states = []
        obs_stddevs = []
        for body in bodies:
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

            # Noise model: Scale the noise linearly with distance
            z, sigma = sensor.observe(true_state(body), distance, rng)
            object_ids.append(body_id(body))
            obs_states.append(z)
            obs_stddevs.append(sigma)

        # Self-report: teammates learn this agent's state only through (possibly delayed)
        # packets. The agent's own belief skips this row (FactoredBelief.owner_id).
        object_ids.append(body_id(agent))
        obs_states.append(true_state(agent) + rng.normal(0.0, SELF_STATE_STDDEV))
        obs_stddevs.append(SELF_STATE_STDDEV)

        all_detections.append(
            Detection(
                vehicle_id=vehicle_id,
                object_ids=object_ids,
                obs_states=np.array(obs_states).reshape(-1, 4),
                obs_stddevs=np.array(obs_stddevs).reshape(-1, 4),
                timestamp=timestep,
            )
        )
    return all_detections


def share(
    env: AbstractEnv,
    sensor: GaussianObservation,
    all_detections: list[Detection],
    timestep: int,
) -> list[Detection]:
    """
    Every agent receives the platoon's pooled detections. Delayed reports are first
    propagated to the current timestep with a constant-velocity model, then an object seen
    by multiple agents is fused. Each agent's own state arrives as its self-report (see
    sense()), with SELF_STATE_STDDEV noise.

    Detections are in the road frame [s, d, vs, vd] (roads.detection_to_road_frame), so
    reports are aged along the road and fused on its axes. Fusion is sensor.fuse():
    inverse-variance weighting per element, so more precise (and fresher) reports are
    trusted more.

    all_detections: one Detection per agent, ordered by vehicle_id (see dequeue_observations)
    Returns one Detection per agent, ordered by vehicle_id, all stamped with `timestep`.
    """
    agent_ids = [body_id(a) for a in env.controlled_vehicles]
    # seconds per timestep (config stores the frequency in Hz)
    dt = 1.0 / env.unwrapped.config["policy_frequency"]

    # Collect every report of each object, keyed by body_id.
    # object_ids[k] lines up with row k of obs_states / obs_stddevs.
    reports: dict[int, list[tuple[np.ndarray, np.ndarray, int]]] = {}
    for d in all_detections:
        for obj_id, state, sigma in zip(d.object_ids, d.obs_states, d.obs_stddevs):
            reports.setdefault(obj_id, []).append((state, sigma, d.timestamp))

    fused: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for obj_id, rs in reports.items():
        states = np.array([s for s, _, _ in rs])
        sigmas = np.array([v for _, v, _ in rs])
        timestamps = np.array([t for _, _, t in rs])

        observation_age = ((timestep - timestamps) * dt)[:, None]

        # TODO: consider filtering observations so only the newest observation of each object is
        # included. At least, investigate how this changes behavior

        # update belief of state proportional to time, using believed velocity
        states[:, 0:2] = states[:, 0:2] + states[:, 2:4] * observation_age

        # Uncertainty grows as for a constant-velocity model driven by white-noise
        # acceleration (per axis, PSD q): position variance gains the velocity error carried
        # forward plus q*age^3/3, velocity variance gains q*age. Columns are [s, d] and
        # [vs, vd], so ACCELERATION_NOISE's along/across entries line up with them.
        # Computed before sigmas changes: the position term needs the reported velocity σ
        pos_var = (
            sigmas[:, 0:2] ** 2
            + sigmas[:, 2:4] ** 2 * observation_age**2
            + ACCELERATION_NOISE * observation_age**3 / 3
        )
        vel_var = sigmas[:, 2:4] ** 2 + ACCELERATION_NOISE * observation_age
        sigmas[:, 0:2] = np.sqrt(pos_var)
        sigmas[:, 2:4] = np.sqrt(vel_var)

        fused[obj_id] = sensor.fuse(list(zip(states, sigmas)))

    # Teammates' states come from their self-reports (see sense()), aged and fused above
    # like any other report, so delay applies to them too. Each agent's own entry is
    # dropped below: the planner gets its exact state separately.
    shared = []
    for vehicle_id, own_uid in enumerate(agent_ids):
        ids = [i for i in fused if i != own_uid]
        shared.append(
            Detection(
                vehicle_id=vehicle_id,
                object_ids=ids,
                obs_states=np.array([fused[i][0] for i in ids]).reshape(-1, 4),
                obs_stddevs=np.array([fused[i][1] for i in ids]).reshape(-1, 4),
                timestamp=timestep,
            )
        )
    return shared
