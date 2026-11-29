"""Sensor model and information sharing for the platoon"""

import itertools

import numpy as np
from common import Detection
from highway_env.envs.common.abstract import AbstractEnv
from highway_env.vehicle.objects import RoadObject
from shapely.geometry import LineString, Polygon

SENSOR_RANGE = 50.0  # each vehicle only detects objects within this distance
# noise std dev of [x, y, vx, vy] at SENSOR_RANGE; shrinks linearly as the object gets closer
NOISE_AT_MAX_RANGE = np.array([1.0, 1.0, 0.05, 0.05])
MIN_NOISE_SCALE = 0.1  # scale noise down as the object gets closer
REAR_CUTOFF = 10.0  # the planner ignores anything further behind than this
ACCELERATION_NOISE = 2.0 # TODO: tune this value?

_next_uid = itertools.count()


def body_uid(body: RoadObject) -> int:
    """
    Stable ID for a road body, assigned the first time it is seen. Unlike the body's
    index in env.road.vehicles + env.road.objects, it doesn't change when other bodies
    are spawned or removed, so detections from different timesteps (e.g. delayed
    packets) still refer to the same body. IDs are never reused, including across
    episodes.

    NOTE: this function was generated with LLMs
    """
    uid = getattr(body, "uid", None)
    if uid is None:
        uid = next(_next_uid)
        body.uid = uid
    return uid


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


def sense(env: AbstractEnv, rng: np.random.Generator, timestep: int) -> list[Detection]:
    """Given the environment, returns the full list of detections, for all agents."""
    bodies = env.road.vehicles + env.road.objects
    all_detections = []

    body_polygons: list[Polygon] = [Polygon(b.polygon()) for b in bodies]

    for vehicle_id, agent in enumerate(env.controlled_vehicles):
        object_ids = []
        obs_states = []
        obs_stddevs = []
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

            # Noise model: Scale the noise linearly with distance
            sigma = NOISE_AT_MAX_RANGE * max(distance / SENSOR_RANGE, MIN_NOISE_SCALE)

            object_ids.append(body_uid(body))
            obs_states.append(true_state(body) + rng.normal(0.0, sigma))
            obs_stddevs.append(sigma)
        all_detections.append(
            Detection(
                vehicle_id=vehicle_id,
                object_ids=object_ids,
                obs_states=np.array(obs_states),
                obs_stddevs=np.array(obs_stddevs),
                timestamp=timestep,
            )
        )
    return all_detections


def share(
    env: AbstractEnv, all_detections: list[Detection], timestep: int
) -> list[Detection]:
    """
    Every agent receives the platoon's pooled detections. Delayed reports are first
    propagated to the current timestep with a constant-velocity model, then an object seen
    by multiple agents is fused, and each agent reports its own state exactly.

    Uses inverse-variance weighting to trust more precise detections more than less precise ones.

    Formula:
        y' = sum_i(x_i / v_i**2 ) / sum_j(1 / v_j**2)

    Each element in the observation (x posn, y posn, x vel, y vel) is weighted across all observations
    of a given body.
    """
    agent_ids = [body_uid(a) for a in env.controlled_vehicles]
    # seconds per timestep (config stores the frequency in Hz)
    dt = 1.0 / env.unwrapped.config["policy_frequency"]

    # Collect every report of each object, keyed by body_uid.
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

        observation_age = (timestep - timestamps) * dt

        # TODO: consider filtering observations so only the newest observation of each object is 
        # included. At least, investigate how this changes behavior

        # update belief of state proportional to time, using believed velocity
        states[:, 0] = states[:, 0] + states[:, 2] * observation_age
        states[:, 1] = states[:, 1] + states[:, 3] * observation_age

        # update position uncertainty quadratically with respect to time and velocity
        sigmas[:, 0:2] = (
            sigmas[:, 0:2]**2
            + sigmas[:, 2:4]**2 * observation_age**2
            + ACCELERATION_NOISE**3 * observation_age /3
        ) ** (1 / 2)

        # update velocity variance linearly with time
        sigmas[:, 2:4] = (sigmas[:, 2:4]**2 + ACCELERATION_NOISE * observation_age) ** (1 / 2)

        # weight coefficients for all numerator terms
        w_temp = 1.0 / sigmas**2

        # sum across columns to get weight terms for denominator
        weights = np.array([np.sum(w_temp, axis=0)])

        # This is used to calculate the numerator of each term
        weight_coeff_mat = w_temp.T

        # This stores the temp values after being divided by their own variance (numerator terms)
        # This should be of shape (4, 4)
        f_temp_a = weight_coeff_mat @ states

        # gets the relevant values from the (4, 4) matrix
        f_temp = np.diag(f_temp_a)

        # applies the weights and calculates new std devs
        weighted_value = f_temp / weights
        weighted_stddev = weights ** (-1 / 2)

        fused[obj_id] = (
            weighted_value.squeeze(),  # use squeeze here to pop an extra dimension which sometimes occurs
            weighted_stddev.squeeze(),
        )

    # ASSUMPTION: the agent's own states have zero uncertainty. This can be an
    # interesting phenomenon to study in the report. We could also still model
    # uncertainty in the agent's by combining them with the detections from other agents.
    for agent, idx in zip(env.controlled_vehicles, agent_ids):
        fused[idx] = (true_state(agent), np.zeros(4))

    shared = []
    for vehicle_id, own_idx in enumerate(agent_ids):
        ids = [i for i in fused if i != own_idx]
        shared.append(
            Detection(
                vehicle_id=vehicle_id,
                object_ids=ids,
                obs_states=np.array([fused[i][0] for i in ids]).reshape(-1, 4),
                obs_stddevs=np.array([fused[i][1] for i in ids]).reshape(-1, 4),
                timestamp=all_detections[vehicle_id].timestamp,
            )
        )
    return shared


def to_observation(
    agent: RoadObject, detection: Detection
) -> tuple[np.ndarray, np.ndarray]:
    """
    Planner input: rows of [presence, x, y, vx, vy] with the agent itself (exact) in row 0,
    and the noise std dev of every other row. Objects behind the agent are left out.
    """

    # Filter out objects that are behind the agent by greater than the rear cutoff
    filtered_detection = Detection(
        vehicle_id=detection.vehicle_id,
        object_ids=detection.object_ids,
        obs_states=np.array(
            [
                obs
                for obs in detection.obs_states
                if obs[0] > agent.position[0] - REAR_CUTOFF
            ]
        ),
        obs_stddevs=np.array(
            [
                stddev
                for idx, stddev in enumerate(detection.obs_stddevs)
                if detection.obs_states[idx][0] > agent.position[0] - REAR_CUTOFF
            ]
        ),
        timestamp=detection.timestamp,
    )

    # Create the observation, which includes the agent's own state and the
    # states of the filtered objects
    states = [true_state(agent)] + [obs for obs in filtered_detection.obs_states]
    sigmas = [stddev for stddev in filtered_detection.obs_stddevs]
    observation = np.column_stack([np.ones(len(states)), np.array(states)])
    return observation, np.array(sigmas).reshape(-1, 4)
