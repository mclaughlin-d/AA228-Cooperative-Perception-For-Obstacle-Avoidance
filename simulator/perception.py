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
    observer: RoadObject, target: RoadObject, bodies: list[RoadObject]
) -> bool:
    """True if another body blocks the line of sight to the target's center"""

    # Line between the observer and the target
    line_of_sight = LineString([observer.position, target.position])

    # Check if the line of sight intersects any other body's polygon
    # If yes, the target is occluded
    return any(
        line_of_sight.intersects(Polygon(b.polygon()))
        for b in bodies
        if b is not observer and b is not target
    )


def sense(env: AbstractEnv, rng: np.random.Generator) -> list[Detection]:
    """Given the environment, returns the full list of detections, for all agents."""
    bodies = env.road.vehicles + env.road.objects
    all_detections = []
    for id, agent in enumerate(env.controlled_vehicles):
        object_ids = []
        obs_states = []
        obs_variances = []
        for body in bodies:
            if body is agent:
                # We skip the agent's own detection of itself, this function is
                # for sensing the environment.
                continue

            # Calculate the distance between the agent and the object
            distance = float(np.linalg.norm(body.position - agent.position))

            # Skip objects that are too far away to be detected or occluded
            if distance > SENSOR_RANGE or is_occluded(agent, body, bodies):
                continue

            # Noise model: Scale the noise linearly with distance
            sigma = NOISE_AT_MAX_RANGE * max(distance / SENSOR_RANGE, MIN_NOISE_SCALE)
            object_ids.append(body_uid(body))
            obs_states.append(true_state(body) + rng.normal(0.0, sigma))
            obs_variances.append(sigma)
        all_detections.append(
            Detection(
                vehicle_id=id,
                object_ids=object_ids,
                obs_states=np.array(obs_states),
                obs_variances=np.array(obs_variances),
                timestamp=0,  # TODO
            )
        )
    return all_detections


def share(
    env: AbstractEnv, all_detections: list[Detection], timestep: int
) -> list[Detection]:
    """
    Every agent receives the platoon's pooled detections. An object seen by multiple agents
    is averaged, and each agent reports its own state exactly.
    """
    agent_ids = [body_uid(a) for a in env.controlled_vehicles]
    dt = env.unwrapped.config["policy_frequency"]

    # Collect every report of each object, keyed by body_uid.
    # object_ids[k] lines up with row k of obs_states / obs_variances.
    reports: dict[int, list[tuple[np.ndarray, np.ndarray, int]]] = {}
    for d in all_detections:
        for obj_id, state, sigma in zip(d.object_ids, d.obs_states, d.obs_variances):
            reports.setdefault(obj_id, []).append((state, sigma, d.timestamp))

    fused: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for obj_id, rs in reports.items():
        states = np.array([s for s, _, _ in rs])
        sigmas = np.array([v for _, v, _ in rs])
        timestamps = np.array([t for _, _, t in rs])

        # TODO: increase uncertainty for modified states
        states[:, 0] = states[:, 0] + states[:, 2] * (timestep - timestamps) * dt
        states[:, 1] = states[:, 1] + states[:, 3] * (timestep - timestamps) * dt

        # TODO: We could consider using a more sophisticated fusion method that
        # trusts precise detections more (e.g. inverse-variance weighting)
        fused[obj_id] = (
            states.mean(axis=0),
            np.sqrt(np.sum(np.square(sigmas), axis=0)) / len(rs),
        )

    # ASSUMPTION: the agent's own states have zero uncertainty. This can be an
    # interesting phenomenon to study in the report. We could also still model
    # uncertainty in the agent's by combining them with the detections from other agents.
    for agent, idx in zip(env.controlled_vehicles, agent_ids):
        fused[idx] = (true_state(agent), np.zeros(4))

    # TODO: account for delay
    # update each observed position using the (time - timestamp) * velocity
    # and update the uncertainty/variance with time as well
    shared = []
    for vehicle_id, own_idx in enumerate(agent_ids):
        ids = [i for i in fused if i != own_idx]
        shared.append(
            Detection(
                vehicle_id=vehicle_id,
                object_ids=ids,
                obs_states=np.array([fused[i][0] for i in ids]).reshape(-1, 4),
                obs_variances=np.array([fused[i][1] for i in ids]).reshape(-1, 4),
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
        obs_variances=np.array(
            [
                var
                for idx, var in enumerate(detection.obs_variances)
                if detection.obs_states[idx][0] > agent.position[0] - REAR_CUTOFF
            ]
        ),
        timestamp=detection.timestamp,
    )

    # Create the observation, which includes the agent's own state and the
    # states of the filtered objects
    states = [true_state(agent)] + [obs for obs in filtered_detection.obs_states]
    sigmas = [var for var in filtered_detection.obs_variances]
    observation = np.column_stack([np.ones(len(states)), np.array(states)])
    return observation, np.array(sigmas).reshape(-1, 4)
