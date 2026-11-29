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

# index of the object in road.vehicles + road.objects -> (state [x, y, vx, vy], noise std dev of each state component)
Detections = dict[int, tuple[np.ndarray, np.ndarray]]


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


def sense(env: AbstractEnv, rng: np.random.Generator) -> list[Detections]:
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

            # Noise model: Scale the noise linearly with distance
            sigma = NOISE_AT_MAX_RANGE * max(distance / SENSOR_RANGE, MIN_NOISE_SCALE)
            detections[index] = (true_state(body) + rng.normal(0.0, sigma), sigma)
        all_detections.append(detections)
    return all_detections


def share(env: AbstractEnv, all_detections: list[Detections]) -> list[Detections]:
    """
    Every agent receives the platoon's pooled detections. An object seen by multiple agents
    is averaged, and each agent reports its own state exactly.

    Uses inverse-variance weighting to trust more precise decisions more than less precise ones.

    Formula:
        y' = sum_i(x_i / v_i**2 ) / sum_j(1 / v_j**2)

    Each element in the observation (x posn, y posn, x vel, y vel) is weighted across all observations
    of a given body.
    """
    bodies = env.road.vehicles + env.road.objects
    fused: Detections = {}

    for index in range(len(bodies)):
        seen = [d[index] for d in all_detections if index in d]
        if not seen:
            continue

        states, sigmas = zip(*seen)

        states = np.array(states)
        sigmas = np.array(sigmas)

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

        # applies the weights and calculates new variances
        weighted_value = f_temp / weights
        weighted_variance = weights ** (-1 / 2)

        fused[index] = (
            weighted_value.squeeze(),  # use squeeze here to pop an extra dimension which sometimes occurs
            weighted_variance.squeeze(),
        )

    # ASSUMPTION: the agent's own states have zero uncertainty. This can be an
    # interesting phenomenon to study in the report. We could also still model
    # uncertainty in the agent's by combining them with the detections from other agents.
    for agent in env.controlled_vehicles:
        fused[bodies.index(agent)] = (true_state(agent), np.zeros(4))

    return [
        {index: d for index, d in fused.items() if index != bodies.index(agent)}
        for agent in env.controlled_vehicles
    ]


def to_observation(
    agent: RoadObject, detections: Detections
) -> tuple[np.ndarray, np.ndarray]:
    """
    Planner input: rows of [presence, x, y, vx, vy] with the agent itself (exact) in row 0,
    and the noise std dev of every other row. Objects behind the agent are left out.
    """

    # Filter out objects that are behind the agent by greater than the rear cutoff
    # TODO: make rear cutoff proportional to actual agent coordinate frame
    # if agent is at an angle, may not detect correctly
    filtered = [
        d for d in detections.values() if d[0][0] > agent.position[0] - REAR_CUTOFF
    ]

    # Create the observation, which includes the agent's own state and the
    # states of the filtered objects
    states = [true_state(agent)] + [state for state, _ in filtered]
    sigmas = [sigma for _, sigma in filtered]
    observation = np.column_stack([np.ones(len(states)), np.array(states)])
    return observation, np.array(sigmas).reshape(-1, 4)
