"""
Road geometries the platoon can drive, built on highway-env's environments.
Source: https://highway-env.farama.org/environments/

Every road is a RoadSpec: a highway-env environment plus the route the platoon drives through
its road network. RouteFrame measures everything along that route, as (s, d): 
- s: metres along the route
- d: metres offset from the centreline of the route 
"""

from dataclasses import dataclass, replace

import numpy as np
from common import LANE_WIDTH, TARGET_SPEEDS, Detection
from gymnasium.envs.registration import register, registry
from highway_env.envs.common.abstract import AbstractEnv
from highway_env.envs.highway_env import HighwayEnv
from highway_env.road.lane import AbstractLane, LineType, SineLane, StraightLane
from highway_env.road.road import LaneIndex, Road, RoadNetwork, Route
from highway_env.vehicle.kinematics import Vehicle

AMPLITUDE = 10.0  # metres the curved highway weaves to each side
WAVELENGTH = 300.0  # metres per full left-right cycle of the curved highway
ROAD_LENGTH = 10000.0

LATERAL_ACCELERATION = 3.0  # m/s^2, limits speed through curves: v = sqrt(a / curvature)

ROUTE_START, ROUTE_END = "route_start", "route_end"


class CurvedHighwayEnv(HighwayEnv):
    """highway-v0 with every lane replaced by a SineLane, on the same single ("0", "1") segment"""

    def _create_road(self) -> None:
        net = RoadNetwork()
        lanes = self.config["lanes_count"]
        for lane in range(lanes):
            net.add_lane(
                "0",
                "1",
                SineLane(
                    [0.0, lane * LANE_WIDTH],
                    [ROAD_LENGTH, lane * LANE_WIDTH],
                    AMPLITUDE,
                    2 * np.pi / WAVELENGTH,
                    0.0,
                    line_types=[
                        LineType.CONTINUOUS if lane == 0 else LineType.STRIPED,
                        LineType.CONTINUOUS if lane == lanes - 1 else LineType.NONE,
                    ],
                    speed_limit=30.0,
                ),
            )
        self.road = Road(
            network=net,
            np_random=self.np_random,
            record_history=self.config["show_trajectories"],
            neighbour_vehicles_connected_lanes=self.config[
                "neighbour_vehicles_connected_lanes"
            ],
        )


if "curved-highway-v0" not in registry:
    register(id="curved-highway-v0", entry_point="roads:CurvedHighwayEnv")


@dataclass
class RoadSpec:
    env_id: str
    # (from node, to node) of every road segment the platoon drives, in order
    route: list[tuple[str, str]]
    # lanes the planner may use; 1 means it only chooses speeds
    lanes: int = 3
    # None: keep the environment's own vehicles and spawn point (the highway environments)
    # otherwise: metres of straight road added before and after the route, where the platoon
    # lines up behind the route's start and drives on after its end. The environment's own
    # vehicles are replaced by the platoon
    extension: float | None = None
    # (width, height) of the render window in pixels
    screen_size: tuple[int, int] = (1800, 300)
    # where the followed vehicle sits in the window, as fractions of its (width, height)
    centering_position: tuple[float, float] = (0.15, 0.5)


ROADS = {
    # 3-lane straight highway with the environment's own traffic
    "straight": RoadSpec("highway-v0", [("0", "1")]),
    # 3-lane highway that weaves left and right along a sine wave, with the environment's own traffic
    "curved": RoadSpec("curved-highway-v0", [("0", "1")]),
    # 2-lane straight road, one lane per direction, driven by the platoon alone in the a->b direction
    "two-way": RoadSpec("two-way-v0", [("a", "b")], lanes=2, extension=400.0),
    # The roundabouts and intersections below are not used in the experiments: their routes are
    # single-lane, so there is no lane to steer around a blockage and scenario.py places no
    # static obstacles on them. Adding lanes would mean rebuilding highway-env's road networks.
    # single-lane roundabout: enter from the south, take the first exit, leave to the east
    "roundabout-right": RoadSpec(
        "roundabout-v0",
        [
            ("ser", "ses"),  # south entry: straight approach towards the ring
            ("ses", "se"),  # south entry: curve into the ring
            ("se", "ex"),  # ring: south entry to east exit
            ("ex", "exs"),  # east exit: curve out of the ring
            ("exs", "exr"),  # east exit: straight road away from the ring
        ],
        lanes=1,
        extension=400.0,
        screen_size=(900, 900),
        centering_position=(0.5, 0.5),
    ),
    # single-lane roundabout: enter from the south, take the second exit, leave to the north
    "roundabout-straight": RoadSpec(
        "roundabout-v0",
        [
            ("ser", "ses"),  # south entry: straight approach towards the ring
            ("ses", "se"),  # south entry: curve into the ring
            ("se", "ex"),  # ring: south entry to east exit
            ("ex", "ee"),  # ring: east exit to east entry
            ("ee", "nx"),  # ring: east entry to north exit
            ("nx", "nxs"),  # north exit: curve out of the ring
            ("nxs", "nxr"),  # north exit: straight road away from the ring
        ],
        lanes=1,
        extension=400.0,
        screen_size=(900, 900),
        centering_position=(0.5, 0.5),
    ),
    # single-lane roundabout: enter from the south, take the third exit, leave to the west
    "roundabout-left": RoadSpec(
        "roundabout-v0",
        [
            ("ser", "ses"),  # south entry: straight approach towards the ring
            ("ses", "se"),  # south entry: curve into the ring
            ("se", "ex"),  # ring: south entry to east exit
            ("ex", "ee"),  # ring: east exit to east entry
            ("ee", "nx"),  # ring: east entry to north exit
            ("nx", "ne"),  # ring: north exit to north entry
            ("ne", "wx"),  # ring: north entry to west exit
            ("wx", "wxs"),  # west exit: curve out of the ring
            ("wxs", "wxr"),  # west exit: straight road away from the ring
        ],
        lanes=1,
        extension=400.0,
        screen_size=(900, 900),
        centering_position=(0.5, 0.5),
    ),
    # single-lane 4-way intersection: enter from the south, turn right, leave to the east
    "intersection-right": RoadSpec(
        "intersection-v0",
        [
            ("o0", "ir0"),  # south approach towards the intersection
            ("ir0", "il3"),  # right turn through the intersection
            ("il3", "o3"),  # east road away from the intersection
        ],
        lanes=1,
        extension=400.0,
        screen_size=(900, 900),
        centering_position=(0.5, 0.5),
    ),
    # single-lane 4-way intersection: enter from the south, go straight, leave to the north
    "intersection-straight": RoadSpec(
        "intersection-v0",
        [
            ("o0", "ir0"),  # south approach towards the intersection
            ("ir0", "il2"),  # straight through the intersection
            ("il2", "o2"),  # north road away from the intersection
        ],
        lanes=1,
        extension=400.0,
        screen_size=(900, 900),
        centering_position=(0.5, 0.5),
    ),
    # single-lane 4-way intersection: enter from the south, turn left, leave to the west
    "intersection-left": RoadSpec(
        "intersection-v0",
        [
            ("o0", "ir0"),  # south approach towards the intersection
            ("ir0", "il1"),  # left turn through the intersection
            ("il1", "o1"),  # west road away from the intersection
        ],
        lanes=1,
        extension=400.0,
        screen_size=(900, 900),
        centering_position=(0.5, 0.5),
    ),
}


def unit(heading: float) -> np.ndarray:
    """
    Length-1 vector pointing along the heading. 
    """
    return np.round([np.cos(heading), np.sin(heading)], 12) # rounded to eliminate float error


class RouteFrame:
    """Converts between world coordinates and (s, d) along the route of an environment's RoadSpec"""

    def __init__(self, env: AbstractEnv) -> None:
        spec = getattr(env, "road_spec", ROADS["straight"])
        self.network = env.road.network
        self.edges = list(spec.route)
        if spec.extension is not None:
            self.edges = (
                [(ROUTE_START, self.edges[0][0])]
                + self.edges
                + [(self.edges[-1][1], ROUTE_END)]
            )

        # Each segment is measured along one of its lanes: lane 0 on the first segment, and on
        # later ones the lane that continues where the previous reference lane ended, which is
        # also the lane a vehicle following the route picks
        self.lane_ids: list[int] = []
        self.offsets: list[float] = []
        s, end = 0.0, None
        for edge in self.edges:
            lanes = self.network.graph[edge[0]][edge[1]]
            lane_id = (
                0
                if end is None
                else int(np.argmin([np.linalg.norm(l.position(0, 0) - end) for l in lanes]))
            )
            self.lane_ids.append(lane_id)
            self.offsets.append(s)
            s += lanes[lane_id].length
            end = lanes[lane_id].position(lanes[lane_id].length, 0)

    def reference_lane(self, segment: int) -> AbstractLane:
        return self.network.get_lane((*self.edges[segment], self.lane_ids[segment]))

    def segment_at(self, s: float) -> int:
        return max(int(np.searchsorted(self.offsets, s, side="right")) - 1, 0)

    def to_road(self, position: np.ndarray) -> tuple[float, float]:
        """(s, d) of the route segment closest to the position"""
        best = None
        for segment in range(len(self.edges)):
            lane = self.reference_lane(segment)
            longitudinal, lateral = lane.local_coordinates(np.asarray(position))
            beyond = max(0.0, -longitudinal, longitudinal - lane.length)
            if len(self.edges) == 1:
                beyond = 0.0
            cost = abs(lateral) + beyond
            if best is None or cost < best[0]:
                best = (cost, self.offsets[segment] + longitudinal, lateral)
        return best[1], best[2]

    def to_world(self, s: float, d: float) -> np.ndarray:
        segment = self.segment_at(s)
        return self.reference_lane(segment).position(s - self.offsets[segment], d)

    def heading_at(self, s: float) -> float:
        segment = self.segment_at(s)
        return self.reference_lane(segment).heading_at(s - self.offsets[segment])

    def velocity_to_world(self, s: float, velocity: np.ndarray) -> np.ndarray:
        h = self.heading_at(s)
        return (
            velocity[0] * unit(h) + # forward velocity
            velocity[1] * unit(h + np.pi / 2) # sideways velocity
        )

    def velocity_to_road(self, s: float, velocity: np.ndarray) -> np.ndarray:
        h = self.heading_at(s)
        return np.array([
            velocity @ unit(h), # forward velocity
            velocity @ unit(h + np.pi / 2) # sideways velocity
        ])

    def lane_index_at(self, s: float, lane: int) -> LaneIndex:
        segment = self.segment_at(s)
        _from, _to = self.edges[segment]
        lanes = len(self.network.graph[_from][_to])
        return _from, _to, min(self.lane_ids[segment] + lane, lanes - 1)

    def route_from(self, s: float, lane: int) -> Route:
        """Route for a vehicle at s in the given lane: its lane, then every later segment"""
        segment = self.segment_at(s)
        return [self.lane_index_at(s, lane)] + [
            (*edge, None) for edge in self.edges[segment + 1 :]
        ]


def extend_route(network: RoadNetwork, spec: RoadSpec) -> None:
    """Adds straight road before the route's first segment and after its last, lane for lane"""
    first, last = spec.route[0], spec.route[-1]
    for lane in network.graph[first[0]][first[1]]:
        start, heading = lane.position(0, 0), lane.heading_at(0)
        network.add_lane(
            ROUTE_START,
            first[0],
            StraightLane(
                start - spec.extension * unit(heading),
                start,
                line_types=lane.line_types,
                speed_limit=lane.speed_limit,
            ),
        )
    for lane in network.graph[last[0]][last[1]]:
        end, heading = lane.position(lane.length, 0), lane.heading_at(lane.length)
        network.add_lane(
            last[1],
            ROUTE_END,
            StraightLane(
                end,
                end + spec.extension * unit(heading),
                line_types=lane.line_types,
                speed_limit=lane.speed_limit,
            ),
        )


def num_lanes(env: AbstractEnv) -> int:
    spec = getattr(env, "road_spec", ROADS["straight"])
    return spec.lanes


def speed_limit(env: AbstractEnv) -> float:
    """Fastest of TARGET_SPEEDS that keeps the route's tightest curve within LATERAL_ACCELERATION"""
    frame = RouteFrame(env)
    curvature = 0.0
    for segment in range(len(frame.edges)):
        lane = frame.reference_lane(segment)
        longitudinal = np.linspace(0.0, lane.length, max(int(lane.length), 2))
        headings = np.unwrap([lane.heading_at(l) for l in longitudinal])
        curvature = max(curvature, float(np.abs(np.gradient(headings, longitudinal)).max()))
    return float(max(v for v in TARGET_SPEEDS if v**2 * curvature <= LATERAL_ACCELERATION))


def prepare_road(env: AbstractEnv) -> None:
    """
    After env.reset(): for roads with an extension, extends the route and replaces the
    environment's own vehicles with the platoon's agents, lined up at the route's start
    """
    spec = getattr(env, "road_spec", ROADS["straight"])
    if spec.extension is None:
        return

    extend_route(env.road.network, spec)

    # the environment's own traffic would otherwise keep spawning and removing vehicles
    for hook in ("_spawn_vehicle", "_clear_vehicles"):
        if hasattr(env, hook):
            setattr(env, hook, lambda *args, **kwargs: None)

    frame = RouteFrame(env)
    env.road.vehicles = []
    env.controlled_vehicles = []
    for _ in range(env.config["controlled_vehicles"]):
        vehicle = env.action_type.vehicle_class(
            env.road,
            frame.to_world(spec.extension, 0.0),
            frame.heading_at(spec.extension),
            speed_limit(env),
        )
        env.controlled_vehicles.append(vehicle)
        env.road.vehicles.append(vehicle)

    # link the actions and observations to the new agents
    env.define_spaces()


def to_road_frame(frame: RouteFrame, state: np.ndarray) -> np.ndarray:
    """[x, y, vx, vy] converted to [s, d, vs, vd]"""
    s, d = frame.to_road(state[0:2])
    return np.array([s, d, *frame.velocity_to_road(s, state[2:4])])


def stddevs_to_road_frame(heading: float, sigma: np.ndarray) -> np.ndarray:
    """
    World-frame std devs [x, y, vx, vy] rotated onto the road's axes at this heading:
    [s, d, vs, vd]. A detection stores one std dev per element, so only the diagonal of
    the rotated covariance is kept:
        sigma_s^2 = cos^2(h) sigma_x^2 + sin^2(h) sigma_y^2
        sigma_d^2 = sin^2(h) sigma_x^2 + cos^2(h) sigma_y^2
    and the same for the velocities. Equal x and y std devs come out unchanged.
    """
    c2, s2 = np.cos(heading) ** 2, np.sin(heading) ** 2
    var = sigma**2
    return np.sqrt(
        [
            c2 * var[0] + s2 * var[1],
            s2 * var[0] + c2 * var[1],
            c2 * var[2] + s2 * var[3],
            s2 * var[2] + c2 * var[3],
        ]
    )


def detection_to_road_frame(frame: RouteFrame, detection: Detection) -> Detection:
    """
    The detection with every state converted to [s, d, vs, vd], and every std dev rotated
    onto the road's axes at that state's position
    """
    states = [to_road_frame(frame, state) for state in detection.obs_states]
    sigmas = [
        stddevs_to_road_frame(frame.heading_at(state[0]), sigma)
        for state, sigma in zip(states, detection.obs_stddevs)
    ]
    return replace(
        detection,
        obs_states=np.array(states).reshape(-1, 4),
        obs_stddevs=np.array(sigmas).reshape(-1, 4),
    )
