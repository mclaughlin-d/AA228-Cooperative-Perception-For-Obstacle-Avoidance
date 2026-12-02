import numpy as np
from common import LANE_WIDTH, LANES, TARGET_SPEEDS, Action

VEHICLE_LENGTH = 5.0  # m
MIN_GAP = 10.0  # m
TIME_HEADWAY = 1.5  # s
TTC_LIMIT = 4.0  # s
REAR_GAP = 8.0  # m


def lane_of(y):
    return np.clip(np.rint(y / LANE_WIDTH), 0, LANES - 1)


def safe_gap(speed):
    return MIN_GAP + TIME_HEADWAY * speed


def gap_ahead(objects, x, speed, lane):
    ahead = (lane_of(objects[:, 1]) == lane) & (objects[:, 0] > x)
    if not ahead.any():
        return np.inf, 0.0
    nearest = objects[ahead][np.argmin(objects[ahead, 0])]
    return nearest[0] - x - VEHICLE_LENGTH, speed - nearest[2]


def lane_free(objects, x, speed, lane):
    gap, closing = gap_ahead(objects, x, speed, lane)
    if gap < safe_gap(speed) or (closing > 0 and gap / closing < TTC_LIMIT):
        return False
    behind = (lane_of(objects[:, 1]) == lane) & (objects[:, 0] <= x)
    return not np.any(behind & (x - objects[:, 0] - VEHICLE_LENGTH < REAR_GAP))


class RuleBasedPolicy:
    def __init__(self, dt):
        self.dt = dt

    def plan(self, ego, belief):
        objects = np.array([t.filter.mean() for t in belief.tracks.values()]).reshape(-1, 4)
        x, speed = ego[0], ego[2]
        lane = int(lane_of(ego[1]))
        gap, closing = gap_ahead(objects, x, speed, lane)

        if closing > 0 and gap / closing < TTC_LIMIT:
            if lane > 0 and lane_free(objects, x, speed, lane - 1):
                return Action.LANE_LEFT
            if lane < LANES - 1 and lane_free(objects, x, speed, lane + 1):
                return Action.LANE_RIGHT
            return Action.SLOWER
        if gap < MIN_GAP or (closing > 0 and gap < safe_gap(speed)):
            return Action.SLOWER
        if speed < TARGET_SPEEDS[-1] and gap > safe_gap(speed + 5):
            return Action.FASTER
        return Action.IDLE
