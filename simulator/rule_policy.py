import numpy as np
from common import LANE_WIDTH, Action

VEHICLE_LENGTH = 5.0  # m
MIN_GAP = 10.0  # m
TIME_HEADWAY = 1.5  # s
TTC_LIMIT = 4.0  # s
REAR_GAP = 8.0  # m
PLATOON_BAND = 5.0  # m, tolerance around the formation gap before changing speed


def lane_of(y, lanes):
    return np.clip(np.rint(y / LANE_WIDTH), 0, lanes - 1)


def safe_gap(speed):
    return MIN_GAP + TIME_HEADWAY * speed


class RuleBasedPolicy:
    def __init__(self, dt, lanes, max_speed, teammates, spacing):
        self.dt = dt
        self.lanes = lanes
        self.max_speed = max_speed
        self.teammates = teammates  # body_ids of every controlled vehicle
        self.platoon_gap = max(spacing - VEHICLE_LENGTH, MIN_GAP)  # bumper to bumper

    def gap_ahead(self, objects, x, speed, lane):
        ahead = (lane_of(objects[:, 1], self.lanes) == lane) & (objects[:, 0] > x)
        if not ahead.any():
            return np.inf, 0.0, None
        i = np.flatnonzero(ahead)[np.argmin(objects[ahead, 0])]
        return objects[i, 0] - x - VEHICLE_LENGTH, speed - objects[i, 2], i

    def lane_free(self, objects, ids, x, speed, lane):
        gap, closing, i = self.gap_ahead(objects, x, speed, lane)
        needed = self.platoon_gap if i is not None and ids[i] in self.teammates else safe_gap(speed)
        if gap < needed or (closing > 0 and gap / closing < TTC_LIMIT):
            return False
        behind = (lane_of(objects[:, 1], self.lanes) == lane) & (objects[:, 0] <= x)
        return not np.any(behind & (x - objects[:, 0] - VEHICLE_LENGTH < REAR_GAP))

    def plan(self, ego, belief):
        ids = list(belief.tracks)
        objects = np.array([belief.tracks[i].filter.mean() for i in ids]).reshape(-1, 4)
        x, speed = ego[0], ego[2]
        lane = int(lane_of(ego[1], self.lanes))
        gap, closing, ahead = self.gap_ahead(objects, x, speed, lane)
        teammate_ahead = ahead is not None and ids[ahead] in self.teammates

        if closing > 0 and gap / closing < TTC_LIMIT:
            if teammate_ahead:
                return Action.SLOWER
            if lane > 0 and self.lane_free(objects, ids, x, speed, lane - 1):
                return Action.LANE_LEFT
            if lane < self.lanes - 1 and self.lane_free(objects, ids, x, speed, lane + 1):
                return Action.LANE_RIGHT
            return Action.SLOWER

        if teammate_ahead:
            if gap < self.platoon_gap:
                return Action.SLOWER
            if gap > self.platoon_gap + PLATOON_BAND and speed < self.max_speed:
                return Action.FASTER
            return Action.IDLE

        if gap < MIN_GAP or (closing > 0 and gap < safe_gap(speed)):
            return Action.SLOWER
        if speed < self.max_speed and gap > safe_gap(speed + 5):
            return Action.FASTER
        return Action.IDLE
