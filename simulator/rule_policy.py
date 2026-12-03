import numpy as np
from common import LANE_WIDTH, Action

VEHICLE_LENGTH = 5.0  # m
MIN_GAP = 10.0  # m
TIME_HEADWAY = 1.5  # s
TTC_LIMIT = 4.0  # s
REAR_GAP = 8.0  # m
PLATOON_BAND = 5.0  # m, a teammate behind further than 2x this past the formation gap is lagging
GAP_GAIN = 0.5  # 1/s: each metre off the formation gap adds 0.5 m/s to the desired speed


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

    def leader_lane(self, objects, ids, x):
        mates = np.array([i in self.teammates for i in ids], dtype=bool)
        mates &= objects[:, 0] > x
        if not mates.any():
            return None
        return int(lane_of(objects[mates][np.argmax(objects[mates, 0]), 1], self.lanes))

    def teammate_lagging(self, objects, ids, x, lane):
        mates = np.array([i in self.teammates for i in ids], dtype=bool)
        behind = mates & (objects[:, 0] < x) & (lane_of(objects[:, 1], self.lanes) == lane)
        if not behind.any():
            return False
        gap = x - objects[behind, 0].max() - VEHICLE_LENGTH
        return gap > self.platoon_gap + 2 * PLATOON_BAND

    def plan(self, ego, belief):
        ids = list(belief.tracks)
        objects = np.array([belief.tracks[i].filter.mean() for i in ids]).reshape(-1, 4)
        x, speed = ego[0], ego[2]
        lane = int(lane_of(ego[1], self.lanes))
        gap, closing, ahead = self.gap_ahead(objects, x, speed, lane)
        teammate_ahead = ahead is not None and ids[ahead] in self.teammates
        # wait one speed level below the limit for a teammate that has fallen behind
        limit = self.max_speed - 5 if self.teammate_lagging(objects, ids, x, lane) else self.max_speed

        if closing > 0 and gap / closing < TTC_LIMIT:
            if teammate_ahead:
                return Action.SLOWER
            if lane > 0 and self.lane_free(objects, ids, x, speed, lane - 1):
                return Action.LANE_LEFT
            if lane < self.lanes - 1 and self.lane_free(objects, ids, x, speed, lane + 1):
                return Action.LANE_RIGHT
            return Action.SLOWER

        target = self.leader_lane(objects, ids, x)
        if target is not None and target != lane:
            side = 1 if target > lane else -1
            if self.lane_free(objects, ids, x, speed, lane + side):
                return Action.LANE_RIGHT if side > 0 else Action.LANE_LEFT

        if teammate_ahead:
            # the teammate's speed, nudged by how far off the formation gap we are
            desired = (speed - closing) + GAP_GAIN * (gap - self.platoon_gap)
            if desired > speed + 2.5 and speed < limit:
                return Action.FASTER
            if desired < speed - 2.5:
                return Action.SLOWER
            return Action.IDLE

        if gap < MIN_GAP or (closing > 0 and gap < safe_gap(speed)):
            return Action.SLOWER
        if speed > limit + 2.5:
            return Action.SLOWER
        if speed < limit and gap > safe_gap(speed + 5):
            return Action.FASTER
        return Action.IDLE
