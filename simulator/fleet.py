
from collections.abc import Callable
from typing import NamedTuple, TypeAlias

import numpy as np
from common import LANE_WIDTH

# Optional reward constants for keeping formation
FORMATION_WEIGHT = 0.5  # up to -0.5 per step for being far off the formation gap
PASS_PENALTY = 2.0  # per teammate overtaken in one step
REJOIN_REWARD = 0.3  # per lane moved towards the leader's lane (the same is lost per lane away)


class Fleet(NamedTuple):
    """Where ego's teammates ahead of it are, at one instant"""

    ahead: int  # teammates ahead of ego
    lanes_to_leader: int | None  # lanes to the frontmost teammate ahead; None if none ahead
    gap: float | None  # metres to the nearest teammate ahead, in any lane; None if none ahead


def fleet_ahead(ego: np.ndarray, objects: np.ndarray, teammates: np.ndarray) -> Fleet:
    """
    teammates: indices into objects of ego's teammates.

    Plain Python over the teammate rows: there are only a few, and numpy's per-call
    overhead costs far more than the arithmetic on arrays this small.
    """
    ex, ey = float(ego[0]), float(ego[1])
    ahead = [(x - ex, y) for x, y in objects[teammates, :2].tolist() if x > ex]
    if not ahead:
        return Fleet(0, None, None)
    lead_y = max(ahead, key=lambda t: t[0])[1]
    lanes = abs(round(lead_y / LANE_WIDTH) - round(ey / LANE_WIDTH))
    return Fleet(len(ahead), lanes, min(dx for dx, _ in ahead))

# reward(ego, prev_lane, crashed, fleet_before, fleet_after) of one imagined planning
# step; the fleet arguments are None without formation terms. See Scenario.reward
RewardFn: TypeAlias = Callable[[np.ndarray, int, bool, Fleet | None, Fleet | None], float]
