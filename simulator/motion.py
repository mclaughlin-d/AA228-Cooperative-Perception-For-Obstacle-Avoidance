"""Motion models: the agent's assumption about how objects move"""

import numpy as np
from perception import MIN_NOISE_SCALE, NOISE_AT_MAX_RANGE

SENSOR_RESOLUTION = MIN_NOISE_SCALE * NOISE_AT_MAX_RANGE[0:2]

# process noise std dev per sqrt(second) on [x, y, vx, vy]: motion the model misses.
PROCESS_NOISE = np.array(
    [
        # x, y: jitter against particle collapse
        SENSOR_RESOLUTION[0],
        SENSOR_RESOLUTION[1],
        # vx: from simulator trials; covers stop-and-go speed changes
        # Sudden moves are handled by particle injection, not process noise
        1.0,
        # vy: jitter against particle collapse
        # Sudden moves are handled by particle injection, not process noise
        SENSOR_RESOLUTION[1],
    ]
)


class ConstantVelocityMotion:
    def __init__(self, process_noise: np.ndarray = PROCESS_NOISE) -> None:
        self.process_noise = process_noise

    def propagate(
        self, particles: np.ndarray, dt: float, rng: np.random.Generator
    ) -> np.ndarray:
        """(n, 4) particles of [x, y, vx, vy] now -> (n, 4) particles dt seconds later"""
        moved = particles.copy()
        moved[:, 0:2] += moved[:, 2:4] * dt
        # no noise -> draw nothing, so a noise-free model (the planner's) leaves rng untouched
        if np.any(self.process_noise):
            moved += rng.normal(0.0, self.process_noise * np.sqrt(dt), size=moved.shape)
        return moved
