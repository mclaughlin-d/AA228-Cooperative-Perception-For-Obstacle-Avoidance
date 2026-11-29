"""Motion models: the agent's assumption about how objects move"""

import numpy as np

# process noise std dev per sqrt(second) on [x, y, vx, vy]: motion the model misses.
PROCESS_NOISE = np.array([0.1, 0.1, 1.0, 0.1])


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
            moved += rng.normal(
                0.0, self.process_noise * np.sqrt(dt), size=moved.shape
            )
        return moved
