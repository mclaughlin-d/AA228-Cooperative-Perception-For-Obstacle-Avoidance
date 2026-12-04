"""Draws each agent's belief particles on the highway-env view, one color per agent"""

import numpy as np
import pygame
from belief import FactoredBelief
from highway_env.envs.common.abstract import AbstractEnv
from highway_env.envs.common.graphics import ObservationGraphics
from highway_env.road.graphics import WorldSurface
from roads import RouteFrame

AGENT_COLORS = [
    (30, 110, 255),  # blue
    (255, 120, 0),  # orange
    (0, 170, 70),  # green
    (200, 0, 200),  # purple
    (220, 30, 30),  # red
    (0, 170, 200),  # teal
]
PARTICLE_RADIUS = 2  # pixels
AGENT_RING_RADIUS = 3.5  # meters


class BeliefOverlay:
    def __init__(self, env: AbstractEnv, playback_speed: float = 1.0) -> None:
        self.env = env
        self.playback_speed = playback_speed
        # per agent: world positions and velocities of its particles, (n, 2) each
        self.positions: list[np.ndarray] = []
        self.velocities: list[np.ndarray] = []
        self.updated_at_step = 0

    def update(self, beliefs: list[FactoredBelief], frame: RouteFrame) -> None:
        """Convert particles from the road frame [s, d, vs, vd] to world coordinates"""
        self.positions, self.velocities = [], []
        for belief in beliefs:
            particles = [t.filter.particles for t in belief.tracks.values()]
            if not particles:
                self.positions.append(np.empty((0, 2)))
                self.velocities.append(np.empty((0, 2)))
                continue
            p = np.concatenate(particles)
            self.positions.append(np.array([frame.to_world(s, d) for s, d in p[:, :2]]))
            self.velocities.append(
                np.array(
                    [frame.velocity_to_world(s, v) for s, v in zip(p[:, 0], p[:, 2:])]
                )
            )
        self.updated_at_step = self.env.steps

    def draw(self, surface: WorldSurface) -> None:
        viewer = self.env.viewer
        if viewer is not None and not viewer.offscreen:
            # one frame per simulation step
            viewer.clock.tick(
                self.env.config["simulation_frequency"] * self.playback_speed
            )

        # frames are drawn between updates, so move particles along their velocity
        elapsed = (self.env.steps - self.updated_at_step) / self.env.config[
            "simulation_frequency"
        ]
        for i, (positions, velocities) in enumerate(
            zip(self.positions, self.velocities)
        ):
            color = AGENT_COLORS[i % len(AGENT_COLORS)]
            for x, y in positions + velocities * elapsed:
                pygame.draw.circle(
                    surface, color, surface.pos2pix(x, y), PARTICLE_RADIUS
                )

        for i, vehicle in enumerate(self.env.controlled_vehicles):
            color = AGENT_COLORS[i % len(AGENT_COLORS)]
            pygame.draw.circle(
                surface,
                color,
                surface.vec2pix(vehicle.position),
                surface.pix(AGENT_RING_RADIUS),
                width=2,
            )


# highway-env has no drawing hook, so wrap its last draw call before the frame is shown
_overlays: dict[int, BeliefOverlay] = {}  # id of drawing surface -> overlay
_original_display = ObservationGraphics.display


def _display_with_overlay(obs, sim_surface) -> None:
    _original_display(obs, sim_surface)
    overlay = _overlays.get(id(sim_surface))
    if overlay is not None:
        overlay.draw(sim_surface)


ObservationGraphics.display = staticmethod(_display_with_overlay)


def attach(overlay: BeliefOverlay) -> None:
    """Needs the viewer, so render once first"""
    viewer = overlay.env.viewer
    if viewer is None:
        raise RuntimeError("render the environment once before attaching an overlay")
    _overlays[id(viewer.sim_surface)] = overlay


def detach(overlay: BeliefOverlay) -> None:
    viewer = overlay.env.viewer
    if viewer is not None:
        _overlays.pop(id(viewer.sim_surface), None)
