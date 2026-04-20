"""
envs/renderer.py — Pygame-based 2D renderer for Armagetron RL episodes.

Draws a top-down view of the game:
  - Cycle positions and headings (triangles)
  - Wall trails behind each cycle
  - Sensor rays from the learner
  - Arena walls detected from ray hit points
  - HUD with score, IQ, episode info

Usage:
    renderer = ArmaRenderer(width=1000, height=750)
    renderer.reset()
    renderer.render(state, info)        # call every step
    renderer.render(state, info, "WIN") # overlay at episode end
    renderer.close()
"""

from __future__ import annotations

import math
import time
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import pygame
import numpy as np

from bridge.client import State, AgentObs

# ── colours ──────────────────────────────────────────────────────────

BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
DARK_GREY = (20, 20, 30)
MID_GREY = (60, 60, 60)
LIGHT_GREY = (100, 100, 100)

CYAN = (0, 220, 255)
CYAN_TRAIL = (0, 140, 180)
RED = (255, 60, 60)
RED_TRAIL = (180, 30, 30)
ORANGE = (255, 160, 40)
YELLOW = (255, 220, 0)
GREEN = (80, 255, 80)
BLUE = (60, 100, 255)

AGENT_COLOURS = [CYAN, RED, ORANGE, BLUE]
TRAIL_COLOURS = [CYAN_TRAIL, RED_TRAIL, (100, 60, 0), (20, 40, 120)]

ARENA_WALL_COLOUR = (80, 80, 120)


class ArmaRenderer:
    """Real-time 2D visualisation of an Armagetron episode."""

    def __init__(
        self,
        width: int = 1000,
        height: int = 750,
        fps: int = 30,
        show_rays: bool = True,
        trail_max_len: int = 5000,
    ):
        self._width = width
        self._height = height
        self._fps = fps
        self._show_rays = show_rays
        self._trail_max_len = trail_max_len

        # pygame state (lazy init)
        self._screen: Optional[pygame.Surface] = None
        self._clock: Optional[pygame.time.Clock] = None
        self._font: Optional[pygame.font.Font] = None
        self._font_big: Optional[pygame.font.Font] = None
        self._font_medium: Optional[pygame.font.Font] = None
        self._initialised = False

        # per-episode state
        self._trails: List[deque] = []  # list of deque[(x,y)]
        self._episode = 0
        self._step = 0
        self._wins = 0
        self._losses = 0

        # wall boundary points detected from rays
        self._wall_points: deque = deque(maxlen=2000)

        # camera
        self._cam_cx = 0.0
        self._cam_cy = 0.0
        self._cam_scale = 1.0  # pixels per game unit

    # ── public API ───────────────────────────────────────────────

    def reset(self) -> None:
        """Reset trails and per-episode counters."""
        self._trails = []
        self._step = 0
        self._episode += 1
        self._wall_points.clear()

    def set_fps(self, fps: int) -> None:
        self._fps = max(1, fps)

    def record_episode_end(self, won: bool) -> None:
        if won:
            self._wins += 1
        else:
            self._losses += 1

    def render(
        self,
        state: State,
        info: Dict[str, Any],
        episode_result: Optional[str] = None,
    ) -> bool:
        """
        Draw one frame. Returns False if the window was closed.
        """
        self._ensure_init()
        assert self._screen is not None and self._clock is not None

        self._step += 1

        # Collect wall hit points from ray data (to visualise arena boundary)
        self._collect_wall_points(state)

        # Update camera to fit the action
        self._update_camera(state)

        # Record trails
        self._update_trails(state)

        # ── draw ──
        self._screen.fill(DARK_GREY)

        self._draw_grid()
        self._draw_wall_boundary()
        self._draw_trails(state)

        if self._show_rays and state.agents:
            self._draw_rays(state.agents[0])

        self._draw_cycles(state, info)
        self._draw_hud(state, info)

        if episode_result:
            self._draw_result_overlay(episode_result)

        pygame.display.flip()
        self._clock.tick(self._fps)

        return True

    def close(self) -> None:
        if self._initialised:
            pygame.quit()
            self._initialised = False
            self._screen = None

    # ── initialisation ───────────────────────────────────────────

    def _ensure_init(self) -> None:
        if self._initialised:
            return
        pygame.init()
        pygame.display.set_caption("Armagetron RL Agent - Live View")
        self._screen = pygame.display.set_mode(
            (self._width, self._height), pygame.RESIZABLE
        )
        self._clock = pygame.time.Clock()
        self._font = pygame.font.SysFont("consolas", 16)
        self._font_medium = pygame.font.SysFont("consolas", 28, bold=True)
        self._font_big = pygame.font.SysFont("consolas", 64, bold=True)
        self._initialised = True

    # ── coordinate transforms ────────────────────────────────────

    def _game_to_screen(self, gx: float, gy: float) -> Tuple[int, int]:
        """Convert game-world coordinates to screen pixel coords."""
        sx = (gx - self._cam_cx) * self._cam_scale + self._width / 2
        sy = (self._cam_cy - gy) * self._cam_scale + self._height / 2  # flip Y
        return int(sx), int(sy)

    def _collect_wall_points(self, state: State) -> None:
        """Use ray endpoints to detect arena wall positions."""
        for a in state.agents:
            if not a.alive or not a.rays:
                continue
            num_rays = min(len(a.rays), 16)
            heading = math.atan2(a.dir_y, a.dir_x)
            for r in range(num_rays):
                angle = heading + r * (2.0 * math.pi / num_rays)
                dist = a.rays[r]
                # Only collect hits that are likely walls (longer range hits)
                if dist > 2.0:
                    hx = a.pos_x + dist * math.cos(angle)
                    hy = a.pos_y + dist * math.sin(angle)
                    self._wall_points.append((hx, hy))

    def _update_camera(self, state: State) -> None:
        """Auto-zoom camera to fit the arena and all agents."""
        # Gather all relevant points
        xs, ys = [], []
        for a in state.agents:
            if a.alive:
                xs.append(a.pos_x)
                ys.append(a.pos_y)

        for trail in self._trails:
            if len(trail) > 0:
                xs.append(trail[0][0])
                ys.append(trail[0][1])
                xs.append(trail[-1][0])
                ys.append(trail[-1][1])

        # Include wall points for camera bounds
        if self._wall_points:
            # Sample some wall points to avoid iterating all
            sample_count = min(len(self._wall_points), 100)
            step = max(1, len(self._wall_points) // sample_count)
            wall_list = list(self._wall_points)
            for i in range(0, len(wall_list), step):
                xs.append(wall_list[i][0])
                ys.append(wall_list[i][1])

        if not xs:
            return

        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)

        range_x = max(max_x - min_x, 20)
        range_y = max(max_y - min_y, 20)

        # Fit with padding
        padding = 80  # pixels
        avail_w = self._width - 2 * padding
        avail_h = self._height - 2 * padding
        scale_x = avail_w / range_x
        scale_y = avail_h / range_y
        target_scale = min(scale_x, scale_y)

        # Smooth zoom (faster at start, slower later)
        alpha = 0.4 if self._step < 5 else 0.1
        self._cam_scale += alpha * (target_scale - self._cam_scale)
        self._cam_cx += alpha * ((min_x + max_x) / 2 - self._cam_cx)
        self._cam_cy += alpha * ((min_y + max_y) / 2 - self._cam_cy)

    def _update_trails(self, state: State) -> None:
        """Append current positions to trail history."""
        while len(self._trails) < len(state.agents):
            self._trails.append(deque(maxlen=self._trail_max_len))

        for i, a in enumerate(state.agents):
            if a.alive:
                self._trails[i].append((a.pos_x, a.pos_y))

    # ── drawing helpers ──────────────────────────────────────────

    def _draw_grid(self) -> None:
        """Draw a subtle grid for spatial reference."""
        assert self._screen is not None
        grid_step = 20  # game units
        g_left = self._cam_cx - self._width / (2 * max(self._cam_scale, 0.01))
        g_right = self._cam_cx + self._width / (2 * max(self._cam_scale, 0.01))
        g_bottom = self._cam_cy - self._height / (2 * max(self._cam_scale, 0.01))
        g_top = self._cam_cy + self._height / (2 * max(self._cam_scale, 0.01))

        start_x = int(g_left // grid_step) * grid_step
        start_y = int(g_bottom // grid_step) * grid_step

        grid_color = (30, 30, 45)
        x = start_x
        while x <= g_right:
            p1 = self._game_to_screen(x, g_bottom)
            p2 = self._game_to_screen(x, g_top)
            pygame.draw.line(self._screen, grid_color, p1, p2, 1)
            x += grid_step
        y = start_y
        while y <= g_top:
            p1 = self._game_to_screen(g_left, y)
            p2 = self._game_to_screen(g_right, y)
            pygame.draw.line(self._screen, grid_color, p1, p2, 1)
            y += grid_step

    def _draw_wall_boundary(self) -> None:
        """Draw arena walls detected from ray hit points."""
        assert self._screen is not None
        if len(self._wall_points) < 2:
            return
        # Draw wall hit points as small dots to outline the boundary
        for wx, wy in self._wall_points:
            sp = self._game_to_screen(wx, wy)
            self._screen.set_at(sp, ARENA_WALL_COLOUR)
            # Draw a slightly larger dot for better visibility
            pygame.draw.circle(self._screen, ARENA_WALL_COLOUR, sp, 1)

    def _draw_trails(self, state: State) -> None:
        """Draw wall trails as coloured lines."""
        assert self._screen is not None
        for i, trail in enumerate(self._trails):
            if len(trail) < 2:
                continue
            # Skip dead-on-spawn agents (agent 2 that was killed immediately)
            if i >= len(state.agents):
                continue
            # If this agent was never really alive (killed immediately), dim it heavily
            if i >= 2 and not state.agents[i].alive and len(trail) < 5:
                continue

            colour = TRAIL_COLOURS[i % len(TRAIL_COLOURS)]
            points = [self._game_to_screen(x, y) for x, y in trail]
            pygame.draw.lines(self._screen, colour, False, points, 3)

    def _draw_rays(self, agent: AgentObs) -> None:
        """Draw sensor rays from the learner agent."""
        assert self._screen is not None
        if not agent.rays or not agent.alive:
            return

        num_rays = min(len(agent.rays), 16)
        origin = self._game_to_screen(agent.pos_x, agent.pos_y)

        # Rays are cast relative to heading: ray[0] = forward, evenly spaced around 360
        heading_angle = math.atan2(agent.dir_y, agent.dir_x)

        for r in range(num_rays):
            angle = heading_angle + r * (2.0 * math.pi / num_rays)
            dist = agent.rays[r]
            end_x = agent.pos_x + dist * math.cos(angle)
            end_y = agent.pos_y + dist * math.sin(angle)
            end_screen = self._game_to_screen(end_x, end_y)

            # Colour: green for safe, red for danger
            norm = min(dist / 30.0, 1.0)  # 30 game units = fully safe
            r_val = int(255 * (1 - norm))
            g_val = int(200 * norm)
            ray_color = (r_val, g_val, 50)

            pygame.draw.line(self._screen, ray_color, origin, end_screen, 1)
            pygame.draw.circle(self._screen, ray_color, end_screen, 2)

    def _draw_cycles(self, state: State, info: Dict[str, Any]) -> None:
        """Draw cycle positions as directional triangles."""
        assert self._screen is not None
        ai_iq = info.get("ai_iq", "?")

        for i, a in enumerate(state.agents):
            # Skip the 3rd agent that was killed immediately (the trim artifact)
            if i >= 2 and not a.alive and (i >= len(self._trails) or len(self._trails[i]) < 5):
                continue

            colour = AGENT_COLOURS[i % len(AGENT_COLOURS)]
            pos = self._game_to_screen(a.pos_x, a.pos_y)

            if not a.alive:
                # Dead: draw explosion marker
                s = 8
                pygame.draw.line(self._screen, RED,
                                 (pos[0] - s, pos[1] - s), (pos[0] + s, pos[1] + s), 3)
                pygame.draw.line(self._screen, RED,
                                 (pos[0] - s, pos[1] + s), (pos[0] + s, pos[1] - s), 3)
                # Label who died
                label = "RL DEAD" if i == 0 else "AI DEAD"
                if self._font:
                    text_surf = self._font.render(label, True, RED)
                    self._screen.blit(text_surf, (pos[0] - text_surf.get_width() // 2,
                                                   pos[1] + s + 4))
                continue

            # Draw a triangle pointing in the direction of travel
            heading = math.atan2(a.dir_y, a.dir_x)
            size = max(10, int(14 * self._cam_scale / 3))

            # Triangle vertices: tip + two base corners
            tip_x = pos[0] + int(size * math.cos(heading))
            tip_y = pos[1] - int(size * math.sin(heading))

            left_angle = heading + 2.5
            right_angle = heading - 2.5
            base = int(size * 0.6)

            left_x = pos[0] + int(base * math.cos(left_angle))
            left_y = pos[1] - int(base * math.sin(left_angle))
            right_x = pos[0] + int(base * math.cos(right_angle))
            right_y = pos[1] - int(base * math.sin(right_angle))

            pygame.draw.polygon(self._screen, colour,
                                [(tip_x, tip_y), (left_x, left_y), (right_x, right_y)])
            pygame.draw.polygon(self._screen, WHITE,
                                [(tip_x, tip_y), (left_x, left_y), (right_x, right_y)], 1)

            # Glow effect around cycle
            pygame.draw.circle(self._screen, colour, pos, size + 2, 1)

            # Label
            if i == 0:
                label = "RL AGENT"
            else:
                label = f"AI (IQ {ai_iq})"
            if self._font:
                text_surf = self._font.render(label, True, colour)
                self._screen.blit(text_surf, (pos[0] - text_surf.get_width() // 2,
                                               pos[1] - size - 20))

    def _draw_hud(self, state: State, info: Dict[str, Any]) -> None:
        """Draw heads-up display with game stats."""
        assert self._screen is not None and self._font is not None

        lines = []
        ai_iq = info.get("ai_iq", "?")
        game_time = info.get("game_time", state.game_time)
        step_count = info.get("step_count", self._step)

        lines.append(f"Episode {self._episode}   |   AI IQ: {ai_iq}/100")
        lines.append(f"Step: {step_count}   |   Time: {game_time:.1f}s")
        lines.append(f"Score: {self._wins}W - {self._losses}L")

        if state.agents:
            a = state.agents[0]
            status = "ALIVE" if a.alive else "DEAD"
            lines.append(f"RL Agent: spd={a.speed:.1f}  {status}")

        # Background panel
        panel_w = 350
        panel_h = len(lines) * 22 + 16
        hud_surface = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
        hud_surface.fill((10, 10, 30, 200))
        self._screen.blit(hud_surface, (8, 8))

        y = 16
        for line in lines:
            text_surf = self._font.render(line, True, WHITE)
            self._screen.blit(text_surf, (16, y))
            y += 22

        # FPS counter in bottom-right
        fps_text = self._font.render(f"FPS: {int(self._clock.get_fps())}", True, LIGHT_GREY)
        self._screen.blit(fps_text, (self._width - fps_text.get_width() - 10,
                                     self._height - 24))

        # Controls help at bottom
        help_text = self._font.render(
            "Q=quit  P=pause  +/-=speed  D=deterministic  SPACE=next",
            True, LIGHT_GREY
        )
        self._screen.blit(help_text, (10, self._height - 24))

    def _draw_result_overlay(self, result: str) -> None:
        """Draw a full-screen overlay showing WIN or LOSS."""
        assert self._screen is not None and self._font_big is not None

        overlay = pygame.Surface((self._width, self._height), pygame.SRCALPHA)

        if result == "WIN":
            overlay.fill((0, 60, 0, 140))
            colour = GREEN
        else:
            overlay.fill((60, 0, 0, 140))
            colour = RED

        self._screen.blit(overlay, (0, 0))

        # Big result text
        text = self._font_big.render(result, True, colour)
        tx = (self._width - text.get_width()) // 2
        ty = (self._height - text.get_height()) // 2 - 30
        self._screen.blit(text, (tx, ty))

        # Sub-text with stats
        if self._font_medium:
            stats = f"Score: {self._wins}W - {self._losses}L"
            sub = self._font_medium.render(stats, True, WHITE)
            self._screen.blit(sub, ((self._width - sub.get_width()) // 2, ty + 80))

        # Instruction
        if self._font:
            hint = "Press SPACE for next episode  |  Q to quit"
            hint_surf = self._font.render(hint, True, LIGHT_GREY)
            self._screen.blit(hint_surf, ((self._width - hint_surf.get_width()) // 2,
                                           ty + 120))
