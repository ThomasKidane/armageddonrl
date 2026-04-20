"""
envs/arma_gym.py — Gymnasium-compatible wrapper for the Armagetron RL bridge.

Provides a single-agent perspective: agent 0 is the "learner", the other
player can be the built-in C++ AI or a self-play opponent (a frozen policy).

Observation space (Box, 22-dim):
    - 16 ray distances (agent-local frame, normalised 0..1)
    - 5 floats per enemy: rel_x, rel_y, rel_dir_x, rel_dir_y, rel_speed
    - 1 float: own speed (normalised)

Action space (Discrete(3)):
    0 = noop (go straight)
    1 = turn left
    2 = turn right
"""

from __future__ import annotations

import subprocess
import sys
import time
import os
import signal
from collections import deque
from typing import Any, Callable, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from bridge.client import ArmaEnv, State


# ── constants ────────────────────────────────────────────────────────

NUM_RAYS = 16
MAX_RAY_DIST = 500.0        # clamp/normalise ray distances to this
MAX_SPEED = 50.0             # normalise speed
MAX_REL_COORD = 500.0        # normalise relative enemy coordinates
MAX_EPISODE_STEPS = 2000     # 2000 * 0.05s = 100 seconds (~1:40)

# Turn-spam detection: window of recent actions to check
TURN_HISTORY_LEN = 6         # look at last 6 actions
TURN_SPAM_THRESHOLD = 4      # if >= 4 of last 6 are turns, penalise


class ArmaGymEnv(gym.Env):
    """
    Single-agent Gymnasium wrapper around the Armagetron RL bridge.

    Agent 0 is the learner.  The opponent's cycle can be driven by:
      - C++ AI  (opponent_actions="noop", default)
      - A frozen RL policy (set via ``set_opponent_policy(fn)``)

    Curriculum:
        The AI difficulty (IQ) starts at ``start_iq`` and is bumped up by
        ``iq_step`` every ``wins_to_promote`` consecutive wins, all the way
        up to ``max_iq``.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        exe_path: Optional[str] = None,
        num_players: int = 2,
        max_episode_steps: int = MAX_EPISODE_STEPS,
        opponent_actions: str = "noop",  # "noop" | "random" | "self"
        # ── curriculum settings ──
        start_iq: int = 10,
        max_iq: int = 100,
        iq_step: int = 5,
        wins_to_promote: int = 3,
    ):
        super().__init__()

        self._host = host
        self._port = port
        self._exe_path = exe_path
        self._num_players = num_players
        self._max_steps = max_episode_steps
        self._opponent_mode = opponent_actions

        # The number of enemies the learner can see
        self._num_enemies = max(1, num_players - 1)

        # Observation: rays + per-enemy relative info + own speed
        obs_dim = NUM_RAYS + self._num_enemies * 5 + 1
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(3)

        self._env: Optional[ArmaEnv] = None
        self._server_proc: Optional[subprocess.Popen] = None
        self._last_state: Optional[State] = None
        self._step_count = 0
        self._seed = 0

        # ── self-play opponent ──
        self._opponent_policy: Optional[Callable[[np.ndarray], int]] = None

        # ── action history for turn-spam detection ──
        self._action_history: deque = deque(maxlen=TURN_HISTORY_LEN)
        # Track previous enemy alive states to detect enemy death mid-episode
        self._prev_enemy_alive: List[bool] = []

        # ── curriculum state ──
        self._start_iq = max(0, min(start_iq, 100))
        self._max_iq = max(0, min(max_iq, 100))
        self._iq_step = max(1, iq_step) if iq_step > 0 else 1
        self._wins_to_promote = max(1, wins_to_promote)

        self._current_iq: int = self._start_iq
        self._consecutive_wins: int = 0
        self._total_wins: int = 0
        self._total_losses: int = 0
        self._promotions: int = 0

    # ── public curriculum getters ─────────────────────────────────

    @property
    def current_iq(self) -> int:
        return self._current_iq

    @property
    def curriculum_stats(self) -> Dict[str, Any]:
        return {
            "current_iq": self._current_iq,
            "consecutive_wins": self._consecutive_wins,
            "total_wins": self._total_wins,
            "total_losses": self._total_losses,
            "promotions": self._promotions,
            "max_iq": self._max_iq,
        }

    # ── self-play support ─────────────────────────────────────────

    def set_opponent_policy(self, policy_fn: Optional[Callable[[np.ndarray], int]]) -> None:
        """
        Set a callable that controls the opponent (agent 1).

        Args:
            policy_fn:  A function that takes a numpy observation array
                        and returns an int action (0=noop, 1=left, 2=right).
                        Pass None to revert to C++ AI.
        """
        self._opponent_policy = policy_fn
        if policy_fn is not None:
            self._opponent_mode = "self"
        else:
            self._opponent_mode = "noop"

    # ── lifecycle ─────────────────────────────────────────────────

    def _ensure_connected(self) -> None:
        if self._env is not None:
            return

        if self._exe_path and self._port == 0:
            self._start_server()

        self._env = ArmaEnv.connect(host=self._host, port=self._port)
        self._env.num_players = self._num_players

    def _start_server(self) -> None:
        if self._server_proc is not None:
            return

        exe = self._exe_path
        assert exe is not None

        exe_dir = os.path.dirname(os.path.abspath(exe))

        cmd = [exe, "--datadir", exe_dir, "--configdir",
               os.path.join(exe_dir, "config"), "--vardir", "/tmp/arma-rl"]

        self._server_proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

        assert self._server_proc.stdout is not None
        deadline = time.monotonic() + 30.0
        for line in self._server_proc.stdout:
            line = line.strip()
            if line.startswith("RL_PORT="):
                self._port = int(line.split("=")[1])
                break
            if time.monotonic() > deadline:
                self._server_proc.kill()
                raise TimeoutError("Server did not print RL_PORT within 30s")

        if self._port == 0:
            raise RuntimeError("Server exited without printing RL_PORT")

        time.sleep(0.2)

    def close(self) -> None:
        if self._env is not None:
            try:
                self._env.close()
            except Exception:
                pass
            self._env = None

        if self._server_proc is not None:
            self._server_proc.terminate()
            try:
                self._server_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._server_proc.kill()
            self._server_proc = None

    # ── curriculum logic ──────────────────────────────────────────

    def _record_outcome(self, won: bool) -> None:
        """Update curriculum based on episode outcome."""
        if won:
            self._total_wins += 1
            self._consecutive_wins += 1
            if (self._consecutive_wins >= self._wins_to_promote
                    and self._current_iq < self._max_iq):
                old_iq = self._current_iq
                self._current_iq = min(
                    self._current_iq + self._iq_step, self._max_iq
                )
                self._promotions += 1
                self._consecutive_wins = 0
                print(
                    f"  [CURRICULUM] Promoted! IQ {old_iq} -> {self._current_iq} "
                    f"(wins={self._total_wins}, losses={self._total_losses}, "
                    f"promotions={self._promotions})"
                )
        else:
            self._total_losses += 1
            self._consecutive_wins = 0

    # ── observation construction ──────────────────────────────────

    def _build_obs(self, state: State, agent_idx: int = 0) -> np.ndarray:
        """
        Build a flat numpy observation from the raw State.

        Args:
            state:  Full game state.
            agent_idx:  Which agent's perspective to build (0 = learner, 1 = opponent).

        Layout:  [16 rays | enemy_0 * 5 | ... | own_speed]
                 All values are normalised to roughly [-1, 1].
        """
        if agent_idx >= len(state.agents):
            obs_dim = NUM_RAYS + self._num_enemies * 5 + 1
            return np.zeros(obs_dim, dtype=np.float32)

        agent = state.agents[agent_idx]

        # Rays — normalised to [0, 1], clamped
        rays = np.array(agent.rays[:NUM_RAYS], dtype=np.float32)
        if len(rays) < NUM_RAYS:
            rays = np.pad(rays, (0, NUM_RAYS - len(rays)))
        rays = np.clip(rays / MAX_RAY_DIST, 0.0, 1.0)

        # Enemies
        enemy_feats = []
        for e in agent.enemies[: self._num_enemies]:
            enemy_feats.extend([
                np.clip(e.rel_x / MAX_REL_COORD, -1, 1),
                np.clip(e.rel_y / MAX_REL_COORD, -1, 1),
                e.rel_dir_x,
                e.rel_dir_y,
                np.clip(e.rel_speed / MAX_SPEED, -1, 1),
            ])
        while len(enemy_feats) < self._num_enemies * 5:
            enemy_feats.append(0.0)

        own_speed = np.clip(agent.speed / MAX_SPEED, 0.0, 1.0)

        obs = np.concatenate([
            rays,
            np.array(enemy_feats, dtype=np.float32),
            np.array([own_speed], dtype=np.float32),
        ])
        return obs.astype(np.float32)

    # ── reward ────────────────────────────────────────────────────

    def _compute_reward(
        self, state: State, action: int,
        terminated: bool, truncated: bool,
    ) -> float:
        """
        Reward for agent 0.

        Terminal rewards:
          - Win  (terminated + alive):  +50.0
          - Enemy crashed into our trail (kill bonus): extra +2000.0
          - Loss (terminated + dead):   -500.0  (wall/rim crash)
          - Own-tail crash (detected via ray_types): -10000.0
          - Truncated + alive:           -1.0  +  survival_bonus

        Per-step shaping:
          - +0.005 * min_ray_normalised      (wall avoidance nudge)
          - -0.05  flat penalty for ANY turn  (strongly prefer straight)
          - -750   per flip if flip-flopping  (penalise rapid L-R-L-R)
          - -0.03  per consecutive same turn  (penalise circling)
        """
        agent = state.agents[0]

        # ── terminal ──
        if terminated or truncated:
            survival_bonus = 10.0 * (self._step_count / self._max_steps)

            if agent.alive:
                if terminated:
                    # We won — the opponent died
                    reward = 50.0 + survival_bonus

                    # Bonus if the enemy crashed (is dead) — they hit our wall
                    for e in agent.enemies[:self._num_enemies]:
                        if not e.alive:
                            reward += 2000.0  # massive kill bonus
                            break

                    return reward
                else:
                    return -1.0 + survival_bonus   # Truncated — draw
            else:
                # We died
                reward = -500.0 + survival_bonus

                # Detect own-tail crash using ray_types from C++ sensor
                # ray_type == 4 means gSENSOR_SELF (own wall)
                if agent.ray_types:
                    # Check front-facing rays (indices 0, 1, 15 = forward cone)
                    # and also nearby rays for any that hit our own wall
                    front_indices = [0, 1, 15, 2, 14]  # forward-ish rays
                    for ri in front_indices:
                        if ri < len(agent.ray_types) and agent.ray_types[ri] == 4:
                            if ri < len(agent.rays) and agent.rays[ri] / MAX_RAY_DIST < 0.1:
                                reward = -10000.0 + survival_bonus  # own-tail crash
                                break

                return reward

        if not agent.alive:
            return 0.0

        # ── per-step shaping ──
        reward = 0.0

        # Wall avoidance nudge
        if agent.rays:
            min_ray = min(agent.rays[:NUM_RAYS]) / MAX_RAY_DIST
            reward += 0.005 * min(min_ray, 1.0)

        # Own-tail proximity warning: penalise being near own wall mid-episode
        # ray_type == 4 means gSENSOR_SELF (own wall)
        if agent.ray_types:
            for ri in range(min(NUM_RAYS, len(agent.ray_types))):
                if agent.ray_types[ri] == 4 and ri < len(agent.rays):
                    dist_norm = agent.rays[ri] / MAX_RAY_DIST
                    if dist_norm < 0.15:  # very close to own tail
                        reward -= 1.0  # per-step warning

        # Heavy flat penalty for every turn action (strongly prefer straight)
        if action != 0:
            reward -= 0.05

        # Turn-spam penalty: penalise both flip-flopping (L-R-L-R) and
        # circling (L-L-L-L).  Any excessive turning is bad.
        if len(self._action_history) >= TURN_SPAM_THRESHOLD:
            recent = list(self._action_history)
            num_turns = sum(1 for a in recent if a != 0)
            if num_turns >= TURN_SPAM_THRESHOLD:
                # Count direction flips (L->R or R->L)
                flips = 0
                # Count consecutive same-direction turns (circling)
                same_dir_streak = 0
                for i in range(1, len(recent)):
                    if recent[i] != 0 and recent[i-1] != 0:
                        if recent[i] != recent[i-1]:
                            flips += 1
                        else:
                            same_dir_streak += 1

                # Massive penalty for flip-flopping
                if flips >= 2:
                    reward -= 250.0 * flips

                # Penalty for circling (same direction over and over)
                if same_dir_streak >= 2:
                    reward -=30 * same_dir_streak

        # Bonus if an enemy just died this step (they crashed into our wall)
        for i, e in enumerate(agent.enemies[:self._num_enemies]):
            if i < len(self._prev_enemy_alive):
                was_alive = self._prev_enemy_alive[i]
                if was_alive and not e.alive:
                    reward += 2000.0  # mid-episode kill bonus — enemy crashed into us

        return reward

    # ── Gymnasium API ─────────────────────────────────────────────

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment. Returns (obs, info)."""
        if seed is not None:
            self._seed = seed
        else:
            self._seed += 1

        self._ensure_connected()
        assert self._env is not None

        state = self._env.reset(seed=self._seed, ai_iq=self._current_iq)
        self._last_state = state
        self._step_count = 0
        self._action_history.clear()

        # Initialise enemy alive tracking
        if state.agents and state.agents[0].enemies:
            self._prev_enemy_alive = [
                e.alive for e in state.agents[0].enemies[:self._num_enemies]
            ]
        else:
            self._prev_enemy_alive = []

        obs = self._build_obs(state, agent_idx=0)
        info = {
            "game_time": state.game_time,
            "num_agents": state.num_agents,
            "ai_iq": self._current_iq,
        }
        return obs, info

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Advance one tick.

        Returns: (obs, reward, terminated, truncated, info)
        """
        assert self._env is not None, "Call reset() first"

        # Record action for turn-spam detection
        self._action_history.append(int(action))

        # Build full action list: learner action + opponent actions
        actions = [int(action)]
        for opp_idx in range(1, self._num_players):
            if self._opponent_mode == "self" and self._opponent_policy is not None:
                assert self._last_state is not None
                opp_obs = self._build_obs(self._last_state, agent_idx=opp_idx)
                opp_action = self._opponent_policy(opp_obs)
                actions.append(int(opp_action))
            elif self._opponent_mode == "random":
                actions.append(int(self.action_space.sample()))
            else:
                actions.append(0)  # noop — let C++ AI drive

        state, rewards, done, info = self._env.step(actions)
        self._last_state = state
        self._step_count += 1

        obs = self._build_obs(state, agent_idx=0)

        terminated = done
        truncated = (self._step_count >= self._max_steps) and not done
        if truncated:
            terminated = False

        reward = self._compute_reward(state, int(action), terminated, truncated)

        # Update enemy alive tracking for next step
        if state.agents and state.agents[0].enemies:
            self._prev_enemy_alive = [
                e.alive for e in state.agents[0].enemies[:self._num_enemies]
            ]
        else:
            self._prev_enemy_alive = []

        # Record outcome for curriculum when episode ends
        if terminated or truncated:
            agent_alive = state.agents[0].alive if state.agents else False
            if terminated and agent_alive:
                self._record_outcome(won=True)
            elif terminated and not agent_alive:
                self._record_outcome(won=False)

        info["game_time"] = state.game_time
        info["alive"] = state.agents[0].alive
        info["step_count"] = self._step_count
        info["ai_iq"] = self._current_iq

        return obs, reward, terminated, truncated, info

    def __del__(self):
        self.close()
