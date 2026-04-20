"""
bridge/client.py — Python TCP client for the Armagetron RL bridge.

Speaks the binary protocol defined in bridge/protocol.md.
Provides a Gymnasium-style interface: reset() → obs, step(actions) → obs, reward, done, info.
"""

from __future__ import annotations

import socket
import struct
import subprocess
import sys
import time
import os
from dataclasses import dataclass, field
from typing import List, Optional


# ── protocol constants ────────────────────────────────────────────────

MSG_RESET = 0x01
MSG_STEP = 0x02
MSG_STATE = 0x03
MSG_ERROR = 0x04


# ── data structures ──────────────────────────────────────────────────

@dataclass
class EnemyInfo:
    rel_x: float = 0.0
    rel_y: float = 0.0
    rel_dir_x: float = 0.0
    rel_dir_y: float = 0.0
    rel_speed: float = 0.0
    alive: bool = True


@dataclass
class AgentObs:
    pos_x: float = 0.0
    pos_y: float = 0.0
    dir_x: float = 0.0
    dir_y: float = 0.0
    speed: float = 0.0
    alive: bool = True
    reward: float = 0.0
    rays: List[float] = field(default_factory=list)
    ray_types: List[int] = field(default_factory=list)  # 0=none, 1=rim, 2=enemy, 3=teammate, 4=self
    enemies: List[EnemyInfo] = field(default_factory=list)


@dataclass
class State:
    num_agents: int = 0
    game_time: float = 0.0
    done: bool = False
    agents: List[AgentObs] = field(default_factory=list)


# ── low-level protocol I/O ───────────────────────────────────────────

class _Connection:
    """Raw TCP connection with length-prefixed message framing."""

    def __init__(self, sock: socket.socket):
        self._sock = sock

    def send_msg(self, payload: bytes) -> None:
        header = struct.pack("<I", len(payload))
        self._sock.sendall(header + payload)

    def recv_msg(self) -> bytes:
        header = self._recvall(4)
        (length,) = struct.unpack("<I", header)
        if length == 0 or length > 10 * 1024 * 1024:
            raise RuntimeError(f"Bad message length: {length}")
        return self._recvall(length)

    def _recvall(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self._sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("Server disconnected")
            buf.extend(chunk)
        return bytes(buf)

    def close(self) -> None:
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._sock.close()


# ── state parsing ────────────────────────────────────────────────────

def _parse_state(data: bytes) -> State:
    """Parse a STATE message payload (type byte already verified)."""
    off = 1  # skip type byte
    num_agents = data[off]; off += 1
    (game_time,) = struct.unpack_from("<f", data, off); off += 4
    done = bool(data[off]); off += 1

    agents = []
    for _ in range(num_agents):
        a = AgentObs()
        (a.pos_x, a.pos_y, a.dir_x, a.dir_y, a.speed) = struct.unpack_from("<5f", data, off)
        off += 20
        a.alive = bool(data[off]); off += 1
        (a.reward,) = struct.unpack_from("<f", data, off); off += 4

        (num_rays,) = struct.unpack_from("<H", data, off); off += 2
        a.rays = list(struct.unpack_from(f"<{num_rays}f", data, off))
        off += num_rays * 4
        # ray types: 1 byte per ray (0=none, 1=rim, 2=enemy, 3=teammate, 4=self)
        a.ray_types = list(data[off:off + num_rays])
        off += num_rays

        num_enemies = data[off]; off += 1
        for _ in range(num_enemies):
            e = EnemyInfo()
            (e.rel_x, e.rel_y, e.rel_dir_x, e.rel_dir_y, e.rel_speed) = struct.unpack_from("<5f", data, off)
            off += 20
            e.alive = bool(data[off]); off += 1
            a.enemies.append(e)

        agents.append(a)

    return State(num_agents=num_agents, game_time=game_time, done=done, agents=agents)


# ── high-level environment client ────────────────────────────────────

class ArmaEnv:
    """
    Gymnasium-style wrapper around the Armagetron RL bridge.

    Usage::

        env = ArmaEnv.launch()          # start Docker container
        obs = env.reset(seed=42)
        while True:
            obs, rewards, done, info = env.step([0, 1])  # noop, turn left
            if done:
                obs = env.reset()
        env.close()
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 0):
        self._conn: Optional[_Connection] = None
        self._proc: Optional[subprocess.Popen] = None
        self._host = host
        self._port = port
        self.num_players = 2
        self.last_state: Optional[State] = None

    # ── lifecycle ─────────────────────────────────────────────────

    @classmethod
    def launch(
        cls,
        image: str = "arma-rl",
        num_players: int = 2,
        docker_args: Optional[List[str]] = None,
    ) -> "ArmaEnv":
        """Start the game in a Docker container and connect."""
        env = cls()
        env.num_players = num_players

        cmd = [
            "docker", "run", "--rm", "-i",
            "--network=host",
        ]
        if docker_args:
            cmd.extend(docker_args)
        cmd.append(image)

        env._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        # read the RL_PORT=<port> line from stdout
        assert env._proc.stdout is not None
        port_line = ""
        deadline = time.monotonic() + 30.0
        for line in env._proc.stdout:
            line = line.strip()
            if line.startswith("RL_PORT="):
                port_line = line
                break
            if time.monotonic() > deadline:
                raise TimeoutError("Timed out waiting for RL_PORT from container")

        if not port_line:
            raise RuntimeError("Game process exited without printing RL_PORT")

        env._port = int(port_line.split("=")[1])
        env._connect()
        return env

    @classmethod
    def connect(cls, host: str = "127.0.0.1", port: int = 9900) -> "ArmaEnv":
        """Connect to an already-running game binary."""
        env = cls(host=host, port=port)
        env._connect()
        return env

    def _connect(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(10.0)
        sock.connect((self._host, self._port))
        self._conn = _Connection(sock)

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None
        if self._proc:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None

    # ── Gym-like interface ────────────────────────────────────────

    def reset(self, seed: int = 0, ai_iq: int = 100) -> State:
        """Start a new episode. Returns the initial observation.

        Args:
            seed: Random seed for the episode.
            ai_iq: AI opponent difficulty, 0 (easiest) to 100 (hardest).
        """
        assert self._conn is not None, "Not connected"
        ai_iq_clamped = max(0, min(255, ai_iq))
        payload = struct.pack("<BIBB", MSG_RESET, seed, self.num_players,
                              ai_iq_clamped)
        self._conn.send_msg(payload)

        data = self._conn.recv_msg()
        if data[0] == MSG_ERROR:
            raise RuntimeError(f"Server error: {data[1:].decode('utf-8', errors='replace')}")
        if data[0] != MSG_STATE:
            raise RuntimeError(f"Expected STATE, got type=0x{data[0]:02x}")

        state = _parse_state(data)
        self.last_state = state
        return state

    def step(self, actions: List[int]) -> tuple[State, List[float], bool, dict]:
        """
        Send actions and advance one tick.

        Args:
            actions: List of int actions, one per agent.
                     0 = noop, 1 = turn left, 2 = turn right.

        Returns:
            (state, rewards, done, info)
        """
        assert self._conn is not None, "Not connected"
        payload = struct.pack("<B", MSG_STEP) + bytes(actions)
        self._conn.send_msg(payload)

        data = self._conn.recv_msg()
        if data[0] == MSG_ERROR:
            raise RuntimeError(f"Server error: {data[1:].decode('utf-8', errors='replace')}")
        if data[0] != MSG_STATE:
            raise RuntimeError(f"Expected STATE, got type=0x{data[0]:02x}")

        state = _parse_state(data)
        self.last_state = state

        rewards = [a.reward for a in state.agents]
        info = {"game_time": state.game_time}

        return state, rewards, state.done, info

    def __enter__(self) -> "ArmaEnv":
        return self

    def __exit__(self, *args) -> None:
        self.close()


# ── quick smoke test ─────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Armagetron RL bridge smoke test")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0,
                        help="Port to connect to (0 = launch Docker)")
    parser.add_argument("--image", default="arma-rl")
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()

    if args.port > 0:
        env = ArmaEnv.connect(host=args.host, port=args.port)
    else:
        env = ArmaEnv.launch(image=args.image)

    try:
        print("Resetting...")
        obs = env.reset(seed=42)
        print(f"  Initial state: {obs.num_agents} agents, time={obs.game_time:.2f}")
        for a in obs.agents:
            print(f"    pos=({a.pos_x:.1f}, {a.pos_y:.1f}) alive={a.alive} rays={len(a.rays)}")

        for step_i in range(args.steps):
            # random-ish actions: alternate noop and turns
            actions = [(step_i + i) % 3 for i in range(obs.num_agents)]
            obs, rewards, done, info = env.step(actions)

            if step_i % 20 == 0 or done:
                alive = sum(1 for a in obs.agents if a.alive)
                print(f"  step={step_i:4d}  time={obs.game_time:.2f}  alive={alive}  "
                      f"rewards={[f'{r:.2f}' for r in rewards]}  done={done}")

            if done:
                print("  Episode done! Resetting...")
                obs = env.reset(seed=step_i)

        print("Smoke test passed!")
    finally:
        env.close()

