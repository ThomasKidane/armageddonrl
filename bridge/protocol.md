# RL Bridge Wire Protocol

## Transport

- TCP socket, default port **0** (OS-assigned; server prints actual port to stdout).
- One connection per game instance. Client connects, sends commands, receives responses.
- All integers are **little-endian**. All floats are **IEEE 754 float32 (4 bytes)** little-endian.

## Framing

Every message (both directions) is:

```
[4 bytes: payload_length (uint32 LE)] [payload_length bytes: payload]
```

The first byte of the payload is always the **message type**.

## Message Types

| Type byte | Name        | Direction       | Description                        |
|-----------|-------------|-----------------|------------------------------------|
| `0x01`    | RESET       | client → server | Start a new episode                |
| `0x02`    | STEP        | client → server | Advance simulation by one tick     |
| `0x03`    | STATE       | server → client | Observation + reward + done + info |
| `0x04`    | ERROR       | server → client | Fatal error, connection closes     |

## RESET (0x01)

```
[1 byte : type = 0x01]
[4 bytes: seed (uint32)]
[1 byte : num_players (uint8, 2 for 1v1)]
[1 byte : ai_iq (uint8, 0-100, opponent difficulty; optional, default 100)]
```

Map selection is deferred to server config for now.

Server responds with a **STATE** message containing the initial observation
(rewards = 0, done = false for all agents).

## STEP (0x02)

```
[1 byte : type = 0x02]
[num_players bytes: actions (uint8 each)]
```

Action encoding:
- `0` = noop (go straight)
- `1` = turn left
- `2` = turn right

Server advances the simulation by one game tick, then responds with a
**STATE** message.

## STATE (0x03)

```
[1 byte : type = 0x03]
[1 byte : num_agents (uint8)]
[4 bytes: game_time (float32)]
[1 byte : done (uint8, 1 if episode over)]

For each agent (num_agents times):
  [4 bytes: pos_x (float32)]
  [4 bytes: pos_y (float32)]
  [4 bytes: dir_x (float32)]
  [4 bytes: dir_y (float32)]
  [4 bytes: speed (float32)]
  [1 byte : alive (uint8)]
  [4 bytes: reward (float32)]

  # Rays: distance to nearest wall in K directions (agent-local frame)
  [2 bytes: num_rays (uint16)]
  [num_rays * 4 bytes: ray_distances (float32 each)]

  # Enemies: relative info for other agents, sorted by distance
  [1 byte : num_enemies (uint8)]
  For each enemy:
    [4 bytes: rel_x (float32)]      # position relative to this agent
    [4 bytes: rel_y (float32)]
    [4 bytes: rel_dir_x (float32)]  # direction relative to this agent's frame
    [4 bytes: rel_dir_y (float32)]
    [4 bytes: rel_speed (float32)]
    [1 byte : alive (uint8)]
```

All positions/directions are in the **agent's egocentric frame**:
- Origin = agent's position
- +x = agent's forward direction
- +y = agent's left

This means `pos_x` and `pos_y` in the per-agent block are always (0,0) in
the agent's own frame — they're included for the global frame if needed later.
The ray distances and enemy relative positions are what the policy actually uses.

## ERROR (0x04)

```
[1 byte : type = 0x04]
[N bytes: UTF-8 error message string]
```

Connection is closed after an error.

## Constants (v1)

| Parameter   | Value | Notes                                   |
|-------------|-------|-----------------------------------------|
| NUM_RAYS    | 16    | Evenly spaced over 360° in agent frame  |
| TICK_DT     | ~0.05s| One game tick (governed by game physics) |
| MAX_PLAYERS | 2     | 1v1 only in Phase 1                     |

## Startup Sequence

1. Game binary starts, opens TCP listen socket, prints `RL_PORT=<port>\n` to stdout.
2. Python client reads port, connects.
3. Client sends RESET → gets STATE.
4. Client sends STEP repeatedly → gets STATE each time.
5. When STATE has `done=1`, client sends RESET to start a new episode.

## Design Notes

- No JSON, no msgpack — raw binary for throughput. Python uses `struct.pack`/`struct.unpack`.
- The bridge is synchronous: one command in, one response out, strict lockstep.
- The game binary is single-threaded. The TCP accept + read blocks the game loop
  (this is intentional — lockstep means no simulation happens without a command).

