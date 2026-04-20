"""Quick test: verify 1v1 player count and curriculum IQ protocol."""
import sys
sys.path.insert(0, ".")
from bridge.client import ArmaEnv

port = int(sys.argv[1]) if len(sys.argv) > 1 else 63449

env = ArmaEnv.connect(host="127.0.0.1", port=port)
env.num_players = 2

# Test low IQ
state = env.reset(seed=42, ai_iq=10)
print(f"agents={state.num_agents} (expected 2)")
for a in state.agents:
    print(f"  pos=({a.pos_x:.1f}, {a.pos_y:.1f}) alive={a.alive}")

for i in range(300):
    state, rewards, done, info = env.step([0, 0])
    if i % 50 == 0 or done:
        alive = sum(1 for a in state.agents if a.alive)
        rw = [a.reward for a in state.agents]
        print(f"  step={i:4d} time={state.game_time:.2f} alive={alive}/{state.num_agents} done={done}")
    if done:
        break

# Test high IQ
state = env.reset(seed=99, ai_iq=100)
print(f"\nReset with IQ=100: agents={state.num_agents}")

for i in range(300):
    state, rewards, done, info = env.step([0, 0])
    if i % 50 == 0 or done:
        alive = sum(1 for a in state.agents if a.alive)
        print(f"  step={i:4d} time={state.game_time:.2f} alive={alive}/{state.num_agents} done={done}")
    if done:
        break

env.close()
print("\nTest complete.")


