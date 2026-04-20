"""Test that the RL server survives client disconnect and accepts new connections."""
import sys
import os
import time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bridge.client import ArmaEnv

PORT = int(os.environ.get("RL_PORT", 59826))

# First connection
print("=== Connection 1 ===")
env = ArmaEnv.connect(port=PORT)
env.num_players = 2
state = env.reset(seed=42, ai_iq=10)
print(f"  agents={state.num_agents}")
for i in range(200):
    state, rewards, done, info = env.step([0] * state.num_agents)
    if done:
        print(f"  done at step {i}")
        break
env.close()
print("  Disconnected.")
time.sleep(3)

# Second connection
print("=== Connection 2 ===")
try:
    env2 = ArmaEnv.connect(port=PORT)
    env2.num_players = 2
    state = env2.reset(seed=43, ai_iq=50)
    print(f"  agents={state.num_agents}")
    for i in range(200):
        state, rewards, done, info = env2.step([0] * state.num_agents)
        if done:
            print(f"  done at step {i}")
            break
    env2.close()
    print("  SUCCESS: Server survived reconnection!")
except Exception as e:
    print(f"  FAILED: {e}")


