"""Test curriculum advancement by manually simulating a win scenario."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bridge.client import ArmaEnv

PORT = int(os.environ.get("RL_PORT", 59826))

env = ArmaEnv.connect(port=PORT)
env.num_players = 2

# Run many episodes, making the learner turn aggressively to try to outlive opponents
import random
random.seed(42)
wins = 0
losses = 0

for ep in range(30):
    state = env.reset(seed=ep * 7, ai_iq=10)
    for step in range(2000):
        # Random but biased towards turning (more evasive)
        r = random.random()
        if r < 0.15:
            a0 = 1  # turn left
        elif r < 0.30:
            a0 = 2  # turn right
        else:
            a0 = 0  # noop
        actions = [a0] + [0] * (state.num_agents - 1)
        state, rewards, done, info = env.step(actions)
        if done:
            result = "WIN" if state.agents[0].alive else "LOSS"
            if state.agents[0].alive:
                wins += 1
            else:
                losses += 1
            if ep < 10 or state.agents[0].alive:
                print(f"  Ep {ep:3d}: {result} at step {step:4d}")
            break
    else:
        losses += 1
        print(f"  Ep {ep:3d}: TIMEOUT")

print(f"\nResults: {wins} wins, {losses} losses ({wins/(wins+losses)*100:.1f}% win rate)")
env.close()


