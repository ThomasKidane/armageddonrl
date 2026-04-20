"""Detailed episode analysis to understand why the learner always loses."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bridge.client import ArmaEnv

PORT = int(os.environ.get("RL_PORT", 59826))

env = ArmaEnv.connect(port=PORT)
env.num_players = 2

for ep in range(5):
    state = env.reset(seed=100 + ep, ai_iq=10)
    print(f"\n=== Episode {ep} (agents={state.num_agents}) ===")
    print(f"  Start positions:")
    for i, a in enumerate(state.agents):
        print(f"    Agent {i}: pos=({a.pos_x:.0f},{a.pos_y:.0f}) dir=({a.dir_x:.2f},{a.dir_y:.2f})")

    last_all_alive_step = 0
    first_death = None
    for step in range(2000):
        # Learner goes straight (noop)
        actions = [0] * state.num_agents
        state, rewards, done, info = env.step(actions)
        
        alive_list = [a.alive for a in state.agents]
        if all(alive_list):
            last_all_alive_step = step
        elif first_death is None:
            first_death = (step, alive_list)
            dead_agent = alive_list.index(False)
            print(f"  First death at step {step}: agent {dead_agent} died. alive={alive_list}")
        
        if done:
            alive_list = [a.alive for a in state.agents]
            print(f"  Done at step {step}. alive={alive_list}")
            print(f"  Agent 0 reward: {state.agents[0].reward:+.2f}")
            result = "WIN" if state.agents[0].alive else "LOSS"
            print(f"  Result: {result}")
            break
    else:
        print(f"  No done after 2000 steps")

env.close()


