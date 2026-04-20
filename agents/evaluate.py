"""
agents/evaluate.py — Evaluate a trained PPO model against the Armagetron AI.

Usage:
    python -m agents.evaluate --model runs/<run>/final_model.zip --port 55814

Reports: win rate, average episode length, average return over N episodes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from envs.arma_gym import ArmaGymEnv


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained Armagetron agent")
    parser.add_argument("--model", type=str, required=True,
                        help="Path to trained model .zip file")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--exe", type=str, default=None)
    parser.add_argument("--num-players", type=int, default=2)
    parser.add_argument("--episodes", type=int, default=50,
                        help="Number of evaluation episodes")
    parser.add_argument("--deterministic", action="store_true",
                        help="Use deterministic actions (no sampling)")
    args = parser.parse_args()

    print(f"Loading model from {args.model}...")
    model = PPO.load(args.model)

    env = ArmaGymEnv(
        host=args.host,
        port=args.port,
        exe_path=args.exe if args.exe else None,
        num_players=args.num_players,
    )

    wins = 0
    losses = 0
    draws = 0
    total_return = 0.0
    total_length = 0
    episode_returns = []
    episode_lengths = []

    print(f"\nRunning {args.episodes} evaluation episodes...")
    print(f"  Deterministic: {args.deterministic}")
    print()

    try:
        for ep in range(args.episodes):
            obs, info = env.reset(seed=ep * 17)
            ep_return = 0.0
            ep_length = 0
            done = False

            while not done:
                action, _ = model.predict(obs, deterministic=args.deterministic)
                obs, reward, terminated, truncated, info = env.step(int(action))
                ep_return += reward
                ep_length += 1
                done = terminated or truncated

            # Determine outcome
            if info.get("alive", False):
                wins += 1
                outcome = "WIN"
            elif ep_return > 0:
                wins += 1
                outcome = "WIN"
            elif ep_return < -0.5:
                losses += 1
                outcome = "LOSS"
            else:
                draws += 1
                outcome = "DRAW"

            total_return += ep_return
            total_length += ep_length
            episode_returns.append(ep_return)
            episode_lengths.append(ep_length)

            print(f"  Episode {ep+1:3d}/{args.episodes}: "
                  f"{outcome:4s}  return={ep_return:+7.2f}  "
                  f"length={ep_length:5d}  "
                  f"game_time={info.get('game_time', 0):.1f}s")

    finally:
        env.close()

    # Summary
    n = len(episode_returns)
    print(f"\n{'=' * 50}")
    print(f"  Evaluation Summary ({n} episodes)")
    print(f"{'=' * 50}")
    print(f"  Win rate:      {wins}/{n} ({100*wins/n:.1f}%)")
    print(f"  Loss rate:     {losses}/{n} ({100*losses/n:.1f}%)")
    print(f"  Draw rate:     {draws}/{n} ({100*draws/n:.1f}%)")
    print(f"  Avg return:    {np.mean(episode_returns):+.2f} +/- {np.std(episode_returns):.2f}")
    print(f"  Avg length:    {np.mean(episode_lengths):.0f} steps")
    print(f"{'=' * 50}")


if __name__ == "__main__":
    main()

