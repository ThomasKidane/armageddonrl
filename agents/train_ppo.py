"""
agents/train_ppo.py — Train a PPO agent to play Armagetron lightcycles.

The agent trains 1v1 against the built-in AI with curriculum learning:
  - Starts at the lowest AI difficulty (IQ 10)
  - After N consecutive wins the difficulty bumps up by a fixed step
  - Continues until the AI is at maximum difficulty (IQ 100)

Usage (connect to already-running server):
    python -m agents.train_ppo --host 127.0.0.1 --port 55814

Usage (auto-launch server):
    python -m agents.train_ppo --exe path/to/armagetronad_main.exe

Tensorboard:
    tensorboard --logdir runs/
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
)
from stable_baselines3.common.monitor import Monitor

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from envs.arma_gym import ArmaGymEnv


# ── callbacks ─────────────────────────────────────────────────────────

class EpisodeLogCallback(BaseCallback):
    """Log episode statistics and curriculum progress to console."""

    def __init__(self, verbose: int = 1):
        super().__init__(verbose)
        self._episode_count = 0
        self._start_time = 0.0

    def _on_training_start(self) -> None:
        self._start_time = time.time()

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode" in info:
                self._episode_count += 1
                ep_info = info["episode"]
                elapsed = time.time() - self._start_time
                iq = info.get("ai_iq", "?")
                if self.verbose >= 1:
                    print(
                        f"  Episode {self._episode_count:4d} | "
                        f"return={ep_info['r']:+7.2f} | "
                        f"length={ep_info['l']:5d} | "
                        f"AI_IQ={iq:>3} | "
                        f"elapsed={elapsed:.0f}s"
                    )
        return True


class CurriculumLogCallback(BaseCallback):
    """Periodically log curriculum stats to TensorBoard."""

    def __init__(self, env: ArmaGymEnv, log_freq: int = 1024, verbose: int = 0):
        super().__init__(verbose)
        self._env = env
        self._log_freq = log_freq

    def _on_step(self) -> bool:
        if self.num_timesteps % self._log_freq == 0:
            stats = self._env.curriculum_stats
            self.logger.record("curriculum/ai_iq", stats["current_iq"])
            self.logger.record("curriculum/total_wins", stats["total_wins"])
            self.logger.record("curriculum/total_losses", stats["total_losses"])
            self.logger.record("curriculum/promotions", stats["promotions"])
            self.logger.record("curriculum/consecutive_wins",
                               stats["consecutive_wins"])
        return True


# ── main ─────────────────────────────────────────────────────────────

def make_env(args) -> ArmaGymEnv:
    env = ArmaGymEnv(
        host=args.host,
        port=args.port,
        exe_path=args.exe if args.exe else None,
        num_players=2,  # always 1v1
        max_episode_steps=args.max_episode_steps,
        opponent_actions="noop",  # built-in AI drives the opponent
        start_iq=args.start_iq,
        max_iq=args.max_iq,
        iq_step=args.iq_step,
        wins_to_promote=args.wins_to_promote,
    )
    return env


def main():
    parser = argparse.ArgumentParser(
        description="Train PPO agent for Armagetron lightcycles (1v1 with curriculum)"
    )

    # Server connection
    parser.add_argument("--host", default="127.0.0.1", help="Game server host")
    parser.add_argument("--port", type=int, default=0,
                        help="Game server port (0 = auto-launch via --exe)")
    parser.add_argument("--exe", type=str, default=None,
                        help="Path to armagetronad_main.exe (auto-launches server)")
    parser.add_argument("--load-model", type=str, default=None,
                        help="Path to a pretrained model to continue training from")

    # Environment
    parser.add_argument("--max-episode-steps", type=int, default=2000,
                        help="Max steps per episode (2000 = ~100s at 20 Hz)")

    # Curriculum
    parser.add_argument("--start-iq", type=int, default=10,
                        help="Starting AI difficulty (0 = easiest)")
    parser.add_argument("--max-iq", type=int, default=100,
                        help="Maximum AI difficulty")
    parser.add_argument("--iq-step", type=int, default=5,
                        help="IQ increase per promotion")
    parser.add_argument("--wins-to-promote", type=int, default=3,
                        help="Consecutive wins needed before IQ bump")

    # Training hyperparameters
    parser.add_argument("--total-timesteps", type=int, default=500_000,
                        help="Total training timesteps")
    parser.add_argument("--lr", type=float, default=3e-4,
                        help="Learning rate")
    parser.add_argument("--n-steps", type=int, default=4096,
                        help="Steps per rollout (PPO n_steps, >= max-episode-steps for full eps)")
    parser.add_argument("--batch-size", type=int, default=256,
                        help="Minibatch size for PPO updates")
    parser.add_argument("--n-epochs", type=int, default=10,
                        help="Number of PPO epochs per update")
    parser.add_argument("--gamma", type=float, default=0.99,
                        help="Discount factor")
    parser.add_argument("--gae-lambda", type=float, default=0.95,
                        help="GAE lambda")
    parser.add_argument("--clip-range", type=float, default=0.2,
                        help="PPO clip range")
    parser.add_argument("--ent-coef", type=float, default=0.02,
                        help="Entropy coefficient (higher = more exploration)")
    parser.add_argument("--vf-coef", type=float, default=0.5,
                        help="Value function coefficient")
    parser.add_argument("--max-grad-norm", type=float, default=0.5,
                        help="Max gradient norm")

    # Network architecture
    parser.add_argument("--net-arch", type=int, nargs="+", default=[256, 256],
                        help="Hidden layer sizes for policy/value networks")

    # Output
    parser.add_argument("--run-name", type=str, default=None,
                        help="Name for this run (default: auto-generated)")
    parser.add_argument("--checkpoint-freq", type=int, default=50_000,
                        help="Save checkpoint every N timesteps")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    # Run name
    if args.run_name is None:
        args.run_name = (
            f"ppo_curriculum_iq{args.start_iq}-{args.max_iq}"
            f"_{time.strftime('%Y%m%d_%H%M%S')}"
        )

    run_dir = Path("runs") / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)

    print(f"===============================================")
    print(f"  Retrocycles -- PPO Training (Curriculum)")
    print(f"  Run: {args.run_name}")
    print(f"  Total timesteps: {args.total_timesteps:,}")
    print(f"  1v1 vs built-in AI")
    print(f"  Curriculum: IQ {args.start_iq} -> {args.max_iq} "
          f"(step={args.iq_step}, wins_to_promote={args.wins_to_promote})")
    print(f"  Net arch: {args.net_arch}")
    print(f"  LR: {args.lr}  Gamma: {args.gamma}")
    print(f"===============================================")

    # Create environment
    print("\nCreating environment...")
    raw_env = make_env(args)
    env = Monitor(raw_env)

    # Create PPO model
    print("Creating PPO model...")
    if args.load_model:
        print(f"  Loading pretrained model from {args.load_model}...")
        model = PPO.load(
            args.load_model,
            env=env,
            device="cpu",
            tensorboard_log=str(run_dir / "tb"),
        )
        # Override hyperparameters that might have changed
        model.learning_rate = args.lr
        model.n_steps = args.n_steps
        model.batch_size = args.batch_size
        model.n_epochs = args.n_epochs
        model.ent_coef = args.ent_coef
    else:
        model = PPO(
            policy="MlpPolicy",
            env=env,
            learning_rate=args.lr,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_range=args.clip_range,
            ent_coef=args.ent_coef,
            vf_coef=args.vf_coef,
            max_grad_norm=args.max_grad_norm,
            policy_kwargs={"net_arch": args.net_arch},
            tensorboard_log=str(run_dir / "tb"),
            seed=args.seed,
            verbose=1,
            device="cpu",
        )

    print(f"Policy network: {model.policy}")
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")

    # Callbacks
    callbacks = [
        EpisodeLogCallback(verbose=1),
        CurriculumLogCallback(raw_env, log_freq=1024),
        CheckpointCallback(
            save_freq=args.checkpoint_freq,
            save_path=str(checkpoint_dir),
            name_prefix="ppo_arma",
        ),
    ]

    # Train!
    print(f"\nStarting training for {args.total_timesteps:,} timesteps...\n")
    print(f"  Starting at AI_IQ={args.start_iq} (easiest)")
    print(f"  Will ramp to AI_IQ={args.max_iq} (hardest)")
    print(f"  Promotion every {args.wins_to_promote} consecutive wins\n")

    try:
        model.learn(
            total_timesteps=args.total_timesteps,
            callback=callbacks,
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")
    finally:
        # Print final curriculum stats
        stats = raw_env.curriculum_stats
        print(f"\n--- Curriculum Summary ---")
        print(f"  Final AI IQ: {stats['current_iq']}")
        print(f"  Total wins:  {stats['total_wins']}")
        print(f"  Total losses: {stats['total_losses']}")
        print(f"  Promotions:  {stats['promotions']}")
        if stats['total_wins'] + stats['total_losses'] > 0:
            wr = stats['total_wins'] / (stats['total_wins'] + stats['total_losses'])
            print(f"  Overall win rate: {wr:.1%}")
        print(f"--------------------------")

        # Save final model
        final_path = run_dir / "final_model"
        model.save(str(final_path))
        print(f"\nModel saved to {final_path}")
        env.close()

    print("Done!")


if __name__ == "__main__":
    main()
