"""
agents/train_selfplay.py — Train a PPO agent via self-play in Armagetron.

The agent plays 1v1 against a frozen snapshot of itself.  The opponent
snapshot is updated every ``--snapshot-freq`` episodes so the agent always
faces a recent (but slightly stale) version of itself.

Usage (connect to already-running server):
    python -m agents.train_selfplay --port 55814

Usage (auto-launch server):
    python -m agents.train_selfplay --exe path/to/armagetronad_main.exe

Usage (continue from pretrained):
    python -m agents.train_selfplay --port 55814 --load-model runs/.../final_model.zip
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from envs.arma_gym import ArmaGymEnv


# ── self-play opponent wrapper ────────────────────────────────────────

class SelfPlayOpponent:
    """
    Wraps a frozen PPO policy so it can be used as the opponent callable.

    The policy is a snapshot (deep-copied parameters) of the learner,
    refreshed periodically during training.
    """

    def __init__(self, model: PPO):
        self._policy = copy.deepcopy(model.policy)
        self._policy.set_training_mode(False)

    def update(self, model: PPO) -> None:
        """Copy current learner weights into the frozen opponent."""
        self._policy.load_state_dict(model.policy.state_dict())
        self._policy.set_training_mode(False)

    def __call__(self, obs: np.ndarray) -> int:
        """Predict a single action (deterministic) from an observation."""
        import torch
        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            action, _, _ = self._policy(obs_t, deterministic=False)
        return int(action.item())


# ── callbacks ─────────────────────────────────────────────────────────

class EpisodeLogCallback(BaseCallback):
    """Log episode statistics to console."""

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
                ep = info["episode"]
                elapsed = time.time() - self._start_time
                if self.verbose >= 1:
                    print(
                        f"  Episode {self._episode_count:4d} | "
                        f"return={ep['r']:+7.2f} | "
                        f"length={ep['l']:5d} | "
                        f"elapsed={elapsed:.0f}s",
                        flush=True,
                    )
        return True


class SelfPlaySnapshotCallback(BaseCallback):
    """
    Update the frozen opponent policy every N episodes.

    Also logs self-play stats to TensorBoard.
    """

    def __init__(
        self,
        env: ArmaGymEnv,
        opponent: SelfPlayOpponent,
        snapshot_freq: int = 20,
        save_dir: str = "runs/selfplay/snapshots",
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self._env = env
        self._opponent = opponent
        self._snapshot_freq = snapshot_freq
        self._save_dir = Path(save_dir)
        self._save_dir.mkdir(parents=True, exist_ok=True)
        self._episode_count = 0
        self._snapshot_count = 0

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode" in info:
                self._episode_count += 1

                # Log stats
                if self.num_timesteps % 1024 == 0:
                    stats = self._env.curriculum_stats
                    self.logger.record("selfplay/total_wins", stats["total_wins"])
                    self.logger.record("selfplay/total_losses", stats["total_losses"])
                    if stats["total_wins"] + stats["total_losses"] > 0:
                        wr = stats["total_wins"] / (stats["total_wins"] + stats["total_losses"])
                        self.logger.record("selfplay/win_rate", wr)
                    self.logger.record("selfplay/snapshot_count", self._snapshot_count)

                # Snapshot opponent
                if self._episode_count % self._snapshot_freq == 0:
                    self._snapshot_count += 1
                    self._opponent.update(self.model)

                    # Save snapshot
                    snap_path = self._save_dir / f"snapshot_{self._snapshot_count:04d}"
                    self.model.save(str(snap_path))

                    if self.verbose >= 1:
                        stats = self._env.curriculum_stats
                        w = stats["total_wins"]
                        l = stats["total_losses"]
                        wr = w / max(1, w + l)
                        print(
                            f"  [SELF-PLAY] Snapshot #{self._snapshot_count} "
                            f"(ep {self._episode_count}) | "
                            f"win_rate={wr:.1%} (W={w} L={l})",
                            flush=True,
                        )
        return True


# ── main ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Train PPO agent via self-play for Armagetron lightcycles"
    )

    # Server connection
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--exe", type=str, default=None)
    parser.add_argument("--load-model", type=str, default=None,
                        help="Path to a pretrained model to seed self-play from")

    # Environment
    parser.add_argument("--max-episode-steps", type=int, default=2000)

    # Self-play settings
    parser.add_argument("--snapshot-freq", type=int, default=20,
                        help="Update opponent snapshot every N episodes")

    # Training hyperparameters
    parser.add_argument("--total-timesteps", type=int, default=1_000_000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--n-steps", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--ent-coef", type=float, default=0.02)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)

    # Network architecture
    parser.add_argument("--net-arch", type=int, nargs="+", default=[256, 256])

    # Output
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--checkpoint-freq", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    # Run name
    if args.run_name is None:
        args.run_name = f"selfplay_{time.strftime('%Y%m%d_%H%M%S')}"

    run_dir = Path("runs") / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    snapshot_dir = run_dir / "snapshots"
    snapshot_dir.mkdir(exist_ok=True)

    print(f"===============================================", flush=True)
    print(f"  Retrocycles -- Self-Play PPO Training", flush=True)
    print(f"  Run: {args.run_name}", flush=True)
    print(f"  Total timesteps: {args.total_timesteps:,}", flush=True)
    print(f"  1v1 self-play (agent vs frozen snapshot)", flush=True)
    print(f"  Snapshot update every {args.snapshot_freq} episodes", flush=True)
    print(f"  Net arch: {args.net_arch}", flush=True)
    print(f"  LR: {args.lr}  Gamma: {args.gamma}", flush=True)
    print(f"===============================================", flush=True)

    # ── Create environment (self-play mode) ──
    print("\nCreating environment (self-play mode)...", flush=True)
    raw_env = ArmaGymEnv(
        host=args.host,
        port=args.port,
        exe_path=args.exe if args.exe else None,
        num_players=2,
        max_episode_steps=args.max_episode_steps,
        opponent_actions="self",
        # Curriculum is disabled for self-play — no AI IQ
        start_iq=0,
        max_iq=0,
        iq_step=0,
        wins_to_promote=9999,
    )
    env = Monitor(raw_env)

    # ── Create or load model ──
    print("Creating PPO model...", flush=True)
    if args.load_model:
        print(f"  Loading pretrained model from {args.load_model}...", flush=True)
        model = PPO.load(
            args.load_model,
            env=env,
            device="cpu",
            tensorboard_log=str(run_dir / "tb"),
        )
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

    # ── Create self-play opponent ──
    opponent = SelfPlayOpponent(model)
    raw_env.set_opponent_policy(opponent)

    print(f"  Opponent initialized from {'pretrained model' if args.load_model else 'random weights'}", flush=True)
    print(f"  Policy network: {model.policy}", flush=True)
    print(f"  Observation space: {env.observation_space}", flush=True)
    print(f"  Action space: {env.action_space}", flush=True)

    # ── Callbacks ──
    callbacks = [
        EpisodeLogCallback(verbose=1),
        SelfPlaySnapshotCallback(
            env=raw_env,
            opponent=opponent,
            snapshot_freq=args.snapshot_freq,
            save_dir=str(snapshot_dir),
            verbose=1,
        ),
        CheckpointCallback(
            save_freq=args.checkpoint_freq,
            save_path=str(checkpoint_dir),
            name_prefix="ppo_selfplay",
        ),
    ]

    # ── Train! ──
    print(f"\nStarting self-play training for {args.total_timesteps:,} timesteps...", flush=True)
    print(f"  Agent plays against a frozen snapshot of itself", flush=True)
    print(f"  Snapshot updated every {args.snapshot_freq} episodes\n", flush=True)

    try:
        model.learn(
            total_timesteps=args.total_timesteps,
            callback=callbacks,
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.", flush=True)
    finally:
        stats = raw_env.curriculum_stats
        w, l = stats["total_wins"], stats["total_losses"]
        print(f"\n--- Self-Play Summary ---", flush=True)
        print(f"  Total wins:  {w}", flush=True)
        print(f"  Total losses: {l}", flush=True)
        if w + l > 0:
            print(f"  Win rate vs snapshots: {w / (w + l):.1%}", flush=True)
        print(f"-------------------------", flush=True)

        final_path = run_dir / "final_model"
        model.save(str(final_path))
        print(f"\nModel saved to {final_path}", flush=True)
        env.close()

    print("Done!", flush=True)


if __name__ == "__main__":
    main()

