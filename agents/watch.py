"""
agents/watch.py — Watch a trained RL agent play Armagetron in real-time.

Opens a pygame window showing a top-down 2D view of the game:
  - Cyan cycle = RL agent (learner)
  - Red cycle  = built-in AI opponent
  - Coloured lines = sensor rays + wall trails

Controls:
  Q       — quit
  P       — pause / unpause
  +/-     — speed up / slow down
  SPACE   — next episode (after WIN/LOSS screen)
  D       — toggle deterministic mode

Usage:
    python -m agents.watch --model runs/curriculum_v11_1winPromote/final_model.zip --port 58360
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pygame
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from envs.arma_gym import ArmaGymEnv
from envs.renderer import ArmaRenderer


def _wait_for_keypress(accept_keys, renderer=None, state=None, info=None, result=None):
    """Block until the user presses one of accept_keys. Returns the key or None if quit."""
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return None
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q:
                    return None
                if event.key in accept_keys:
                    return event.key
        pygame.time.wait(30)


def main():
    parser = argparse.ArgumentParser(
        description="Watch a trained RL agent play Armagetron with live visualisation"
    )
    parser.add_argument("--model", type=str, required=True,
                        help="Path to trained model .zip file")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0,
                        help="Game server port (0 = auto-launch via --exe)")
    parser.add_argument("--exe", type=str, default=None,
                        help="Path to armagetronad_main.exe (auto-launch)")
    parser.add_argument("--ai-iq", type=int, default=100,
                        help="AI opponent difficulty 0-100 (default: max)")
    parser.add_argument("--self-play", action="store_true",
                        help="Opponent is also the model (self-play mode)")
    parser.add_argument("--episodes", type=int, default=0,
                        help="Number of episodes to run (0 = infinite)")
    parser.add_argument("--deterministic", action="store_true",
                        help="Use deterministic actions (no sampling)")
    parser.add_argument("--fps", type=int, default=30,
                        help="Target frames per second")
    parser.add_argument("--no-rays", action="store_true",
                        help="Don't draw sensor rays")
    parser.add_argument("--width", type=int, default=1000,
                        help="Window width")
    parser.add_argument("--height", type=int, default=750,
                        help="Window height")
    parser.add_argument("--auto", action="store_true",
                        help="Auto-advance episodes (don't wait for SPACE)")
    args = parser.parse_args()

    # Load model
    print(f"Loading model from {args.model}...", flush=True)
    model = PPO.load(args.model, device="cpu")
    print("Model loaded.", flush=True)

    # Create environment
    opponent_mode = "self" if args.self_play else "noop"
    env = ArmaGymEnv(
        host=args.host,
        port=args.port,
        exe_path=args.exe if args.exe else None,
        num_players=2,
        max_episode_steps=2000,
        opponent_actions=opponent_mode,
        start_iq=args.ai_iq,
        max_iq=args.ai_iq,
        iq_step=0,
        wins_to_promote=9999,
    )

    # If self-play, wire up opponent policy from the same model
    if args.self_play:
        import torch

        def opponent_policy(obs: np.ndarray) -> int:
            with torch.no_grad():
                obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                action, _, _ = model.policy(obs_t, deterministic=False)
            return int(action.item())

        env.set_opponent_policy(opponent_policy)

    # Create renderer
    renderer = ArmaRenderer(
        width=args.width,
        height=args.height,
        fps=args.fps,
        show_rays=not args.no_rays,
    )

    deterministic = args.deterministic
    paused = False
    single_step = False
    running = True
    episode = 0
    current_fps = args.fps

    print(f"\nStarting viewer...", flush=True)
    print(f"  Mode: {'Self-Play' if args.self_play else f'vs AI IQ {args.ai_iq}'}", flush=True)
    print(f"  Deterministic: {deterministic}", flush=True)
    print(f"  FPS: {current_fps}", flush=True)
    print(f"\nControls: Q=quit  P=pause  +/-=speed  SPACE=next episode  D=deterministic\n", flush=True)

    try:
        while running:
            episode += 1
            if args.episodes > 0 and episode > args.episodes:
                break

            # Reset
            obs, info = env.reset(seed=episode * 13 + 7)
            renderer.reset()

            # Get the raw state for rendering
            state = env._last_state
            assert state is not None

            info["ai_iq"] = "Self-Play" if args.self_play else args.ai_iq
            alive = renderer.render(state, info)
            if not alive:
                break

            done = False
            ep_return = 0.0

            while not done and running:
                # Handle input events
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                        break
                    if event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_q:
                            running = False
                            break
                        elif event.key == pygame.K_p:
                            paused = not paused
                            print(f"  {'PAUSED' if paused else 'RESUMED'}", flush=True)
                        elif event.key == pygame.K_d:
                            deterministic = not deterministic
                            print(f"  Deterministic: {deterministic}", flush=True)
                        elif event.key == pygame.K_SPACE:
                            if paused:
                                single_step = True
                        elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                            current_fps = min(current_fps + 5, 200)
                            renderer.set_fps(current_fps)
                            print(f"  FPS: {current_fps}", flush=True)
                        elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                            current_fps = max(current_fps - 5, 1)
                            renderer.set_fps(current_fps)
                            print(f"  FPS: {current_fps}", flush=True)

                if not running:
                    break

                # If paused, only advance on single_step
                if paused and not single_step:
                    pygame.time.wait(30)
                    continue
                single_step = False

                # Get action from model
                action, _ = model.predict(obs, deterministic=deterministic)
                obs, reward, terminated, truncated, info = env.step(int(action))
                ep_return += reward
                done = terminated or truncated

                # Get raw state for rendering
                state = env._last_state
                assert state is not None
                info["ai_iq"] = "Self-Play" if args.self_play else args.ai_iq

                # Determine episode result for overlay
                episode_result = None
                if done:
                    agent_alive = state.agents[0].alive if state.agents else False
                    if terminated and agent_alive:
                        episode_result = "WIN"
                        renderer.record_episode_end(won=True)
                    else:
                        episode_result = "LOSS"
                        renderer.record_episode_end(won=False)

                # Render
                alive = renderer.render(state, info, episode_result)
                if not alive:
                    running = False
                    break

            # ── Episode ended ──
            if not running:
                break

            # Print result
            if episode_result:
                print(f"  Episode {episode}: {episode_result}  return={ep_return:+.2f}  "
                      f"steps={info.get('step_count', '?')}  "
                      f"game_time={state.game_time:.1f}s", flush=True)

            # Wait for user to press SPACE before starting next episode
            if not args.auto:
                key = _wait_for_keypress({pygame.K_SPACE, pygame.K_RETURN})
                if key is None:
                    running = False

    except KeyboardInterrupt:
        print("\nInterrupted.", flush=True)
    finally:
        print(f"\nFinal: {renderer._wins} wins, {renderer._losses} losses "
              f"out of {renderer._episode} episodes", flush=True)
        renderer.close()
        env.close()

    print("Done!", flush=True)


if __name__ == "__main__":
    main()
