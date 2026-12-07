#!/usr/bin/env python3
"""
Train PPO policy on SO101StereoInterceptEnv using parallel SubprocVecEnv.
"""

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

torch.set_num_threads(1)
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

from envs.so101_stereo_intercept_env import SO101StereoInterceptEnv


def make_env(rank: int, seed: int, target_speed_max: float):
    def _init():
        env = SO101StereoInterceptEnv(target_speed_range=(0.03, target_speed_max))
        env.reset(seed=seed + rank)
        return env

    return _init


def main():
    parser = argparse.ArgumentParser(description="Train PPO on SO-101 Active Stereo Intercept")
    parser.add_argument("--timesteps", type=int, default=300000, help="Total training timesteps")
    parser.add_argument("--n_envs", type=int, default=8, help="Number of parallel environments")
    parser.add_argument("--target_speed_max", type=float, default=0.08, help="Max target speed (m/s)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="cpu", help="PyTorch device (cpu/cuda/auto)")
    args = parser.parse_args()

    save_dir = PROJECT_ROOT / "logs" / "ppo_stereo_intercept"
    tb_dir = PROJECT_ROOT / "logs" / "tensorboard"
    save_dir.mkdir(parents=True, exist_ok=True)
    tb_dir.mkdir(parents=True, exist_ok=True)

    # Verify Gymnasium interface before launching workers
    print("[1/3] Checking SO101StereoInterceptEnv with SB3 check_env...")
    probe_env = SO101StereoInterceptEnv(target_speed_range=(0.03, args.target_speed_max))
    check_env(probe_env, warn=True)
    probe_env.close()
    print("[OK] check_env passed.")

    print(f"[2/3] Launching {args.n_envs} SubprocVecEnv workers (seed={args.seed}, max_speed={args.target_speed_max} m/s)...")
    env_fns = [make_env(i, args.seed, args.target_speed_max) for i in range(args.n_envs)]
    train_env = VecMonitor(SubprocVecEnv(env_fns), info_keywords=("is_success", "vis_both"))
    eval_env = VecMonitor(
        DummyVecEnv([lambda: Monitor(SO101StereoInterceptEnv(target_speed_range=(0.03, args.target_speed_max)))]),
        info_keywords=("is_success", "vis_both"),
    )

    device = args.device
    if device == "auto":
        # MLP policy [256, 256] runs very fast on CPU or CUDA; use CUDA if available
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=3e-4,
        n_steps=512,
        batch_size=256,
        n_epochs=10,
        gamma=0.98,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.005,
        policy_kwargs={"net_arch": [256, 256]},
        tensorboard_log=str(tb_dir),
        verbose=1,
        seed=args.seed,
        device=device,
    )

    eval_freq = max(10000 // args.n_envs, 500)
    callbacks = CallbackList(
        [
            EvalCallback(
                eval_env,
                best_model_save_path=str(save_dir),
                log_path=str(save_dir),
                eval_freq=eval_freq,
                n_eval_episodes=10,
                deterministic=True,
                render=False,
            ),
            CheckpointCallback(
                save_freq=max(50000 // args.n_envs, 1000),
                save_path=str(save_dir / "checkpoints"),
                name_prefix="ppo_so101_stereo",
            ),
        ]
    )

    print(f"[3/3] Starting PPO training for {args.timesteps} timesteps on device={device}...")
    t0 = time.time()
    model.learn(total_timesteps=args.timesteps, callback=callbacks, progress_bar=False)
    elapsed = time.time() - t0
    sps = args.timesteps / max(elapsed, 1e-6)

    final_path = save_dir / "final_model.zip"
    model.save(str(final_path))
    print(f"[DONE] Training finished in {elapsed:.1f}s ({sps:.0f} steps/sec).")
    print(f"  - Best model dir: {save_dir / 'best_model.zip'}")
    print(f"  - Final model   : {final_path}")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()

