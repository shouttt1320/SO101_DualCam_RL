#!/usr/bin/env python3
"""
Step 4: Train PPO policy on SO101PickPlaceEnv (32-dim Sim-to-Real observations).

Usage:
  .venv/bin/python3 scripts/06_train_pick_place_ppo.py --timesteps 300000 --n_envs 8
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
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

from envs.so101_pick_place_env import SO101PickPlaceEnv


def linear_schedule(initial: float, final: float):
    """Linear LR decay initial -> final over the run (SB3 passes progress_remaining 1 -> 0)."""

    def _sched(progress_remaining: float) -> float:
        return final + (initial - final) * float(progress_remaining)

    return _sched


def make_env(rank: int, seed: int):
    def _init():
        env = SO101PickPlaceEnv(curriculum_grasp_prob=0.0)
        env.reset(seed=seed + rank)
        return env

    return _init


class CurriculumDecayCallback(BaseCallback):
    """Two-phase curriculum: 0.00 first (learn Stage 1->2 grasp), then 0.18 mid (Stage 3->5), then 0.05 late."""

    def __init__(self, total_timesteps: int, mid_prob: float = 0.25, late_prob: float = 0.10):
        super().__init__()
        self.total_timesteps = max(total_timesteps, 1)
        self.mid_prob = mid_prob
        self.late_prob = late_prob
        self._last_prob = -1.0

    def _on_step(self) -> bool:
        frac = float(self.num_timesteps) / float(self.total_timesteps)
        if frac < 0.25:
            prob = 0.0
        elif frac < 0.70:
            prob = self.mid_prob
        else:
            prob = self.late_prob
        if abs(prob - self._last_prob) >= 0.01:
            self.training_env.env_method("set_curriculum_prob", prob)
            self._last_prob = prob
            self.logger.record("train/curriculum_prob", prob)
        return True


def main():
    parser = argparse.ArgumentParser(description="Train PPO on SO-101 Dual-Cam Pick-and-Place")
    parser.add_argument("--timesteps", type=int, default=300000, help="Total training timesteps")
    parser.add_argument("--n_envs", type=int, default=8, help="Number of parallel environments")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="cpu", help="PyTorch device (cpu/cuda/auto)")
    parser.add_argument("--resume", type=str, default=None, help="Optional path to .zip checkpoint to resume")
    parser.add_argument("--lr", type=float, default=3e-4, help="Initial learning rate (linear decay)")
    parser.add_argument("--lr_final", type=float, default=3e-5, help="Final learning rate at end of run")
    parser.add_argument("--target_kl", type=float, default=0.03, help="PPO early-stop KL per update (<=0 disables)")
    parser.add_argument("--eval_episodes", type=int, default=20, help="Episodes per EvalCallback evaluation")
    args = parser.parse_args()

    save_dir = PROJECT_ROOT / "logs" / "ppo_pick_place"
    tb_dir = PROJECT_ROOT / "logs" / "tensorboard_pick_place"
    save_dir.mkdir(parents=True, exist_ok=True)
    tb_dir.mkdir(parents=True, exist_ok=True)

    print("[1/3] Checking SO101PickPlaceEnv with SB3 check_env...")
    probe_env = SO101PickPlaceEnv()
    check_env(probe_env, warn=True)
    probe_env.close()
    print("[OK] check_env passed.")

    print(f"[2/3] Launching {args.n_envs} SubprocVecEnv workers (seed={args.seed})...")
    env_fns = [make_env(i, args.seed) for i in range(args.n_envs)]
    train_env = VecMonitor(SubprocVecEnv(env_fns), info_keywords=("is_success", "stage"))
    eval_env = VecMonitor(
        DummyVecEnv([lambda: Monitor(SO101PickPlaceEnv(curriculum_grasp_prob=0.0))]),
        info_keywords=("is_success", "stage"),
    )

    lr_sched = linear_schedule(args.lr, args.lr_final)
    target_kl = args.target_kl if args.target_kl > 0 else None
    if args.resume:
        print(f"[INFO] Resuming from checkpoint: {args.resume}")
        model = PPO.load(
            args.resume,
            env=train_env,
            device=args.device,
            tensorboard_log=str(tb_dir),
            custom_objects={"learning_rate": lr_sched, "lr_schedule": lr_sched, "target_kl": target_kl},
        )
    else:
        model = PPO(
            "MlpPolicy",
            train_env,
            learning_rate=lr_sched,
            n_steps=512,
            batch_size=256,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.002,
            target_kl=target_kl,
            policy_kwargs={"net_arch": [256, 256]},
            tensorboard_log=str(tb_dir),
            verbose=1,
            seed=args.seed,
            device=args.device,
        )

    eval_freq = max(20000 // args.n_envs, 1000)
    callbacks = CallbackList(
        [
            CurriculumDecayCallback(total_timesteps=args.timesteps, mid_prob=0.25, late_prob=0.10),
            EvalCallback(
                eval_env,
                best_model_save_path=str(save_dir),
                log_path=str(save_dir),
                eval_freq=eval_freq,
                n_eval_episodes=args.eval_episodes,
                deterministic=True,
                render=False,
            ),
            CheckpointCallback(
                save_freq=max(50000 // args.n_envs, 1000),
                save_path=str(save_dir / "checkpoints"),
                name_prefix="ppo_so101_pick_place",
            ),
        ]
    )

    print(f"[3/3] Starting PPO training for {args.timesteps} timesteps on device={args.device}...")
    t0 = time.time()
    model.learn(total_timesteps=args.timesteps, callback=callbacks, progress_bar=False)
    elapsed = time.time() - t0
    sps = args.timesteps / max(elapsed, 1e-6)

    final_path = save_dir / "final_model.zip"
    model.save(str(final_path))
    print(f"[DONE] Training finished in {elapsed:.1f}s ({sps:.0f} steps/sec).")
    print(f"  - Best model : {save_dir / 'best_model.zip'}")
    print(f"  - Final model: {final_path}")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()

