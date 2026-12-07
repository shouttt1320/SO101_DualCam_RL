#!/usr/bin/env python3
"""
Step 2 Verification Script:
  1. Run SB3 check_env on SO101PickPlaceEnv.
  2. Run 50 random steps to verify observation shape (34-dim) and finite values.
  3. Run a physical grasp-and-lift test: place cube inside open jaws, close gripper,
     lift arm, and verify that contact detection flips is_grasped=True and cube lifts.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import mujoco
import numpy as np
from stable_baselines3.common.env_checker import check_env

from envs.so101_pick_place_env import SO101PickPlaceEnv


def main():
    env = SO101PickPlaceEnv(curriculum_grasp_prob=0.0)
    print("[1/3] Running SB3 check_env...")
    check_env(env, warn=True)
    print("[OK] check_env passed.")

    print("[2/3] Running 50 random steps...")
    obs, info = env.reset(seed=0)
    assert obs.shape == (32,), f"Expected 32-dim obs, got {obs.shape}"
    for _ in range(50):
        obs, rew, term, trunc, info = env.step(env.action_space.sample())
        assert np.all(np.isfinite(obs)), "NaN/Inf in observation"
    print(
        f"[OK] Random rollout ok | obs_shape={obs.shape} "
        f"| dist_pinch_cube={info['dist_pinch_cube']:.3f}m | dist_cube_box={info['dist_cube_box']:.3f}m"
    )

    print("[3/3] Testing physical grasp & lift contact detection...")
    env.reset(seed=1)
    # Pre-position gripper slightly open (18 deg, ~3.5cm gap) and place cube at pinch_site
    grip_qadr = env._qadr[5]
    env.data.qpos[grip_qadr] = np.radians(18.0)
    env.data.ctrl[env._act_ids[5]] = np.radians(18.0)
    mujoco.mj_forward(env.model, env.data)

    pinch_pos = env.data.site_xpos[env._pinch_sid].copy()
    env.data.qpos[env._cube_qadr : env._cube_qadr + 3] = pinch_pos
    env.data.qvel[env._cube_vadr :] = 0.0
    mujoco.mj_forward(env.model, env.data)

    obs0, info0 = env._get_obs()
    print(
        f"  - Before close : is_grasped={info0['is_grasped']}, "
        f"gripper_err={info0['gripper_err']:+.4f}rad, cube_z={info0['cube_z']:.4f}m"
    )

    # Close gripper (action[5] < 0) for 15 steps
    for _ in range(15):
        obs1, _, _, _, info1 = env.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32))
    print(
        f"  - After close  : is_grasped={info1['is_grasped']} "
        f"(fixed={info1['fixed_touch']}, moving={info1['moving_touch']}), "
        f"gripper_err={info1['gripper_err']:+.4f}rad, cube_z={info1['cube_z']:.4f}m"
    )

    # Lift shoulder & elbow while keeping gripper closed
    for _ in range(25):
        obs2, _, _, _, info2 = env.step(np.array([0.0, 0.4, -0.4, 0.0, 0.0, -1.0], dtype=np.float32))
    print(
        f"  - After lift   : is_grasped={info2['is_grasped']}, "
        f"gripper_err={info2['gripper_err']:+.4f}rad, cube_z={info2['cube_z']:.4f}m (pinch_z={obs2[14]:.4f}m)"
    )

    assert info1["is_grasped"], "Expected gripper to grasp cube after closing!"
    assert info2["is_grasped"] and info2["cube_z"] > info1["cube_z"] + 0.02, "Cube slipped during lift!"
    print("[SUCCESS] Physical grasp & lift verified!")
    env.close()


if __name__ == "__main__":
    main()
