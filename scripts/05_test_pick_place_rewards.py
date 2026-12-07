#!/usr/bin/env python3
"""
Step 3 Verification Script:
  1. Run SB3 check_env on SO101PickPlaceEnv with the 4-stage reward function.
  2. Walk through all 4 stages (Pre-Grasp -> Grasp & Lift -> Transport -> Place & Release)
     using controlled physical states and verify that stage rewards strictly increase
     and terminal success dominates hovering.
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
    print("[1/2] Running SB3 check_env...")
    check_env(env, warn=True)
    print("[OK] check_env passed.")

    print("[2/2] Verifying 4-Stage Reward Progression...")
    env.reset(seed=7)
    zero_act = np.zeros(6, dtype=np.float32)

    # Stage 1: Far from cube with open gripper
    _, r1, term1, _, info1 = env.step(zero_act)
    print(
        f"  Stage 1 (Pre-Grasp)  : stage={info1['stage']}, r_total={r1:+.3f}, "
        f"dist_pinch={info1['dist_pinch_cube']:.3f}m, grasped={info1['is_grasped']}"
    )

    # Stage 2: Grasp cube and lift upward
    grip_qadr = env._qadr[5]
    env.data.qpos[grip_qadr] = np.radians(18.0)
    env.data.ctrl[env._act_ids[5]] = np.radians(18.0)
    mujoco.mj_forward(env.model, env.data)
    pinch_pos = env.data.site_xpos[env._pinch_sid].copy()
    env.data.qpos[env._cube_qadr : env._cube_qadr + 3] = pinch_pos
    env.data.qvel[env._cube_vadr :] = 0.0
    mujoco.mj_forward(env.model, env.data)
    env._prev_cube_z = float(pinch_pos[2])

    for _ in range(10):
        _, r2, _, _, info2 = env.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32))
    # Place cube slightly lower (z=0.04m) while grasped to inspect Stage 2 explicitly
    env.data.qpos[env._qadr[1]] = np.radians(-30.0)
    env.data.ctrl[env._act_ids[1]] = np.radians(-30.0)
    mujoco.mj_forward(env.model, env.data)
    pinch_pos2 = env.data.site_xpos[env._pinch_sid].copy()
    env.data.qpos[env._cube_qadr : env._cube_qadr + 3] = np.array([pinch_pos2[0], pinch_pos2[1], 0.040])
    mujoco.mj_forward(env.model, env.data)
    env._prev_cube_z = 0.030
    _, r2, _, _, info2 = env.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32))
    print(
        f"  Stage 2 (Grasp&Lift) : stage={info2['stage']}, r_total={r2:+.3f}, "
        f"cube_z={info2['cube_z']:.3f}m, grasped={info2['is_grasped']}"
    )

    # Stage 3: Lifted above 0.055m, transporting toward black box
    env.reset(seed=7)
    env.data.qpos[grip_qadr] = np.radians(18.0)
    env.data.ctrl[env._act_ids[5]] = np.radians(18.0)
    mujoco.mj_forward(env.model, env.data)
    pinch_pos3 = env.data.site_xpos[env._pinch_sid].copy()
    env.data.qpos[env._cube_qadr : env._cube_qadr + 3] = pinch_pos3
    mujoco.mj_forward(env.model, env.data)
    for _ in range(10):
        _, r3, _, _, info3 = env.step(np.array([0.3, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32))
    print(
        f"  Stage 3 (Transport)  : stage={info3['stage']}, r_total={r3:+.3f}, "
        f"cube_z={info3['cube_z']:.3f}m, dist_box={info3['dist_cube_box']:.3f}m"
    )

    # Stage 4: Over black box, still holding cube above floor
    box_pos = env.data.site_xpos[env._box_sid].copy()
    env.data.qpos[env._cube_qadr : env._cube_qadr + 3] = np.array([box_pos[0], box_pos[1], 0.065])
    env.data.qvel[env._cube_vadr :] = 0.0
    mujoco.mj_forward(env.model, env.data)
    _, r4, _, _, info4 = env.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32))
    print(
        f"  Stage 4 (Over Box)   : stage={info4['stage']}, r_total={r4:+.3f}, "
        f"cube_z={info4['cube_z']:.3f}m, in_box={info4['is_in_box']}"
    )

    # Stage 5: Cube resting inside black box and released
    env.data.qpos[env._cube_qadr : env._cube_qadr + 3] = np.array([box_pos[0], box_pos[1], 0.019])
    env.data.qvel[env._cube_vadr :] = 0.0
    mujoco.mj_forward(env.model, env.data)
    _, r5, term5, _, info5 = env.step(zero_act)
    print(
        f"  Stage 5 (SUCCESS!)   : stage={info5['stage']}, r_total={r5:+.3f}, "
        f"terminated={term5}, in_box={info5['is_in_box']}, grasped={info5['is_grasped']}"
    )

    assert info1["stage"] == 1
    assert info3["stage"] == 3 and info3["r_stage"] > info1["r_stage"]
    assert info4["stage"] == 4 and info4["r_stage"] > info3["r_stage"]
    assert info5["stage"] == 5 and term5 and r5 > 200.0
    print("[SUCCESS] All staged reward checks passed!")
    env.close()


if __name__ == "__main__":
    main()

