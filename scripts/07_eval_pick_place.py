#!/usr/bin/env python3
"""
Step 4 Evaluation & Viewer for SO101PickPlaceEnv.

Modes:
  1. Interactive GUI (default):
     .venv/bin/python3 scripts/07_eval_pick_place.py --episodes 5
  2. Headless MP4 recording:
     .venv/bin/python3 scripts/07_eval_pick_place.py --headless --record_video logs/eval_pick_place.mp4 --episodes 5
"""

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import imageio.v2 as imageio
import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO

from envs.so101_pick_place_env import SO101PickPlaceEnv


STAGE_NAMES = {
    1: "S1:PreGrasp",
    2: "S2:Lift",
    3: "S3:Transport",
    4: "S4:Release",
    5: "S5:SUCCESS",
}


def draw_stereo_hud(img_rgb: np.ndarray, obs: np.ndarray, eye: str, info: dict) -> np.ndarray:
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    h, w = img_bgr.shape[:2]

    # obs[15:22] = stereo_cube (u_L, v_L, u_R, v_R, disp, vis_L, vis_R)
    # obs[22:29] = stereo_box  (u_L, v_L, u_R, v_R, disp, vis_L, vis_R)
    if eye == "left":
        cu, cv_, cvis = obs[15], obs[16], obs[20]
        bu, bv_, bvis = obs[22], obs[23], obs[27]
        title = "Left Eye"
    else:
        cu, cv_, cvis = obs[17], obs[18], obs[21]
        bu, bv_, bvis = obs[24], obs[25], obs[28]
        title = "Right Eye"

    # Cube marker (green if visible, orange if out-of-FOV)
    cpx, cpy = int(round((cu + 1.0) * 0.5 * w)), int(round((cv_ + 1.0) * 0.5 * h))
    ccol = (0, 255, 0) if cvis > 0.5 else (0, 140, 255)
    if 0 <= cpx < w and 0 <= cpy < h:
        cv2.drawMarker(img_bgr, (cpx, cpy), ccol, cv2.MARKER_CROSS, 14, 2)

    # Box marker (cyan if visible)
    bpx, bpy = int(round((bu + 1.0) * 0.5 * w)), int(round((bv_ + 1.0) * 0.5 * h))
    if bvis > 0.5 and 0 <= bpx < w and 0 <= bpy < h:
        cv2.drawMarker(img_bgr, (bpx, bpy), (255, 255, 0), cv2.MARKER_DIAMOND, 12, 2)

    st_label = STAGE_NAMES.get(info.get("stage", 1), "S?")
    txt1 = f"{title} | {st_label} | grasp={int(info.get('is_grasped', False))}"
    txt2 = f"d_cube={info.get('dist_pinch_cube', 0.0):.3f}m g_err={obs[30]:+.2f}"
    for y_pos, txt in [(18, txt1), (36, txt2)]:
        cv2.putText(img_bgr, txt, (6, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(img_bgr, txt, (6, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (255, 255, 255), 1, cv2.LINE_AA)
    return img_bgr


def draw_overview_hud(img_rgb: np.ndarray, ep: int, step: int, info: dict) -> np.ndarray:
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    st_label = STAGE_NAMES.get(info.get("stage", 1), "S?")
    color = (0, 255, 100) if info.get("is_success", False) else (255, 255, 255)
    txt = f"Ep {ep} | Step {step:03d} | {st_label} | z={info.get('cube_z', 0.0):.3f}m"
    cv2.putText(img_bgr, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(img_bgr, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1, cv2.LINE_AA)
    return img_bgr


def resolve_model_path(user_path: str | None) -> Path:
    if user_path:
        p = Path(user_path)
        return p if p.is_absolute() else PROJECT_ROOT / p
    for cand in ["best_model.zip", "final_model.zip"]:
        p = PROJECT_ROOT / "logs" / "ppo_pick_place" / cand
        if p.exists():
            return p
    raise FileNotFoundError("No trained model found in logs/ppo_pick_place/. Run 06_train_pick_place_ppo.py first.")


def main():
    parser = argparse.ArgumentParser(description="Evaluate PPO on SO-101 Pick-and-Place")
    parser.add_argument("--model", type=str, default=None, help="Path to PPO .zip model")
    parser.add_argument("--episodes", type=int, default=5, help="Number of evaluation episodes")
    parser.add_argument("--headless", action="store_true", help="Run headless without GUI")
    parser.add_argument("--record_video", type=str, default=None, help="Output MP4 path")
    parser.add_argument("--seed", type=int, default=123, help="Evaluation seed")
    args = parser.parse_args()

    model_path = resolve_model_path(args.model)
    print(f"[INFO] Loading model: {model_path}")
    model = PPO.load(str(model_path), device="cpu")

    env = SO101PickPlaceEnv(render_mode="rgb_array", curriculum_grasp_prob=0.0)
    frames = []
    successes = []
    max_stages = []

    if args.headless:
        for ep in range(1, args.episodes + 1):
            obs, info = env.reset(seed=args.seed + ep)
            done = False
            step_idx = 0
            ep_max_stage = 1
            ep_rew = 0.0
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, rew, term, trunc, info = env.step(action)
                step_idx += 1
                ep_rew += rew
                ep_max_stage = max(ep_max_stage, int(info.get("stage", 1)))
                done = term or trunc

                if args.record_video:
                    img_l = draw_stereo_hud(env.render_camera("cam_left"), obs, "left", info)
                    img_r = draw_stereo_hud(env.render_camera("cam_right"), obs, "right", info)
                    img_ov = draw_overview_hud(env.render_camera("cam_overview"), ep, step_idx, info)
                    panel = np.hstack([img_l, img_r, img_ov])
                    frames.append(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))
                    if info.get("is_success", False):
                        for _ in range(15):
                            frames.append(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))

            ep_success = bool(info.get("is_success", False))
            successes.append(float(ep_success))
            max_stages.append(ep_max_stage)
            print(
                f"  Ep {ep}/{args.episodes}: success={ep_success}, max_stage={ep_max_stage}, "
                f"steps={step_idx}, reward={ep_rew:.1f}, cube_z={info.get('cube_z', 0.0):.3f}m"
            )

        if args.record_video and frames:
            out_vid = Path(args.record_video)
            if not out_vid.is_absolute():
                out_vid = PROJECT_ROOT / out_vid
            out_vid.parent.mkdir(parents=True, exist_ok=True)
            imageio.mimsave(str(out_vid), frames, fps=25)
            print(f"[SUCCESS] Recorded {len(frames)} frames to {out_vid}")
    else:
        print("[INFO] Launching interactive MuJoCo 3D viewer + OpenCV stereo feed (press 'q' to exit)...")
        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            for ep in range(1, args.episodes + 1):
                if not viewer.is_running():
                    break
                obs, info = env.reset(seed=args.seed + ep)
                done = False
                step_idx = 0
                ep_max_stage = 1
                ep_rew = 0.0
                while not done and viewer.is_running():
                    t0 = time.time()
                    action, _ = model.predict(obs, deterministic=True)
                    obs, rew, term, trunc, info = env.step(action)
                    step_idx += 1
                    ep_rew += rew
                    ep_max_stage = max(ep_max_stage, int(info.get("stage", 1)))
                    done = term or trunc

                    viewer.sync()
                    img_l = draw_stereo_hud(env.render_camera("cam_left"), obs, "left", info)
                    img_r = draw_stereo_hud(env.render_camera("cam_right"), obs, "right", info)
                    cv2.imshow("SO-101 Pick-and-Place Stereo Eyes (Left | Right)", np.hstack([img_l, img_r]))
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        viewer.close()
                        break

                    dt_rem = 0.02 - (time.time() - t0)
                    if dt_rem > 0:
                        time.sleep(dt_rem)

                ep_success = bool(info.get("is_success", False))
                successes.append(float(ep_success))
                max_stages.append(ep_max_stage)
                print(
                    f"  Ep {ep}/{args.episodes}: success={ep_success}, max_stage={ep_max_stage}, "
                    f"steps={step_idx}, reward={ep_rew:.1f}"
                )
        cv2.destroyAllWindows()

    env.close()
    print("=" * 60)
    print(f"Summary ({len(successes)} eps) | Success Rate: {np.mean(successes)*100:.1f}% | Avg Max Stage: {np.mean(max_stages):.2f}")
    print("=" * 60)


if __name__ == "__main__":
    main()

