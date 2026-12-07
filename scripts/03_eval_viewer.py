#!/usr/bin/env python3
"""
Evaluate trained PPO policy on SO101StereoInterceptEnv.

Modes:
  1. Headless video dashboard (--headless --record_video logs/eval_stereo_intercept.mp4):
     Renders 3-panel video (Left Eye + HUD | Right Eye + HUD | 3rd-Person Overview)
     and prints evaluation metrics (success rate, avg intercept time, stereo visibility rate).
  2. Interactive GUI viewer (default):
     Launches MuJoCo 3D viewer alongside a live OpenCV stereo eye feed window.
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

from envs.so101_stereo_intercept_env import SO101StereoInterceptEnv


def overlay_eye_hud(img_rgb: np.ndarray, u: float, v: float, vis: float, title: str, disp: float, dist: float):
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    h, w = img_bgr.shape[:2]
    px = int(round((u + 1.0) * 0.5 * w))
    py = int(round((v + 1.0) * 0.5 * h))
    color = (0, 255, 0) if vis > 0.5 else (0, 140, 255)
    if 0 <= px < w and 0 <= py < h:
        cv2.drawMarker(img_bgr, (px, py), color, markerType=cv2.MARKER_CROSS, markerSize=16, thickness=2)
        cv2.circle(img_bgr, (px, py), 9, color, 1)

    text1 = f"{title} | vis={int(vis)} uv=({u:+.2f},{v:+.2f})"
    text2 = f"disp={disp:+.3f} d3d={dist:.3f}m"
    for y_pos, txt in [(18, text1), (38, text2)]:
        cv2.putText(img_bgr, txt, (6, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(img_bgr, txt, (6, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return img_bgr


def overlay_overview_hud(img_rgb: np.ndarray, ep: int, step: int, dist: float, success: bool):
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    status = "INTERCEPTED!" if success else "TRACKING"
    color = (0, 255, 100) if success else (255, 255, 255)
    txt = f"Ep {ep} | Step {step:03d} | d={dist:.3f}m | {status}"
    cv2.putText(img_bgr, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(img_bgr, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 1, cv2.LINE_AA)
    return img_bgr


def resolve_model_path(user_path: str | None) -> Path:
    if user_path:
        p = Path(user_path)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        return p
    best_p = PROJECT_ROOT / "logs" / "ppo_stereo_intercept" / "best_model.zip"
    if best_p.exists():
        return best_p
    final_p = PROJECT_ROOT / "logs" / "ppo_stereo_intercept" / "final_model.zip"
    if final_p.exists():
        return final_p
    raise FileNotFoundError("No trained model found under logs/ppo_stereo_intercept/. Run 02_train_ppo.py first.")


def main():
    parser = argparse.ArgumentParser(description="Evaluate PPO policy on SO-101 Active Stereo Intercept")
    parser.add_argument("--model", type=str, default=None, help="Path to trained PPO .zip checkpoint")
    parser.add_argument("--episodes", type=int, default=5, help="Number of evaluation episodes")
    parser.add_argument("--headless", action="store_true", help="Run headless without interactive windows")
    parser.add_argument("--record_video", type=str, default=None, help="Output MP4 video path")
    parser.add_argument("--target_speed_max", type=float, default=0.08, help="Max target speed (m/s)")
    parser.add_argument("--seed", type=int, default=123, help="Evaluation seed")
    args = parser.parse_args()

    model_path = resolve_model_path(args.model)
    print(f"[INFO] Loading model: {model_path}")
    model = PPO.load(str(model_path), device="cpu")

    env = SO101StereoInterceptEnv(
        render_mode="rgb_array",
        target_speed_range=(0.03, args.target_speed_max),
    )

    video_frames = []
    successes = []
    intercept_steps = []
    vis_rates = []
    final_dists = []

    if args.headless:
        for ep in range(1, args.episodes + 1):
            obs, info = env.reset(seed=args.seed + ep)
            done = False
            ep_vis = []
            step_idx = 0
            ep_success = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                step_idx += 1
                ep_vis.append(info["vis_both"])
                ep_success = bool(info["is_success"])
                done = terminated or truncated

                if args.record_video:
                    # Extract stereo coords from obs[15:26]
                    u_l, v_l, u_r, v_r, disp = obs[15], obs[16], obs[17], obs[18], obs[19]
                    vis_l, vis_r = obs[24], obs[25]
                    img_l = overlay_eye_hud(
                        env.render_camera("cam_left"), u_l, v_l, vis_l, "Left Eye", disp, info["dist_3d"]
                    )
                    img_r = overlay_eye_hud(
                        env.render_camera("cam_right"), u_r, v_r, vis_r, "Right Eye", disp, info["dist_3d"]
                    )
                    img_ov = overlay_overview_hud(
                        env.render_camera("cam_overview"), ep, step_idx, info["dist_3d"], ep_success
                    )
                    panel = np.hstack([img_l, img_r, img_ov])
                    video_frames.append(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))

                    # Hold last frame briefly on success for clearer visual feedback
                    if ep_success:
                        for _ in range(10):
                            video_frames.append(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))

            successes.append(float(ep_success))
            if ep_success:
                intercept_steps.append(step_idx)
            vis_rates.append(float(np.mean(ep_vis)) if ep_vis else 0.0)
            final_dists.append(info["dist_3d"])
            print(
                f"  Ep {ep}/{args.episodes}: success={ep_success}, steps={step_idx}, "
                f"final_dist={info['dist_3d']:.4f}m, stereo_vis={vis_rates[-1]*100:.1f}%"
            )

        if args.record_video and video_frames:
            out_vid = Path(args.record_video)
            if not out_vid.is_absolute():
                out_vid = PROJECT_ROOT / out_vid
            out_vid.parent.mkdir(parents=True, exist_ok=True)
            imageio.mimsave(str(out_vid), video_frames, fps=25)
            print(f"[SUCCESS] Recorded {len(video_frames)} frames to {out_vid}")
    else:
        print("[INFO] Launching interactive MuJoCo 3D viewer + OpenCV stereo feed (press 'q' or close viewer to exit)...")
        with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
            for ep in range(1, args.episodes + 1):
                if not viewer.is_running():
                    break
                obs, info = env.reset(seed=args.seed + ep)
                done = False
                ep_vis = []
                step_idx = 0
                ep_success = False
                while not done and viewer.is_running():
                    t_start = time.time()
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, info = env.step(action)
                    step_idx += 1
                    ep_vis.append(info["vis_both"])
                    ep_success = bool(info["is_success"])
                    done = terminated or truncated

                    viewer.sync()
                    u_l, v_l, u_r, v_r, disp = obs[15], obs[16], obs[17], obs[18], obs[19]
                    vis_l, vis_r = obs[24], obs[25]
                    img_l = overlay_eye_hud(
                        env.render_camera("cam_left"), u_l, v_l, vis_l, "Left Eye", disp, info["dist_3d"]
                    )
                    img_r = overlay_eye_hud(
                        env.render_camera("cam_right"), u_r, v_r, vis_r, "Right Eye", disp, info["dist_3d"]
                    )
                    cv2.imshow("SO-101 Wrist Stereo Eyes (Left | Right)", np.hstack([img_l, img_r]))
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        viewer.close()
                        break

                    dt_rem = 0.02 - (time.time() - t_start)
                    if dt_rem > 0:
                        time.sleep(dt_rem)

                successes.append(float(ep_success))
                if ep_success:
                    intercept_steps.append(step_idx)
                vis_rates.append(float(np.mean(ep_vis)) if ep_vis else 0.0)
                final_dists.append(info["dist_3d"])
                print(
                    f"  Ep {ep}/{args.episodes}: success={ep_success}, steps={step_idx}, "
                    f"final_dist={info['dist_3d']:.4f}m, stereo_vis={vis_rates[-1]*100:.1f}%"
                )
        cv2.destroyAllWindows()

    env.close()

    sr = float(np.mean(successes) * 100.0) if successes else 0.0
    avg_time = float(np.mean(intercept_steps) * 0.02) if intercept_steps else float("nan")
    avg_vis = float(np.mean(vis_rates) * 100.0) if vis_rates else 0.0
    avg_dist = float(np.mean(final_dists)) if final_dists else float("nan")
    print("=" * 60)
    print(f"Evaluation Summary ({len(successes)} episodes):")
    print(f"  - Success Rate          : {sr:.1f}%")
    print(f"  - Avg Intercept Time    : {avg_time:.2f} s" if intercept_steps else "  - Avg Intercept Time    : N/A (0 successes)")
    print(f"  - Avg Stereo Visibility : {avg_vis:.1f}%")
    print(f"  - Avg Final Distance    : {avg_dist:.4f} m")
    print("=" * 60)


if __name__ == "__main__":
    main()

