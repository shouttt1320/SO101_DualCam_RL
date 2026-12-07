#!/usr/bin/env python3
"""
Verify the generated MuJoCo scene (assets/so101_dual_cam_scene.xml):
1. Load model and set robot to OBSERVATION_POSE, place target_cube at (0.30, 0.0, 0.015).
2. Step 50 physics steps and verify gripper_tip pose & camera forward vectors.
3. Compute analytical stereo projection (u_L, v_L), (u_R, v_R), disparity, visibility.
4. Render RGB images from cam_left, cam_right, and cam_overview, draw projected crosshairs,
   and save composite image to logs/stereo_scene_check.png.
"""

import os
from pathlib import Path
import cv2
import mujoco
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
XML_PATH = PROJECT_ROOT / "assets" / "so101_dual_cam_scene.xml"
OUT_IMG_PATH = PROJECT_ROOT / "logs" / "stereo_scene_check.png"

JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

OBSERVATION_POSE = np.array(
    [0.0, np.radians(-68.3), np.radians(32.8), np.radians(74.8), 0.0, np.radians(20.0)],
    dtype=np.float64,
)


def project_point_to_camera(model, data, cam_name: str, point_world: np.ndarray, width: int, height: int):
    """Project a 3D world point onto a MuJoCo camera image plane."""
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    if cam_id < 0:
        raise ValueError(f"Camera '{cam_name}' not found in model")

    cam_pos = data.cam_xpos[cam_id]
    cam_rot = data.cam_xmat[cam_id].reshape(3, 3)  # columns: +X right, +Y up, +Z backward
    p_cam = cam_rot.T @ (point_world - cam_pos)

    forward_depth = float(-p_cam[2])
    fovy_rad = np.radians(float(model.cam_fovy[cam_id]))
    tan_half_y = np.tan(0.5 * fovy_rad)
    tan_half_x = (width / height) * tan_half_y

    if forward_depth <= 0.02:
        return 0.0, 0.0, forward_depth, 0.0, -1, -1

    u = float(p_cam[0] / (forward_depth * tan_half_x))
    v = float(-p_cam[1] / (forward_depth * tan_half_y))
    visible = 1.0 if (-1.0 <= u <= 1.0 and -1.0 <= v <= 1.0 and forward_depth > 0.03) else 0.0

    px = int(round((u + 1.0) * 0.5 * width))
    py = int(round((v + 1.0) * 0.5 * height))
    return u, v, forward_depth, visible, px, py


def draw_crosshair(img_bgr, px: int, py: int, label: str, visible: float):
    h, w = img_bgr.shape[:2]
    color = (0, 255, 0) if visible > 0.5 else (0, 165, 255)
    if 0 <= px < w and 0 <= py < h:
        cv2.drawMarker(img_bgr, (px, py), color, markerType=cv2.MARKER_CROSS, markerSize=18, thickness=2)
        cv2.circle(img_bgr, (px, py), 10, color, 1)
    cv2.putText(img_bgr, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(img_bgr, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)


def main():
    if not XML_PATH.exists():
        raise FileNotFoundError(f"Scene XML not found: {XML_PATH}")

    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    data = mujoco.MjData(model)

    # Set initial robot pose and actuators
    for idx, jname in enumerate(JOINT_NAMES):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        qadr = model.jnt_qposadr[jid]
        data.qpos[qadr] = OBSERVATION_POSE[idx]
        aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{jname}")
        data.ctrl[aid] = OBSERVATION_POSE[idx]

    # Place target cube at (0.30, 0.0, 0.015)
    cube_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "target_cube_joint")
    cube_qadr = model.jnt_qposadr[cube_jid]
    data.qpos[cube_qadr : cube_qadr + 3] = np.array([0.30, 0.0, 0.015])
    data.qpos[cube_qadr + 3 : cube_qadr + 7] = np.array([1.0, 0.0, 0.0, 0.0])

    mujoco.mj_forward(model, data)
    for _ in range(50):
        mujoco.mj_step(model, data)

    tip_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripper_tip")
    pinch_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "pinch_site")
    cube_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "target_center")
    box_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "box_center")
    tip_pos = data.site_xpos[tip_sid].copy()
    pinch_pos = data.site_xpos[pinch_sid].copy()
    cube_pos = data.site_xpos[cube_sid].copy()
    box_pos = data.site_xpos[box_sid].copy()

    w, h = 320, 240
    u_l, v_l, d_l, vis_l, px_l, py_l = project_point_to_camera(model, data, "cam_left", cube_pos, w, h)
    u_r, v_r, d_r, vis_r, px_r, py_r = project_point_to_camera(model, data, "cam_right", cube_pos, w, h)
    disparity = u_l - u_r

    print(f"gripper_tip_pos = {np.round(tip_pos, 4)}")
    print(f"pinch_site_pos  = {np.round(pinch_pos, 4)}")
    print(f"target_cube_pos = {np.round(cube_pos, 4)}")
    print(f"target_box_pos  = {np.round(box_pos, 4)}")
    print(f"cam_left : u={u_l:+.4f}, v={v_l:+.4f}, depth={d_l:.4f}m, vis_L={vis_l}, px=({px_l},{py_l})")
    print(f"cam_right: u={u_r:+.4f}, v={v_r:+.4f}, depth={d_r:.4f}m, vis_R={vis_r}, px=({px_r},{py_r})")
    print(f"disparity (u_L - u_R) = {disparity:+.4f}")

    # Render RGB images from cam_left, cam_right, cam_overview
    renderer = mujoco.Renderer(model, height=h, width=w)
    try:
        renderer.update_scene(data, camera="cam_left")
        img_l = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)

        renderer.update_scene(data, camera="cam_right")
        img_r = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)

        renderer.update_scene(data, camera="cam_overview")
        img_ov = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
    finally:
        renderer.close()

    draw_crosshair(img_l, px_l, py_l, f"Left Eye u={u_l:+.2f} v={v_l:+.2f}", vis_l)
    draw_crosshair(img_r, px_r, py_r, f"Right Eye u={u_r:+.2f} v={v_r:+.2f}", vis_r)
    cv2.putText(img_ov, f"Overview | disp={disparity:+.3f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(img_ov, f"Overview | disp={disparity:+.3f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

    composite = np.hstack([img_l, img_r, img_ov])
    OUT_IMG_PATH.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT_IMG_PATH), composite)
    print(f"[SUCCESS] Saved verification image to {OUT_IMG_PATH}")

    assert tip_pos[2] > 0.02, f"gripper_tip too low: {tip_pos}"
    assert vis_l == 1.0 and vis_r == 1.0, f"Target not visible in both cameras! vis_L={vis_l}, vis_R={vis_r}"


if __name__ == "__main__":
    main()
