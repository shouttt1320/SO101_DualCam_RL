#!/usr/bin/env python3
"""
Convert so101_dual_cam.urdf to MuJoCo MJCF (assets/so101_dual_cam_scene.xml).

Preserves exact URDF link kinematics, mesh scales, inertial properties, joint limits,
and wrist dual stereo cameras (cam_left, cam_right), while adding clean primitive
collision geoms, position actuators, a workspace table, and a free-moving target cube.
"""

import os
import xml.etree.ElementTree as ET
from xml.dom import minidom
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

PROJECT_ROOT = Path(__file__).resolve().parent.parent
URDF_PATH = Path("/home/jw/Documents/PersonalProjects/RobotArm_SimtoReal/so101_dual_cam.urdf")
OUT_XML_PATH = PROJECT_ROOT / "assets" / "so101_dual_cam_scene.xml"


def parse_vec(s, default=(0.0, 0.0, 0.0)):
    if s is None:
        return np.array(default, dtype=float)
    return np.array([float(x) for x in s.strip().split()], dtype=float)


def rpy_to_mj_quat(rpy):
    """Convert URDF extrinsic xyz RPY (rad) to MuJoCo quaternion (w x y z)."""
    r = Rotation.from_euler("xyz", rpy, degrees=False)
    x, y, z, w = r.as_quat()
    return np.array([w, x, y, z], dtype=float)


def fmt(arr):
    return " ".join(f"{v:.8g}" for v in arr)


def main():
    if not URDF_PATH.exists():
        raise FileNotFoundError(f"URDF not found: {URDF_PATH}")

    tree = ET.parse(URDF_PATH)
    urdf_root = tree.getroot()

    # Parse materials
    materials = {}
    for mat in urdf_root.findall("material"):
        name = mat.attrib["name"]
        color_el = mat.find("color")
        if color_el is not None:
            materials[name] = color_el.attrib["rgba"]

    # Parse links
    links = {}
    for link in urdf_root.findall("link"):
        links[link.attrib["name"]] = link

    # Parse joints and build parent -> children mapping
    joints_by_parent = {}
    child_links = set()
    for joint in urdf_root.findall("joint"):
        parent = joint.find("parent").attrib["link"]
        child = joint.find("child").attrib["link"]
        joints_by_parent.setdefault(parent, []).append(joint)
        child_links.add(child)

    root_links = [name for name in links if name not in child_links]
    if len(root_links) != 1:
        raise RuntimeError(f"Expected 1 root link, found {root_links}")
    root_link_name = root_links[0]

    # Build MJCF XML
    mj = ET.Element("mujoco", {"model": "so101_dual_cam_scene"})
    ET.SubElement(
        mj,
        "compiler",
        {
            "angle": "radian",
            "meshdir": "meshes",
            "inertiafromgeom": "auto",
        },
    )
    ET.SubElement(
        mj,
        "option",
        {
            "timestep": "0.002",
            "integrator": "implicitfast",
            "gravity": "0 0 -9.81",
        },
    )

    visual_el = ET.SubElement(mj, "visual")
    ET.SubElement(visual_el, "headlight", {"ambient": "0.25 0.25 0.25", "diffuse": "0.55 0.55 0.55", "specular": "0.15 0.15 0.15"})
    ET.SubElement(visual_el, "global", {"offwidth": "640", "offheight": "480"})
    ET.SubElement(visual_el, "map", {"znear": "0.01", "zfar": "10.0"})

    default_el = ET.SubElement(mj, "default")
    ET.SubElement(default_el, "joint", {"damping": "0.5", "armature": "0.01", "frictionloss": "0.02"})
    ET.SubElement(default_el, "geom", {"condim": "3", "solref": "0.01 1", "solimp": "0.9 0.95 0.001"})

    asset_el = ET.SubElement(mj, "asset")
    # Checker texture for table to provide clear visual motion cues in camera feeds
    ET.SubElement(
        asset_el,
        "texture",
        {
            "name": "table_grid",
            "type": "2d",
            "builtin": "checker",
            "rgb1": "0.72 0.70 0.66",
            "rgb2": "0.58 0.56 0.52",
            "width": "512",
            "height": "512",
            "mark": "edge",
            "markrgb": "0.45 0.43 0.40",
        },
    )
    ET.SubElement(
        asset_el,
        "material",
        {
            "name": "table_mat",
            "texture": "table_grid",
            "texrepeat": "8 8",
            "texuniform": "true",
            "reflectance": "0.05",
        },
    )
    for mat_name, rgba in materials.items():
        ET.SubElement(asset_el, "material", {"name": f"mat_{mat_name}", "rgba": rgba})

    # Collect unique (mesh_file, scale_tuple) assets
    registered_meshes = {}

    def register_mesh(filename, scale_vec):
        # URDF uses "assets/Foo.stl"; meshdir is "meshes"
        rel_name = os.path.basename(filename)
        scale_key = tuple(round(float(s), 6) for s in scale_vec)
        key = (rel_name, scale_key)
        if key not in registered_meshes:
            stem = os.path.splitext(rel_name)[0].replace(" ", "_")
            scale_tag = "mm" if abs(scale_key[0] - 0.001) < 1e-6 else "m"
            mesh_name = f"mesh_{stem}_{scale_tag}"
            attrs = {"name": mesh_name, "file": rel_name}
            if scale_key != (1.0, 1.0, 1.0):
                attrs["scale"] = fmt(scale_key)
            ET.SubElement(asset_el, "mesh", attrs)
            registered_meshes[key] = mesh_name
        return registered_meshes[key]

    worldbody = ET.SubElement(mj, "worldbody")
    ET.SubElement(
        worldbody,
        "light",
        {"name": "sun", "pos": "0.3 0.0 1.2", "dir": "0 0 -1", "diffuse": "0.85 0.85 0.85", "specular": "0.2 0.2 0.2"},
    )
    ET.SubElement(
        worldbody,
        "camera",
        {
            "name": "cam_overview",
            "pos": "0.62 -0.45 0.42",
            "xyaxes": "0.588 0.809 0.0 -0.404 0.294 0.866",
            "fovy": "50",
        },
    )

    # Workspace table surface at z = 0.0
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "table",
            "type": "box",
            "pos": "0.25 0.0 -0.025",
            "size": "0.45 0.40 0.025",
            "material": "table_mat",
            "friction": "0.15 0.005 0.0001",
            "contype": "1",
            "conaffinity": "1",
            "group": "0",
        },
    )

    # Free-moving target cube (3cm red cube)
    target_body = ET.SubElement(worldbody, "body", {"name": "target_cube", "pos": "0.30 0.0 0.015"})
    ET.SubElement(target_body, "freejoint", {"name": "target_cube_joint"})
    ET.SubElement(
        target_body,
        "geom",
        {
            "name": "target_cube_geom",
            "type": "box",
            "size": "0.015 0.015 0.015",
            "mass": "0.045",
            "rgba": "0.95 0.15 0.15 1.0",
            "friction": "0.1 0.005 0.0001",
            "contype": "1",
            "conaffinity": "1",
            "group": "0",
        },
    )
    ET.SubElement(target_body, "site", {"name": "target_center", "pos": "0 0 0", "size": "0.005", "rgba": "1 1 0 0.6"})

    # Left-side black target box for Pick-and-Place (10cm x 10cm inner pocket)
    box_body = ET.SubElement(worldbody, "body", {"name": "target_box", "pos": "0.18 0.20 0.0"})
    box_parts = [
        ("box_bottom", "0 0 0.002", "0.055 0.055 0.002", "0.10 0.10 0.10 1.0", "0.6 0.01 0.001"),
        ("box_wall_n", "0.0515 0 0.016", "0.0035 0.055 0.016", "0.16 0.16 0.16 1.0", "0.4 0.01 0.001"),
        ("box_wall_s", "-0.0515 0 0.016", "0.0035 0.055 0.016", "0.16 0.16 0.16 1.0", "0.4 0.01 0.001"),
        ("box_wall_e", "0 -0.0515 0.016", "0.048 0.0035 0.016", "0.16 0.16 0.16 1.0", "0.4 0.01 0.001"),
        ("box_wall_w", "0 0.0515 0.016", "0.048 0.0035 0.016", "0.16 0.16 0.16 1.0", "0.4 0.01 0.001"),
    ]
    for b_name, b_pos, b_size, b_rgba, b_fric in box_parts:
        ET.SubElement(
            box_body,
            "geom",
            {
                "name": b_name,
                "type": "box",
                "pos": b_pos,
                "size": b_size,
                "rgba": b_rgba,
                "friction": b_fric,
                "contype": "1",
                "conaffinity": "1",
                "group": "0",
            },
        )
    ET.SubElement(box_body, "site", {"name": "box_center", "pos": "0 0 0.017", "size": "0.006", "rgba": "0.2 0.7 1.0 0.8"})

    # Robot joint list for actuators
    actuated_joints = []

    # Clean primitive collision geoms on key robot links (group 0) so physics is fast and accurate
    primitive_collisions = {
        "wrist_link": [
            {"name": "col_wrist", "type": "sphere", "pos": "0 -0.03 0.02", "size": "0.035"},
        ],
        "gripper_link": [
            {"name": "col_gripper_palm", "type": "box", "pos": "0.0 -0.005 -0.030", "size": "0.016 0.020 0.022"},
            {
                "name": "col_fixed_jaw",
                "type": "box",
                "pos": "-0.015 0.0 -0.088",
                "size": "0.007 0.008 0.016",
                "friction": "2.5 0.05 0.001",
            },
        ],
        "moving_jaw_so101_v1_link": [
            {
                "name": "col_moving_jaw",
                "type": "box",
                "pos": "-0.006 -0.068 0.019",
                "size": "0.006 0.014 0.008",
                "friction": "2.5 0.05 0.001",
            },
        ],
    }

    def add_link_recursive(parent_xml_el, link_name, body_pos, body_quat, incoming_joint=None):
        link_el = links[link_name]
        body_el = ET.SubElement(
            parent_xml_el,
            "body",
            {"name": link_name, "pos": fmt(body_pos), "quat": fmt(body_quat)},
        )

        # Add joint if this is not the base link
        if incoming_joint is not None and incoming_joint.attrib.get("type") != "fixed":
            j_name = incoming_joint.attrib["name"]
            axis = parse_vec(incoming_joint.find("axis").attrib["xyz"], (0, 0, 1))
            limit_el = incoming_joint.find("limit")
            lower = float(limit_el.attrib["lower"])
            upper = float(limit_el.attrib["upper"])
            ET.SubElement(
                body_el,
                "joint",
                {
                    "name": j_name,
                    "type": "hinge",
                    "axis": fmt(axis),
                    "limited": "true",
                    "range": f"{lower:.6f} {upper:.6f}",
                },
            )
            actuated_joints.append((j_name, lower, upper))

        # Inertial
        inertial_el = link_el.find("inertial")
        if inertial_el is not None:
            mass_val = float(inertial_el.find("mass").attrib["value"])
            if mass_val > 1e-6:
                orig = inertial_el.find("origin")
                i_pos = parse_vec(orig.attrib.get("xyz") if orig is not None else None)
                i_rpy = parse_vec(orig.attrib.get("rpy") if orig is not None else None)
                inertia = inertial_el.find("inertia")
                ixx = max(float(inertia.attrib["ixx"]), 1e-7)
                iyy = max(float(inertia.attrib["iyy"]), 1e-7)
                izz = max(float(inertia.attrib["izz"]), 1e-7)
                ET.SubElement(
                    body_el,
                    "inertial",
                    {
                        "pos": fmt(i_pos),
                        "quat": fmt(rpy_to_mj_quat(i_rpy)),
                        "mass": f"{mass_val:.8g}",
                        "diaginertia": f"{ixx:.8g} {iyy:.8g} {izz:.8g}",
                    },
                )

        # Visual meshes (contype=0, conaffinity=0, group=1)
        for idx, vis_el in enumerate(link_el.findall("visual")):
            orig = vis_el.find("origin")
            v_pos = parse_vec(orig.attrib.get("xyz") if orig is not None else None)
            v_rpy = parse_vec(orig.attrib.get("rpy") if orig is not None else None)
            mesh_el = vis_el.find("geometry/mesh")
            if mesh_el is None:
                continue
            scale_vec = parse_vec(mesh_el.attrib.get("scale"), (1.0, 1.0, 1.0))
            mesh_name = register_mesh(mesh_el.attrib["filename"], scale_vec)
            mat_el = vis_el.find("material")
            mat_attr = f"mat_{mat_el.attrib['name']}" if mat_el is not None and mat_el.attrib["name"] in materials else "mat_3d_printed"
            ET.SubElement(
                body_el,
                "geom",
                {
                    "name": f"vis_{link_name}_{idx}",
                    "type": "mesh",
                    "mesh": mesh_name,
                    "pos": fmt(v_pos),
                    "quat": fmt(rpy_to_mj_quat(v_rpy)),
                    "material": mat_attr,
                    "contype": "0",
                    "conaffinity": "0",
                    "group": "1",
                },
            )

        # Primitive collision geoms (group=0)
        for col_cfg in primitive_collisions.get(link_name, []):
            ET.SubElement(
                body_el,
                "geom",
                {
                    "name": col_cfg["name"],
                    "type": col_cfg["type"],
                    "pos": col_cfg["pos"],
                    "size": col_cfg["size"],
                    "rgba": "0.2 0.8 0.2 0.0",
                    "contype": "1",
                    "conaffinity": "1",
                    "friction": col_cfg.get("friction", "1.2 0.01 0.001"),
                    "group": "0",
                },
            )

        # Add gripper_tip (legacy) and pinch_site (midpoint between jaw pads) on gripper_link
        if link_name == "gripper_link":
            ET.SubElement(
                body_el,
                "site",
                {
                    "name": "gripper_tip",
                    "pos": "-0.0079 -0.015 -0.085",
                    "size": "0.004",
                    "rgba": "0.1 0.95 0.2 0.0",
                },
            )
            ET.SubElement(
                body_el,
                "site",
                {
                    "name": "pinch_site",
                    "pos": "0.0075 0.0 -0.090",
                    "size": "0.005",
                    "rgba": "0.1 0.95 0.2 0.8",
                },
            )

        # Add stereo cameras inside optical frames
        # Rotate 180 deg around Y and -90 deg around Z so MuJoCo camera -Z looks along
        # optical frame +Z, image +X is robot right, and image +Y is forward/up.
        # Place at z=0.028 (just in front of the camera lens STL face at z=0.0263).
        if link_name == "camera_left_optical_frame":
            ET.SubElement(
                body_el,
                "camera",
                {
                    "name": "cam_left",
                    "pos": "0 0 0.028",
                    "quat": "0 0.7071068 -0.7071068 0",
                    "fovy": "58",
                },
            )
        elif link_name == "camera_right_optical_frame":
            ET.SubElement(
                body_el,
                "camera",
                {
                    "name": "cam_right",
                    "pos": "0 0 0.028",
                    "quat": "0 0.7071068 -0.7071068 0",
                    "fovy": "58",
                },
            )

        # Recurse children
        for child_joint in joints_by_parent.get(link_name, []):
            child_name = child_joint.find("child").attrib["link"]
            orig = child_joint.find("origin")
            c_pos = parse_vec(orig.attrib.get("xyz") if orig is not None else None)
            c_rpy = parse_vec(orig.attrib.get("rpy") if orig is not None else None)
            add_link_recursive(body_el, child_name, c_pos, rpy_to_mj_quat(c_rpy), incoming_joint=child_joint)

    add_link_recursive(
        worldbody,
        root_link_name,
        np.array([0.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0, 0.0]),
        incoming_joint=None,
    )

    # Add position actuators
    actuator_el = ET.SubElement(mj, "actuator")
    kp_map = {
        "shoulder_pan": 45.0,
        "shoulder_lift": 45.0,
        "elbow_flex": 45.0,
        "wrist_flex": 25.0,
        "wrist_roll": 25.0,
        "gripper": 35.0,
    }
    force_map = {
        "shoulder_pan": 10.0,
        "shoulder_lift": 10.0,
        "elbow_flex": 10.0,
        "wrist_flex": 6.0,
        "wrist_roll": 6.0,
        "gripper": 8.0,
    }
    for j_name, lower, upper in actuated_joints:
        kp = kp_map.get(j_name, 30.0)
        fmax = force_map.get(j_name, 8.0)
        ET.SubElement(
            actuator_el,
            "position",
            {
                "name": f"act_{j_name}",
                "joint": j_name,
                "kp": f"{kp:.1f}",
                "kv": f"{kp * 0.12:.2f}",
                "ctrllimited": "true",
                "ctrlrange": f"{lower:.6f} {upper:.6f}",
                "forcelimited": "true",
                "forcerange": f"{-fmax:.1f} {fmax:.1f}",
            },
        )

    # Pretty-print XML
    raw_str = ET.tostring(mj, encoding="unicode")
    pretty_str = minidom.parseString(raw_str).toprettyxml(indent="  ")
    OUT_XML_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_XML_PATH.write_text(pretty_str, encoding="utf-8")
    print(f"[SUCCESS] Generated MuJoCo MJCF: {OUT_XML_PATH}")
    print(f"  - Actuated joints ({len(actuated_joints)}): {[j[0] for j in actuated_joints]}")
    print(f"  - Registered unique meshes: {len(registered_meshes)}")


if __name__ == "__main__":
    main()
