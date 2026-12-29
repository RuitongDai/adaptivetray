"""生成 F4 + Revo 2 可动模型、双臂初始角度（弧度）和两份静态持盘预览。

可动模型的托盘固定在左手，右手闭环需在仿真中单独建立。
"""

import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


BASE_DIR = Path(__file__).resolve().parent
URDF_DIR = BASE_DIR / "urdf"
F4_URDF = BASE_DIR.parent / "F4" / "F4_fixed_tray.urdf"
F4_MODEL = F4_URDF.with_name("F4_revo2_tray.urdf")
OUTPUT_FILE = URDF_DIR / "revo2_fixed_grasp.urdf"
F4_PREVIEW = URDF_DIR / "f4_revo2_fixed_grasp.urdf"

# 针对 18 mm 厚平板的侧托握姿（度）。掌心内倾后，小指一侧需要弯曲更多。
LEFT_GRASP_ANGLES = {
    "thumb_metacarpal": 56,
    "thumb_proximal": 44.7,
    "index_proximal": 0.78,
    "middle_proximal": 8.58,
    "ring_proximal": 15.94,
    "pinky_proximal": 28.26,
}
RIGHT_GRASP_ANGLES = {**LEFT_GRASP_ANGLES, "thumb_proximal": 45.75}

# 水平托盘中心相对 pelvis 的位置（米），X 向前，Y 向左，Z 向上。
TRAY_XYZ = (0.340, 0.0, 0.213)

# 左右手根分别在侧边外 33 mm，四指斜向前伸到盘心前后。
HAND_X = -0.098
HAND_Y = 0.209
HAND_Z = -0.02541
INWARD_DEG = 33  # 从正前方朝盘心内收
PALM_ROLL_DEG = 28  # 拇指侧抬高，掌心朝上并向内倾斜
PALM_PITCH_DEG = 9  # 手掌纵轴向下倾斜，指尖向上弯曲

# 建模假设：在 F4 原手的 16 mm 安装偏移上增加 14 mm，避开腕壳。
# 实机安装时需按转接件测量值和法兰朝向校准。
MOUNT_EXTENSION = 0.014
ARM_JOINTS = (
    "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
    "wrist_roll", "wrist_yaw", "wrist_pitch",
)


def pose(xyz, rotation: Rotation) -> np.ndarray:
    transform = np.eye(4)
    transform[:3, :3] = rotation.as_matrix()
    transform[:3, 3] = xyz
    return transform


def joint_origin(joint: ET.Element) -> np.ndarray:
    origin = joint.find("origin")
    xyz = np.fromstring(origin.attrib["xyz"], sep=" ")
    rpy = np.fromstring(origin.attrib["rpy"], sep=" ")
    return pose(xyz, Rotation.from_euler("xyz", rpy))


def set_origin(joint: ET.Element, transform: np.ndarray) -> None:
    origin = joint.find("origin")
    rpy = Rotation.from_matrix(transform[:3, :3]).as_euler("xyz")
    origin.set("xyz", " ".join(f"{v:.10f}" for v in transform[:3, 3]))
    origin.set("rpy", " ".join(f"{v:.10f}" for v in rpy))


def set_hand_target(mount: ET.Element, sign: int) -> None:
    # 掌心朝上、手指朝前时，Revo 2 的 +X 对应上方，+Z 对应前方。
    neutral = Rotation.from_matrix([[0, 0, 1], [0, -1, 0], [1, 0, 0]])
    tilt = Rotation.from_euler(
        "xyz", [sign * PALM_ROLL_DEG, PALM_PITCH_DEG, -sign * INWARD_DEG], degrees=True
    )
    set_origin(mount, pose((HAND_X, sign * HAND_Y, HAND_Z), tilt * neutral))


def solve_arm(f4: ET.Element, side: str, sign: int, target: np.ndarray) -> dict[str, float]:
    """从 pelvis 经静止的腰部、七个手臂关节和手腕法兰，求解手掌根部目标。"""
    joints = {j.get("name"): j for j in f4.findall("joint")}
    torso = joint_origin(joints["waist_roll_joint"]) @ joint_origin(joints["waist_yaw_joint"])
    arm = [joints[f"{side}_{part}_joint"] for part in ARM_JOINTS]
    origins = [joint_origin(j) for j in arm]
    axes = np.array([np.fromstring(j.find("axis").attrib["xyz"], sep=" ") for j in arm])
    lower, upper = np.array([[float(j.find("limit").attrib[k]) for k in ("lower", "upper")] for j in arm]).T
    mount = joint_origin(joints[f"{side}_hand_joint"])

    def forward(q):
        transform = torso
        for origin, rot in zip(origins, Rotation.from_rotvec(axes * q[:, None]).as_matrix()):
            transform = transform @ origin
            transform[:3, :3] = transform[:3, :3] @ rot
        return transform @ mount

    def error(q):
        actual = forward(q)
        delta = Rotation.from_matrix(target[:3, :3].T @ actual[:3, :3]).as_rotvec()
        return actual[:3, 3] - target[:3, 3], delta

    # 侧托需要肘部适度外展，让前臂承担一部分内收，避免腕部顶到限位。
    rest = np.deg2rad([8, 25 * sign, -5 * sign, -8, -84 * sign, -8 * sign, 18])
    scale = np.deg2rad([30, 7, 25, 30, 15, 15, 8])

    def residual(q):
        position, rotation = error(q)
        return np.r_[position / 0.0001, rotation / 0.0005, (q - rest) / scale]

    result = least_squares(residual, rest, bounds=(lower, upper))
    position, rotation = error(result.x)
    mm = np.linalg.norm(position) * 1000
    deg = np.rad2deg(np.linalg.norm(rotation))
    if not result.success or mm > 0.1 or deg > 0.05:
        raise ValueError(f"{side} 臂未能对准手掌（{mm:.3f} mm，{deg:.3f}°），请调整托盘位置或手掌姿态")
    margin = np.rad2deg(np.minimum(result.x - lower, upper - result.x).min())
    print(f"{side} 臂关节角（度）{np.rad2deg(result.x).round(2)}，最小限位余量 {margin:.2f}°")
    return {j.attrib["name"]: angle for j, angle in zip(arm, result.x)}


def fix_finger_joints(hand: ET.Element, side: str, angles: dict[str, float]) -> None:
    """把每个手指在给定角度的局部旋转合并到对应关节的零位。"""
    q = {f"{side}_{name}_joint": np.deg2rad(deg) for name, deg in angles.items()}
    for joint in hand.findall("joint"):
        name = joint.attrib["name"]
        if joint.get("type") == "revolute":
            mimic = joint.find("mimic")
            if mimic is None:
                angle = q[name]
            else:
                source = q[mimic.attrib["joint"]]
                angle = source * float(mimic.get("multiplier", "1")) + float(mimic.get("offset", "0"))

            limit = joint.find("limit")
            lower, upper = float(limit.attrib["lower"]), float(limit.attrib["upper"])
            if not lower <= angle <= upper:
                raise ValueError(f"{name} 的角度 {angle:.5f} rad 超出范围 [{lower}, {upper}]")

            origin = joint.find("origin")
            rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
            axis = np.fromstring(joint.find("axis").attrib["xyz"], sep=" ")
            axis /= np.linalg.norm(axis)
            # 旋转轴在关节局部坐标系中，先保留安装姿态，再右乘屈伸旋转。
            rotation = Rotation.from_euler("xyz", rpy) * Rotation.from_rotvec(axis * angle)
            origin.set("rpy", " ".join(f"{v:.10f}" for v in rotation.as_euler("xyz")))
            joint.set("type", "fixed")
        elif joint.get("type") != "fixed":
            raise ValueError(f"{name} 的关节类型不支持固定握姿预览")

        # 原模型的固定指尖关节也带有冗余的零向量 axis。
        for tag in ("axis", "limit", "mimic", "dynamics"):
            element = joint.find(tag)
            if element is not None:
                joint.remove(element)


def freeze_body(f4: ET.Element, arm_angles: dict[str, float]) -> None:
    """把求解出的姿态写入预览副本，腿部沿用 F4_CFG 的初始角度。"""
    angles = dict(arm_angles)
    for side in ("left", "right"):
        angles[f"{side}_hip_pitch_joint"] = -0.1
        angles[f"{side}_knee_joint"] = 0.2
        angles[f"{side}_ankle_pitch_joint"] = -0.1
    for joint in f4.findall("joint[@type='revolute']"):
        axis = np.fromstring(joint.find("axis").attrib["xyz"], sep=" ")
        angle = angles.get(joint.attrib["name"], 0.0)
        set_origin(joint, joint_origin(joint) @ pose(np.zeros(3), Rotation.from_rotvec(axis * angle)))
        joint.set("type", "fixed")
        for tag in ("axis", "limit", "dynamics"):
            if joint.find(tag) is not None:
                joint.remove(joint.find(tag))


def save(robot: ET.Element, output: Path) -> None:
    for i, material in enumerate(robot.iter("material")):
        if not material.get("name"):
            material.set("name", f"hand_material_{i}")
    for mesh in robot.iter("mesh"):
        path = output.parent / mesh.attrib["filename"]
        if not path.is_file():
            raise FileNotFoundError(f"找不到网格文件 {path}")

    ET.indent(robot, space="  ")
    output.write_bytes(ET.tostring(robot, encoding="utf-8", xml_declaration=True))
    print(f"已生成 {output}")
    fixed = len(robot.findall("joint[@type='fixed']"))
    revolute = len(robot.findall("joint[@type='revolute']"))
    print(f"共 {len(robot.findall('link'))} 个连杆，{fixed} 个固定关节，{revolute} 个旋转关节")


def export_f4_model(f4: ET.Element, left_mount: ET.Element, angles: dict[str, float]) -> None:
    """在冻结身体前导出可动模型，保留原始关节零位、轴和限位。"""
    robot = ET.fromstring(ET.tostring(f4))
    robot.set("name", F4_MODEL.stem)
    movable = robot.findall("joint[@type='revolute']")
    if len(movable) != 28:
        raise ValueError(f"F4 应保留 28 个旋转关节，实际为 {len(movable)}")

    # 空的指尖坐标系在 PhysX 中会各引入 1 kg。只从可动模型去掉这些固定叶节点，
    # 保留带质量和碰撞几何的 distal、touch 连杆以及预览模型中的所有坐标系。
    parents = {joint.find("parent").get("link") for joint in robot.findall("joint")}
    for joint in robot.findall("joint[@type='fixed']"):
        name = joint.find("child").attrib["link"]
        if name.endswith("_tip_link") and name not in parents:
            link = robot.find(f"link[@name='{name}']")
            if link is not None and len(link) == 0:
                robot.remove(joint)
                robot.remove(link)

    # 手部预览给出托盘到左掌的变换。这里父子关系反向，需要对完整位姿求逆。
    tray_joint = robot.find("joint[@name='left_hand_tray_joint']")
    tray_joint.find("parent").set("link", "left_hand_base_link")
    set_origin(tray_joint, np.linalg.inv(joint_origin(left_mount)))

    # 装配时所有网格路径都相对于 revo2/urdf，导出时转为相对于 F4 的路径。
    for mesh in robot.iter("mesh"):
        path = URDF_DIR / mesh.attrib["filename"]
        mesh.set("filename", Path(os.path.relpath(path, F4_MODEL.parent)).as_posix())

    joint_file = F4_MODEL.with_suffix(".json")
    joint_json = json.dumps(angles, indent=2, allow_nan=False)
    save(robot, F4_MODEL)
    joint_file.write_text(joint_json + "\n", encoding="utf-8")
    print(f"已生成双臂初始角度（弧度）{joint_file}")


def main() -> None:
    f4 = ET.parse(F4_URDF).getroot()
    f4.set("name", "f4_revo2_fixed_grasp")
    tray = f4.find("link[@name='tray_link']")
    if tray is None:
        raise ValueError(f"{F4_URDF} 中未找到 tray_link")
    preview = ET.Element("robot", name="revo2_fixed_grasp")
    preview.append(tray)
    for mesh in f4.iter("mesh"):
        mesh.set("filename", f"../../F4/{mesh.attrib['filename']}")

    tray_pose = pose(TRAY_XYZ, Rotation.identity())
    angles = {}
    print("关节顺序", *ARM_JOINTS)
    for side, sign, grasp in [("left", 1, LEFT_GRASP_ANGLES), ("right", -1, RIGHT_GRASP_ANGLES)]:
        hand = ET.parse(URDF_DIR / f"revo2_{side}.urdf").getroot()
        fix_finger_joints(hand, side, grasp)
        mount = hand.find(f"joint[@name='{side}_hand_base_joint']")
        mount.find("parent").set("link", "tray_link")
        set_hand_target(mount, sign)
        hand.remove(hand.find("link[@name='world']"))
        preview.extend(list(hand))

        # 转接变换同时用于逆运动学和整机模型，避免求解与实际装配不一致。
        adapter = pose(
            (MOUNT_EXTENSION, 0, 0),
            Rotation.from_euler("xyz", [-90 * sign, 0, -90 * sign], degrees=True),
        )
        target = tray_pose @ joint_origin(mount) @ np.linalg.inv(adapter)
        angles.update(solve_arm(f4, side, sign, target))
        wrist = f4.find(f"joint[@name='{side}_hand_joint']")
        set_origin(wrist, joint_origin(wrist) @ adapter)
        wrist.find("child").set("link", f"{side}_hand_base_link")
        f4.remove(f4.find(f"link[@name='{side}_hand_link']"))
        hand.remove(mount)
        f4.extend(list(hand))

    export_f4_model(f4, preview.find("joint[@name='left_hand_base_joint']"), angles)

    # 预览中托盘固定在 pelvis 下，双手各自通过真实手臂连接，避免形成闭环。
    tray_joint = f4.find("joint[@name='left_hand_tray_joint']")
    tray_joint.set("name", "preview_tray_joint")
    tray_joint.find("parent").set("link", "pelvis")
    set_origin(tray_joint, tray_pose)
    freeze_body(f4, angles)
    save(f4, F4_PREVIEW)
    save(preview, OUTPUT_FILE)


if __name__ == "__main__":
    main()
