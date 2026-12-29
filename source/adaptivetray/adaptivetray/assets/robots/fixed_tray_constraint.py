"""Close the F4 Revo 2 grasp after URDF import and before cloning the robot."""

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import isaaclab.sim as sim_utils
import numpy as np
from pxr import Gf, Usd, UsdPhysics
from scipy.spatial.transform import Rotation

_GRASP = Path(__file__).resolve().parents[1] / "models/revo2/urdf/revo2_fixed_grasp.urdf"
_HAND_PREFIXES = tuple(
    f"{side}_{part}_"
    for side in ("left", "right")
    for part in ("hand", "thumb", "index", "middle", "ring", "pinky")
)


def _origin(joint: ET.Element) -> tuple[np.ndarray, Rotation]:
    origin = joint.find("origin")
    xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
    rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
    if xyz.shape != (3,) or rpy.shape != (3,) or not np.isfinite([xyz, rpy]).all():
        raise ValueError(f"Invalid joint origin for {joint.get('name')}")
    return xyz, Rotation.from_euler("xyz", rpy)


def get_right_hand_anchor():
    """Return the right palm pose in the tray frame in metres and (w, x, y, z)."""
    joint = ET.parse(_GRASP).find("joint[@name='right_hand_base_joint']")
    if (joint is None or joint.find("parent[@link='tray_link']") is None
            or joint.find("child[@link='right_hand_base_link']") is None or joint.find("origin") is None):
        raise ValueError(f"Missing tray-to-right-palm transform in {_GRASP}")
    xyz, rotation = _origin(joint)
    x, y, z, w = rotation.as_quat().tolist()
    return xyz.tolist(), (w, x, y, z)


def _body(robot: Usd.Prim, name: str) -> Usd.Prim:
    link = robot.GetChild(name)
    if not link or not link.HasAPI(UsdPhysics.RigidBodyAPI):
        raise ValueError(f"Expected rigid body {robot.GetPath()}/{name}. Keep merge_fixed_joints=False.")
    return link


def _pose_arms(robot: Usd.Prim, urdf: Path):
    """Align the USD bodies before PhysX builds the loop, ahead of Isaac Lab's first reset."""
    angles = json.loads(urdf.with_suffix(".json").read_text(encoding="utf-8"))
    children = {}
    for joint in ET.parse(urdf).iter("joint"):
        children.setdefault(joint.find("parent").get("link"), []).append(joint)

    # The importer places all rigid links directly under Robot. Accumulate joint
    # transforms in this frame, starting at the torso with the waist at zero.
    torso = _body(robot, "torso_link")
    pos = np.array(torso.GetAttribute("xformOp:translate").Get())
    quat = torso.GetAttribute("xformOp:orient").Get()
    rot = Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()])
    stack = [("torso_link", pos, rot)]
    while stack:
        parent, pos, rot = stack.pop()
        for joint in children.get(parent, ()):
            name = joint.find("child").get("link")
            offset, local_rot = _origin(joint)
            if joint.get("type") == "revolute":
                axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
                local_rot *= Rotation.from_rotvec(axis * angles[joint.get("name")])
            link_pos = pos + rot.apply(offset)
            link_rot = rot * local_rot
            link = _body(robot, name)
            x, y, z, w = link_rot.as_quat().tolist()
            link.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*link_pos.tolist()))
            link.GetAttribute("xformOp:orient").Set(Gf.Quatd(w, x, y, z))
            stack.append((name, link_pos, link_rot))


def create_right_hand_constraint(robot_prim: Usd.Prim) -> UsdPhysics.FixedJoint:
    """Anchor the joint at the right palm. The URDF already attaches the tray to the left palm."""
    hand = _body(robot_prim, "right_hand_base_link")
    tray = _body(robot_prim, "tray_link")
    xyz, quat = get_right_hand_anchor()
    path = robot_prim.GetPath().AppendChild("right_tray_closure")
    joint = UsdPhysics.FixedJoint.Define(robot_prim.GetStage(), path)
    joint.CreateBody0Rel().SetTargets([hand.GetPath()])
    joint.CreateBody1Rel().SetTargets([tray.GetPath()])
    joint.CreateLocalPos0Attr(Gf.Vec3f(0.0))
    joint.CreateLocalRot0Attr(Gf.Quatf(1.0))
    joint.CreateLocalPos1Attr(Gf.Vec3f(*xyz))
    joint.CreateLocalRot1Attr(Gf.Quatf(*quat))
    # PhysX solves this single edge outside the reduced-coordinate joint tree.
    joint.CreateExcludeFromArticulationAttr(True)
    joint.CreateCollisionEnabledAttr(False)
    return joint


def filter_hand_tray_collisions(robot_prim: Usd.Prim):
    """Disable only hand-to-tray contact, preserving contacts with cargo and the rest of the robot."""
    tray = _body(robot_prim, "tray_link")
    pairs = UsdPhysics.FilteredPairsAPI.Apply(tray).CreateFilteredPairsRel()
    for link in robot_prim.GetChildren():
        if link.GetName().startswith(_HAND_PREFIXES) and link.HasAPI(UsdPhysics.RigidBodyAPI):
            pairs.AddTarget(link.GetPath())


@sim_utils.clone
def spawn_fixed_tray_robot(prim_path, cfg, translation=None, orientation=None, **kwargs) -> Usd.Prim:
    """Spawn one fully constrained robot before Isaac Lab replicates it across environments."""
    if cfg.merge_fixed_joints:
        raise ValueError("The F4 grasp requires merge_fixed_joints=False")
    # The outer clone decorator handles contact sensors and labels for the finished robot.
    source = cfg.replace(activate_contact_sensors=False, semantic_tags=None)
    robot = sim_utils.spawn_from_urdf(prim_path, source, translation, orientation, **kwargs)
    _pose_arms(robot, Path(cfg.asset_path))
    create_right_hand_constraint(robot)
    filter_hand_tray_collisions(robot)
    return robot
