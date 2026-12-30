"""Stage 1: full-body F4 locomotion with an empty tray fixed to both Revo 2 palms."""

import math

import torch
from isaaclab.assets import ArticulationCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from adaptivetray.assets.robots.f4 import F4_FIXED_TRAY_CFG
from adaptivetray.managers import TerminationTermCfg as DoneTerm
from adaptivetray.tasks import mdp

from ..steady_tray.locomotion_env_cfg import (
    EventCfg,
    F4LocomotionEnvCfg,
    RewardsCfg,
    RobotSceneCfg,
    TerminationsCfg,
)
from ..steady_tray.steady_tray_env_cfg import TrayRewardsCfg


@configclass
class FixedTraySceneCfg(RobotSceneCfg):
    """The tray is a robot link. The spawner closes the right-hand constraint before cloning."""

    robot: ArticulationCfg = F4_FIXED_TRAY_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


@configclass
class FixedTrayEventCfg(EventCfg):
    """Keep the locomotion perturbations and reset both arms at the solved grasp pose."""

    tray_holder_friction = None
    random_tray_holder_mass = None

    # The tray surface is reserved for cargo contact in the next stage.
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="(?!tray_link$).*"),
            "static_friction_range": (0.3, 1.0),
            "dynamic_friction_range": (0.3, 1.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )
    random_tray_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="tray_link"),
            "mass_distribution_params": (0.3, 0.7),
            "operation": "abs",
            "recompute_inertia": True,
        },
    )
    # Independent arm perturbations would violate the closed chain on the first step.
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (1.0, 1.0), "velocity_range": (0.0, 0.0)},
    )


@configclass
class FixedTrayRewardsCfg(RewardsCfg):
    """Track velocity while keeping the tray level and damping bounce, roll and pitch."""

    # Reuse the two whole-body terms that do not depend on a separate tray or holder sensors.
    joint_deviation_arms = TrayRewardsCfg().joint_deviation_arms
    torque_penalty = TrayRewardsCfg().torque_penalty

    tray_flat_orientation = RewTerm(
        func=mdp.body_upright_bonus_exp,
        weight=1.0,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="tray_link"), "lambda_exp": 4.0},
    )
    tray_lin_vel_z = RewTerm(
        func=mdp.body_lin_vel_z_exp,
        weight=0.3,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="tray_link"), "lambda_exp": 2.0},
    )
    tray_ang_vel_xy = RewTerm(
        func=mdp.body_ang_vel_xy_exp,
        weight=0.5,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="tray_link"), "lambda_exp": 1.0},
    )
    tray_height = RewTerm(
        func=mdp.body_height_exp,
        weight=0.3,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="tray_link"),
            "sensor_cfg": SceneEntityCfg("height_scanner"),
            "target_height": 1.086,  # Nominal pelvis height 0.873 m + grasp offset 0.213 m.
            "lambda_exp": 10.0,
        },
    )


def _tray_tilt_exceeded(env, asset_cfg: SceneEntityCfg, limit_angle: float) -> torch.Tensor:
    """Compare the tray normal with world up, independently of pelvis tilt and yaw."""
    quat = env.scene[asset_cfg.name].data.body_link_quat_w[:, asset_cfg.body_ids[0]]
    # Isaac Lab uses (w, x, y, z). The z component of the rotated normal is R[2, 2].
    up_z = 1.0 - 2.0 * (quat[:, 1].square() + quat[:, 2].square())
    return up_z < math.cos(limit_angle)


@configclass
class FixedTrayTerminationsCfg(TerminationsCfg):
    """Keep the normal fall criteria and allow recovery from short tray disturbances."""

    tray_tilt = DoneTerm(
        func=_tray_tilt_exceeded,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="tray_link"), "limit_angle": math.radians(45)},
        track_only=True,
        track_only_delay=1.0,
    )


@configclass
class F4FixedTrayLocomotionEnvCfg(F4LocomotionEnvCfg):
    """Preserve the locomotion policy interface, joint order and velocity curriculum."""

    scene: FixedTraySceneCfg = FixedTraySceneCfg(num_envs=4096, env_spacing=2.5, replicate_physics=True)
    events: FixedTrayEventCfg = FixedTrayEventCfg()
    rewards: FixedTrayRewardsCfg = FixedTrayRewardsCfg()
    terminations: FixedTrayTerminationsCfg = FixedTrayTerminationsCfg()

    def __post_init__(self):
        super().__post_init__()
        # Include standing commands so the policy also learns static gravity compensation.
        self.commands.base_velocity.rel_standing_envs = 0.1
        self.rewards.undesired_contacts.params["sensor_cfg"] = SceneEntityCfg(
            "contact_forces", body_names="(?!.*ankle_roll.*).*"
        )


@configclass
class F4FixedTrayLocomotionPlayEnvCfg(F4FixedTrayLocomotionEnvCfg):
    """Replay with the nominal 0.5 kg tray and full command ranges, without pushes."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 12
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 5
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges.copy()
        self.events.random_tray_mass = None
        self.events.push_robot = None
