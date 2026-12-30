"""F4 stage 2: SteadyTray single-object teacher on the fixed two-hand tray."""

import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensorCfg, FrameTransformerCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse

from .locomotion_env_cfg import (
    F4FixedTrayLocomotionEnvCfg,
    FixedTrayEventCfg,
    FixedTrayRewardsCfg,
    FixedTraySceneCfg,
    FixedTrayTerminationsCfg,
)
from ..steady_tray.locomotion_env_cfg import F4_POLICY_JOINTS
from ..steady_tray.steady_object_env_cfg import (
    ObjectCommandCfg,
    ObjectCurriculumCfg,
    ObjectEventCfg,
    ObjectObservationsCfg,
    ObjectRewardsCfg,
    ObjectTerminationsCfg,
    ObjectTerminationsPlayCfg,
)


@configclass
class FixedTrayObjectSceneCfg(FixedTraySceneCfg):
    """Keep the baseline cylinder and sensor frames on the fixed tray link."""

    object: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=sim_utils.CylinderCfg(
            radius=0.03,
            height=0.10,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.002),
            activate_contact_sensors=True,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(),
    )

    object_contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        track_air_time=True,
        history_length=10,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Robot/tray_link"],
    )

    object_tray_transform: FrameTransformerCfg = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/tray_link",
        target_frames=[
            FrameTransformerCfg.FrameCfg(prim_path="{ENV_REGEX_NS}/Object", name="object"),
        ],
    )

    robot_transform: FrameTransformerCfg = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link",
        target_frames=[
            FrameTransformerCfg.FrameCfg(prim_path="{ENV_REGEX_NS}/Robot/tray_link", name="tray"),
            FrameTransformerCfg.FrameCfg(prim_path="{ENV_REGEX_NS}/Object", name="object"),
        ],
    )


# Select only events applicable to the fixed tray. Robot and arm resets come
# from stage 1 and run before placement of the cylinder.
_OBJECT_EVENTS = ObjectEventCfg()


@configclass
class FixedTrayObjectEventCfg(FixedTrayEventCfg):
    random_tray_friction = _OBJECT_EVENTS.random_tray_friction
    random_object_scale = _OBJECT_EVENTS.random_object_scale
    random_object_friction = _OBJECT_EVENTS.random_object_friction
    random_object_mass = _OBJECT_EVENTS.random_object_mass
    random_object_com = _OBJECT_EVENTS.random_object_com
    reset_object_pos = _OBJECT_EVENTS.reset_object_pos
    push_object = _OBJECT_EVENTS.push_object

    def __post_init__(self):
        self.random_tray_friction.params["asset_cfg"] = SceneEntityCfg("robot", body_names="tray_link")
        self.reset_object_pos.params["base_asset_cfg"] = SceneEntityCfg("robot", body_names="tray_link")


def _tray_projected_gravity(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Project gravity into the tray frame instead of the articulation root."""
    data = env.scene[asset_cfg.name].data
    return quat_apply_inverse(data.body_link_quat_w[:, asset_cfg.body_ids[0]], data.GRAVITY_VEC_W)


@configclass
class FixedTrayObjectObservationsCfg(ObjectObservationsCfg):
    """Preserve the original encoder order, delay buffer and torso-relative object velocities."""

    def __post_init__(self):
        for group in (self.encoder, self.critic):
            group.tray_projected_gravity.func = _tray_projected_gravity
            group.tray_projected_gravity.params["asset_cfg"] = SceneEntityCfg("robot", body_names="tray_link")

        for term in (self.critic.tray_ang_vel_rel, self.critic.tray_lin_vel_rel):
            term.params["target_asset_cfg"] = SceneEntityCfg("robot", body_names="tray_link")
        # The fixed grasp has no separate tray holders or holder contact sensor.
        self.critic.tray_holder_contact_forces = None


@configclass
class FixedTrayObjectRewardsCfg(FixedTrayRewardsCfg):
    """Follow the single-object task's switch from tray velocity to cargo rewards."""

    tray_lin_vel_z = None
    tray_ang_vel_xy = None
    object_contact = ObjectRewardsCfg().object_contact
    upright_object = ObjectRewardsCfg().upright_object


@configclass
class FixedTrayObjectTerminationsCfg(FixedTrayTerminationsCfg):
    object_fallen = ObjectTerminationsCfg().object_fallen
    object_bad_orientation = ObjectTerminationsCfg().object_bad_orientation


@configclass
class FixedTrayObjectTerminationsPlayCfg(FixedTrayObjectTerminationsCfg):
    """Match the baseline's track-only playback criteria for the robot and cargo."""

    base_height = ObjectTerminationsPlayCfg().base_height
    bad_orientation = ObjectTerminationsPlayCfg().bad_orientation
    object_fallen = ObjectTerminationsPlayCfg().object_fallen
    object_bad_orientation = ObjectTerminationsPlayCfg().object_bad_orientation
    tray_tilt = FixedTrayTerminationsCfg().tray_tilt.replace(track_only_delay=0.0)


@configclass
class F4FixedTrayObjectEnvCfg(F4FixedTrayLocomotionEnvCfg):
    """Train the teacher using the stage-1 actor interface and original object commands."""

    # The prestartup cylinder scales are independent across environments.
    scene: FixedTrayObjectSceneCfg = FixedTrayObjectSceneCfg(num_envs=4096, env_spacing=2.5, replicate_physics=False)
    events: FixedTrayObjectEventCfg = FixedTrayObjectEventCfg()
    observations: FixedTrayObjectObservationsCfg = FixedTrayObjectObservationsCfg()
    rewards: FixedTrayObjectRewardsCfg = FixedTrayObjectRewardsCfg()
    terminations: FixedTrayObjectTerminationsCfg = FixedTrayObjectTerminationsCfg()
    commands: ObjectCommandCfg = ObjectCommandCfg()
    curriculum: ObjectCurriculumCfg = ObjectCurriculumCfg()

    def __post_init__(self):
        # Stage 1 overrides the standing fraction. Keep the object command's own setting.
        standing_fraction = self.commands.base_velocity.rel_standing_envs
        super().__post_init__()
        self.commands.base_velocity.rel_standing_envs = standing_fraction
        # Normal cylinder support loads must not count as undesired robot contacts.
        self.rewards.undesired_contacts.params["sensor_cfg"] = SceneEntityCfg(
            "contact_forces", body_names="(?!.*(ankle_roll|tray_link).*).*"
        )
        encoder = self.observations.encoder
        for term in (encoder.joint_pos_rel, encoder.joint_vel_rel):
            term.params["asset_cfg"] = SceneEntityCfg(
                "robot", joint_names=list(F4_POLICY_JOINTS), preserve_order=True
            )


@configclass
class F4FixedTrayObjectPlayEnvCfg(F4FixedTrayObjectEnvCfg):
    """Keep object randomization, pushes and command ranges during playback."""

    terminations: FixedTrayObjectTerminationsPlayCfg = FixedTrayObjectTerminationsPlayCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 12
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 5
