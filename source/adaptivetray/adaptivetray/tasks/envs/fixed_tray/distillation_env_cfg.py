"""Distill the fixed-tray teacher using object poses in the F4 D435 link frame."""

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.utils import configclass

from ..steady_tray.distillation_env_cfg import F4DistillObservationsCfg, F4DistillSceneCfg
from .object_env_cfg import (
    F4FixedTrayObjectEnvCfg,
    FixedTrayObjectObservationsCfg,
    FixedTrayObjectSceneCfg,
    FixedTrayObjectTerminationsPlayCfg,
)
from ..steady_tray.locomotion_env_cfg import F4_POLICY_JOINTS


@configclass
class FixedTrayDistillationSceneCfg(FixedTrayObjectSceneCfg):
    """The URDF already defines the mount transform from torso_link to d435_link."""

    object_camera_transform: FrameTransformerCfg = F4DistillSceneCfg().object_camera_transform


@configclass
class FixedTrayDistillationObservationsCfg(FixedTrayObjectObservationsCfg):
    """Keep the fixed-tray teacher and add the original 93 + 7 student features."""

    student_encoder: F4DistillObservationsCfg.StudentEncoderCfg = F4DistillObservationsCfg.StudentEncoderCfg()


@configclass
class F4FixedTrayDistillationEnvCfg(F4FixedTrayObjectEnvCfg):
    """Keep the teacher's physics, reset, command, reward and termination settings."""

    scene: FixedTrayDistillationSceneCfg = FixedTrayDistillationSceneCfg(
        num_envs=4096, env_spacing=2.5, replicate_physics=False
    )
    observations: FixedTrayDistillationObservationsCfg = FixedTrayDistillationObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        student = self.observations.student_encoder
        for term in (student.joint_pos_rel, student.joint_vel_rel):
            term.params["asset_cfg"] = SceneEntityCfg(
                "robot", joint_names=list(F4_POLICY_JOINTS), preserve_order=True
            )


@configclass
class F4FixedTrayDistillationPlayEnvCfg(F4FixedTrayDistillationEnvCfg):
    """Evaluate teacher and student with the fixed-tray playback criteria."""

    terminations: FixedTrayObjectTerminationsPlayCfg = FixedTrayObjectTerminationsPlayCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 12
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 5
