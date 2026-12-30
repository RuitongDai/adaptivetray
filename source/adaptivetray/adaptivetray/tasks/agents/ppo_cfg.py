# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause
"""PPO settings for F4 locomotion and empty-tray transport."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

from ..envs.steady_tray.locomotion_env_cfg import F4_POLICY_JOINTS


@configclass
class RslRlPpoAlgorithmCurriculumCfg(RslRlPpoAlgorithmCfg):
    upper_body_cur_cfg: dict | None = None


@configclass
class F4LocomotionPPORunnerCfg(RslRlBaseRunnerCfg):
    """Keep the original single-policy schema for the custom runner."""

    class_name = "OnPolicyRunner"
    num_steps_per_env = 24
    max_iterations = 50000
    save_interval = 500
    experiment_name = "f4_locomotion"
    run_name = "full_body"
    clip_actions = 100.0
    empirical_normalization = False
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class F4PreLocomotionPPORunnerCfg(F4LocomotionPPORunnerCfg):
    run_name = "pre_locomotion"
    algorithm = RslRlPpoAlgorithmCurriculumCfg(
        **F4LocomotionPPORunnerCfg().algorithm.to_dict(),
        upper_body_cur_cfg={
            "coeff": 1.0,
            "joint_indices": [
                i for i, name in enumerate(F4_POLICY_JOINTS)
                if any(part in name for part in ("shoulder", "elbow", "wrist"))
            ],
            "use_curriculum": False,
            "curriculum_threshold": 1.0,
        },
    )


@configclass
class F4SteadyTrayPPORunnerCfg(F4LocomotionPPORunnerCfg):
    run_name = "steady_tray"


@configclass
class F4FixedTrayLocomotionPPORunnerCfg(F4LocomotionPPORunnerCfg):
    """Use full-body PPO with a dedicated run name for the fixed-tray policy."""

    run_name = "fixed_tray_locomotion"
