"""Lazy registration keeps task discovery independent of a running Kit app."""

import gymnasium as gym

_TASKS = (
    ("Pre-Locomotion", "locomotion", "F4Locomotion", "ppo", "F4PreLocomotionPPORunnerCfg"),
    ("Locomotion", "locomotion", "F4Locomotion", "ppo", "F4LocomotionPPORunnerCfg"),
    ("Steady-Tray", "steady_tray", "F4SteadyTray", "ppo", "F4SteadyTrayPPORunnerCfg"),
    ("Fixed-Tray-Locomotion", "fixed_tray_locomotion", "F4FixedTrayLocomotion", "ppo", "F4FixedTrayLocomotionPPORunnerCfg"),
    ("Fixed-Tray-Object", "fixed_tray_object", "F4FixedTrayObject", "adapter", "F4FixedTrayObjectRunnerCfg"),
    ("Fixed-Tray-Distillation", "fixed_tray_distillation", "F4FixedTrayDistillation",
     "distillation", "F4FixedTrayDistillationRunnerCfg"),
    ("Steady-Object", "steady_object", "F4SteadyObject", "adapter", "F4AdapterSteadyObjectRunnerCfg"),
    ("Distillation", "distillation", "F4SteadyObjectDistill", "distillation", "F4AdapterDistillationRunnerCfg"),
)
TASK_IDS = tuple(f"AdaptiveTray-F4-{row[0]}-v0" for row in _TASKS)

for task_id, (_, module, cfg, agent_module, agent_cfg) in zip(TASK_IDS, _TASKS):
    gym.register(
        id=task_id,
        entry_point="adaptivetray.envs:AdaptiveTrayRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.{module}_env_cfg:{cfg}EnvCfg",
            "play_env_cfg_entry_point": f"{__name__}.{module}_env_cfg:{cfg}PlayEnvCfg",
            "rsl_rl_cfg_entry_point": f"adaptivetray.tasks.agents.{agent_module}_cfg:{agent_cfg}",
        },
    )
