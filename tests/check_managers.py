"""Run with python tests/check_managers.py in the Isaac Sim environment."""

from isaaclab.app import AppLauncher


def check():
    from types import SimpleNamespace

    import torch

    from adaptivetray.managers import AdaptiveTerminationManager, TerminationTermCfg
    from adaptivetray.tasks.agents.ppo_cfg import F4LocomotionPPORunnerCfg, F4PreLocomotionPPORunnerCfg
    from adaptivetray.tasks.agents.distillation_cfg import F4AdapterDistillationRunnerCfg
    from adaptivetray.tasks.envs.distillation_env_cfg import F4SteadyObjectDistillEnvCfg
    from adaptivetray.tasks.mdp import CombinedCameraObjectObservations, CombinedObjectObservationsDict

    env = SimpleNamespace(num_envs=2, device="cpu", sim=SimpleNamespace(is_playing=lambda: True), step_dt=0.02)
    env.failed = torch.tensor([True, True])
    env.fall = torch.tensor([False, False])
    cfg = {
        "monitor": TerminationTermCfg(func=lambda env: env.failed, track_only=True),
        "object": TerminationTermCfg(func=lambda env: env.failed, track_only=True, track_only_delay=1.0),
        "robot": TerminationTermCfg(func=lambda env: env.fall),
    }
    mgr = AdaptiveTerminationManager(cfg, env)
    for _ in range(50):
        assert not mgr.compute().any() and mgr.tracked.all()
    mgr.reset([0])
    assert mgr.compute().tolist() == [False, True]
    assert mgr.time_outs.tolist() == [False, True] and not mgr.terminated.any()
    env.failed[:] = False
    assert not mgr.compute().any()
    env.failed[:] = True
    env.fall[0] = True
    assert mgr.compute().tolist() == [True, False] and not mgr.time_outs.any()
    assert mgr.terminated.tolist() == [True, False]
    assert len(F4PreLocomotionPPORunnerCfg().algorithm.upper_body_cur_cfg["joint_indices"]) == 14
    assert not getattr(F4LocomotionPPORunnerCfg().algorithm, "upper_body_cur_cfg", None)
    assert F4AdapterDistillationRunnerCfg().policy.adapter_type == "film"
    cfg = F4SteadyObjectDistillEnvCfg()
    # Provide pre-resolved placeholders to check the constructor without a scene.
    teacher = cfg.observations.encoder.combined_object_obs
    teacher.params.update(object_sensor_cfg=object(), object_asset_cfg=object(), robot_torso_cfg=object())
    term = CombinedObjectObservationsDict(teacher, env)
    assert term.ang_vel_scale == 0.2 and term.lin_vel_scale == 0.5 and term.pos_noise is not None
    camera = cfg.observations.student_encoder.camera_object_obs
    assert CombinedCameraObjectObservations(camera, env).quat_noise_std == 0.2
    print("PASS managers, arm indices, FiLM and observation parameters", flush=True)


if __name__ == "__main__":
    launcher = AppLauncher(headless=True)
    try:
        check()
    finally:
        launcher.app.close()
