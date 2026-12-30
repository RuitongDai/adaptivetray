"""Run with python tests/check_managers.py in the Isaac Sim environment."""

from isaaclab.app import AppLauncher


def check():
    from types import SimpleNamespace

    import torch

    from adaptivetray.managers import AdaptiveTerminationManager, TerminationTermCfg
    from adaptivetray.tasks.agents.ppo_cfg import F4LocomotionPPORunnerCfg, F4PreLocomotionPPORunnerCfg
    from adaptivetray.tasks.agents.distillation_cfg import F4AdapterDistillationRunnerCfg
    from adaptivetray.tasks.envs.steady_tray.distillation_env_cfg import F4SteadyObjectDistillEnvCfg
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
    env.episode_length_buf = torch.zeros(2, dtype=torch.long)
    for _ in range(50):
        assert not mgr.compute().any() and mgr.tracked.all()
        env.episode_length_buf += 1
    assert mgr.reset([0])["Episode_Termination/monitor"] == 1
    env.episode_length_buf[0] = 0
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
    env.scene = {
        "robot": SimpleNamespace(num_bodies=2, find_bodies=lambda *a, **kw: ([1], ["torso_link"])),
        "object_tray_transform": object(), "object_camera_transform": object(), "object": object(),
    }
    teacher = cfg.observations.encoder.combined_object_obs
    assert teacher.params["ang_vel_scale"] == 0.2 and teacher.params["lin_vel_scale"] == 0.5
    term = CombinedObjectObservationsDict(teacher, env)
    assert term.ang_vel_scale == 1.0 and term.lin_vel_scale == 1.0 and term.pos_noise is None
    camera = cfg.observations.student_encoder.camera_object_obs
    assert camera.params["quat_noise_std"] == 0.2
    assert CombinedCameraObjectObservations(camera, env).quat_noise_std == 0.0
    print("PASS managers, arm indices, FiLM and observation parameters", flush=True)


if __name__ == "__main__":
    launcher = AppLauncher(headless=True)
    try:
        check()
    finally:
        launcher.app.close()
