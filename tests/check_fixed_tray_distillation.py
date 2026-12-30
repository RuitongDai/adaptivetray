"""Check student camera observations with python tests/check_fixed_tray_distillation.py."""

import traceback

from isaaclab.app import AppLauncher


def check():
    import gymnasium as gym
    import torch
    from isaaclab.utils.math import quat_apply, subtract_frame_transforms
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    from adaptivetray.tasks.envs.steady_tray.locomotion_env_cfg import F4_POLICY_JOINTS

    task = "AdaptiveTray-F4-Fixed-Tray-Distillation-v0"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    agent = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    assert agent.run_name == "fixed_tray_student"
    assert agent.policy.class_name == "AdaptedStudentTeacher"
    assert agent.algorithm.class_name == "Distillation"
    cfg.scene.num_envs = 4
    cfg.sim.device = "cpu"
    cfg.seed = 42
    env = gym.make(task, cfg=cfg).unwrapped
    try:
        obs, _ = env.reset()
        assert obs["policy"].shape == (4, 465) and obs["critic"].shape == (4, 600)
        assert obs["encoder"].shape == (4, 32, 114)
        assert obs["student_encoder"].shape == (4, 32, 100)
        assert env.action_manager.total_action_dim == 28
        robot, cargo = env.scene["robot"], env.scene["object"]
        camera = robot.body_names.index("d435_link")
        groups = env.observation_manager.cfg
        for group in (groups.encoder, groups.student_encoder):
            for term in (group.joint_pos_rel, group.joint_vel_rel):
                ids = term.params["asset_cfg"].joint_ids
                names = robot.joint_names[ids] if isinstance(ids, slice) else [robot.joint_names[i] for i in ids]
                assert tuple(names) == F4_POLICY_JOINTS

        def check_reset_pose(obs, ids):
            # Only reset environments have a fresh history despite the simulated camera delay.
            offset = torch.zeros_like(cargo.data.root_link_pos_w)
            offset[:, 2] = 0.5 * cargo.cfg.spawn.height * cargo.cylinder_scales[:, 1]
            top = cargo.data.root_link_pos_w + quat_apply(cargo.data.root_link_quat_w, offset)
            pos, quat = subtract_frame_transforms(
                robot.data.body_link_pos_w[:, camera], robot.data.body_link_quat_w[:, camera],
                top, cargo.data.root_link_quat_w,
            )
            pose = obs["student_encoder"][ids, -1, -7:]
            torch.testing.assert_close(pose[:, :3], pos[ids], atol=1e-4, rtol=0)
            alignment = (pose[:, 3:] * quat[ids]).sum(dim=-1).abs()
            torch.testing.assert_close(alignment, torch.ones_like(alignment), atol=1e-5, rtol=0)

        check_reset_pose(obs, slice(None))
        actions = torch.zeros(4, 28, device=env.device)
        for _ in range(8):
            obs, reward, *_ = env.step(actions)
            assert all(torch.isfinite(t).all() for t in (*obs.values(), reward))
        reset_ids = torch.tensor([1, 3], device=env.device)
        obs, _ = env.reset(env_ids=reset_ids)
        check_reset_pose(obs, reset_ids)
        print("PASS fixed-tray distillation, joint order and D435 poses after full and partial reset", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    app = AppLauncher(headless=True, device="cpu").app
    try:
        check()
    except Exception:
        traceback.print_exc()
        app.app.post_quit(1)
        raise
    finally:
        app.close()
