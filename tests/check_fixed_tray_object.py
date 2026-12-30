"""Run with python tests/check_fixed_tray_object.py in the Isaac Sim environment."""

import argparse

from isaaclab.app import AppLauncher


def check(strict_delay=False):
    import gymnasium as gym
    import torch
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    from isaaclab.managers import SceneEntityCfg
    from isaaclab.utils.math import quat_apply_inverse, subtract_frame_transforms

    from adaptivetray.tasks import mdp
    from adaptivetray.tasks.envs.steady_tray.steady_object_env_cfg import F4SteadyObjectEnvCfg

    task = "AdaptiveTray-F4-Fixed-Tray-Object-v0"
    cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
    agent = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    assert agent.run_name == "fixed_tray_object" and agent.policy.adapter_type == "film"
    assert F4SteadyObjectEnvCfg().events.reset_object_pos.params["base_asset_cfg"].name == "tray"
    cfg.scene.num_envs = 8
    cfg.seed = 42
    velocity = cfg.commands.base_velocity
    assert velocity.heading_command and velocity.rel_heading_envs == 0.5
    assert velocity.rel_standing_envs == 0.02 and velocity.delay_time == 1.0
    env = gym.make(task, cfg=cfg).unwrapped
    try:
        obs, _ = env.reset()
        assert obs["policy"].shape == (8, 465) and obs["critic"].shape == (8, 600)
        assert obs["encoder"].shape == (8, 32, 114)
        assert env.action_manager.total_action_dim == 28
        robot, cargo = env.scene["robot"], env.scene["object"]
        tray = robot.body_names.index("tray_link")
        torso = robot.body_names.index("torso_link")
        assert cargo.cylinder_scales[:, 1].std() > 0
        penalty = env.reward_manager.get_term_cfg("undesired_contacts").params["sensor_cfg"]
        # Contact sensors enumerate bodies independently of the articulation.
        sensor = env.scene[penalty.name]
        assert sensor.body_names.index("tray_link") not in penalty.body_ids

        def check_frames():
            # Compare each named frame against the raw link poses, including
            # non-reset environments after a partial reset.
            for name, frame, source, target in (
                ("robot_transform", "tray", torso, tray),
                ("robot_transform", "object", torso, None),
                ("object_tray_transform", "object", tray, None),
            ):
                pos, quat = subtract_frame_transforms(
                    robot.data.body_link_pos_w[:, source],
                    robot.data.body_link_quat_w[:, source],
                    cargo.data.root_link_pos_w if target is None else robot.data.body_link_pos_w[:, target],
                    cargo.data.root_link_quat_w if target is None else robot.data.body_link_quat_w[:, target],
                )
                sensor_cfg = SceneEntityCfg(name)
                actual_pos = mdp.object_rel_pos(env, sensor_cfg, frame)
                actual_quat = mdp.object_rel_quat(env, sensor_cfg, frame)
                torch.testing.assert_close(actual_pos, pos, atol=1e-4, rtol=0)
                # Both quaternion signs represent the same rotation.
                alignment = (actual_quat * quat).sum(dim=-1).abs()
                torch.testing.assert_close(alignment, torch.ones_like(alignment), atol=1e-5, rtol=0)

            # Use the manager's resolved link indices. These are raw terms before noise and scaling.
            groups = env.observation_manager.cfg
            gravity = quat_apply_inverse(robot.data.body_link_quat_w[:, tray], robot.data.GRAVITY_VEC_W)
            for group in (groups.encoder, groups.critic):
                term = group.tray_projected_gravity
                assert term.params["asset_cfg"].body_ids == [tray]
                torch.testing.assert_close(term.func(env, **term.params), gravity)

            for term, velocity_w in (
                (groups.critic.tray_lin_vel_rel, robot.data.body_link_lin_vel_w),
                (groups.critic.tray_ang_vel_rel, robot.data.body_link_ang_vel_w),
            ):
                expected = velocity_w[:, tray] - velocity_w[:, torso]
                torch.testing.assert_close(term.func(env, **term.params), expected)

        def check_pose(ids):
            pos = quat_apply_inverse(
                robot.data.body_link_quat_w[ids, tray],
                cargo.data.root_link_pos_w[ids] - robot.data.body_link_pos_w[ids, tray],
            )
            assert (pos[:, 0].abs() <= 0.0501).all() and (pos[:, 1].abs() <= 0.0801).all()
            height = 0.5 * cargo.cfg.spawn.height * cargo.cylinder_scales[ids, 1]
            torch.testing.assert_close(pos[:, 2], height + 0.020, atol=1e-4, rtol=0)

        check_pose(slice(None))
        check_frames()
        commands = env.command_manager.get_term("base_velocity")
        assert not commands.command.any()
        contact = env.scene["object_contact_sensor"]
        assert contact.cfg.track_air_time and contact.cfg.history_length == 10
        assert contact.data.current_air_time.shape == (8, 1)
        assert contact.data.current_contact_time.shape == (8, 1)
        # A moving tray and randomized restitution can delay the first contact
        # or cause a bounce. Track every sample across the settling interval.
        peak_force = torch.zeros(8, device=env.device)
        peak_yaw = torch.zeros_like(peak_force)
        settling_steps = 20
        for _ in range(settling_steps):
            obs, reward, *_ = env.step(torch.zeros(8, 28, device=env.device))
            assert torch.isfinite(reward).all() and all(torch.isfinite(x).all() for x in obs.values())
            assert not commands.command[:, :2].any()
            moving_heading = commands.is_heading_env & ~commands.is_standing_env
            assert not commands.command[~moving_heading, 2].any()
            peak_yaw = torch.maximum(peak_yaw, commands.command[:, 2].abs())
            forces = contact.data.force_matrix_w_history.norm(dim=-1).flatten(1)
            peak_force = torch.maximum(peak_force, forces.amax(dim=1))
        threshold = env.reward_manager.get_term_cfg("object_contact").params["threshold"]
        assert (peak_force > threshold).all(), peak_force
        print(
            f"First {settling_steps * env.step_dt:.2f} s: {(peak_yaw > 0).sum().item()}/{env.num_envs} "
            f"nonzero yaw commands, peak {peak_yaw.max().item():.3f} rad/s",
            flush=True,
        )
        check_frames()
        ids = torch.tensor([1, 3, 5], device=env.device)
        env.reset(env_ids=ids)
        check_pose(ids)
        check_frames()
        probe_yaw = check_delay(commands, ids, env.step_dt)
        if probe_yaw or peak_yaw.any():
            message = (
                f"Nonzero yaw during the {velocity.delay_time:g} s delay. "
                f"Peak with fixed 0.25 rad heading error: {probe_yaw:.3f} rad/s"
            )
            if strict_delay:
                raise AssertionError(message)
            print(f"WARNING: {message}", flush=True)
        print("PASS fixed tray object reset, frames, contact, teacher observations and linear delay", flush=True)
    finally:
        env.close()


def check_delay(commands, ids, dt):
    """Exercise heading, direct velocity and standing commands after a partial reset."""
    import torch

    # Advance only the command generator so the torso heading remains constant.
    heading, direct, standing = ids
    commands.is_heading_env[ids] = True
    commands.is_heading_env[direct] = False
    commands.is_standing_env[ids] = False
    commands.is_standing_env[standing] = True
    commands.heading_target[ids] = commands._compute_body_heading_w()[ids] + 0.25
    commands.sampled_commands[ids] = commands.command.new_tensor([0.3, 0.0, -0.1])
    assert not commands.command[ids].any()
    steps = round(commands.cfg.delay_time / dt)
    peak_yaw = 0.0
    for _ in range(steps - 1):
        commands.compute(dt)
        assert not commands.command[ids, :2].any()
        assert not commands.command[ids[1:], 2].any()
        peak_yaw = max(peak_yaw, abs(commands.command[heading, 2].item()))

    # Allow one step for float32 accumulation at the delay boundary.
    for _ in range(2):
        commands.compute(dt)
    torch.testing.assert_close(commands.command[direct], commands.sampled_commands[direct])
    torch.testing.assert_close(commands.command[heading, :2], commands.sampled_commands[heading, :2])
    assert commands.command[heading, 2] > 0 and not commands.command[standing].any()

    # A timed resample also starts a fresh delay in the baseline.
    commands.time_left[ids] = 0
    commands.compute(dt)
    assert not commands.command[ids, :2].any()
    return peak_yaw


if __name__ == "__main__":
    import traceback

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict-delay", action="store_true", help="Fail on nonzero yaw during the initial delay")
    args = parser.parse_args()
    app = AppLauncher(headless=True).app
    try:
        check(args.strict_delay)
    except Exception:
        # Kit can exit before Python propagates the exception to the shell.
        traceback.print_exc()
        app.app.post_quit(1)
        raise
    finally:
        app.close()
