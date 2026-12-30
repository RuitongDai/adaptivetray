"""Start a single F4 environment without a checkpoint and check its tensors."""

import argparse

from isaaclab.app import AppLauncher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="AdaptiveTray-F4-Pre-Locomotion-v0")
    parser.add_argument("--play", action="store_true", help="Use the task's play configuration")
    parser.add_argument("--num_envs", type=int, default=4)
    parser.add_argument("--steps", type=int, default=64)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.num_envs < 1 or args.steps < 1:
        parser.error("num_envs and steps must be positive")
    launcher = AppLauncher(args)
    try:
        check_env(args)
    finally:
        launcher.app.close()


def check_env(args):
    import gymnasium as gym
    import torch
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    from adaptivetray.tasks import TASK_IDS
    from adaptivetray.tasks.envs.steady_tray.locomotion_env_cfg import F4_POLICY_JOINTS

    if args.task not in TASK_IDS:
        raise ValueError(f"Unknown task {args.task}. Choose from {TASK_IDS}")
    key = "play_env_cfg_entry_point" if args.play else "env_cfg_entry_point"
    cfg = load_cfg_from_registry(args.task, key)
    agent = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
    agent.validate()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.seed = agent.seed
    env = gym.make(args.task, cfg=cfg)
    try:
        base = env.unwrapped
        obs, _ = env.reset()
        shapes = {k: tuple(v.shape[1:]) for k, v in obs.items()}
        expected = {"policy": (465,), "critic": (480,)}
        if hasattr(cfg.scene, "object"):
            # Only the independent tray has two 3D holder forces over five frames.
            critic_dim = 630 if hasattr(cfg.scene, "tray_contact_sensor") else 600
            expected.update(critic=(critic_dim,), encoder=(32, 114))
            scales = base.scene["object"].cylinder_scales
            if scales.shape != (args.num_envs, 2) or not torch.isfinite(scales).all():
                raise ValueError("Missing or invalid object scales")
        if hasattr(cfg.scene, "object_camera_transform"):
            expected["student_encoder"] = (32, 100)
        term = base.action_manager.get_term("JointPositionAction")
        if tuple(term._joint_names) != F4_POLICY_JOINTS or shapes != expected:
            raise ValueError(f"F4 interface mismatch: {term._joint_names}, {shapes} vs {expected}")
        actions = torch.zeros(args.num_envs, 28, device=base.device)
        with torch.inference_mode():
            for step in range(args.steps):
                obs, reward, _, _, _ = env.step(actions)
                if not all(torch.isfinite(t).all() for t in (*obs.values(), reward)):
                    raise FloatingPointError(f"Nonfinite observation or reward at step {step}")
        print(f"PASS {args.task} play={args.play} envs={args.num_envs} steps={args.steps} "
              f"actions={actions.shape[1]} obs={shapes} run={agent.run_name}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
