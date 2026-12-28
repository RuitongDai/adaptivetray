"""Shared launch and checkpoint handling for F4 training and playback."""

import argparse
from datetime import datetime
import os
from pathlib import Path
import time
import traceback

from isaaclab.app import AppLauncher


def launch(play):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--num_envs", type=int, default=4 if play else None)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--log_root", type=Path, help="Override logs/rsl_rl/<experiment>")
    parser.add_argument("--experiment_name")
    parser.add_argument("--load_run", help="Run directory name or full regular expression")
    parser.add_argument("--checkpoint", help="Path to a .pt file or filename pattern within --load_run")
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--video_length", type=int, default=200)
    parser.add_argument("--disable_fabric", action="store_true")
    if play:
        parser.add_argument("--steps", type=int, help="Stop after this many control steps")
        parser.add_argument("--real-time", action="store_true")
        parser.add_argument("--teacher", action="store_true", help="Replay the stage-4 teacher")
        parser.add_argument("--export", action="store_true", help="Export TorchScript and ONNX to the run")
    else:
        parser.add_argument("--max_iterations", type=int, help="Number of additional learning iterations")
        parser.add_argument("--save_interval", type=int)
        parser.add_argument("--run_name")
        parser.add_argument("--resume", action="store_true")
        parser.add_argument("--weights_only", action="store_true", help="Start a new optimizer even for same task")
        parser.add_argument("--distributed", action="store_true", help="Use torchrun with one process per GPU")
        parser.add_argument("--video_interval", type=int, default=2000)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    for name in ("num_envs", "steps", "max_iterations", "save_interval", "video_length", "video_interval"):
        value = getattr(args, name, None)
        if value is not None and value < 1:
            parser.error(f"{name} must be positive")
    if args.video:
        args.enable_cameras = True
    if not play and args.weights_only and not (args.resume or args.load_run or args.checkpoint):
        parser.error("--weights_only requires a checkpoint")
    launcher = AppLauncher(args)
    try:
        run(args, launcher, play)
    except KeyboardInterrupt:
        launcher.app.close()
        raise
    except Exception:
        # Kit fast shutdown can suppress pending Python exceptions.
        traceback.print_exc()
        # The env has already been closed. Kit close() would terminate with code 0.
        import sys
        sys.stderr.flush()
        os._exit(1)
    else:
        launcher.app.close()


def run(args, launcher, play):
    import gymnasium as gym
    import torch
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    from isaaclab.utils.io import dump_yaml

    from adaptivetray.tasks import TASK_IDS
    from adaptivetray.rl.checkpoints import resolve_checkpoint
    from adaptivetray.rl.env_wrapper import F4VecEnv
    from adaptivetray.rl.runner import OnPolicyRunner, AdapterOnPolicyRunner
    from adaptivetray.utils.export_deploy_cfg import export_deploy_cfg

    if args.task not in TASK_IDS:
        raise ValueError(f"Choose an AdaptiveTray task from {TASK_IDS}")
    key = "play_env_cfg_entry_point" if play else "env_cfg_entry_point"
    cfg = load_cfg_from_registry(args.task, key)
    agent = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
    for field in ("seed", "experiment_name", "run_name", "max_iterations", "save_interval"):
        if getattr(args, field, None) is not None:
            setattr(agent, field, getattr(args, field))
    if args.num_envs:
        cfg.scene.num_envs = args.num_envs
    if args.disable_fabric:
        cfg.sim.use_fabric = False
    if args.headless:
        cfg.commands.base_velocity.debug_vis = False
    root = (args.log_root or Path("logs/rsl_rl") / agent.experiment_name).resolve()
    checkpoint = None
    if play or args.resume or args.load_run or args.checkpoint:
        checkpoint = resolve_checkpoint(root, args.load_run or f".*_{agent.run_name}", args.checkpoint)
        print(f"Using checkpoint {checkpoint}")
    elif agent.class_name == "AdapterOnPolicyRunner":
        raise ValueError("Provide the previous stage via --load_run or --checkpoint")
    multi_gpu = None
    rank = 0
    if not play and args.distributed:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        multi_gpu = dict(global_rank=rank, local_rank=local_rank, world_size=int(os.environ["WORLD_SIZE"]))
        args.device = f"cuda:{local_rank}"
        torch.cuda.set_device(local_rank)
        agent.seed += rank
        torch.distributed.init_process_group("nccl")
    if not play and checkpoint:
        agent.resume = True
        agent.load_run = checkpoint.parent.name
        agent.load_checkpoint = checkpoint.name
    cfg.seed = agent.seed
    cfg.sim.device = agent.device = args.device
    agent.validate()
    if play:
        log_dir = checkpoint.parent
    else:
        log_dir = root / (datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_" + agent.run_name)
        if rank == 0:
            log_dir.mkdir(parents=True, exist_ok=False)
            dump_yaml(str(log_dir / "params/env.yaml"), cfg)
            dump_yaml(str(log_dir / "params/agent.yaml"), agent)
            if checkpoint:
                (log_dir / "params/source.txt").write_text(str(checkpoint) + "\n")
    record = args.video and rank == 0
    env = gym.make(args.task, cfg=cfg, render_mode="rgb_array" if record else None)
    try:
        if record:
            env = gym.wrappers.RecordVideo(
                env, video_folder=str(log_dir / "videos" / ("play" if play else "train")),
                step_trigger=lambda step: (step == 0 if play else step % args.video_interval == 0),
                video_length=args.video_length, disable_logger=True,
            )
        vec = F4VecEnv(env, agent.clip_actions)
        if play:
            replay(args, launcher.app, vec, agent.to_dict(), checkpoint)
        else:
            if rank == 0:
                export_deploy_cfg(env.unwrapped, log_dir)
            cls = {"OnPolicyRunner": OnPolicyRunner, "AdapterOnPolicyRunner": AdapterOnPolicyRunner}[agent.class_name]
            runner = cls(vec, agent.to_dict(), log_dir, args.task, multi_gpu)
            if checkpoint:
                runner.load(checkpoint, weights_only=args.weights_only)
            runner.learn(agent.max_iterations)
    finally:
        env.close()
        if multi_gpu:
            torch.distributed.destroy_process_group()


def replay(args, app, env, cfg, checkpoint):
    import torch
    from adaptivetray.rl.checkpoints import load_weights, validate_joints
    from adaptivetray.rl.runner import make_policy, act_inference

    name = cfg["policy"]["class_name"]
    if args.teacher and name != "AdaptedStudentTeacher":
        raise ValueError("--teacher is only for Distillation")
    saved = torch.load(checkpoint, map_location=env.device, weights_only=True)
    validate_joints(saved, env.joint_names)
    if saved.get("task", args.task) != args.task:
        raise ValueError(f"Use --task {saved['task']} for {checkpoint}")
    shapes = {k: list(v.shape[1:]) for k, v in env.obs.items()}
    policy = make_policy(cfg, shapes, env.num_actions).to(env.device)
    load_weights(policy, saved["model_state_dict"], name, inference=True)
    policy.eval()
    if args.export:
        from adaptivetray.rl.export import export_policy
        export_policy(policy, env.obs, checkpoint.parent / "exported", teacher=args.teacher)
    limit = args.steps or (args.video_length if args.video else None)
    steps = 0
    with torch.inference_mode():
        while app.is_running() and (limit is None or steps < limit):
            start = time.perf_counter()
            actions = act_inference(policy, env.obs, args.teacher)
            if not torch.isfinite(actions).all():
                raise FloatingPointError("Nonfinite policy actions")
            env.step(actions)
            steps += 1
            if args.real_time:
                time.sleep(max(0.0, env.unwrapped.step_dt - (time.perf_counter() - start)))
    print(f"Replay {args.task} steps={steps}", flush=True)
