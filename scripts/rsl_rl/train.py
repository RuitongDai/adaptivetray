# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train RL agent with RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument(
    "--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes."
)
# append RSL-RL cli arguments
parser.add_argument("--save_interval", type=int)
parser.add_argument("--disable_fabric", action="store_true")
parser.add_argument("--weights_only", action="store_true", help="Skip optimizer state when loading")
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Check for minimum supported RSL-RL version."""

import importlib.metadata as metadata
import platform

from packaging import version

# for distributed training, check minimum supported rsl-rl version
RSL_RL_VERSION = "2.3.1"
installed_version = metadata.version("rsl-rl-lib")
if args_cli.distributed and version.parse(installed_version) < version.parse(RSL_RL_VERSION):
    if platform.system() == "Windows":
        cmd = [r".\isaaclab.bat", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    else:
        cmd = ["./isaaclab.sh", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    print(
        f"Please install the correct version of RSL-RL.\nExisting version is: '{installed_version}'"
        f" and required version is: '{RSL_RL_VERSION}'.\nTo install the correct version, run:"
        f"\n\n\t{' '.join(cmd)}\n"
    )
    exit(1)

"""Rest everything follows."""

import gymnasium as gym
import inspect
import os
import shutil
import torch
from datetime import datetime

from adaptivetray.rl.base.on_policy_runner import OnPolicyRunner  # noqa: E402

from adaptivetray.rl.runner import runner_config
from adaptivetray.rl.env_wrapper import RslRlVecEnvWrapper
from adaptivetray.rl.adapter.on_policy_runner import AdapterOnPolicyRunner
from adaptivetray.rl.adapter.env_wrapper import AdapterRslRlVecEnvWrapper
from adaptivetray.rl.checkpoints import resolve_checkpoint


import isaaclab_tasks  # noqa: F401
from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml
from adaptivetray.utils.pkl import dump_pickle
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg
from isaaclab_tasks.utils.hydra import hydra_task_config

import adaptivetray.tasks  # noqa: F401
from adaptivetray.utils.export_deploy_cfg import export_deploy_cfg

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def is_adapter_config(agent_cfg):
    """Check if the configuration is for adapter-based training.

    Adapter configs have policy.class_name in ["AdaptedActorCritic", "ResidualActorCritic"]
    and use parameter-efficient fine-tuning with adapters (FiLM or Residual) and encoder.
    """
    return hasattr(agent_cfg, 'policy') and hasattr(agent_cfg.policy, 'class_name') and \
           agent_cfg.policy.class_name in ["AdaptedActorCritic", "ResidualActorCritic"]


def is_distillation_config(agent_cfg):
    """Check if the configuration is for distillation training.

    Distillation configs have algorithm.class_name == "Distillation" and use
    AdaptedStudentTeacher for online encoder distillation.
    """
    return hasattr(agent_cfg, 'algorithm') and hasattr(agent_cfg.algorithm, 'class_name') and \
           agent_cfg.algorithm.class_name == "Distillation"


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Train with RSL-RL agent."""
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # multi-gpu training configuration
    if args_cli.device:
        agent_cfg.device = args_cli.device
    if args_cli.disable_fabric:
        env_cfg.sim.use_fabric = False
    if args_cli.save_interval is not None:
        agent_cfg.save_interval = args_cli.save_interval
    if args_cli.distributed:
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = f"cuda:{app_launcher.local_rank}"

        # set seed to have diversity in different threads
        seed = agent_cfg.seed + app_launcher.local_rank
        env_cfg.seed = seed
        agent_cfg.seed = seed

    # specify directory for logging experiments
    log_root_path = args_cli.log_root or os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # This way, the Ray Tune workflow can extract experiment name.
    print(f"Exact experiment name requested from command line: {log_dir}")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # Check if we're using adapter configuration early for resume path
    is_adapter = is_adapter_config(agent_cfg)

    # save resume path before creating a new log_dir
    resume_path = None
    if agent_cfg.resume or is_distillation_config(agent_cfg) or args_cli.checkpoint or args_cli.load_run:
        run = args_cli.load_run or (f".*_{agent_cfg.run_name}$" if agent_cfg.load_run == ".*" else agent_cfg.load_run)
        resume_path = resolve_checkpoint(log_root_path, run, agent_cfg.load_checkpoint)
    elif is_adapter:
        raise ValueError("Provide the trained base policy via --resume --load_run or --checkpoint")

    # Wrap video recording before the vectorized environment.
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # Check training mode: adapter (RL), distillation, or standard
    is_adapter = is_adapter_config(agent_cfg)
    is_distillation = is_distillation_config(agent_cfg)

    if is_adapter or is_distillation:
        if is_distillation:
            print("[INFO] Using distillation configuration (online encoder distillation)")
            print("[INFO] Architecture: Trainable student encoder + Frozen teacher encoder + Shared frozen components")
            print("[INFO] Training: Only student encoder parameters will be updated")
        else:
            adapter_type = agent_cfg.policy.class_name
            print("[INFO] Using adapter-based policy configuration (parameter-efficient fine-tuning)")
            print(f"[INFO] Architecture: Frozen base policy + Trainable {adapter_type} + Encoder")
            print(f"[INFO] Policy class: {adapter_type}")

        # Use adapter-specific wrapper for multiple observation groups
        # - Adapter (RL): policy, encoder, critic/adapted_critic
        # - Distillation: policy, student_encoder, teacher_encoder, critic
        env = AdapterRslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

        # Create adapter runner (handles both RL and distillation modes)
        runner = AdapterOnPolicyRunner(env, runner_config(agent_cfg), log_dir=log_dir, device=agent_cfg.device)
        runner_type = "distillation" if is_distillation else "adapter"
    else:
        print("[INFO] Using standard policy configuration")
        # wrap around environment for rsl-rl (standard version)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

        # create runner from rsl-rl (standard version)
        runner = OnPolicyRunner(env, runner_config(agent_cfg), log_dir=log_dir, device=agent_cfg.device)
        runner_type = "standard"

    # write git state to logs
    runner.add_git_repo_to_log(__file__)
    # load the checkpoint
    if resume_path is not None:
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        runner.load(resume_path, load_optimizer=not args_cli.weights_only)

    # dump the configuration into log-directory
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    dump_pickle(os.path.join(log_dir, "params", "env.pkl"), env_cfg)
    dump_pickle(os.path.join(log_dir, "params", "agent.pkl"), agent_cfg)
    export_deploy_cfg(env.unwrapped, log_dir)
    if resume_path is not None:
        with open(os.path.join(log_dir, "params", "source.txt"), "w") as source:
            source.write(str(resume_path) + "\n")
    # copy the environment configuration file to the log directory
    shutil.copy(
        inspect.getfile(env_cfg.__class__),
        os.path.join(log_dir, "params", os.path.basename(inspect.getfile(env_cfg.__class__))),
    )

    # run training
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    if runner.writer is not None and agent_cfg.logger == "tensorboard":
        runner.writer.close()
    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
