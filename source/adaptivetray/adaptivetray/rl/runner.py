"""Shared rollout loop for F4 PPO, FiLM PPO and online distillation."""

from collections import deque
from copy import deepcopy
import math
from pathlib import Path
import time

import torch

from .base.actor_critic import ActorCritic
from .base.ppo import PPO
from .adapter.actor_critic import AdaptedActorCritic
from .adapter.ppo import PPO as AdapterPPO
from .adapter.student_teacher import AdaptedStudentTeacher
from .adapter.distillation import Distillation
from .checkpoints import load_weights, validate_joints


def make_policy(cfg, shapes, actions):
    """Convert Isaac Lab config fields to the original single-policy model API."""
    params = dict(cfg["policy"])
    name = params.pop("class_name")
    for key in ("actor_obs_normalization", "critic_obs_normalization", "state_dependent_std"):
        if params.pop(key, False):
            raise ValueError(f"Unsupported F4 policy option: {key}")
    if cfg.get("empirical_normalization"):
        raise ValueError("F4 policies use observations scaled by the environment")
    dims = (shapes["policy"][0], shapes["critic"][0], actions)
    if name == "ActorCritic":
        return ActorCritic(*dims, **params)
    if params.get("adapter_type") != "film":
        raise ValueError("F4 adapter checkpoints require FiLM")
    if name == "AdaptedActorCritic":
        for key in ("adapter_type", "residual_hidden_dims", "clamp_residual"):
            params.pop(key, None)
        return AdaptedActorCritic(*dims, num_encoder_obs=shapes["encoder"][-1], **params)
    if name == "AdaptedStudentTeacher":
        return AdaptedStudentTeacher(*dims, num_student_encoder_obs=shapes["student_encoder"][-1],
                                     num_teacher_encoder_obs=shapes["encoder"][-1], **params)
    raise ValueError(f"Unknown policy {name}")


def act_inference(policy, obs, teacher=False):
    if isinstance(policy, AdaptedStudentTeacher):
        if teacher:
            return policy.get_teacher_action_mean(obs["encoder"], obs["policy"])
        return policy.act_inference(obs["student_encoder"], obs["policy"])
    if isinstance(policy, AdaptedActorCritic):
        return policy.act_inference(obs["encoder"], obs["policy"])
    return policy.act_inference(obs["policy"])


class OnPolicyRunner:
    algorithms = {"ActorCritic": PPO}

    def __init__(self, env, train_cfg, log_dir, task, multi_gpu_cfg=None):
        self.cfg = deepcopy(train_cfg)
        self.env = env
        self.device = env.device
        self.task = task
        self.log_dir = Path(log_dir) if log_dir else None
        self.rank = multi_gpu_cfg["global_rank"] if multi_gpu_cfg else 0
        self.world = multi_gpu_cfg["world_size"] if multi_gpu_cfg else 1
        self.iteration = 0
        self.name = self.cfg["policy"]["class_name"]
        self.distill = self.name == "AdaptedStudentTeacher"
        self.adapted = self.name != "ActorCritic"
        self.shapes = {k: list(v.shape[1:]) for k, v in env.obs.items()}
        self.steps = self.cfg["num_steps_per_env"]
        self.policy = make_policy(self.cfg, self.shapes, env.num_actions).to(self.device)
        params = dict(self.cfg["algorithm"])
        if params.pop("class_name") != ("Distillation" if self.distill else "PPO"):
            raise ValueError("Inconsistent policy and algorithm")
        if params.pop("optimizer", "adam") != "adam" or params.pop("share_cnn_encoders", False):
            raise ValueError("F4 uses Adam and separate networks")
        if params.get("rnd_cfg") or params.get("symmetry_cfg"):
            raise ValueError("RND and symmetry are not enabled for F4")
        if not self.distill and (self.steps * env.num_envs) % params["num_mini_batches"]:
            raise ValueError("Rollout size must be divisible by num_mini_batches")
        self.alg = self.algorithms[self.name](self.policy, device=self.device, multi_gpu_cfg=multi_gpu_cfg, **params)
        self.ready = not self.adapted
        self._init_storage()

    def _init_storage(self):
        self.alg.init_storage("rl", self.env.num_envs, self.steps, self.shapes["policy"],
                              self.shapes["critic"], [self.env.num_actions])

    def _sample(self, obs):
        return self.alg.act(obs["policy"], obs["critic"])

    def _returns(self, obs):
        self.alg.compute_returns(obs["critic"])

    def load(self, path, *, weights_only=False):
        saved = torch.load(path, map_location=self.device, weights_only=True)
        validate_joints(saved, self.env.joint_names)
        same_model = load_weights(self.policy, saved["model_state_dict"], self.name)
        same_task = saved.get("task", self.task) == self.task
        if same_model and same_task and not weights_only:
            self.alg.optimizer.load_state_dict(saved["optimizer_state_dict"])
            self.alg.learning_rate = self.alg.optimizer.param_groups[0]["lr"]
            self.iteration = int(saved["iter"])
            if self.distill and self.alg.use_dagger:
                self.alg.dagger_step = saved.get("dagger_step", self.iteration)
                self.alg._update_dagger_beta()
                self.alg._update_dagger_policy_selection()
            print(f"Resumed {path} at iteration {self.iteration}")
        else:
            print(f"Initialized {self.task} from {path} with a fresh optimizer")
        self.ready = True

    def save(self):
        path = self.log_dir / f"model_{self.iteration}.pt"
        temp = path.with_suffix(".part")
        torch.save({
            "model_state_dict": self.policy.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "iter": self.iteration, "task": self.task, "infos": None,
            "dagger_step": getattr(self.alg, "dagger_step", 0),
            "policy_cfg": self.cfg["policy"], "obs_shapes": self.shapes,
            "num_actions": self.env.num_actions, "joint_names": self.env.joint_names,
        }, temp)
        temp.replace(path)
        print(f"Saved {path}", flush=True)

    def learn(self, num_learning_iterations, init_at_random_ep_len=True):
        if not self.ready:
            raise ValueError("Load a trained base policy or teacher before training")
        if self.world > 1:
            self.alg.broadcast_parameters()
        if init_at_random_ep_len:
            base = self.env.unwrapped
            base.episode_length_buf.random_(0, base.max_episode_length)
        self.policy.train()
        if self.distill:
            self.policy.teacher_encoder.eval()
        writer = None
        if self.log_dir and self.rank == 0:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(str(self.log_dir), flush_secs=10)
        returns = torch.zeros(self.env.num_envs, device=self.device)
        lengths = torch.zeros_like(returns)
        rewards_hist, lengths_hist = deque(maxlen=100), deque(maxlen=100)
        obs = self.env.obs
        stop = self.iteration + num_learning_iterations
        try:
            while self.iteration < stop:
                start = time.perf_counter()
                episode_logs = []
                with torch.no_grad():
                    for _ in range(self.steps):
                        actions = self._sample(obs)
                        obs, reward, dones, info = self.env.step(actions)
                        self.alg.process_env_step(reward, dones, info)
                        if self.rank == 0:
                            returns += reward
                            lengths += 1
                            ids = dones.nonzero(as_tuple=True)[0]
                            if ids.numel():
                                rewards_hist.extend(returns[ids].tolist())
                                lengths_hist.extend(lengths[ids].tolist())
                                returns[ids] = 0
                                lengths[ids] = 0
                                if info.get("log"):
                                    episode_logs.append(dict(info["log"]))
                    self._returns(obs)
                elapsed = time.perf_counter() - start
                losses = self.alg.update()
                if not all(math.isfinite(v) for v in losses.values()):
                    raise FloatingPointError(f"Nonfinite losses {losses}")
                if self.distill:
                    self.alg.increment_dagger_step()
                self.iteration += 1
                if self.rank != 0:
                    continue
                duration = time.perf_counter() - start
                fps = int(self.env.num_envs * self.world * self.steps / duration)
                metrics = {f"Loss/{k}": v for k, v in losses.items()}
                metrics.update({"Loss/learning_rate": self.alg.learning_rate, "Perf/total_fps": fps,
                                "Perf/collection_time": elapsed, "Perf/learning_time": duration - elapsed,
                                "Policy/mean_noise_std": self.policy.action_std.mean().item()})
                if rewards_hist:
                    metrics["Train/mean_reward"] = sum(rewards_hist) / len(rewards_hist)
                    metrics["Train/mean_episode_length"] = sum(lengths_hist) / len(lengths_hist)
                if self.distill:
                    metrics.update({f"DAgger/{k}": v for k, v in self.alg.get_dagger_stats().items()})
                for key in set().union(*(row.keys() for row in episode_logs)):
                    values = [torch.as_tensor(row[key], device=self.device).float().mean() for row in episode_logs if key in row]
                    metrics[key] = torch.stack(values).mean().item()
                if writer:
                    for key, value in metrics.items():
                        writer.add_scalar(key, value, self.iteration)
                summary = " ".join(f"{key}={v:.6g}" for key, v in losses.items())
                print(f"Iteration {self.iteration}/{stop} fps={fps} {summary} "
                      f"reward={metrics.get('Train/mean_reward', 'pending')}", flush=True)
                if self.log_dir and (self.iteration % self.cfg["save_interval"] == 0 or self.iteration == stop):
                    self.save()
        finally:
            if writer:
                writer.close()


class AdapterOnPolicyRunner(OnPolicyRunner):
    algorithms = {"AdaptedActorCritic": AdapterPPO, "AdaptedStudentTeacher": Distillation}

    def _init_storage(self):
        history, privileged = ("student_encoder", "encoder") if self.distill else ("encoder", "critic")
        self.alg.init_storage("distillation" if self.distill else "rl", self.env.num_envs, self.steps,
                              self.shapes[history], self.shapes[privileged], [self.env.num_actions],
                              self.shapes["policy"])

    def _sample(self, obs):
        if self.distill:
            return self.alg.act(obs["student_encoder"], obs["policy"], obs["encoder"])
        return self.alg.act(obs["encoder"], obs["policy"], obs["critic"])

    def _returns(self, obs):
        if not self.distill:
            self.alg.compute_returns(obs["critic"], obs["encoder"])
