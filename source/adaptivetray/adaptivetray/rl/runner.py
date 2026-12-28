"""Compatibility at the boundary between Isaac Lab 2.3 configs and the SteadyTray runners."""

from .base.actor_critic import ActorCritic
from .adapter.actor_critic import AdaptedActorCritic
from .adapter.student_teacher import AdaptedStudentTeacher
from .base.on_policy_runner import OnPolicyRunner
from .adapter.on_policy_runner import AdapterOnPolicyRunner


def runner_config(agent_cfg):
    """Strip only newer schema fields absent in the original F4 policy/algorithm."""
    cfg = agent_cfg.to_dict()
    policy, algorithm = cfg["policy"], cfg["algorithm"]
    for key in ("actor_obs_normalization", "critic_obs_normalization", "state_dependent_std"):
        if policy.pop(key, False):
            raise ValueError(f"Unsupported by the SteadyTray policy: {key}")
    if algorithm.pop("optimizer", "adam") != "adam" or algorithm.pop("share_cnn_encoders", False):
        raise ValueError("SteadyTray requires Adam and separate networks")
    return cfg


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
