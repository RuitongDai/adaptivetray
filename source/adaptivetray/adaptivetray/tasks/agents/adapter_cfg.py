"""Teacher policies for the independent and fixed tray tasks."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlPpoActorCriticCfg

from .ppo_cfg import F4LocomotionPPORunnerCfg


@configclass
class RslRlAdaptedActorCriticCfg(RslRlPpoActorCriticCfg):
    class_name: str = "AdaptedActorCritic"
    adapter_type: str = "film"
    encoder_type: str = "transformer"
    ctx_dim: int = 64
    encoder_layers: int = 2
    num_heads: int = 4
    encoder_dropout: float = 0.0
    use_gate: bool = False
    adapter_hidden: int = 128
    clamp_gamma: float = 3.0
    residual_hidden_dims: list[int] = [512, 256, 128]
    clamp_residual: float | None = None


@configclass
class F4AdapterSteadyObjectRunnerCfg(F4LocomotionPPORunnerCfg):
    run_name = "object_teacher"
    class_name = "AdapterOnPolicyRunner"
    obs_groups = {"actor": ["policy"], "critic": ["critic"], "encoder": ["encoder"]}
    policy = RslRlAdaptedActorCriticCfg(
        init_noise_std=0.3,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = F4LocomotionPPORunnerCfg().algorithm.replace(learning_rate=1.0e-4)


@configclass
class F4FixedTrayObjectRunnerCfg(F4AdapterSteadyObjectRunnerCfg):
    """Stage 2: condition the frozen fixed-tray actor with Transformer + FiLM."""

    run_name = "fixed_tray_object"
