"""Stage 4. Distill the privileged encoder into a camera-pose student."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlDistillationAlgorithmCfg

from .adapter_cfg import F4AdapterSteadyObjectRunnerCfg


@configclass
class RslRlAdapterDistillationAlgorithmCfg(RslRlDistillationAlgorithmCfg):
    embedding_loss_coef: float = 1.0
    action_loss_coef: float = 1.0
    use_dagger: bool = False
    dagger_beta_start: float = 1.0
    dagger_beta_end: float = 0.0
    dagger_decay_steps: int = 500
    dagger_schedule_type: str = "linear"


@configclass
class F4AdapterDistillationRunnerCfg(F4AdapterSteadyObjectRunnerCfg):
    run_name = "object_student"
    obs_groups = {
        "actor": ["policy"], "critic": ["critic"],
        "encoder": ["encoder"], "student_encoder": ["student_encoder"],
    }
    policy = F4AdapterSteadyObjectRunnerCfg().policy.replace(
        class_name="AdaptedStudentTeacher", init_noise_std=1.0e-3
    )
    algorithm = RslRlAdapterDistillationAlgorithmCfg(
        num_learning_epochs=1, learning_rate=5.0e-5, gradient_length=1, max_grad_norm=0.5, loss_type="mse"
    )


@configclass
class F4FixedTrayDistillationRunnerCfg(F4AdapterDistillationRunnerCfg):
    """Train only the camera-pose student encoder on the fixed-tray teacher."""

    run_name = "fixed_tray_student"
