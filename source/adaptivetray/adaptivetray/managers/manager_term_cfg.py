"""Project-specific extensions of Isaac Lab manager terms."""

from isaaclab import managers
from isaaclab.utils import configclass


@configclass
class ObservationTermCfg(managers.ObservationTermCfg):
    delay_min_lag: int = 0
    delay_max_lag: int = 0
    delay_per_env: bool = True
    delay_hold_prob: float = 0.0
    delay_update_period: int = 0
    delay_per_env_phase: bool = True


@configclass
class TerminationTermCfg(managers.TerminationTermCfg):
    track_only: bool = False
    track_only_delay: float = 0.0
