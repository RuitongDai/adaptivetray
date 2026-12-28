"""Apply delay after noise, clipping and scaling, before history concatenation."""

from isaaclab.managers import ObservationManager
from isaaclab.utils.buffers import CircularBuffer

from adaptivetray.utils.delay_buffer import StochasticDelayBuffer


class DelayedHistory(CircularBuffer):
    def __init__(self, cfg, num_envs, device):
        super().__init__(max_len=cfg.history_length, batch_size=num_envs, device=device)
        self.delay = StochasticDelayBuffer(cfg, num_envs, device)

    def append(self, data):
        super().append(self.delay.push(data))

    def reset(self, batch_ids=None):
        super().reset(batch_ids)
        self.delay.reset(batch_ids)


class AdaptiveObservationManager(ObservationManager):
    def _prepare_terms(self):
        super()._prepare_terms()
        # Only replace the delayed history terms. Isaac Lab still manages
        # resets and reads without advancing history (update_history=False).
        for group, names in self._group_obs_term_names.items():
            for name, cfg in zip(names, self._group_obs_term_cfgs[group]):
                if not getattr(cfg, "delay_max_lag", 0) and not getattr(cfg, "delay_min_lag", 0):
                    continue
                if cfg.history_length <= 0:
                    raise ValueError(f"Delayed observation {group}.{name} requires history_length >= 1")
                self._group_obs_term_history_buffer[group][name] = DelayedHistory(cfg, self.num_envs, self.device)
