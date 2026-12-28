"""Delay the entire measurement vector together, independently of policy history."""

import torch


class StochasticDelayBuffer:
    def __init__(self, cfg, num_envs, device):
        if not 0 <= cfg.delay_min_lag <= cfg.delay_max_lag:
            raise ValueError("Expected 0 <= delay_min_lag <= delay_max_lag")
        if cfg.delay_update_period < 0 or not 0 <= cfg.delay_hold_prob <= 1:
            raise ValueError("Invalid delay period or hold probability")
        self.cfg = cfg
        self.size = cfg.delay_max_lag + 1
        self.period = max(1, cfg.delay_update_period)
        self.ids = torch.arange(num_envs, device=device)
        self.current_lags = torch.zeros_like(self.ids)
        self.steps = torch.zeros_like(self.ids)
        self.phase = torch.zeros_like(self.ids)
        self.data = None
        self.cursor = -1
        self.reset()

    def reset(self, batch_ids=None):
        ids = slice(None) if batch_ids is None else batch_ids
        self.steps[ids] = 0
        self.current_lags[ids] = self.cfg.delay_min_lag
        if self.cfg.delay_per_env_phase and self.period > 1:
            self.phase[ids] = torch.randint_like(self.phase[ids], self.period)

    def push(self, observation):
        if self.data is None:
            self.data = observation.new_empty((self.size, *observation.shape))
        self.cursor = (self.cursor + 1) % self.size
        self.data[self.cursor].copy_(observation)
        cfg = self.cfg
        update = (self.steps + self.phase) % self.period == 0
        if cfg.delay_hold_prob:
            update &= torch.rand(self.ids.shape, device=self.ids.device) >= cfg.delay_hold_prob
        size = self.ids.shape if cfg.delay_per_env else (1,)
        candidate = torch.randint(cfg.delay_min_lag, self.size, size, device=self.ids.device)
        self.current_lags = torch.where(update, candidate, self.current_lags)
        # Cap the effective lag at the first frame of each new episode.
        lag = torch.minimum(self.current_lags, self.steps)
        self.steps += 1
        return self.data[(self.cursor - lag) % self.size, self.ids]
