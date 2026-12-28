"""Monitor failures and truncate only after a continuous violation."""

import math

import torch
from isaaclab.managers import TerminationManager


class AdaptiveTerminationManager(TerminationManager):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.tracked = torch.zeros_like(self._terminated_buf)
        self.delayed_terminated = torch.zeros_like(self._terminated_buf)
        self._timers = {}
        for i, term in enumerate(self._term_cfgs):
            if getattr(term, "track_only", False) and term.track_only_delay > 0:
                steps = math.ceil(term.track_only_delay / env.step_dt)
                self._timers[i] = (steps, torch.zeros_like(self.tracked, dtype=torch.long))

    def reset(self, env_ids=None):
        for _, timer in self._timers.values():
            timer[slice(None) if env_ids is None else env_ids] = 0
        return super().reset(env_ids)

    def compute(self):
        self._terminated_buf.zero_()
        self._truncated_buf.zero_()
        self.tracked.zero_()
        self.delayed_terminated.zero_()
        for i, term in enumerate(self._term_cfgs):
            value = term.func(self._env, **term.params)
            self._term_dones[:, i] = value
            if getattr(term, "track_only", False):
                self.tracked |= value
                if i in self._timers:
                    steps, timer = self._timers[i]
                    # First positive sample starts the timer at t=0.
                    timer.add_(1).mul_(value)
                    self.delayed_terminated |= timer > steps
            elif term.time_out:
                self._truncated_buf |= value
            else:
                self._terminated_buf |= value
        self._truncated_buf |= self.delayed_terminated
        done = self.dones
        self._last_episode_dones.copy_(torch.where(done[:, None], self._term_dones, self._last_episode_dones))
        return done
