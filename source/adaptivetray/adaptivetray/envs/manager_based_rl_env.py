"""F4 environment for stock Isaac Lab 2.3.2."""

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import ActionManager, CommandManager, CurriculumManager, RecorderManager, RewardManager

from adaptivetray.managers import AdaptiveObservationManager, AdaptiveTerminationManager


class AdaptiveTrayRLEnv(ManagerBasedRLEnv):
    def load_managers(self):
        # Follow the base classes' initialization order. A call to super()
        # would initialize two sets of managers and apply startup events twice.
        self.command_manager = CommandManager(self.cfg.commands, self)
        self.recorder_manager = RecorderManager(self.cfg.recorders, self)
        self.action_manager = ActionManager(self.cfg.actions, self)
        self.observation_manager = AdaptiveObservationManager(self.cfg.observations, self)
        self.termination_manager = AdaptiveTerminationManager(self.cfg.terminations, self)
        self.reward_manager = RewardManager(self.cfg.rewards, self)
        self.curriculum_manager = CurriculumManager(self.cfg.curriculum, self)
        self._configure_gym_env_spaces()
        if "startup" in self.event_manager.available_modes:
            self.event_manager.apply(mode="startup")
