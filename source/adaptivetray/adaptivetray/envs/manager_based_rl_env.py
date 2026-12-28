"""F4 environment for stock Isaac Lab 2.3.2."""

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import ActionManager, CommandManager, CurriculumManager, RecorderManager
from adaptivetray.managers.reward_manager import RewardManager

from adaptivetray.managers import AdaptiveObservationManager, AdaptiveTerminationManager


class AdaptiveTrayRLEnv(ManagerBasedRLEnv):
    def load_managers(self):
        # Follow the base classes' initialization order. A call to super()
        # would initialize two sets of managers and apply startup events twice.
        self.command_manager = CommandManager(self.cfg.commands, self)
        print("[INFO] Command Manager: ", self.command_manager)
        print("[INFO] Event Manager: ", self.event_manager)
        self.recorder_manager = RecorderManager(self.cfg.recorders, self)
        print("[INFO] Recorder Manager: ", self.recorder_manager)
        self.action_manager = ActionManager(self.cfg.actions, self)
        print("[INFO] Action Manager: ", self.action_manager)
        self.observation_manager = AdaptiveObservationManager(self.cfg.observations, self)
        print("[INFO] Observation Manager:", self.observation_manager)
        self.termination_manager = AdaptiveTerminationManager(self.cfg.terminations, self)
        print("[INFO] Termination Manager: ", self.termination_manager)
        self.reward_manager = RewardManager(self.cfg.rewards, self)
        print("[INFO] Reward Manager: ", self.reward_manager)
        self.curriculum_manager = CurriculumManager(self.cfg.curriculum, self)
        print("[INFO] Curriculum Manager: ", self.curriculum_manager)
        self._configure_gym_env_spaces()
        if "startup" in self.event_manager.available_modes:
            self.event_manager.apply(mode="startup")
