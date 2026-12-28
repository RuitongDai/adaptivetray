"""Keep all observation groups and Isaac Lab's truncation semantics."""


class F4VecEnv:
    def __init__(self, env, clip_actions=None):
        self.env = env
        self.unwrapped = env.unwrapped
        self.num_envs = self.unwrapped.num_envs
        self.num_actions = self.unwrapped.action_manager.total_action_dim
        self.joint_names = list(self.unwrapped.action_manager.get_term("JointPositionAction")._joint_names)
        self.device = self.unwrapped.device
        self.clip_actions = clip_actions
        self.obs, _ = env.reset()

    def step(self, actions):
        if self.clip_actions is not None:
            actions = actions.clamp(-self.clip_actions, self.clip_actions)
        self.obs, rewards, terminated, truncated, info = self.env.step(actions)
        if not self.unwrapped.cfg.is_finite_horizon:
            info["time_outs"] = truncated
        return self.obs, rewards, (terminated | truncated).long(), info
