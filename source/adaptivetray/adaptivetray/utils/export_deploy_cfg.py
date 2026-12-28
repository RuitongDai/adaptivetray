"""Export resolved action, SDK and observation orders using portable YAML."""

from pathlib import Path

import numpy as np
import torch
import yaml


def _plain(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    return value


def export_deploy_cfg(env, log_dir):
    robot = env.scene["robot"]
    sdk = list(env.cfg.scene.robot.joint_sdk_names)
    sim = list(robot.data.joint_names)
    action = env.action_manager.get_term("JointPositionAction")
    joints = list(action._joint_names)
    if sorted(joints) != sorted(sdk) or len(set(joints)) != len(joints):
        raise ValueError("Expected a one-to-one F4 action to SDK joint mapping")
    ids = [sim.index(name) for name in joints]
    sdk_ids = [sim.index(name) for name in sdk]
    cmd = env.cfg.commands.base_velocity
    ranges = getattr(cmd, "limit_ranges", None) or cmd.ranges
    scale = action._scale
    cfg = {
        "joint_names": joints,
        "joint_sdk_names": sdk,
        "joint_ids_map": [sdk.index(name) for name in joints],
        "step_dt": env.step_dt,
        "stiffness": robot.data.default_joint_stiffness[0, sdk_ids],
        "damping": robot.data.default_joint_damping[0, sdk_ids],
        "default_joint_pos": robot.data.default_joint_pos[0, ids],
        "commands": {"base_velocity": {"ranges": ranges.to_dict()}},
        "actions": {"JointPositionAction": {
            "joint_names": joints, "joint_ids": ids,
            "scale": scale[0] if isinstance(scale, torch.Tensor) else [scale] * len(ids),
            "offset": action._offset[0],
            "clip": action._clip[0] if action.cfg.clip is not None else None,
        }},
    }
    manager = env.observation_manager
    for group in ("policy", "encoder", "student_encoder"):
        if group not in manager.active_terms:
            continue
        terms = {}
        for name, term, dims in zip(manager.active_terms[group], manager._group_obs_term_cfgs[group],
                                    manager.group_obs_term_dim[group], strict=True):
            length = term.history_length or 1
            width = dims[-1] // length if len(dims) == 1 else dims[-1]
            scale = _plain(term.scale) if term.scale is not None else 1.0
            terms[name] = {
                "width": width, "history_length": length,
                "scale": scale if isinstance(scale, list) else [scale] * width, "clip": term.clip,
            }
            # Combined object terms apply per-component transforms internally.
            for key, value in term.params.items():
                if key.endswith(("_scale", "_clip")) or key.startswith("include_"):
                    terms[name][key] = getattr(term.func, key, value)
        cfg["observations" if group == "policy" else group] = terms
    path = Path(log_dir) / "params" / "deploy.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(_plain(cfg), sort_keys=False, default_flow_style=None))
