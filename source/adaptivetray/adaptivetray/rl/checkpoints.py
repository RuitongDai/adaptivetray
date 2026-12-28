"""Local experiment discovery. Resolve the source before creating any new run."""

import re
from pathlib import Path


def resolve_checkpoint(root, run_pattern, checkpoint=None):
    if checkpoint:
        explicit = Path(checkpoint).expanduser()
        if explicit.is_file():
            return explicit.resolve()
        if explicit.parent != Path("."):
            raise FileNotFoundError(explicit)
    pattern = checkpoint or r"model_\d+\.pt"
    root = Path(root)
    if root.is_dir():
        for folder in sorted(root.iterdir(), reverse=True):
            if not folder.is_dir() or not re.fullmatch(run_pattern, folder.name):
                continue
            files = [f for f in folder.glob("*.pt") if re.fullmatch(pattern, f.name) and f.is_file()]
            if files:
                def order(f):
                    match = re.fullmatch(r"model_(\d+)\.pt", f.name)
                    return (int(match[1]) if match else -1, f.name)
                return max(files, key=order)
    raise FileNotFoundError(f"No checkpoint under {root} matching run={run_pattern!r}, file={pattern!r}")


def policy_type(state):
    for prefix, name in (("student_encoder.", "AdaptedStudentTeacher"),
                         ("history_encoder.", "AdaptedActorCritic"), ("actor.", "ActorCritic")):
        if any(key.startswith(prefix) for key in state):
            return name
    raise ValueError("Unknown F4 checkpoint format")


def load_weights(policy, state, target, *, inference=False):
    source = policy_type(state)
    if source != target and (inference or (source, target) not in {
        ("ActorCritic", "AdaptedActorCritic"), ("AdaptedActorCritic", "AdaptedStudentTeacher")
    }):
        raise ValueError(f"Incompatible checkpoint {source} -> {target}")
    if source == "ActorCritic" and target == "AdaptedActorCritic":
        expected = {f"actor.{i}.{key}" for i, layer in enumerate(policy.actor_body)
                    if hasattr(layer, "base") for key in layer.base.state_dict()}
        expected.update(f"actor.{len(policy.actor_body)}.{key}" for key in policy.action_head.state_dict())
        if expected != {key for key in state if key.startswith("actor.")}:
            raise ValueError("Incomplete base actor")
    return policy.load_state_dict(state, strict=True)


def validate_joints(saved, joint_names):
    order = saved.get("joint_names")
    if order is not None and list(order) != list(joint_names):
        raise ValueError("Checkpoint and current F4 policy joint orders differ")
