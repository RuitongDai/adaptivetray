"""Export a deterministic single-robot actor without the critic or exploration noise."""
from copy import deepcopy

import torch
from torch import nn

from .adapter.actor_critic import AdaptedActorCritic
from .adapter.student_teacher import AdaptedStudentTeacher
from .runner import act_inference


class FiLMActor(nn.Module):
    def __init__(self, policy, encoder):
        super().__init__()
        self.encoder = deepcopy(encoder)
        self.actor_body = deepcopy(policy.actor_body)
        self.action_head = deepcopy(policy.action_head)

    def forward(self, history, policy_obs):
        context = self.encoder(history)
        return self.action_head(self.actor_body(policy_obs, context))


def export_policy(policy, obs, directory, *, teacher=False):
    """History is time-major (T, 1, D), while online inference takes (B, T, D)."""
    import onnx

    directory.mkdir(exist_ok=True, parents=True)
    actor_input = obs["policy"][:1].detach().cpu()
    inputs = (actor_input,)
    names = ["policy_obs"]
    if isinstance(policy, (AdaptedActorCritic, AdaptedStudentTeacher)):
        if isinstance(policy, AdaptedStudentTeacher):
            encoder = policy.teacher_encoder if teacher else policy.student_encoder
            group = "encoder" if teacher else "student_encoder"
        else:
            encoder, group = policy.history_encoder, "encoder"
        model = FiLMActor(policy, encoder)
        inputs = (obs[group][:1].transpose(0, 1).detach().cpu().contiguous(), actor_input)
        names.insert(0, "history")
    else:
        model = deepcopy(policy.actor)
    model.cpu().eval()
    stem = "teacher" if teacher else "policy"
    jit_path = directory / f"{stem}.pt"
    onnx_path = directory / f"{stem}.onnx"
    with torch.no_grad():
        expected = act_inference(policy, obs, teacher)[:1].cpu()
        traced = torch.jit.trace(model, inputs, check_trace=False)
        torch.testing.assert_close(traced(*inputs), expected, rtol=1e-4, atol=1e-5)
        traced.save(str(jit_path))
        torch.onnx.export(model, inputs, str(onnx_path), input_names=names,
                          output_names=["actions"], opset_version=17, dynamo=False)
        onnx.checker.check_model(str(onnx_path))
    print(f"Exported {jit_path} and {onnx_path}, inputs={dict(zip(names, [list(v.shape) for v in inputs]))}")
