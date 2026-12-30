"""Check the F4 checkpoint contract without starting Isaac Sim."""
import pytest
import torch

from adaptivetray.rl.checkpoints import load_weights, resolve_checkpoint, validate_joints
from adaptivetray.rl.runner import act_inference, make_policy


def test_run_discovery(tmp_path):
    older = tmp_path / "2025_teacher"
    newer = tmp_path / "2026_teacher"
    older.mkdir()
    newer.mkdir()
    for i in (9, 11, 100):
        (older / f"model_{i}.pt").touch()
    (newer / "model_20.part").touch()
    assert resolve_checkpoint(tmp_path, ".*_teacher$") == older / "model_100.pt"
    assert resolve_checkpoint(tmp_path, ".*_teacher$", "model_9.pt") == older / "model_9.pt"
    with pytest.raises(FileNotFoundError):
        resolve_checkpoint(tmp_path, ".*_student$")


def test_wrong_joint_order():
    with pytest.raises(ValueError):
        validate_joints({"joint_names": ["roll", "yaw"]}, ["yaw", "roll"])


def model(name, critic_dim=630):
    params = dict(class_name=name, actor_hidden_dims=[16, 12, 8], critic_hidden_dims=[16, 12, 8],
                  activation="elu", init_noise_std=0.3)
    if name != "ActorCritic":
        params.update(adapter_type="film", ctx_dim=8, encoder_type="transformer", encoder_layers=1,
                      num_heads=2, encoder_dropout=0.0, adapter_hidden=8, use_gate=False)
    shapes = {"policy": [465], "critic": [480 if name == "ActorCritic" else critic_dim],
              "encoder": [32, 114], "student_encoder": [32, 100]}
    return make_policy({"policy": params}, shapes, 28)


@pytest.mark.parametrize("critic_dim", [630, 600], ids=["free_tray", "fixed_tray"])
def test_transfer_and_freezing(critic_dim):
    base = model("ActorCritic")
    teacher = model("AdaptedActorCritic", critic_dim)
    student = model("AdaptedStudentTeacher", critic_dim)
    assert not load_weights(teacher, base.state_dict(), "AdaptedActorCritic")
    obs = {"policy": torch.randn(2, 465), "encoder": torch.randn(2, 32, 114),
           "student_encoder": torch.randn(2, 32, 100)}
    torch.testing.assert_close(act_inference(base, obs), act_inference(teacher, obs))
    for key, value in teacher.named_parameters():
        if ".base." in key or key.startswith("action_head."):
            assert not value.requires_grad
    # Make the teacher depend on its history before testing the student mapping.
    with torch.no_grad():
        teacher.actor_body[0].mod[-1].weight.normal_()
    assert not load_weights(student, teacher.state_dict(), "AdaptedStudentTeacher")
    torch.testing.assert_close(act_inference(teacher, obs), act_inference(student, obs, teacher=True))
    assert all(p.requires_grad == key.startswith("student_encoder.") for key, p in student.named_parameters())
    assert act_inference(student, obs).shape == (2, 28)
    assert load_weights(student, student.state_dict(), "AdaptedStudentTeacher")


def test_partial_or_wrong_checkpoint_rejected():
    teacher = model("AdaptedActorCritic")
    state = model("ActorCritic").state_dict()
    with pytest.raises(ValueError):
        load_weights(teacher, state, "AdaptedActorCritic", inference=True)
    del state["actor.6.weight"]
    with pytest.raises(ValueError):
        load_weights(teacher, state, "AdaptedActorCritic")
    with pytest.raises(ValueError):
        load_weights(model("AdaptedStudentTeacher"), state, "AdaptedStudentTeacher")
