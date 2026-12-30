"""Fast checks that run without starting Kit."""

import ast
from pathlib import Path
from xml.etree import ElementTree

import gymnasium as gym
import pytest
import torch

import adaptivetray
from adaptivetray.tasks import TASK_IDS
from adaptivetray.utils.delay_buffer import StochasticDelayBuffer

PACKAGE = Path(adaptivetray.__file__).parent


def test_task_entries():
    assert len(TASK_IDS) == len(set(TASK_IDS)) == 8
    assert "AdaptiveTray-F4-Fixed-Tray-Locomotion-v0" in TASK_IDS
    assert "AdaptiveTray-F4-Fixed-Tray-Object-v0" in TASK_IDS
    assert "AdaptiveTray-F4-Fixed-Tray-Distillation-v0" in TASK_IDS
    for name in TASK_IDS:
        spec = gym.spec(name)
        assert spec.entry_point == "adaptivetray.envs:AdaptiveTrayRLEnv"
        for key in ("env_cfg_entry_point", "play_env_cfg_entry_point", "rsl_rl_cfg_entry_point"):
            module, cls = spec.kwargs[key].split(":")
            path = PACKAGE.parent.joinpath(*module.split(".")).with_suffix(".py")
            assert cls in {n.name for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef)}


def test_f4_assets():
    models = PACKAGE / "assets/models/F4"
    for name in ("F4.urdf", "F4_tray_holder.urdf"):
        root = ElementTree.parse(models / name)
        for mesh in root.iter("mesh"):
            path = (models / mesh.get("filename")).resolve()
            assert path.is_relative_to(models) and path.is_file(), path
    links = {link.get("name") for link in root.iter("link")}
    assert {"d435_link", "left_tray_holder_link", "right_tray_holder_link", "torso_link"} <= links
    joints = {j.get("name") for j in root.iter("joint") if j.get("type") != "fixed"}
    source = ast.parse((PACKAGE / "tasks/envs/steady_tray/locomotion_env_cfg.py").read_text())
    order = next(ast.literal_eval(n.value) for n in source.body if isinstance(n, ast.Assign)
                 and n.targets[0].id == "F4_POLICY_JOINTS")
    assert len(order) == len(joints) == 28 and joints == set(order)
    assert order[2] == "waist_roll_joint" and order[5] == "waist_yaw_joint"


def delay(**overrides):
    cfg = dict(delay_min_lag=2, delay_max_lag=2, delay_per_env=True, delay_hold_prob=0.0,
               delay_update_period=1, delay_per_env_phase=False)
    params = {k.removeprefix("delay_"): v for k, v in (cfg | overrides).items()}
    return StochasticDelayBuffer(**params, batch_size=2, device="cpu")


def push(buffer, data):
    buffer.append(data)
    return buffer.compute()


def test_delay_and_independent_reset():
    buf = delay()
    for step in range(5):
        output = push(buf, torch.full((2, 3), step))
        assert (output == max(0, step - 2)).all()
    buf.reset(torch.tensor([0]))
    output = push(buf, torch.full((2, 3), 5))
    assert output.tolist() == [[5]*3, [3]*3]
    buf.reset()
    assert (push(buf, torch.full((2, 3), 10)) == 10).all()


def test_delay_period_and_hold():
    buf = delay(delay_min_lag=0, delay_max_lag=3, delay_update_period=10)
    push(buf, torch.zeros(2, 1))
    first = buf.current_lags.clone()
    for _ in range(9):
        push(buf, torch.zeros(2, 1))
        assert torch.equal(buf.current_lags, first)
    held = delay(delay_min_lag=0, delay_max_lag=3, delay_hold_prob=1.0)
    for t in range(12):
        assert (push(held, torch.full((2, 1), t)) == t).all()
    with pytest.raises(ValueError):
        delay(delay_max_lag=1)
