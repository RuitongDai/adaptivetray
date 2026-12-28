"""Small end-to-end GPU test. Runs stay separate from normal experiments."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
STAGES = [
    ("Pre-Locomotion", "pre_locomotion"),
    ("Locomotion", "full_body"),
    ("Steady-Tray", "steady_tray"),
    ("Steady-Object", "object_teacher"),
    ("Distillation", "object_student"),
]


def run(script, task, root, *extra):
    args = [sys.executable, "-u", f"scripts/rsl_rl/{script}.py", "--task", f"AdaptiveTray-F4-{task}-v0",
            "--log_root", str(root), "--headless", "--device", "cuda:0", *extra]
    if script == "train":
        args.append(f"hydra.run.dir={root}/hydra/{task}")
    # Kit occasionally crashes while importing Warp, before registry lookup.
    # Never repeat a failed training or export once task setup has begun.
    log = root / f"{script}-{task}.log"
    for attempt in range(2):
        print(f"{script} {task}, attempt {attempt + 1}", flush=True)
        try:
            with log.open("w") as stream:
                subprocess.run(args, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                               check=True, timeout=120)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            output = log.read_text(errors="replace")
            if attempt or "Parsing configuration from" in output or "Crash detected" not in output:
                print(output[-4000:], file=sys.stderr)
                raise
            print("Kit crashed during startup. Retrying once.", flush=True)
            continue
        output = log.read_text(errors="replace")
        if script == "play" and f"Replay AdaptiveTray-F4-{task}-v0 steps=16" not in output:
            raise RuntimeError(output[-2000:])
        break


def check(root):
    previous = None
    states = {}
    # Original runners number from zero and resume at the stored iteration.
    final_iters = [1, 2, 3, 1, 1]
    adam_steps = [40, 80, 120, 40, 48]
    for (task, name), last, updates in zip(STAGES, final_iters, adam_steps, strict=True):
        args = ["--resume", "--load_run", f".*_{previous}$"] if previous else []
        run("train", task, root, "--num_envs", "8", "--max_iterations", "2", *args)
        model, = root.glob(f"*_{name}/model_{last}.pt")
        output = (root / f"train-{task}.log").read_text(errors="replace")
        for label in ("[INFO] Reward Manager:", "Track Only", "Learning iteration", "Total timesteps:", "ETA:"):
            assert label in output, (task, label)
        if last == 1:
            assert (model.parent / "model_0.pt").is_file()
        saved = torch.load(model, map_location="cpu", weights_only=True)
        states[name] = saved["model_state_dict"]
        cfg = yaml.safe_load((model.parent / "params/deploy.yaml").read_text())
        assert saved["iter"] == last
        assert {int(v["step"]) for v in saved["optimizer_state_dict"]["state"].values()} == {updates}
        assert len(cfg["joint_names"]) == 28
        assert sorted(cfg["joint_ids_map"]) == list(range(28))
        assert sum(t["width"] * t["history_length"] for t in cfg["observations"].values()) == 465
        previous = name
    for k, v in states["steady_tray"].items():
        if k.startswith("actor."):
            _, i, field = k.split(".")
            mapped = f"action_head.{field}" if i == "6" else f"actor_body.{i}.base.{field}"
            assert torch.equal(states["object_teacher"][mapped], v), k
    for k, v in states["object_teacher"].items():
        assert torch.equal(states["object_student"][k.replace("history_encoder.", "teacher_encoder.")], v), k
    for task, name in STAGES:
        run("play", task, root, "--num_envs", "4", "--steps", "16", "--export")
        for suffix in ("onnx", "pt"):
            assert list(root.glob(f"*_{name}/exported/policy.{suffix}"))
    print("PASS F4 training, checkpoint transfers, playback and export")


if __name__ == "__main__":
    with TemporaryDirectory(prefix="adaptivetray-") as tmp:
        check(Path(tmp))
