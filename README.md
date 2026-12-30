# AdaptiveTray

F4 人形机器人托盘运输，使用 Isaac Sim 5.1.0 和官方 Isaac Lab 2.3.2。包含四阶段训练、回放和策略导出。

## 环境配置（Conda）

```bash
# 在 AdaptiveTray 项目根目录执行
conda create -n adaptivetray python=3.11 -y
conda activate adaptivetray
python -m pip install --upgrade pip
python -m pip install 'setuptools==80.10.2' 'wheel==0.45.1'

python -m pip install torch==2.7.0+cu128 torchvision==0.22.0+cu128 torchaudio==2.7.0+cu128 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install 'isaacsim[all,extscache]==5.1.0' --extra-index-url https://pypi.nvidia.com

# 已有 Isaac Lab 源码时，可提前设置 ISAACLAB_DIR 指向仓库根目录
ISAACLAB_DIR="${ISAACLAB_DIR:-$CONDA_PREFIX/src/IsaacLab}"
if [ ! -d "$ISAACLAB_DIR/source/isaaclab" ]; then
  git clone https://github.com/isaac-sim/IsaacLab.git "$ISAACLAB_DIR" && \
    git -C "$ISAACLAB_DIR" checkout --detach f73c33173801f5f8afea4142482e47b7710c2b75
fi

python -m pip install -e "$ISAACLAB_DIR/source/isaaclab" -e "$ISAACLAB_DIR/source/isaaclab_assets" \
  -e "$ISAACLAB_DIR/source/isaaclab_tasks" -e "$ISAACLAB_DIR/source/isaaclab_rl[rsl-rl]" \
  'rsl-rl-lib==5.0.1' 'onnx==1.24.0' 'moviepy==2.2.1' \
  -e 'source/adaptivetray[export,video,test]'
```

## 本机运行

```bash
conda activate adaptivetray
python scripts/list_envs.py
python scripts/zero_agent.py --task AdaptiveTray-F4-Distillation-v0 \
  --num_envs 4 --device cuda:0 --headless --steps 64
```

使用 `--play` 加载对应的 Play 环境配置。查看场景时去掉 `--headless`，增加步数即可。脚本只发送 28 维零动作，机器人可能摔倒。它会检查关节顺序、观测维度、奖励及观测的有限性，成功时打印 `PASS`。

| 阶段 | Gym ID | run_name | 观测 |
| --- | --- | --- | --- |
| 1a 双臂正则预训练 | AdaptiveTray-F4-Pre-Locomotion-v0 | pre_locomotion | 策略 465，价值 480 |
| 1b 全身行走 | AdaptiveTray-F4-Locomotion-v0 | full_body | 策略 465，价值 480 |
| 2 空托盘 | AdaptiveTray-F4-Steady-Tray-v0 | steady_tray | 策略 465，价值 480 |
| 3 单物体教师 | AdaptiveTray-F4-Steady-Object-v0 | object_teacher | 策略 465，价值 630，教师 32×114 |
| 4 FiLM 蒸馏 | AdaptiveTray-F4-Distillation-v0 | object_student | 同阶段 3，另有学生 32×100 |

第四阶段用 `d435_link` 坐标系下的物体顶面中心和四元数模拟相机测量，没有运行图像识别或 AprilTag 检测。

## F4 固定托盘蒸馏

固定托盘路线依次训练 `Fixed-Tray-Locomotion`、`Fixed-Tray-Object`、`Fixed-Tray-Distillation`。最后一步沿用固定托盘教师的策略 465 维、价值 600 维、教师历史 32×114 和 28 维动作，只训练学生编码器。学生历史为 32×100，每帧包括 93 维本体与指令信息，以及 7 维相机坐标系下的物体顶面中心和四元数。

相机安装位姿来自 `F4_revo2_tray.urdf` 的 `d435_link`。这里直接从仿真位姿计算相对变换，无需渲染 RGB-D 或传入相机内参。重新生成 URDF 后可运行 `python tests/check_fixed_tray_distillation.py` 检查相机连杆、坐标变换和关节顺序。

```bash
task=AdaptiveTray-F4-Fixed-Tray-Distillation-v0

# 首次蒸馏，从固定托盘教师加载
python scripts/rsl_rl/train.py --task "$task" --resume --load_run '.*_fixed_tray_object$' \
  --num_envs 1024 --max_iterations 10000 --device cuda:0 --headless

# 已有学生检查点时，从最新的 fixed_tray_student 继续训练
python scripts/rsl_rl/train.py --task "$task" --resume \
  --num_envs 1024 --max_iterations 1000 --device cuda:0 --headless

# 默认回放学生，追加 --teacher 可对照同一检查点中的教师
python scripts/rsl_rl/play.py --task "$task" --num_envs 4 --real-time
python scripts/rsl_rl/play.py --task "$task" --export --headless --num_envs 1 --steps 16
```

## 训练

从项目根目录运行。每个阶段训练后先回放检查，满意后再进入下一阶段。下列环境数和轮数沿用原项目的训练示例，首次试跑可改为 8 个环境、2 轮并追加 `--experiment_name f4_smoke`，回放也使用同一实验名。

```bash
# 1a 双臂正则预训练
python scripts/rsl_rl/train.py --task AdaptiveTray-F4-Pre-Locomotion-v0 \
  --num_envs 4096 --max_iterations 10000 --device cuda:0 --headless

# 1b 可选，去掉额外双臂正则
python scripts/rsl_rl/train.py --task AdaptiveTray-F4-Locomotion-v0 \
  --resume --load_run '.*_pre_locomotion$' \
  --num_envs 4096 --max_iterations 1000 --device cuda:0 --headless

# 2 空托盘，跳过 1b 时把 full_body 换成 pre_locomotion
python scripts/rsl_rl/train.py --task AdaptiveTray-F4-Steady-Tray-v0 \
  --resume --load_run '.*_full_body$' \
  --num_envs 4096 --max_iterations 10000 --device cuda:0 --headless

# 3 单物体教师，冻结基础 Actor，训练 Transformer、FiLM、Critic 和动作标准差
python scripts/rsl_rl/train.py --task AdaptiveTray-F4-Steady-Object-v0 \
  --resume --load_run '.*_steady_tray$' \
  --num_envs 2048 --max_iterations 10000 --device cuda:0 --headless

# 4 蒸馏，只更新学生编码器
python scripts/rsl_rl/train.py --task AdaptiveTray-F4-Distillation-v0 \
  --resume --load_run '.*_object_teacher$' \
  --num_envs 2048 --max_iterations 10000 --device cuda:0 --headless
```

默认写入 `logs/rsl_rl/f4_locomotion/<时间>_<run_name>/`。原版 Runner 从 0 编号，首次更新保存 `model_0.pt`，之后每 500 轮和最后一轮保存模型，`params/` 下有环境、算法、部署参数和续训来源。使用 `tensorboard --logdir logs/rsl_rl/f4_locomotion` 查看训练曲线。

- **同阶段续训** 在原命令中加 `--resume`，移除指向上一阶段的 `--load_run`，恢复当前阶段最新权重、优化器和轮数。首次更新沿用检查点中的轮次编号。`--max_iterations` 是本次追加的轮数。仿真场景重新初始化。
- **跨阶段** 1a → 1b → 2 使用同一种 ActorCritic，默认延续优化器和轮次。2 → 3 加载并冻结基础 Actor，3 → 4 加载教师，两次切换都使用新优化器并从 0 计数。
- **指定权重** 用 `--checkpoint /绝对路径/model_500.pt`，或 `--load_run '目录名'` 加 `--checkpoint model_500.pt`。默认按目录时间和模型轮数选择，跳过无权重的运行。只有同一 F4 关节顺序和网络结构的模型才可迁移。`--weights_only` 仅跳过优化器恢复，同结构续训仍继承轮次。

## 回放与导出

自动选择对应阶段最新的检查点。若训练时自定义了运行名，使用 `--load_run` 指定目录。

```bash
python scripts/rsl_rl/play.py --task AdaptiveTray-F4-Pre-Locomotion-v0 --num_envs 4 --real-time
python scripts/rsl_rl/play.py --task AdaptiveTray-F4-Locomotion-v0 --num_envs 4 --real-time
python scripts/rsl_rl/play.py --task AdaptiveTray-F4-Steady-Tray-v0 --num_envs 4 --real-time
python scripts/rsl_rl/play.py --task AdaptiveTray-F4-Steady-Object-v0 --num_envs 4 --real-time
python scripts/rsl_rl/play.py --task AdaptiveTray-F4-Distillation-v0 --num_envs 4 --real-time

# 导出第四阶段学生策略
python scripts/rsl_rl/play.py --task AdaptiveTray-F4-Distillation-v0 \
  --export --headless --num_envs 1 --steps 16 --device cuda:0
```

第一、二阶段回放会自动导出。第三、四阶段加 `--export` 导出。第四阶段默认运行学生，追加 `--teacher` 可对照教师。录像使用 `--video --video_length 300`，保存至运行目录的 `videos/play/`。导出会更新 `exported/policy.pt` 和 `policy.onnx`，第四阶段的教师导出使用文件名 `teacher`。导出为单机器人确定性策略，输出 28 维动作，动作缩放、偏置和关节映射见 `params/deploy.yaml`。

| 策略 | 按顺序传入的 float32 张量 |
| --- | --- |
| 1a、1b、2 | policy_obs [1,465] |
| 3 或 4 的教师 | history [32,1,114]，policy_obs [1,465] |
| 4 的学生 | history [32,1,100]，policy_obs [1,465] |

历史从旧到新。策略观测按观测项分别拼接 5 帧，编码器输入按时间排列 32 帧。模型不包含视觉检测、硬件通信或执行器控制。

## 测试

```bash
python -m pytest -q tests
python tests/check_managers.py
# GPU 全流程验证，逐个启动 10 次 Kit，检查点保存在临时目录
python tests/check_training.py
```

[迁移说明](docs/migration.md) 记录安装步骤、文件对应关系和验证范围。
