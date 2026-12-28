# F4 迁移说明

## 环境

已配置的本机 Conda 环境名为 `adaptivetray`。在另一台机器上复现时，准备 Python 3.11、Isaac Sim 5.1.0 和官方 Isaac Lab 2.3.2 源码。本机 Isaac Lab 为 `f73c33173`。以下步骤假设已在新环境安装 Isaac Sim，且已按其许可完成首次启动。

```bash
conda activate adaptivetray
cd /home/dai/Projects/AdaptiveTray
LAB=/home/dai/Projects/IsaacLab/source
python -m pip install torch==2.7.0+cu128 torchvision==0.22.0+cu128 torchaudio==2.7.0+cu128 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install 'wheel==0.45.1' 'setuptools<81' 'torch==2.7.0' 'torchvision==0.22.0' \
  -e "$LAB/isaaclab" -e "$LAB/isaaclab_assets" -e "$LAB/isaaclab_tasks" -e "$LAB/isaaclab_rl[rsl-rl]"
python -m pip install 'rsl-rl-lib==5.0.1' 'onnx==1.24.0' 'moviepy==2.1.2' -e 'source/adaptivetray[export,video,test]'
python -c 'import isaaclab, torch; print(isaaclab.__file__, torch.__version__, torch.ones(1, device="cuda") + 1)'
```

首次导入 URDF 时 Kit 可能联网下载导入扩展。确认打印的 Isaac Lab 路径指向官方仓库。无需在 PYTHONPATH 加入旧工程。

## 文件对应

以下相对路径分别从旧包 `source/steadytray/steadytray` 和新包 `source/adaptivetray/adaptivetray` 开始。来源是 SteadyTray 本地工作树，含尚未提交的 F4 文件。

| 旧文件或功能 | 新文件 |
| --- | --- |
| assets/model/F4 下的 URDF、meshes | assets/models/F4/ |
| assets/robots/f4.py | assets/robots/f4.py |
| tasks/envs/locomotion_env_cfg.py 与 f4_locomotion_env_cfg.py | tasks/envs/locomotion_env_cfg.py |
| tasks/envs/steady_tray_env_cfg.py 与 f4_steady_tray_env_cfg.py | tasks/envs/steady_tray_env_cfg.py |
| tasks/envs/steady_object_env_cfg.py 与 f4_steady_object_env_cfg.py | tasks/envs/steady_object_env_cfg.py |
| tasks/envs/f4_steady_object_distill_env_cfg.py | tasks/envs/distillation_env_cfg.py |
| tasks/agents 下的通用与 F4 PPO 配置 | tasks/agents/ppo_cfg.py、adapter_cfg.py、distillation_cfg.py |
| 任务注册及 MDP | tasks/envs/__init__.py、tasks/mdp/ |
| 旧版定制 Isaac Lab 的延迟与终止逻辑 | envs/manager_based_rl_env.py、managers/、utils/delay_buffer.py |

训练脚本的路径从项目根目录开始。算法实现位于新包的 `rl/` 下。

| 旧文件或功能 | 新文件 |
| --- | --- |
| scripts/rsl_rl/base/ppo.py | rl/base/ppo.py |
| scripts/rsl_rl/adapter/ 下的网络、PPO、蒸馏和存储 | rl/adapter/ |
| 基础和适配器 Runner | rl/runner.py |
| RSL-RL 2.3.3 的 ActorCritic、存储、归一化和辅助函数 | rl/base/、rl/utils.py |
| 观测分组、动作裁剪、超时标记 | rl/env_wrapper.py |
| 检查点检索和类型校验 | rl/checkpoints.py |
| TorchScript、ONNX 和部署配置 | rl/export.py、utils/export_deploy_cfg.py |
| 训练和回放入口 | scripts/rsl_rl/train.py、play.py、cli_args.py |
| 权重检查 | scripts/rsl_rl/utils/inspect_checkpoint.py |

## 行为和兼容性

- 各阶段均使用带左右支架、D435 参考系的 F4。28 维动作按 F4_POLICY_JOINTS 排序，SDK 顺序单独保留。控制周期 0.02 s，托盘中心相对骨盆为 (0.3405, 0, 0.2322) m。
- 阶段 1a 和 1b 共用环境。仅 1a 的算法配置包含 14 个双臂关节的正则项。阶段 3 和 4 使用 Transformer、FiLM 配置。RSL-RL 5.0.1 提供配置依赖，项目内的 Runner 直接读取 Isaac Lab 的观测字典，沿用旧版单策略模型格式，不依赖旧仓库或系统安装的 RSL-RL 2.3.3。
- 自定义管理器在项目内实现。延迟在噪声、裁剪、缩放之后和历史拼接之前生效，按环境独立重置。track_only 为真且延迟为 0 时只记录。连续违例满 1 秒时按超时处理，恢复后重新计时。
- 圆柱缩放存储于当前场景的物体上，重置和顶面坐标读取同一个高度比例。旧实现依赖定制事件管理器和模块全局变量。
- 新实现显式读取组合观测的 cfg.params。旧实现只在调用时传入这些参数，内部却使用构造默认值。此处启用了配置指定的噪声、裁剪和缩放，包括教师角速度 0.2、线速度 0.5、学生姿态噪声标准差 0.2 rad。对比旧实验时需考虑这一差异。
- 原始 D435 链接没有指定质量和惯量。导入器会提示并补充小惯量，未调整原始 URDF。真实相机质量和安装误差需要单独标定。
- 本机 pip check 报告依赖约束冲突。Isaac Sim Kernel 5.1 固定 FastAPI 0.115.7，它要求 Starlette 小于 0.46。官方 Lab 固定 Starlette 0.49.1。保留 Lab 版本完成仿真验证，未验证 Web 服务。
- 原项目许可保留在 LICENSE，Isaac Lab 许可见 LICENSES/IsaacLab.txt。RSL-RL 2.3.3 组件保留 BSD 许可，见 LICENSES/RSL-RL.txt。机器人模型需遵守原资产的使用授权。

## 验证记录

RTX 5090，cuda:0，使用 zero_agent.py 逐个创建五个任务的训练和 Play 环境。每项 4 个环境、64 个控制步。10 个组合都完成了 reset 和 step，观测维度与 README 一致，奖励和观测均为有限值。第三阶段 Play 首次加载停滞，第四阶段 Play 有一次 Kit 启动崩溃，单独重试后均通过。未确定这两次启动异常的原因。

## 训练与回放验证

- `tests/test_f4.py` 与 `tests/test_rl.py` 共 8 项测试通过，另有 `tests/check_managers.py` 验证延迟和终止逻辑。
- 五个入口按预训练、全身行走、空托盘、单物体教师、蒸馏顺序接续。每个任务 8 个并行环境、2 轮、每轮 24 个控制步。分别用 4 个环境回放 16 步。连续启动 Kit 时，教师和学生回放各出现过一次启动崩溃。两次堆栈均位于 Warp 导入阶段，使用相同权重单独重试均通过。测试脚本对任务配置加载前的 Kit 崩溃最多重试一次，单次测试限时 120 秒。训练、回放入口不会自动重试。避免同时启动多个同种子进程，测试期间两次 URDF 转换并行时出现过一次临时 USD 引用无法解析。
- 对三类算法分别从第 2 轮恢复到第 3 轮。逐张量核对了空托盘到教师的冻结 Actor，以及教师到学生的共享权重。蒸馏续训时只有 student_encoder 参数变化。默认关闭 DAgger，训练使用学生动作，目标为编码和确定性动作的两项均方误差。
- 五个任务均导出单机器人 TorchScript 与 ONNX。用 ONNX ReferenceEvaluator 与 TorchScript 对照，每个模型各取一组随机输入，最大绝对差约 1.5×10⁻⁷。第四阶段另验证了教师模式回放、导出和 MP4 录像。首次录像启动耗时较长，短片首帧可能为黑帧。
- 测试目录独立于正式训练日志。尚未做长期收敛、4096 环境压力测试、多 GPU 训练或 GUI 画质评估。旧工程未找到 F4 训练权重，未验证旧版实训模型。G1 专用的 MuJoCo、硬件通信和 AprilTag 部署程序未迁入。
