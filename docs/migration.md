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
python -m pip install -e source/adaptivetray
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

## 行为和兼容性

- 各阶段均使用带左右支架、D435 参考系的 F4。28 维动作按 F4_POLICY_JOINTS 排序，SDK 顺序单独保留。控制周期 0.02 s，托盘中心相对骨盆为 (0.3405, 0, 0.2322) m。
- 阶段 1a 和 1b 共用环境。仅 1a 的算法配置包含 14 个双臂关节的正则项。阶段 3 和 4 使用 Transformer、FiLM 配置。RSL-RL 5.0.1 提供配置依赖，单策略格式与自定义字段仍需要后续迁移的 Runner。
- 自定义管理器在项目内实现。延迟在噪声、裁剪、缩放之后和历史拼接之前生效，按环境独立重置。track_only 为真且延迟为 0 时只记录。连续违例满 1 秒时按超时处理，恢复后重新计时。
- 圆柱缩放存储于当前场景的物体上，重置和顶面坐标读取同一个高度比例。旧实现依赖定制事件管理器和模块全局变量。
- 新实现显式读取组合观测的 cfg.params。旧实现只在调用时传入这些参数，内部却使用构造默认值。此处启用了配置指定的噪声、裁剪和缩放，包括教师角速度 0.2、线速度 0.5、学生姿态噪声标准差 0.2 rad。对比旧实验时需考虑这一差异。
- 原始 D435 链接没有指定质量和惯量。导入器会提示并补充小惯量，未调整原始 URDF。真实相机质量和安装误差需要单独标定。
- 本机 pip check 报告依赖约束冲突。Isaac Sim Kernel 5.1 固定 FastAPI 0.115.7，它要求 Starlette 小于 0.46。官方 Lab 固定 Starlette 0.49.1。保留 Lab 版本完成仿真验证，未验证 Web 服务。
- 原项目许可保留在 LICENSE，Isaac Lab 许可见 LICENSES/IsaacLab.txt。机器人模型需遵守原资产的使用授权。

## 验证记录

RTX 5090，cuda:0，使用 zero_agent.py 逐个创建五个任务的训练和 Play 环境。每项 4 个环境、64 个控制步。10 个组合都完成了 reset 和 step，观测维度与 README 一致，奖励和观测均为有限值。第三阶段 Play 首次加载停滞，第四阶段 Play 有一次 Kit 启动崩溃，单独重试后均通过。未确定这两次启动异常的原因。

tests/test_f4.py 的 4 项检查和 tests/check_managers.py 通过。未进行策略训练、加载旧模型、4096 环境压力测试或 GUI 渲染评估。下一步先迁移基础 PPO、双臂正则和训练入口，验证第一阶段短训练及检查点保存、回放，再接入 FiLM 教师和学生网络。
