# AdaptiveTray

F4 人形机器人的托盘运输任务，使用 Isaac Sim 5.1.0 和官方 Isaac Lab 2.3.2。当前包含 F4 资产、四阶段环境、算法参数和零动作测试。自定义 PPO、FiLM 网络、Runner、训练和策略回放脚本留到下一批迁移。

## 本机运行

```bash
conda activate adaptivetray
cd /home/dai/Projects/AdaptiveTray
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

## 测试

```bash
python -m pytest -q tests/test_f4.py
python tests/check_managers.py
```

[迁移说明](docs/migration.md) 记录文件对应关系、安装步骤、兼容性和验证范围。
