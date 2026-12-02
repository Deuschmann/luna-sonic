# 用 HMG 示范训练移动和动作两个专家

## 数据和输入

使用官方 HumanoidMimicGen G1 benchmark 的九个任务，每项取 `shard_000` 的 10 条轨迹，合计 **90 条**。每个任务按整条轨迹独立划分 6 条训练、2 条验证、2 条测试，共 54 / 18 / 18 条。将 50 Hz 示范下采样到 10 Hz 后，得到 8,673 / 2,835 / 2,977 个帧样本。解码时核对每条头部视频和关节动作表的帧数。 [数据集](https://huggingface.co/datasets/linkenv/humanoidmimicgen-g1-benchmark) · [固定修订、划分和文件散列](dataset_manifest.json)

两个模型各有独立权重。每个模型都读取当前和约 0.2 秒前的机器人头部 RGB（80×60）、当前 43 维关节角、同时间隔的 43 维关节角变化，以及任务标识。任务标识来自指令对应的九种训练任务。输入字段里没有物体位置、接触标志或仿真成功信息。

## 模型与损失

| 角色 | 监督目标 | 参数量 |
| --- | --- | ---: |
| 移动专家 | 每步在机器人自身坐标系中的平面速度、偏航角速度及骨盆高度，来自 `teleop.navigate_command` 与 `teleop.base_height_command` | 88,280 |
| 动作专家 | 两只手各 3 维腕部位置变化、3 维腕部旋转向量变化，以及 14 个手指关节位置目标，来自 `action.eef` 和 `action` | 96,816 |

各自用 3 层 CNN 将双帧 RGB 编码为 64 维，与关节输入和任务编码拼接，再用两层隐藏层的 MLP 一次预测 4 步动作。训练对按训练集归一化的动作做加权 Smooth L1。移动或操作活跃样本权重 3，其他样本权重 1。用 AdamW、学习率 0.0013，训练 14 轮，按验证损失分别选第 12 和第 13 轮。SONIC 权重沿用已有版本。

## 留出结果

| 指标 | 小模型 | 基线 |
| --- | ---: | ---: |
| 移动帧上的平面速度误差 | 0.0332 m/s | 零速度 0.1346 m/s |
| 活跃帧的双腕位置误差 | 1.49 cm | 保持当前腕位 5.33 cm |
| 活跃帧的双腕姿态误差 | 4.10° | — |
| 活跃帧的手指角度误差 | 0.0370 rad | 保持当前角度 0.0854 rad |

离线对比使用每次输出的第一步，分别统计移动和操作活跃帧。 [逐任务与汇总指标](offline.json) · [两份训练权重](expert_checkpoints.zip)

## 手动路由接入 SONIC

先看头部相机和自身状态，再手动选择专家与时长。手工输入没有米制物体坐标、手腕目标或关节角。动作来自新训练的两个模型，闭环中没有 GPT API 请求。

| 测试 | 实际输入序列 | 结果 |
| --- | --- | --- |
| 按按钮 | 移动 2.6 s → 动作 3.2 s → 同时调用 3.0 s → 动作 2.8 s → 停止 | 未按下，最终按钮位移 0，底座朝向变化 26.3°。 [视频](button/episode.mp4) · [输入](button/routes.json) · [判定](button/result.json) |
| 提电钻 | 移动 5.0 s → 同时调用 4.4 s → 停止 | 电钻未离桌，底座朝向变化 56.6°，电钻离开画面。 [视频](drill/episode.mp4) · [输入](drill/routes.json) · [判定](drill/result.json) |
| 按钮方向对照 | 原样重用第一行的调用，只固定起始朝向 | 最终朝向偏差降到 0.53°，按钮位移仍为 0。 [视频](button_heading_check/episode.mp4) · [判定](button_heading_check/result.json) |

两个主试验各用一个官方源场景初始状态，只有初始化读取源示范。离线验证衡量示范状态上的命令误差。闭环中专家持续接收自身执行后产生的新观测，动作误差会累积。固定朝向对照显示，仅修复偏航不足以解决本次按按钮。HMG 示范与 SONIC 执行时姿态分布和控制响应的差异仍待单独检验。

## 复现

```bash
python scripts/fetch_hmg_expert_data.py --output runs/hmg_learned_expert_data
env -u LD_LIBRARY_PATH ../humanoidmimicgen/.venv/bin/python -m luna_sonic.sim.hmg_learned_experts \
  --data runs/hmg_learned_expert_data --output runs/hmg_learned_experts_fit
bash scripts/run_hmg_learned_experts.sh --task 02_push_button \
  --checkpoints runs/hmg_learned_experts_fit --output runs/hmg_learned_experts_button
```

运行时每次读取新图像，消耗一个动作块的前两步，再重新预测。手工路由输入用 `{"expert":"move","seconds":2.6}`、`action`、`both` 或 `stop`。两个专家输出模型预测的小步目标，SONIC 跟踪身体目标，手指读取独立的角度预测。每次路由前日志保存相机帧和本体状态，HMG 官方成功判定单独记到结果。
