# 电钻抓取小模型与规则专家对照

从公开电钻分片抽取 21 条轨迹，按轨迹划分 15 条训练、3 条验证、3 条测试。头部 RGB 降至 96×72，状态采用 43 维关节位置。模型预测右腕 `action.eef[7:10]` 的三维平移。所有集合按 10 Hz 取样，划分在训练前固定。测试共有 480 帧，其中 106 帧的动作目标偏离该轨迹起始腕位超过 5 cm，记为运动段。误差为预测腕部目标与示范标签之间的欧氏距离。 [HumanoidMimicGen G1 数据集](https://huggingface.co/datasets/linkenv/humanoidmimicgen-g1-benchmark)

| 测试输入 | 全帧平均误差 | 运动段平均误差 | 运动段 P90 |
| --- | ---: | ---: | ---: |
| 沿用当前腕位 | 2.13 cm | 4.06 cm | 6.38 cm |
| 关节状态 | 0.42 cm | 1.37 cm | 2.35 cm |
| 头部 RGB + 关节状态 | **0.39 cm** | **1.26 cm** | **2.17 cm** |
| 同一视觉模型，打乱同类帧的图像配对 | 0.44 cm | 1.40 cm | 2.52 cm |

RGB 模型有 50,367 个参数。最佳训练轮次由验证集选定。图像配对打乱后运动段误差上升，说明这个模型使用了图像信息；留出只有三条同分片示范。

## SONIC 闭环

复用原有 RGB-D 规则专家，模型在最后靠近与合手前各提出一次腕部平移目标，用实时腕位与机器人姿态将它转换到执行坐标系，并把对规则目标的修正限制在 4 cm 内。走路、腕部朝向、合手时机、上提以及视觉选点由原流程提供。小模型测试使用本地选点，侧移条件与规则专家的选点相同。

| 条件 | 原场景 | 电钻横移 5 cm |
| --- | --- | --- |
| [RGB-D 规则专家](../hmg_ego_pick_20261201/README.md) | 成功，最高 37.6 cm | 成功，最高 34.7 cm |
| 规则专家 + 学到的腕部修正 | 失败，最高 4.5 cm | 成功，最高 36.8 cm |
| 规则负责前后，小模型修正左右和高度 | 成功，最高 36.3 cm | 成功，最高 34.9 cm |

模型提出的绝对腕部目标比规则目标靠后 16.5–21.2 cm，限幅后实际向后修正 3.3–4.0 cm。看到原场景失败后，追加诊断只屏蔽前后修正，原场景恢复成功。结果指向前后修正是该次失败的一项直接因素。训练示范与 SONIC 接近姿态、状态分布及标签接口的贡献仍需区分。各条件只运行一次，当前结果支持保留规则专家作为基线。

在横移 5 cm 的补测中，规则负责前后方向时，仿真 8.22 秒首次成功，结束时仍满足成功条件。同一侧移下三种方案均成功，单次抬升高度不足以比较哪种更稳。 [补测日志](mask_x_shift_result.json) · [补测视频](mask_x_shift.mp4)

[训练和留出结果](offline.json) · [原场景日志](nominal_result.json) · [侧移日志](shift_result.json) · [前后轴诊断日志](mask_x_result.json) · [侧移抓取视频](shift.mp4)

## 复现入口

示范来自数据集修订 `acf6b53853dd0199bf852286ca68067cc37472ff` 下的 `datasets/05_drill_lift/shard_000`。取 `offline.json` 中的 episode 编号，每条使用 `data/chunk-000/episode_NNNNNN.parquet` 和 `videos/chunk-000/observation.images.ego_view/episode_NNNNNN.mp4`，在本地数据目录中保存为同编号的 `NNNNNN.parquet` 与 `NNNNNN.mp4`。

```bash
env -u LD_LIBRARY_PATH ../humanoidmimicgen/.venv/bin/python -m luna_sonic.sim.hmg_wrist_learning \
  --data runs/hmg_xy_expert_data_20261201 --output runs/hmg_wrist_fit_new
bash scripts/run_hmg_ego_pick.sh --local \
  --expert docs/results/hmg_ego_pick_20261201/expert.json \
  --learned-wrist runs/hmg_wrist_fit_new/wrist.pt --shift-y .05 --output runs/hmg_wrist_shift_new
```

加 `--rule-forward` 可复现前后方向诊断，保留 `--shift-y .05` 运行侧移补测，去掉这一参数运行原场景。
