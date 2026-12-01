# 第一人称 GPT + 抓取专家 + SONIC

GPT 输入一张机器人头部 RGB 图像、机器人关节位置和速度、底座姿态和角速度、当前手指状态以及任务文字。它只调用一次，返回 `pick_right` 和画面中 0–1000 归一化的二维目标点。抓取专家根据 RGB 和深度定位电钻，用一条成功的 GPT + SONIC 历史轨迹拟合八段参考命令，并依据视觉目标更新手腕参考。SONIC 以 50 Hz 执行身体控制，手指由独立位置伺服器控制。

| 条件 | GPT 调用 | 最终成功 | 电钻最高抬升 |
| --- | ---: | --- | ---: |
| 原场景，GPT 选目标、视觉修正 | 1 | 是 | 37.6 cm |
| 电钻侧移 5 cm，颜色分割选目标、视觉修正 | 0 | 是 | 34.7 cm |
| 同一侧移，颜色分割选目标、固定手腕命令 | 0 | 否 | 0.28 cm |

原场景的 GPT 输出为 `pick_right`，目标点为 `[472, 104]`，理由为「桌面中央可见黄黑色电钻」。侧移对照中，专家从 RGB-D 估计目标横移 4.64 cm，并据此偏移手腕命令。两次侧移仅用于检验视觉调整的作用，使用相同的选点规则和同样的步态、执行时长。

[原场景视频](gpt_pick.mp4) · [侧移视频](shift_pick.mp4) · [GPT 输入图片](gpt_input.png) · [GPT 输入和输出记录](gpt_request.json) · [原场景结果](gpt_result.json) · [侧移结果](shift_result.json) · [固定目标结果](fixed_result.json)

本轮使用颜色分割、标定深度和单示范动作模板。阶段时长和步态沿用示范，专家能调整手腕目标，尚未学习何时转阶段或如何恢复抓取失败。运行时 GPT 和专家都不读取物体真值、接触真值或官方成功标志。专家的相机位姿和控制所用里程计仍由仿真提供理想值。官方成功由独立评估逻辑读取。原场景与参考示范使用相同的初始状态，侧移只覆盖一个方向和幅度。

## 数据集核对

| 数据 | 适用范围 |
| --- | --- |
| [HumanoidMimicGen G1](https://huggingface.co/datasets/linkenv/humanoidmimicgen-g1-benchmark) | 当前 MuJoCo 任务的首选。电钻抓取 1,005 条，首个分片 126 条。抽样的轨迹有 865 帧头部 RGB，和 865 行关节状态、腕部动作、导航命令一一对齐。还提供手部相机视频。 |
| [NVIDIA G1 Factory](https://huggingface.co/datasets/nvidia/G1-Factory-Benchmark) | Isaac Sim 遥操作，900 条、九种任务。电钻抓取和推货架各 100 条。电钻元数据确认有头部 RGB、43 维关节状态、14 维末端动作和导航命令。 |
| [G1 Dex3 Trash LocoManipulation](https://huggingface.co/datasets/mncai/G1_Dex3_Trash_LocoManipulation) | 118 条真机 G1 示范，含头部 RGB、43 维关节状态、SONIC v1.1 的 64 维运动 token 和三点遥操作参考。任务是单手拾取与投放。需要单独确认当前 SONIC 权重的 token 兼容性。 |
| [HIW-500](https://huggingface.co/datasets/BitRobot/HIW-500) | 大规模真机家庭任务，记录头部立体图像、腕部画面、关节、IMU、里程计和动作。适合按技能抽取真实子集。 |

HMG 第一个电钻分片用的是官方训练脚本固定的修订 `acf6b53853dd0199bf852286ca68067cc37472ff`。抽验的是 `episode_000000` 的头部 MP4 和 Parquet。首轮原型没有用这些公开样本更新参数。

## 复现

在项目根目录使用已有 HMG 隔离环境和相邻 SONIC 权重。

```bash
expert=docs/results/hmg_ego_pick_20261201/expert.json
bash scripts/run_hmg_ego_pick.sh --expert "$expert" --output runs/ego_pick_gpt
bash scripts/run_hmg_ego_pick.sh --expert "$expert" --local --shift-y .05 --output runs/ego_pick_shift
bash scripts/run_hmg_ego_pick.sh --expert "$expert" --local --shift-y .05 --fixed-wrist --no-video --output runs/ego_pick_fixed
```

如需重新拟合，用 `--fit runs/hmg_drill_gpt_sonic_20261201_v4` 代替 `--expert`。拟合依赖本地源运行的决策记录和保存的仿真状态轨迹，用这些离线生成参考视角和动作模板。
