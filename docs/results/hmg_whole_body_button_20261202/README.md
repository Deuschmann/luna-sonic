# HMG 按钮任务的全身专家原型

在同一组 HMG 按钮示范上训练两个方案。两者都读取最近两帧头部 RGB、43 个关节角、相邻控制步的关节角变化和 IMU 重力方向。相机以 10 Hz 更新，策略以 50 Hz 运行。训练和闭环中都用机器人相机，无物体坐标或接触成功标志作为模型输入。模拟器里的真实按钮压入量只用于评估。 [HMG 数据](https://huggingface.co/datasets/linkenv/humanoidmimicgen-g1-benchmark) · [代码](../../../luna_sonic/sim/hmg_whole_body_expert.py)

- **直接关节策略**输出 43 个关节位置目标，以实测关节角加学习残差。MuJoCo 使用 HMG 原生执行器配置。
- **动作参考策略**输出 31 个上半身参考角，以及平面速度、偏航角速度和骨盆高度。HMG 的预训练 HOMIE 控制器用本体反馈计算下肢目标并维持平衡。参考角包含腰部，执行时腰腿由 HOMIE 协调。

两者各用一个三层 CNN 加 MLP，通过 AdamW 和归一化 Smooth L1 拟合示范，按验证损失选模型。轨迹划分为训练 6 条、验证 2 条、测试 2 条。直接关节策略在测试示范状态上的 43 维平均命令误差为 0.0088 rad，保持当前关节角的误差为 0.0328 rad。参考策略在同一批状态上的上半身参考角误差为 0.0021 rad，平移速度分量误差 0.0088 m/s，偏航角速度误差 0.0142 rad/s。 [训练指标](training.json) · [数据清单](dataset_manifest.json) · [模型权重](weights.zip)

## MuJoCo 闭环

| 方案 | 场景 060 | 场景 108 |
| --- | --- | --- |
| 直接预测关节目标 | 1.94 s 摔倒 | 1.96 s 摔倒 |
| 学习动作参考 + HOMIE | 站立跑完 8.60 s | 站立跑完 8.44 s |
| 距按钮较近时启用动作参考策略 | 站立跑完 2.20 s | 站立跑完 2.04 s |
| 从起点回放原始关节目标 | 站立跑完 8.60 s | 7.38 s 摔倒 |
| 接触前一帧开始回放原始关节目标 | 后 3 帧峰值压入 0.65 cm | 后 3 帧峰值压入 0.52 cm |

以上均未达到 HMG 的 1 cm 成功阈值。近距离对照从两条示范的第 320 帧初始化，对应仿真第 6.4 s，按钮压入量为 0。接触前对照分别从第 354 和 350 帧初始化，记录中的下一帧均超过阈值。存档示范的峰值压入分别为 1.48 和 1.68 cm。每种方案每个场景运行一次。 [汇总结果](rollouts.json) · [原始轨迹](traces.zip)

HOMIE 解决了这两条模型执行中的跌倒，接触阶段仍需提高对位置误差的纠正能力。场景 060 冻结第一帧相机图像后仍走出近似的距离，也未触发按压。当前单次对照没有显示持续更新图像带来的任务收益。原始关节目标从接触前直接回放也未复现阈值跨越，说明需要把回放一致性与专家策略误差一起查。

视频左侧为机器人头部相机，右侧为外部评估视角。 [直接预测 060](direct-060.mp4) · [参考策略 060](reference-060.mp4) · [参考策略 108](reference-108.mp4)

## 复现

使用现有 HMG 虚拟环境和软件 EGL。示例为参考策略，从第 060 条留出轨迹起点运行。原始动作回放使用 `rollout --mode recorded --episode 60`，近距离对照加 `--start-tick 320`。如需限制 ONNX 运行时线程，可按进程设置 CPU 亲和力。

```bash
export MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2
export NUMBA_CACHE_DIR=../.cache/hmg-benchmark/numba
env -u LD_LIBRARY_PATH LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 \
  ../humanoidmimicgen/.venv/bin/python -B -m luna_sonic.sim.hmg_whole_body_expert \
  --task 02_push_button --data runs/hmg_learned_expert_data_20261202 \
  --output runs/reproduce_hmg_button_060 rollout --episode 60 --video \
  --checkpoint runs/hmg_whole_body_button_reference_fit_20261202/expert.pt
```

训练直接关节策略使用 `train --target joint`，训练动作参考策略使用 `train --target reference`。两种命令的输出目录各自指定。
