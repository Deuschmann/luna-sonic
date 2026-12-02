# HMG 全身示范的 SONIC 跟踪诊断

取 HMG 按按钮、提电钻的官方 `demo_1`，每项一个初始场景。SONIC 从记录的起始状态启动。每个 20 ms 控制步给原版 G1 编码器未来十帧的 29 个关节位置、关节速度和骨盆朝向，采样间隔 100 ms。用 SONIC 输出驱动身体，14 个手指的独立位置伺服器读取示范手指角度。MuJoCo 积分推进，示范后续的底座位置和物体状态只用于比较。GPT 和两个上一版 CNN 专家均未参与。 [SONIC 模型卡](https://huggingface.co/nvidia/GEAR-SONIC) · [跟踪脚本](../../../luna_sonic/sim/hmg_sonic_reference.py)

| 任务 | 身体 29 关节平均绝对误差 | 骨盆平面位移误差 | 右腕相对骨盆误差 | 右腕世界坐标误差 | 成功帧数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 按按钮 | 2.28° | 28.9 cm | 1.55 cm | 28.3 cm | 0 / 563 |
| 提电钻 | 3.08° | 90.6 cm | 1.52 cm | 89.8 cm | 0 / 591 |

各误差为逐帧均值。两次均保持站立并跑满时长。身体能跟上局部形状，但环境中的身体位置偏离显著。当前 G1 参考接口接收骨盆朝向，未用示范的骨盆平面位置作为跟踪条件。结果只覆盖当前接口和两个场景。 [按钮原始结果](button.json) · [电钻原始结果](drill.json)

同一源文件还用 HMG 官方播放器做了两种对照。记录状态逐帧回放确认示范本身通过。记录动作驱动物理时，两条轨迹均与存档状态发生偏离，按钮短暂成功，提电钻未成功。记录动作使用 HMG 默认物理配置，SONIC 使用仓库已有适配器的 2 ms 积分步长和 `implicitfast`。这些对照用于核查示范及回放条件，不能据此对两种控制器排名。 [官方回放输出](upstream_summary.txt)

## 对专家训练的影响

- SONIC 与 SuperMimic 都以参考动作驱动同一个全身跟踪策略。SONIC 使用仿真 PPO，SuperMimic 通过学习到的可微世界模型更新策略。两者可以作为训练和执行层的参考。 [SONIC](https://arxiv.org/abs/2511.07820) · [SuperMimic](https://arxiv.org/abs/2610.28480)
- 对本项目，移动和操作专家应该按任务目标学习全身协调，并在每个控制周期只提交一组一致的身体目标。操作可以学习调腿、转腰、伸手和手指之间的协调，覆盖按、推、抓、放多个任务。GPT 只从头部图像和本体状态决定目标与何时切换。本体状态也要供本地专家实时使用。
- 冻结 SONIC 的跟踪诊断显示，单靠局部姿态跟踪，无法保证手能到达场景中的目标。新执行专家需要在闭环里测量相对目标误差和官方任务判定。测试时机器人从自身相机和本体状态估计目标，评估时可读取仿真状态核对误差。下一阶段需测试加上局部目标反馈后，能否恢复到位和接触。

## 复现

使用仓库旁现有 SONIC 模型和 `humanoidmimicgen/.venv`。运行如下命令后，将 `--task` 及输出文件名替换为电钻任务 `05_drill_lift` 和 `drill.json` 即可复测另一项。

```bash
env -u LD_LIBRARY_PATH \
  LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 \
  MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 \
  __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2 \
  NUMBA_CACHE_DIR=../.cache/hmg-benchmark/numba \
  ../humanoidmimicgen/.venv/bin/python -B -m luna_sonic.sim.hmg_sonic_reference \
  --task 02_push_button --output runs/hmg_sonic_reference/button.json
```
