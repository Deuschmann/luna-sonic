# 接触前重规划对照

上一轮学习的全身策略没有调用 GPT。为了单独测更新时机，这次使用已经跑通过的规则专家和 SONIC。每轮重用同一组 GPT 曾返回的接近与按压指令。机器人到达预接触点后，在第 6.34 s 将控制面板横移 6 cm。各策略用同一初始场景和右手。GPT 只看头部相机及本体反馈，本地定位还用仿真 RGB-D 和理想相机位姿。面板平移量与按钮压入量由仿真评估器记录。 [原始指令来源](../hmg_two_experts_20261202/button/result.json) · [实验代码](../../../luna_sonic/sim/hmg_contact_refresh.py)

## 已核实的对照

| 方法 | 无位移峰值 | 面板向 +Y 移动 6 cm | 面板向 −Y 移动 6 cm |
| --- | ---: | ---: | ---: |
| 固定目标，沿用 5 cm 行程 | 1.38 cm | 0.00 cm | 0.00 cm |
| 接触前更新本地 RGB-D 目标 | 1.38 cm | 0.985 cm | 0.594 cm |
| 接触前额外调用一次 GPT | — | 0.985 cm | 0.594 cm |
| 更新本地目标，行程增加到 6.5 cm | — | 0.985 cm | 0.594 cm |
| 本地看到目标移动就重新接近 | — | 0.080 cm | **1.419 cm，终态成功** |
| 本地看到目标移动且受遮挡才重新接近 | — | 0.985 cm | **1.419 cm，终态成功** |
| 一次 GPT 调用，可选继续按压或重新接近 | — | 0.985 cm | **1.419 cm，终态成功** |

HMG 成功阈值为压入 1 cm。仅让 GPT 更新一次像素时，模型分别返回 `[553, 606]` 和 `[656, 596]`。两次响应耗时分别为 3.44 s 和 4.87 s，等待期间仿真暂停。本地方法和 GPT 方法回投成同一三维落点，两条按压曲线分别一致。将前推行程从 5 cm 改到 6.5 cm 后，固定目标仍然按空，重新定位后的峰值也没有提高。

重新接近后会用同一头部相机再次定位按钮，仍用原行程。看到移动就重新接近使 +Y 场景的峰值降到 0.080 cm，于是追加了按可见度触发的本地对照。原按钮区域有 419 个红像素，−Y 情况移到手后只剩 121 个，+Y 情况有 423 个。实验触发条件为红像素少于原来的 65% 且估计平移至少 3.5 cm。这个阈值是在观察 6 cm 情况后选的。

同一场景补测了 ±4.5 cm 平移。两种本地更新策略在 +Y 短暂压过阈值，峰值 1.356 cm，终态松开。−Y 两种策略均终态成功，峰值 1.447 cm。可见度策略在这两个补测条件均沿用短路径，训练全身专家上的迁移尚待验证。

## 一次 GPT 调用如何改变执行

开放 `press` 和 `reapproach` 后，−Y 的真实 GPT 调用根据两张图识别出右手遮挡，返回 `next_step=reapproach`。重定位并再次执行后，第 11.76 s 首次达标，峰值 1.419 cm，结束时 1.245 cm。相同场景只允许返回像素时，模型也描述了遮挡，执行器照原步骤按压，峰值为 0.594 cm。+Y 的 GPT 选择直接按压，峰值仍为 0.985 cm。两次具有动作选项的调用各用一次真实 API，分别耗时 4.19 s 和 3.25 s。 [调用前图像](gpt-recovery-before.png) · [GPT 看到的最新图像](gpt-recovery-current.png) · [重新接近成功视频](gpt-recovery-minus.mp4)

每组来自一个仿真初始状态，每个方案每个条件一次。 [所有结果及 API 输入输出](results.json) · [逐帧按压记录](button_traces.zip) · [固定目标视频](fixed-plus.mp4) · [GPT 只更新像素视频](gpt-plus.mp4) · [本地重站位视频](local-reapproach-minus.mp4)

## 复现

使用相邻 `humanoidmimicgen/.venv` 和 SONIC。以下示例在 +Y 平移时使用本地视觉。如果使用 `--mode gpt`，通过项目现有的 `.env` 调用真实 API。

```bash
env -u LD_LIBRARY_PATH \
  LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6 \
  MUJOCO_GL=egl EGL_PLATFORM=surfaceless LIBGL_ALWAYS_SOFTWARE=1 \
  __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=2 \
  NUMBA_CACHE_DIR=../.cache/hmg-benchmark/numba \
  ../humanoidmimicgen/.venv/bin/python -B -m luna_sonic.sim.hmg_contact_refresh \
  --mode visual --shift-y 0.06 --video --output runs/reproduce_contact_refresh
```
