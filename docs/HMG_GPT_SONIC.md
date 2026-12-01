# GPT + SONIC 在 HumanoidMimicGen Drill Lift 中抓取

2026-12-01 在现有隔离环境运行 `LMDrillLift`。GPT（`gpt-6-luna`）接收正面图像及仿真数值反馈，逐次给出移动速度、方向、右手腕目标位姿、手指闭合量和执行时长。SONIC 原生 planner 与策略网络在每个 50 Hz 控制周期生成 G1 的 29 个身体关节目标；右手 7 个手指关节由单独的位置伺服器按 GPT 的闭合量控制。没有回放示范动作；官方人类示范数据只用于取得场景 XML 和初始仿真状态。

## 本次结果

| 尝试 | GPT 决策次数 | 仿真时长 | 电钻最大抬高 | 官方任务成功 |
| --- | ---: | ---: | ---: | --- |
| 1 | 22 | 50.0 s | 约 0 m | 否 |
| 2 | 28 | 58.3 s | 0.044 m | 否 |
| 3 | 22 | 39.3 s | 约 0 m | 否 |
| 4 | 9 | 10.2 s | 0.379 m | **是** |

第 4 次在仿真 8.18 秒时首次满足 HMG 的成功判定，最终电钻高出初始位置 0.345 m；右手拇指、食指和中指与钻具接触。前三次失败的主要可观测问题是手腕目标跟随过慢，接近桌面时手指撞桌，或最后未形成稳定接触。第 4 次将手腕目标跟随上限从 0.08 改为 0.22 m/s，GPT 早期保持抬起的手腕目标，随后合手和上提。保留失败记录是为了说明这次成功并非零调参的首次运行。

[双视角成功视频](media/hmg_gpt_sonic_drill_success_20261201.mp4)展示正面和右手视角。源场景把机器人可视网格设成 10% 不透明度；分享视频基于已保存的 `qpos` 轨迹离线重渲染，并只把可视网格设为不透明，物理状态和任务判定未变。原始单视角视频仍保存在本机运行目录。

[成功结果 JSON](media/hmg_gpt_sonic_drill_success_20261201_result.json)与[GPT 决策轨迹 JSON](media/hmg_gpt_sonic_drill_success_20261201_decisions.json)提供逐步核查。失败尝试的结果见同目录 `hmg_gpt_sonic_drill_attempt{1,2,3}_20261201_result.json`。

## 复现入口与边界

在本仓库运行：

```bash
bash scripts/run_hmg_drill_api.sh --output runs/my_hmg_drill --max-decisions 26 --max-seconds 55
```

入口使用相邻目录的 `SONIC` 模型文件、`humanoidmimicgen` 源场景及其本地 `.venv`，读取本仓库 `.env` 中的 API 设置。代码见 `luna_sonic/sim/hmg_drill_api.py`。复现第 4 次的结果还取决于 GPT 的响应及仿真初始状态，不能保证每次成功。

这是一次 HMG 场景中的 GPT + SONIC 接口集成验证，不是标准 benchmark 成功率。这里只跑了一个场景初始状态和少量调试尝试，GPT 还获得模拟器提供的精确物体、手部位置及接触反馈；等待 API 时仿真暂停。尚未验证真实视觉估计、异步延迟、多种任务和种子上的表现。
