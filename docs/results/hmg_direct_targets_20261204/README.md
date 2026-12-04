# Vision-Jev 数值目标直连 SONIC

2026 年 12 月 4 日，北京时间。使用同一个 HumanoidMimicGen 桌面提钻初始场景和已有 Vision-Jev 权重。本轮把高层目标固定为任务文字，GPT API 调用为零。

Vision-Jev 读取头部 RGB、机器人里程估计、右腕相对位置和手指编码器，直接给三个目标。

| 字段 | 数值含义 |
| --- | --- |
| `walk` | 底座前向、左向速度，单位 m/s |
| `wrist` | 右腕前向、左向、向上位移，单位 m |
| `grip` | 0 到 1 的闭合量 |

执行端沿用 SONIC 和手指伺服，固定腕部朝向，做限幅、工作空间检查与超时停走。模型输入没有电钻坐标，官方判分与物体状态只用于评估。等待本地推理时仿真继续推进。

| 运行 | 本地回复 / 执行 | 运动输出 | 官方终态 | 记录 |
| --- | ---: | --- | --- | --- |
| 提钻提示，35 仿真秒 | 20 / 15 | 底座、腕部为零，闭手 | 未通过 | [录像](live.mp4) · [动作日志](live_events.jsonl) |
| 改为先靠近，27 仿真秒 | 13 / 2 | 底座、腕部为零，开手 | 未通过 | [录像](approach_prompt.mp4) · [动作日志](approach_prompt_events.jsonl) |
| 修正 SONIC 起始姿态后重测先靠近，22 仿真秒 | 11 / 6 | 底座、腕部为零，开手 | 未通过 | [录像](initialized.mp4) · [动作日志](initialized_events.jsonl) |
| 固定速度执行对照，8 仿真秒 | 20 / 20 固定指令 | 先等待约 2 秒，再反复给 `walk=[0.24,0]` | 仅检查向前走 | [录像](motor_check_final.mp4) · [动作日志](motor_check_final_events.jsonl) |

三轮在线模型合计 44 个回复都给出零底座速度和零腕部位移。改文字后手指从闭合变为张开。模型在起始姿态修正后的回合仍未发出接近指令。实验前用三张历史图像做过格式探针，模型复述了提示中的零值样例，在线实验已去掉样例。[探针记录](probe_output.jsonl)

执行对照从同一场景出发，底座沿初始前向轴前移 91.95 cm，向侧面偏移 1.48 cm。起始姿态未对齐时的初次速度对照同时出现较大侧移，见[初次对照录像](motor_check.mp4)与[结果](motor_check_result.json)。最终代码将相对行走方向在收到目标时转换一次，避免把每帧朝向变化传成重规划请求。这个修改仅影响非零速度目标。

单场景结果表明，现有 Vision-Jev 权重能回三个数值目标，在这些提示下没有生成用于接近和伸手的非零指令。执行对照只验证同一接口能驱动 SONIC 向前走，完整提钻和其他任务尚未通过这条数值接口。

```bash
bash scripts/run_hmg_visual_loop.sh --direct-targets \
  --task 05_drill_lift --output runs/hmg_direct_targets/retry --seconds 22 \
  --goal 'Approach the visible yellow and black drill while it is out of arm reach. Keep the right hand open while walking. When within reach, move the right wrist toward the handle, close only when fingers surround the handle, then lift and hold the drill.'
```
