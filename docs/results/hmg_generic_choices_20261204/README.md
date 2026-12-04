# Vision-Jev 选择通用短动作，SONIC 执行

2026 年 12 月 4 日，北京时间。沿用 HumanoidMimicGen 桌面提钻同一初始状态、Vision-Jev 0.8B 权重和此前数值接口的 SONIC 执行端。本轮固定高层任务文字，GPT API 调用为零。Vision-Jev 接收头部 RGB、机器人自身里程估计、腕部位置、手指读数和最近一次选中的动作。仿真器的物体状态及官方成功标记只用于评估。

局部模型从 13 个固定选项里选一个。底座沿前、后、左、右四个方向短走，右腕沿三轴正负方向各移动 5 cm，另有张手、闭手和保持。映射只生成底座速度、相对腕位移和手指开合量，腕部朝向沿用启动时的设置。实验没有电钻定位或抓取动作序列。画面左侧是第三人称供回看，右侧是模型使用的头部视角。贴字记录最近执行的指令。

## 初版对照

| 运行 | 执行 / 模型回复 | 实际选择与结果 |
| --- | ---: | --- |
| CPU，直接提钻提示 | 0 / 5 | 4 条超时拒绝，最后一条在结束时丢弃。推理用时中位数 10.39 秒。[录像](cpu.mp4) · [日志](cpu_events.jsonl) |
| GPU，直接提钻提示 | 45 / 45 | 保持 42 次，右腕左移 3 次，未选择行走或闭手，官方终态未通过。[录像](gpu.mp4) · [日志](gpu_events.jsonl) |
| GPU，提示先接近 | 45 / 45 | 前进 13 次、向前伸腕 30 次、向左伸腕 2 次，未闭手。终态前进 6.47 cm，官方终态未通过。[录像](approach.mp4) · [日志](approach_events.jsonl) |

初版从提交 `7a8534e` 可复现。两次 GPU 的本地推理用时中位数分别为 0.51 秒和 0.55 秒，等待期间继续执行物理步。接近提示轮里，13 次前进行走在下个动作到来前只持续 15–42 步，中位数 20 步（0.40 秒）。

## 完成短步的对照

同样的接近提示、动作表和模型权重。收到行走指令后先执行完整的 45 步（0.90 仿真秒），然后再从新画面请求动作。其余动作节拍沿用初版。

完整 0.90 秒短步轮在提交 `25966e1`。45 个回复全部执行，其中前进 10 次、向前伸腕 32 次、向左伸腕 3 次。底座沿初始朝向前移 12.05 cm，过程中最远前移 17.56 cm。模型仍未选择闭手，官方终态未通过。[录像](full_step.mp4) · [日志](full_step_events.jsonl)

把行走窗口改为 2.0 秒后，39 个回复中有 38 个执行，最后一个在回合结束后丢弃。执行动作包括前进 10 次、向前伸腕 26 次、向左伸腕 2 次。底座前移 1.199 m，最远前移 1.248 m。模型走到桌边后开始伸手，随后反复向前伸腕，始终没有选择闭手或抬腕。末态右腕与下发的腕部目标相差约 8.7 cm，电钻平移约 4.9 cm，未抬起，官方成功 0 步。位移数据来自独立评估，录像由该次已保存的 2,000 步仿真轨迹渲染。[录像](two_second.mp4) · [日志](two_second_events.jsonl) · [终态](two_second_result.json)

在这个初始场景，让 SONIC 执行足够长的一个短动作改善了接近，0.90 秒和 2.0 秒回合都选择了 10 次前进，实际前移相差约十倍。局部模型能用这套固定选项完成接近和伸手的切换，完整抓取仍未通过。长动作的响应代价及其他场景尚未评估。

```bash
bash scripts/run_hmg_visual_loop.sh --direct-targets --generic-choices \
  --device cuda --gpu 0 --task 05_drill_lift --seconds 40 --max-requests 45 \
  --output runs/hmg_generic_choices/retry \
  --goal 'Approach the visible yellow and black drill while it is out of arm reach. Keep the right hand open while walking. When within reach, move the right wrist toward the handle, close only when fingers surround the handle, then lift and hold the drill.'
```
