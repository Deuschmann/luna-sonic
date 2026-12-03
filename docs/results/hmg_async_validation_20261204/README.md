# 异步提钻验证

2026-12-04，北京时间。沿用 HumanoidMimicGen `05_drill_lift` 的同一初始场景。目标是验证在 GPT 或 Vision-Jev 推理期间继续推进仿真时，机器人能否完成提钻并通过官方终态判分。

**异步提起已验证，终态持握未通过。** 实际完成六个异步回合，五轮复用策略，一轮重新调用真实 GPT。前五轮官方成功步数为零，最后一轮提起电钻，官方判分累计通过 43 步，但终态已经失去抓握。固定节拍的阳性结果仍有效。各轮有控制改动和推理耗时波动，成绩用于定位故障。

## 对照设计

- [固定节拍阳性对照](../hmg_visual_takeover_20261204/online_f_result.json) 在 18.9 秒仿真后通过，抬高 24.74 cm。该轮等待推理时暂停仿真。
- `--calibrated-profile` 将同一站距、可达范围和每 12 步采集头部 RGB 的设置用于异步运行。第一轮复用[阳性轮的真实 GPT 策略](reused_strategy.json)，并运行真实的 Vision-Jev 本地推理。两个回合的策略、抓取参数和场景相同，异步调度改变了动作提交时刻。官方判分只用于独立评估。
- `--stabilize-reach` 首次选到够得着的伸手动作后保持站位，在落到可达区域之外时重新开放行走。根据本体编码器和 IMU 估算的腕姿态，小幅修正腕部参考。腕部位置和姿态都满足条件时提供合指，夹持证据不足时拒绝抬升。

## 基线结果

异步匹配对照推进了 43.0 秒仿真，Vision-Jev 推理期间物理推进 983 步。机器人到达桌前，5 次从伸手切回走路，接受 7 次抬腕避让和 6 次对齐，未进入合指，成功步数为零。本轮局部推理中位数 0.797 秒，43 秒仿真对应 82.09 秒墙钟时间。见[录像](async_matched.mp4) · [逐动作日志](async_matched_events.jsonl) · [判分](async_matched_result.json)。

对先前轨迹的离线腕部检查显示，合指时阳性轮俯仰约 +2.9°，此前异步失败样例为 −8.7° 或 −18.5°。异步样例的站位和接触也发生变化，回放只能确认这些可观测差异。这些角度和接触记录来自离线评估，未送入控制。见[离线审计](previous_grip_audit.jsonl)。

## 修正与复测

- **保持站位并纠正腕姿态。** 40 秒内手臂伸出后不再回到导航，执行 18 次对齐。最后六个局部观测的俯仰误差都小于 1.5°，同时腕部位置误差仍为 8.0–8.6 cm，合指条件未成立。官方成功步数为零。见[录像](async_stabilized_valid.mp4) · [末段传感器记录](stabilized_tail_sensors.json) · [原始判分](async_stabilized_valid_result.json)。
- **增加站位恢复。** 连续对齐进展过低时允许短程重接近，按本体估计的前进距离停下，停止走路后等待姿态稳定再伸手。本轮推进到合指，五次试抬均在提交时因夹持证据不足而被拒绝，官方成功步数为零。见[录像](async_reposition.mp4) · [逐动作日志](async_reposition_events.jsonl) · [原始判分](async_reposition_result.json)。
- **校准闭合位置。** 从阳性轮的 RGB 定位与腕部编码器测量得到手柄相对腕部的偏移。合指时保持当前腕目标，夹持失败仍由模型选择单独的重抓动作。复用 GPT 策略的异步轮次执行四次合指，四次试抬仍因夹持证据不足被拒绝，官方成功步数为零。见[录像](async_contact.mp4) · [逐动作日志](async_contact_events.jsonl) · [原始判分](async_contact_result.json)。

同一套新闭合参数在取消模型推理时延、固定每 45 步从当前可行动作中选取动作的物理诊断里，可以短时提钻。第 945 至 1125 步间的抽样通过官方判分，第 1170 步抽样已失去抓握。该结果只验证接触动作在一个时序下可行。见[诊断采样](calibrated_contact_physics.jsonl)。

## 真实 API 的完整异步验证

真实 GPT 在约 5.53 秒墙钟时间后返回策略，此时仿真已推进 151 步。Vision-Jev 共收到 48 次选择请求，推理挂起期间推进 1014 步。机器人完成四次合指和三次重抓，四次抬升都被夹持检查拒绝，终态未通过。48 秒仿真用时 91.13 秒墙钟，约为 0.53 倍实时。见[录像](live_end_to_end.mp4) · [判分](live_end_to_end_result.json) · [逐动作日志](live_end_to_end_events.jsonl)。

完整异步轮提出抬升时的指关节阻滞约 0.291–0.296 rad，下一观测已降至 0.048–0.062 rad。离线回放在四次合指后的第 50 步均未发现手指与电钻接触。空手合指对照在第 50 步也达到 0.291 rad，第 65 步降至 0.074 rad，第 72 步为 0.051 rad。该对照支持早期阻滞是闭合期间的伺服跟踪滞后。现将腕稳定版本的夹持门控延后至合指后第 65 步。用对照读数验证了早期阻滞会被拦，高阻滞持续到门控时仍允许抬升。前五个异步回合取自补丁之前。见[抬升前后读数](raise_contact_signals.json) · [空手闭合曲线](empty_closure.jsonl) · [离线接触核对](live_grip_audit.jsonl)。

## 门控修正后的异步回归

复用[完整异步轮实际得到的 GPT 策略](gate_strategy.json)，继续运行真实的 Vision-Jev，新增 API 请求为零。33 次本地选择期间有 745 个物理步在等待局部推理。第 1053 步首次通过官方判分，累计通过 43 步，约 0.86 仿真秒。随后失去抓握，36 秒终态未通过。后两次合指虽然出现约 0.29 rad 的早期信号，候选中仍只有保持或重规划，随后阻滞降至约 0.04 rad，菜单提供重抓。首轮合指后持续有阻滞，实际下发两次抬升。见[夹持期间的传感器和候选](gate_observations.json)。

门控前后的两轮初始提交时刻不同，不能将成功帧的增加单独归因于门控。结果验证该场景在异步本地决策下能够从桌面提起电钻，持握连续性仍不足。见[回归录像](async_grip_gate.mp4) · [判分](async_grip_gate_result.json) · [逐动作日志](async_grip_gate_events.jsonl)。

```bash
bash scripts/run_hmg_visual_loop.sh --task 05_drill_lift \
  --output runs/drill_async_gate_repeat --strategy-file docs/results/hmg_async_validation_20261204/gate_strategy.json \
  --calibrated-profile --stabilize-reach --seconds 36 --max-choices 52 --gpu 3 --video
```

腕部稳定方案有两次启动或程序中断，分别是共享 GPU 显存不足和布尔值序列化错误。换卡、修复后均重跑。这两次中断单列，都没有计入任务判分对照。见[显存不足记录](async_stabilized_result.json)与[中断记录](async_stabilized_retry_result.json)。
