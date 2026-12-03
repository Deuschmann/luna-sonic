# GPT、Vision-Jev 与 SONIC 的实验入口

实现对应 [三层框架](GPT_JEV_SONIC_FRAMEWORK.md)。这是可运行的研究入口，任务能力以逐次物理运行结果为准。

## 模块

- `visual_control.py`：有界短动作词表、策略格式、任务与策略版本、过期回复检查。
- `visual_backends.py`：GPT 子目标规划与独立本地模型进程。策略只提供子目标、目标描述、约束和可选动作，不提供完整抓取脚本。
- `hmg_visual_adapter.py`：RGB、编码器、IMU 和足部运动学估计；将短动作转为 SONIC 参考。手指独立伺服。
- `hmg_visual_loop.py`：推进物理、接收异步回复、检查交接、保存轨迹与独立评估。
- `vision_jev_worker.py`：在专用解释器中加载本地模型，通过标准输入输出接收候选选择请求；不开放监听端口。

动作包括身体前后左右移动、转向、左右或双手的小幅平移与转动、手指开合、保持和请求重规划。单次身体移动最长 1 秒，其余指令时限为 0.4 秒，手部平移每次 2.5 cm。保持保留手部目标和闭合量；没有依赖物体类型的抓取阶段表。身体运动仍全部来自 SONIC，不直接覆盖其关节输出。

模型推理位于两个工作线程及独立本地模型进程，物理循环不等待请求返回。新策略接管后，旧策略下尚未返回的局部决策失效；位移、转向、腕位变化和观测年龄超限的回复也丢弃。没有有效策略、单步动作结束或模型提出保持时，执行层保持目标。异步不意味着机器人必须持续移动。

控制时间步为 20 ms，但软件渲染和 CPU ONNX 可能使实际墙钟速度慢于实时。日志同时保存仿真和墙钟时间；目前不宣称实现硬实时 50 Hz。

## 观测与评估边界

决策只接收独立渲染数据生成的头部 RGB、关节观测、IMU／足部运动学估计和已执行动作。该入口不读取深度图，不以仿真器物体精确坐标或碰撞身份决定动作。运动学估计有漂移，不能称为真实世界部署已验证。

官方成功条件只进入评估记录，不进入模型请求、不触发控制停止。GPT 声称任务完成时单独标记为 `planner_claimed_complete`，最后仍由评估器判断。独立 `MjData` 用于 RGB 和终态录像，运行初始化检查 RGB 捕获前后积分状态完全相同。

## 开放模型与运行环境

使用 [Vision-Jev](https://github.com/LMDHQ-0420/Vision-Jev) 的 0.8B 开放版本：

- 源码：`39b0e7ba798901ff4f948891972d4feca5aa159e`。
- [Qwen3.5-0.8B 基座](https://huggingface.co/Qwen/Qwen3.5-0.8B)：`2fc06364715b967f1860aea9cf38778875588b17`。
- [适配器和决策头](https://huggingface.co/LMDHQ-0420/vision-jev)：`b42c2f29eb6572f4a2ee31bd99d85d45ae8510c7`，仅 `vision-jev-0.8b`。

两种可选后端：`heads` 使用作者的 Choice 决策头和静态温度；`sft` 使用同一 LoRA 模型生成一个候选 ID。SFT 没有校准置信度，记录为 null，不赋予假概率。作者在静态任务上的置信度校准不适用于机器人动作。首个检查中 SFT 在三张场景图上表现更好，因此作为实验默认值；该小样本不是泛化评测。

源码放在相邻 `../Vision-Jev`，权重在 `../models/vision_jev`，共 1,813,530,174 字节。解释器为项目内的独立 Python 虚拟环境 `../MJZ_vision_jev/bin/python`，不是替换现有 Conda/HMG 环境。依赖版本见 [requirements-vision-jev.txt](../requirements-vision-jev.txt)。仿真继续使用既有 HMG 环境。没有修改系统 CUDA、驱动、共享代理或其他人的环境。

该工作进程只看到指定的一张 GPU，PyTorch 分配上限为该卡显存的 45%。CPU 线程限制为 2。GPU 编号默认 0，但共享服务器上运行前必须核对占用；这个限制不是资源预留或其他用户的调度锁。

## 运行

先核验已下载文件：

```bash
../MJZ_vision_jev/bin/python scripts/fetch_vision_jev.py --check
```

无 API、无视觉模型的短动作物理检查：

```bash
bash scripts/run_hmg_visual_loop.sh --task 05_drill_lift \
  --output runs/visual_smoke_new --seconds 8 \
  --scripted-primitives hold base_forward hold right_hand_up right_hand_forward right_fingers_close hold \
  --video
```

实际三层闭环（会调用项目 `.env` 配置的 GPT）：

```bash
bash scripts/run_hmg_visual_loop.sh --task 05_drill_lift \
  --output runs/visual_online_new --seconds 30 --max-requests 4 \
  --max-choices 50 --backend sft --gpu 0 --video
```

`--strategy-file` 可提供固定高层策略来单独检查实时视觉选择；这种运行明确标为 `fixed_strategy_live_vision`，不能计为 GPT 自主试验。各运行目录必须是新目录，保留失败与历史结果。

## 尚需验证

失败后的分层排查已新增[无 API 的行走、伸手与手指诊断](results/hmg_motion_diagnostic_20261204/README.md)，包含原始轨迹、视频及后续验收顺序。基础动作能够产生预期方向运动；接触抓取和局部决策仍未通过验收。

进一步的[错误归因报告](results/hmg_failure_attribution_20261204/README.md)精确重放最新失败轨迹，并用相同状态续行、去除交接保持和冻结画面探针分离调度、进展反馈、高层策略、局部可达性判断及腕部跟踪问题；本轮尚未修改在线实现。

模型的机器人视觉理解、连续动作决策、目标跟踪和抓取能力仍需场景测试。工作空间范围检查不是碰撞规划；RGB 与本体估计也不能保证检测所有碰撞或滑脱。当前接口和测试不代表九任务均已完成，也不代表已证明优于原有规则专家。后续实验应区分模型、控制适配和异步调度的作用。
