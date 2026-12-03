# Luna + SONIC：反馈与异步决策框架

研究目标：让慢速上层决策依据执行反馈更新计划，同时让下层在等待期间处理局部变化，并正确接管新计划。

[项目工作日志](docs/WORKLOG.md)记录已完成工作、实验结果和复现资料。

**三层实验入口（2026-12-04）：** 已接通 GPT 策略 → 本地 Vision-Jev 0.8B 短动作选择 → SONIC，并实际检查异步交接。三次抬钻尝试均未成功，当前属于接入与控制诊断。见[实现与运行](docs/GPT_VISION_SONIC_IMPLEMENTATION.md)及[全部结果和视频](docs/results/hmg_visual_loop_20261204/README.md)。

第一人称 GPT 已调用同一组移动与动作专家完成按按钮和提电钻。 [双专家接口、实验结果和视频](docs/results/hmg_two_experts_20261202/README.md)

同一组专家已执行 HMG 其余七项，保存首轮、修正复测和动作诊断。 [七项实测、判定和视频](docs/results/hmg_two_expert_suite_20261202/README.md)

另用 HMG 九任务示范训练了移动与双手动作两个模型，记录了留出误差和手动路由的 SONIC 闭环结果。 [数据、权重与闭环视频](docs/results/hmg_learned_experts_20261202/README.md)

**本机新增（2026-11-30）：** 已实测 Luna API 决策 → SONIC 原生在线规划与全身控制 → G1 物理抓取。当前入口为 `bash scripts/run_g1_native_api.sh --output runs/g1_native_new`，使用相邻 `../SONIC` 的官方资产和权重。身体 29 个关节由 SONIC 生成，手指通过独立通道执行 Luna 的开合命令。运行方法、结果及限制见 [G1 仿真](docs/G1仿真.md)。等待 API 时暂停仿真，尚未将下述异步调度框架用于此入口。

**HumanoidMimicGen Drill Lift（2026-12-01）：** 已在官方 `LMDrillLift` 场景完成一次 GPT + SONIC 抓取，官方任务成功条件触发。双视角视频、GPT 决策轨迹、失败尝试与复现边界见 [HMG GPT + SONIC 抓取记录](docs/HMG_GPT_SONIC.md)。

**HumanoidMimicGen 九任务入口：** 新增双手控制与顺序评测，覆盖全部九个环境。运行 `bash scripts/run_hmg_benchmark.sh --output runs/hmg_nine_new`；协议、资源限制、输出及首轮评测边界见 [九任务评测说明](docs/HMG_BENCHMARK.md)。

**九任务运行记录（2026-12-01）：** 已完成全部九个任务的实际 GPT + SONIC 控制覆盖，含两路并行与通信故障补跑。最近记录中推货架终态成功，支架取钻仅瞬时触发成功，其他任务未成功或被 API 中断。全部视频、原始尝试与准确判定见 [九任务视频与结果汇总](docs/results/hmg_nine_20261201/README.md)，不作为多种子成功率。

初始版本提供**不依赖仿真的调度框架、离线逻辑示例、文献清单和 SONIC 模型结构源码切片**。以下离线示例仍独立保留；它们不是模型性能实验，也不是物理仿真。

## 流态复用实验

[研究分支 `research/flow-reuse-kinetix`](https://github.com/Deuschmann/luna-sonic/tree/research/flow-reuse-kinetix) 保存独立的 RTC/Kinetix 实验代码、事前协议、逐条件数据和[有效动作维度纠错后的接触任务报告](https://github.com/Deuschmann/luna-sonic/blob/research/flow-reuse-kinetix/experiments/results/20261201/ACTION_DIM_CORRECTION_RESULTS.md)。该分支基于官方 Kinetix 仓库，有自己的 Git 历史，与本分支的 G1/SONIC 仿真分别运行。旧接球免仿真评分漏算推进器维度，已重新实验并保留旧数据供审计。

## 先看这两个文件

- [论文与开源链接](docs/论文与开源链接.md)：已有相关论文、作者代码、相似点及复现限制。
- [框架逻辑](docs/框架逻辑.md)：模块责任、反馈流、异步接管、四种基线和记录字段。

## 目录

```text
luna_sonic/
  types.py             观测、计划、运动意图及模块接口
  control.py           调度、触发、旧请求作废、接管检查、局部调整
  adapters.py          可选 Luna API 适配器；SONIC 参考生成/推理/输出接口
  demo.py              预设观测流 + 假决策器 + 记录器，不加载真实模型
third_party/sonic/     官方模型源码与结构配置，固定上游提交
scripts/              源码选择下载与校验
tests/                调度和接口行为检查
docs/                 文献及框架说明
```

## 本机逻辑检查

Python 3.10+，在仓库根目录执行；无需 GPU、仿真器、API Key 或安装第三方包。

```bash
python -m unittest discover -s tests -p test_coordination.py -v
python -m luna_sonic.demo --mode event_async
python scripts/fetch_sonic_source.py --check
```

可选择 `fixed_sync`、`fixed_async`、`event_sync`、`event_async`。`--local-correction` 另行开启启发式局部调整，默认关闭，避免与调度策略混在一起比较。命令只打印事件日志，不保存凭据、不控制机器人。

完整测试含可选 G1 仿真依赖，本机运行 `../MJZ_sonic/bin/python -m unittest discover -s tests -v`。其他环境可安装 `pip install '.[luna,sim]'`，并按 G1 文档准备相邻官方仓库的资产与权重。

## 初始调度框架的接入边界

- Luna：初始框架的 `LunaPlanner` 使用官方 Responses API 和结构化输出；模型默认 `gpt-6-luna`。G1 的 `NativeAPIPlanner` 为独立入口，已验证真实 API 决策及执行。
- SONIC：`SonicExecutor` 要求提供具体的参考运动生成器、初始化好的模型后端和输出端。当前只定义这些边界，未伪造 SONIC 的输入格式或通信协议。
- 模型切片：`third_party/sonic` 是官方源码，不是可直接执行技能的预训练模型；没有权重就不能得到有用的 SONIC 控制输出。原模型依赖 PyTorch、tensordict、Hydra/OmegaConf 等，本阶段没有安装。
- 当前只定义 `approach` 与 `hold` 两种技能接口，抓取、触觉和力矩控制尚未实现。`hold` 是抽象意图，不是已经验证的真实人形站稳控制器。

初始框架可安装 `python -m pip install '.[luna]'` 并通过环境变量设置 `OPENAI_API_KEY`；它不会自动读取 `.env`。G1 API 入口会读取根目录 `.env` 中的 `OPENAI_API_KEY`、`LUNA_MODEL` 和 `OPENAI_BASE_URL`。不要把密钥写进源码或提交到 Git。

## SONIC 源码来源

[NVIDIA 官方仓库](https://github.com/NVlabs/GR00T-WholeBodyControl)，固定提交 `1e1ec4f5f27e6c3e03048f693bd7c60cce04afda`。选择文件、原始链接、大小、SHA-256 均记录在 [SOURCE_MANIFEST.json](third_party/sonic/SOURCE_MANIFEST.json)。第三方文件保持原样，许可证和声明一并保留。源码采用上游 Apache-2.0 条款；模型权重另有许可，本仓库没有下载权重。

Luna–SONIC 的 G1 入口尚未形成跨任务 benchmark；本机 G1 成功案例不代表泛化成功率。独立研究分支里的 Kinetix 结果不能直接当作 G1/SONIC 性能。
