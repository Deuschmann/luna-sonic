# HumanoidMimicGen 九任务 GPT + SONIC 首轮

本入口将已有单个电钻场景扩展到官方发布的全部九个 G1 任务。首轮每个任务执行一次，保存成功和失败，不挑选最佳尝试，也不将单场景覆盖率解释成泛化成功率。

本次实际运行的全部视频、通信补跑和任务结果见 [九任务汇总](results/hmg_nine_20261201/README.md)。累计 206 次请求、184 次有效决策，九任务均进入过物理控制；不代表九任务全部成功。

## 运行

在 `luna-sonic` 根目录：

```bash
# 不调用 API：九个场景分别加载、执行 0.4 秒 SONIC 站立并生成画面
bash scripts/run_hmg_benchmark.sh --smoke --output runs/hmg_smoke_new

# 实际 GPT + SONIC，九任务顺序执行
bash scripts/run_hmg_benchmark.sh --output runs/hmg_nine_new

# 两任务并行；子进程仍通过上述脚本设置本项目的隔离环境
python3 -B -m luna_sonic.sim.hmg_parallel --workers 2 --output runs/hmg_nine_parallel_new

# 网络不稳定时，最多两次重连；每次请求（包含失败）均计入总上限
python3 -B -m luna_sonic.sim.hmg_parallel --workers 2 --api-timeout 90 \
  --api-retries 2 --max-requests 24 --output runs/hmg_nine_resilient_new

# 单任务；输出目录必须不存在
bash scripts/run_hmg_benchmark.sh --task 02_push_button --output runs/hmg_button_new

# 后续需要随机初始化时，用官方环境 reset；不再加载示范初始状态
bash scripts/run_hmg_benchmark.sh --initialization reset --seed 1 --output runs/hmg_seed1_new
```

复用相邻 `humanoidmimicgen/.venv` 与 `SONIC` 权重，读取本仓库 `.env` 的已有 API 设置。CPU ONNX 推理与 Mesa/EGL 软件渲染，串行执行，不占 GPU。线程、代理和渲染变量只影响本次进程；缓存和临时文件在 VLA 目录。每个任务单独子进程，异常后保留记录并继续下一个。

渲染入口根据 `EGL_MESA_device_software` 标识查找软件设备，而不是假定设备 0。这样即使服务器暴露多张 GPU，RoboSuite 也不会误选硬件设备；找不到软件设备时显式报错。

本次首轮在用户要求下从顺序执行切换为两任务并发，调度变更记录在 `manifest.json` 中。已经开始的任务继续执行，已完成的任务不重复运行；控制器、提示词和每任务次数上限不变。并发时的墙钟延迟不用于与串行或论文数据直接比较。`hmg_parallel` 对已有目录只跳过已完成任务；遇到没有结果的旧目录会停止并要求核查，防止重复 API 调用。

本次遇到间歇性的 API 超时和连接失败。正常结束的任务不重跑；通信中断的尝试保留在独立目录。补跑增加了可选的请求超时与有限重连，失败请求也计入预算，收到有效回复前不执行新动作。`network_errors` 和 `request_budget` 写入每任务结果，不能把通信异常计作完整的机器人任务失败。

## 首轮固定协议

- 九任务：地面抬箱、按按钮、桌面抬箱、推货架、抬起电钻、电钻搬运放置、箱子上架、从支架取电钻、绕障取电钻。
- 每个任务使用官方人类示范的第一帧状态及 XML。其余示范状态和动作不输入控制器。源数据仓库 `linkenv/humanoidmimicgen-g1-source-demo-replay`，本次新增下载固定修订 `8553b2736497f41562bdf2476348b815fef68950`。各文件 SHA-256 记录在本地下载清单和每任务结果中。
- 每任务最多 24 次 GPT 决策、60 秒仿真、900 秒墙钟时间。停止条件为模型结束、连续 1 秒官方成功、达到上限或出错。失败不自动重试；如果以后调整协议或提示词，另开目录运行。
- `success` 表示物理步进后至少一次满足官方任务谓词，沿用官方示例的 any-success 统计口径；另外记录 `final_success`、首次成功时间和最长连续成功时间，避免把瞬间触发等同于稳定完成。初始化时已成功的场景拒绝纳入。
- MuJoCo 3.2.6，SONIC 50 Hz，物理 500 Hz、implicitfast、80 次迭代。沿用已成功的电钻适配器设置，原始场景求解器设置也写入结果；这不声称与官方基线执行条件完全相同。
- GPT 获取正面 RGB、模拟器真值（身体、双手、物体、接触、对象关节）与官方成功谓词及其子条件反馈。等待 API 时仿真暂停。没有复现纯视觉策略、实时异步循环或官方 Diffusion Policy 基线。
- 所有 29 个身体关节目标来自 SONIC，手指由独立位置伺服执行。没有 IK 覆盖、吸附、物体焊接或逐帧设置物体位置。机器人可视网格设为不透明，只改变画面。

## GPT 指令

`mode / speed / movement_yaw / facing_yaw / height` 指定站立或行走、速度、移动方向、朝向和骨盆高度目标。`height=-1` 保留规划器默认高度。

左右手分别提供 `*_grasp_position`（世界坐标的腕部参考点）、`*_wrist_quaternion`（世界坐标 wxyz）、`*_hand_closure`（0 张开、1 闭合）。手部位置与姿态必须同时为 null 或同时有效；null 恢复自然行走参考。手部目标平移上限 0.22 m/s，姿态平滑插值。`seconds` 指定执行时长，`done` 结束，`rationale` 只用于解释。

提示词包含接口几何说明和电钻腕部偏移经验，箱子任务允许双手控制；没有给定完整示范轨迹。初始状态、这种任务知识和精确反馈都必须在后续研究中披露。

## 产物

总目录有 `manifest.json`、`summary.json`、`SUMMARY.md`。每个任务有：

- `result.json`：成功状态、终止原因、版本、代码/源数据散列、API 次数、仿真和墙钟耗时。
- `api_decisions.json`：实际请求状态、模型输出、响应 ID、token 用量及延迟；不包含 API 密钥。
- `observations.json`、`planner_calls.json`、`trajectory.npz`：逐步反馈、SONIC 规划记录、qpos/qvel、原始策略动作和身体目标。
- `episode.mp4`、`initial.png`、`api_observation_*.png`：实际物理运行的视频和输入画面。视频 5 fps，按仿真时间播放；成功标记显示当前帧状态，不在失败后持续亮起。

视频和精简结果汇总上传 GitHub；大轨迹和逐帧日志保存在本机 `runs/`。
