# HumanoidMimicGen 九任务运行汇总

GPT + SONIC 实际控制覆盖 **9/9 个任务**。
先完成九场景无 API 加载/步进/渲染检查，再执行实际模型控制。运行中按用户要求改为两任务并发。

后续[失败动作检查](../hmg_motion_audit_20261201/README.md)发现模式切换时存在明显关节目标跳变，以及手部目标跟踪不足。九任务覆盖不代表控制可靠；下方保留原始运行结果。
用户随后要求的[抬钻独立重试](../hmg_drill_user_retry_20261201/README.md)已完成：24 次请求全部正常，26.8 秒仿真仍未抓取成功。它单独统计，不并入下方历史批次。

API 出现间歇性超时和连接中断，通信异常的任务在独立目录补跑；正常结束但任务未成功的尝试没有重跑。
所有历史尝试都保留，下面展示各任务最近一次尝试，并提供原始结果入口。
总请求数（包含失败和重连）为 **206**，有效决策 **184**，未超过 216 次请求上限。

| 任务 | 最近结果 | 曾触发 / 终态成功 | 连续成功最长 | 仿真秒 | 有效决策 / 请求 | 视频与数据 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| 地面抬箱 | 未成功 | False / False | 0.00 s | 28.80 | 24 / 24 | [视频](../hmg_nine_firstpass_20261201/01_box_lift_floor.mp4) · [记录](../hmg_nine_firstpass_20261201/01_box_lift_floor.json) |
| 按按钮 | 未成功 | False / False | 0.00 s | 36.30 | 24 / 24 | [视频](../hmg_nine_firstpass_20261201/02_push_button.mp4) · [记录](../hmg_nine_firstpass_20261201/02_push_button.json) |
| 桌面抬箱 | 未成功 | False / False | 0.00 s | 49.70 | 24 / 24 | [视频](../hmg_nine_firstpass_20261201/03_box_lift.mp4) · [记录](../hmg_nine_firstpass_20261201/03_box_lift.json) |
| 推货架 | 成功，终态满足 | True / True | 0.36 s | 31.50 | 13 / 13 | [视频](../hmg_nine_firstpass_20261201/04_push_shelf_forward.mp4) · [记录](../hmg_nine_firstpass_20261201/04_push_shelf_forward.json) |
| 抬起电钻 | API 中断 | False / False | 0.00 s | 8.40 | 7 / 12 | [视频](../hmg_nine_resilient_20261201/05_drill_lift.mp4) · [记录](../hmg_nine_resilient_20261201/05_drill_lift.json) |
| 电钻搬运放置 | 未成功 | False / False | 0.00 s | 28.40 | 24 / 24 | [视频](../hmg_nine_firstpass_20261201/06_drill_pnp.mp4) · [记录](../hmg_nine_firstpass_20261201/06_drill_pnp.json) |
| 箱子上架 | 未成功 | False / False | 0.00 s | 18.80 | 15 / 18 | [视频](../hmg_nine_resilient_20261201/07_box_table_to_shelf.mp4) · [记录](../hmg_nine_resilient_20261201/07_box_table_to_shelf.json) |
| 从支架取电钻 | 曾触发，终态未满足 | True / False | 0.02 s | 19.00 | 16 / 18 | [视频](../hmg_nine_resilient_20261201/08_pick_drill_from_holder.mp4) · [记录](../hmg_nine_resilient_20261201/08_pick_drill_from_holder.json) |
| 绕障取电钻 | 未成功 | False / False | 0.00 s | 27.90 | 14 / 18 | [视频](../hmg_nine_resilient_20261201/09_obstacle_aware_pick_drill.mp4) · [记录](../hmg_nine_resilient_20261201/09_obstacle_aware_pick_drill.json) |

## 历史记录与判定边界

- [第 1 组完整记录](../hmg_nine_firstpass_20261201/README.md)：包含该组所有成功、失败或通信中断。
- [第 2 组完整记录](../hmg_nine_connection_retry_20261201/README.md)：包含该组所有成功、失败或通信中断。
- [第 3 组完整记录](../hmg_nine_resilient_20261201/README.md)：包含该组所有成功、失败或通信中断。

“曾触发”使用官方评测示例的 any-success 口径；终态和连续保持时间另外列出。瞬时触发不等于稳定完成。
不同组是同一初始状态下的运行与通信恢复记录，不能汇总成独立随机试验成功率。
输入包含正面图像、仿真真值和官方成功子条件；等待 GPT 时仿真暂停。
物理设置、初始化方式、双手指令、请求预算和复现入口见 [运行协议](../../HMG_BENCHMARK.md)。
机器人身体目标来自 SONIC；手指走独立伺服通道。没有示范动作回放、吸附或物体位姿覆盖。
视频按实际仿真轨迹生成并转为 H.264，控制与渲染使用 CPU，未改服务器全局配置。
本次还保留了首次正式启动时的 EGL 初始化失败目录（零模型请求）；随后改用明确的软件设备选择。
大轨迹与逐次模型请求日志保存在本机 VLA 项目的 runs 目录，GitHub 提供视频、精简结果和复现代码。

## 通信异常与验证

运行中记录到 `APITimeoutError` 和 `APIConnectionError`，没有可归因于限流或额度的 HTTP 状态码。事后六次只读模型列表检查均返回 200，代理端口均可达，说明基础连通性在采样时恢复；这些检查不证明长时间生成请求稳定，也不能确定故障来自代理、网络或 API 服务端。详见 [连通性采样](connectivity.json)。

全部九任务所选记录的身体控制目标与 SONIC 原始动作按官方映射换算后的结果逐元素一致，最大偏差为 0。17 个分享视频均验证为 H.264，35 项测试通过，详见 [验证结果](validation.json)。
