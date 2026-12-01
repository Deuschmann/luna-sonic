# HMG 连接故障补跑记录

本目录仅补跑被 API 连接故障中断的任务；首次尝试全部另行保留，不覆盖原结果。
源示范仅提供初始场景和状态；执行轨迹来自物理仿真，不是示范回放。

图像与模拟器真值共同输入 GPT；等待 API 时仿真暂停。
使用官方任务成功谓词，物理设置沿用本项目的 SONIC 适配器。
本表是任务覆盖与首次尝试记录，不是多种子标准 benchmark 成功率。

| 任务 | 首轮结果 | 最终成功 | 最长连续成功 | 仿真时长 | GPT 决策 | 视频 / 记录 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| 箱子上架 | 运行异常 | False | 0.00 s | 10.00 s | 7 | [视频](07_box_table_to_shelf.mp4) · [记录](07_box_table_to_shelf.json) |
| 从支架取电钻 | 运行异常 | False | 0.06 s | 11.60 s | 10 | [视频](08_pick_drill_from_holder.mp4) · [记录](08_pick_drill_from_holder.json) |
| 绕障取电钻 | 运行异常 | False | 0.00 s | 0.00 s | 0 | [视频](09_obstacle_aware_pick_drill.mp4) · [记录](09_obstacle_aware_pick_drill.json) |
| 抬起电钻 | 运行异常 | False | 0.00 s | 0.00 s | 0 | [视频](05_drill_lift.mp4) · [记录](05_drill_lift.json) |

“触发官方成功”表示至少一次通过官方谓词；最终状态和连续保持时间另外报告。
若某任务失败，本轮只记录其表现，不代表它不可解决。

完整运行协议、复现命令与控制接口见 [评测说明](../../HMG_BENCHMARK.md)。
原始轨迹、每次 API 输入画面、决策记录与 SONIC 规划日志保存在本机运行目录。

运行异常：

- 箱子上架：{"type": "APITimeoutError", "http_status": null}
- 从支架取电钻：{"type": "APITimeoutError", "http_status": null}
- 绕障取电钻：{"type": "APIConnectionError", "http_status": null}
- 抬起电钻：{"type": "APIConnectionError", "http_status": null}
