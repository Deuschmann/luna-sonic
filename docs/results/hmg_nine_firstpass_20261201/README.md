# HMG 九任务首次尝试结果

每任务一次尝试，使用 GPT + SONIC 双手接口；包含通信异常，不替换首次记录。
源示范仅提供初始场景和状态；执行轨迹来自物理仿真，不是示范回放。

图像与模拟器真值共同输入 GPT；等待 API 时仿真暂停。
使用官方任务成功谓词，物理设置沿用本项目的 SONIC 适配器。
本表是任务覆盖与首次尝试记录，不是多种子标准 benchmark 成功率。

| 任务 | 首轮结果 | 最终成功 | 最长连续成功 | 仿真时长 | GPT 决策 | 视频 / 记录 |
| --- | --- | --- | ---: | ---: | ---: | --- |
| 地面抬箱 | 未完成任务 | False | 0.00 s | 28.80 s | 24 | [视频](01_box_lift_floor.mp4) · [记录](01_box_lift_floor.json) |
| 按按钮 | 未完成任务 | False | 0.00 s | 36.30 s | 24 | [视频](02_push_button.mp4) · [记录](02_push_button.json) |
| 桌面抬箱 | 未完成任务 | False | 0.00 s | 49.70 s | 24 | [视频](03_box_lift.mp4) · [记录](03_box_lift.json) |
| 推货架 | 触发官方成功 | True | 0.36 s | 31.50 s | 13 | [视频](04_push_shelf_forward.mp4) · [记录](04_push_shelf_forward.json) |
| 抬起电钻 | 运行异常 | False | 0.00 s | 8.00 s | 6 | [视频](05_drill_lift.mp4) · [记录](05_drill_lift.json) |
| 电钻搬运放置 | 未完成任务 | False | 0.00 s | 28.40 s | 24 | [视频](06_drill_pnp.mp4) · [记录](06_drill_pnp.json) |
| 箱子上架 | 运行异常 | False | 0.00 s | 0.00 s | 0 | [视频](07_box_table_to_shelf.mp4) · [记录](07_box_table_to_shelf.json) |
| 从支架取电钻 | 运行异常 | False | 0.00 s | 0.00 s | 0 | [视频](08_pick_drill_from_holder.mp4) · [记录](08_pick_drill_from_holder.json) |
| 绕障取电钻 | 运行异常 | False | 0.00 s | 0.00 s | 0 | [视频](09_obstacle_aware_pick_drill.mp4) · [记录](09_obstacle_aware_pick_drill.json) |

“触发官方成功”表示至少一次通过官方谓词；最终状态和连续保持时间另外报告。
若某任务失败，本轮只记录其表现，不代表它不可解决。

完整运行协议、复现命令与控制接口见 [评测说明](../../HMG_BENCHMARK.md)。
原始轨迹、每次 API 输入画面、决策记录与 SONIC 规划日志保存在本机运行目录。

运行异常：

- 抬起电钻：{"type": "APITimeoutError", "http_status": null}
- 箱子上架：{"type": "APIConnectionError", "http_status": null}
- 从支架取电钻：{"type": "APIConnectionError", "http_status": null}
- 绕障取电钻：{"type": "APIConnectionError", "http_status": null}
