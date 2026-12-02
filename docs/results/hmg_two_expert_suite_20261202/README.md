# 第一人称双专家在其余七项 HMG 任务上的实测

在已完成的[按按钮和提电钻](../hmg_two_experts_20261202/README.md)之外，为同一组移动和动作专家增加双手控制、持物行走、边推边走、放置释放和绕行调用。GPT 收到机器人头部 RGB、自身状态和任务文字。动作专家从 RGB-D 计算目标，使用同一套手腕目标与开合接口。移动专家用底座目标控制 SONIC，可在移动过程中保持手腕相对身体的位置。每次调用后用新画面继续选择专家。

HMG 官方成功条件由评估器读取。场景来自各官方示范初始帧。相机位姿、深度和本体里程计使用仿真理想值。每项只有同场景的有限调试与复测，分别记录成功标志曾经触发和终态仍然满足。每次最多 7 个 GPT 决策和 50 秒仿真。等待 API 时仿真暂停。

本轮完成 **7 项首轮、6 项复测、2 次通信补跑和 2 组固定指令诊断**。新增七项里，完整自主运行有三个任务曾触发成功，七项终态均未通过。桌面抬箱的固定指令诊断终态通过，单独列出。 [所有尝试与视频索引](summary.json)

## 首次运行

| 任务 | 曾触发 | 终态 | 发现的问题 | 记录 |
| --- | --- | --- | --- | --- |
| 地面抬箱 | 否 | 否 | 二维坐标混用，伸手点落到箱子之外，随后失衡 | [视频](first/01_box_lift_floor/episode.mp4) · [数据](first/01_box_lift_floor/result.json) |
| 桌面抬箱 | 否 | 否 | 接近后双手选点超出可达区，机器人失衡 | [视频](first/03_box_lift/episode.mp4) · [数据](first/03_box_lift/result.json) |
| 推货架 | 是 | 否 | 越过目标位置，继续推行时失衡 | [视频](first/04_push_shelf_forward/episode.mp4) · [数据](first/04_push_shelf_forward/result.json) |
| 电钻搬运放置 | 否 | 否 | 多次未能定位所选目标，未进入持物阶段 | [视频](first/06_drill_pnp/episode.mp4) · [数据](first/06_drill_pnp/result.json) |
| 箱子上架 | 否 | 否 | 双手接触前失衡，未进入搬运与放置 | [视频](first/07_box_table_to_shelf/episode.mp4) · [数据](first/07_box_table_to_shelf/result.json) |
| 从支架取电钻 | 是 | 否 | 短暂离开支架并触发抓取判定，终态未握住 | [视频](first/08_pick_drill_from_holder/episode.mp4) · [数据](first/08_pick_drill_from_holder/result.json) |
| 绕障取电钻 | 否 | 否 | 多段侧向移动未进入抓取位置，达到仿真时间上限 | [视频](first/09_obstacle_aware_pick_drill/episode.mp4) · [数据](first/09_obstacle_aware_pick_drill/result.json) |

## 修正内容

- 把 GPT 输出统一为 640×480 图像的原始像素，降低归一化坐标与像素混用造成的误检。仍由 RGB-D 选择可见目标。
- 在伸手前检查手腕工作空间。双手边走边推时检查接触面前后与高度差。落在工作空间外的目标退回给 GPT 重新选点或移动。
- 按 SONIC 公布的模式选择静止下蹲和跪姿，持物或持续推行时使用慢走。调整后重新运行选点与操作失败的六项。

## 修正后复测

| 任务 | 终态 | 观察 | 记录 |
| --- | --- | --- | --- |
| 地面抬箱 | 未成功 | 从可见箱子走到操作位并执行双手动作，箱子没有被抬起 | [视频](retry/01_box_lift_floor/episode.mp4) · [数据](retry/01_box_lift_floor/result.json) |
| 桌面抬箱 | 未成功 | 12.04 秒首次抬起，累计 197 帧满足成功条件，后续操作中掉落 | [视频](retry/03_box_lift/episode.mp4) · [数据](retry/03_box_lift/result.json) |
| 推货架 | 未成功 | 机器人保持站立，货架移动约 33 cm，两手选中了离地约 17 cm 的横梁 | [视频](retry/04_push_shelf_forward/episode.mp4) · [数据](retry/04_push_shelf_forward/result.json) |
| 电钻搬运放置 | 通信中断 | 完成第一段移动后 API 连接失败 | [视频](retry/06_drill_pnp/episode.mp4) · [数据](retry/06_drill_pnp/result.json) |
| 箱子上架 | 通信中断 | 完成第一段移动后 API 连接失败 | [视频](retry/07_box_table_to_shelf/episode.mp4) · [数据](retry/07_box_table_to_shelf/result.json) |
| 从支架取电钻 | 未成功 | 走到操作位后多次尝试夹持，电钻终态仍接触支架 | [视频](retry/08_pick_drill_from_holder/episode.mp4) · [数据](retry/08_pick_drill_from_holder/result.json) |

两项搬运额外各补跑一次，三次连接请求均未返回决策，仿真没有启动。因此修正版的放置阶段没有获取可判定的动作结果。两项仍保留首轮的物理执行结果。 [电钻搬运补跑](network_recovery/06_drill_pnp/result.json) · [箱子上架补跑](network_recovery/07_box_table_to_shelf/result.json)

## 单变量与动作顺序诊断

- **桌面抬箱。** 只执行复测中真实 GPT 返回的前两条目标（移动、双手抬起），随后结束。13.32 秒终态满足官方成功条件，箱子高出初始位置 **19.9 cm**。完整自主运行又继续发指令，终态掉落。这组固定指令诊断表明初次双手动作可以抬起，当前还需要识别何时结束并保持。 [诊断数据](diagnostics/table_box_stop_after_first_lift.json)
- **支架取钻。** 保留复测的第一条移动和第一条动作参数，只把动作像素从画面上方的黄色区域改成下方电池。8.60 秒首次满足判定，共 19 帧，最终仍未握住。选点影响能否接触成功，但这一处修正还未解决保持。 [诊断数据](diagnostics/holder_corrected_pixel.json)

## 复现

```bash
python scripts/run_hmg_two_expert_campaign.py --output runs/new_two_expert_campaign --workers 2
bash scripts/run_hmg_two_experts.sh --task 09_obstacle_aware_pick_drill --output runs/new_obstacle_expert
python scripts/run_hmg_two_expert_campaign.py --output runs/new_transport_retry \
  --task 06_drill_pnp --task 07_box_table_to_shelf --max-decisions 6 --api-retries 2
```

运行复用项目现有隔离环境和 SONIC 权重。原始日志、GPT 输入截图与录像保存在 `runs/`，仓库保留判定、目标和视频。
