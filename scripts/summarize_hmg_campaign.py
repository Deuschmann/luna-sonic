"""Index all first attempts and network-recovery attempts without hiding failures."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--published', nargs='+', required=True,
                        help='sibling publication directory names corresponding to --runs')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if len(args.runs) != len(args.published):
        parser.error('Each run needs one publication directory')
    tasks = json.loads((args.runs[0]/'manifest.json').read_text())['tasks']
    attempts = {task: [] for task in tasks}
    requests = accepted = tokens = 0
    for root, publication in zip(args.runs, args.published):
        for task in tasks:
            path = root/task/'result.json'
            if not path.exists():
                continue
            result = json.loads(path.read_text())
            if result['outcome'] in ('running','pending'):
                raise ValueError(f'{task} is still running')
            attempts[task].append({'publication': publication, 'result': result})
            requests += result.get('api_calls_started', 0)
            accepted += result.get('api_calls_completed', 0)
            records = root/task/'api_decisions.json'
            if records.exists():
                tokens += sum((r.get('usage') or {}).get('total_tokens',0)
                              for r in json.loads(records.read_text()))
    rows = []
    for task, history in attempts.items():
        if not history:
            raise ValueError(f'Missing task {task}')
        selected = history[-1]
        result = selected['result']
        rows.append({'task':task, 'attempts':len(history),
                     'entered_gpt_control':any(a['result'].get('api_calls_completed',0)>0 and
                                              a['result'].get('simulation_seconds',0)>0 for a in history),
                     'latest_outcome':result['outcome'], 'latest_any_success':result['success'],
                     'latest_final_success':result['final_success'],
                     'latest_error':result.get('error'),
                     'any_attempt_triggered_success':any(a['result']['success'] for a in history),
                     'longest_success_s':result.get('longest_success_s',0),
                     'simulation_seconds':result.get('simulation_seconds',0),
                     'api_calls_completed':result.get('api_calls_completed',0),
                     'api_calls_started':result.get('api_calls_started',0),
                     'publication':selected['publication']})
    summary = {'tasks':rows, 'gpt_control_coverage':sum(r['entered_gpt_control'] for r in rows),
               'total_tasks':len(tasks), 'total_requests_including_failed':requests,
               'accepted_decisions':accepted, 'tokens_in_completed_decision_records':tokens,
               'token_note':'Does not include unobserved usage from timed-out requests; not a billing total',
               'request_budget':216,
               'scope':'Operational nine-task coverage with explicitly retained network recovery attempts, not a multi-seed success rate'}
    if requests > 216:
        raise ValueError('Campaign exceeded declared request budget')
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    names = ['地面抬箱','按按钮','桌面抬箱','推货架','抬起电钻','电钻搬运放置',
             '箱子上架','从支架取电钻','绕障取电钻']
    lines = ['# HumanoidMimicGen 九任务运行汇总', '',
             f"GPT + SONIC 实际控制覆盖 **{summary['gpt_control_coverage']}/9 个任务**。",
             '先完成九场景无 API 加载/步进/渲染检查，再执行实际模型控制。运行中按用户要求改为两任务并发。', '',
             'API 出现间歇性超时和连接中断，通信异常的任务在独立目录补跑；正常结束但任务未成功的尝试没有重跑。',
             '所有历史尝试都保留，下面展示各任务最近一次尝试，并提供原始结果入口。',
             f'总请求数（包含失败和重连）为 **{requests}**，有效决策 **{accepted}**，未超过 216 次请求上限。', '',
             '| 任务 | 最近结果 | 曾触发 / 终态成功 | 连续成功最长 | 仿真秒 | 有效决策 / 请求 | 视频与数据 |',
             '| --- | --- | --- | ---: | ---: | ---: | --- |']
    for name, row in zip(names,rows):
        if row['latest_error']:
            status = 'API 中断' if row['latest_outcome']=='api_error' else '运行异常'
        elif row['latest_any_success'] and row['latest_final_success']:
            status = '成功，终态满足'
        elif row['latest_any_success']:
            status = '曾触发，终态未满足'
        else:
            status = '未成功'
        prefix = '../'+row['publication']+'/'+row['task']
        lines.append(f"| {name} | {status} | {row['latest_any_success']} / {row['latest_final_success']} | "
                     f"{row['longest_success_s']:.2f} s | {row['simulation_seconds']:.2f} | "
                     f"{row['api_calls_completed']} / {row['api_calls_started']} | "
                     f"[视频]({prefix}.mp4) · [记录]({prefix}.json) |")
    lines += ['', '## 历史记录与判定边界', '']
    for i, publication in enumerate(args.published):
        lines.append(f'- [第 {i+1} 组完整记录](../{publication}/README.md)：包含该组所有成功、失败或通信中断。')
    lines += ['',
              '“曾触发”使用官方评测示例的 any-success 口径；终态和连续保持时间另外列出。瞬时触发不等于稳定完成。',
              '不同组是同一初始状态下的运行与通信恢复记录，不能汇总成独立随机试验成功率。',
              '输入包含正面图像、仿真真值和官方成功子条件；等待 GPT 时仿真暂停。',
              '物理设置、初始化方式、双手指令、请求预算和复现入口见 [运行协议](../../HMG_BENCHMARK.md)。',
              '机器人身体目标来自 SONIC；手指走独立伺服通道。没有示范动作回放、吸附或物体位姿覆盖。',
              '视频按实际仿真轨迹生成并转为 H.264，控制与渲染使用 CPU，未改服务器全局配置。',
              '本次还保留了首次正式启动时的 EGL 初始化失败目录（零模型请求）；随后改用明确的软件设备选择。',
              '大轨迹与逐次模型请求日志保存在本机 VLA 项目的 runs 目录，GitHub 提供视频、精简结果和复现代码。']
    (args.output/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({key:value for key,value in summary.items() if key!='tasks'},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
