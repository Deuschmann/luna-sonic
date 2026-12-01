"""Prepare completed nine-task results and browser-compatible videos for GitHub.

This only writes local publication artifacts; git review/commit/push is separate.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((args.run/'summary.json').read_text())
    if summary['completed'] != summary['total'] or any(
            row['outcome'] in ('running', 'pending') for row in summary['tasks']):
        raise ValueError('Suite is incomplete')
    args.destination.mkdir(parents=True, exist_ok=False)
    shutil.copy2(args.run/'summary.json', args.destination/'summary.json')
    shutil.copy2(args.run/'manifest.json', args.destination/'manifest.json')
    manifest = json.loads((args.run/'manifest.json').read_text())
    title = 'HMG 连接故障补跑记录' if manifest.get('retry_of') else 'HMG 九任务首次尝试结果'
    note = ('本目录仅补跑被 API 连接故障中断的任务；首次尝试全部另行保留，不覆盖原结果。'
            if manifest.get('retry_of') else
            '每任务一次尝试，使用 GPT + SONIC 双手接口；包含通信异常，不替换首次记录。')
    lines = ['# '+title, '', note,
             '源示范仅提供初始场景和状态；执行轨迹来自物理仿真，不是示范回放。', '',
             '图像与模拟器真值共同输入 GPT；等待 API 时仿真暂停。',
             '使用官方任务成功谓词，物理设置沿用本项目的 SONIC 适配器。',
             '本表是任务覆盖与首次尝试记录，不是多种子标准 benchmark 成功率。', '',
             '| 任务 | 首轮结果 | 最终成功 | 最长连续成功 | 仿真时长 | GPT 决策 | 视频 / 记录 |',
             '| --- | --- | --- | ---: | ---: | ---: | --- |']
    errors = []
    for row in summary['tasks']:
        task = row['task']
        source = args.run/task
        result = json.loads((source/'result.json').read_text())
        shutil.copy2(source/'result.json', args.destination/(task+'.json'))
        video = source/'episode.mp4'
        link = f'[记录]({task}.json)'
        if video.exists() and video.stat().st_size > 100:
            out = args.destination/(task+'.mp4')
            subprocess.run(['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-n',
                            '-threads','2','-i',str(video),'-an','-c:v','libx264','-threads','2',
                            '-preset','veryfast','-crf','25','-pix_fmt','yuv420p',
                            '-movflags','+faststart',str(out)],check=True)
            link = f'[视频]({task}.mp4) · '+link
        if result.get('error'):
            state = '运行异常'
            errors.append(f"- {row['name']}：{json.dumps(result['error'], ensure_ascii=False)}")
        elif result.get('success'):
            state = '触发官方成功'
        else:
            state = '未完成任务'
        seconds = result.get('simulation_seconds', 0)
        lines.append(f"| {row['name']} | {state} | {result.get('final_success')} | "
                     f"{result.get('longest_success_s',0):.2f} s | {seconds:.2f} s | "
                     f"{result.get('api_calls_completed',0)} | {link} |")
    lines += ['', '“触发官方成功”表示至少一次通过官方谓词；最终状态和连续保持时间另外报告。',
              '若某任务失败，本轮只记录其表现，不代表它不可解决。', '',
              '完整运行协议、复现命令与控制接口见 [评测说明](../../HMG_BENCHMARK.md)。',
              '原始轨迹、每次 API 输入画面、决策记录与 SONIC 规划日志保存在本机运行目录。']
    if errors:
        lines += ['', '运行异常：', '', *errors]
    (args.destination/'README.md').write_text('\n'.join(lines)+'\n')
    print(args.destination/'README.md')


if __name__ == '__main__':
    main()
