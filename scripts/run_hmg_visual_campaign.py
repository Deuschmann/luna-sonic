"""Run capped GPT + Vision-Jev + SONIC episodes on separate existing GPUs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from queue import Empty, Queue
import subprocess
from threading import Lock

ROOT = Path(__file__).resolve().parents[1]


def main():
    from luna_sonic.sim.hmg_tasks import TASKS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--task', action='append', choices=TASKS)
    parser.add_argument('--gpu', action='append', required=True)
    parser.add_argument('--seconds', type=float, default=30.)
    parser.add_argument('--max-choices', type=int, default=40)
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args()
    if len(args.gpu) != len(set(args.gpu)) or not 1 <= len(args.gpu) <= 2:
        parser.error('Choose one or two distinct GPUs')
    if not (0 < args.seconds <= 120 and 1 <= args.max_choices <= 200):
        parser.error('Invalid episode bounds')
    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    queue, lock, results = Queue(), Lock(), []
    for task in dict.fromkeys(args.task or TASKS):
        queue.put(task)

    def work(gpu):
        while True:
            try:
                task = queue.get_nowait()
            except Empty:
                return
            output = destination/task
            command = ['bash', 'scripts/run_hmg_visual_loop.sh', '--output', str(output), '--task', task,
                       '--gpu', gpu, '--seconds', str(args.seconds), '--max-requests', '1',
                       '--max-choices', str(args.max_choices)]
            if task == '05_drill_lift':
                command.extend(('--calibrated-profile', '--stabilize-reach', '--grasp-feedback'))
            if args.video:
                command.append('--video')
            print(f'Started {task} on GPU {gpu}', flush=True)
            with (destination/(task+'.log')).open('w') as log:
                process = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            result_file = output/'result.json'
            fields = ('api_requests_started', 'api_responses_consumed', 'local_requests', 'outcome',
                      'any_success', 'final_success', 'simulation_seconds', 'error', 'video_error')
            result = {'task': task, 'exit_code': process.returncode}
            if result_file.is_file():
                record = json.loads(result_file.read_text())
                result.update((field, record[field]) for field in fields)
            else:
                result['error'] = 'missing_result'
            with lock:
                results.append(result)
                summary = destination/'summary.json'
                temp = summary.with_suffix('.tmp')
                temp.write_text(json.dumps(sorted(results, key=lambda r: r['task']), indent=2)+'\n')
                temp.replace(summary)
                print(json.dumps(result), flush=True)

    with ThreadPoolExecutor(max_workers=len(args.gpu)) as pool:
        list(pool.map(work, args.gpu))


if __name__ == '__main__':
    main()
