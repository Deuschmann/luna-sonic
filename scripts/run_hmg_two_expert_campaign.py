"""Run the selected HMG tasks with at most two workers."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess


EXTENDED_TASKS = ('01_box_lift_floor', '03_box_lift', '04_push_shelf_forward', '06_drill_pnp',
                  '07_box_table_to_shelf', '08_pick_drill_from_holder', '09_obstacle_aware_pick_drill')
TASKS = tuple(sorted((*EXTENDED_TASKS, '02_push_button', '05_drill_lift')))
ROOT = Path(__file__).resolve().parents[1]


def run(task, root, budget, retries):
    destination = root / task
    print(f'Started {task}', flush=True)
    with (root / f'{task}.log').open('w') as log:
        process = subprocess.run(['bash', 'scripts/run_hmg_two_experts.sh', '--task', task,
                                  '--output', str(destination), '--max-decisions', str(budget),
                                  '--api-retries', str(retries)],
                                 cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
    path = destination / 'result.json'
    if not path.is_file():
        return {'task': task, 'process_exit': process.returncode, 'error': 'missing_result'}
    result = json.loads(path.read_text())
    return {key: result[key] for key in ('task', 'any_success', 'final_success', 'duration_s',
                                        'api_calls', 'api_calls_completed', 'error')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--task', action='append', choices=TASKS)
    parser.add_argument('--workers', type=int, choices=(1, 2), default=2)
    parser.add_argument('--max-decisions', type=int, default=7)
    parser.add_argument('--api-retries', type=int, choices=(0, 1, 2), default=1)
    args = parser.parse_args()
    tasks = list(dict.fromkeys(args.task or EXTENDED_TASKS))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    summary = []
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        for future in as_completed([workers.submit(run, t, output, args.max_decisions, args.api_retries) for t in tasks]):
            result = future.result()
            summary.append(result)
            temporary = output/'summary.tmp'
            temporary.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
            temporary.replace(output/'summary.json')
            print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
