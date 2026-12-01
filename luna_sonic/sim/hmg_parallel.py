"""Bounded concurrent orchestration; resumes completed tasks and adopts live ones.

Episode code and prompts are unchanged. This controller never retries a task
directory that already exists, so a handover cannot duplicate paid API calls.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

from .hmg_benchmark import ROOT, aggregate, write_json
from .hmg_tasks import TASKS


def result_for(folder):
    path = folder/'result.json'
    return json.loads(path.read_text()) if path.exists() else None


def process_matches(pid, task, output):
    proc = Path('/proc')/str(pid)
    try:
        cmd = (proc/'cmdline').read_bytes().split(b'\0')
        state = (proc/'stat').read_text().rsplit(')',1)[1].split()[0]
        return (state != 'Z' and b'luna_sonic.sim.hmg_benchmark' in cmd and
                task.encode() in cmd and str(output).encode() in cmd)
    except FileNotFoundError:
        return False


def run_task(task, root, manifest, adopted):
    folder = root/task
    existing = result_for(folder)
    if task in adopted:
        pid = adopted[task]
        deadline = time.monotonic()+manifest['max_wall_seconds_per_task']
        while process_matches(pid, task, folder):
            if time.monotonic() >= deadline:
                # Leave an inherited process untouched; no unsafe PID/group kill.
                raise TimeoutError(f'Adopted task {task} exceeded handover wait limit')
            time.sleep(1)
        result = result_for(folder)
        if result is None or result.get('outcome') == 'running':
            write_json(folder/'result.json', {**(result or {}), 'outcome':'interrupted',
                       'success':None, 'error':{'type':'InheritedProcessExited'}})
        return task
    if folder.exists():
        if existing and existing.get('outcome') not in ('pending','running'):
            return task
        raise RuntimeError(f'{task} exists without a completed result or adopted PID; refusing duplicate')
    command = ['bash', str(ROOT/'scripts/run_hmg_benchmark.sh'), '--task', task,
               '--output', str(folder), '--max-decisions', str(manifest['max_decisions_per_task']),
               '--max-seconds', str(manifest['max_sim_seconds_per_task']),
               '--max-requests', str(manifest.get('max_requests_per_task',manifest['max_decisions_per_task'])),
               '--api-timeout', str(manifest.get('api_timeout_s',45)),
               '--api-retries', str(manifest.get('api_retries_per_decision',0)),
               '--initialization', manifest['initialization'], '--seed', str(manifest['seed'])]
    if manifest.get('smoke_test'):
        command.append('--smoke')
    print('START '+task, flush=True)
    try:
        with (root/(task+'.log')).open('x') as log:
            process = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                     timeout=manifest['max_wall_seconds_per_task'])
        result = result_for(folder)
        if result is None or result.get('outcome') == 'running':
            folder.mkdir(exist_ok=True)
            write_json(folder/'result.json', {**(result or {}), 'outcome':'process_error',
                       'success':None, 'error':{'returncode':process.returncode}})
    except subprocess.TimeoutExpired:
        folder.mkdir(exist_ok=True)
        write_json(folder/'result.json', {**(result_for(folder) or {}), 'outcome':'wall_timeout',
                   'success':None, 'error':{'type':'TimeoutExpired'}})
    return task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=[1,2], default=2)
    parser.add_argument('--adopt-file', type=Path)
    parser.add_argument('--max-decisions', type=int, default=24)
    parser.add_argument('--max-seconds', type=float, default=60.)
    parser.add_argument('--task-timeout', type=float, default=900.)
    parser.add_argument('--initialization', choices=['source','reset'], default='source')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--max-requests', type=int)
    parser.add_argument('--api-timeout', type=float, default=45.)
    parser.add_argument('--api-retries', type=int, choices=[0,1,2], default=0)
    args = parser.parse_args()
    root = args.output.resolve()
    if root.exists():
        manifest = json.loads((root/'manifest.json').read_text())
    else:
        if args.adopt_file:
            parser.error('Adoption requires an existing run')
        if not 1 <= args.max_decisions <= 100 or not .4 <= args.max_seconds <= 300:
            parser.error('Use 1..100 decisions and .4..300 simulation seconds')
        if not 1 <= args.task_timeout <= 3600:
            parser.error('Use 1..3600 wall seconds per task')
        if (args.max_requests is not None and not 1 <= args.max_requests <= 100) or not 1 <= args.api_timeout <= 120:
            parser.error('Use 1..100 requests and 1..120 seconds per API request')
        root.mkdir(parents=True,exist_ok=False)
        manifest = {'created_utc':datetime.now(timezone.utc).isoformat(), 'tasks':list(TASKS),
                    'initialization':args.initialization, 'seed':args.seed, 'smoke_test':args.smoke,
                    'max_decisions_per_task':args.max_decisions,
                    'max_sim_seconds_per_task':args.max_seconds,
                    'max_wall_seconds_per_task':args.task_timeout,
                    'max_requests_per_task':args.max_requests or args.max_decisions,
                    'api_timeout_s':args.api_timeout, 'api_retries_per_decision':args.api_retries,
                    'concurrency':args.workers, 'retry_policy':'none; retain first attempt',
                    'api_wait_behavior':'simulation_paused', 'gpu':'none; software EGL and CPU ONNX',
                    'repositories':{name:subprocess.check_output(['git','rev-parse','HEAD'],
                                       cwd=path,text=True).strip() for name,path in
                                       [('luna-sonic',ROOT),('SONIC',ROOT.parent/'SONIC'),
                                        ('humanoidmimicgen',ROOT.parent/'humanoidmimicgen')]}}
    adopted = json.loads(args.adopt_file.read_text())['adopted_tasks'] if args.adopt_file else {}
    tasks = manifest['tasks']
    if not set(adopted) <= set(tasks) or not set(tasks) <= set(TASKS):
        raise ValueError('Unexpected task in manifest or adoption file')
    previous = manifest.get('concurrency',1)
    manifest['concurrency'] = args.workers
    manifest.setdefault('orchestration_changes', []).append({
        'utc':datetime.now(timezone.utc).isoformat(), 'previous_concurrency':previous,
        'concurrency':args.workers, 'adopted_tasks':adopted,
        'note':'User requested parallel execution; episode policy, prompts and limits unchanged'})
    write_json(root/'manifest.json',manifest)
    aggregate(root,tasks)
    # Adopted tasks occupy slots until their original process finishes.
    order = list(adopted)+[t for t in tasks if t not in adopted]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(run_task,t,root,manifest,adopted):t for t in order}
        for future in as_completed(pending):
            task = future.result()
            summary = aggregate(root,tasks)
            print(json.dumps(next(row for row in summary['tasks'] if row['task']==task),
                             ensure_ascii=False),flush=True)
    print(root/'SUMMARY.md',flush=True)


if __name__ == '__main__':
    main()
