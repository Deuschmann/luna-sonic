"""Sequential first-pass evaluation of all nine HMG tasks with GPT + SONIC.

One subprocess per task, bounded decisions and simulation time, no silent retry.
The default source-initialized suite is an integration run, not a multi-seed
benchmark success-rate estimate. --initialization reset enables fresh seeds.
"""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
from pathlib import Path
import re
import subprocess
import sys
import time

from .hmg_tasks import TASKS, TaskDecision

ROOT = Path(__file__).resolve().parents[2]


class RequestBudgetExceeded(RuntimeError):
    pass


def safe_error_chain(exc, redactions=()):
    chain = []
    for _ in range(5):
        message = str(exc)
        for secret in redactions:
            if secret:
                message = message.replace(secret,'[redacted]')
        message = re.sub(r'sk-[A-Za-z0-9_-]+','[redacted]',message)
        message = re.sub(r'(https?://)[^/\s@]+@',r'\1[redacted]@',message)
        chain.append({'type':type(exc).__name__, 'errno':getattr(exc,'errno',None),
                      'message':message[:300]})
        exc = exc.__cause__
        if exc is None:
            break
    return chain


def request_with_retry(call, result, max_requests, retries, on_progress, sleep=time.sleep, redactions=()):
    """Retry transport failures before executing any new robot action; count every request."""
    for attempt in range(retries+1):
        if result['api_calls_started'] >= max_requests:
            raise RequestBudgetExceeded('Episode request budget exhausted')
        result['api_calls_started'] += 1
        on_progress()
        try:
            decision = call()
        except Exception as exc:
            transient = (type(exc).__name__ in ('APITimeoutError', 'APIConnectionError') or
                         getattr(exc, 'status_code', None) in (408, 409, 429, 500, 502, 503, 504))
            if not transient:
                raise
            result.setdefault('network_errors', []).append({
                'request_number': result['api_calls_started'], 'type': type(exc).__name__,
                'http_status': getattr(exc, 'status_code', None),
                'causes':safe_error_chain(exc,redactions)})
            on_progress()
            if attempt == retries:
                raise
            sleep(10*(attempt+1))
        else:
            result['api_calls_completed'] += 1
            return decision


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    temporary.replace(path)


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def aggregate(folder, tasks):
    rows = []
    for task in tasks:
        path = folder/task/'result.json'
        result = json.loads(path.read_text()) if path.exists() else {'outcome': 'pending'}
        rows.append({'task': task, 'name': TASKS[task][1],
                     **{key: result.get(key) for key in ('outcome', 'success', 'final_success',
                           'simulation_seconds', 'api_calls_started', 'api_calls_completed',
                           'longest_success_s', 'error', 'video')}})
    summary = {'tasks': rows, 'completed': sum(row['outcome'] not in ('pending','running') for row in rows),
               'successes': sum(row['success'] is True for row in rows),
               'total': len(tasks), 'scope': 'one first-pass episode per task; not a generalization success rate'}
    write_json(folder/'summary.json', summary)
    lines = ['# HMG 九任务首轮记录', '',
             '每个任务一次，保留首次结果。源示范只用于初始状态和场景，后续由 GPT + SONIC 执行。',
             '等待 API 时仿真暂停，使用图像和仿真真值；不是多种子标准成功率。', '',
             '| 任务 | 结果 | 曾成功 | 最终成功 | 仿真秒 | API 完成数 |',
             '| --- | --- | --- | --- | ---: | ---: |']
    for row in rows:
        lines.append(f"| {row['name']} | {row['outcome']} | {row['success']} | {row['final_success']} | "
                     f"{row['simulation_seconds']} | {row['api_calls_completed']} |")
    (folder/'SUMMARY.md').write_text('\n'.join(lines)+'\n')
    return summary


def run_episode(args):
    from .software_render import select_software_egl
    software_device = select_software_egl()
    import cv2
    import numpy as np
    from ..api_config import APISettings
    from .hmg_suite import HMGTaskSonic, TaskPlanner
    from .render import png_bytes

    folder = args.output
    folder.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    sim = planner = writer = None
    phase = 'initialization'
    result = {'task': args.task, 'task_name': TASKS[args.task][0], 'success': False,
              'final_success': False, 'outcome': 'initialization_error', 'error': None,
              'api_calls_started': 0, 'api_calls_completed': 0, 'simulation_seconds': 0.,
              'request_budget': args.max_requests or args.max_decisions,
              'api_timeout_s': args.api_timeout, 'api_retries_per_decision': args.api_retries,
              'initialization': args.initialization, 'requested_seed': args.seed,
              'api_wait_behavior': 'simulation_paused', 'observation': 'RGB plus simulator ground truth',
              'controller': 'SONIC body policy; two independent finger position servos',
              'success_definition': 'official task predicate was true at least once after stepping',
              'smoke_test': args.smoke, 'video': 'episode.mp4',
              'software_egl_device': software_device,
              'versions': {p: metadata.version(p) for p in ('numpy','mujoco','onnxruntime','openai')},
              'code_sha256': {p.name: file_hash(p) for p in (Path(__file__),
                               Path(__file__).with_name('hmg_suite.py'),
                               Path(__file__).with_name('hmg_tasks.py'),
                               Path(__file__).with_name('software_render.py'))}}
    decisions, observations, qpos, qvel, targets, actions = [], [], [], [], [], []
    current_success = longest_success = success_steps = 0
    first_success = None
    try:
        source = args.source_root/'datasets'/args.task/'demo.hdf5' if args.initialization == 'source' else None
        if source is not None:
            result['source_sha256'] = file_hash(source)
        sim = HMGTaskSonic(args.task, args.sonic_root, source, args.seed)
        result.update(effective_seed=sim.seed, original_physics=sim.original_physics,
                      adapter_physics={'timestep': .002, 'integrator': 'implicitfast', 'iterations': 80},
                      initial_observation=sim.observe())
        if result['initial_observation']['official_task_success']:
            raise ValueError('Task already successful at initialization; reject trivial episode')
        (folder/'scene.xml').write_text(sim.env.base_env.sim.model.get_xml())
        writer = cv2.VideoWriter(str(folder/'episode.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                                 5., (640, 480))
        if not writer.isOpened():
            raise RuntimeError('Video writer failed')
        initial_rgb = sim.capture()
        (folder/'initial.png').write_bytes(png_bytes(initial_rgb))
        writer.write(cv2.cvtColor(initial_rgb, cv2.COLOR_RGB2BGR))
        if not args.smoke:
            settings = APISettings.load(args.env_file)
            result['model'] = settings.model
            planner = TaskPlanner(settings)
            planner.client = planner.client.with_options(timeout=args.api_timeout, max_retries=0)
        result['outcome'] = 'decision_limit'
        for index in range(1 if args.smoke else args.max_decisions):
            phase = 'api'
            observation = sim.observe()
            if args.smoke:
                decision = TaskDecision.idle()
                decision = TaskDecision.parse(json.dumps({**decision.__dict__, 'seconds': .4}))
            else:
                rgb = sim.capture()
                (folder/f'api_observation_{index:02d}.png').write_bytes(png_bytes(rgb))
                result['simulation_seconds'] = float(sim.data.time)
                decision = request_with_retry(
                    lambda: planner.decide(observation, [r['decision'] for r in decisions], png_bytes(rgb)),
                    result, args.max_requests or args.max_decisions, args.api_retries,
                    lambda: write_json(folder/'result.json', {**result, 'outcome': 'running'}),
                    redactions=(settings.api_key,))
                record = planner.last_record.copy()
                record['simulation_tick'] = sim.tick
                decisions.append(record)
                write_json(folder/'api_decisions.json', decisions)
                print(json.dumps({'task': args.task, 'decision': index+1, 'sim_s': sim.data.time,
                                  'command': decision.__dict__}, ensure_ascii=False), flush=True)
            if decision.done:
                result['outcome'] = 'model_finished'
                break
            phase = 'simulation'
            remaining = max(0, int(round((args.max_seconds-sim.data.time)*50)))
            for _ in range(min(round(decision.seconds*50), remaining)):
                try:
                    obs = sim.step(decision)
                finally:
                    if np.isfinite(sim.data.qpos).all():
                        qpos.append(sim.data.qpos.copy())
                        qvel.append(sim.data.qvel.copy())
                        targets.append(sim.last_targets.copy())
                        actions.append(sim.policy.last_action.copy())
                obs['decision_index'] = index
                observations.append(obs)
                if obs['official_task_success']:
                    success_steps += 1
                    current_success += 1
                    longest_success = max(longest_success, current_success)
                    if first_success is None:
                        first_success = sim.tick
                else:
                    current_success = 0
                if sim.tick % 10 == 0:
                    frame = cv2.cvtColor(sim.capture(), cv2.COLOR_RGB2BGR)
                    cv2.putText(frame, f'{args.task}  t={sim.data.time:.1f}s', (10, 24),
                                cv2.FONT_HERSHEY_SIMPLEX, .5, (255,255,255), 1)
                    label = 'SUCCESS NOW' if obs['official_task_success'] else 'in progress'
                    cv2.putText(frame, label, (10, 460), cv2.FONT_HERSHEY_SIMPLEX, .6, (0,255,0), 1)
                    writer.write(frame)
                if current_success >= 50:
                    result['outcome'] = 'success_hold'
                    break
            if result['outcome'] == 'success_hold':
                break
            if sim.data.time >= args.max_seconds-1e-8:
                result['outcome'] = 'simulation_limit'
                break
        if args.smoke:
            result['outcome'] = 'smoke_passed'
    except RequestBudgetExceeded:
        result['outcome'] = 'request_limit'
    except Exception as exc:
        result['outcome'] = phase+'_error'
        result['error'] = {'type': type(exc).__name__, 'http_status': getattr(exc, 'status_code', None)}
        if phase == 'api' and planner is not None:
            result['error']['causes'] = safe_error_chain(exc,(getattr(planner.client,'api_key',''),))
        # Do not serialize remote error messages, which may include request data.
        if phase != 'api' and type(exc) in (ValueError, RuntimeError, KeyError, FileNotFoundError, ImportError):
            result['error']['message'] = str(exc)[:400]
        if planner and planner.last_record:
            write_json(folder/'failed_request.json', planner.last_record)
    finally:
        if sim is not None:
            result['simulation_seconds'] = float(sim.data.time)
            if np.isfinite(sim.data.qpos).all():
                result['final_observation'] = sim.observe()
                result['final_success'] = bool(result['final_observation']['official_task_success'])
            result['planner_calls'] = len(sim.planner.records)
            write_json(folder/'planner_calls.json', sim.planner.records)
        result.update(success=first_success is not None, first_success_tick=first_success,
                      success_steps=success_steps, longest_success_s=longest_success/50,
                      wall_seconds=time.monotonic()-started)
        write_json(folder/'observations.json', observations)
        np.savez_compressed(folder/'trajectory.npz', qpos=np.asarray(qpos), qvel=np.asarray(qvel),
                            body_targets=np.asarray(targets), actions=np.asarray(actions))
        write_json(folder/'result.json', result)
        if writer is not None:
            writer.release()
        if planner is not None:
            planner.close()
        if sim is not None:
            sim.close()
    print(json.dumps({key: result[key] for key in ('task','outcome','success','error','simulation_seconds',
                                                   'api_calls_completed')}, ensure_ascii=False), flush=True)
    return 0 if result['success'] or result['outcome'] == 'smoke_passed' else 2


def run_batch(args):
    folder = args.output
    folder.mkdir(parents=True, exist_ok=False)
    tasks = args.tasks or list(TASKS)
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(), 'tasks': tasks,
                'initialization': args.initialization, 'seed': args.seed, 'smoke_test': args.smoke,
                'max_decisions_per_task': args.max_decisions, 'max_sim_seconds_per_task': args.max_seconds,
                'max_wall_seconds_per_task': args.task_timeout,
                'max_requests_per_task': args.max_requests or args.max_decisions,
                'api_timeout_s': args.api_timeout, 'api_retries_per_decision': args.api_retries,
                'concurrency': 1, 'retry_policy': 'none; retain first attempt',
                'api_wait_behavior': 'simulation_paused', 'gpu': 'none; software EGL and CPU ONNX',
                'repositories': {name: subprocess.check_output(['git', 'rev-parse', 'HEAD'],
                                   cwd=path, text=True).strip() for name, path in
                                   [('luna-sonic', ROOT), ('SONIC', args.sonic_root),
                                    ('humanoidmimicgen', args.source_root.parents[1])]},
                'entry_code_sha256': file_hash(Path(__file__))}
    write_json(folder/'manifest.json', manifest)
    aggregate(folder, tasks)
    for task in tasks:
        cmd = [sys.executable, '-B', '-m', __spec__.name, '--task', task,
               '--output', str(folder/task), '--initialization', args.initialization,
               '--seed', str(args.seed), '--max-decisions', str(args.max_decisions),
               '--max-seconds', str(args.max_seconds), '--sonic-root', str(args.sonic_root),
               '--max-requests', str(args.max_requests or args.max_decisions),
               '--api-timeout', str(args.api_timeout), '--api-retries', str(args.api_retries),
               '--source-root', str(args.source_root), '--env-file', str(args.env_file)]
        if args.smoke:
            cmd.append('--smoke')
        print(f'START {task}', flush=True)
        try:
            with (folder/(task+'.log')).open('w') as log:
                process = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=args.task_timeout)
            if not (folder/task/'result.json').exists():
                (folder/task).mkdir(exist_ok=True)
                write_json(folder/task/'result.json', {'outcome': 'process_error', 'success': False,
                                                     'error': {'returncode': process.returncode}})
        except subprocess.TimeoutExpired:
            (folder/task).mkdir(exist_ok=True)
            path = folder/task/'result.json'
            partial = json.loads(path.read_text()) if path.exists() else {}
            write_json(path, {**partial, 'outcome': 'wall_timeout', 'success': None,
                             'error': {'type': 'TimeoutExpired'}})
        summary = aggregate(folder, tasks)
        print(json.dumps(summary['tasks'][tasks.index(task)], ensure_ascii=False), flush=True)
    print(folder/'SUMMARY.md', flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--task', choices=list(TASKS), help='run one episode; omit for the full suite')
    parser.add_argument('--tasks', choices=list(TASKS), nargs='+', help='optional batch subset')
    parser.add_argument('--initialization', choices=['source','reset'], default='source')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-decisions', type=int, default=24)
    parser.add_argument('--max-seconds', type=float, default=60.)
    parser.add_argument('--task-timeout', type=float, default=900.)
    parser.add_argument('--max-requests', type=int)
    parser.add_argument('--api-timeout', type=float, default=45.)
    parser.add_argument('--api-retries', type=int, choices=[0,1,2], default=0)
    parser.add_argument('--sonic-root', type=Path, default=ROOT.parent/'SONIC')
    parser.add_argument('--source-root', type=Path, default=ROOT.parent/'humanoidmimicgen/external/source_demo')
    parser.add_argument('--env-file', type=Path, default=ROOT/'.env')
    parser.add_argument('--smoke', action='store_true', help='no API; 0.4 s of SONIC idle per task')
    args = parser.parse_args()
    if not 1 <= args.max_decisions <= 100 or not .4 <= args.max_seconds <= 300:
        parser.error('use 1..100 decisions and .4..300 simulation seconds')
    if not 1 <= args.task_timeout <= 3600:
        parser.error('task timeout must be 1..3600 seconds')
    if (args.max_requests is not None and not 1 <= args.max_requests <= 100) or not 1 <= args.api_timeout <= 120:
        parser.error('use 1..100 requests and 1..120 seconds per API request')
    return run_episode(args) if args.task else run_batch(args)


if __name__ == '__main__':
    raise SystemExit(main())
