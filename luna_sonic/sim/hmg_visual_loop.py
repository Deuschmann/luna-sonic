"""GPT strategy + local Vision-Jev short actions + SONIC, with nonblocking handoffs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import time

from ..visual_control import CATALOG, Strategy, validate_choice

ROOT = Path(__file__).resolve().parents[2]
CODE_SOURCES = ['luna_sonic/visual_control.py', 'luna_sonic/visual_backends.py',
                'luna_sonic/sim/hmg_visual_adapter.py', 'luna_sonic/sim/hmg_visual_loop.py',
                'luna_sonic/sim/hmg_suite.py', 'luna_sonic/sim/g1_sonic.py',
                'luna_sonic/sim/sonic_native.py', 'luna_sonic/sim/hmg_sensor_state.py',
                'luna_sonic/sim/hmg_episode_video.py', 'scripts/vision_jev_worker.py']


def compact(value):
    """Round sensor display precision without changing controller calculations."""
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, dict):
        return {k: compact(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [compact(v) for v in value]
    return value


def run(args):
    from .software_render import select_software_egl
    select_software_egl()
    import mujoco
    import numpy as np
    from humanoidmimicgen.dataset_playback import get_task_success
    from .hmg_suite import HMGTaskSonic
    from .hmg_visual_adapter import RGBSensors, ShortMotionAdapter
    from .hmg_episode_video import EpisodeVideo
    from .render import png_bytes
    from ..api_config import APISettings
    from ..visual_backends import GPTStrategy, LocalVisionWorker

    args.output.mkdir(parents=True, exist_ok=False)
    hashes = {s: hashlib.sha256((ROOT/s).read_bytes()).hexdigest() for s in CODE_SOURCES}
    manifest = ROOT.parent/'models/vision_jev/manifest.json'
    if manifest.exists():
        (args.output/'weights_manifest.json').write_text(manifest.read_text())
    model_commit = subprocess.check_output(['git', '-C', str(ROOT.parent/'Vision-Jev'), 'rev-parse', 'HEAD'], text=True).strip()
    events = []
    stream = (args.output/'events.jsonl').open('w')
    robot = sensors = worker = planner = video = adapter = None
    pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='MJZ_visual')
    strategy = Strategy.parse(json.loads(args.strategy_file.read_text())) if args.strategy_file else None
    task_version, strategy_version = 1, int(strategy is not None)
    pending_plan = pending_local = None
    request_count = choice_count = completed_requests = 0
    scores, joints, targets = [], [], []
    actual_commands = []
    ticks_pending_plan = ticks_pending_local = moving_pending_plan = 0
    last_plan_request = -100.
    strategy_accepted_at = 0.
    last_snapshot = -1
    low_confidence = 0
    last_choice_tick = -100
    want_plan = True
    last_feedback = 'initial'
    outcome, error = 'time_limit', None
    started = time.monotonic()

    def event(kind, **fields):
        record = dict(event=kind, tick=robot.tick if robot is not None else 0,
                      wall_s=time.monotonic()-started, **fields)
        events.append(record)
        stream.write(json.dumps(record, allow_nan=False)+'\n'); stream.flush()

    def snapshot():
        nonlocal last_snapshot
        last_snapshot += 1
        path = args.output/f'rgb_{last_snapshot:04}.png'
        path.write_bytes(png_bytes(sensors.image()))
        return path.resolve(), compact(sensors.observation(adapter))

    try:
        scripted = args.scripted_primitives is not None
        if not scripted:
            worker = LocalVisionWorker(ROOT, args.output/'vision_worker.log', args.device, args.gpu, args.backend)
        if not scripted and not args.strategy_file:
            planner = GPTStrategy(APISettings.load(ROOT/'.env'))
        source = ROOT.parent/'humanoidmimicgen/external/source_demo/datasets'/args.task/'demo.hdf5'
        robot = HMGTaskSonic(args.task, ROOT.parent/'SONIC', source, sensor_control=True)
        sensors = RGBSensors(robot)
        adapter = ShortMotionAdapter(robot, sensors)
        integration = mujoco.mjtState.mjSTATE_INTEGRATION
        before = np.empty(mujoco.mj_stateSize(robot.model, integration))
        after = np.empty_like(before)
        mujoco.mj_getState(robot.model, robot.data, before, integration)
        sensors.image()
        mujoco.mj_getState(robot.model, robot.data, after, integration)
        if not np.array_equal(before, after):
            raise RuntimeError('RGB capture changed the simulation integration state')
        event('render_state_check', identical=True)
        video = EpisodeVideo(robot, args.output/'episode.mp4', 10) if args.video else None
        instruction = robot.env.base_env.scene.instruction  # Task text, not state or scoring information.
        event('initialized', observation_channels=['head_rgb', 'encoders', 'pelvis_imu'],
              task=instruction, scripted=scripted, static_strategy=bool(args.strategy_file))
        physics_wall = time.monotonic()
        next_tick_wall = physics_wall
        script_index = 0
        next_script = 0
        for _ in range(round(args.seconds*50)):
            now = sensors.ticket(task_version, strategy_version)
            if pending_plan is not None and pending_plan[0].done():
                future, ticket = pending_plan
                pending_plan = None
                try:
                    candidate, record = future.result()
                    completed_requests += 1
                    stale = ticket.stale_reason(now, task_version=task_version, strategy_version=strategy_version,
                                               max_age=12., max_move=.6,
                                               max_turn=.7, max_hand=.65)
                    if stale:
                        want_plan = True
                        event('strategy_rejected', reason=stale, record=record)
                    else:
                        strategy = candidate
                        strategy_version += 1
                        strategy_accepted_at = robot.tick/50
                        low_confidence = 0
                        want_plan = False
                        # Finish old bounded movement at the strategy boundary; retain hand pose.
                        adapter.hold()
                        event('strategy_accepted', strategy_version=strategy_version, record=record)
                        if strategy.task_complete:
                            outcome = 'planner_claimed_complete'
                            break
                except Exception as exc:
                    want_plan = True
                    event('strategy_error', type=type(exc).__name__)
            if pending_local is not None and pending_local[0].done():
                future, ticket, menu = pending_local
                pending_local = None
                try:
                    response = future.result()
                    stale = ticket.stale_reason(now, task_version=task_version, strategy_version=strategy_version)
                    if stale:
                        event('choice_rejected', reason=stale, response=response)
                    else:
                        name, confidence = validate_choice(response, menu, args.threshold)
                        status = adapter.start(name)
                        last_feedback = status
                        low_confidence = low_confidence+1 if confidence is not None and confidence < args.threshold else 0
                        if name == 'replan' or status != 'accepted' or low_confidence >= 3:
                            want_plan = True
                            adapter.hold()
                        actual_commands.append(dict(tick=robot.tick, action=name, status=status))
                        last_choice_tick = robot.tick
                        event('choice_applied', action=name, confidence=confidence, status=status, response=response)
                except Exception as exc:
                    adapter.hold()
                    want_plan = True
                    event('choice_error', type=type(exc).__name__)
                    # Protocol failure must not poison the next request on this stream.
                    outcome, error = 'local_inference_error', type(exc).__name__
                    break

            if scripted:
                if robot.tick >= next_script and script_index < len(args.scripted_primitives):
                    name = args.scripted_primitives[script_index]
                    status = adapter.start(name)
                    actual_commands.append(dict(tick=robot.tick, action=name, status=status))
                    event('scripted_primitive', action=name, status=status)
                    script_index += 1
                    next_script = robot.tick+50
            else:
                elapsed = robot.tick/50
                strategy_expired = strategy is not None and elapsed-strategy_accepted_at > 12.
                if strategy_expired and planner is not None:
                    adapter.hold()
                    want_plan = True
                due = elapsed-last_plan_request >= args.replan_seconds
                if (planner is not None and pending_plan is None and request_count < args.max_requests
                        and (strategy is None or want_plan or due) and elapsed-last_plan_request >= 1.):
                    path, state = snapshot()
                    ticket = sensors.ticket(task_version, strategy_version)
                    feedback = dict(reason=last_feedback, current_strategy=asdict(strategy) if strategy else None,
                                    recent_actions=actual_commands[-8:])
                    pending_plan = pool.submit(planner.decide, instruction, path, state, feedback), ticket
                    request_count += 1
                    last_plan_request = elapsed
                    want_plan = False
                    event('strategy_requested', request=request_count, capture_tick=robot.tick, image=path.name)
                if (strategy is not None and pending_local is None and choice_count < args.max_choices
                        and robot.tick >= adapter.until_tick-40 and robot.tick > last_choice_tick
                        and not (strategy_expired and planner is not None)):
                    path, state = snapshot()
                    ticket = sensors.ticket(task_version, strategy_version)
                    menu = strategy.menu()
                    sample = dict(task_type='choice', image=str(path), state_text=json.dumps(dict(
                        subgoal=strategy.subgoal, target=strategy.target, constraints=strategy.constraints,
                        proprioception=state), allow_nan=False),
                        question='Which next short robot action best advances the current subgoal in this image? '
                                 'Choose hold if motion is unnecessary or unsafe; choose replan if the strategy is invalid.',
                        allowed_history=[dict(c, elapsed_control_ticks=robot.tick-c['tick'])
                                         for c in actual_commands[-6:]],
                        options=[dict(id=p.name, text=p.description) for p in menu])
                    (args.output/f'choice_{choice_count:03}_input.json').write_text(json.dumps(sample, indent=2))
                    pending_local = pool.submit(worker.decide, sample), ticket, [p.name for p in menu]
                    choice_count += 1
                    event('choice_requested', request=choice_count, strategy_version=strategy_version)

            if pending_plan is not None:
                ticks_pending_plan += 1
                moving_pending_plan += int(adapter.active not in ('hold', 'replan'))
            ticks_pending_local += int(pending_local is not None)
            feedback = adapter.tick()
            if feedback:
                last_feedback, want_plan = feedback, True
                if not scripted:
                    strategy = None
                    strategy_version += 1
                event('execution_feedback', reason=feedback)
            # Evaluation is isolated from strategy/local observations and termination decisions.
            scores.append(bool(get_task_success(robot.env)))
            joints.append(robot.data.qpos.copy())
            targets.append(robot.last_targets.copy())
            if video is not None and robot.tick % 10 == 0:
                video.record(robot, adapter.active)
            if robot.tick % 100 == 0:
                event('progress', strategy_requests=request_count, local_requests=choice_count,
                      tracking_errors_m=adapter.errors())
                print(json.dumps(dict(sim_s=robot.tick/50, plans=request_count, choices=choice_count)), flush=True)
            next_tick_wall += .02
            remaining = next_tick_wall-time.monotonic()
            if remaining > 0:
                time.sleep(min(remaining, .02))
            else:
                # Never fast-forward the simulation to compensate for slow perception.
                next_tick_wall = time.monotonic()
        event('physics_finished', outcome=outcome, elapsed_wall_s=time.monotonic()-physics_wall)
    except Exception as exc:
        outcome, error = 'error', type(exc).__name__
        event('error', type=error)
        # API errors are never printed with request bodies or credentials.
        if robot is None:
            print('Initialization failed; inspect vision_worker.log and events.jsonl', flush=True)
    finally:
        # No pending result can control physics after termination.
        for pending, name in ((pending_local, 'local'), (pending_plan, 'strategy')):
            if pending is not None:
                try:
                    pending[0].result(timeout=35.)
                    event('terminal_reply_discarded', source=name)
                except Exception as exc:
                    event('terminal_reply_error', source=name, type=type(exc).__name__)
        pool.shutdown(wait=False, cancel_futures=True)
        if planner is not None:
            planner.close()
        if worker is not None:
            worker.close()
        evaluation = robot.observe() if robot is not None else None
        video_error = None
        if video is not None:
            try:
                video.write(robot)
            except Exception as exc:
                video_error = type(exc).__name__
        if sensors is not None:
            sensors.close()
        if robot is not None:
            robot.close()
        result = dict(task=args.task, outcome=outcome, error=error, video_error=video_error,
                      simulation_seconds=len(scores)/50, any_success=any(scores),
                      final_success=bool(evaluation and evaluation['official_task_success']),
                      success_frames=sum(scores), evaluation_only=evaluation,
                      api_requests_started=request_count, api_responses_consumed=completed_requests,
                      local_requests=choice_count, strategy_version=strategy_version,
                      physics_ticks_while_gpt_pending=ticks_pending_plan,
                      active_motion_ticks_while_gpt_pending=moving_pending_plan,
                      physics_ticks_while_local_pending=ticks_pending_local,
                      planner_reference_calls=len(robot.planner.records) if robot is not None else 0,
                      vision_source_commit=model_commit,
                      peak_body_target_delta_rad=adapter.peak_target_delta if adapter is not None else None,
                      backend=args.backend,
                      confidence_threshold=args.threshold if args.backend == 'heads' else None,
                      calibration_scope='upstream static tasks, not robotics' if args.backend == 'heads' else 'uncalibrated SFT generation',
                      mode='scripted_diagnostic' if args.scripted_primitives else
                           'fixed_strategy_live_vision' if args.strategy_file else 'gpt_vision_sonic',
                      code_sha256=hashes, commands=actual_commands, wall_seconds=time.monotonic()-started)
        (args.output/'result.json').write_text(json.dumps(result, indent=2, allow_nan=False))
        np.savez_compressed(args.output/'trajectory.npz', qpos=np.asarray(joints), body_targets=np.asarray(targets))
        stream.close()
        print(json.dumps({k:v for k,v in result.items() if k not in ('evaluation_only','commands','code_sha256')}), flush=True)
    return 0 if error is None else 2


def main():
    from .hmg_tasks import TASKS
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', choices=list(TASKS), default='05_drill_lift')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seconds', type=float, default=30.)
    p.add_argument('--max-requests', type=int, default=6)
    p.add_argument('--max-choices', type=int, default=60)
    p.add_argument('--threshold', type=float, default=.5)
    p.add_argument('--replan-seconds', type=float, default=5.)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--backend', choices=['heads', 'sft'], default='sft')
    p.add_argument('--gpu', default='0')
    p.add_argument('--video', action='store_true')
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--strategy-file', type=Path)
    modes.add_argument('--scripted-primitives', choices=list(CATALOG), nargs='+')
    args = p.parse_args()
    if not (0 < args.seconds <= 120 and 0 <= args.max_requests <= 12 and 1 <= args.max_choices <= 200
            and 0 <= args.threshold <= 1 and 1 <= args.replan_seconds <= 15):
        p.error('Invalid run bounds')
    raise SystemExit(run(args))


if __name__ == '__main__':
    main()
