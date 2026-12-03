"""Replay recorded decision timing to isolate failures without model calls.

Interventions affect this diagnostic only. They are fixed-input counterfactuals,
not predictions of what GPT or Vision-Jev would choose in a changed scene.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


def run(args):
    from .software_render import select_software_egl
    select_software_egl()
    import mujoco
    import numpy as np
    from scipy.spatial.transform import Rotation
    from .hmg_suite import HMGTaskSonic
    from .hmg_visual_adapter import RGBSensors, ShortMotionAdapter
    from .hmg_episode_video import EpisodeVideo

    root = Path(__file__).resolve().parents[2]
    original = json.loads((args.source/'result.json').read_text())
    # Refuse to attribute a changed controller to the archived experiment.
    checked = {}
    for name in ['luna_sonic/sim/hmg_visual_adapter.py', 'luna_sonic/sim/hmg_suite.py',
                 'luna_sonic/sim/g1_sonic.py', 'luna_sonic/sim/sonic_native.py',
                 'luna_sonic/sim/hmg_sensor_state.py', 'luna_sonic/visual_control.py']:
        checked[name] = hashlib.sha256((root/name).read_bytes()).hexdigest()
        if checked[name] != original['code_sha256'][name]:
            raise ValueError(f'Controller differs from archived source: {name}')
    timeline = defaultdict(list)
    for line in (args.source/'events.jsonl').read_text().splitlines():
        item = json.loads(line)
        timeline[item['tick']].append(item)
    expected = np.load(args.source/'trajectory.npz')['qpos']
    ticks = len(expected) if args.branch_tick is None else args.branch_tick+200
    if ticks > len(expected):
        raise ValueError('Branch exceeds the recorded horizon')
    args.output.mkdir(parents=True, exist_ok=False)
    robot = sensors = video = None
    events, rows, trajectory, body_targets = [], [], [], []
    error = None
    strategy_at = None
    actual_nav_anchor = None
    initial_qpos = None
    phase_base = None
    try:
        task = original['task']
        demo = root.parent/'humanoidmimicgen/external/source_demo/datasets'/task/'demo.hdf5'
        robot = HMGTaskSonic(task, root.parent/'SONIC', demo, sensor_control=True)
        sensors = RGBSensors(robot)
        adapter = ShortMotionAdapter(robot, sensors)
        initial_qpos = robot.data.qpos.copy()
        evaluation = mujoco.MjData(robot.model)
        video = EpisodeVideo(robot, args.output/'episode.mp4', 10) if args.video else None
        for _ in range(ticks):
            t = robot.tick
            sensors.body()
            branch = args.branch_tick is not None and t >= args.branch_tick
            if branch:
                if t == args.branch_tick:
                    phase_base = robot.data.qpos[:3].copy()
                # Keep the same original short action, with a new decision every 0.5 s.
                if (t-args.branch_tick) % 25 == 0:
                    adapter.start('base_forward')
                    events.append(dict(tick=t, kind='diagnostic_continuation'))
            else:
                for item in timeline[t]:
                    kind = item['event']
                    if kind == 'strategy_accepted':
                        strategy_at = t
                        if not args.skip_strategy_hold:
                            adapter.hold()
                        events.append(dict(tick=t, kind='strategy_handoff', hold=not args.skip_strategy_hold))
                    elif kind == 'choice_applied':
                        name = item['action']
                        if name.startswith('base_') and adapter.nav_name != name:
                            actual_nav_anchor = robot.data.qpos[:3].copy()
                        status = adapter.start(name)
                        if status != item['status']:
                            events.append(dict(tick=t, kind='status_diff', actual=status, expected=item['status']))
                        if name == 'replan' or status != 'accepted':
                            adapter.hold()
                if strategy_at is not None and t-strategy_at > 600:
                    adapter.hold()
            if actual_nav_anchor is None:
                actual_nav_anchor = robot.data.qpos[:3].copy()
            old_nav_distance = adapter.nav_distance
            old_anchor = adapter.nav_anchor.copy()
            speed = float(np.linalg.norm(adapter.velocity)) if t < adapter.until_tick else 0.
            active = adapter.active if t < adapter.until_tick else 'hold'
            feedback = adapter.tick()
            measured = sensors.body()
            if speed and old_nav_distance+speed*.02 >= .24:
                events.append(dict(tick=robot.tick, kind='navigation_window',
                    nominal_command_distance_m=old_nav_distance+speed*.02,
                    estimated_displacement_m=float(np.linalg.norm(measured.base[:2]-old_anchor[:2])),
                    actual_displacement_m=float(np.linalg.norm(robot.data.qpos[:2]-actual_nav_anchor[:2])),
                    feedback=feedback))
                actual_nav_anchor = robot.data.qpos[:3].copy()
            if feedback:
                events.append(dict(tick=robot.tick, kind='execution_feedback', reason=feedback))
                strategy_at = None
            # Truth is evaluation only, never a target or feedback used by the adapter.
            evaluation.qpos[:] = robot.data.qpos
            mujoco.mj_kinematics(robot.model, evaluation)
            yaw = Rotation.from_quat(evaluation.qpos[3:7], scalar_first=True).as_euler('xyz')[2]
            obj = evaluation.xpos[robot.objects['bottle']]
            relative = Rotation.from_euler('z', yaw).inv().apply(obj-evaluation.qpos[:3])
            rows.append(dict(tick=robot.tick, active=active, base=robot.data.qpos[:3].tolist(),
                estimated_base=measured.base.tolist(), object_relative_m=relative.tolist(),
                wrist_target_relative_m={s:p.tolist() for s,p in adapter.positions.items()},
                wrist_tracking_error_m=adapter.errors(), finger_command=dict(adapter.closure),
                closest_fingertip_to_object_center_m=min(float(np.linalg.norm(evaluation.xpos[b]-obj))
                    for h in robot.hands.values() for b in h['fingertips'].values())))
            trajectory.append(robot.data.qpos.copy())
            body_targets.append(robot.last_targets.copy())
            if video is not None and robot.tick % 10 == 0:
                video.record(robot, 'diagnostic continuation' if branch else 'recorded decisions')
            if robot.tick % 500 == 0:
                print(json.dumps(dict(tick=robot.tick, base=rows[-1]['base'])), flush=True)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    finally:
        q = np.asarray(trajectory)
        prefix = (args.branch_tick if args.branch_tick is not None else
                  151 if args.skip_strategy_hold else len(q))
        prefix = min(prefix, len(q))
        result = dict(mode='fixed_input_failure_diagnostic', source=str(args.source),
            branch_tick=args.branch_tick, skip_strategy_hold=args.skip_strategy_hold,
            api_calls=0, local_model_calls=0, error=error,
            controller_sha256=checked,
            diagnostic_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            simulation_s=len(q)/50, matched_prefix_ticks=prefix,
            prefix_max_abs_qpos_difference=float(np.abs(q[:prefix]-expected[:prefix]).max()) if prefix else None,
            full_max_abs_qpos_difference=float(np.abs(q-expected[:len(q)]).max()) if len(q) else None,
            final=rows[-1] if rows else None,
            continuation_base_delta_m=(q[-1,:3]-phase_base).tolist() if phase_base is not None and len(q) else None,
            active_seconds={name:sum(r['active']==name for r in rows)/50 for name in sorted({r['active'] for r in rows})},
            events=events)
        (args.output/'result.json').write_text(json.dumps(result, indent=2))
        (args.output/'measurements.json').write_text(json.dumps(rows))
        np.savez_compressed(args.output/'trajectory.npz', qpos=q, body_targets=np.asarray(body_targets))
        if robot:
            (args.output/'planner.json').write_text(json.dumps(robot.planner.records))
        try:
            if video is not None:
                video.write(robot)
        finally:
            if sensors is not None:
                sensors.close()
            if robot is not None:
                robot.close()
        print(json.dumps({k:v for k,v in result.items() if k not in ['events','controller_sha256','final']}), flush=True)
    return 2 if error else 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--branch-tick', type=int, choices=[528, 1328])
    modes.add_argument('--skip-strategy-hold', action='store_true')
    p.add_argument('--video', action='store_true')
    raise SystemExit(run(p.parse_args()))


if __name__ == '__main__':
    main()
