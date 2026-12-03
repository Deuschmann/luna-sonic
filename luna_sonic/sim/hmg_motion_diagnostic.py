"""Fixed short-action probes, without API, vision inference or object-state control.

These are actuator/adapter diagnostics, never autonomous benchmark successes.
Simulator truth is copied into a separate evaluation data object after each step.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time


def schedule(case):
    if case == 'walk':
        return [(0, 'hold')]+[(100+25*i, 'base_forward') for i in range(20)]+[(600, 'hold')], 700
    if case == 'reach':
        names = ['right_hand_up']*4+['right_hand_forward']*4+['right_hand_back']*4+['right_hand_down']*4
    else:
        names = ['right_fingers_close']*5+['right_fingers_open']*5
    return [(0, 'hold')]+[(100+50*i, n) for i, n in enumerate(names)], 200+50*len(names)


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
    args.output.mkdir(parents=True, exist_ok=False)
    sources = ['luna_sonic/sim/hmg_motion_diagnostic.py', 'luna_sonic/sim/hmg_visual_adapter.py',
               'luna_sonic/sim/hmg_suite.py', 'luna_sonic/sim/sonic_native.py',
               'luna_sonic/sim/hmg_sensor_state.py', 'luna_sonic/visual_control.py']
    hashes = {p: hashlib.sha256((root/p).read_bytes()).hexdigest() for p in sources}
    actions, ticks = schedule(args.case)
    robot = sensors = video = None
    rows, events, qpos, targets = [], [], [], []
    error = None
    started = time.monotonic()
    try:
        source = root.parent/'humanoidmimicgen/external/source_demo/datasets/05_drill_lift/demo.hdf5'
        robot = HMGTaskSonic('05_drill_lift', root.parent/'SONIC', source, sensor_control=True)
        sensors = RGBSensors(robot)
        adapter = ShortMotionAdapter(robot, sensors)
        evaluation = mujoco.MjData(robot.model)
        video = EpisodeVideo(robot, args.output/'episode.mp4', 10) if args.video else None
        action_index = 0
        for _ in range(ticks):
            if action_index < len(actions) and robot.tick == actions[action_index][0]:
                name = actions[action_index][1]
                status = adapter.start(name)
                events.append(dict(tick=robot.tick, action=name, status=status))
                action_index += 1
            feedback = adapter.tick()
            if feedback:
                events.append(dict(tick=robot.tick, feedback=feedback))
            body = sensors.body()
            # Read-only truth channel; no value below is fed into the controller.
            evaluation.qpos[:] = robot.data.qpos
            mujoco.mj_kinematics(robot.model, evaluation)
            truth_yaw = Rotation.from_quat(evaluation.qpos[3:7], scalar_first=True).as_euler('xyz')[2]
            yaw = Rotation.from_euler('z', truth_yaw)
            measured = {s: yaw.inv().apply(evaluation.site_xpos[h['site']]-evaluation.qpos[:3]).tolist()
                        for s, h in robot.hands.items()}
            rows.append(dict(tick=robot.tick, active=adapter.active,
                estimated_base=body.base.tolist(), actual_base=evaluation.qpos[:3].tolist(),
                actual_yaw_rad=float(truth_yaw), desired_wrists={s:p.tolist() for s,p in adapter.positions.items()},
                actual_relative_wrists=measured, estimated_tracking_errors=adapter.errors(),
                finger_command=dict(adapter.closure), finger_actual={
                    s:robot.data.qpos[sensors.finger_q[s]].tolist() for s in robot.hands}))
            qpos.append(robot.data.qpos.copy())
            targets.append(robot.last_targets.copy())
            if video is not None and robot.tick % 10 == 0:
                video.record(robot, adapter.active)
            if robot.tick % 100 == 0:
                print(json.dumps(dict(case=args.case, sim_s=robot.tick/50,
                                      actual_base=rows[-1]['actual_base'])), flush=True)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    finally:
        result = dict(case=args.case, mode='fixed_action_diagnostic', api_calls=0,
            object_truth_used_for_control=False, error=error, simulation_s=len(rows)/50,
            schedule=actions, events=events, code_sha256=hashes,
            planner_calls=len(robot.planner.records) if robot else 0,
            wall_s=time.monotonic()-started)
        if rows:
            base = np.array([r['actual_base'] for r in rows])
            estimated = np.array([r['estimated_base'] for r in rows])
            result.update(actual_base_delta_m=(base[-1]-base[0]).tolist(),
                estimated_base_delta_m=(estimated[-1]-estimated[0]).tolist(),
                max_abs_yaw_deg=float(np.rad2deg(np.abs([r['actual_yaw_rad'] for r in rows])).max()),
                minimum_base_height_m=float(base[:,2].min()),
                peak_target_step_after_1s_rad=float(np.abs(np.diff(np.array(targets)[50:], axis=0)).max()),
                final=rows[-1])
        (args.output/'result.json').write_text(json.dumps(result, indent=2))
        (args.output/'measurements.json').write_text(json.dumps(rows))
        np.savez_compressed(args.output/'trajectory.npz', qpos=np.asarray(qpos), body_targets=np.asarray(targets))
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
        print(json.dumps(result), flush=True)
    return 2 if error else 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', choices=['walk', 'reach', 'fingers'], required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--video', action='store_true')
    raise SystemExit(run(p.parse_args()))


if __name__ == '__main__':
    main()
