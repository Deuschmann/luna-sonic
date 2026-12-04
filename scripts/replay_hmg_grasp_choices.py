"""Replay a recorded generic-action prefix, then test manually selected actions."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from luna_sonic.sim.hmg_direct_targets import MotionTargets, ROOT, SHORT_ACTIONS, choice_targets
from luna_sonic.sim.software_render import select_software_egl


def run(source, output, branch_tick, replacements, video):
    select_software_egl()
    from humanoidmimicgen.dataset_playback import get_task_success
    from luna_sonic.sim.hmg_episode_video import EpisodeVideo
    from luna_sonic.sim.hmg_suite import HMGTaskSonic
    from luna_sonic.sim.hmg_visual_adapter import RGBSensors
    from luna_sonic.sim.render import png_bytes

    result = json.loads((source/'result.json').read_text())
    task = result['task']
    events = [json.loads(line) for line in (source/'events.jsonl').read_text().splitlines()]
    actions = {e['tick']: e['targets'] for e in events if e['event']=='targets_applied'}
    rejected = {e['tick'] for e in events if e['event']=='targets_rejected'}
    expected = np.load(source/'trajectory.npz')['qpos']
    if task != '05_drill_lift' or result['mode'] != 'generic_choices' or not 0 < branch_tick <= len(expected):
        raise ValueError('Expected a generic-action Drill Lift run with a recorded branch tick')
    output.mkdir(parents=True, exist_ok=False)
    dataset = ROOT.parent/'humanoidmimicgen/external/source_demo/datasets'/task/'demo.hdf5'
    robot = HMGTaskSonic(task, ROOT.parent/'SONIC', dataset, sensor_control=True)
    sensors = RGBSensors(robot)
    try:
        env = robot.env.base_env
        drill = next(obj for obj in env.scene.mujoco_objects if obj.name == 'bottle')
        drill_geoms = {robot.model.geom(name).id for name in drill.contact_geoms}
        obj = robot.objects['bottle']
        motion = MotionTargets(robot, sensors.body())
        poses, scores, records = [], [], []
        max_error = 0.
        start_z = None
        active = 'hold'
        recording = None
        for tick in range(branch_tick+max(replacements, default=0)+100):
            body = sensors.body()
            yaw = Rotation.from_euler('z', body.heading)
            motion.expire(tick)
            if tick <= branch_tick and tick in actions:
                motion.apply(actions[tick], tick, body, yaw, True)
            if tick <= branch_tick and tick in rejected:
                motion.walk = (0., 0.)
            if tick == branch_tick:
                if max_error:
                    raise RuntimeError(f'Recorded prefix diverged by {max_error}')
                start_z = robot.data.xpos[obj, 2]
                (output/'start.png').write_bytes(png_bytes(sensors.image()))
                if video:
                    recording = EpisodeVideo(robot, output/'episode.mp4', 10)
            offset = tick-branch_tick
            if offset in replacements:
                active = replacements[offset]
                try:
                    motion.apply(choice_targets(active, motion.grip), tick, body, yaw, True)
                    records.append(dict(offset=offset, action=active, applied=True))
                except ValueError as exc:
                    records.append(dict(offset=offset, action=active, applied=False, reason=str(exc)))
            robot.advance(motion.command(body, yaw), measured_body=body)
            success = bool(get_task_success(robot.env))
            if tick < branch_tick:
                max_error = max(max_error, float(np.abs(robot.data.qpos-expected[tick]).max()))
                continue
            scores.append(success)
            poses.append(robot.data.qpos.copy())
            if recording and offset%10==9:
                recording.record(robot, active)
            fingers = set()
            for contact in robot.data.contact[:robot.data.ncon]:
                a, b = contact.geom1, contact.geom2
                if a in drill_geoms or b in drill_geoms:
                    hand_geom = b if a in drill_geoms else a
                    name = robot.model.body(robot.model.geom_bodyid[hand_geom]).name
                    if name.startswith('gripper0_right_'):
                        fingers.add(name)
            grasp = bool(env._check_grasp(env.robots[0].gripper['right'], drill))
            records.append(dict(offset=offset, object_lift_m=float(robot.data.xpos[obj,2]-start_z),
                                contacts=sorted(fingers), right_grasp=grasp, official_success=success))
        summary = dict(branch_tick=branch_tick, prefix_max_abs_qpos_difference=max_error,
                       selected_actions=list(replacements.items()), final_success=scores[-1],
                       success_steps=sum(scores), max_lift_m=max(r['object_lift_m'] for r in records if 'object_lift_m' in r),
                       max_contact_bodies=max(len(r['contacts']) for r in records if 'contacts' in r),
                       grasp_steps=sum(r.get('right_grasp', False) for r in records),
                       base_delta_m=(robot.data.qpos[:3]-expected[branch_tick-1,:3]).tolist(),
                       final=robot.observe())
        (output/'result.json').write_text(json.dumps(summary, indent=2))
        (output/'steps.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in records))
        (output/'final.png').write_bytes(png_bytes(sensors.image()))
        np.savez_compressed(output/'trajectory.npz', qpos=np.asarray(poses))
        print(json.dumps({key:value for key,value in summary.items() if key!='final'}), flush=True)
        if recording:
            recording.write(robot)
    finally:
        sensors.close()
        robot.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('branch_tick', type=int)
    parser.add_argument('commands', nargs='+', help='Branch-relative tick and action, e.g. 0:close')
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args()
    actions = {int(tick): action for tick, action in (entry.split(':', 1) for entry in args.commands)}
    if any(tick < 0 or action not in SHORT_ACTIONS for tick, action in actions.items()):
        parser.error('Use a non-negative tick and a generic action')
    run(args.source, args.output, args.branch_tick, actions, args.video)


if __name__ == '__main__':
    main()
