"""Test position targets from Vision-Jev with text output or generic action choices."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .hmg_tasks import TaskDecision

ROOT = Path(__file__).resolve().parents[2]

SHORT_ACTIONS = {
    'walk_forward': ('Walk forward one short step', (.24, 0), (0, 0, 0), None),
    'walk_back': ('Walk backward one short step', (-.24, 0), (0, 0, 0), None),
    'walk_left': ('Step to the left', (0, .24), (0, 0, 0), None),
    'walk_right': ('Step to the right', (0, -.24), (0, 0, 0), None),
    'hand_forward': ('Move the right hand 5 cm forward', (0, 0), (.05, 0, 0), None),
    'hand_back': ('Move the right hand 5 cm backward', (0, 0), (-.05, 0, 0), None),
    'hand_left': ('Move the right hand 5 cm left', (0, 0), (0, .05, 0), None),
    'hand_right': ('Move the right hand 5 cm right', (0, 0), (0, -.05, 0), None),
    'hand_up': ('Move the right hand 5 cm up', (0, 0), (0, 0, .05), None),
    'hand_down': ('Move the right hand 5 cm down', (0, 0), (0, 0, -.05), None),
    'open': ('Open the right fingers', (0, 0), (0, 0, 0), 0),
    'close': ('Close the right fingers', (0, 0), (0, 0, 0), 1),
    'hold': ('Hold still and keep the current hand position and grip', (0, 0), (0, 0, 0), None),
}


def choice_sample(goal, state, image, previous_action):
    return dict(task_type='choice', image=str(image),
                state_text=f'Task: {goal}\nRobot measurements: {json.dumps(state)}',
                question='Which one action should the robot perform next to make progress on the task?',
                options=[dict(id=key, text=action[0]) for key, action in SHORT_ACTIONS.items()],
                allowed_history=[dict(action=previous_action)] if previous_action else [])


def choice_targets(action, current_grip):
    _, walk, wrist, grip = SHORT_ACTIONS[action]
    return dict(walk=list(walk), wrist=list(wrist), grip=current_grip if grip is None else grip)


def parse_targets(raw):
    text = raw.strip()
    if text.startswith('```json\n') and text.endswith('```'):
        text = text[8:-3]
    target = json.loads(text)
    if not isinstance(target, dict) or set(target) != {'walk', 'wrist', 'grip'}:
        raise ValueError('Expected walk, wrist and grip')
    for name, size, limit in (('walk', 2, .24), ('wrist', 3, .08)):
        vector = target[name]
        if (not isinstance(vector, list) or len(vector) != size
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in vector)):
            raise ValueError(f'Invalid {name} vector')
        norm = math.hypot(*vector)
        target[name] = [v*limit/norm for v in vector] if norm > limit else vector
    grip = target['grip']
    if type(grip) not in (int, float) or not math.isfinite(grip) or not 0 <= grip <= 1:
        raise ValueError('Invalid grip value')
    return target


def target_prompt(goal, state):
    return (
        f'You control this humanoid. Your goal is {goal} '
        f'Use its head-camera image and these robot measurements: {json.dumps(state)}. '
        'Return a JSON object with exactly three keys: walk, wrist, grip. '
        'walk has two numbers (forward and left velocity, at most 0.24 m/s). '
        'wrist has three numbers (right wrist displacement forward, left and up, at most 0.08 m). '
        'grip is one number from 0 (open) to 1 (closed). Values are in the robot body-heading frame. '
        'Take the next useful step. Set components to zero only when you want to hold them. '
        'Return the object only, without explanation.'
    )


class MotionTargets:
    def __init__(self, robot, body):
        robot.planner.frames[:, :7] = np.r_[body.base, body.quaternion]
        yaw = Rotation.from_euler('z', body.heading)
        self.facing = self.movement = body.heading
        self.positions = {s: yaw.inv().apply(body.wrists[s]-body.base) for s in robot.hands}
        self.orientations = {s: yaw.inv()*Rotation.from_quat(body.wrist_quaternions[s], scalar_first=True)
                             for s in robot.hands}
        self.walk, self.grip, self.expires = (0., 0.), 0., 0

    def expire(self, tick):
        if tick >= self.expires:
            self.walk = (0., 0.)

    def apply(self, target, tick, body, yaw, generic_choices):
        if any(target['wrist']):
            proposal = yaw.inv().apply(body.wrists['right']-body.base)+target['wrist']
            if not (-.15 <= proposal[0] <= .65 and abs(proposal[1]) <= .55 and abs(proposal[2]) <= .50):
                raise ValueError('Wrist target outside workspace')
            self.positions['right'] = proposal
        self.walk, self.grip, self.expires = target['walk'], target['grip'], tick+45
        if generic_choices and any(self.walk):
            self.expires = tick+100
        self.movement = math.remainder(body.heading+math.atan2(self.walk[1], self.walk[0]), 2*math.pi)

    def command(self, body, yaw):
        speed = math.hypot(*self.walk)
        return replace(TaskDecision.idle(), mode='walk' if speed else 'idle', speed=speed,
                       facing_yaw=self.facing, movement_yaw=self.movement, right_hand_closure=self.grip,
                       **{f'{s}_grasp_position': (body.base+yaw.apply(p)).tolist() for s, p in self.positions.items()},
                       **{f'{s}_wrist_quaternion': (yaw*r).as_quat(scalar_first=True).tolist()
                          for s, r in self.orientations.items()})


def run(args):
    from .software_render import select_software_egl
    select_software_egl()
    from humanoidmimicgen.dataset_playback import get_task_success
    from .hmg_suite import HMGTaskSonic
    from .hmg_visual_adapter import RGBSensors
    from .hmg_episode_video import EpisodeVideo
    from .render import png_bytes
    from ..visual_backends import LocalVisionWorker

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    worker = LocalVisionWorker(ROOT, out/'vision_worker.log', args.device, args.gpu, 'sft')
    robot = sensors = None
    try:
        source = ROOT.parent/'humanoidmimicgen/external/source_demo/datasets'/args.task/'demo.hdf5'
        robot = HMGTaskSonic(args.task, ROOT.parent/'SONIC', source, sensor_control=True)
        sensors = RGBSensors(robot)
        video = EpisodeVideo(robot, out/'episode.mp4', 10)
        goal = args.goal or robot.env.base_env.scene.instruction
        motion = MotionTargets(robot, sensors.body())
        pending = None
        previous_action = None
        generic_choices = getattr(args, 'generic_choices', False)
        scores, trajectory = [], []
        requests = pending_steps = accepted = moving_steps = invalid = 0
        next_request, deadline = 0, time.monotonic()
        with (out/'events.jsonl').open('w') as log, ThreadPoolExecutor(max_workers=1) as pool:
            def event(name, **fields):
                log.write(json.dumps(dict(event=name, tick=robot.tick, **fields), allow_nan=False)+'\n')
                log.flush()

            for _ in range(round(args.seconds*50)):
                tick = robot.tick
                body = sensors.body()
                yaw = Rotation.from_euler('z', body.heading)
                motion.expire(tick)
                if pending is not None and pending[0].done():
                    future, issued, base = pending
                    pending = None
                    output = future.result()
                    try:
                        if tick-issued > 100 or np.linalg.norm(body.base-base) > .14:
                            raise ValueError('Observation expired')
                        target = (choice_targets(output['action'], motion.grip) if generic_choices
                                  else parse_targets(output['raw_output']))
                        motion.apply(target, tick, body, yaw, generic_choices)
                        if generic_choices and any(motion.walk):
                            next_request = motion.expires
                        previous_action = output.get('action')
                        accepted += 1
                        event('targets_applied', targets=target, **output)
                    except (ValueError, KeyError) as exc:
                        invalid += 1
                        motion.walk = (0., 0.)
                        event('targets_rejected', reason=str(exc), **output)
                if pending is None and tick >= next_request and requests < args.max_requests:
                    state = dict(base_estimate_m=body.base.round(3).tolist(),
                                 right_wrist_m=yaw.inv().apply(body.wrists['right']-body.base).round(3).tolist(),
                                 right_fingers_rad=robot.data.qpos[sensors.finger_q['right']].round(3).tolist(),
                                 grip=motion.grip)
                    image = out/f'rgb_{requests:03d}.png'
                    image.write_bytes(png_bytes(sensors.image()))
                    sample = (choice_sample(goal, state, image, previous_action) if generic_choices else
                              dict(task_type='direct_targets', image=str(image), prompt=target_prompt(goal, state)))
                    pending = pool.submit(worker.decide, sample), tick, body.base.copy()
                    next_request = tick+20
                    requests += 1
                    event('targets_requested', observation=state, image=image.name)
                command = motion.command(body, yaw)
                pending_steps += pending is not None
                moving_steps += bool(command.speed)
                robot.advance(command, measured_body=body)
                scores.append(bool(get_task_success(robot.env)))
                trajectory.append(robot.data.qpos.copy())
                if robot.tick%10 == 0:
                    video.record(robot, previous_action or ('direct walk' if command.speed else 'direct wrist / hold'))
                deadline = max(deadline+.02, time.monotonic())
                time.sleep(max(0., deadline-time.monotonic()))
            if pending is not None:
                event('terminal_reply_discarded', **pending[0].result())
        result = dict(task=args.task, goal=goal, mode='generic_choices' if generic_choices else 'direct_targets',
                      simulation_seconds=len(scores)/50.,
                      local_requests=requests, accepted_targets=accepted, rejected_targets=invalid,
                      moving_steps=moving_steps, pending_physics_steps=pending_steps,
                      planner_reference_calls=len(robot.planner.records),
                      any_success=any(scores), final_success=scores[-1], success_steps=sum(scores),
                      evaluation_only=robot.observe())
        (out/'result.json').write_text(json.dumps(result, indent=2))
        np.savez_compressed(out/'trajectory.npz', qpos=np.asarray(trajectory))
        print(json.dumps({key: value for key, value in result.items() if key != 'evaluation_only'}), flush=True)
        video.write(robot)
    finally:
        worker.close()
        if sensors is not None:
            sensors.close()
        if robot is not None:
            robot.close()


def main():
    from .hmg_tasks import TASKS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--task', choices=TASKS, default='05_drill_lift')
    parser.add_argument('--goal', help='Optional previously obtained high-level goal')
    parser.add_argument('--generic-choices', action='store_true', help='Use fixed generic short actions')
    parser.add_argument('--seconds', type=float, default=35.)
    parser.add_argument('--max-requests', type=int, default=30)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--gpu', default='0')
    args = parser.parse_args()
    if not 0 < args.seconds <= 90 or not 1 <= args.max_requests <= 90:
        parser.error('Invalid episode bounds')
    run(args)


if __name__ == '__main__':
    main()
