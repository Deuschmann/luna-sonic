"""Test position targets from Vision-Jev with text output or generic action choices."""
import argparse
from collections import Counter, deque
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

WRIST_TURNS = {
    'wrist_left': ('Rotate the right wrist 15 degrees left about the vertical axis', (0, 0, 15)),
    'wrist_right': ('Rotate the right wrist 15 degrees right about the vertical axis', (0, 0, -15)),
    'wrist_tip_up': ('Tilt the right wrist 15 degrees up', (0, -15, 0)),
    'wrist_tip_down': ('Tilt the right wrist 15 degrees down', (0, 15, 0)),
}


def choice_sample(goal, state, image, previous_action, feedback=None, excluded=()):
    options = [dict(id=key, text=action[0]) for key, action in SHORT_ACTIONS.items()]
    question = 'Which one action should the robot perform next to make progress on the task?'
    history = [dict(action=previous_action)] if previous_action else []
    if feedback is not None:
        history = feedback
        options += [dict(id=key, text=turn[0]) for key, turn in WRIST_TURNS.items()]
        options = [option for option in options if option['id'] not in excluded]
        question += (' Use the execution feedback. If a move stalled, choose a different correction. '
                     'Close only when the open fingers are at the grasp point. '
                     'When there is possible grip support, test it with a small lift.')
    return dict(task_type='choice', image=str(image),
                state_text=f'Task: {goal}\nRobot measurements: {json.dumps(state)}',
                question=question, options=options, allowed_history=history)


def choice_targets(action, current_grip):
    if action in WRIST_TURNS:
        return dict(walk=[0, 0], wrist=[0, 0, 0], grip=current_grip, turn=WRIST_TURNS[action][1])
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


def action_feedback(action, start_base, motion, robot, sensors, body, yaw):
    wrist = yaw.inv().apply(body.wrists['right']-body.base)
    result = dict(action=action)
    if action.startswith('walk_'):
        direction = np.array([math.cos(motion.movement), math.sin(motion.movement)])
        distance = float((body.base[:2]-start_base[:2]) @ direction)
        result.update(status='moved' if distance >= .04 else 'blocked', travel_cm=round(100*distance, 1))
    elif action.startswith('hand_') or action.startswith('wrist_'):
        error = float(np.linalg.norm(motion.positions['right']-wrist))
        actual = Rotation.from_quat(body.wrist_quaternions['right'], scalar_first=True)
        angle = float(np.degrees(((yaw*motion.orientations['right'])*actual.inv()).magnitude()))
        reached = angle <= 12 if action in WRIST_TURNS else error <= .035
        result.update(status='reached' if reached else 'target_not_reached',
                      wrist_error_cm=round(100*error, 1), wrist_angle_error_deg=round(angle, 1))
    else:
        result['status'] = 'holding' if action == 'hold' else 'opened' if action == 'open' else 'closed'
    if motion.grip >= .9:
        commanded = robot.data.ctrl[robot.hands['right']['act']]
        position = robot.data.qpos[sensors.finger_q['right']]
        residuals = ((commanded-position)*np.sign(commanded))[[2, 4, 6]]
        supported = residuals[0] >= .12 and max(residuals[1:]) >= .09
        result.update(grip='possible_support' if supported else 'unconfirmed',
                      digit_residual_rad=residuals.round(3).tolist())
        if action == 'close' and not supported:
            result['status'] = 'grip_unconfirmed'
    return result


NO_PROGRESS = frozenset(('blocked', 'target_not_reached', 'grip_unconfirmed', 'holding', 'rejected'))


def excluded_actions(history, grip):
    failures = Counter(item['action'] for item in list(history)[-4:] if item['status'] in NO_PROGRESS)
    return {action for action, count in failures.items() if count >= 2} | {'close' if grip else 'open'}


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
        if 'turn' in target:
            self.positions['right'] = yaw.inv().apply(body.wrists['right']-body.base)
            self.orientations['right'] = Rotation.from_euler('xyz', target['turn'], degrees=True)*self.orientations['right']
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

    def observation(self, robot, sensors, body, yaw):
        return dict(base_estimate_m=body.base.round(3).tolist(),
                    right_wrist_m=yaw.inv().apply(body.wrists['right']-body.base).round(3).tolist(),
                    right_fingers_rad=robot.data.qpos[sensors.finger_q['right']].round(3).tolist(),
                    grip=self.grip)


def run(args):
    from .software_render import select_software_egl
    select_software_egl()
    from humanoidmimicgen.dataset_playback import get_task_success
    from .hmg_suite import HMGTaskSonic
    from .hmg_visual_adapter import RGBSensors
    from .hmg_episode_video import EpisodeVideo
    from .render import png_bytes
    from ..api_config import APISettings
    from ..visual_backends import GPTStrategy, LocalVisionWorker

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    worker = LocalVisionWorker(ROOT, out/'vision_worker.log', args.device, args.gpu, 'sft')
    robot = sensors = corrector = None
    feedback_enabled = getattr(args, 'feedback', False)
    try:
        if getattr(args, 'gpt_correction', False):
            corrector = GPTStrategy(APISettings.load(ROOT/'.env'))
        source = ROOT.parent/'humanoidmimicgen/external/source_demo/datasets'/args.task/'demo.hdf5'
        robot = HMGTaskSonic(args.task, ROOT.parent/'SONIC', source, sensor_control=True)
        sensors = RGBSensors(robot)
        video = EpisodeVideo(robot, out/'episode.mp4', 10)
        goal = args.goal or robot.env.base_env.scene.instruction
        subgoal = None
        motion = MotionTargets(robot, sensors.body())
        pending = None
        correction = None
        awaiting_feedback = None
        history = deque(maxlen=6)
        corrections = 0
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
                if awaiting_feedback is not None and tick >= next_request:
                    action, origin = awaiting_feedback
                    feedback = action_feedback(action, origin, motion, robot, sensors, body, yaw)
                    history.append(feedback)
                    event('execution_feedback', **feedback)
                    awaiting_feedback = None
                if correction is not None and correction.done():
                    try:
                        reply = correction.result()
                        subgoal = reply['subgoal']
                        event('gpt_correction_received', **reply)
                    except Exception as exc:
                        event('gpt_correction_failed', error=type(exc).__name__)
                    correction = None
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
                        if feedback_enabled:
                            settle = 100 if any(motion.walk) else 65 if previous_action == 'close' else 36
                            next_request = tick+settle
                            awaiting_feedback = previous_action, body.base.copy()
                        accepted += 1
                        event('targets_applied', targets=target, **output)
                    except (ValueError, KeyError) as exc:
                        invalid += 1
                        motion.walk = (0., 0.)
                        event('targets_rejected', reason=str(exc), **output)
                        if feedback_enabled and output.get('action'):
                            history.append(dict(action=output['action'], status='rejected', reason=str(exc)))
                if pending is None and correction is None and tick >= next_request and requests < args.max_requests:
                    state = motion.observation(robot, sensors, body, yaw)
                    recent = list(history)
                    if feedback_enabled:
                        wrist = Rotation.from_quat(body.wrist_quaternions['right'], scalar_first=True)
                        state['right_wrist_rotvec_deg'] = np.degrees((yaw.inv()*wrist).as_rotvec()).round(1).tolist()
                    stalled = sum(item['status'] in NO_PROGRESS for item in recent[-4:]) >= 3
                    replan = corrector is not None and corrections == 0 and stalled
                    image = out/('correction.png' if replan else f'rgb_{requests:03d}.png')
                    image.write_bytes(png_bytes(sensors.image()))
                    if replan:
                        correction = pool.submit(corrector.correct, goal, image, state, recent)
                        corrections += 1
                        event('gpt_correction_requested', observation=state, image=image.name, feedback=recent)
                    else:
                        active_goal = f'{goal}\nCurrent subgoal: {subgoal}' if subgoal else goal
                        sample = (choice_sample(active_goal, state, image, previous_action,
                                                recent if feedback_enabled else None,
                                                excluded_actions(recent, motion.grip) if feedback_enabled else ())
                                  if generic_choices else dict(task_type='direct_targets', image=str(image),
                                                               prompt=target_prompt(goal, state)))
                        pending = pool.submit(worker.decide, sample), tick, body.base.copy()
                        next_request = tick+20
                        requests += 1
                        event('targets_requested', observation=state, image=image.name,
                              **(dict(feedback=recent, options=[x['id'] for x in sample['options']],
                                      subgoal=subgoal) if feedback_enabled else {}))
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
            if correction is not None:
                try:
                    event('terminal_correction_discarded', **correction.result())
                except Exception as exc:
                    event('gpt_correction_failed', error=type(exc).__name__)
        result = dict(task=args.task, goal=goal, mode='generic_choices' if generic_choices else 'direct_targets',
                      simulation_seconds=len(scores)/50.,
                      local_requests=requests, accepted_targets=accepted, rejected_targets=invalid,
                      moving_steps=moving_steps, pending_physics_steps=pending_steps,
                      planner_reference_calls=len(robot.planner.records),
                      feedback_enabled=feedback_enabled, gpt_calls=corrections, corrective_subgoal=subgoal,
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
        if corrector is not None:
            corrector.close()


def main():
    from .hmg_tasks import TASKS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--task', choices=TASKS, default='05_drill_lift')
    parser.add_argument('--goal', help='Optional previously obtained high-level goal')
    parser.add_argument('--generic-choices', action='store_true', help='Use fixed generic short actions')
    parser.add_argument('--feedback', action='store_true', help='Measure the result of each short action')
    parser.add_argument('--gpt-correction', action='store_true', help='Allow one GPT correction after local failures')
    parser.add_argument('--seconds', type=float, default=35.)
    parser.add_argument('--max-requests', type=int, default=30)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--gpu', default='0')
    args = parser.parse_args()
    if not 0 < args.seconds <= 90 or not 1 <= args.max_requests <= 90:
        parser.error('Invalid episode bounds')
    if (args.feedback and not args.generic_choices) or (args.gpt_correction and not args.feedback):
        parser.error('Use --generic-choices with --feedback, and --feedback with --gpt-correction')
    run(args)


if __name__ == '__main__':
    main()
