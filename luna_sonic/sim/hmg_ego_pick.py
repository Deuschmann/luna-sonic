"""First-person GPT skill selection and an RGB-D retargeted Drill Lift expert."""

import argparse
import base64
from dataclasses import dataclass, replace
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np
from robosuite.utils.camera_utils import (get_camera_extrinsic_matrix,
                                          get_camera_intrinsic_matrix, get_real_depth_map)

from ..api_config import APISettings
from .g1_api_planner import G1APIPlanner
from .hmg_drill_api import DrillDecision
from .render import png_bytes
from .software_render import select_software_egl


CAMERA = 'robot0_oak_egoview'
WIDTH, HEIGHT = 640, 480


@dataclass(frozen=True)
class PickFrame:
    rgb: np.ndarray
    depth: np.ndarray
    intrinsics: np.ndarray
    camera_pose: np.ndarray

    def components(self):
        # Task-specific yellow tool segmentation from RGB, using no MuJoCo IDs.
        hsv = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, (19, 130, 65), (44, 255, 255))
        count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
        choices = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= 10]
        return labels, stats, centers, choices

    def locate(self, pixel=None):
        labels, stats, centers, choices = self.components()
        if pixel is None:
            choices.sort(key=lambda i: -stats[i, cv2.CC_STAT_AREA])
        else:
            distances = np.linalg.norm(centers - pixel, axis=1)
            choices = sorted((i for i in choices if distances[i] <= 85), key=distances.__getitem__)
        f = self.intrinsics
        for index in choices:
            row, col = np.nonzero(labels == index)
            z = self.depth[row, col]
            valid = np.isfinite(z) & (z > .12) & (z < 2.8)
            if valid.sum() < 8:
                continue
            rays = np.stack(((col-f[0, 2])/f[0, 0], (row-f[1, 2])/f[1, 1], np.ones(len(row))), axis=1)
            center = np.median((rays*z[:, None])[valid], axis=0)
            return self.camera_pose[:3, :3] @ center + self.camera_pose[:3, 3], centers[index]
        return None, None

    def track(self, estimate):
        point = (estimate-self.camera_pose[:3, 3]) @ self.camera_pose[:3, :3]
        if point[2] <= .12:
            return None
        pixel = (self.intrinsics @ point)[:2] / point[2]
        return self.locate(pixel)[0]


class PickSensors:
    def __init__(self, robot):
        self.robot = robot
        self.sim = robot.env.base_env.sim
        self.intrinsics = get_camera_intrinsic_matrix(self.sim, CAMERA, HEIGHT, WIDTH)

    def capture_rgbd(self):
        rgb, depth = self.sim.render(width=WIDTH, height=HEIGHT, camera_name=CAMERA, depth=True)
        return rgb[::-1].copy(), get_real_depth_map(self.sim, depth[::-1])

    def capture(self):
        rgb, depth = self.capture_rgbd()
        # Ideal calibrated camera pose in a local odometry frame, supplied by
        # simulation here. A real robot would combine FK and state estimation.
        return PickFrame(rgb, depth, self.intrinsics, get_camera_extrinsic_matrix(self.sim, CAMERA))

    def proprioception(self):
        s, d = self.robot, self.robot.data
        return {'body_joint_positions_rad': d.qpos[s.qa].tolist(),
                'body_joint_velocities_rad_s': d.qvel[s.va].tolist(),
                'finger_joint_positions_rad': d.qpos[s.hqa].tolist(),
                'base_orientation_wxyz': d.qpos[3:7].tolist(),
                'base_angular_velocity_rad_s': d.qvel[3:6].tolist(),
                'right_gripper_command': s.hand_closure}


class PickPlanner(G1APIPlanner):
    def select(self, rgb, proprioception):
        payload = {'task': 'Pick up the drill on the table with the right hand and hold it.',
                   'proprioception': proprioception, 'available_skills': ['pick_right', 'stop']}
        properties = {'skill': {'type': 'string', 'enum': payload['available_skills']},
                      'pixel_xy': {'type': ['array', 'null'], 'items': {'type': 'integer'},
                                   'minItems': 2, 'maxItems': 2},
                      'rationale': {'type': 'string'}}
        self.last_record = {'input': payload, 'image': CAMERA}
        response = self.client.responses.create(
            model=self.model, store=False, reasoning={'effort': 'low'}, max_output_tokens=1200,
            instructions='Use the first-person image to choose pick_right if the requested drill is visible. '
                         'For pick_right give a point ON the visible yellow-and-black drill, using integer '
                         '[x,y] from 0 to 1000 across the full image, from top-left to bottom-right. '
                         'The skill itself walks up, reaches, closes the hand, and lifts. '
                         'If the drill is not visible, return stop and null. Give a short Chinese rationale.',
            input=[{'role': 'user', 'content': [
                {'type': 'input_text', 'text': json.dumps(payload)},
                {'type': 'input_image', 'image_url': 'data:image/png;base64,' + base64.b64encode(png_bytes(rgb)).decode()}
            ]}], text={'format': {'type': 'json_schema', 'name': 'select_drill_skill', 'strict': True,
                                 'schema': {'type': 'object', 'properties': properties,
                                            'required': list(properties), 'additionalProperties': False}}})
        if response.status != 'completed' or not response.output_text:
            raise RuntimeError('GPT returned no completed skill selection')
        result = json.loads(response.output_text)
        point = result['pixel_xy']
        if result['skill'] == 'pick_right' and not (point and all(0 <= v <= 1000 for v in point)):
            raise ValueError('Pick requires an in-image target pixel')
        self.last_record.update(output=result, model=response.model, response_id=response.id)
        return result


def fit_expert(robot, sensors, teacher):
    """Fit target-relative action prototypes and visual landmarks from one demo."""
    records = json.loads((teacher/'api_decisions.json').read_text())
    with np.load(teacher/'trajectory.npz') as track:
        qpos = track['qpos']
    starts = [r for r in records if not r['decision']['done']]
    phases = []
    initial = robot.data.qpos.copy()
    try:
        for record in starts:
            tick = record['simulation_tick']
            robot.data.qpos[:] = qpos[tick-1] if tick else initial
            mujoco.mj_forward(robot.model, robot.data)
            frame = sensors.capture()
            target = frame.track(anchor) if phases else frame.locate()[0]
            if not phases:
                if target is None:
                    raise RuntimeError('No visual target in the training demonstration')
                anchor = target
            action = DrillDecision.parse(json.dumps(record['decision']))
            phases.append({'action': record['decision'], 'visual_landmark': None if target is None else target.tolist(),
                           'wrist_offset': (np.asarray(action.right_grasp_position)-anchor).tolist()})
    finally:
        robot.data.qpos[:] = initial
        mujoco.mj_forward(robot.model, robot.data)
    return {'anchor': anchor.tolist(), 'phases': phases, 'demonstrations': 1}


def execute(robot, sensors, first_frame, expert, selection, out, *, retarget=True, record_video=True,
            learned_wrist=None):
    observations, commands = [], []
    if selection['skill'] != 'pick_right':
        return observations, commands, 'gpt_stopped'
    pixel = np.asarray(selection['pixel_xy'])*(np.array([WIDTH, HEIGHT])-1)/1000
    anchor = np.asarray(expert['anchor'])
    detected, _ = first_frame.locate(pixel)
    if detected is None:
        return observations, commands, 'target_not_found'
    shift = detected-anchor
    if np.linalg.norm(shift) > .18:
        return observations, commands, 'target_outside_workspace'
    if not retarget:
        shift = np.zeros(3)
    video = (cv2.VideoWriter(str(out/'episode.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10, (2*WIDTH, HEIGHT))
             if record_video else None)
    if video is not None and not video.isOpened():
        raise RuntimeError('Could not open episode video')
    learned_correction = np.zeros(3)
    try:
        for index, phase in enumerate(expert['phases']):
            action = DrillDecision.parse(json.dumps(phase['action']))
            # Before closure, align against the corresponding visual landmark.
            # Large discrepancies indicate a different visible surface or occlusion.
            landmark = phase['visual_landmark']
            if retarget and 0 < index < 6 and landmark is not None:
                current = sensors.capture().track(np.asarray(landmark)+shift)
                if current is not None:
                    candidate = current-np.asarray(landmark)
                    delta = candidate-shift
                    if .02 < np.linalg.norm(delta) < .07:
                        shift = shift + .5*delta
            goal = anchor+phase['wrist_offset']+shift
            wrist_record = {}
            if learned_wrist is not None and index in (4, 5):
                predicted, wrist_record = learned_wrist(sensors.capture().rgb, goal)
                learned_correction = predicted-goal
            goal = goal+learned_correction
            action = replace(action, right_grasp_position=goal.tolist())
            commands.append({'tick': robot.tick, 'phase': index+1, 'target_shift_m': shift.tolist(),
                             'wrist_target_m': goal.tolist(), 'speed_m_s': action.speed,
                             'hand_closure': action.right_hand_closure, **wrist_record})
            for _ in range(round(action.seconds*50)):
                observations.append(robot.step(action))  # Official scores go only to the evaluator.
                if video is not None and robot.tick % 5 == 0:
                    views = np.hstack((robot.capture(), sensors.capture().rgb))
                    cv2.putText(views, 'External view (recording only)', (16, 24), cv2.FONT_HERSHEY_SIMPLEX, .57, (255,255,255), 2)
                    cv2.putText(views, 'Robot head camera', (WIDTH+16, 24), cv2.FONT_HERSHEY_SIMPLEX, .57, (255,255,255), 2)
                    video.write(cv2.cvtColor(views, cv2.COLOR_RGB2BGR))
        return observations, commands, 'motion_finished'
    finally:
        if video is not None:
            video.release()


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--expert', type=Path)
    parser.add_argument('--fit', type=Path, metavar='TEACHER_RUN')
    parser.add_argument('--local', action='store_true', help='Use image segmentation to select the target without GPT')
    parser.add_argument('--shift-y', type=float, default=0., help='Shift the drill for a held-out simulation case')
    parser.add_argument('--fixed-wrist', action='store_true', help='Ablation: keep the demonstration wrist targets')
    parser.add_argument('--no-video', action='store_true', help='Skip rendering the output video')
    parser.add_argument('--learned-wrist', type=Path, help='Use a learned correction for the final wrist translation')
    parser.add_argument('--rule-forward', action='store_true', help='Diagnostic: keep the rule wrist goal along world x')
    args = parser.parse_args()
    if (args.expert is None) == (args.fit is None):
        parser.error('choose exactly one of --expert and --fit')
    if args.learned_wrist and (args.fit or args.fixed_wrist):
        parser.error('--learned-wrist requires a rollout with visual retargeting')
    if args.rule_forward and not args.learned_wrist:
        parser.error('--rule-forward requires --learned-wrist')
    args.output.mkdir(parents=True, exist_ok=False)
    select_software_egl()
    from .hmg_drill_api import HMGDrillSonic

    source = root.parent/'humanoidmimicgen/external/source_demo/datasets/05_drill_lift/demo.hdf5'
    robot = HMGDrillSonic(root.parent/'SONIC', source)
    try:
        sensors = PickSensors(robot)
        if args.fit:
            expert = fit_expert(robot, sensors, args.fit)
            (args.output/'expert.json').write_text(json.dumps(expert, indent=2))
            return
        expert = json.loads(args.expert.read_text())
        if args.shift_y:
            joint = robot.model.body_jntadr[robot.object_body]
            robot.data.qpos[robot.model.jnt_qposadr[joint]+1] += args.shift_y
            mujoco.mj_forward(robot.model, robot.data)
        first = sensors.capture()
        (args.output/'gpt_input.png').write_bytes(png_bytes(first.rgb))
        api_calls = 0
        if args.local:
            _, center = first.locate()
            selection = {'skill': 'stop', 'pixel_xy': None} if center is None else {
                'skill': 'pick_right', 'pixel_xy': np.rint(center*1000/[WIDTH-1, HEIGHT-1]).astype(int).tolist()}
        else:
            planner = PickPlanner(APISettings.load(root/'.env'))
            try:
                api_calls += 1
                selection = planner.select(first.rgb, sensors.proprioception())
            finally:
                (args.output/'gpt_request.json').write_text(json.dumps(planner.last_record, ensure_ascii=False, indent=2))
                planner.close()
        print(json.dumps(selection, ensure_ascii=False), flush=True)
        learned_wrist = None
        if args.learned_wrist:
            from .hmg_wrist_learning import LearnedWrist
            learned_wrist = LearnedWrist(robot, args.learned_wrist, keep_forward=args.rule_forward)
        frames, commands, outcome = execute(robot, sensors, first, expert, selection, args.output,
                                            retarget=not args.fixed_wrist, record_video=not args.no_video,
                                            learned_wrist=learned_wrist)
        success = [i for i, obs in enumerate(frames) if obs['official_task_success']]
        result = {'outcome': outcome, 'any_success': bool(success), 'final_success': bool(frames and frames[-1]['official_task_success']),
                  'max_lift_m': max((obs['object_lift_m'] for obs in frames), default=0.),
                  'first_success_s': frames[success[0]]['time'] if success else None,
                  'success_frames': len(success), 'ticks': robot.tick, 'api_calls': api_calls,
                  'shift_y_m': args.shift_y, 'visual_retargeting': not args.fixed_wrist,
                  'learned_wrist': args.learned_wrist is not None,
                  'rule_forward': args.rule_forward,
                  'selector': selection, 'commands': commands}
        (args.output/'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
        print(json.dumps(result, ensure_ascii=False), flush=True)
    finally:
        robot.close()


if __name__ == '__main__':
    main()
