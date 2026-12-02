"""Route ego observations to a movement expert and a Cartesian action expert."""

import argparse
import base64
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path

import cv2
import numpy as np

from ..api_config import APISettings
from .g1_api_planner import G1APIPlanner
from .g1_sonic import rotation
from .hmg_benchmark import request_with_retry, safe_error_chain, write_json
from .hmg_ego_pick import CAMERA, HEIGHT, WIDTH, PickSensors
from .hmg_tasks import TaskDecision
from .render import png_bytes
from .software_render import select_software_egl


TRIALS = {
    '05_drill_lift': 'Pick up the drill by its handle, lift it, and keep holding it.',
    '02_push_button': 'Press the red button on the control panel.',
}

# Tool geometry in the wrist frame. The stroke, grip and target are supplied
# by the caller. Both fixtures use the same Cartesian controller below.
HAND_POINTS = {'fingers': (.19, .018, 0.), 'grasp_center': (.102, .055, -.077)}
COLORS = {'red': (((0, 120, 45), (12, 255, 255)), ((167, 120, 45), (179, 255, 255))),
          'yellow': (((19, 130, 65), (44, 255, 255)),)}


@dataclass(frozen=True)
class BodyState:
    base: np.ndarray
    heading: float
    wrists: dict


class EgoSensors(PickSensors):
    def proprioception(self):
        s, d = self.robot, self.robot.data
        return {'body_joint_positions_rad': d.qpos[s.qa].tolist(),
                'body_joint_velocities_rad_s': d.qvel[s.va].tolist(),
                'finger_joint_positions_rad': {name: d.qpos[s.model.jnt_qposadr[s.model.actuator_trnid[h['act'], 0]]].tolist()
                                               for name, h in s.hands.items()},
                'base_orientation_wxyz': d.qpos[3:7].tolist(),
                'base_angular_velocity_rad_s': d.qvel[3:6].tolist()}

    def body(self):
        s, d = self.robot, self.robot.data
        heading = rotation(d.qpos[3:7])[:, 0]
        return BodyState(d.qpos[:3].copy(), math.atan2(heading[1], heading[0]),
                         {name: d.site_xpos[h['site']].copy() for name, h in s.hands.items()})


def locate(frame, pixel_xy, color):
    """Backproject a visible pixel or a nearby, caller-selected color region."""
    pixel = np.asarray(pixel_xy, dtype=float)*[WIDTH-1, HEIGHT-1]/1000
    u, v = np.rint(pixel).astype(int)
    radius = 55
    x0, x1 = max(0, u-radius), min(WIDTH, u+radius+1)
    y0, y1 = max(0, v-radius), min(HEIGHT, v+radius+1)
    if color in COLORS:
        hsv = cv2.cvtColor(frame.rgb[y0:y1, x0:x1], cv2.COLOR_RGB2HSV)
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in COLORS[color]:
            mask |= cv2.inRange(hsv, lo, hi)
        count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
        components = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= 8]
        if not components:
            return None
        selected = min(components, key=lambda i: np.linalg.norm(centers[i]+[x0,y0]-pixel))
        y, x = np.nonzero(labels == selected)
        y, x = y+y0, x+x0
    else:
        y, x = np.mgrid[max(0,v-2):min(HEIGHT,v+3), max(0,u-2):min(WIDTH,u+3)]
        y, x = y.ravel(), x.ravel()
    z = frame.depth[y, x]
    valid = np.isfinite(z) & (z > .10) & (z < 3.)
    if valid.sum() < 6:
        return None
    k = frame.intrinsics
    rays = np.column_stack(((x-k[0,2])/k[0,0], (y-k[1,2])/k[1,1], np.ones(len(z))))
    xyz = np.median(rays[valid]*z[valid,None], axis=0)
    return frame.camera_pose[:3,:3] @ xyz + frame.camera_pose[:3,3]


def project(frame, target):
    projected = frame.intrinsics @ ((target-frame.camera_pose[:3,3]) @ frame.camera_pose[:3,:3])
    if projected[2] <= .10:
        raise ValueError('Previous visual target is behind the camera')
    return (projected[:2]/projected[2]*1000/[WIDTH-1, HEIGHT-1]).tolist()


class Router(G1APIPlanner):
    def select(self, task, rgb, state, moves):
        def vector(size):
            return {'type': 'array', 'items': {'type': 'number'}, 'minItems': size, 'maxItems': size}

        def call_schema(name, fields):
            properties = {'expert': {'type': 'string', 'enum': [name]}, **fields}
            return {'type': 'object', 'properties': properties, 'required': list(properties),
                    'additionalProperties': False}

        fields = {'pixel_xy': vector(2), 'color': {'type': 'string', 'enum': ['none', *COLORS]},
                  'hand': {'type': 'string', 'enum': ['left', 'right']}}
        move = call_schema('move', {**fields, 'stand_off_m': {'type': 'number'}})
        action = call_schema('action', {**fields, 'hand_point': {'type': 'string', 'enum': list(HAND_POINTS)},
                                        'closure': {'type': 'number'}, 'stroke_m': vector(3)})
        available = ([move] if moves < 2 else [])+[action, call_schema('stop', {})]
        common = ('Choose which local expert to call. Use the robot head image and body state. '
                  'Return a visible target point [x,y] normalized 0-1000, '
                  'origin top left. Pick the red face for a button. For a yellow-black drill, '
                  'point at the lower yellow section next to the handle, just above the table. '
                  'Choose the more accessible hand, prefer the right hand for a nearly centered target. ')
        detail = ('Choose move when the target is farther than arm reach. Move preserves facing and approaches. '
                  'Use stand_off_m=0.36 for a small contact stroke against a panel, and 0.43 for grasping '
                  'an object on a table. Choose action when in reach. It reaches with the named hand '
                  'point, sets closure (0 open, 1 closed), then executes the stroke in meters '
                  '[forward,left,up] relative to the robot. For a button use fingers, closure 0, '
                  'and stroke [0.05,0,0]. For lifting a handled object use grasp_center, closure 1, '
                  'and stroke [0,0,0.24]. Choose stop if the task target cannot be located. ')
        context = ('This is the initial observation, before approaching.' if moves == 0 else
                   'The movement expert already approached the target. Choose action if now in reach.')
        request = {'task': task, 'proprioception': state}
        self.last_record = {'input': request, 'image': CAMERA, 'previous_move_calls': moves}
        response = self.client.responses.create(
            model=self.model, store=False, max_output_tokens=900, reasoning={'effort': 'low'},
            instructions=common+detail+context,
            input=[{'role': 'user', 'content': [{'type': 'input_text', 'text': json.dumps(request)},
                   {'type': 'input_image', 'image_url': 'data:image/png;base64,'+base64.b64encode(png_bytes(rgb)).decode()}]}],
            text={'format': {'type': 'json_schema', 'name': 'choose_expert', 'strict': True,
                             'schema': {'type': 'object', 'properties': {'call': {'anyOf': available}},
                                        'required': ['call'], 'additionalProperties': False}}})
        if response.status != 'completed' or not response.output_text:
            raise ValueError('GPT returned no expert target')
        result = json.loads(response.output_text)['call']
        self.last_record.update(output=result, model=response.model)
        return result


def validate(request, expert):
    def within(values, bound):
        return all(type(x) in (int,float) and math.isfinite(x) and abs(x) <= bound for x in values)

    pixel = request['pixel_xy']
    if len(pixel) != 2 or not within(pixel, 1000) or min(pixel) < 0:
        raise ValueError('Invalid normalized image point')
    if request['hand'] not in ('left', 'right') or request['color'] not in ('none', *COLORS):
        raise ValueError('Invalid target appearance or hand')
    if expert == 'move':
        if not .30 <= request['stand_off_m'] <= .65:
            raise ValueError('Stand-off distance outside supported range')
    elif (request['hand_point'] not in HAND_POINTS or not 0 <= request['closure'] <= 1
          or len(request['stroke_m']) != 3 or not within(request['stroke_m'], .30)):
        raise ValueError('Invalid Cartesian action goal')


def axes(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c,-s,0.], [s,c,0.], [0.,0.,1.]])


class MovementExpert:
    def execute(self, request, target, heading, episode):
        basis = axes(heading)
        side = 1 if request['hand'] == 'right' else -1
        goal = target+basis @ [-request['stand_off_m'], side*.095, 0.]
        moved = False
        for _ in range(14):
            body = episode.sensors.body()
            dx = goal[:2]-body.base[:2]
            delta = basis[:2,:2].T @ dx
            if delta[0] < .045 and abs(delta[1]) < .12:
                break
            # A small sideways error is corrected during the approach. Avoid a
            # stance correction step for tiny lateral errors near the panel.
            if abs(delta[1]) < .045:
                dx = basis[:2,0]*delta[0]
            distance = float(np.linalg.norm(dx))
            speed = min(.50, max(.24, distance*.9))
            yaw = math.atan2(dx[1], dx[0])
            interval = min(1.3, max(.35, .7*distance/speed))
            episode.run(replace(TaskDecision.idle(), mode='walk', speed=speed, facing_yaw=heading,
                                movement_yaw=yaw, seconds=interval), 'move', 'approach')
            moved = True
        if moved:
            episode.run(replace(TaskDecision.idle(), facing_yaw=heading, seconds=.7), 'move', 'settle')
        return 'executed' if moved else 'already_in_range'


class ActionExpert:
    def execute(self, request, target, heading, episode):
        hand = request['hand']
        basis = axes(heading)
        shape = np.asarray(HAND_POINTS[request['hand_point']]).copy()
        if hand == 'left':
            shape[1] *= -1
        contact = target - basis @ shape
        quat = [math.cos(heading/2), 0., 0., math.sin(heading/2)]
        stroke = basis @ request['stroke_m']
        closure = request['closure']
        clearance = episode.sensors.body().wrists[hand].copy()
        clearance[2] = max(clearance[2], contact[2]+.14)
        for name, goal, grip, hold in (
            ('clearance', clearance, 0., .65),
            ('pre_contact', contact+basis @ [-.12,0.,.14], 0., .45),
            ('contact', contact, 0., .42),
            ('set_grip', contact, closure, .65),
            ('stroke', contact+stroke, closure, .9),
        ):
            wrist = episode.sensors.body().wrists[hand]
            duration = float(np.clip(np.linalg.norm(goal-wrist)/.22+hold, .45, 3.8))
            command = replace(TaskDecision.idle(), facing_yaw=heading, seconds=duration,
                              **{hand+'_grasp_position': goal.tolist(), hand+'_wrist_quaternion': quat,
                                 hand+'_hand_closure': grip})
            episode.run(command, 'action', name)


class Episode:
    def __init__(self, robot, folder, video):
        self.robot = robot
        self.sensors = EgoSensors(robot)
        self.video = cv2.VideoWriter(str(folder/'episode.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                                     10, (2*WIDTH, HEIGHT)) if video else None
        if self.video is not None and not self.video.isOpened():
            raise ValueError('Cannot open recording')
        self.traces, self.scores = [], []

    def run(self, command, expert, stage):
        from humanoidmimicgen.dataset_playback import get_task_success

        trace = {'expert': expert, 'stage': stage, 'start_s': self.robot.tick/50,
                 'start_base_m': self.sensors.body().base.tolist(),
                 'speed_m_s': command.speed, 'left_wrist_target': command.left_grasp_position,
                 'right_wrist_target': command.right_grasp_position}
        self.traces.append(trace)
        for _ in range(round(command.seconds*50)):
            self.robot.advance(command)
            self.scores.append(get_task_success(self.robot.env))
            if self.video is not None and self.robot.tick % 5 == 0:
                image = np.hstack((self.robot.capture(), self.sensors.capture().rgb))
                cv2.putText(image, f'{expert} / {stage}', (18, 28), cv2.FONT_HERSHEY_SIMPLEX,
                            .68, (255,255,255), 2)
                self.video.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        body = self.sensors.body()
        trace.update(end_s=self.robot.tick/50, end_base_m=body.base.tolist(),
                     end_wrist_m={k:v.tolist() for k,v in body.wrists.items()})

    def close(self):
        if self.video is not None:
            self.video.release()
        self.robot.close()


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=TRIALS, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--local-plan', type=Path, help='Use recorded image-space requests instead of the GPT API')
    parser.add_argument('--no-video', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    select_software_egl()
    from .hmg_suite import HMGTaskSonic

    source = root.parent/f'humanoidmimicgen/external/source_demo/datasets/{args.task}/demo.hdf5'
    episode = Episode(HMGTaskSonic(args.task, root.parent/'SONIC', source), args.output, not args.no_video)
    router = None
    requests = []
    api_progress = {'api_calls_started': 0, 'api_calls_completed': 0, 'network_errors': []}
    redactions = ()
    moves = 0
    error = None
    try:
        local = json.loads(args.local_plan.read_text()) if args.local_plan else None
        if isinstance(local, dict):
            local = [dict(local[name], expert=name) for name in ('move', 'action')]
        if local is not None and (not isinstance(local, list) or not 1 <= len(local) <= 3):
            raise ValueError('A local plan must contain one to three expert calls')
        if local is None:
            settings = APISettings.load(root/'.env')
            redactions = (settings.api_key,)
            router = Router(settings)
        heading = episode.sensors.body().heading
        target = None
        for index in range(3 if local is None else len(local)):
            frame = episode.sensors.capture()
            capture_path = args.output/f'input_{index:02}.png'
            capture_path.write_bytes(png_bytes(frame.rgb))
            if local is not None:
                request = local[index]
            else:
                state = episode.sensors.proprioception()
                request = request_with_retry(
                    lambda: router.select(TRIALS[args.task], frame.rgb, state, moves),
                    api_progress, max_requests=6, retries=1, redactions=redactions,
                    on_progress=lambda: write_json(args.output/'api_progress.json', api_progress),
                )
                write_json(args.output/'api_progress.json', api_progress)
            expert = request['expert']
            if expert not in ('move', 'action', 'stop') or (expert == 'move' and moves >= 2):
                raise ValueError('Unavailable local expert call')
            if expert == 'stop':
                requests.append({'expert': expert, 'goal': request, 'api': None if local else router.last_record,
                                 'image_file': capture_path.name})
                break
            if local and expert == 'action' and request['pixel_xy'] is None:
                request = dict(request, pixel_xy=project(frame, target))
            validate(request, expert)
            target = locate(frame, request['pixel_xy'], request['color'])
            record = {'expert': expert, 'goal': request, 'api': None if local else router.last_record,
                      'visual_target_m': None if target is None else target.tolist(),
                      'image_file': capture_path.name}
            requests.append(record)
            print(json.dumps({k:v for k,v in record.items() if k != 'api'}), flush=True)
            if target is None:
                raise ValueError(f'{expert} did not receive a visible 3D target')
            if expert == 'move':
                record['execution'] = MovementExpert().execute(request, target, heading, episode)
                moves += 1
            else:
                ActionExpert().execute(request, target, heading, episode)
                break
    except Exception as exc:
        error = safe_error_chain(exc, redactions)[0]
    finally:
        if router is not None:
            router.close()
        final = episode.robot.observe()
        episode.close()
        success = [i for i,b in enumerate(episode.scores, 1) if b]
        result = {'task': args.task, 'error': error, 'api_calls': api_progress['api_calls_started'], **api_progress,
                  'any_success': bool(success), 'final_success': bool(final['official_task_success']),
                  'first_success_s': success[0]/50 if success else None, 'success_frames': len(success),
                  'duration_s': len(episode.scores)/50, 'requests': requests, 'trace': episode.traces,
                  'evaluation_only': {k: final[k] for k in ('objects','object_joints','hand_contacts','success_criteria')}}
        (args.output/'result.json').write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print(json.dumps({k:v for k,v in result.items() if k not in ('requests','trace','evaluation_only')}), flush=True)
    return 0 if not error and result['any_success'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
