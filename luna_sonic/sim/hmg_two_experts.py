"""Route ego observations to a movement expert and a Cartesian action expert."""

import argparse
import base64
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from ..api_config import APISettings
from .g1_api_planner import G1APIPlanner
from .g1_sonic import rotation
from .hmg_benchmark import file_hash, request_with_retry, safe_error_chain, write_json
from .hmg_ego_pick import CAMERA, HEIGHT, WIDTH, PickSensors
from .hmg_sensor_state import SensorOdometry, rgbd_points, sensor_slice
from .hmg_tasks import TaskDecision
from .render import png_bytes
from .software_render import select_software_egl


TRIALS = {
    '05_drill_lift': 'Pick up the drill by its handle, lift it, and keep holding it.',
    '02_push_button': 'Press the red button on the control panel.',
}
SUITE = {
    '01_box_lift_floor': 'Pick up the long box from the floor with both hands and lift it upright.',
    '03_box_lift': 'Pick up the box from the table with both hands and lift it upright.',
    '04_push_shelf_forward': 'Push the wheeled shelf with the box on it into the marked floor area. Keep the box on the upright shelf.',
    '06_drill_pnp': 'Pick up the drill from one table, carry it to the other table, and set it down upright.',
    '07_box_table_to_shelf': 'Lift the box from the table with both hands and place it upright on the shelf.',
    '08_pick_drill_from_holder': 'Grasp the black handle of the yellow drill and lift it clear of its holder. The lower yellow battery is a visual landmark just below the grip.',
    '09_obstacle_aware_pick_drill': 'Walk around the blocking shelf, then grasp and lift the drill on the table.',
}
LIFT_TASKS = {'01_box_lift_floor', '03_box_lift', '08_pick_drill_from_holder',
              '09_obstacle_aware_pick_drill'}
# The table lift is a terminal upward motion. The holder also needs visual
# evidence of clearance from its support before automatic completion.
AUTO_HOLD_TASKS = {'03_box_lift'}

# Tool geometry in the wrist frame. The stroke, grip and target are supplied
# by the caller. Both fixtures use the same Cartesian controller below.
HAND_POINTS = {'fingers': (.19, .018, 0.), 'grasp_center': (.102, .055, -.077),
               'palm': (.12, .02, 0.), 'wrist': (0., 0., 0.)}
COLORS = {'red': (((0, 120, 45), (12, 255, 255)), ((167, 120, 45), (179, 255, 255))),
          'yellow': (((19, 130, 65), (44, 255, 255)),),
          'brown': (((6, 46, 40), (32, 230, 236)),),
          'blue': (((96, 65, 34), (132, 255, 255)),)}


@dataclass(frozen=True)
class BodyState:
    base: np.ndarray
    heading: float
    wrists: dict


class PostureDecision(TaskDecision):
    def planner_command(self):
        mode, speed, movement, facing, height = super().planner_command()
        if mode == 0 and .4 <= height < .72:
            # Match SONIC's static posture modes used by its ROS input handler.
            return (4 if height >= .5 else 5), -1., movement, facing, height
        return mode, speed, movement, facing, height


class EgoSensors(PickSensors):
    def __init__(self, robot, sensor_odometry=False):
        super().__init__(robot)
        self.odometry = SensorOdometry(robot, self.intrinsics) if sensor_odometry else None
        self.wrist_force = {}
        self.empty_wrist_load = {}
        for side in robot.hands:
            name = f'gripper0_{side}_force_ee'
            self.wrist_force[side] = (sensor_slice(robot.model, name), robot.model.sensor_objid[robot.model.sensor(name).id])

    def proprioception(self):
        s, d = self.robot, self.robot.data
        state = self.odometry.body() if self.odometry is not None else None
        return {'body_joint_positions_rad': d.qpos[s.qa].tolist(),
                'body_joint_velocities_rad_s': d.qvel[s.va].tolist(),
                'finger_joint_positions_rad': {name: d.qpos[s.model.jnt_qposadr[s.model.actuator_trnid[h['act'], 0]]].tolist()
                                               for name, h in s.hands.items()},
                'base_orientation_wxyz': (d.qpos[3:7] if state is None else state.quaternion).tolist(),
                'base_angular_velocity_rad_s': (d.qvel[3:6] if state is None else state.angular_velocity).tolist()}

    def body(self):
        if self.odometry is not None:
            return self.odometry.body()
        s, d = self.robot, self.robot.data
        heading = rotation(d.qpos[3:7])[:, 0]
        return BodyState(d.qpos[:3].copy(), math.atan2(heading[1], heading[0]),
                         {name: d.site_xpos[h['site']].copy() for name, h in s.hands.items()})

    def capture(self, carrying=False):
        if self.odometry is None:
            return super().capture()
        return self.odometry.capture(*self.capture_rgbd(), carrying=carrying)

    def grip_signals(self):
        """Measure closure error and wrist load with respect to the unloaded hand."""
        robot = self.robot
        if self.odometry is not None:
            self.odometry.update_kinematics()
        kinematics = self.odometry.kinematics if self.odometry is not None else robot.data
        readings = {}
        for side, hand in robot.hands.items():
            actuators = hand['act']
            positions = robot.data.qpos[robot.model.jnt_qposadr[robot.model.actuator_trnid[actuators, 0]]]
            target = robot.data.ctrl[actuators]
            residual = np.maximum(0., (target-positions)*np.sign(target))[[2, 4, 6]]
            channel, site = self.wrist_force[side]
            force = robot.data.sensordata[channel]
            vertical = float(kinematics.site_xmat[site].reshape(3,3)[2] @ force)
            load = vertical-self.empty_wrist_load.get(side, vertical)
            readings[side] = {'closing_error_rad': residual.tolist(), 'wrist_force_n': force.tolist(),
                              'vertical_wrist_force_n': vertical, 'added_wrist_load_n': load,
                              'obstruction_detected': bool(residual.max() > .16),
                              'support_detected': bool(residual.max() > .16 or load > 1.25)}
        return readings

    def tare_hands(self, sides):
        signals = self.grip_signals()
        for side in sides:
            self.empty_wrist_load[side] = signals[side]['vertical_wrist_force_n']


def locate(frame, pixel_xy, color, radius=55):
    """Backproject a visible pixel or a nearby, caller-selected color region."""
    pixel = np.asarray(pixel_xy, dtype=float)*[WIDTH-1, HEIGHT-1]/1000
    u, v = np.rint(pixel).astype(int)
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


def locate_pixels(frame, pixel_xy, color):
    return locate(frame, (np.asarray(pixel_xy)*1000/[WIDTH-1, HEIGHT-1]).tolist(), color)


def refresh_target(frame, prior, color):
    if color not in COLORS:
        return None
    try:
        point = locate(frame, np.clip(project(frame, prior), 0, 1000), color)
    except ValueError:
        return None
    return point if point is not None and np.linalg.norm(point-prior) <= .09 else None


class Router(G1APIPlanner):
    def select(self, task, rgb, state, moves, history):
        def vector(size):
            return {'type': 'array', 'items': {'type': 'number'}, 'minItems': size, 'maxItems': size}

        def call_schema(name, fields):
            properties = {'expert': {'type': 'string', 'enum': [name]}, **fields}
            return {'type': 'object', 'properties': properties, 'required': list(properties),
                    'additionalProperties': False}

        fields = {'pixel_xy': vector(2), 'color': {'type': 'string', 'enum': ['none', 'red', 'yellow']},
                  'hand': {'type': 'string', 'enum': ['left', 'right']}}
        move = call_schema('move', {**fields, 'stand_off_m': {'type': 'number'}})
        action = call_schema('action', {**fields, 'hand_point': {'type': 'string', 'enum': list(HAND_POINTS)},
                                        'closure': {'type': 'number'}, 'stroke_m': vector(3)})
        available = ([move] if moves < 2 else [])+[action, call_schema('stop', {})]
        common = ('Choose which local expert to call. Use the robot head image and body state. '
                  'Return RAW image pixels [x,y], x 0..639 and y 0..479, origin top left. '
                  'Pick the red face for a button. For a yellow-black drill, '
                  'point at the lower yellow section next to the handle, just above the table. '
                  'Choose the more accessible hand, prefer the right hand for a nearly centered target. ')
        detail = ('Choose move when the target is farther than arm reach. Move preserves facing and approaches. '
                  'Use stand_off_m=0.36 for a small contact stroke against a panel, and 0.43 for grasping '
                  'an object on a table. Choose action when in reach. It reaches with the named hand '
                  'point, sets closure (0 open, 1 closed), then executes the stroke in meters '
                  '[forward,left,up] relative to the robot. For a button use fingers, closure 0, '
                  'and stroke [0.05,0,0]. For lifting a handled object use grasp_center, closure 1, '
                  'and stroke [0,0,0.24]. A grasp failure stops the stroke. Change the grasp point, '
                  'hand, or approach before retrying. If the previous point could not be localized, '
                   'select a visible point on the target in the current frame. Stop if the target is occluded. ')
        context = ('This is the initial observation, before approaching.' if moves == 0 else
                   'The movement expert already approached the target. Choose action if now in reach.')
        request = {'task': task, 'proprioception': state, 'recent_tools': history[-3:]}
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

    def select_suite(self, task, rgb, state, history):
        def vector(size, nullable=False):
            return {'type': ['array', 'null'] if nullable else 'array', 'items': {'type': 'number'},
                    'minItems': size, 'maxItems': size}

        def obj(properties):
            return {'type': 'object', 'properties': properties, 'required': list(properties),
                    'additionalProperties': False}

        def choice(*values):
            return {'type': 'string', 'enum': list(values)}

        number = {'type': 'number'}
        pixel = {'pixel_xy': vector(2, True), 'color': choice('none', *COLORS)}
        move = obj({'expert': choice('move'), 'navigation': choice('approach','waypoint','relative'), **pixel,
                    'hand': choice('left','right','both'), 'stand_off_m': number,
                    'relative_xy_m': vector(2), 'face_deg': number})
        hand = obj({'side': choice('left','right'), **pixel, 'hand_point': choice(*HAND_POINTS),
                    'offset_m': vector(3), 'rpy_deg': vector(3), 'closure': number})
        action = obj({'expert': choice('action'), 'hands': {'type': 'array', 'items': hand, 'minItems': 1, 'maxItems': 2},
                      'stroke_m': vector(3), 'drive_m': number, 'height_m': number, 'end_height_m': number,
                      'grip_timing': choice('before_stroke','after_stroke')})
        stop = obj({'expert': choice('stop')})
        payload = {'task': task, 'proprioception': state, 'recent_tools': history[-4:]}
        self.last_record = {'input': payload, 'image': CAMERA, 'recent_calls': history[-4:]}
        instructions = (
            'Choose a local expert from the latest robot-head image and its own joint state. '
            'Use [x,y] RAW image pixels, x 0..639 and y 0..479, origin top left, image center [320,240]. '
            'Color snapping is optional. Use brown for a cardboard box center if useful, yellow for a '
            'yellow drill part, and none for floor, individual edges, gray handles or a table. '
            'Never invent a pixel for an occluded object. '
            'move approach: pixel is the object or contact surface, stop stand_off_m meters short, right/left '
            'selects the stance; both centers it. Usually .40-.45 m, .48 for floor pickup. '
            'move waypoint: choose visible clear FLOOR. move relative: pixel null and relative_xy_m '
            '[forward,left] in meters. On a large sideways detour with empty hands, face the open route '
            'and walk, then look again. face_deg rotates the robot from its current heading, left positive. '
            'Use a new movement call if a placement surface is out of reach. A previously closed hand '
            'keeps its grasp during movement. Avoid walking through shelves or tables. '
            'action is the same controller for one or both hands. For each hand, pick a visible contact '
            'pixel, hand point, closure 0..1 and optional offset_m [forward,left,up] added to the '
            'wrist target. rpy_deg [roll,pitch,yaw] is relative to the facing direction. '
            'fingers projects about .19 m forward, palm .12, grasp_center .10; wrist uses no offset. '
            'For a drill on a table use grasp_center, the lower yellow battery just below the handle, '
            'closure 1, and stroke_m [0,0,.24]. Use the visible handle position for a drill in a holder '
            'and adjust wrist offset for its orientation. For boxes select two different side edges, '
            'one per hand; target above the bottom of the box, close on its sides and lift together. '
            'Use a low pelvis height around .53 m for a floor reach and rise to .75 while lifting. '
            'For an object on a table, use the upright posture (both heights -1). '
            'For wheeled shelf pushing use both palms or fingers against two separated reachable solid '
            'points on the rear frame at chest height, optionally snap to blue metal. Move into reach first. '
            'Use open hands, a short forward stroke then drive_m '
            'forward while keeping the contact pose. Set the drive distance for the visible destination '
            'up to 3 m. Use drive_m=0 for all other actions. '
            'For placing, choose the visible destination, keep the current grip while moving/lowering, '
            'then set closure=0 with grip_timing=after_stroke. A null hand pixel refers to that hand\'s '
            'current wrist, for a small relative adjustment only. Default height_m/end_height_m=-1. '
            'Tool feedback separates motion execution from target progress. After grasp_unconfirmed, '
            'change grasp pixel, wrist orientation, or stance before trying again. '
            'After grasp_lost, reacquire the object before transport or release. If a contact goal is outside reach, move '
            'into reach first or choose a more precise pixel. If movement stalled, choose a different '
            'waypoint instead of repeating it. If the requested object is already lifted and held, '
            'preserve that grip. For lift-only tasks, stop when the lift is complete. For transport, '
            'continue to the destination while preserving contact.'
        )
        response = self.client.responses.create(
            model=self.model, store=False, max_output_tokens=1400, reasoning={'effort':'low'},
            instructions=instructions,
            input=[{'role':'user','content':[{'type':'input_text','text':json.dumps(payload)},
                   {'type':'input_image','image_url':'data:image/png;base64,'+base64.b64encode(png_bytes(rgb)).decode()}]}],
            text={'format': {'type':'json_schema','name':'choose_expert','strict':True,
                             'schema':obj({'call': {'anyOf':[move,action,stop]}})}})
        if response.status != 'completed' or not response.output_text:
            raise ValueError('GPT returned no expert goal')
        result = json.loads(response.output_text)['call']
        self.last_record.update(output=result,model=response.model)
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


def validate_suite(goal, max_drive_m=1.6):
    def vector(values, size, limit, low=None):
        return (isinstance(values, list) and len(values) == size and
                all(type(v) in (int, float) and math.isfinite(v) and
                    (low if low is not None else -limit) <= v <= limit for v in values))

    def image(goal, nullable):
        pixel = goal['pixel_xy']
        return (goal['color'] in ('none', *COLORS) and ((nullable and pixel is None) or
                (vector(pixel, 2, WIDTH-1, 0.) and pixel[1] < HEIGHT)))

    if goal['expert'] == 'move':
        mode = goal['navigation']
        if (mode not in ('approach','waypoint','relative') or not image(goal, mode == 'relative')
                or goal['hand'] not in ('left','right','both') or not .24 <= goal['stand_off_m'] <= .80
                or not vector(goal['relative_xy_m'], 2, 1.25) or not -135 <= goal['face_deg'] <= 135):
            raise ValueError('Movement target outside supported range')
    elif goal['expert'] == 'action':
        hands = goal['hands']
        if (not 1 <= len(hands) <= 2 or len({h['side'] for h in hands}) != len(hands)
                or not all(h['side'] in ('left', 'right') and image(h, True) and h['hand_point'] in HAND_POINTS
                           and vector(h['offset_m'], 3, .25) and vector(h['rpy_deg'], 3, 180.)
                           and 0 <= h['closure'] <= 1 for h in hands)
                or not vector(goal['stroke_m'], 3, .44) or not 0 <= goal['drive_m'] <= max_drive_m
                or not all(v == -1 or .4 <= v <= .85 for v in (goal['height_m'], goal['end_height_m']))
                or goal['grip_timing'] not in ('before_stroke','after_stroke')):
            raise ValueError('Action target outside supported range')


def axes(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c,-s,0.], [s,c,0.], [0.,0.,1.]])


def hand_command(command, hands):
    values = {}
    for side, (position, quaternion, closure) in hands.items():
        values[side+'_grasp_position'] = position.tolist()
        values[side+'_wrist_quaternion'] = quaternion.tolist()
        values[side+'_hand_closure'] = float(closure)
    return replace(command, **values)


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

    def goal(self, request, target, episode):
        body = episode.sensors.body()
        basis = axes(body.heading)
        heading = math.atan2(math.sin(body.heading+math.radians(request['face_deg'])),
                             math.cos(body.heading+math.radians(request['face_deg'])))
        mode = request['navigation']
        if mode == 'relative':
            point = body.base + basis @ [*request['relative_xy_m'], 0.]
        elif mode == 'waypoint':
            point = target
        else:
            side = {'left': -1, 'right': 1, 'both': 0}[request['hand']]
            point = target + axes(heading) @ [-request['stand_off_m'], side*.095, 0.]
        return self.travel(point, heading, episode)

    def travel(self, goal, heading, episode, pushing=False, tolerance=.065):
        start = episode.sensors.body()
        push_direction = axes(heading)[:2, 0] if pushing and episode.feedback_enabled else None
        moved = False
        recent_distances = []
        stalled = False
        for _ in range(14):
            body = episode.sensors.body()
            delta = goal[:2]-body.base[:2]
            dist = float(np.linalg.norm(delta) if push_direction is None else delta @ push_direction)
            if dist < tolerance:
                break
            if episode.feedback_enabled:
                recent_distances.append(dist)
                if len(recent_distances) >= 5 and min(recent_distances[-4:]) > recent_distances[-5]-.025:
                    stalled = True
                    break
            loaded = bool(episode.held)
            if push_direction is not None:
                speed = min(.42, max(.28, dist*.95))
            else:
                speed = min(.24 if loaded else .5, max(.18 if loaded else .24, dist*.95))
            yaw = math.atan2(delta[1], delta[0]) if push_direction is None else heading
            duration = min(1.2, max(.32, .75*dist/speed))
            gait = 'slow_walk' if loaded and push_direction is None else 'walk'
            episode.run(replace(TaskDecision.idle(), mode=gait, speed=speed, movement_yaw=yaw,
                                facing_yaw=heading, seconds=duration),
                        'move', 'push' if pushing else 'carry' if loaded else 'navigate',
                        follow=loaded)
            moved = True
        error = float(np.linalg.norm(goal[:2]-episode.sensors.body().base[:2]))
        heading_error = abs(math.remainder(heading-episode.sensors.body().heading, 2*math.pi))
        if moved or heading_error > .16:
            episode.run(replace(TaskDecision.idle(), facing_yaw=heading, seconds=.8 if moved else 1.5),
                        'move', 'settle', follow=bool(episode.held))
        settled = episode.sensors.body()
        delta = goal[:2]-settled.base[:2]
        self.feedback = {
            'remaining_distance_m': float(np.linalg.norm(delta)),
            'remaining_heading_deg': math.degrees(math.remainder(heading-settled.heading, 2*math.pi)),
            'base_motion_m': float(np.linalg.norm(settled.base[:2]-start.base[:2])),
        }
        if episode.feedback_enabled:
            error = self.feedback['remaining_distance_m']
            if push_direction is not None:
                self.feedback['forward_base_progress_m'] = float((settled.base[:2]-start.base[:2]) @ push_direction)
                self.feedback['forward_base_remaining_m'] = max(0., float(delta @ push_direction))
                error = self.feedback['forward_base_remaining_m']
            if abs(self.feedback['remaining_heading_deg']) > 14:
                return 'movement_heading_limit'
        if stalled and error >= tolerance:
            return 'movement_stalled'
        return 'movement_limit' if error >= .10 else 'executed' if moved else 'already_in_range'


def depth_points(frame, pixels):
    return rgbd_points(frame, pixels) @ frame.camera_pose[:3, :3].T + frame.camera_pose[:3, 3]


def grasp_scene_motion(scene, closed, probed, targets, wrist_motion):
    """Track scene points across closure and probe, using RGB-D and camera odometry."""
    def gray(frame):
        return cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)

    initial = gray(scene)
    mask = np.zeros_like(initial)
    for target in targets:
        center = np.rint(np.asarray(project(scene, target))*[WIDTH-1, HEIGHT-1]/1000).astype(int)
        cv2.circle(mask, tuple(center), 95, 255, -1)
    points = cv2.goodFeaturesToTrack(initial, maxCorners=120, qualityLevel=.004, minDistance=5, mask=mask)
    if points is None:
        return {'tracked_points': 0, 'following_points': 0}
    points = points.reshape(-1, 2)
    first_xyz = depth_points(scene, points)
    near = np.min([np.linalg.norm(first_xyz-target, axis=1) for target in targets], axis=0) <= .14
    points, first_xyz = points[near], first_xyz[near]
    if len(points) < 3:
        return {'tracked_points': 0, 'following_points': 0}

    def track(before, after, positions):
        estimate, good, _ = cv2.calcOpticalFlowPyrLK(before, after, positions, None)
        back, valid, _ = cv2.calcOpticalFlowPyrLK(after, before, estimate, None)
        estimate = estimate.reshape(-1, 2)
        inside = np.all((estimate >= 1) & (estimate <= [WIDTH-2, HEIGHT-2]), axis=1)
        return estimate, (inside & good.ravel().astype(bool) & valid.ravel().astype(bool)
                          & (np.linalg.norm(back.reshape(-1, 2)-positions, axis=1) <= 1.2))

    middle = gray(closed)
    pre_pixels, pre_ok = track(initial, middle, points)
    post_pixels, post_ok = track(middle, gray(probed), pre_pixels)
    valid = pre_ok & post_ok
    pre_xyz = depth_points(closed, pre_pixels[valid])
    post_xyz = depth_points(probed, post_pixels[valid])
    same_surface = np.linalg.norm(pre_xyz-first_xyz[valid], axis=1) <= .08
    displacement = (post_xyz-pre_xyz)[same_surface]
    wrist_distance = np.linalg.norm(wrist_motion)
    direction = wrist_motion/max(wrist_distance, 1e-6)
    along = displacement @ direction
    across = np.linalg.norm(displacement-along[:, None]*direction, axis=1)
    follows = (along >= max(.012, wrist_distance*.50)) & (along <= wrist_distance+.025) & (across <= .022)
    evidence = {'tracked_points': len(displacement), 'following_points': int(follows.sum())}
    if follows.any():
        evidence['object_motion_m'] = np.median(displacement[follows], axis=0).tolist()
    return evidence


def grasp_landmark(frame, color, estimate, radius, area_range):
    try:
        pixel = np.asarray(project(frame, estimate))*[WIDTH-1, HEIGHT-1]/1000
    except ValueError:
        return None
    hsv = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2HSV)
    mask = np.zeros(frame.depth.shape, np.uint8)
    for lower, upper in COLORS[color]:
        mask |= cv2.inRange(hsv, lower, upper)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for i in range(1, count):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if not area_range[0] <= area <= area_range[1] or np.linalg.norm(centers[i]-pixel) > 130:
            continue
        y, x = np.nonzero(labels == i)
        depth = frame.depth[y, x]
        valid = np.isfinite(depth) & (depth > .10) & (depth < 3.)
        if valid.sum() < 60:
            continue
        point = np.median(depth_points(frame, np.column_stack((x[valid], y[valid]))), axis=0)
        distance = np.linalg.norm(point-estimate)
        if distance < radius:
            candidates.append((distance, point, area))
    return min(candidates, key=lambda match: match[0]) if candidates else None


def grasp_landmark_motion(scene, closed, probed, targets, color, wrist_motion):
    """Match a colored region when the grasp occludes too many image features."""
    origin = np.mean(targets, axis=0)
    initial = grasp_landmark(scene, color, origin, .14, (60, float('inf')))
    if initial is None:
        return None
    _, point, area = initial
    pre = grasp_landmark(closed, color, point, .10, (.20*area, 3*area))
    if pre is None:
        return None
    _, point, area = pre
    post = grasp_landmark(probed, color, point+wrist_motion, .095, (.35*area, 3*area))
    if post is None:
        return None
    motion = post[1]-point
    along = motion @ (wrist_motion/np.linalg.norm(wrist_motion))
    return motion.tolist() if along >= max(.012, .30*np.linalg.norm(wrist_motion)) else None


class ActionExpert:
    def __init__(self):
        self.feedback = {}

    def check_grasp(self, episode, sides, targets, stroke, scene, probe, color):
        fingers = episode.sensors.grip_signals()
        check = {'finger_encoders_after_closure': {side: fingers[side] for side in sides}}
        self.feedback['grasp_check'] = check
        if not targets:
            return 'grasp_unconfirmed'
        closed = episode.sensors.capture()
        before = episode.sensors.body().wrists
        distance = np.linalg.norm(stroke)
        step = stroke * min(1., .04/max(distance, 1e-6)) if distance > 0 else np.array([0., 0., .04])
        goals = {}
        for side in sides:
            commanded = getattr(episode.last_command, side+'_grasp_position')
            preload = np.asarray(commanded)-before[side]
            preload *= min(1., .02/max(np.linalg.norm(preload), 1e-6))
            goals[side] = before[side]+preload+step
        probe(goals)
        probed = episode.sensors.capture()
        fingers = episode.sensors.grip_signals()
        after = episode.sensors.body().wrists
        motion = np.mean([after[side]-before[side] for side in sides], axis=0)
        check.update(finger_encoders_after_probe={side: fingers[side] for side in sides},
                     probe_setpoint_m=step.tolist(), wrist_motion_m=motion.tolist())
        if np.linalg.norm(motion) < .014:
            return 'grasp_unconfirmed'
        evidence = grasp_scene_motion(scene, closed, probed, targets, motion)
        check.update(evidence)
        if not any(fingers[side]['support_detected'] for side in sides):
            return 'grasp_unconfirmed'
        if evidence['following_points'] >= max(3, math.ceil(.20*evidence['tracked_points'])):
            check['visual_evidence'] = 'tracked_points'
            return 'grasp_verified'
        if color in COLORS:
            landmark_motion = grasp_landmark_motion(scene, closed, probed, targets, color, motion)
            if landmark_motion is not None:
                check.update(visual_evidence='colored_region', object_motion_m=landmark_motion)
                return 'grasp_verified'
        return 'grasp_unconfirmed'

    def execute(self, request, target, heading, episode, before_contact=None, grasp_frame=None):
        self.feedback = {}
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
        def reach(name, goal, grip, hold):
            wrist = episode.sensors.body().wrists[hand]
            duration = float(np.clip(np.linalg.norm(goal-wrist)/.22+hold, .45, 3.8))
            command = replace(TaskDecision.idle(), facing_yaw=heading, seconds=duration,
                              **{hand+'_grasp_position': goal.tolist(), hand+'_wrist_quaternion': quat,
                                 hand+'_hand_closure': grip})
            episode.run(command, 'action', name)

        reach('clearance', clearance, 0., .65)
        reach('pre_contact', contact+basis @ [-.12,0.,.14], 0., .45)
        if before_contact is not None:
            refreshed = before_contact(target)
            if refreshed is None:
                return 'target_not_visible'
            contact = refreshed - basis @ shape
        if grasp_frame is not None:
            updated = refresh_target(episode.sensors.capture(), target, request['color'])
            if updated is not None:
                target = updated
                contact = target - basis @ shape
            if closure >= .5:
                episode.sensors.tare_hands([hand])
        reach('contact', contact, 0., .42)
        reach('set_grip', contact, closure, .65)
        if grasp_frame is not None and closure >= .5:
            status = self.check_grasp(episode, [hand], [target], stroke, grasp_frame,
                                     lambda goals: reach('grasp_probe', goals[hand], closure, .55),
                                     request['color'])
            if status != 'grasp_verified':
                if status == 'grasp_unconfirmed':
                    reach('grasp_return', contact, closure, .50)
                reach('grasp_open', contact, 0., .65)
                return status
        reach('stroke', contact+stroke, closure, .9)
        if (grasp_frame is not None and closure == 0 and request['hand_point'] == 'fingers'
                and 0 < request['stroke_m'][0] <= .06 and request['color'] != 'none'):
            latest = refresh_target(episode.sensors.capture(), target+stroke, request['color'])
            if latest is not None:
                progress = float((latest-target) @ basis[:, 0])
                self.feedback['visual_press_displacement_m'] = progress
                if progress < .012:
                    reach('press_followup', contact+stroke+basis[:, 0]*.025, closure, .65)
        if grasp_frame is not None and closure >= .5:
            if not episode.sensors.grip_signals()[hand]['support_detected']:
                frame = episode.sensors.capture()
                expected = target+stroke
                observed = refresh_target(frame, expected, request['color'])
                if (observed is None or float((observed-target) @ stroke) < .60*float(stroke @ stroke)
                        or np.linalg.norm(observed-episode.sensors.body().wrists[hand]) > .25):
                    return 'grasp_lost'
                reach('grasp_confirm_hold', contact+stroke, closure, .32)
                settled = refresh_target(episode.sensors.capture(), observed, request['color'])
                stable = settled is not None and np.linalg.norm(settled-observed) <= .025
                self.feedback['visual_hold_check'] = {'target_visible_and_stable': bool(stable)}
                if not stable:
                    return 'grasp_unconfirmed'
            return 'grasp_verified'
        return 'executed'

    def multi_hand(self, request, targets, episode, lift_checkpoint=None, grasp_frame=None):
        self.feedback = {}
        body = episode.sensors.body()
        heading = body.heading
        basis = axes(heading)
        contact_goals = {}
        initial_grip = {side: grip for side, (_, _, grip) in episode.held.items()}
        stroke = basis @ request['stroke_m']
        before = request['grip_timing'] == 'before_stroke'
        for hand, visual in zip(request['hands'], targets):
            side = hand['side']
            orient = Rotation.from_matrix(basis)*Rotation.from_euler('xyz', hand['rpy_deg'], degrees=True)
            pose = orient.as_quat(scalar_first=True)
            shift = basis @ hand['offset_m']
            if visual is None:
                position = body.wrists[side] + shift
            else:
                point = np.asarray(HAND_POINTS[hand['hand_point']]).copy()
                if side == 'left':
                    point[1] *= -1
                position = visual-orient.apply(point)+shift
            contact_goals[side] = position, pose, hand['closure']

        for position, _, _ in contact_goals.values():
            local_contact = basis.T @ (position-body.base)
            if (not -.10 <= local_contact[0] <= .58 or abs(local_contact[1]) > .50
                    or np.linalg.norm(local_contact[:2]) > .65 or not .04 <= position[2] <= 1.45):
                return 'out_of_reach'
        if request['drive_m'] > 0 and len(contact_goals) == 2:
            separation = basis.T @ (contact_goals['left'][0]-contact_goals['right'][0])
            if abs(separation[0]) > .19 or abs(separation[2]) > .18:
                return 'unbalanced_contacts'

        def run_stage(stage, points, grips, height, hold, checkpoint=None):
            wrists = episode.sensors.body().wrists
            distance = max(float(np.linalg.norm(p-wrists[side])) for side, p in points.items())
            duration = float(np.clip(distance/.22 + hold, .65, 3.8))
            goals = episode.world_hold()
            goals.update({side: (position, contact_goals[side][1], grips[side]) for side, position in points.items()})
            command = replace(PostureDecision.idle(), facing_yaw=heading, seconds=duration, height=height)
            check = None if checkpoint is None else lambda: checkpoint(wrists)
            episode.run(hand_command(command, goals), 'action', stage, checkpoint=check)

        sides = list(contact_goals)
        start = {side: initial_grip.get(side, 0.) for side in sides}
        final = {side: contact_goals[side][2] for side in sides}
        new_grips = [side for side in sides if final[side] >= .5 and side not in initial_grip]
        if grasp_frame is not None and not before and any(side not in initial_grip for side in sides):
            return 'no_verified_grasp'
        contact = {side: contact_goals[side][0] for side in sides}
        end = {side: contact[side]+stroke for side in sides}
        clearance = {side: body.wrists[side].copy() for side in sides}
        for side in sides:
            clearance[side][2] = max(clearance[side][2], contact[side][2]+.14)
        pre = {side: contact[side]+basis @ [-.10, 0., .14] for side in sides}
        has_visual_target = any(visual is not None for visual in targets)
        if has_visual_target:
            run_stage('clearance', clearance, start, request['height_m'], .65)
            run_stage('pre_contact', pre, start, request['height_m'], .45)
            if grasp_frame is not None and new_grips:
                episode.sensors.tare_hands(new_grips)
            run_stage('contact', contact, start, request['height_m'], .42)
        if before:
            run_stage('set_grip', contact, final, request['height_m'], .70)
        if grasp_frame is not None and new_grips:
            grip_targets = [target for side, target in zip(sides, targets) if side in new_grips and target is not None]
            colors = {hand['color'] for hand in request['hands'] if hand['side'] in new_grips}
            status = self.check_grasp(
                episode, new_grips, grip_targets, stroke, grasp_frame,
                lambda goals: run_stage('grasp_probe', goals, final, request['height_m'], .55),
                next(iter(colors)) if len(colors) == 1 else None,
            )
            if status != 'grasp_verified':
                recover = {side: contact[side] for side in new_grips}
                if 'wrist_motion_m' in self.feedback['grasp_check']:
                    run_stage('grasp_return', recover, final, request['height_m'], .50)
                run_stage('grasp_open', recover, start, request['height_m'], .70)
                return status
        run_stage('stroke', end, final if before else start, request['end_height_m'], .85,
                  checkpoint=lift_checkpoint)
        if not before:
            run_stage('release', end, final, request['end_height_m'], .65)
            retreat = {side: end[side]+basis @ [-.15, 0., .05] for side in sides}
            run_stage('retreat', retreat, final, request['end_height_m'], .55)

        status = 'grasp_verified' if grasp_frame is not None and new_grips else 'executed'
        fingers = episode.sensors.grip_signals() if episode.feedback_enabled else None
        if grasp_frame is not None:
            loaded = [side for side in sides if final[side] >= .5]
            if loaded and not any(fingers[side]['support_detected'] for side in loaded):
                for side in loaded:
                    episode.held.pop(side, None)
                return 'grasp_lost'
        if request['drive_m'] > 0:
            episode.save_hold({side: (end[side], contact_goals[side][1], final[side]) for side in sides})
            point = episode.sensors.body().base + basis @ [request['drive_m'], 0., 0.]
            movement = MovementExpert()
            drive_status = movement.travel(point, heading, episode, pushing=True)
            if episode.feedback_enabled:
                self.feedback['push_base_motion'] = movement.feedback
                if drive_status not in ('executed', 'already_in_range'):
                    status = drive_status
            fingers = episode.sensors.grip_signals() if episode.feedback_enabled else None
        for side in sides:
            closed = final[side] >= .5 if grasp_frame is not None else final[side] > .2
            if closed and (fingers is None or fingers[side]['support_detected']):
                measured = episode.sensors.body().wrists[side]
                episode.save_hold({side: (measured, contact_goals[side][1], final[side])})
            else:
                episode.held.pop(side, None)
        return status


class Episode:
    def __init__(self, robot, folder, video, frame_stride=5, max_seconds=50., on_tick=None, sensor_odometry=False):
        self.robot = robot
        self.sensors = EgoSensors(robot, sensor_odometry)
        if sensor_odometry:
            state = self.sensors.body()
            robot.planner.frames[:, :7] = np.r_[state.base, state.quaternion]
        self.frame_stride = frame_stride
        self.max_ticks = round(max_seconds*50)
        self.video = cv2.VideoWriter(str(folder/'episode.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                                     50/frame_stride, (2*WIDTH, HEIGHT)) if video else None
        if self.video is not None and not self.video.isOpened():
            raise ValueError('Cannot open recording')
        self.traces, self.scores = [], []
        self.on_tick = on_tick
        self.held = {}
        self.feedback_enabled = False
        self.last_command = None

    def save_hold(self, hands):
        body = self.sensors.body()
        yaw = Rotation.from_euler('z', body.heading)
        for side, (position, orientation, closure) in hands.items():
            relative = yaw.inv().apply(position-body.base)
            quaternion = (yaw.inv()*Rotation.from_quat(orientation, scalar_first=True)).as_quat(scalar_first=True)
            self.held[side] = relative, quaternion, closure

    def world_hold(self):
        body = self.sensors.body()
        yaw = Rotation.from_euler('z', body.heading)
        return {side: (body.base+yaw.apply(position),
                       (yaw*Rotation.from_quat(orientation, scalar_first=True)).as_quat(scalar_first=True), closure)
                for side, (position, orientation, closure) in self.held.items()}

    def run(self, command, expert, stage, follow=False, checkpoint=None):
        from humanoidmimicgen.dataset_playback import get_task_success

        trace = {'expert': expert, 'stage': stage, 'start_s': self.robot.tick/50,
                 'start_base_m': self.sensors.body().base.tolist(),
                 'speed_m_s': command.speed, 'left_wrist_target': command.left_grasp_position,
                 'right_wrist_target': command.right_grasp_position}
        self.traces.append(trace)
        for tick in range(round(command.seconds*50)):
            if self.robot.tick >= self.max_ticks:
                raise TimeoutError('Simulation step budget reached')
            execution = hand_command(command, self.world_hold()) if follow else command
            state = self.sensors.body() if self.sensors.odometry is not None else None
            self.robot.advance(execution, measured_body=state)
            self.last_command = execution
            self.scores.append(get_task_success(self.robot.env))
            if self.on_tick is not None:
                self.on_tick()
            frame = None
            if self.sensors.odometry is not None and self.robot.tick % 10 == 0:
                frame = self.sensors.capture(carrying=follow)
            if self.video is not None and self.robot.tick % self.frame_stride == 0:
                head_rgb = frame.rgb if frame is not None else self.sensors.capture_rgbd()[0]
                image = np.hstack((self.robot.capture(), head_rgb))
                cv2.putText(image, f'{expert} / {stage}', (18, 28), cv2.FONT_HERSHEY_SIMPLEX,
                            .68, (255,255,255), 2)
                self.video.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            if checkpoint is not None and (tick + 1) % 4 == 0 and checkpoint():
                trace['stopped_at_checkpoint'] = True
                break
        body = self.sensors.body()
        trace.update(end_s=self.robot.tick/50, end_base_m=body.base.tolist(),
                     end_wrist_m={k:v.tolist() for k,v in body.wrists.items()})

    def close(self):
        if self.video is not None:
            self.video.release()
        self.robot.close()

    def hold_at_setpoint(self):
        hands = {side: (hand['goal'], hand['orientation'], hand['closure'])
                 for side, hand in self.robot.hands.items() if hand['goal'] is not None}
        self.run(replace(hand_command(self.last_command, hands), seconds=.60), 'harness', 'confirm_hold')


def lift_reference(frame, request, targets):
    hands = request['hands']
    colors = {hand['color'] for hand in hands}
    if (len(colors) != 1 or not colors <= COLORS.keys() or request['stroke_m'][2] < .08
            or request['grip_timing'] != 'before_stroke'
            or any(hand['closure'] < .5 for hand in hands) or any(target is None for target in targets)):
        return None
    color = next(iter(colors))
    pixel = np.mean([hand['pixel_xy'] for hand in hands], axis=0)*1000/[WIDTH-1, HEIGHT-1]
    center = locate(frame, pixel, color, radius=110)
    if center is None:
        return None
    return color, center, request['stroke_m'][2], tuple(hand['side'] for hand in hands)


def inspect_lift(episode, frame, reference):
    color, start, rise, sides = reference
    old_xy = start[:2]
    expected = start + [0., 0., rise]
    try:
        pixel = np.clip(project(frame, expected), 0, 1000)
    except ValueError:
        pixel = None
    center = None if pixel is None else locate(frame, pixel, color, radius=120)
    fingers = episode.sensors.grip_signals()
    wrists = episode.sensors.body().wrists
    wrist_center = np.mean([wrists[side] for side in sides], axis=0)
    feedback = {'finger_encoders': fingers, 'visual_lift_m': None, 'lift_verified': False}
    if center is not None:
        rise = float(center[2] - start[2])
        feedback.update(visual_lift_m=rise, target_wrist_distance_m=float(np.linalg.norm(center-wrist_center)))
        feedback['lift_verified'] = bool(rise >= .08 and np.linalg.norm(center[:2]-old_xy) <= .24
                                         and feedback['target_wrist_distance_m'] <= .32
                                         and any(fingers[side]['support_detected'] for side in sides))
    return feedback


def tabletop_setpoints(request, frame):
    """Ground a tabletop box grasp from its visible silhouette and depth."""
    if request['expert'] == 'move' and request['navigation'] == 'approach' and request['hand'] == 'both':
        return dict(request, stand_off_m=.43)
    if request['expert'] != 'action':
        return request
    request = dict(request, height_m=-1, end_height_m=-1)
    hands = request['hands']
    if (len(hands) != 2 or request['stroke_m'][2] < .08 or
            any(hand['pixel_xy'] is None or hand['closure'] < .5 for hand in hands)):
        return request
    center = np.mean([hand['pixel_xy'] for hand in hands], axis=0)
    hsv = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, *COLORS['brown'][0])
    count, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    candidates = [i for i in range(1, count) if min(stats[i, 2:4]) >= 24
                  and np.linalg.norm(centers[i]-center) < 100]
    if not candidates:
        return request
    box = min(candidates, key=lambda i: np.linalg.norm(centers[i]-center))
    _, top, width, height, _ = stats[box]
    y = round(top + .75 * (height - 1))
    grounded = []
    for hand in hands:
        side = -1 if hand['side'] == 'left' else 1
        x = round(centers[box, 0] + side * .42 * (width - 1))
        grounded.append(dict(hand, pixel_xy=[x, y], color='brown', hand_point='grasp_center'))
    return dict(request, hands=grounded, stroke_m=[0., 0., .20])


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=tuple(TRIALS)+tuple(SUITE), required=True)
    parser.add_argument('--output', type=Path, required=True)
    replay = parser.add_mutually_exclusive_group()
    replay.add_argument('--local-plan', type=Path, help='Use recorded image-space requests instead of the GPT API')
    replay.add_argument('--prefix-plan', type=Path, help='Replay initial requests, then continue with the GPT API')
    parser.add_argument('--no-video', action='store_true')
    parser.add_argument('--max-decisions', type=int)
    parser.add_argument('--max-seconds', type=float, default=50.)
    parser.add_argument('--api-retries', type=int, choices=(0, 1, 2), default=1)
    parser.add_argument('--legacy-feedback', action='store_true', help='Replay the prior tool dispatch without feedback checks')
    args = parser.parse_args()
    extended = args.task in SUITE
    decision_budget = args.max_decisions if args.max_decisions is not None else (7 if extended else 3)
    if not 1 <= decision_budget <= 12 or not 1 <= args.max_seconds <= 100:
        parser.error('Decision or simulation budget outside supported range')
    code_hash = file_hash(Path(__file__))
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(2)
    select_software_egl()
    from .hmg_suite import HMGTaskSonic

    source = root.parent/f'humanoidmimicgen/external/source_demo/datasets/{args.task}/demo.hdf5'
    robot = HMGTaskSonic(args.task, root.parent/'SONIC', source, sensor_control=True)
    episode = Episode(robot, args.output, not args.no_video,
                      frame_stride=10 if extended else 5, max_seconds=args.max_seconds, sensor_odometry=True)
    episode.feedback_enabled = extended and not args.legacy_feedback
    router = None
    requests = []
    api_progress = {'api_calls_started': 0, 'api_calls_completed': 0, 'network_errors': []}
    redactions = ()
    moves = 0
    error = None
    completion = None
    try:
        plan_path = args.local_plan or args.prefix_plan
        local = json.loads(plan_path.read_text()) if plan_path else []
        if isinstance(local, dict):
            local = [dict(local[name], expert=name) for name in ('move', 'action')]
        if plan_path and (not isinstance(local, list) or not 1 <= len(local) <= decision_budget):
            raise ValueError('Local plan exceeds the episode decision budget')
        if not args.local_plan:
            settings = APISettings.load(root/'.env')
            redactions = (settings.api_key,)
            router = Router(settings)
        heading = episode.sensors.body().heading
        target = None
        for index in range(len(local) if args.local_plan else decision_budget):
            frame = episode.sensors.capture()
            capture_path = args.output/f'input_{index:02}.png'
            capture_path.write_bytes(png_bytes(frame.rgb))
            recorded = index < len(local)
            if recorded:
                request = local[index]
            else:
                state = episode.sensors.proprioception()
                if extended:
                    select = lambda: router.select_suite(SUITE[args.task], frame.rgb, state,
                                                          [dict(r.get('execution_goal', r['goal']), execution=r.get('execution'),
                                                                feedback=r.get('feedback')) for r in requests])
                else:
                    select = lambda: router.select(TRIALS[args.task], frame.rgb, state, moves,
                                                   [dict(r['goal'], execution=r.get('execution'),
                                                         feedback=r.get('feedback')) for r in requests])
                request = request_with_retry(
                    select, api_progress, max_requests=decision_budget+3, retries=args.api_retries, redactions=redactions,
                    on_progress=lambda: write_json(args.output/'api_progress.json', api_progress),
                )
                write_json(args.output/'api_progress.json', api_progress)
            expert = request['expert']
            if expert not in ('move', 'action', 'stop') or (not extended and expert == 'move' and moves >= 2):
                raise ValueError('Unavailable local expert call')
            if expert == 'stop':
                requests.append({'expert': expert, 'goal': request, 'api': None if recorded else router.last_record,
                                 'image_file': capture_path.name})
                break
            if extended:
                record = {'expert': expert, 'goal': request, 'api': None if recorded else router.last_record,
                          'image_file': capture_path.name}
                requests.append(record)
                print(json.dumps(request), flush=True)
                try:
                    max_drive = 3. if episode.feedback_enabled and args.task == '04_push_shelf_forward' else 1.6
                    validate_suite(request, max_drive_m=max_drive)
                except ValueError as exc:
                    record['execution'] = 'invalid_goal'
                    record['message'] = str(exc)
                    write_json(args.output/'expert_progress.json', requests)
                    continue
                if episode.feedback_enabled and args.task == '03_box_lift':
                    effective = tabletop_setpoints(request, frame)
                    if effective != request:
                        record['execution_goal'] = effective
                        request = effective
                if expert == 'move':
                    target = None if request['navigation'] == 'relative' else locate_pixels(frame, request['pixel_xy'], request['color'])
                    if target is None and request['navigation'] != 'relative':
                        record['execution'] = 'target_not_visible'
                    else:
                        record['visual_target_m'] = target.tolist() if target is not None else None
                        movement = MovementExpert()
                        record['execution'] = movement.goal(request, target, episode)
                        if episode.feedback_enabled:
                            record['feedback'] = movement.feedback
                else:
                    targets = [None if h['pixel_xy'] is None else locate_pixels(frame, h['pixel_xy'], h['color'])
                               for h in request['hands']]
                    record['visual_targets_m'] = [None if t is None else t.tolist() for t in targets]
                    if any(h['pixel_xy'] is not None and t is None for h,t in zip(request['hands'], targets)):
                        record['execution'] = 'target_not_visible'
                    else:
                        reference = (lift_reference(frame, request, targets)
                                     if episode.feedback_enabled and args.task in LIFT_TASKS else None)
                        during_lift = None

                        def check_stroke(start_wrists):
                            nonlocal during_lift
                            sides = reference[-1]
                            wrists = episode.sensors.body().wrists
                            wrist_rise = min(float(wrists[side][2] - start_wrists[side][2]) for side in sides)
                            fingers = episode.sensors.grip_signals()
                            if wrist_rise < .065 or not any(fingers[side]['support_detected'] for side in sides):
                                return False
                            observed = inspect_lift(episode, episode.sensors.capture(), reference)
                            if observed['lift_verified'] and observed['visual_lift_m'] >= .105:
                                during_lift = dict(observed, time_s=episode.robot.tick/50, wrist_lift_m=wrist_rise)
                            return during_lift is not None

                        action = ActionExpert()
                        auto_hold = reference is not None and args.task in AUTO_HOLD_TASKS and not request['drive_m']
                        monitor = check_stroke if auto_hold else None
                        record['execution'] = action.multi_hand(
                            request, targets, episode, lift_checkpoint=monitor,
                            grasp_frame=frame if episode.feedback_enabled else None,
                        )
                        if episode.feedback_enabled:
                            record['feedback'] = {
                                **action.feedback, 'grip_sensor_feedback': episode.sensors.grip_signals(),
                                'verified_grasp_hands': list(episode.held),
                            }
                        if reference is not None and record['execution'] in ('executed', 'grasp_verified'):
                            observed = inspect_lift(episode, episode.sensors.capture(), reference)
                            record['feedback'].update(observed)
                            if during_lift is not None:
                                record['feedback']['stroke_checkpoint'] = during_lift
                            if auto_hold and observed['lift_verified'] and episode.robot.tick + 30 <= episode.max_ticks:
                                episode.hold_at_setpoint()
                                confirmed = inspect_lift(episode, episode.sensors.capture(), reference)
                                record['feedback']['hold_check'] = confirmed
                                if confirmed['lift_verified']:
                                    completion = 'lift_verified_and_held'
                write_json(args.output/'expert_progress.json', requests)
                if completion is not None:
                    break
                continue
            if recorded and expert == 'action' and request['pixel_xy'] is None:
                request = dict(request, pixel_xy=project(frame, target))
            record = {'expert': expert, 'goal': request, 'api': None if recorded else router.last_record,
                      'pixel_coordinates': 'normalized_0_to_1000' if recorded else 'raw_640x480',
                      'image_file': capture_path.name}
            requests.append(record)
            try:
                validate(request, expert)
                if not recorded and (request['pixel_xy'][0] >= WIDTH or request['pixel_xy'][1] >= HEIGHT):
                    raise ValueError('Expected a pixel inside the 640×480 head-camera image')
            except ValueError as exc:
                if recorded:
                    raise
                record.update(execution='invalid_goal', message=str(exc))
                write_json(args.output/'expert_progress.json', requests)
                continue
            lookup = locate if recorded else locate_pixels
            target = lookup(frame, request['pixel_xy'], request['color'])
            record['visual_target_m'] = None if target is None else target.tolist()
            print(json.dumps({k:v for k,v in record.items() if k != 'api'}), flush=True)
            if target is None:
                if recorded:
                    raise ValueError(f'{expert} did not receive a visible 3D target')
                record['execution'] = 'target_not_visible'
                write_json(args.output/'expert_progress.json', requests)
                continue
            if expert == 'move':
                record['execution'] = MovementExpert().execute(request, target, heading, episode)
                moves += 1
            else:
                action = ActionExpert()
                record['execution'] = action.execute(request, target, heading, episode,
                                                     grasp_frame=None if args.legacy_feedback else frame)
                if action.feedback:
                    record['feedback'] = action.feedback
                if record['execution'] in ('executed', 'grasp_verified'):
                    break
            write_json(args.output/'expert_progress.json', requests)
    except Exception as exc:
        error = safe_error_chain(exc, redactions)[0]
    finally:
        if router is not None:
            router.close()
        final = episode.robot.observe()
        episode.close()
        success = [i for i,b in enumerate(episode.scores, 1) if b]
        result = {'task': args.task, 'error': error, 'api_calls': api_progress['api_calls_started'], **api_progress,
                  'decision_budget': decision_budget, 'simulation_limit_s': args.max_seconds,
                  'api_retries_per_decision': args.api_retries,
                  'code_sha256': code_hash,
                  'odometry': {'visual_updates': episode.sensors.odometry.visual_updates,
                               'visual_misses': episode.sensors.odometry.visual_misses},
                  'feedback_enabled': episode.feedback_enabled, 'completion': completion,
                  'replayed_prefix': str(args.prefix_plan) if args.prefix_plan else None,
                  'pixel_coordinates': ('raw_640x480' if extended or not plan_path else
                                        'normalized_0_to_1000' if args.local_plan else 'per_request'),
                  'any_success': bool(success), 'final_success': bool(final['official_task_success']),
                  'first_success_s': success[0]/50 if success else None, 'success_frames': len(success),
                  'duration_s': len(episode.scores)/50, 'requests': requests, 'trace': episode.traces,
                  'evaluation_only': {k: final[k] for k in ('objects','object_joints','hand_contacts','success_criteria')}}
        (args.output/'result.json').write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print(json.dumps({k:v for k,v in result.items() if k not in ('requests','trace','evaluation_only')}), flush=True)
    success_key = 'final_success' if episode.feedback_enabled else 'any_success'
    return 0 if not error and result[success_key] else 2


if __name__ == '__main__':
    raise SystemExit(main())
