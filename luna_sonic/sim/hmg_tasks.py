"""Nine released HMG tasks and the validated two-hand SONIC command contract."""
from dataclasses import dataclass
import json
import math


TASKS = {
    '01_box_lift_floor': ('LMBoxLiftFloor', '地面抬箱'),
    '02_push_button': ('LMPushButton', '按按钮'),
    '03_box_lift': ('LMBoxLift', '桌面抬箱'),
    '04_push_shelf_forward': ('LMPushShelfForward', '推货架'),
    '05_drill_lift': ('LMDrillLift', '抬起电钻'),
    '06_drill_pnp': ('LMDrillPnP90', '电钻搬运放置'),
    '07_box_table_to_shelf': ('LMBoxTableToShelf', '箱子上架'),
    '08_pick_drill_from_holder': ('LMPickDrillFromHolder', '从支架取电钻'),
    '09_obstacle_aware_pick_drill': ('LMDrillLiftObstacle', '绕障取电钻'),
}


@dataclass(frozen=True)
class TaskDecision:
    mode: str
    speed: float
    movement_yaw: float
    facing_yaw: float
    height: float
    seconds: float
    left_grasp_position: list | None
    left_wrist_quaternion: list | None
    left_hand_closure: float
    right_grasp_position: list | None
    right_wrist_quaternion: list | None
    right_hand_closure: float
    done: bool
    rationale: str

    @classmethod
    def parse(cls, text):
        data = json.loads(text)
        if not isinstance(data, dict) or set(data) != set(cls.__dataclass_fields__):
            raise ValueError('Invalid HMG decision fields')
        if data['mode'] not in ('idle', 'slow_walk', 'walk'):
            raise ValueError('Invalid motion mode')
        for name, lo, hi in [('speed', 0, .65), ('movement_yaw', -math.pi, math.pi),
                             ('facing_yaw', -math.pi, math.pi), ('seconds', .2, 4),
                             ('left_hand_closure', 0, 1), ('right_hand_closure', 0, 1)]:
            value = data[name]
            if type(value) not in (int, float) or not math.isfinite(value) or not lo <= value <= hi:
                raise ValueError(f'Invalid {name}')
        height = data['height']
        if type(height) not in (int, float) or not (height == -1 or .4 <= height <= .85):
            raise ValueError('Height must be -1 (automatic) or .4 to .85 metres')
        if (data['mode'] == 'idle') != (data['speed'] == 0):
            raise ValueError('Idle requires zero speed; walking requires positive speed')
        for side in ('left', 'right'):
            pos, quat = data[side+'_grasp_position'], data[side+'_wrist_quaternion']
            if (pos is None) != (quat is None):
                raise ValueError('Hand position and orientation must both be set or both null')
            if pos is None:
                continue
            for value, size in [(pos, 3), (quat, 4)]:
                if (not isinstance(value, list) or len(value) != size or
                        not all(type(x) in (int, float) and math.isfinite(x) for x in value)):
                    raise ValueError('Hand target must contain finite numeric coordinates')
            if not .05 <= pos[2] <= 1.6 or max(abs(pos[0]), abs(pos[1])) > 10:
                raise ValueError('Hand target outside supported workspace')
            norm = math.sqrt(sum(x*x for x in quat))
            if not .99 <= norm <= 1.01:
                raise ValueError('Hand quaternion must be normalized')
            data[side+'_wrist_quaternion'] = [x/norm for x in quat]
        if type(data['done']) is not bool or not isinstance(data['rationale'], str):
            raise ValueError('Invalid completion or rationale')
        if len(data['rationale']) > 4000:
            raise ValueError('Rationale too long')
        return cls(**data)

    def planner_command(self):
        direction = (math.cos(self.movement_yaw), math.sin(self.movement_yaw), 0.) if self.speed else (0., 0., 0.)
        return ({'idle': 0, 'slow_walk': 1, 'walk': 2}[self.mode], self.speed, direction,
                (math.cos(self.facing_yaw), math.sin(self.facing_yaw), 0.), self.height)

    @classmethod
    def idle(cls):
        return cls('idle', 0., 0., 0., -1., .2, None, None, 0., None, None, 0., False, 'smoke test')

    @staticmethod
    def schema():
        props = {name: {'type': 'number'} for name in
                 ('speed', 'movement_yaw', 'facing_yaw', 'height', 'seconds',
                  'left_hand_closure', 'right_hand_closure')}
        props.update(mode={'type': 'string', 'enum': ['idle', 'slow_walk', 'walk']},
                     done={'type': 'boolean'}, rationale={'type': 'string'})
        for side in ('left', 'right'):
            for suffix, length in [('grasp_position', 3), ('wrist_quaternion', 4)]:
                props[side+'_'+suffix] = {'type': ['array', 'null'], 'items': {'type': 'number'},
                                         'minItems': length, 'maxItems': length}
        return {'type': 'object', 'properties': props, 'required': list(props), 'additionalProperties': False}
