"""Run GPT decisions and native SONIC on the official HMG Drill Lift scene.

The HMG source demo supplies only the initial simulator state and scene XML.
After reset, SONIC supplies all 29 body targets; a separate right-hand servo
controls the seven finger joints. No demonstration actions are replayed.
"""

import argparse
import base64
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time

import cv2
import mujoco
import numpy as np

from humanoidmimicgen.dataset_playback import PlaybackConfig, get_task_success, load_hdf5_dataset
from humanoidmimicgen.wbc_runtime import get_env

from ..api_config import APISettings
from .g1_api_planner import G1APIPlanner
from .g1_sonic import SonicPolicy, rotation
from .render import png_bytes
from .sonic_native import NativePlanner, slerp


@dataclass(frozen=True)
class DrillDecision:
    mode: str
    speed: float
    movement_yaw: float
    facing_yaw: float
    seconds: float
    right_grasp_position: list | None
    right_wrist_quaternion: list | None
    right_hand_closure: float
    done: bool
    rationale: str

    @classmethod
    def parse(cls, text):
        value = json.loads(text)
        if not isinstance(value, dict) or set(value) != set(cls.__dataclass_fields__):
            raise ValueError('Invalid Drill Lift motion fields')
        if value['mode'] not in ('idle', 'slow_walk', 'walk'):
            raise ValueError('Unsupported mode')
        for name, lo, hi in [('speed', 0, .65), ('movement_yaw', -math.pi, math.pi),
                             ('facing_yaw', -math.pi, math.pi), ('seconds', .2, 4.),
                             ('right_hand_closure', 0, 1)]:
            x = value[name]
            if type(x) not in (float, int) or not math.isfinite(x) or not lo <= x <= hi:
                raise ValueError(f'Invalid {name}')
        if (value['mode'] == 'idle') != (value['speed'] == 0):
            raise ValueError('Idle requires zero speed; walking requires positive speed')
        pos, quat = value['right_grasp_position'], value['right_wrist_quaternion']
        if (pos is None) != (quat is None):
            raise ValueError('Hand position and quaternion must both be set or both null')
        if pos is not None:
            if not isinstance(pos, list) or len(pos) != 3 or not all(type(v) in (float, int) and math.isfinite(v) for v in pos):
                raise ValueError('Invalid hand position')
            if not isinstance(quat, list) or len(quat) != 4 or not all(type(v) in (float, int) and math.isfinite(v) for v in quat):
                raise ValueError('Invalid hand orientation')
            if not 0.3 <= pos[2] <= 1.6 or max(abs(pos[0]), abs(pos[1])) > 10:
                raise ValueError('Hand target outside workspace')
            norm = np.linalg.norm(quat)
            if not .99 <= norm <= 1.01:
                raise ValueError('Quaternion is not normalized')
            value['right_wrist_quaternion'] = (np.asarray(quat) / norm).tolist()
        if type(value['done']) is not bool or not isinstance(value['rationale'], str):
            raise ValueError('Invalid completion fields')
        return cls(**value)

    def planner_command(self):
        mode = {'idle': 0, 'slow_walk': 1, 'walk': 2}[self.mode]
        direction = (math.cos(self.movement_yaw), math.sin(self.movement_yaw), 0.) if self.speed else (0., 0., 0.)
        facing = (math.cos(self.facing_yaw), math.sin(self.facing_yaw), 0.)
        return mode, self.speed, direction, facing, -1.


class DrillPlanner(G1APIPlanner):
    def decide(self, observation, history, png):
        properties = {name: {'type': 'number'} for name in
                      ('speed', 'movement_yaw', 'facing_yaw', 'seconds', 'right_hand_closure')}
        properties.update(mode={'type': 'string', 'enum': ['idle', 'slow_walk', 'walk']},
                          right_grasp_position={'type': ['array', 'null'], 'items': {'type': 'number'}, 'minItems': 3, 'maxItems': 3},
                          right_wrist_quaternion={'type': ['array', 'null'], 'items': {'type': 'number'}, 'minItems': 4, 'maxItems': 4},
                          done={'type': 'boolean'}, rationale={'type': 'string'})
        schema = {'type': 'object', 'properties': properties, 'required': list(properties), 'additionalProperties': False}
        payload = {'task': 'Pick up the drill from the table with the right hand and hold it.',
                   'observation': observation, 'previous_decisions': history[-8:]}
        content = [{'type': 'input_text', 'text': json.dumps(payload, ensure_ascii=False, allow_nan=False)}]
        if png is not None:
            content.append({'type': 'input_image', 'image_url': 'data:image/png;base64,' + base64.b64encode(png).decode(), 'detail': 'auto'})
        self.last_record = {'request': payload, 'requested_model': self.model, 'visual_input': png is not None}
        started = time.monotonic()
        response = self.client.responses.create(
            model=self.model, store=False, max_output_tokens=1800, reasoning={'effort': 'low'},
            instructions=(
                'You control a simulated Unitree G1 in the HumanoidMimicGen Drill Lift scene. '
                'Decide the next motion goal, never write code or joint angles. SONIC generates all 29 body joint targets. '
                'The separate right-finger servo follows right_hand_closure (0 open, 1 closed). '
                'World frame is x forward, y left, z up, angles radians. Idle requires speed 0. '
                'Walking uses positive speed up to 0.65 m/s. The motion planner has lag; use feedback to correct. '
                'Move toward the drill, then guide the RIGHT hand. Raise the open hand before the final '
                'approach over the table if its fingers would otherwise hit the tabletop. '
                'right_grasp_position is the world xyz target for the measured right_hand WRIST/GRIP SITE, '
                'not the fingertips or drill center. The fingers extend roughly 0.16 m forward from that site. '
                'To grasp the drill, place the wrist site about 0.16 m behind its center in x, '
                'about 0.05 m to the right in y, and about 0.13 m above it in z. '
                'right_wrist_quaternion is world wxyz wrist orientation. A nearly level wrist is near [1,0,0,0]; '
                'do not preserve the pitched walking wrist orientation when reaching over the table. '
                'Set both hand target fields null for natural walking. '
                'Hand target slew is 0.22 m/s, so allow time to reach. Set a raised, nearly level '
                'right wrist target while the base is still approaching the table; keep a non-null '
                'wrist target on subsequent decisions so it does not revert to the walking pose. '
                'Raise the open wrist before the '
                'robot is very close to the table; a low wrist during the final approach lets the fingers hit the edge. '
                'The wrist site must stay roughly 0.1 to 0.15 m above the drill center for the fingers to surround it. '
                'Avoid finger/table contact; correct the wrist pose if contact feedback shows a collision. '
                'If the measured right_hand position stops approaching its target, change base pose or wrist '
                'orientation instead of repeatedly waiting on the same unreachable goal. '
                'Use measured fingertip positions and wrist orientation to adjust. Open fingers need not touch '
                'the object before closure; close when the fingertip geometry surrounds the drill, then check '
                'for contacts and lift. Keep the goal while lifting. '
                'The drill is a real free object with table and hand contacts, not attached to the robot. '
                'The official task succeeds only when the drill is grasped, raised over 0.1 m, and off the table. '
                'Numeric observations are simulator ground truth. Decide from the current image and feedback; '
                'no demonstration actions are provided. Each decision executes for seconds (0.2 to 4) and then you see new feedback. '
                'done=true stops immediately; use it only after verified task success or an unrecoverable failure. '
                'Give a brief Chinese rationale.'),
            input=[{'role': 'user', 'content': content}],
            text={'format': {'type': 'json_schema', 'name': 'hmg_drill_motion', 'strict': True, 'schema': schema}})
        usage = getattr(response, 'usage', None)
        self.last_record.update(latency_s=time.monotonic() - started, response_id=response.id,
                                response_model=response.model, status=response.status,
                                usage=usage.model_dump() if usage else None)
        if response.status != 'completed' or not response.output_text:
            raise ValueError('No completed GPT decision')
        decision = DrillDecision.parse(response.output_text)
        self.last_record['decision'] = asdict(decision)
        return decision


class HMGDrillSonic:
    def __init__(self, sonic_root, source_demo):
        seeds, frames, config_data = load_hdf5_dataset(source_demo, 1, 'state')
        config = PlaybackConfig(save_video=False, enable_onscreen=False, enable_offscreen=True)
        config.update(config_data, allowed_keys=['wbc_version', 'wbc_model_path', 'wbc_policy_class',
                                                 'control_frequency', 'enable_waist', 'robot', 'task_name',
                                                 'data_collection_frequency'])
        if config.task_name != 'LMDrillLift':
            raise ValueError(f'Expected LMDrillLift, got {config.task_name}')
        self.env = get_env(config, onscreen=False, offscreen=True)
        self.env.reset(seed=seeds[0])
        self.env.reset_to({'states': frames['data/demo_1/states'][0],
                           'model_file': frames['data/demo_1/model_file']})
        self.model = self.env.base_env.sim.model._model
        self.data = self.env.base_env.sim.data._data
        self.model.opt.timestep = .002
        self.model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        self.model.opt.iterations = 80
        m, d = self.model, self.data
        self.act = np.arange(29)
        self.qa = m.jnt_qposadr[m.actuator_trnid[self.act, 0]]
        self.va = m.jnt_dofadr[m.actuator_trnid[self.act, 0]]
        self.hqa = m.jnt_qposadr[m.actuator_trnid[29:, 0]]
        expected = [m.actuator(i).name.removeprefix('robot0_').removesuffix('_joint') for i in self.act]
        self.policy = SonicPolicy(sonic_root)
        sonic_model = mujoco.MjModel.from_xml_path(str(sonic_root/'gear_sonic/data/robot_model/model_data/g1/scene_43dof.xml'))
        actual = [sonic_model.actuator(i).name for i in range(sonic_model.nu) if 'hand' not in sonic_model.actuator(i).name]
        if expected != actual:
            raise ValueError('HMG and SONIC body joint order differ')
        self.planner = NativePlanner(sonic_root, np.r_[d.qpos[:7], d.qpos[self.qa]])
        self.object_body = m.body(self.env.base_env.get_object()['bottle']['obj_name']).id
        self.object_start = d.xpos[self.object_body].copy()
        self.hand_site = m.site('gripper0_right_grip_site').id
        self.right_wrist = m.body('robot0_right_wrist_yaw_link').id
        self.right_fingertips = {name: m.body(f'gripper0_right_right_hand_{name}_link').id
                                 for name in ('thumb_2', 'index_1', 'middle_1')}
        self.vr_bodies = [m.body(n).id for n in ('robot0_left_wrist_yaw_link',
                                                'robot0_right_wrist_yaw_link', 'robot0_torso_link')]
        self.vr_offsets = np.array([[.18, -.025, 0.], [.18, .025, 0.], [0., 0., .35]])
        self.neutral_positions, self.neutral_quats = self.vr_world()
        self.neutral_positions -= d.qpos[:3]
        self.hand_goal = None
        self.hand_orientation = None
        self.hand_closure = 0.
        self.tick = 0
        self.last_targets = None
        self.initial_fingers = d.qpos[self.hqa].copy()
        # HMG right-hand joint order: thumb (3), index (2), middle (2).
        self.closed_right = np.array([0., -.7, -.7, 1., 1.5, 1., 1.5])

    def vr_world(self):
        d = self.data
        positions = np.array([d.xpos[b] + d.xmat[b].reshape(3, 3) @ o
                              for b, o in zip(self.vr_bodies, self.vr_offsets)])
        return positions, d.xquat[self.vr_bodies].copy()

    def capture(self):
        raw = self.env.base_env.sim.render(width=640, height=480, camera_name='frontview')
        return np.flipud(raw).copy()

    def observe(self):
        mujoco.mj_forward(self.model, self.data)
        d = self.data
        return {'time': float(d.time), 'base': d.qpos[:3].tolist(),
                'base_quaternion_wxyz': d.qpos[3:7].tolist(),
                'object': d.xpos[self.object_body].tolist(),
                'object_quaternion_wxyz': d.xquat[self.object_body].tolist(),
                'right_hand': d.site_xpos[self.hand_site].tolist(),
                'right_fingertips': {name: d.xpos[body].tolist()
                                     for name, body in self.right_fingertips.items()},
                'right_wrist_quaternion_wxyz': d.xquat[self.right_wrist].tolist(),
                'right_hand_target': None if self.hand_goal is None else self.hand_goal.tolist(),
                'right_hand_closure': self.hand_closure,
                'object_lift_m': float(d.xpos[self.object_body, 2] - self.object_start[2]),
                'official_task_success': get_task_success(self.env),
                'right_hand_to_object_m': float(np.linalg.norm(d.site_xpos[self.hand_site] - d.xpos[self.object_body])),
                'right_hand_contacts': self.right_hand_contacts()}

    def right_hand_contacts(self):
        m, d = self.model, self.data
        names = set()
        for contact in d.contact[:d.ncon]:
            if contact.dist > 0:
                continue
            one = m.body(m.geom_bodyid[contact.geom1]).name
            two = m.body(m.geom_bodyid[contact.geom2]).name
            if 'gripper0_right' in one and ('table' in two or 'bottle' in two):
                names.add(f'{one} / {two}')
            if 'gripper0_right' in two and ('table' in one or 'bottle' in one):
                names.add(f'{two} / {one}')
        return sorted(names)

    def step(self, decision):
        p, m, d = self.policy, self.model, self.data
        ref = self.planner.reference(self.tick, decision.planner_command(), p.parameters['mujoco_to_isaaclab'])
        teleop = None
        if decision.right_grasp_position is not None:
            if self.hand_goal is None:
                self.hand_goal = d.site_xpos[self.hand_site].copy()
                self.hand_orientation = d.xquat[self.right_wrist].copy()
            delta = np.asarray(decision.right_grasp_position) - self.hand_goal
            self.hand_goal += delta * min(1., .22 * .02 / max(np.linalg.norm(delta), 1e-9))
            self.hand_orientation = slerp(self.hand_orientation, decision.right_wrist_quaternion, .025)
            root_rotation = rotation(d.qpos[3:7])
            positions = self.neutral_positions @ root_rotation.T + d.qpos[:3]
            positions[1] = self.hand_goal + rotation(self.hand_orientation) @ self.vr_offsets[1]
            local_positions = (positions - d.qpos[:3]) @ root_rotation
            local_quats = self.neutral_quats.copy()
            inverse = d.qpos[3:7].copy(); inverse[1:] *= -1
            mujoco.mju_mulQuat(local_quats[1], inverse, self.hand_orientation)
            teleop = local_positions, local_quats
        else:
            self.hand_goal = self.hand_orientation = None
        targets = p.infer(d.qpos[self.qa], d.qvel[self.va], d.qpos[3:7], d.qvel[3:6],
                          0, reference=ref, teleop=teleop)
        self.last_targets = targets.copy()
        self.hand_closure += float(np.clip(decision.right_hand_closure - self.hand_closure, -.02, .02))
        fingers = self.initial_fingers.copy()
        fingers[:7] = self.hand_closure * self.closed_right
        for _ in range(10):
            d.ctrl[:29] = p.parameters['kps'] * (targets - d.qpos[self.qa]) - p.parameters['kds'] * d.qvel[self.va]
            d.ctrl[29:] = fingers
            mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)
        self.tick += 1
        if not np.isfinite(d.qpos).all() or d.qpos[2] < .4:
            raise RuntimeError('Robot fell or simulator state became invalid')
        return self.observe()

    def close(self):
        self.env.close()


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sonic-root', type=Path, default=root.parent/'SONIC')
    parser.add_argument('--source-demo', type=Path, default=root.parent/'humanoidmimicgen/external/source_demo/datasets/05_drill_lift/demo.hdf5')
    parser.add_argument('--env-file', type=Path, default=root/'.env')
    parser.add_argument('--max-decisions', type=int, default=24)
    parser.add_argument('--max-seconds', type=float, default=50.)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    settings = APISettings.load(args.env_file)
    sim = HMGDrillSonic(args.sonic_root, args.source_demo)
    planner = DrillPlanner(settings)
    video = cv2.VideoWriter(str(args.output/'hmg_gpt_sonic_drill.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                            12.5, (640, 480))
    if not video.isOpened():
        raise RuntimeError('Video writer failed to open')
    decisions, observations, states, body_targets = [], [], [], []
    first_success_tick, success_steps = None, 0
    error, outcome = None, 'decision_limit'
    started = time.monotonic()
    try:
        for index in range(args.max_decisions):
            observation = sim.observe()
            rgb = sim.capture()
            (args.output/f'api_observation_{index:02d}.png').write_bytes(png_bytes(rgb))
            print(f'GPT decision {index+1}, sim={observation["time"]:.2f}s', flush=True)
            decision = planner.decide(observation, [r['decision'] for r in decisions], png_bytes(rgb))
            record = planner.last_record.copy()
            record['simulation_tick'] = sim.tick
            decisions.append(record)
            (args.output/'api_decisions.json').write_text(json.dumps(decisions, indent=2, ensure_ascii=False))
            print(json.dumps(asdict(decision), ensure_ascii=False), flush=True)
            if decision.done:
                outcome = 'model_finished'
                break
            for _ in range(round(decision.seconds * 50)):
                obs = sim.step(decision)
                obs['decision_index'] = index
                observations.append(obs)
                states.append(sim.data.qpos.copy())
                body_targets.append(sim.last_targets.copy())
                if obs['official_task_success']:
                    success_steps += 1
                    if first_success_tick is None:
                        first_success_tick = sim.tick
                if sim.tick % 4 == 0:
                    video.write(cv2.cvtColor(sim.capture(), cv2.COLOR_RGB2BGR))
                if sim.data.time >= args.max_seconds:
                    outcome = 'simulation_limit'
                    break
            print(json.dumps({'feedback': sim.observe()}, ensure_ascii=False), flush=True)
            if outcome == 'simulation_limit':
                break
    except Exception as exc:
        error = {'type': type(exc).__name__, 'message': str(exc)[:300],
                 'http_status': getattr(exc, 'status_code', None)}
        outcome = 'error'
        print(json.dumps({'error': error}, ensure_ascii=False), flush=True)
    finally:
        video.release()
        planner.close()
        final = sim.observe()
        sim.close()
        np.savez_compressed(args.output/'trajectory.npz', qpos=np.asarray(states), body_targets=np.asarray(body_targets))
        (args.output/'observations.json').write_text(json.dumps(observations))
        (args.output/'planner_calls.json').write_text(json.dumps(sim.planner.records, indent=2))
    result = {'task': 'HumanoidMimicGen LMDrillLift', 'success': bool(final['official_task_success'] and error is None),
              'any_success': first_success_tick is not None, 'first_success_tick': first_success_tick,
              'success_steps': success_steps, 'final': final, 'error': error, 'outcome': outcome,
              'api_calls_completed': len(decisions), 'model': settings.model,
              'simulation_seconds': float(sim.data.time), 'wall_seconds': time.monotonic()-started,
              'body_control': 'SONIC ONNX planner and encoder/decoder, all 29 body joint targets',
              'finger_control': 'independent right-hand position actuators commanded by GPT closure scalar',
              'scene_source': 'official HMG LMDrillLift human source demo initial state and XML only',
              'api_wait_behavior': 'simulation_paused'}
    (args.output/'result.json').write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    return 0 if result['success'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
