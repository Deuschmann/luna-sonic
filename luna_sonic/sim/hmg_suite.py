"""General HMG world adapter: SONIC body control, independent two-hand servos."""
import base64
from dataclasses import asdict
import json
import math
import time

import mujoco
import numpy as np

from humanoidmimicgen.dataset_playback import PlaybackConfig, get_task_success, load_hdf5_dataset
from humanoidmimicgen.wbc_runtime import get_env

from .g1_api_planner import G1APIPlanner
from .g1_sonic import SonicPolicy, rotation
from .sonic_native import NativePlanner, slerp
from .hmg_tasks import TASKS, TaskDecision


def describe_criterion(criterion, env):
    """Expose the actual task predicate and its current subconditions as feedback."""
    def plain(value):
        if hasattr(value, 'is_true'):
            return describe_criterion(value, env)
        if hasattr(value, 'mj_obj'):
            return value.mj_obj.name
        if isinstance(value, (tuple, list, set)):
            return [plain(v) for v in (sorted(value) if isinstance(value, set) else value)]
        if isinstance(value, (float, np.floating)):
            return float(value) if math.isfinite(value) else str(value)
        if isinstance(value, (str, int, bool)) or value is None:
            return value
        raise TypeError(f'Unrecognized success-criterion parameter: {type(value).__name__}')
    return {'predicate': type(criterion).__name__, 'satisfied': bool(criterion.is_true(env)),
            **{key.lstrip('_'): plain(value) for key, value in vars(criterion).items()}}


class TaskPlanner(G1APIPlanner):
    def decide(self, observation, history, png):
        payload = {'task': observation['instruction'], 'observation': observation,
                   'previous_decisions': history[-8:]}
        content = [{'type': 'input_text', 'text': json.dumps(payload, ensure_ascii=False, allow_nan=False)},
                   {'type': 'input_image', 'image_url': 'data:image/png;base64,' +
                    base64.b64encode(png).decode(), 'detail': 'auto'}]
        self.last_record = {'request': payload, 'requested_model': self.model, 'visual_input': True}
        started = time.monotonic()
        response = self.client.responses.create(
            model=self.model, store=False, max_output_tokens=2200, reasoning={'effort': 'low'},
            instructions=(
                'Control a simulated G1 humanoid to complete the specified HumanoidMimicGen task. '
                'SONIC generates all 29 body joint targets; independent finger servos take closure scalars. '
                'Return motion goals only, never joint angles or code. World coordinates: x forward, '
                'y left, z up in metres; angles radians; quaternions wxyz. '
                'mode idle requires speed=0; slow_walk or walk require 0<speed<=0.65. '
                'movement_yaw and facing_yaw are independent world directions. height=-1 uses default '
                'height, or request pelvis height 0.4..0.85m for lower reaches. '
                'Each hand position is the measured WRIST/GRIP SITE, not the object center. '
                'Fingers extend about 0.16m in the wrist local forward direction. '
                'A level wrist facing world +x is near [1,0,0,0]. For a right-hand drill grasp, '
                'a useful wrist offset from the drill center is about [-0.16,-0.05,+0.13]m; '
                'adapt to object orientation and measured contacts, not a fixed trajectory. '
                'For boxes use both hands at the side handles/ridges, and coordinate both targets. '
                'For pressing or pushing, hand closure can remain open; act on the target in the task. '
                'Position and orientation for each hand must both be null for natural walking, '
                'or both specified. Keep an active hand target on later decisions to retain the pose. '
                'Hand translation is slew-limited to .22m/s and orientations are smoothed. '
                'Raise hands before reaching over tables. Avoid shelves and other obstacles by '
                'moving the base around them. If a hand stalls, reposition the base or orientation. '
                'closure 0 opens, 1 closes. Open to release an object for a placement task. '
                'success_criteria lists the official predicate, target object names, thresholds and '
                'current subcondition truth values; use those to identify the required destination. '
                'Execute for seconds (0.2..4), then use fresh feedback. Choose shorter intervals '
                'near contact. Official success comes from the environment, not your statement. '
                'Use done=true only when official_task_success is true or a failure is unrecoverable. '
                'The image plus object poses, joint states and contacts are simulator ground truth. '
                'No demonstration actions are available. Give a brief Chinese rationale.'),
            input=[{'role': 'user', 'content': content}],
            text={'format': {'type': 'json_schema', 'name': 'hmg_two_hand_motion',
                             'strict': True, 'schema': TaskDecision.schema()}})
        usage = getattr(response, 'usage', None)
        self.last_record.update(latency_s=time.monotonic()-started,
                                response_id=getattr(response, 'id', None),
                                response_model=getattr(response, 'model', None),
                                status=response.status,
                                usage=usage.model_dump() if usage else None)
        if response.status != 'completed' or not response.output_text:
            raise ValueError('No completed HMG task decision')
        decision = TaskDecision.parse(response.output_text)
        self.last_record['decision'] = asdict(decision)
        return decision


class HMGTaskSonic:
    def __init__(self, task, sonic_root, source_demo=None, seed=0, sensor_control=False):
        self.env = None
        try:
            self._initialize(task, sonic_root, source_demo, seed, sensor_control)
        except BaseException:
            self.close()
            raise

    def _initialize(self, task, sonic_root, source_demo, seed, sensor_control):
        self.task = task
        config = PlaybackConfig(task_name=TASKS[task][0], save_video=False,
                                enable_onscreen=False, enable_offscreen=True)
        frames = None
        if source_demo is not None:
            seeds, frames, metadata = load_hdf5_dataset(source_demo, 1, 'state')
            if metadata['task_name'] != config.task_name:
                raise ValueError('Source task does not match requested task')
            config.update(metadata, allowed_keys=['wbc_version', 'wbc_model_path', 'wbc_policy_class',
                          'control_frequency', 'enable_waist', 'robot', 'data_collection_frequency'])
            seed = int(seeds[0])
        self.seed = seed
        self.env = get_env(config, onscreen=False, offscreen=True)
        self.env.reset(seed=seed)
        if frames is not None:
            self.env.reset_to({'states': frames['data/demo_1/states'][0],
                               'model_file': frames['data/demo_1/model_file']})
        self.model = self.env.base_env.sim.model._model
        self.data = self.env.base_env.sim.data._data
        m, d = self.model, self.data
        self.original_physics = {'timestep': float(m.opt.timestep),
                                 'integrator': int(m.opt.integrator), 'iterations': int(m.opt.iterations)}
        # Same physics adapter settings as the existing successful drill run.
        m.opt.timestep = .002
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        m.opt.iterations = 80
        d.time = 0.
        mujoco.mj_forward(m, d)
        self.policy = SonicPolicy(sonic_root)
        self.act = np.array([i for i in range(m.nu) if 'hand' not in m.actuator(i).name])
        expected = [m.actuator(i).name.removeprefix('robot0_').removesuffix('_joint') for i in self.act]
        sonic_model = mujoco.MjModel.from_xml_path(str(sonic_root/'gear_sonic/data/robot_model/model_data/g1/scene_43dof.xml'))
        actual = [sonic_model.actuator(i).name for i in range(sonic_model.nu) if 'hand' not in sonic_model.actuator(i).name]
        if len(self.act) != 29 or expected != actual:
            raise ValueError('Body actuator mapping differs from SONIC')
        self.qa = m.jnt_qposadr[m.actuator_trnid[self.act, 0]]
        self.va = m.jnt_dofadr[m.actuator_trnid[self.act, 0]]
        neutral = d
        if sensor_control:
            neutral = mujoco.MjData(m)
            neutral.qpos[:7] = [0., 0., 0., 1., 0., 0., 0.]
            neutral.qpos[self.qa] = d.qpos[self.qa]
            mujoco.mj_kinematics(m, neutral)
        self.planner = NativePlanner(sonic_root, np.r_[neutral.qpos[:7], d.qpos[self.qa]])
        self.hands = {}
        for side, sign in [('left', -1), ('right', 1)]:
            ids = np.array([i for i in range(m.nu) if f'{side}_hand_' in m.actuator(i).name])
            joints = [m.joint(m.actuator_trnid[i, 0]).name for i in ids]
            expected_parts = ['thumb_0', 'thumb_1', 'thumb_2', 'index_0', 'index_1', 'middle_0', 'middle_1']
            if len(ids) != 7 or not all(part in joint for part, joint in zip(expected_parts, joints)):
                raise ValueError(f'Unexpected {side} finger order: {joints}')
            closed = sign * np.array([0., -.7, -.7, 1., 1.5, 1., 1.5])
            self.hands[side] = dict(act=ids, closed=closed,
                site=m.site(f'gripper0_{side}_grip_site').id,
                wrist=m.body(f'robot0_{side}_wrist_yaw_link').id,
                fingertips={name: m.body(f'gripper0_{side}_{side}_hand_{name}_link').id
                            for name in ('thumb_2', 'index_1', 'middle_1')},
                goal=None, orientation=None, closure=0.)
        self.vr_bodies = [m.body(n).id for n in ('robot0_left_wrist_yaw_link',
                                               'robot0_right_wrist_yaw_link', 'robot0_torso_link')]
        self.vr_offsets = np.array([[.18, -.025, 0.], [.18, .025, 0.], [0., 0., .35]])
        positions = np.array([neutral.xpos[b] + neutral.xmat[b].reshape(3, 3) @ offset
                              for b, offset in zip(self.vr_bodies, self.vr_offsets)])
        root = rotation(neutral.qpos[3:7])
        self.neutral_positions = (positions - neutral.qpos[:3]) @ root
        inv = neutral.qpos[3:7].copy(); inv[1:] *= -1
        self.neutral_quats = np.empty((3, 4))
        for i, b in enumerate(self.vr_bodies):
            mujoco.mju_mulQuat(self.neutral_quats[i], inv, neutral.xquat[b])
        self.objects = {o.name: m.body(o.root_body).id for o in self.env.base_env.scene.mujoco_objects}
        for name, spec in self.env.base_env.get_object().items():
            if spec['obj_type'] == 'body':
                self.objects[name] = m.body(spec['obj_name']).id
        self.object_starts = {name: d.xpos[b].copy() for name, b in self.objects.items()}
        self.tick = 0
        self.last_targets = np.zeros(29)
        # Match the visible sharing video; this changes visual mesh alpha only.
        for i in range(m.ngeom):
            if m.geom(i).name.startswith('robot0_') and m.geom(i).name.endswith('_vis'):
                m.geom_rgba[i, 3] = 1.

    def capture(self):
        return np.flipud(self.env.base_env.sim.render(width=640, height=480, camera_name='frontview')).copy()

    def observe(self):
        m, d = self.model, self.data
        mujoco.mj_forward(m, d)
        contacts = set()
        for c in d.contact[:d.ncon]:
            if c.dist > 0:
                continue
            a, b = (m.body(m.geom_bodyid[g]).name for g in (c.geom1, c.geom2))
            if 'gripper0_' in a or 'gripper0_' in b:
                contacts.add(' / '.join(sorted((a, b))))
        objects = {name: {'position': d.xpos[b].tolist(), 'quaternion_wxyz': d.xquat[b].tolist(),
                         'displacement': (d.xpos[b]-self.object_starts[name]).tolist()}
                   for name, b in self.objects.items()}
        hands = {side: {'position': d.site_xpos[h['site']].tolist(),
                        'quaternion_wxyz': d.xquat[h['wrist']].tolist(),
                        'target': None if h['goal'] is None else h['goal'].tolist(),
                        'closure': h['closure'],
                        'fingertips': {name: d.xpos[b].tolist() for name, b in h['fingertips'].items()}}
                 for side, h in self.hands.items()}
        object_joints = {m.joint(j).name: float(d.qpos[m.jnt_qposadr[j]]) for j in range(m.njnt)
                         if not m.joint(j).name.startswith(('robot0_', 'gripper0_'))
                         and m.jnt_type[j] in (mujoco.mjtJoint.mjJNT_SLIDE, mujoco.mjtJoint.mjJNT_HINGE)}
        return {'task': self.task, 'instruction': self.env.base_env.scene.instruction,
                'time': float(d.time), 'base': d.qpos[:3].tolist(),
                'base_quaternion_wxyz': d.qpos[3:7].tolist(), 'objects': objects,
                'hands': hands, 'hand_contacts': sorted(contacts), 'object_joints': object_joints,
                'official_task_success': get_task_success(self.env),
                'success_criteria': describe_criterion(self.env.base_env.scene._config.success,
                                                       self.env.base_env)}

    def step(self, decision):
        self.advance(decision)
        return self.observe()

    def advance(self, decision, finger_targets=None, measured_body=None):
        p, m, d = self.policy, self.model, self.data
        reference = self.planner.reference(self.tick, decision.planner_command(), p.parameters['mujoco_to_isaaclab'])
        base = d.qpos[:3] if measured_body is None else measured_body.base
        attitude = d.qpos[3:7] if measured_body is None else measured_body.quaternion
        root = rotation(attitude)
        positions = self.neutral_positions @ root.T + base
        quats = self.neutral_quats.copy()
        inv = attitude.copy(); inv[1:] *= -1
        active = False
        for i, (side, h) in enumerate(self.hands.items()):
            goal = getattr(decision, side+'_grasp_position')
            if goal is None:
                h['goal'] = h['orientation'] = None
            else:
                active = True
                if h['goal'] is None:
                    h['goal'] = (d.site_xpos[h['site']] if measured_body is None else measured_body.wrists[side]).copy()
                    h['orientation'] = (d.xquat[h['wrist']] if measured_body is None else
                                        measured_body.wrist_quaternions[side]).copy()
                delta = np.asarray(goal) - h['goal']
                h['goal'] += delta * min(1., .22*.02/max(np.linalg.norm(delta), 1e-9))
                h['orientation'] = slerp(h['orientation'], getattr(decision, side+'_wrist_quaternion'), .025)
                positions[i] = h['goal'] + rotation(h['orientation']) @ self.vr_offsets[i]
                mujoco.mju_mulQuat(quats[i], inv, h['orientation'])
            h['closure'] += float(np.clip(getattr(decision, side+'_hand_closure') - h['closure'], -.02, .02))
        teleop = ((positions-base) @ root, quats) if active else None
        angular_velocity = d.qvel[3:6] if measured_body is None else measured_body.angular_velocity
        targets = p.infer(d.qpos[self.qa], d.qvel[self.va], attitude, angular_velocity,
                          0, reference=reference, teleop=teleop)
        self.last_targets = targets.copy()
        for _ in range(10):
            d.ctrl[self.act] = p.parameters['kps']*(targets-d.qpos[self.qa]) - p.parameters['kds']*d.qvel[self.va]
            for side, h in self.hands.items():
                d.ctrl[h['act']] = (h['closure']*h['closed'] if finger_targets is None else finger_targets[side])
            mujoco.mj_step(m, d)
        self.tick += 1
        height = d.qpos[2] if measured_body is None else measured_body.base[2]
        if not np.isfinite(d.qpos).all() or height < .3:
            raise RuntimeError('Robot fell or simulator state invalid')

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None
