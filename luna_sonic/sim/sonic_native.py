"""CPU simulation adapter for NVIDIA SONIC's planner and whole-body policy.

No recorded motion clip, arm IK, arm target override, or object attachment.
Planner context/resampling/blending follows upstream localmotion_kplanner.hpp.
The 29 body motor targets come exclusively from SONIC. Finger servos are a
separate explicit command channel, as in upstream deployment.
"""
import time

import mujoco
import numpy as np
import onnxruntime as ort

from .g1_sonic import SonicPolicy, rotation
from .g1_walk_grasp import scene_xml


def slerp(a, b, w):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    dot = np.dot(a, b)
    if dot < 0:
        b, dot = -b, -dot
    if dot > .9995:
        q = (1-w)*a+w*b
    else:
        angle = np.arccos(np.clip(dot, -1., 1.))
        q = (np.sin((1-w)*angle)*a+np.sin(w*angle)*b)/np.sin(angle)
    return q/np.linalg.norm(q)


def sample(frames, index):
    index = float(np.clip(index, 0, len(frames)-1))
    a, b = int(index), min(int(index)+1, len(frames)-1)
    w = index-a
    row = (1-w)*frames[a]+w*frames[b]
    row[3:7] = slerp(frames[a, 3:7], frames[b, 3:7], w)
    return row


class NativePlanner:
    def __init__(self, sonic, initial):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.path = sonic/'gear_sonic_deploy/planner/target_vel/V2/planner_sonic.onnx'
        self.session = ort.InferenceSession(str(self.path), options, providers=['CPUExecutionProvider'])
        self.frames = np.tile(initial, (120, 1))
        self.records = []
        self.command = None
        self.last_tick = -100

    def replan(self, tick, command):
        mode, speed, movement, facing, height = command
        # Idle is explicit: planner speed=0 does NOT mean stop in walking mode.
        start = tick + 2 if self.records else 0
        context = np.array([sample(self.frames, start+i*50/30) for i in range(4)], np.float32)
        inputs = dict(context_mujoco_qpos=context[None], target_vel=np.array([speed], np.float32),
                      mode=np.array([mode], np.int64), movement_direction=np.array([movement], np.float32),
                      facing_direction=np.array([facing], np.float32), random_seed=np.array([1234], np.int64),
                      height=np.array([height], np.float32), has_specific_target=np.zeros((1, 1), np.int64),
                      specific_target_positions=np.zeros((1, 4, 3), np.float32),
                      specific_target_headings=np.zeros((1, 4), np.float32),
                      allowed_pred_num_tokens=np.array([[0]*10+[1]], np.int64))
        started = time.monotonic()
        raw, count = self.session.run(None, inputs)
        count = int(count.item())
        if not 4 <= count <= raw.shape[1] or not np.isfinite(raw[:, :count]).all():
            raise RuntimeError('Invalid SONIC planner output')
        frames = np.array([sample(raw[0, :count], i*30/50) for i in range(int(count*50/30))])
        # Cross-fade the old and newly generated reference, never the physical state.
        for i in range(min(8, len(frames))):
            old, w = sample(self.frames, start+i), (i+1)/8
            frames[i, :3] = (1-w)*old[:3]+w*frames[i, :3]
            frames[i, 7:] = (1-w)*old[7:]+w*frames[i, 7:]
            frames[i, 3:7] = slerp(old[3:7], frames[i, 3:7], w)
        if start > len(self.frames):
            raise RuntimeError('Planner reference underrun')
        self.frames = np.concatenate([self.frames[:start], frames])
        self.last_tick, self.command = tick, command
        self.records.append(dict(tick=tick, mode=mode, speed=speed, movement=list(movement),
                                 facing=list(facing), height=height, context=context.tolist(),
                                 output_frames=count, latency_s=time.monotonic()-started))

    def reference(self, tick, command, order):
        if command != self.command or tick-self.last_tick >= 50:
            self.replan(tick, command)
        indices = tick+np.arange(10)*5
        q = np.array([sample(self.frames, i) for i in indices])
        nxt = np.array([sample(self.frames, i+1) for i in indices])
        return q[:, 7:][:, order], (nxt[:, 7:]-q[:, 7:])[:, order]*50, q[:, 3:7]


class NativeSonic:
    def __init__(self, sonic, object_position=(2., .10, .80)):
        self.policy = SonicPolicy(sonic)
        self.xml = scene_xml(sonic, object_position)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        m = self.model
        m.opt.timestep = .002
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        m.opt.iterations = 80
        self.data = mujoco.MjData(m)
        d = self.data
        self.act = np.array([i for i in range(m.nu) if 'hand' not in m.actuator(i).name])
        self.hands = np.array([i for i in range(m.nu) if 'hand' in m.actuator(i).name])
        self.qa = m.jnt_qposadr[m.actuator_trnid[self.act, 0]]
        self.va = m.jnt_dofadr[m.actuator_trnid[self.act, 0]]
        self.hqa = m.jnt_qposadr[m.actuator_trnid[self.hands, 0]]
        self.hva = m.jnt_dofadr[m.actuator_trnid[self.hands, 0]]
        self.left = np.array([i for i, a in enumerate(self.hands) if m.actuator(a).name.startswith('left')])
        self.object_body = m.body('target_object').id
        self.object_geom = m.geom('target_geom').id
        self.site = m.site('left_grasp').id
        d.qpos[:3] = [0., 0., .79]
        d.qpos[3:7] = [1., 0., 0., 0.]
        d.qpos[self.qa] = self.policy.parameters['default_angles']
        mujoco.mj_forward(m, d)
        self.object_start = d.xpos[self.object_body].copy()
        self.planner = NativePlanner(sonic, np.r_[d.qpos[:7], d.qpos[self.qa]])
        self.tick = 0
        self.hand_closure = 0.
        self.closed_target = np.array([0., .8, 1.2, -1., -1.2, -1., -1.2])
        self.vr_bodies = [m.body(n).id for n in ('left_wrist_yaw_link', 'right_wrist_yaw_link', 'torso_link')]
        self.vr_offsets = np.array([[.18, -.025, 0.], [.18, .025, 0.], [0., 0., .35]])
        self.neutral_positions, self.neutral_quats = self.vr_world()
        self.neutral_positions -= d.qpos[:3]
        self.hand_goal = None
        self.hand_orientation = None
        self.last_targets = None

    def vr_world(self):
        d = self.data
        positions = np.array([d.xpos[b]+d.xmat[b].reshape(3, 3)@o
                              for b, o in zip(self.vr_bodies, self.vr_offsets)])
        return positions, d.xquat[self.vr_bodies].copy()

    def contacts(self):
        names = []
        for c in self.data.contact[:self.data.ncon]:
            if self.object_geom in (c.geom1, c.geom2) and c.dist <= 0:
                other = c.geom2 if c.geom1 == self.object_geom else c.geom1
                names.append(self.model.body(self.model.geom_bodyid[other]).name)
        return sorted(set(names))

    def step(self, command, hand_position=None, hand_quaternion=None, closure=0.):
        p, m, d = self.policy, self.model, self.data
        ref = self.planner.reference(self.tick, command, p.parameters['mujoco_to_isaaclab'])
        teleop = None
        if hand_position is not None:
            if self.hand_goal is None:
                self.hand_goal = d.site_xpos[self.site].copy()
                self.hand_orientation = d.xquat[self.vr_bodies[0]].copy()
            # Generic target slew limiting, independent of task/phase or object position.
            delta = np.asarray(hand_position)-self.hand_goal
            self.hand_goal += delta*min(1., .08*.02/max(np.linalg.norm(delta), 1e-9))
            self.hand_orientation = slerp(self.hand_orientation, hand_quaternion, .025)
            root_rotation = rotation(d.qpos[3:7])
            world_positions = self.neutral_positions@root_rotation.T+d.qpos[:3]
            world_positions[0] = self.hand_goal+rotation(self.hand_orientation)@np.array([.04, .015, 0.])
            local_positions = (world_positions-d.qpos[:3])@root_rotation
            local_quats = self.neutral_quats.copy()
            inverse = d.qpos[3:7].copy(); inverse[1:] *= -1
            mujoco.mju_mulQuat(local_quats[0], inverse, self.hand_orientation)
            teleop = local_positions, local_quats
        else:
            self.hand_goal = self.hand_orientation = None
        targets = p.infer(d.qpos[self.qa], d.qvel[self.va], d.qpos[3:7], d.qvel[3:6],
                          0, reference=ref, teleop=teleop)
        self.last_targets = targets.copy()
        self.hand_closure += float(np.clip(closure-self.hand_closure, -.02, .02))
        hand_targets = np.zeros(len(self.hands))
        hand_targets[self.left] = self.hand_closure*self.closed_target
        # No arm overwrite, no IK bias/gravity torque injection. All 29 targets are SONIC's.
        for _ in range(10):
            d.ctrl[self.act] = p.parameters['kps']*(targets-d.qpos[self.qa])-p.parameters['kds']*d.qvel[self.va]
            d.ctrl[self.hands] = 5*(hand_targets-d.qpos[self.hqa])-.15*d.qvel[self.hva]
            mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)
        self.tick += 1
        if not np.isfinite(d.qpos).all() or d.qpos[2] < .45:
            raise RuntimeError('Simulation stopped: invalid state or fall')
        return self.observe()

    def observe(self):
        d = self.data
        return dict(time=float(d.time), base=d.qpos[:3].tolist(),
                    base_quaternion_wxyz=d.qpos[3:7].tolist(), base_velocity=d.qvel[:3].tolist(),
                    object=d.xpos[self.object_body].tolist(), hand=d.site_xpos[self.site].tolist(),
                    hand_quaternion_wxyz=d.xquat[self.vr_bodies[0]].tolist(),
                    hand_target=None if self.hand_goal is None else self.hand_goal.tolist(),
                    closure=self.hand_closure, lift=float(d.xpos[self.object_body, 2]-self.object_start[2]),
                    contacts=self.contacts(), body_control='SONIC decoder: all 29 joints; no IK override')
