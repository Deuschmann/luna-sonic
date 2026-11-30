"""MuJoCo rigid-body grasping, joint servo control and damped-least-squares IK."""
from dataclasses import asdict
import math
import numpy as np
import mujoco

from .scene import SceneConfig, make_xml


class ArmSimulation:
    def __init__(self, config: SceneConfig = SceneConfig()):
        self.config = config
        self.xml = make_xml(config)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.ik_data = mujoco.MjData(self.model)
        self.tcp_id = self.model.site('tcp').id
        self.object_id = self.model.body('object').id
        self.object_geom = self.model.geom('object_geom').id
        self.finger_geoms = [self.model.geom(n).id for n in ('finger_l_pad', 'finger_r_pad')]
        self.downward = np.diag([-1., 1., -1.])
        self.callback = None
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:6] = [0., -1.0, 1.2, 0., 1.37, 0.]
        self.data.qpos[6:8] = 0.04
        mujoco.mj_forward(self.model, self.data)
        self.data.qpos[:6] = self.solve_ik([.32, 0., self.config.table_height + .28])
        self.data.ctrl[:8] = self.data.qpos[:8]
        mujoco.mj_forward(self.model, self.data)
        self.initial_object_z = float(self.data.xpos[self.object_id, 2])
        return self.observe()

    def contacts(self):
        result = [False, False]
        for contact in self.data.contact[:self.data.ncon]:
            pair = {int(contact.geom1), int(contact.geom2)}
            for i, finger in enumerate(self.finger_geoms):
                if pair == {finger, self.object_geom} and contact.dist <= 0:
                    result[i] = True
        return result

    def observe(self):
        return {'sim_time_s': float(self.data.time),
                'tcp_position': self.data.site_xpos[self.tcp_id].tolist(),
                'object_position': self.data.xpos[self.object_id].tolist(),
                'joint_positions': self.data.qpos[:6].tolist(),
                'gripper_opening_m': float(sum(self.data.qpos[6:8])),
                'finger_contacts': self.contacts(),
                'lift_m': float(self.data.xpos[self.object_id, 2] - self.initial_object_z)}

    def solve_ik(self, position, seed=None):
        position = np.asarray(position, dtype=float)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError('tcp target must contain three finite coordinates')
        work = self.ik_data
        work.qpos[:] = self.data.qpos
        if seed is not None:
            work.qpos[:6] = seed
        jacp, jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        for _ in range(350):
            mujoco.mj_forward(self.model, work)
            rotation = work.site_xmat[self.tcp_id].reshape(3, 3)
            ep = position - work.site_xpos[self.tcp_id]
            er = sum(np.cross(rotation[:, i], self.downward[:, i]) for i in range(3)) * .5
            if np.linalg.norm(ep) < 0.0005 and np.linalg.norm(rotation-self.downward) < 0.01:
                return work.qpos[:6].copy()
            mujoco.mj_jacSite(self.model, work, jacp, jacr, self.tcp_id)
            j = np.vstack([jacp[:, :6], .4 * jacr[:, :6]])
            error = np.concatenate([ep, .4 * er])
            dq = j.T @ np.linalg.solve(j @ j.T + .0025 * np.eye(6), error)
            dq *= min(1., .15 / max(np.max(np.abs(dq)), 1e-9))
            work.qpos[:6] = np.clip(work.qpos[:6] + dq,
                                      self.model.jnt_range[:6, 0] + .01,
                                      self.model.jnt_range[:6, 1] - .01)
        raise ValueError(f'target unreachable: position error {np.linalg.norm(ep):.4f} m')

    def advance(self, seconds, callback=None):
        if not math.isfinite(seconds) or not 0 < seconds <= 5:
            raise ValueError('duration must be in (0, 5] seconds')
        for _ in range(math.ceil(seconds / self.config.timestep)):
            mujoco.mj_step(self.model, self.data)
            if not np.isfinite(self.data.qpos).all():
                raise RuntimeError('non-finite simulation state')
            if callback is not None:
                callback(self)
        return self.observe()

    def move(self, target, duration=1.5, opening=0.08, callback=None):
        if not math.isfinite(opening) or not 0 <= opening <= .09:
            raise ValueError('gripper opening must be in [0, .09] metres')
        if not math.isfinite(duration) or not .05 <= duration <= 5:
            raise ValueError('duration must be in [.05, 5] seconds')
        goal = self.solve_ik(target)
        start = self.data.ctrl[:6].copy()
        self.data.ctrl[6:8] = opening / 2
        steps = math.ceil(duration / self.config.timestep)
        for i in range(steps):
            u = (i+1) / steps
            ease = u*u*(3-2*u)
            self.data.ctrl[:6] = start + (goal-start)*ease
            mujoco.mj_step(self.model, self.data)
            if callback is not None:
                callback(self)
        return self.observe()

    def grasp(self, callback=None, close_gripper=True):
        """Scripted task controller; no API call or SONIC model inference.

        Only joint position actuators are commanded after reset. The object has
        a free joint and moves exclusively through contact/friction and gravity.
        """
        phases = []
        def record(name):
            phases.append({'phase': name, **self.observe()})
        self.advance(.4, callback)
        position = self.data.xpos[self.object_id].copy()
        hover = position + [0, 0, .16]
        self.move(hover, 2., .08, callback); record('approach')
        self.move(position + [0, 0, .003], 1.6, .08, callback); record('descend')
        self.data.ctrl[6:8] = 0 if close_gripper else .04
        self.advance(.8, callback); record('close')
        target = position + [0, 0, self.config.lift_height]
        self.move(target, 2., 0 if close_gripper else .08, callback); record('lift')
        held = []
        def hold_sample(sim):
            obs = sim.observe()
            held.append(obs['lift_m'] >= .08 and all(obs['finger_contacts']))
            if callback is not None: callback(sim)
        self.advance(1., hold_sample); record('hold')
        fraction = sum(held)/len(held)
        return {'success': fraction >= .95, 'held_fraction': fraction,
                'required_lift_m': .08, 'required_hold_s': 1.,
                'controller': 'scripted_joint_servo_ik',
                'backend': 'mujoco_simplified_six_axis_arm',
                'scene': asdict(self.config), 'phases': phases,
                'final_observation': self.observe()}
