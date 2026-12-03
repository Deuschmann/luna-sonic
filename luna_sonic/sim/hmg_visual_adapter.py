"""RGB/encoder/IMU observation and generic short motions for the visual loop.

No RGB-D localization, object IDs, grasp scripts, or success labels enter here.
Hand targets stay active across hold/walk/manipulate to avoid encoder-mode flips.
"""
from dataclasses import replace
import math

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .hmg_ego_pick import CAMERA
from .hmg_sensor_state import SensorOdometry, sensor_slice
from .hmg_tasks import TaskDecision
from ..visual_control import CATALOG, Ticket


class RGBSensors:
    def __init__(self, robot):
        self.robot = robot
        self.odometry = SensorOdometry(robot, np.eye(3))
        # capture() of SensorOdometry (which uses depth) is deliberately not used.
        self.render_data = mujoco.MjData(robot.model)
        self.renderer = mujoco.Renderer(robot.model, width=640, height=480)
        self.state_kind = (mujoco.mjtState.mjSTATE_QPOS | mujoco.mjtState.mjSTATE_MOCAP_POS
                           | mujoco.mjtState.mjSTATE_MOCAP_QUAT)
        self.buffer = np.empty(mujoco.mj_stateSize(robot.model, self.state_kind))
        self.finger_q = {side: robot.model.jnt_qposadr[robot.model.actuator_trnid[h['act'], 0]]
                         for side, h in robot.hands.items()}
        self.forces = {side: sensor_slice(robot.model, f'gripper0_{side}_force_ee')
                       for side in robot.hands}

    def body(self):
        return self.odometry.body()

    def image(self):
        m, d = self.robot.model, self.robot.data
        mujoco.mj_getState(m, d, self.buffer, self.state_kind)
        mujoco.mj_setState(m, self.render_data, self.buffer, self.state_kind)
        mujoco.mj_forward(m, self.render_data)
        self.renderer.update_scene(self.render_data, camera=CAMERA,
                                   scene_option=self.robot.env.base_env.sim._render_context_offscreen.vopt)
        return self.renderer.render().copy()

    def observation(self, adapter):
        s, d = self.robot, self.robot.data
        body = self.body()
        yaw = Rotation.from_euler('z', body.heading)
        return dict(time_s=s.tick/50, base_estimate_m=body.base.tolist(),
                    attitude_estimate_wxyz=body.quaternion.tolist(),
                    angular_velocity_rad_s=body.angular_velocity.tolist(),
                    body_joint_positions_rad=d.qpos[s.qa].tolist(),
                    hands={side: dict(
                        wrist_relative_m=yaw.inv().apply(body.wrists[side]-body.base).tolist(),
                        finger_positions_rad=d.qpos[self.finger_q[side]].tolist(),
                        finger_command_error_rad=(d.ctrl[s.hands[side]['act']]-d.qpos[self.finger_q[side]]).tolist(),
                        wrist_force_sensor_n=d.sensordata[self.forces[side]].tolist(),
                        commanded_closure=adapter.closure[side],
                        tracking_error_m=adapter.errors()[side]) for side in ('left', 'right')},
                    estimation='Local foot kinematics and IMU; drift possible. RGB only; no depth or object truth.')

    def ticket(self, task_version, strategy_version):
        body = self.body()
        return Ticket(task_version, strategy_version, self.robot.tick/50, tuple(body.base), body.heading,
                      tuple(tuple(body.wrists[s]) for s in ('left', 'right')))

    def close(self):
        self.renderer.close()


class ShortMotionAdapter:
    def __init__(self, robot, sensors):
        self.robot, self.sensors = robot, sensors
        body = sensors.body()
        yaw = Rotation.from_euler('z', body.heading)
        self.positions = {s: yaw.inv().apply(body.wrists[s]-body.base) for s in ('left', 'right')}
        self.orientations = {s: yaw.inv()*Rotation.from_quat(body.wrist_quaternions[s], scalar_first=True)
                             for s in ('left', 'right')}
        self.closure = dict(left=0., right=0.)
        self.facing = body.heading
        self.direction = body.heading
        self.velocity = np.zeros(2)
        self.active = 'hold'
        self.until_tick = 0
        self.tracking_bad_ticks = 0
        self.peak_target_delta = 0.
        self.previous_targets = None
        self.nav_anchor = body.base.copy()
        self.nav_distance = 0.
        self.nav_name = None
        robot.planner.frames[:, :7] = np.r_[body.base, body.quaternion]

    def errors(self):
        body = self.sensors.body()
        yaw = Rotation.from_euler('z', body.heading)
        return {s: float(np.linalg.norm(body.base+yaw.apply(self.positions[s])-body.wrists[s]))
                for s in ('left', 'right')}

    def hold(self):
        self.velocity[:] = 0.
        self.active = 'hold'

    def start(self, name):
        primitive = CATALOG[name]
        sides = ('left', 'right') if primitive.side == 'both' else (primitive.side,)
        if primitive.kind == 'hand':
            proposed = {s: self.positions[s].copy() for s in sides}
            for s, p in proposed.items():
                p[primitive.axis] += primitive.amount
                # Generic conservative body-relative envelope; not a collision planner.
                if not (-.15 <= p[0] <= .65 and abs(p[1]) <= .65 and -.60 <= p[2] <= .60
                        and np.linalg.norm(p) <= .80):
                    self.hold()
                    return 'outside_workspace'
            self.positions.update(proposed)
        elif primitive.kind == 'rotation':
            vector = np.zeros(3); vector[primitive.axis] = primitive.amount
            for s in sides:
                self.orientations[s] = Rotation.from_rotvec(vector)*self.orientations[s]
        elif primitive.kind == 'fingers':
            for s in sides:
                self.closure[s] = float(np.clip(self.closure[s]+primitive.amount, 0., 1.))
        self.hold()
        if primitive.kind == 'base':
            if self.nav_name != name:
                self.nav_anchor = self.sensors.body().base.copy()
                self.nav_distance = 0.
                self.nav_name = name
            self.velocity[primitive.axis] = primitive.amount
            self.direction = math.remainder(self.sensors.body().heading+
                                            math.atan2(self.velocity[1], self.velocity[0]), 2*math.pi)
        elif primitive.kind == 'turn':
            self.facing = math.remainder(self.sensors.body().heading+primitive.amount, 2*math.pi)
        self.active, self.until_tick = name, self.robot.tick+round(primitive.seconds*50)
        return 'accepted'

    def tick(self):
        if self.robot.tick >= self.until_tick:
            self.hold()
        body = self.sensors.body()
        yaw = Rotation.from_euler('z', body.heading)
        speed = float(np.linalg.norm(self.velocity))
        command = replace(TaskDecision.idle(), mode='walk' if speed else 'idle', speed=speed,
                          facing_yaw=self.facing, movement_yaw=self.direction)
        values = {}
        for s in ('left', 'right'):
            values[s+'_grasp_position'] = (body.base+yaw.apply(self.positions[s])).tolist()
            values[s+'_wrist_quaternion'] = (yaw*self.orientations[s]).as_quat(scalar_first=True).tolist()
            values[s+'_hand_closure'] = self.closure[s]
        self.robot.advance(replace(command, **values), measured_body=body)
        targets = self.robot.last_targets.copy()
        delta = 0. if self.previous_targets is None else float(np.max(np.abs(targets-self.previous_targets)))
        self.previous_targets = targets
        self.peak_target_delta = max(self.peak_target_delta, delta)
        if speed:
            self.nav_distance += speed*.02
            if self.nav_distance >= .24:
                current = self.sensors.body().base.copy()
                stalled = np.linalg.norm(current[:2]-self.nav_anchor[:2]) < .03
                self.nav_anchor, self.nav_distance = current, 0.
                if stalled:
                    self.hold()
                    return 'movement_stalled'
        error = max(self.errors().values())
        self.tracking_bad_ticks = self.tracking_bad_ticks+1 if error > .18 else 0
        if self.tracking_bad_ticks >= 25:
            # Stop accumulating unreachable offsets. Preserve finger commands.
            body = self.sensors.body()
            yaw = Rotation.from_euler('z', body.heading)
            self.positions = {s: yaw.inv().apply(body.wrists[s]-body.base) for s in ('left', 'right')}
            self.tracking_bad_ticks = 0
            self.hold()
            return 'tracking_stalled'
        return None
