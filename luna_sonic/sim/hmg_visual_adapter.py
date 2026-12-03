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
from .hmg_rgb_target import DrillLandmark
from .hmg_sensor_state import SensorOdometry, sensor_slice
from .hmg_tasks import TaskDecision
from ..visual_control import CATALOG, Ticket, changes_finger_closure


class RGBSensors:
    def __init__(self, robot, track_drill=False):
        self.robot = robot
        self.odometry = SensorOdometry(robot, np.eye(3))
        # capture() of SensorOdometry (which uses depth) is deliberately not used.
        self.render_data = mujoco.MjData(robot.model)
        self.renderer = mujoco.Renderer(robot.model, width=640, height=480)
        self.image_tick = -1
        self.last_image = None
        self.landmark = DrillLandmark() if track_drill else None
        if self.landmark is not None:
            from .hmg_ego_pick import get_camera_intrinsic_matrix
            self.inverse_intrinsics = np.linalg.inv(get_camera_intrinsic_matrix(robot.env.base_env.sim, CAMERA, 480, 640))
        self.state_kind = (mujoco.mjtState.mjSTATE_QPOS | mujoco.mjtState.mjSTATE_MOCAP_POS
                           | mujoco.mjtState.mjSTATE_MOCAP_QUAT)
        self.buffer = np.empty(mujoco.mj_stateSize(robot.model, self.state_kind))
        self.finger_q = {side: robot.model.jnt_qposadr[robot.model.actuator_trnid[h['act'], 0]]
                         for side, h in robot.hands.items()}
        self.forces = {side: sensor_slice(robot.model, f'gripper0_{side}_force_ee')
                       for side in robot.hands}

    def body(self):
        return self.odometry.body()

    def camera_pose(self):
        odom = self.odometry
        odom.update_kinematics()
        camera = odom.camera
        return (odom.position+odom.kinematics.cam_xpos[camera],
                odom.kinematics.cam_xmat[camera].reshape(3, 3) @ np.diag([1., -1., -1.]))

    def image(self):
        if self.robot.tick == self.image_tick:
            return self.last_image
        m, d = self.robot.model, self.robot.data
        mujoco.mj_getState(m, d, self.buffer, self.state_kind)
        mujoco.mj_setState(m, self.render_data, self.buffer, self.state_kind)
        mujoco.mj_forward(m, self.render_data)
        self.renderer.update_scene(self.render_data, camera=CAMERA,
                                   scene_option=self.robot.env.base_env.sim._render_context_offscreen.vopt)
        rgb = self.renderer.render().copy()
        if self.landmark is not None:
            self.landmark.update(rgb, *self.camera_pose(), self.inverse_intrinsics, self.robot.tick)
        self.image_tick = self.robot.tick
        self.last_image = rgb
        return rgb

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
    def __init__(self, robot, sensors, *, validate_calibration=False, stabilize_reach=False,
                 grasp_feedback=False):
        self.robot, self.sensors = robot, sensors
        self.validate_calibration = validate_calibration
        self.stabilize_reach = stabilize_reach
        self.grasp_feedback = grasp_feedback
        self.opposition_ticks = 0
        self.opposition_missing_ticks = 0
        self.lifting_with_feedback = False
        self.grip_interrupted = False
        self.reseat_until_tick = None
        self.lift_origin_z = None
        self.lift_origin_wrist_z = None
        self.wrist_bias = np.zeros(3)
        self.last_walk_tick = None
        self.approach_stop = None
        self.reach_error = None
        self.reach_low_windows = 0
        body = sensors.body()
        yaw = Rotation.from_euler('z', body.heading)
        self.positions = {s: yaw.inv().apply(body.wrists[s]-body.base) for s in ('left', 'right')}
        self.orientations = {s: yaw.inv()*Rotation.from_quat(body.wrist_quaternions[s], scalar_first=True)
                             for s in ('left', 'right')}
        self.closure = dict(left=0., right=0.)
        self.anchors = dict(left=None, right=None)
        self.grip_height = dict(left=None, right=None)
        self.grip_tick = dict(left=None, right=None)
        self.grip_pixel = dict(left=None, right=None)
        self.grip_attempt = dict(left=0, right=0)
        self.clearance_reached = dict(left=False, right=False)
        self.initial_base = body.base.copy()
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
        self.nav_low_windows = 0
        self.nav_note = None
        robot.planner.frames[:, :7] = np.r_[body.base, body.quaternion]

    def errors(self):
        body = self.sensors.body()
        yaw = Rotation.from_euler('z', body.heading)
        return {s: float(np.linalg.norm(self.goal(s, body, yaw)-body.wrists[s]))
                for s in ('left', 'right')}

    def goal(self, side, body, yaw):
        return self.anchors[side] if self.anchors[side] is not None else body.base+yaw.apply(self.positions[side])

    def digit_residuals(self, side):
        robot = self.robot
        indices = [2, 4, 6]
        command = robot.data.ctrl[robot.hands[side]['act']]
        position = robot.data.qpos[self.sensors.finger_q[side]]
        return np.maximum(0., ((command-position)*np.sign(command))[indices])

    def closing_resistance(self, side):
        return float(np.max(self.digit_residuals(side)))

    def drill_opposition(self, side):
        thumb, index, _ = self.digit_residuals(side)
        return bool(thumb >= .12 and index >= .09)

    def right_wrist_rotation_error(self, body, yaw):
        actual = Rotation.from_quat(body.wrist_quaternions['right'], scalar_first=True)
        desired = yaw*self.orientations['right']
        return (yaw.inv()*(desired*actual.inv())*yaw).as_rotvec()

    def visual_context(self):
        tracker = self.sensors.landmark
        if tracker is None:
            return {}, {}
        body = self.sensors.body()
        yaw = Rotation.from_euler('z', body.heading)
        target = tracker.estimate
        rel = None if target is None else yaw.inv().apply(target-body.base)
        seen = tracker.update_tick is not None and self.robot.tick-tracker.update_tick <= 80
        evidence = {'target_visible': tracker.pixel is not None, 'recent_visual_support': seen,
                    'target_relative_m': rel.tolist() if rel is not None else None,
                    'calibrated_grasp_hand': 'right'}
        actions = {}
        reaching = self.anchors['right'] is not None
        stalled_reach = self.reach_low_windows >= 2
        walk_settled = (not self.stabilize_reach or self.last_walk_tick is None
                        or self.robot.tick-self.last_walk_tick >= 20)
        stance_locked = bool(self.stabilize_reach and reaching and rel is not None
                             and .31 < rel[0] < .59 and abs(rel[1]+.08) < .18 and not stalled_reach)
        if rel is not None and seen and rel[0] > .36:
            # Keep the target to the right of center for the right-hand work envelope.
            displacement = np.array([rel[0]-(.45 if self.validate_calibration else .43), rel[1]+.08])
            if rel[0] > .64:
                displacement[1] *= .4
            stand_off = .52 if self.validate_calibration else (.53 if reaching else .48)
            lateral_limit = .12 if self.validate_calibration else .14
            if self.stabilize_reach and stalled_reach:
                stand_off = .50
            if (not stance_locked and (rel[0] > stand_off or abs(displacement[1]) > lateral_limit)
                    and not any(self.closure.values())):
                if not self.validate_calibration and rel[0] < .64 and abs(displacement[1]) < .08:
                    displacement[1] = 0.
                actions['approach_visible_target'] = displacement
        elif target is None and tracker.pixel is not None and np.linalg.norm(body.base-self.initial_base) < .96:
            if abs(tracker.pixel[0]-320) < 125:
                # A translation gives the monocular tracker its first usable baseline.
                actions['approach_visible_target'] = np.array([.24, 0.])
        if rel is None:
            return evidence, actions
        reach_limit = .57 if self.validate_calibration else (.53 if reaching else .49)
        recover_stance = stalled_reach and 'approach_visible_target' in actions
        if self.stabilize_reach:
            reach_limit = .52
        for side, sign in (('right', 1.),):
            wrist = body.wrists[side]
            # The motion-validated grasp starts behind the visual handle landmark.
            # Use the sensor-relative offset and keep the wrist stationary during closure.
            hand_to_handle = [.130, sign*.058, -.085] if self.stabilize_reach else [.102, sign*.055, -.077]
            contact = target-yaw.apply(hand_to_handle)
            # Search a small handle neighborhood only after sensor-confirmed loss.
            offsets = ([0., 0., 0.], [-.017, 0., -.032], [.016, .012, -.028], [0., -.016, .005])
            if self.grasp_feedback:
                offsets = ([0., 0., 0.], [0., -.015, .012], [.012, .013, -.010], [-.012, .015, .012])
            contact += yaw.apply(offsets[self.grip_attempt[side]])
            error = float(np.linalg.norm(contact-wrist))
            reached = self.grip_height[side]
            evidence[side+'_alignment_error_m'] = error
            orientation_ready = True
            if self.stabilize_reach:
                angles = np.abs(self.right_wrist_rotation_error(body, yaw))
                evidence[side+'_orientation_error_deg'] = np.rad2deg(angles).tolist()
                evidence['stance_locked'] = stance_locked
                evidence['reach_low_progress_windows'] = self.reach_low_windows
                orientation_ready = bool(np.all(angles < [.25, .16, .25]))
            if reached is not None and self.closure[side] >= .8:
                if self.grasp_feedback and self.lift_origin_wrist_z is not None:
                    reached = self.lift_origin_wrist_z
                lifted = max(0., wrist[2]-reached)
                evidence[side+'_wrist_rise_m'] = lifted
                resistance = self.closing_resistance(side)
                evidence[side+'_closing_resistance_rad'] = resistance
                grip_age = self.robot.tick-self.grip_tick[side]
                # An unloaded finger can still lag by 0.29 rad while the servo ramps closed.
                # Inspect resistance after the measured unloaded settling period.
                ready_tick = 65 if self.stabilize_reach else 42
                retry_tick = 65 if self.stabilize_reach else 60
                confirmed = resistance > .12
                if self.grasp_feedback:
                    confirmed = self.opposition_ticks >= 5 and not self.grip_interrupted
                    retry_tick = 125
                    if self.reseat_until_tick is not None and self.robot.tick < self.reseat_until_tick:
                        confirmed = False
                    evidence[side+'_digit_residual_rad'] = dict(zip(('thumb', 'index', 'middle'),
                                                                   self.digit_residuals(side).tolist()))
                    evidence[side+'_opposition_ticks'] = self.opposition_ticks
                    evidence[side+'_grip_interrupted'] = self.grip_interrupted
                    evidence[side+'_reseat_in_progress'] = (self.reseat_until_tick is not None
                                                            and self.robot.tick < self.reseat_until_tick)
                baseline = self.grip_pixel[side]
                image_rise = None
                if baseline is not None and tracker.pixel is not None:
                    image_rise = float(baseline[1]-tracker.pixel[1])
                    evidence[side+'_upward_image_motion_px'] = image_rise
                if confirmed and grip_age >= ready_tick:
                    height = self.anchors[side][2]
                    if self.grasp_feedback:
                        origin = height if self.lift_origin_z is None else self.lift_origin_z
                        remaining = origin+.12-height
                        evidence[side+'_lift_budget_remaining_m'] = max(0., remaining)
                        if remaining > .002:
                            actions[side+'_hand_raise'] = self.anchors[side]+[0., 0., min(.06, remaining)]
                    elif height-reached < .175:
                        actions[side+'_hand_raise'] = self.anchors[side]+[0., 0., .06]
                elif grip_age >= retry_tick:
                    evidence[side+'_grip_unconfirmed'] = True
                    # A low residual stops motion. Reopening after a lift also needs
                    # visual evidence that the object is back near its original height.
                    retain = (self.grasp_feedback and self.grip_interrupted and self.lift_origin_z is not None
                              and (image_rise is None or image_rise > 12.))
                    if retain:
                        evidence[side+'_hold_for_retention_check'] = True
                    elif self.grip_attempt[side] < len(offsets)-1:
                        actions[side+'_fingers_retry'] = contact
            elif (seen and walk_settled and not recover_stance
                  and (stance_locked or (.31 < rel[0] < reach_limit and abs(rel[1]+sign*.08) < .15))
                  and not any(self.closure.values())):
                if not self.clearance_reached[side] and wrist[2] < contact[2]+.075:
                    actions[side+'_hand_clearance'] = np.r_[wrist[:2], contact[2]+.11]
                elif error > .036 or not orientation_ready:
                    actions[side+'_hand_align'] = contact
                else:
                    actions[side+'_fingers_grip'] = contact
        return evidence, actions

    def hold(self):
        self.velocity[:] = 0.
        self.active = 'hold'

    def start(self, name):
        primitive = CATALOG[name]
        body = self.sensors.body()
        yaw = Rotation.from_euler('z', body.heading)
        sides = ('left', 'right') if primitive.side == 'both' else (primitive.side,)
        grounded = None
        if primitive.kind.startswith('rgb_'):
            grounded = self.visual_context()[1].get(name)
            if grounded is None:
                return 'visual_precondition_changed'
        if primitive.kind == 'hand':
            proposed = {s: yaw.inv().apply(self.goal(s, body, yaw)-body.base) for s in sides}
            for s, p in proposed.items():
                p[primitive.axis] += primitive.amount
                # Generic conservative body-relative envelope; not a collision planner.
                if not (-.15 <= p[0] <= .65 and abs(p[1]) <= .65 and -.60 <= p[2] <= .60
                        and np.linalg.norm(p) <= .80):
                    self.hold()
                    return 'outside_workspace'
            self.positions.update(proposed)
            for s in sides:
                self.anchors[s] = None
        elif primitive.kind == 'rotation':
            vector = np.zeros(3); vector[primitive.axis] = primitive.amount
            for s in sides:
                self.orientations[s] = Rotation.from_rotvec(vector)*self.orientations[s]
        elif primitive.kind == 'fingers':
            if not changes_finger_closure(primitive, self.closure):
                return 'finger_precondition_changed'
            for s in sides:
                self.closure[s] = float(np.clip(self.closure[s]+primitive.amount, 0., 1.))
                if self.closure[s] < .8:
                    self.grip_height[s] = None
        elif primitive.kind == 'rgb_retry':
            side = primitive.side
            self.closure[side] = 0.
            self.grip_height[side] = None
            self.grip_attempt[side] += 1
            self.lifting_with_feedback = False
            self.grip_interrupted = False
        elif primitive.kind in ('rgb_reach', 'rgb_grip', 'rgb_raise'):
            side = primitive.side
            if primitive.kind == 'rgb_reach':
                wrist = body.wrists[side]
                delta = grounded-wrist
                self.anchors[side] = wrist+delta*min(1., .105/max(np.linalg.norm(delta), 1e-9))
                self.orientations[side] = Rotation.identity()
                if name.endswith('_align'):
                    self.clearance_reached[side] = True
                    if self.stabilize_reach:
                        distance = float(np.linalg.norm(delta))
                        slow = self.reach_error is not None and distance > .045 and self.reach_error-distance < .012
                        self.reach_low_windows = self.reach_low_windows+1 if slow else 0
                        self.reach_error = distance
            else:
                previous_height = self.anchors[side][2] if self.anchors[side] is not None else None
                self.anchors[side] = grounded
                if primitive.kind == 'rgb_grip':
                    if self.stabilize_reach:
                        self.anchors[side] = body.wrists[side].copy()
                    if self.grasp_feedback:
                        # Seat the grip during the closing ramp, after the open hand is aligned.
                        self.anchors[side] += yaw.apply([-.015, .026, -.042])
                    self.closure[side] = 1.
                    self.grip_height[side] = body.wrists[side][2]
                    self.grip_tick[side] = self.robot.tick
                    self.opposition_ticks = 0
                    self.opposition_missing_ticks = 0
                    self.grip_interrupted = False
                    self.reseat_until_tick = None
                    self.lift_origin_z = None
                    self.lift_origin_wrist_z = None
                    pixel = self.sensors.landmark.pixel
                    self.grip_pixel[side] = pixel.copy() if pixel is not None else None
                elif self.grasp_feedback:
                    if self.lift_origin_z is None:
                        self.lift_origin_z = previous_height
                        self.lift_origin_wrist_z = float(body.wrists[side][2])
                    self.lifting_with_feedback = True
        self.hold()
        if primitive.kind in ('base', 'rgb_approach'):
            self.wrist_bias[:] = 0.
            self.reach_error = None
            self.reach_low_windows = 0
            for s in self.anchors:
                self.positions[s] = yaw.inv().apply(self.goal(s, body, yaw)-body.base)
                self.anchors[s] = None
                self.grip_height[s] = None
                self.clearance_reached[s] = False
            if self.nav_name != name:
                self.nav_anchor = self.sensors.body().base.copy()
                self.nav_distance = 0.
                self.nav_low_windows = 0
                self.nav_note = None
                self.nav_name = name
            if grounded is None:
                self.velocity[primitive.axis] = primitive.amount
            else:
                self.velocity = grounded*(.24/np.linalg.norm(grounded))
            self.direction = math.remainder(self.sensors.body().heading+
                                            math.atan2(self.velocity[1], self.velocity[0]), 2*math.pi)
            if self.stabilize_reach and grounded is not None and np.linalg.norm(grounded) < .20:
                if self.approach_stop is None:
                    self.approach_stop = (body.base[:2].copy(),
                                          np.array([math.cos(self.direction), math.sin(self.direction)]),
                                          float(np.clip(np.linalg.norm(grounded), .07, .13)))
            else:
                self.approach_stop = None
        elif primitive.kind == 'turn':
            self.facing = math.remainder(self.sensors.body().heading+primitive.amount, 2*math.pi)
        self.active, self.until_tick = name, self.robot.tick+round(primitive.seconds*50)
        return 'accepted'

    def tick(self):
        if self.robot.tick >= self.until_tick:
            self.hold()
        body = self.sensors.body()
        if self.active == 'approach_visible_target' and self.approach_stop is not None:
            origin, direction, distance = self.approach_stop
            if float((body.base[:2]-origin) @ direction) >= distance:
                self.hold()
                self.until_tick = self.robot.tick
        if self.active != 'approach_visible_target':
            self.approach_stop = None
        yaw = Rotation.from_euler('z', body.heading)
        speed = float(np.linalg.norm(self.velocity))
        if speed:
            self.last_walk_tick = self.robot.tick
        command = replace(TaskDecision.idle(), mode='walk' if speed else 'idle', speed=speed,
                          facing_yaw=self.facing, movement_yaw=self.direction)
        if self.stabilize_reach and self.anchors['right'] is not None and self.closure['right'] == 0.:
            error = self.right_wrist_rotation_error(body, yaw)
            self.wrist_bias = np.clip(self.wrist_bias+.02*error, -.35, .35)
        values = {}
        for s in ('left', 'right'):
            values[s+'_grasp_position'] = self.goal(s, body, yaw).tolist()
            orientation = self.orientations[s]
            if self.stabilize_reach and s == 'right' and self.anchors[s] is not None:
                orientation = Rotation.from_rotvec(self.wrist_bias)*orientation
            values[s+'_wrist_quaternion'] = (yaw*orientation).as_quat(scalar_first=True).tolist()
            values[s+'_hand_closure'] = self.closure[s]
        self.robot.advance(replace(command, **values), measured_body=body)
        targets = self.robot.last_targets.copy()
        delta = 0. if self.previous_targets is None else float(np.max(np.abs(targets-self.previous_targets)))
        self.previous_targets = targets
        self.peak_target_delta = max(self.peak_target_delta, delta)
        if self.grasp_feedback and self.grip_tick['right'] is not None and self.closure['right'] >= .8:
            grip_age = self.robot.tick-self.grip_tick['right']
            mature = grip_age >= 65
            supported = mature and self.drill_opposition('right')
            self.opposition_ticks = self.opposition_ticks+1 if supported else 0
            self.opposition_missing_ticks = 0 if supported else self.opposition_missing_ticks+1
            if self.lifting_with_feedback and self.opposition_missing_ticks >= 5:
                goal = self.robot.hands['right']['goal']
                if goal is not None:
                    self.anchors['right'] = goal.copy()
                self.lifting_with_feedback = False
                self.grip_interrupted = True
                self.hold()
                return 'grip_support_lost'
            if (grip_age >= 85 and self.anchors['right'] is not None and self.reseat_until_tick is None
                    and not supported and not self.lifting_with_feedback and not self.grip_interrupted):
                thumb, index, middle = self.digit_residuals('right')
                if thumb >= .12 and index < .09 and middle >= .12:
                    # A bounded local adjustment for the calibrated drill grip.
                    self.anchors['right'] += yaw.apply([-.008, .012, -.018])
                    self.reseat_until_tick = self.robot.tick+35
                    return 'grip_reseat_started'
        if speed:
            self.nav_distance += speed*.02
            if self.nav_distance >= .24-1e-9:
                current = self.sensors.body().base.copy()
                distance = float((current[:2]-self.nav_anchor[:2]) @
                                 [math.cos(self.direction), math.sin(self.direction)])
                self.nav_low_windows = self.nav_low_windows+1 if distance < .03 else 0
                self.nav_note = {'commanded_m': self.nav_distance, 'estimated_forward_m': distance,
                                 'low_progress_windows': self.nav_low_windows}
                self.nav_anchor, self.nav_distance = current, 0.
                if self.nav_low_windows >= 2:
                    self.hold()
                    self.nav_name = None
                    return 'movement_stalled'
        error = max(self.errors().values())
        self.tracking_bad_ticks = self.tracking_bad_ticks+1 if error > .18 else 0
        if self.tracking_bad_ticks >= 25:
            # Stop accumulating unreachable offsets. Preserve finger commands.
            body = self.sensors.body()
            yaw = Rotation.from_euler('z', body.heading)
            self.positions = {s: yaw.inv().apply(body.wrists[s]-body.base) for s in ('left', 'right')}
            self.anchors = dict(left=None, right=None)
            self.grip_height = dict(left=None, right=None)
            self.tracking_bad_ticks = 0
            self.hold()
            return 'tracking_stalled'
        return None
