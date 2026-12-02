"""Robot-local state from encoders, attitude, foot kinematics and head RGB-D."""

from dataclasses import dataclass, replace
import math

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .hmg_ego_pick import CAMERA, PickFrame


@dataclass(frozen=True)
class MeasuredBody:
    base: np.ndarray
    quaternion: np.ndarray
    angular_velocity: np.ndarray
    wrists: dict
    wrist_quaternions: dict

    @property
    def heading(self):
        forward = Rotation.from_quat(self.quaternion, scalar_first=True).as_matrix()[:, 0]
        return math.atan2(forward[1], forward[0])


def rgbd_points(frame, pixels):
    u, v = np.rint(pixels).astype(int).T
    h, w = frame.depth.shape
    depth = frame.depth[v.clip(0, h-1), u.clip(0, w-1)]
    k = frame.intrinsics
    return np.column_stack(((u-k[0, 2])/k[0, 0], (v-k[1, 2])/k[1, 1], np.ones(len(u))))*depth[:, None]


def sensor_slice(model, name):
    i = model.sensor(name).id
    return slice(model.sensor_adr[i], model.sensor_adr[i]+model.sensor_dim[i])


def camera_translation(reference, frame, carrying=False):
    """Estimate the camera displacement using static RGB-D correspondences and attitude."""
    previous = cv2.cvtColor(reference.rgb, cv2.COLOR_RGB2GRAY)
    current = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)
    near = 1.4 if carrying else .75
    mask = ((reference.depth > near) & (reference.depth < 7.)).astype(np.uint8)*255
    if carrying:
        mask[:, int(.22*mask.shape[1]):int(.78*mask.shape[1])] = 0
    mask[int(.88*len(mask)):] = 0
    corners = cv2.goodFeaturesToTrack(previous, maxCorners=140, qualityLevel=.006, minDistance=11, mask=mask)
    if corners is None or len(corners) < 12:
        return None

    xyz = rgbd_points(reference, corners.reshape(-1, 2))
    previous_pose, current_pose = reference.camera_pose, frame.camera_pose
    difference = current_pose[:3, 3]-previous_pose[:3, 3]
    predicted = (xyz @ previous_pose[:3, :3].T-difference) @ current_pose[:3, :3]
    projected = predicted @ frame.intrinsics.T
    predicted_pixels = np.ascontiguousarray((projected[:, :2]/projected[:, 2:]).reshape(-1, 1, 2), dtype=np.float32)
    options = dict(winSize=(23, 23), maxLevel=3, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    points, ok, _ = cv2.calcOpticalFlowPyrLK(previous, current, corners, predicted_pixels, **options)
    back, back_ok, _ = cv2.calcOpticalFlowPyrLK(current, previous, points, corners.copy(), **options)
    end = points.reshape(-1, 2)
    h, w = mask.shape
    tracked = (ok.ravel().astype(bool) & back_ok.ravel().astype(bool)
               & (np.linalg.norm(back.reshape(-1, 2)-corners.reshape(-1, 2), axis=1) < 1.5)
               & np.all((end >= 2) & (end <= [w-3, h-3]), axis=1))
    next_xyz = rgbd_points(frame, end[tracked])
    motion = xyz[tracked] @ previous_pose[:3, :3].T-next_xyz @ current_pose[:3, :3].T
    tolerance = .065 if carrying else .23
    reasonable = np.all(np.isfinite(motion), axis=1) & (np.linalg.norm(motion-difference, axis=1) < tolerance)
    motion = motion[reasonable]
    if len(motion) < 12:
        return None
    center = np.median(motion, axis=0)
    inliers = np.linalg.norm(motion-center, axis=1) < .035
    if inliers.sum() < max(10, len(motion)*.45):
        return None
    return np.median(motion[inliers], axis=0)


class SensorOdometry:
    def __init__(self, robot, intrinsics):
        self.robot = robot
        self.intrinsics = intrinsics
        self.kinematics = mujoco.MjData(robot.model)
        self.kinematics.qpos[:3] = 0.
        self.camera = robot.model.camera(CAMERA).id
        imu = 'robot0_imu-pelvis-'
        self.gyro = sensor_slice(robot.model, imu+'angular-velocity')
        self.accelerometer = sensor_slice(robot.model, imu+'linear-acceleration')
        self.attitude = Rotation.identity()
        self.feet = [robot.model.body(f'robot0_{side}_ankle_roll_link').id for side in ('left','right')]
        self.tick = -1
        self.frame_tick = -1
        self.reference = None
        self.visual_updates = 0
        self.visual_misses = 0
        self.position = np.zeros(3)

    def update_kinematics(self):
        if self.tick == self.robot.tick:
            return
        robot, fk = self.robot, self.kinematics
        gyro = robot.data.sensordata[self.gyro].copy()
        acceleration = robot.data.sensordata[self.accelerometer]
        magnitude = np.linalg.norm(acceleration)
        if self.tick >= 0:
            self.attitude *= Rotation.from_rotvec(gyro*(robot.tick-self.tick)/50)
        if abs(magnitude-9.81) < .7 and np.linalg.norm(gyro) < 1.:
            up = np.array([0., 0., 1.])
            correction = np.cross(self.attitude.apply(acceleration/magnitude), up)
            self.attitude = Rotation.from_rotvec(.018*correction)*self.attitude
        self.angular_velocity = gyro
        # Translation starts at a local origin. FK reads the encoder channel only.
        fk.qpos[3:7] = self.attitude.as_quat(scalar_first=True)
        fk.qpos[robot.qa] = robot.data.qpos[robot.qa]
        mujoco.mj_kinematics(robot.model, fk)
        mujoco.mj_camlight(robot.model, fk)
        feet = np.array([fk.xpos[foot]+fk.xmat[foot].reshape(3,3) @ [.025, 0., -.04] for foot in self.feet])
        if self.tick < 0:
            self.position[2] = -feet[:, 2].min()
        else:
            support = np.argmin(feet[:, 2]+self.previous_feet[:, 2])
            self.position += self.previous_feet[support]-feet[support]
        self.previous_feet = feet
        self.tick = robot.tick

    def capture(self, rgb, depth, carrying=False):
        self.update_kinematics()
        fk = self.kinematics
        pose = np.eye(4)
        pose[:3, :3] = fk.cam_xmat[self.camera].reshape(3,3) @ np.diag([1.,-1.,-1.])
        pose[:3, 3] = self.position+fk.cam_xpos[self.camera]
        frame = PickFrame(rgb, depth, self.intrinsics, pose)
        if self.frame_tick != self.tick:
            if self.reference is not None:
                displacement = camera_translation(self.reference, frame, carrying=carrying)
                if displacement is None:
                    self.visual_misses += 1
                else:
                    correction = self.reference.camera_pose[:3, 3]+displacement-pose[:3, 3]
                    self.position += .85*correction
                    pose[:3, 3] += .85*correction
                    self.visual_updates += 1
            self.reference = replace(frame, camera_pose=pose.copy())
            self.frame_tick = self.tick
        return frame

    def body(self):
        self.update_kinematics()
        fk = self.kinematics
        return MeasuredBody(self.position.copy(), fk.qpos[3:7].copy(), self.angular_velocity.copy(),
                            {side: self.position+fk.site_xpos[hand['site']] for side, hand in self.robot.hands.items()},
                            {side: fk.xquat[hand['wrist']].copy() for side, hand in self.robot.hands.items()})
