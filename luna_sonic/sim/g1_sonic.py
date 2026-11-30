"""Headless G1 dynamics with the official SONIC ONNX encoder and decoder.

Observation layout, joint mapping and PD gains follow the adjacent NVIDIA
SONIC checkout's g1_deploy_onnx_ref sources (Apache-2.0). This CPU adapter is
for simulation only; it does not implement DDS or connect to hardware.
"""
import argparse
import ast
from collections import deque
import json
from pathlib import Path
import re
import subprocess
import time

import mujoco
import numpy as np
import onnxruntime as ort
import yaml

from .render import png_bytes


def read_parameters(header):
    """Read upstream arithmetic constants without executing source code."""
    source = re.sub(r'//[^\n]*', '', header.read_text())
    values = {}

    def arithmetic(expr):
        def visit(node):
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                return node.value
            if isinstance(node, ast.Name):
                return values[node.id]
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
                return -visit(node.operand)
            if isinstance(node, ast.BinOp):
                a, b = visit(node.left), visit(node.right)
                if isinstance(node.op, ast.Add): return a + b
                if isinstance(node.op, ast.Sub): return a - b
                if isinstance(node.op, ast.Mult): return a * b
                if isinstance(node.op, ast.Div): return a / b
            raise ValueError('Unsupported upstream constant expression')
        return visit(ast.parse(expr.strip(), mode='eval').body)

    for name, expr in re.findall(r'const double (\w+)\s*=\s*([^;]+);', source):
        values[name] = arithmetic(expr)
    for dtype, name, expr in re.findall(
            r'const std::array<(\w+),\s*29>\s+(\w+)\s*=\s*\{([^}]+)\}', source):
        values[name] = np.array([arithmetic(x) for x in expr.split(',') if x.strip()],
                                dtype=int if dtype == 'int' else float)
    return values


def rotation(quaternion):
    result = np.empty(9)
    mujoco.mju_quat2Mat(result, np.asarray(quaternion, dtype=float))
    return result.reshape(3, 3)


class SonicPolicy:
    """G1 reference -> latent -> 29 policy actions, at 50 Hz."""
    def __init__(self, sonic_root, motion=None):
        deploy = sonic_root / 'gear_sonic_deploy'
        source = deploy / 'src/g1/g1_deploy_onnx_ref'
        self.parameters = read_parameters(source / 'include/policy_parameters.hpp')
        self.config = yaml.safe_load((deploy / 'policy/release/observation_config.yaml').read_text())
        registry = (source / 'src/g1_deploy_onnx_ref.cpp').read_text()
        self.dimensions = {name: int(size) for name, size in
                           re.findall(r'\{"([^"]+)",\s*(\d+),', registry)}
        self.dimensions['token_state'] = self.config['encoder']['dimension']
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.encoder = ort.InferenceSession(str(deploy / 'policy/release/model_encoder.onnx'),
                                            options, providers=['CPUExecutionProvider'])
        self.decoder = ort.InferenceSession(str(deploy / 'policy/release/model_decoder.onnx'),
                                            options, providers=['CPUExecutionProvider'])
        self.encoder_names = [v['name'] for v in self.config['encoder']['encoder_observations'] if v['enabled']]
        self.decoder_names = [v['name'] for v in self.config['observations'] if v['enabled']]
        self.required = set(next(v for v in self.config['encoder']['encoder_modes']
                                 if v['mode_id'] == 0)['required_observations'])
        for session, names in [(self.encoder, self.encoder_names), (self.decoder, self.decoder_names)]:
            size = sum(self.dimensions[n] for n in names)
            assert session.get_inputs()[0].shape == [1, size], (session.get_inputs()[0].shape, size)
        folder = deploy / 'reference/example' / motion if motion else None
        def csv(name):
            return np.loadtxt(folder / (name + '.csv'), delimiter=',', skiprows=1)
        if motion:
            self.joints = csv('joint_pos')  # IsaacLab order, as read by official C++.
            self.velocities = csv('joint_vel')
            self.positions = csv('body_pos').reshape(len(self.joints), -1, 3)[:, 0]
            self.quaternions = csv('body_quat').reshape(len(self.joints), -1, 4)[:, 0]
            self.linear_velocities = csv('body_lin_vel').reshape(len(self.joints), -1, 3)[:, 0]
            self.angular_velocities = csv('body_ang_vel').reshape(len(self.joints), -1, 3)[:, 0]
        self.history = {k: deque(maxlen=10) for k in ('omega', 'q', 'dq', 'action', 'gravity')}
        self.last_action = np.zeros(29)
        for _ in range(9):
            for name, history in self.history.items():
                # C++ zero-entry quaternion (0,0,0,0) rotates gravity to +Z.
                history.append(np.array([0., 0., 1.]) if name == 'gravity' else
                               np.zeros(3 if name == 'omega' else 29))

    def infer(self, q, dq, quat, omega, frame, reference=None, teleop=None):
        p = self.parameters
        order = p['mujoco_to_isaaclab']
        current = dict(omega=omega, q=(q - p['default_angles'])[order],
                       dq=dq[order], action=self.last_action,
                       gravity=rotation(quat).T @ [0., 0., -1.])
        for name, value in current.items():
            self.history[name].append(np.asarray(value).copy())
        if reference is None:
            future = np.minimum(frame + np.arange(10) * 5, len(self.joints) - 1)
            reference = self.joints[future], self.velocities[future], self.quaternions[future]
        ref_q, ref_dq, ref_quat = reference
        if (np.shape(ref_q), np.shape(ref_dq), np.shape(ref_quat)) != ((10, 29), (10, 29), (10, 4)):
            raise ValueError('Expected reference shapes (10,29), (10,29), (10,4)')
        orientations = np.array([(rotation(quat).T @ rotation(qr))[:, :2].ravel()
                                  for qr in ref_quat])
        observations = {
            'encoder_mode_4': np.zeros(4),
            'motion_joint_positions_10frame_step5': np.asarray(ref_q).ravel(),
            'motion_joint_velocities_10frame_step5': np.asarray(ref_dq).ravel(),
            'motion_anchor_orientation_10frame_step5': orientations.ravel(),
        }
        required = self.required
        if teleop is not None:
            positions, quaternions = map(np.asarray, teleop)
            if positions.shape != (3, 3) or quaternions.shape != (3, 4):
                raise ValueError('Teleop expects three root-local positions and wxyz quaternions')
            if not np.isfinite(positions).all() or not np.isfinite(quaternions).all():
                raise ValueError('Non-finite teleop reference')
            if not np.allclose(np.linalg.norm(quaternions, axis=1), 1, atol=1e-4):
                raise ValueError('Teleop quaternions must be normalized')
            lower = p['isaaclab_to_mujoco'][:12]
            observations.update(encoder_mode_4=np.array([1., 0., 0., 0.]),
                                motion_joint_positions_lowerbody_10frame_step5=np.asarray(ref_q)[:, lower].ravel(),
                                motion_joint_velocities_lowerbody_10frame_step5=np.asarray(ref_dq)[:, lower].ravel(),
                                vr_3point_local_target=positions.ravel(),
                                vr_3point_local_orn_target=quaternions.ravel(),
                                motion_anchor_orientation=orientations[0])
            required = set(next(v for v in self.config['encoder']['encoder_modes']
                                if v['mode_id'] == 1)['required_observations'])
        encoder_input = np.concatenate([observations[n] if n in required else
                                        np.zeros(self.dimensions[n]) for n in self.encoder_names])
        token = self.encoder.run(None, {self.encoder.get_inputs()[0].name:
                                       encoder_input.astype(np.float32)[None]})[0].ravel()
        observations = {'token_state': token}
        for key, name in [('omega', 'base_angular_velocity'), ('q', 'body_joint_positions'),
                          ('dq', 'body_joint_velocities'), ('action', 'last_actions'),
                          ('gravity', 'gravity_dir')]:
            observations[f'his_{name}_10frame_step1'] = np.array(self.history[key]).ravel()
        decoder_input = np.concatenate([observations[n] for n in self.decoder_names]).astype(np.float32)
        self.last_action = self.decoder.run(None, {self.decoder.get_inputs()[0].name: decoder_input[None]})[0].ravel()
        if not np.isfinite(self.last_action).all():
            raise RuntimeError('SONIC produced non-finite actions')
        return p['default_angles'] + self.last_action[p['isaaclab_to_mujoco']] * p['g1_action_scale']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sonic-root', type=Path, default=Path(__file__).resolve().parents[3] / 'SONIC')
    parser.add_argument('--motion', default='walking_quip_360_R_002__A428')
    parser.add_argument('--seconds', type=float, default=8.)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    if not 0 < args.seconds <= 60:
        parser.error('--seconds must be in (0, 60]')
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    policy = SonicPolicy(args.sonic_root, args.motion)
    model_path = args.sonic_root / 'gear_sonic/data/robot_model/model_data/g1/scene_43dof.xml'
    model = mujoco.MjModel.from_xml_path(str(model_path))
    model.opt.timestep = .002
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    data = mujoco.MjData(model)
    # Official 43-DOF model: 29 body actuators and 14 hand actuators.
    actuators = np.array([i for i in range(model.nu) if 'hand' not in model.actuator(i).name])
    assert len(actuators) == 29
    joint_ids = model.actuator_trnid[actuators, 0]
    qadr, vadr = model.jnt_qposadr[joint_ids], model.jnt_dofadr[joint_ids]
    hands = np.array([i for i in range(model.nu) if 'hand' in model.actuator(i).name])
    hand_joints = model.actuator_trnid[hands, 0]
    # Initialize once from frame zero; thereafter qpos is advanced only by mj_step.
    data.qpos[:3] = policy.positions[0]
    data.qpos[3:7] = policy.quaternions[0]
    data.qpos[qadr] = policy.joints[0, policy.parameters['isaaclab_to_mujoco']]
    data.qvel[:3] = policy.linear_velocities[0]
    data.qvel[3:6] = rotation(data.qpos[3:7]).T @ policy.angular_velocities[0]
    data.qvel[vadr] = policy.velocities[0, policy.parameters['isaaclab_to_mujoco']]
    mujoco.mj_forward(model, data)
    initial_xy = data.qpos[:2].copy()
    renderer = mujoco.Renderer(model, height=480, width=640) if args.render else None
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 3.3, 35., -15.
    video = None
    if renderer:
        video = subprocess.Popen(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-f', 'rawvideo',
                                  '-pix_fmt', 'rgb24', '-s', '640x480', '-r', '25', '-i', '-',
                                  '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags',
                                  '+faststart', str(args.output / 'g1_sonic.mp4')], stdin=subprocess.PIPE)
    states, actions, frames = [], [], 0
    try:
        for tick in range(min(round(args.seconds * 50), len(policy.joints))):
            mujoco.mj_forward(model, data)
            target = policy.infer(data.qpos[qadr], data.qvel[vadr], data.qpos[3:7],
                                  data.qvel[3:6], tick)
            for _ in range(10):
                data.ctrl[actuators] = policy.parameters['kps'] * (target - data.qpos[qadr]) - policy.parameters['kds'] * data.qvel[vadr]
                data.ctrl[hands] = -2. * data.qpos[model.jnt_qposadr[hand_joints]] - .1 * data.qvel[model.jnt_dofadr[hand_joints]]
                mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
            if not np.isfinite(data.qpos).all():
                raise RuntimeError('Non-finite MuJoCo state')
            states.append(data.qpos.copy())
            actions.append(policy.last_action.copy())
            if renderer and tick % 2 == 0:
                camera.lookat[:] = [*data.qpos[:2], .85]
                renderer.update_scene(data, camera=camera)
                rgb = renderer.render()
                video.stdin.write(rgb.tobytes())
                if frames == 0 or tick % 100 == 0:
                    (args.output / f'frame_{tick:04d}.png').write_bytes(png_bytes(rgb))
                frames += 1
            if tick % 100 == 0:
                print(f't={data.time:.2f}s pelvis_z={data.qpos[2]:.3f}m', flush=True)
            if data.qpos[2] < .35:
                print('Robot fell; stopping and retaining the actual result.', flush=True)
                break
        if renderer:
            renderer.update_scene(data, camera=camera)
            (args.output / 'final.png').write_bytes(png_bytes(renderer.render()))
    finally:
        if renderer: renderer.close()
        if video:
            video.stdin.close()
            if video.wait() != 0:
                raise RuntimeError('Video encoding failed')
    states = np.array(states)
    result = dict(backend='mujoco', controller='SONIC default ONNX encoder + decoder',
                  provider='CPUExecutionProvider', robot='Unitree G1, 29 body + 14 hand joints',
                  motion=args.motion, model=str(model_path), seconds=float(data.time),
                  requested_seconds=args.seconds, policy_steps=len(actions), video_frames=frames,
                  pelvis_height_min_m=float(states[:, 2].min()), pelvis_height_final_m=float(data.qpos[2]),
                  displacement_xy_m=float(np.linalg.norm(data.qpos[:2] - initial_xy)),
                  completed_without_fall=bool(len(actions) == min(round(args.seconds * 50), len(policy.joints)) and states[:, 2].min() >= .35),
                  wall_seconds=time.monotonic() - start,
                  limitations=['CPU simulation adapter; no DDS or hardware connection',
                               'Reference initialized once at frame zero; no support spring or pose replay',
                               'G1 motion encoder mode only; no online kinematic planner or Luna yet'])
    np.savez_compressed(args.output / 'trajectory.npz', qpos=states, actions=np.array(actions))
    (args.output / 'result.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result['completed_without_fall'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
