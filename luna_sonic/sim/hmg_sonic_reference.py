"""Test whether SONIC can track a recorded HMG whole-body reference in closed loop."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from .g1_sonic import rotation
from .hmg_tasks import TASKS
from .software_render import select_software_egl


def error_summary(values):
    values = np.asarray(values)
    return {'mean': float(values.mean()), 'p95': float(np.quantile(values, .95)),
            'final': float(values[-1])}


def track(robot, states):
    from humanoidmimicgen.dataset_playback import get_task_success

    model, data, policy = robot.model, robot.data, robot.policy
    if states.shape[1] != 1 + model.nq + model.nv:
        raise ValueError('Recording does not contain full position and velocity vectors')
    if not np.allclose(np.diff(states[:, 0]), .02, atol=1e-6):
        raise ValueError('Recording is not at 50 Hz')
    poses = states[:, 1:1 + model.nq]
    velocities = states[:, 1 + model.nq:]
    np.testing.assert_allclose(data.qpos, poses[0])
    np.testing.assert_allclose(data.qvel, velocities[0])
    if (not np.isfinite(states).all() or
            not np.allclose(np.linalg.norm(poses[:, 3:7], axis=1), 1., atol=1e-5)):
        raise ValueError('Invalid recording values or pelvis quaternions')

    params = policy.parameters
    order = params['mujoco_to_isaaclab']
    ref_q = poses[:, robot.qa][:, order]
    ref_dq = velocities[:, robot.va][:, order]
    # Hold the fingers to the recorded joint poses with their position actuators.
    finger_acts = np.concatenate([hand['act'] for hand in robot.hands.values()])
    finger_qpos = model.jnt_qposadr[model.actuator_trnid[finger_acts, 0]]
    wrist_sites = [hand['site'] for hand in robot.hands.values()]
    reference_data = mujoco.MjData(model)
    errors = {key: [] for key in ('body_joint_mae_rad', 'base_xy_m', 'left_wrist_world_m',
                                  'right_wrist_world_m', 'left_wrist_pelvis_m',
                                  'right_wrist_pelvis_m')}
    successful_frames = 0
    fell_or_invalid = False
    substeps = round(.02 / model.opt.timestep)
    np.testing.assert_allclose(substeps * model.opt.timestep, .02)

    for tick in range(len(poses) - 1):
        future = np.minimum(tick + np.arange(10) * 5, len(poses) - 1)
        reference = ref_q[future], ref_dq[future], poses[future, 3:7]
        targets = policy.infer(data.qpos[robot.qa], data.qvel[robot.va], data.qpos[3:7],
                               data.qvel[3:6], tick, reference=reference)
        for _ in range(substeps):
            data.ctrl[robot.act] = (params['kps'] * (targets - data.qpos[robot.qa]) -
                                    params['kds'] * data.qvel[robot.va])
            data.ctrl[finger_acts] = poses[tick + 1, finger_qpos]
            mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all() or data.qpos[2] < .3:
            fell_or_invalid = True
            break

        reference_data.qpos[:] = poses[tick + 1]
        mujoco.mj_kinematics(model, reference_data)
        mujoco.mj_forward(model, data)
        errors['body_joint_mae_rad'].append(np.abs(data.qpos[robot.qa] - poses[tick + 1, robot.qa]).mean())
        errors['base_xy_m'].append(np.linalg.norm(data.qpos[:2] - poses[tick + 1, :2]))
        actual_wrist = data.site_xpos[wrist_sites]
        target_wrist = reference_data.site_xpos[wrist_sites]
        actual_local = (actual_wrist - data.qpos[:3]) @ rotation(data.qpos[3:7])
        target_local = (target_wrist - reference_data.qpos[:3]) @ rotation(reference_data.qpos[3:7])
        for index, side in enumerate(('left', 'right')):
            errors[f'{side}_wrist_world_m'].append(np.linalg.norm(actual_wrist[index] - target_wrist[index]))
            errors[f'{side}_wrist_pelvis_m'].append(np.linalg.norm(actual_local[index] - target_local[index]))
        successful_frames += int(get_task_success(robot.env))

    final = robot.observe() if np.isfinite(data.qpos).all() else None
    return {'task': robot.task, 'source_demo': 'demo_1', 'seed': robot.seed,
            'source_duration_s': float(states[-1, 0]), 'elapsed_s': float(data.time),
            'fell_or_invalid': fell_or_invalid, 'successful_frames': successful_frames,
            'final_task_success': bool(final and final['official_task_success']),
            'errors': {key: error_summary(values) for key, values in errors.items() if values},
            'final_observation': final}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    workspace = Path(__file__).resolve().parents[3]
    parser.add_argument('--task', required=True, choices=TASKS)
    parser.add_argument('--source-demo', type=Path)
    parser.add_argument('--sonic-root', type=Path, default=workspace / 'SONIC')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = args.source_demo or workspace / 'humanoidmimicgen/external/source_demo/datasets' / args.task / 'demo.hdf5'

    select_software_egl()
    from humanoidmimicgen.dataset_playback import load_hdf5_dataset

    from .hmg_suite import HMGTaskSonic

    _, frames, _ = load_hdf5_dataset(source, 1, 'state')
    robot = HMGTaskSonic(args.task, args.sonic_root, source)
    try:
        result = track(robot, np.asarray(frames['data/demo_1/states']))
    finally:
        robot.close()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print({key: value for key, value in result.items() if key != 'final_observation'})


if __name__ == '__main__':
    main()
