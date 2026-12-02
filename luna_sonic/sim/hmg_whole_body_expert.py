"""Train and evaluate a 50 Hz G1 whole-body position policy on HMG demonstrations."""

import argparse
import copy
from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .hmg_tasks import TASKS
from .software_render import select_software_egl


CAMERA = 'robot0_oak_egoview'
IMAGE_SIZE = (96, 72)
VISION_STRIDE = 5
JOINTS = 43
STATE_SIZE = 2 * JOINTS + 3
REFERENCE_UPPER = 31
REFERENCE_SIZE = REFERENCE_UPPER + 4


def rgb_tensor(rgb):
    return cv2.resize(rgb, IMAGE_SIZE, interpolation=cv2.INTER_AREA).transpose(2, 0, 1).copy()


def gravity(quat):
    w, x, y, z = np.moveaxis(quat, -1, 0)
    return np.stack((2*(w*y-x*z), -2*(w*x+y*z), 2*(x*x+y*y)-1), axis=-1)


def proprio(q, past, quat):
    return np.concatenate((q, q - past, gravity(quat)), axis=-1).astype(np.float32)


@dataclass
class Episode:
    seed: int
    q: np.ndarray
    action: np.ndarray
    states: np.ndarray
    reference: np.ndarray | None


def load_episode(stem, with_reference=False):
    import pyarrow.parquet as pq

    columns = ['observation.state', 'action', 'observation.sim.seed',
               'observation.sim.mujoco_state_len', 'observation.sim.mujoco_state']
    reference_columns = ['observation.sim.target_upper_body_pose', 'teleop.navigate_command',
                         'teleop.base_height_command'] if with_reference else []
    table = pq.read_table(stem.with_suffix('.parquet'), columns=columns + reference_columns).to_pydict()
    q, action, seeds, widths, states = (np.asarray(table[key]) for key in columns)
    if (q.shape != (len(seeds), JOINTS) or action.shape != q.shape or
            len(set(seeds)) != 1 or len(set(widths)) != 1):
        raise ValueError(f'Unexpected episode data in {stem}')
    reference = np.column_stack([table[key] for key in reference_columns]) if with_reference else None
    if with_reference and reference.shape != (len(q), REFERENCE_SIZE):
        raise ValueError(f'Unexpected motion reference in {stem}')
    return Episode(int(seeds[0]), q.astype(np.float32), action, states[:, :widths[0]], reference)


def read_frames(stem, expected):
    cap = cv2.VideoCapture(str(stem.with_suffix('.mp4')))
    frames, tick = [], 0
    try:
        while cap.grab():
            if tick % VISION_STRIDE == 0:
                ok, bgr = cap.retrieve()
                if not ok:
                    raise ValueError(f'Cannot read frame {tick} of {stem}')
                frames.append(rgb_tensor(bgr[:, :, ::-1]))
            tick += 1
    finally:
        cap.release()
    if tick != expected:
        raise ValueError(f'{stem} has {tick} images and {expected} action rows')
    return torch.from_numpy(np.stack(frames))


class Observations:
    def __init__(self, folder, ids, target):
        frames, indices, prior, states, targets = [], [], [], [], []
        offset = 0
        for index in ids:
            stem = folder / f'{index:06}'
            episode = load_episode(stem, target == 'reference')
            rgb = read_frames(stem, len(episode.q))
            frame = np.arange(len(episode.q)) // VISION_STRIDE
            frames.append(rgb)
            indices.append(frame + offset)
            prior.append(np.maximum(frame - 2, 0) + offset)
            offset += len(rgb)
            q = episode.q
            states.append(proprio(q, np.concatenate((q[:1], q[:-1])), episode.states[:, 4:8]))
            targets.append(episode.action if target == 'joint' else episode.reference)
        self.images = torch.cat(frames)
        self.image_index = torch.from_numpy(np.concatenate(indices))
        self.prior_index = torch.from_numpy(np.concatenate(prior))
        self.state = torch.from_numpy(np.concatenate(states))
        self.target = torch.from_numpy(np.concatenate(targets).astype(np.float32))

    def __len__(self):
        return len(self.state)

    def input(self, index):
        return torch.cat((self.images[self.prior_index[index]], self.images[self.image_index[index]]), dim=1)


class WholeBodyExpert(nn.Module):
    def __init__(self, target):
        super().__init__()
        self.target = target
        output_size = JOINTS if target == 'joint' else REFERENCE_SIZE
        self.visual = nn.Sequential(
            nn.Conv2d(6, 12, 5, stride=3, padding=2), nn.SiLU(),
            nn.Conv2d(12, 24, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, 6)), nn.Flatten(), nn.Linear(768, 64), nn.SiLU())
        self.policy = nn.Sequential(nn.Linear(64 + STATE_SIZE, 192), nn.LayerNorm(192), nn.SiLU(),
                                    nn.Linear(192, 192), nn.SiLU(), nn.Linear(192, output_size))

    def forward(self, image, state):
        return self.policy(torch.cat((self.visual(image), state), dim=-1))


def predict(model, image, state, norm, augment=False):
    image = image.float().div(255.)
    if augment:
        scale = torch.empty((len(image), 1, 1, 1)).uniform_(.85, 1.15)
        shift = torch.empty_like(scale).uniform_(-.06, .06)
        image = (scale * image + shift).clamp(0., 1.)
    normalized_state = ((state - norm['state_center']) / norm['state_scale']).clamp(-8, 8)
    joint_position = state[:, :JOINTS]
    if augment:
        normalized_state = normalized_state + .035 * torch.randn_like(normalized_state)
        joint_position = joint_position + .003 * torch.randn_like(joint_position)
    output = norm['action_center'] + norm['action_scale'] * model(image, normalized_state)
    # The direct controller adds a learned correction to the measured joint pose.
    return joint_position + output if model.target == 'joint' else output


def fit(args):
    manifest = json.loads((args.data / 'manifest.json').read_text())
    ids = manifest['splits']
    if manifest['errors'] or len(set().union(*ids.values())) != sum(map(len, ids.values())):
        raise ValueError('Dataset errors or overlapping episode splits')
    splits = {key: Observations(args.data / args.task, values, args.target) for key, values in ids.items()}
    train, val, test = [splits[key] for key in ('train', 'val', 'test')]
    targets = train.target - train.state[:, :JOINTS] if args.target == 'joint' else train.target
    norm = {'state_center': train.state.mean(0), 'state_scale': train.state.std(0).clamp_min(.006),
            'action_center': targets.mean(0), 'action_scale': targets.std(0).clamp_min(.008)}
    model = WholeBodyExpert(args.target)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    best_loss, losses = float('inf'), []
    for epoch in range(1, args.epochs + 1):
        model.train()
        for i in torch.randperm(len(train)).split(96):
            predicted = predict(model, train.input(i), train.state[i], norm, augment=True)
            loss = F.smooth_l1_loss((predicted - train.target[i]) / norm['action_scale'],
                                    torch.zeros_like(predicted))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            loss = 0.
            for i in torch.arange(len(val)).split(128):
                pred = predict(model, val.input(i), val.state[i], norm)
                error = (pred - val.target[i]) / norm['action_scale']
                loss += F.smooth_l1_loss(error, torch.zeros_like(error), reduction='sum').item()
            loss /= val.target.numel()
        losses.append(loss)
        if loss < best_loss:
            best_loss, best_epoch = loss, epoch
            best_weights = copy.deepcopy(model.state_dict())
        print(f'{args.task} epoch {epoch:02d}: validation loss {loss:.6f}', flush=True)

    model.load_state_dict(best_weights)
    with torch.inference_mode():
        predicted = torch.cat([predict(model, test.input(i), test.state[i], norm)
                               for i in torch.arange(len(test)).split(128)])
    error = (predicted - test.target).abs()
    result = {'task': args.task, 'dataset': manifest['dataset'], 'revision': manifest['revision'],
              'episodes': ids, 'frames': {key: len(data) for key, data in splits.items()},
              'model_parameters': sum(p.numel() for p in model.parameters()), 'training_seed': args.seed,
              'control_hz': 50, 'camera_hz': 50 // VISION_STRIDE, 'best_epoch': best_epoch,
              'validation_losses': losses, 'training_target': args.target}
    if args.target == 'joint':
        result['test_action_mae_rad'] = error.mean().item()
        result['test_hold_baseline_mae_rad'] = (test.state[:, :JOINTS] - test.target).abs().mean().item()
        result['test_mae_rad_by_joint'] = error.mean(dim=0).tolist()
    else:
        result['test_upper_joint_mae_rad'] = error[:, :REFERENCE_UPPER].mean().item()
        result['test_base_velocity_mae_m_s'] = error[:, REFERENCE_UPPER:REFERENCE_UPPER+2].mean().item()
        result['test_yaw_rate_mae_rad_s'] = error[:, -2].mean().item()
        result['test_base_height_mae_m'] = error[:, -1].mean().item()
    torch.save({'weights': best_weights, 'norm': norm, 'task': args.task, 'target': args.target},
               args.output / 'expert.pt')
    save_json(args.output / 'training.json', result)


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def open_environment(task):
    from humanoidmimicgen.dataset_playback import PlaybackConfig
    from humanoidmimicgen.wbc_runtime import get_env

    config = PlaybackConfig(task_name=TASKS[task][0])
    return config, get_env(config, onscreen=False, offscreen=False)


def rollout(args):
    device = select_software_egl()
    from humanoidmimicgen.dataset_playback import ActionEnv, get_task_success
    from humanoidmimicgen.wbc_runtime import get_policies, get_robot_type_and_model
    from robosuite.utils.binding_utils import MjRenderContextOffscreen

    uses_policy = args.mode in ('policy', 'frozen_camera')
    target = 'reference' if args.mode == 'recorded_reference' else 'joint'
    if uses_policy:
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        if checkpoint['task'] != args.task:
            raise ValueError('Checkpoint task does not match')
        target = checkpoint.get('target', 'joint')
        model = WholeBodyExpert(target).eval()
        model.load_state_dict(checkpoint['weights'])
    episode = load_episode(args.data / args.task / f'{args.episode:06}',
                           with_reference=args.mode == 'recorded_reference')
    if not 0 <= args.start_tick < len(episode.q) - 1:
        raise ValueError('Start tick outside the episode')
    config, env = open_environment(args.task)
    video = None
    try:
        env.reset(seed=episode.seed)
        env.reset_to({'states': episode.states[args.start_tick]})
        if target == 'reference':
            robot_type, reference_model = get_robot_type_and_model(config.robot, config.enable_waist)
            if len(reference_model.get_joint_group_indices('upper_body')) != REFERENCE_UPPER:
                raise ValueError('HMG reference model must include the three waist references')
            if list(reference_model.joint_names) != list(env.robot_model.joint_names):
                raise ValueError('HMG reference model joint order differs from simulator')
            wbc, _, _ = get_policies(config, robot_type, reference_model, activate_keyboard_listener=False)
            reference_env = ActionEnv(env, wbc)
        sim = env.base_env.sim
        m, d = sim.model._model, sim.data._data
        if uses_policy or args.video:
            render = MjRenderContextOffscreen(sim, device_id=-1 if device is None else device)
            render.vopt.geomgroup[0] = int(env.base_env.render_collision_mesh)
            render.vopt.geomgroup[1] = int(env.base_env.render_visual_mesh)
        q = env.observe()['q'].astype(np.float32)
        np.testing.assert_allclose(q, episode.q[args.start_tick], atol=1e-5)
        start_time = float(d.time)
        start_xy = d.qpos[:2].copy()
        prior_q = q.copy()
        limit = min(round(args.seconds * 50), len(episode.q) - args.start_tick)
        frames, trace = deque(maxlen=3), []
        button_joint = 'control_panel_button_z'
        button_q = m.joint(button_joint).qposadr[0] if args.task == '02_push_button' else None
        drill_body = (m.body(env.base_env.get_object()['bottle']['obj_name']).id
                      if args.task == '05_drill_lift' else None)
        drill_start = float(d.xpos[drill_body, 2]) if drill_body is not None else None
        if args.video:
            video = cv2.VideoWriter(str(args.output / 'episode.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                                    50 / VISION_STRIDE, (960, 360))
            if not video.isOpened():
                raise RuntimeError('Could not open episode video')
            robot_visuals = [i for i in range(m.ngeom)
                             if m.geom(i).name.startswith('robot0_') and m.geom(i).name.endswith('_vis')]
        for step in range(limit):
            refresh_camera = uses_policy and (args.mode == 'policy' or step == 0)
            if step % VISION_STRIDE == 0 and (refresh_camera or video is not None):
                ego = sim.render(width=640, height=480, camera_name=CAMERA)[::-1].copy()
                if video is not None:
                    alpha = m.geom_rgba[robot_visuals, 3]
                    try:
                        m.geom_rgba[robot_visuals, 3] = 1.
                        side = sim.render(width=480, height=360, camera_name='frontview')[::-1]
                    finally:
                        m.geom_rgba[robot_visuals, 3] = alpha
                    combined = np.concatenate((cv2.resize(ego, (480, 360)), side), axis=1)
                    video.write(cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
                if refresh_camera:
                    frames.append(rgb_tensor(ego))
                    images = torch.from_numpy(np.concatenate((frames[0], frames[-1])))[None]

            q = env.observe()['q'].astype(np.float32)
            if uses_policy:
                state = torch.from_numpy(proprio(q, prior_q, d.qpos[3:7]))[None]
                with torch.inference_mode():
                    action = predict(model, images, state, checkpoint['norm'])[0].numpy()
            else:
                recorded = episode.reference if target == 'reference' else episode.action
                action = recorded[step + args.start_tick]
            prior_q = q
            if target == 'reference':
                reference_env.step({'target_upper_body_pose': action[:REFERENCE_UPPER],
                                    'navigate_cmd': action[REFERENCE_UPPER:-1],
                                    'base_height_command': action[-1:]})
            else:
                env.queue_action({'q': action})
            trace.append({'time_s': float(d.time - start_time), 'success': get_task_success(env),
                          'root_xy_m': d.qpos[:2].tolist(), 'pelvis_height_m': float(d.qpos[2]),
                          'press_m': None if button_q is None else float(-d.qpos[button_q]),
                          'lift_m': None if drill_body is None else float(d.xpos[drill_body, 2] - drill_start)})
            if d.qpos[2] < .32:
                break
    finally:
        if video is not None:
            video.release()
        env.close()

    first_success = next((row['time_s'] for row in trace if row['success']), None)
    last = trace[-1]
    result = {'task': args.task, 'mode': args.mode, 'target': target,
              'episode': args.episode, 'seed': episode.seed,
              'initialization_tick': args.start_tick, 'physical_steps': len(trace),
              'elapsed_s': last['time_s'], 'first_success_s': first_success,
              'successful_frames': sum(row['success'] for row in trace),
              'final_success': last['success'], 'fell': last['pelvis_height_m'] < .32,
              'base_displacement_m': float(np.linalg.norm(last['root_xy_m'] - start_xy))}
    for field in ('press_m', 'lift_m'):
        values = [row[field] for row in trace if row[field] is not None]
        if values:
            result[f'peak_{field}'] = max(values)
            result[f'final_{field}'] = values[-1]
    save_json(args.output / 'result.json', result)
    save_json(args.output / 'trace.json', trace)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=TASKS, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    commands = parser.add_subparsers(dest='operation', required=True)
    train = commands.add_parser('train')
    train.add_argument('--epochs', type=int, default=26)
    train.add_argument('--seed', type=int, default=20261202)
    train.add_argument('--target', choices=('joint', 'reference'), default='joint')
    run = commands.add_parser('rollout')
    run.add_argument('--checkpoint', type=Path)
    run.add_argument('--episode', type=int, required=True)
    run.add_argument('--mode', choices=('policy', 'frozen_camera', 'recorded', 'recorded_reference'),
                     default='policy')
    run.add_argument('--start-tick', type=int, default=0)
    run.add_argument('--seconds', type=float, default=12.)
    run.add_argument('--video', action='store_true')
    args = parser.parse_args()
    if args.operation == 'rollout' and (not .02 <= args.seconds <= 60 or
                                        (args.mode in ('policy', 'frozen_camera') and args.checkpoint is None)):
        parser.error('Rollout needs .02–60 seconds and a checkpoint for learned modes')
    if args.operation == 'train' and args.epochs < 1:
        parser.error('Training needs at least one epoch')
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.operation == 'train':
        torch.manual_seed(args.seed)
        fit(args)
    else:
        rollout(args)


if __name__ == '__main__':
    main()
