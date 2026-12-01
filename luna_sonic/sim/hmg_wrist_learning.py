"""Behavior cloning of the HMG right wrist translation from ego RGB and joints."""

import argparse
import copy
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn


SOURCE_IDS = set(range(0, 126, 6))
VALIDATION_IDS = {18, 54, 96}
TEST_IDS = {30, 72, 114}
STRIDE = 5  # Source data is 50 Hz; train on 10 Hz observations.
IMAGE_SIZE = (96, 72)


class WristNetwork(nn.Module):
    def __init__(self, use_image):
        super().__init__()
        self.vision = nn.Sequential(
            nn.Conv2d(3, 12, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(12, 20, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(20, 24, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, 6)), nn.Flatten(), nn.Linear(24*4*6, 48), nn.SiLU(),
        ) if use_image else None
        self.motion = nn.Sequential(nn.Linear(43+(48 if use_image else 0), 96), nn.SiLU(),
                                    nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 3))

    def forward(self, image, state):
        if self.vision is not None:
            state = torch.cat((state, self.vision(image.float().div(255.))), dim=1)
        return self.motion(state)


def load_episodes(source, episode_ids):
    import pyarrow.parquet as pq

    rows = []
    for index in sorted(episode_ids):
        stem = f'{index:06}'
        table = pq.read_table(source/f'{stem}.parquet', columns=['observation.state', 'observation.eef_state', 'action.eef'])
        joints = np.asarray(table['observation.state'].to_pylist(), dtype=np.float32)
        wrist = np.asarray(table['observation.eef_state'].to_pylist(), dtype=np.float32)[:, 7:10]
        target = np.asarray(table['action.eef'].to_pylist(), dtype=np.float32)[:, 7:10]
        video = cv2.VideoCapture(str(source/f'{stem}.mp4'))
        images, count = [], 0
        try:
            while video.grab():
                if count % STRIDE == 0:
                    ok, bgr = video.retrieve()
                    if not ok:
                        raise ValueError(f'Cannot decode {stem} frame {count}')
                    images.append(cv2.resize(bgr, IMAGE_SIZE, interpolation=cv2.INTER_AREA)[:, :, ::-1])
                count += 1
        finally:
            video.release()
        if count != len(target) or joints.shape != (count, 43) or not np.isfinite(target).all():
            raise ValueError(f'Invalid/misaligned episode {stem}: video={count} state={joints.shape}')
        active = np.linalg.norm(target-target[0], axis=1) > .05
        rows.append((np.stack(images).transpose(0, 3, 1, 2), joints[::STRIDE], wrist[::STRIDE],
                     target[::STRIDE], active[::STRIDE]))
    return tuple(torch.from_numpy(np.concatenate(items)) for items in zip(*rows))


def scores(prediction, target, active):
    if not active.any():
        raise ValueError('Split contains no active wrist motion')
    errors = (prediction-target).norm(dim=1)*100
    return {'mean_cm': float(errors.mean()), 'active_mean_cm': float(errors[active].mean()),
            'active_p90_cm': float(torch.quantile(errors[active], .9))}


def train(source, output):
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.manual_seed(20261201)
    splits = {'train': SOURCE_IDS-VALIDATION_IDS-TEST_IDS, 'validation': VALIDATION_IDS, 'test': TEST_IDS}
    sets = {name: load_episodes(source, ids) for name, ids in splits.items()}
    train_images, train_q, _, train_goal, train_active = sets['train']
    q_mean, q_std = train_q.mean(0), train_q.std(0).clamp_min(.04)
    goal_mean, goal_std = train_goal.mean(0), train_goal.std(0).clamp_min(.025)
    summary = {'episodes': {k: sorted(v) for k, v in splits.items()},
               'samples': {k: int(len(v[0])) for k, v in sets.items()},
               'active_samples': {k: int(v[4].sum()) for k, v in sets.items()}}
    print(json.dumps(summary), flush=True)
    test_img, test_q, test_wrist, test_goal, test_active = sets['test']
    summary['hold_current_wrist'] = scores(test_wrist, test_goal, test_active)
    for use_image in (False, True):
        name = 'rgb_and_joints' if use_image else 'joints_only'
        model = WristNetwork(use_image)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0015)
        best = float('inf')
        val_img, val_q, _, val_goal, val_active = sets['validation']
        normalized_q = (train_q-q_mean)/q_std
        normalized_goal = (train_goal-goal_mean)/goal_std
        for epoch in range(1, 26):
            model.train()
            for batch in torch.randperm(len(train_q)).split(96):
                prediction = model(train_images[batch], normalized_q[batch])
                per_sample = (prediction-normalized_goal[batch]).square().mean(1)
                loss = (per_sample*(1+2*train_active[batch])).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.inference_mode():
                pred = model(val_img, (val_q-q_mean)/q_std)*goal_std+goal_mean
                val = scores(pred, val_goal, val_active)['active_mean_cm']
            if val < best:
                best, best_epoch = val, epoch
                weights = copy.deepcopy(model.state_dict())
        model.load_state_dict(weights)
        with torch.inference_mode():
            pred = model(test_img, (test_q-q_mean)/q_std)*goal_std+goal_mean
        summary[name] = {'epoch': best_epoch, 'validation_active_cm': best,
                         'parameters': sum(p.numel() for p in model.parameters()),
                         **scores(pred, test_goal, test_active)}
        if use_image:
            generator = torch.Generator().manual_seed(1)
            order = torch.arange(len(test_active))
            for active in (False, True):
                group = torch.where(test_active == active)[0]
                order[group] = group[torch.randperm(len(group), generator=generator)]
            with torch.inference_mode():
                shuffled = model(test_img[order], (test_q-q_mean)/q_std)*goal_std+goal_mean
            summary['images_shuffled_within_activity'] = scores(shuffled, test_goal, test_active)
            torch.save({'weights': weights, 'joint_mean': q_mean, 'joint_std': q_std,
                        'goal_mean': goal_mean, 'goal_std': goal_std}, output/'wrist.pt')
    (output/'offline.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


class LearnedWrist:
    """Use a predicted base-frame wrist translation to refine the final approach."""

    def __init__(self, robot, checkpoint, keep_forward=False):
        from .g1_sonic import rotation

        torch.set_num_threads(2)
        self.robot = robot
        self.keep_forward = keep_forward
        self.rotation = rotation
        self.params = torch.load(checkpoint, map_location='cpu', weights_only=True)
        self.model = WristNetwork(use_image=True).eval()
        self.model.load_state_dict(self.params['weights'])

    def __call__(self, rgb, goal):
        robot = self.robot
        data = robot.data
        urdf = robot.env.robot_model
        fingers = data.qpos[robot.hqa]
        joint = urdf.get_configuration_from_actuated_joints(
            data.qpos[robot.qa], left_hand_actuated_joint_values=fingers[7:],
            right_hand_actuated_joint_values=fingers[:7],
        )
        local_wrist = robot.env.get_eef_obs(joint)['right_wrist_pose'][:3]
        image = cv2.resize(rgb, IMAGE_SIZE, interpolation=cv2.INTER_AREA).transpose(2, 0, 1).copy()
        p = self.params
        with torch.inference_mode():
            q = (torch.as_tensor(joint, dtype=torch.float32)-p['joint_mean'])/p['joint_std']
            prediction = self.model(torch.from_numpy(image)[None], q[None])[0]*p['goal_std']+p['goal_mean']
        proposed_goal = data.site_xpos[robot.hand_site]+self.rotation(data.qpos[3:7])@(prediction.numpy()-local_wrist)
        # Retain the rule's grasp geometry as a prior; bound any learned correction.
        correction = proposed_goal-goal
        bounded_goal = goal+correction*min(1., .04/max(np.linalg.norm(correction), 1e-9))
        if self.keep_forward:
            bounded_goal[0] = goal[0]
        return bounded_goal, {'model_local_wrist_m': prediction.tolist(),
                              'model_proposed_world_goal_m': proposed_goal.tolist(),
                              'applied_wrist_correction_m': (bounded_goal-goal).tolist()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    train(args.data, args.output)
