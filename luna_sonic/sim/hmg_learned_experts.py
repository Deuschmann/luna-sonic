"""Learn a movement policy and a shared dual-hand policy from HMG demonstrations."""

import argparse
import copy
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from torch.nn import functional as F

from .hmg_tasks import TASKS


IMAGE_SIZE = (80, 60)
STRIDE = 5
HORIZON = 4
TASK_ORDER = tuple(TASKS)
FINGERS = (*range(22, 29), *range(36, 43))
OUTPUT_SIZES = {'move': 4, 'action': 26}


class ExpertNetwork(nn.Module):
    def __init__(self, expert):
        super().__init__()
        self.output_size = OUTPUT_SIZES[expert]
        self.vision = nn.Sequential(
            nn.Conv2d(6, 16, 5, stride=2, padding=2), nn.SiLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, 5)), nn.Flatten(), nn.Linear(640, 64), nn.SiLU(),
        )
        self.policy = nn.Sequential(nn.Linear(64+86+len(TASK_ORDER), 128), nn.SiLU(),
                                    nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, HORIZON*self.output_size))

    def forward(self, images, proprioception, task):
        visual = self.vision(images.float().div(255.))
        context = F.one_hot(task, num_classes=len(TASK_ORDER)).float()
        return self.policy(torch.cat((visual, proprioception, context), dim=1)).reshape(-1, HORIZON, self.output_size)


def image_tensor(rgb):
    return cv2.resize(rgb, IMAGE_SIZE, interpolation=cv2.INTER_AREA).transpose(2, 0, 1).copy()


def wrist_rotation(pose):
    return Rotation.from_quat(pose.reshape(-1, 4), scalar_first=True)


def read_episode(path, task):
    import pyarrow.parquet as pq

    fields = ('observation.state', 'observation.eef_state', 'action.eef', 'action',
              'teleop.navigate_command', 'teleop.base_height_command')
    data = pq.read_table(path.with_suffix('.parquet'), columns=list(fields)).to_pydict()
    q, wrists, goals, joints, nav, height = [np.asarray(data[k], dtype=np.float32) for k in fields]
    n = len(q)
    if n < STRIDE or q.shape != (n, 43) or wrists.shape != (n, 14) or goals.shape != (n, 14):
        raise ValueError(f'Unexpected observation/action layout in {path}')
    if joints.shape != (n, 43) or nav.shape != (n, 3):
        raise ValueError(f'Unexpected joint or navigation labels in {path}')
    video = cv2.VideoCapture(str(path.with_suffix('.mp4')))
    images, frames = [], 0
    try:
        while video.grab():
            if frames % STRIDE == 0:
                ok, bgr = video.retrieve()
                if not ok:
                    raise ValueError(f'Failed to decode frame {frames} in {path}')
                images.append(image_tensor(bgr[:, :, ::-1]))
            frames += 1
    finally:
        video.release()
    if frames != n:
        raise ValueError(f'{path} has {frames} images and {n} state rows')

    current = np.arange(0, n, STRIDE)
    previous = np.maximum(0, current-2*STRIDE)
    horizon = np.minimum(current[:,None]+np.arange(HORIZON)*STRIDE, n-1)
    state = np.concatenate((q[current], q[current]-q[previous]), axis=1)
    base = np.concatenate((nav, height.reshape(n, 1)), axis=1)[horizon]
    arms = []
    for side in range(2):
        offset = side*7
        xyz = slice(offset,offset+3)
        quat = slice(offset+3,offset+7)
        delta = goals[horizon,xyz]-wrists[current,xyz][:,None]
        target_rot = wrist_rotation(goals[horizon,quat])
        start_rot = wrist_rotation(np.repeat(wrists[current,quat][:,None], HORIZON, axis=1))
        change = (target_rot*start_rot.inv()).as_rotvec().reshape(len(current),HORIZON,3)
        arms.extend((delta, change))
    arms.append(joints[horizon][:,:,FINGERS])
    action = np.concatenate(arms, axis=2).astype(np.float32)
    # Keep the held-out evaluations distinct from the mostly stationary frames.
    active_move = np.linalg.norm(nav[current], axis=1) > .05
    wrist_motion = goals[current][:,[0,1,2,7,8,9]]-goals[0,[0,1,2,7,8,9]]
    active_action = ((np.linalg.norm(wrist_motion, axis=1) > .08) |
                     (np.linalg.norm(joints[current][:,FINGERS]-joints[0,list(FINGERS)], axis=1) > .5))
    fields = {'image': np.stack(images), 'past': (previous//STRIDE).astype(np.int64), 'state': state,
              'task': np.full(len(current), TASK_ORDER.index(task), dtype=np.int64),
              'move': base, 'action': action, 'move_active': active_move, 'action_active': active_action,
              'held': q[current][:,FINGERS]}
    if not all(np.isfinite(v).all() for key,v in fields.items() if key != 'image'):
        raise ValueError(f'Nonfinite training data in {path}')
    return fields


class Dataset:
    def __init__(self, source, episodes):
        parts, offset = [], 0
        for task in TASK_ORDER:
            for number in episodes:
                episode = read_episode(source/task/f'{number:06}', task)
                episode['past'] += offset
                offset += len(episode['state'])
                parts.append(episode)
        self.fields = {key: torch.from_numpy(np.concatenate([part[key] for part in parts])) for key in parts[0]}

    def __len__(self):
        return len(self.fields['state'])

    def inputs(self, index, mean, scale):
        v = self.fields
        image = torch.cat((v['image'][v['past'][index]], v['image'][index]), dim=1)
        return image, (v['state'][index]-mean)/scale, v['task'][index]


def weighted_loss(prediction, target, active):
    loss = F.smooth_l1_loss(prediction, target, reduction='none').mean(dim=(1,2))
    return (loss*(1+2*active)).mean()


def evaluate(expert, pred, data, mask):
    target = data[expert][mask, 0]
    pred = pred[mask, 0]
    active = data[expert+'_active'][mask]
    active = active if active.any() else torch.ones_like(active)
    if expert == 'move':
        error = (pred[:,:2]-target[:,:2]).norm(dim=1)
        return {'frames': int(len(target)), 'active_frames': int(data[expert+'_active'][mask].sum()),
                'active_xy_velocity_mae_m_s': float(error[active].mean()),
                'zero_velocity_baseline_m_s': float(target[active,:2].norm(dim=1).mean()),
                'yaw_rate_mae_rad_s': float((pred[:,2]-target[:,2]).abs().mean()),
                'height_mae_cm': float((pred[:,3]-target[:,3]).abs().mean()*100)}
    pos = [slice(0,3),slice(6,9)]
    error = torch.stack([(pred[:,s]-target[:,s]).norm(dim=1) for s in pos], dim=1).mean(dim=1)
    hold = torch.stack([target[:,s].norm(dim=1) for s in pos], dim=1).mean(dim=1)
    angle = []
    for columns in (slice(3,6),slice(9,12)):
        r = Rotation.from_rotvec(pred[:,columns].numpy()) * Rotation.from_rotvec(target[:,columns].numpy()).inv()
        angle.append(np.degrees(r.magnitude()))
    return {'frames': int(len(target)), 'active_frames': int(data[expert+'_active'][mask].sum()),
            'active_wrist_mae_cm': float(error[active].mean()*100),
            'hold_wrist_baseline_cm': float(hold[active].mean()*100),
            'active_rotation_mae_deg': float(np.stack(angle, axis=1)[active.numpy()].mean()),
            'active_finger_mae_rad': float((pred[active,12:]-target[active,12:]).abs().mean()),
            'hold_fingers_baseline_rad': float((data['held'][mask][active]-target[active,12:]).abs().mean())}


def fit(source, output, epochs):
    torch.set_num_threads(2)
    torch.manual_seed(20261202)
    cv2.setNumThreads(1)
    manifest = json.loads((source/'manifest.json').read_text())
    episodes = manifest['splits']
    expected = {(t,i) for t in TASK_ORDER for split in episodes.values() for i in split}
    actual = {(x['task'],x['episode']) for x in manifest['pairs']}
    if manifest['errors'] or expected != actual or len(expected) != sum(map(len,episodes.values()))*len(TASK_ORDER):
        raise ValueError('Dataset is incomplete or the episode splits overlap')
    splits = {}
    for name, ids in episodes.items():
        splits[name] = Dataset(source, ids)
        print(name, len(splits[name]), 'observations', flush=True)
    train, val, test = [splits[s] for s in ('train','val','test')]
    state = train.fields['state']
    mean, scale = state.mean(0), state.std(0).clamp_min(.025)
    result = {'dataset':manifest['dataset'],'revision':manifest['revision'],'shard':manifest['shard'],
              'split_ids_per_task':episodes, 'tasks': list(TASK_ORDER), 'horizon_steps':HORIZON,
              'hz':50/STRIDE, 'frames':{k:len(v) for k,v in splits.items()}, 'epochs':epochs, 'experts':{}}
    for expert in OUTPUT_SIZES:
        train_targets = train.fields[expert]
        center = train_targets.mean((0,1))
        spread = train_targets.std((0,1)).clamp_min(.025)
        model = ExpertNetwork(expert)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0013)
        best, losses = float('inf'), []
        for epoch in range(1,epochs+1):
            model.train()
            for index in torch.randperm(len(train)).split(110):
                prediction = model(*train.inputs(index,mean,scale))
                loss = weighted_loss(prediction, (train_targets[index]-center)/spread,
                                     train.fields[expert+'_active'][index])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.inference_mode():
                total = 0.
                for index in torch.arange(len(val)).split(128):
                    pred = model(*val.inputs(index,mean,scale))
                    loss = weighted_loss(pred, (val.fields[expert][index]-center)/spread,
                                         val.fields[expert+'_active'][index])
                    total += float(loss)*len(index)
                score = total/len(val)
            losses.append(score)
            if score < best:
                best, best_epoch, learned = score, epoch, copy.deepcopy(model.state_dict())
            print(expert, epoch, round(score,6), flush=True)
        model.load_state_dict(learned)
        with torch.inference_mode():
            prediction = torch.cat([model(*test.inputs(i,mean,scale))*spread+center
                                    for i in torch.arange(len(test)).split(128)])
        result['experts'][expert] = {'parameters':sum(p.numel() for p in model.parameters()),
                                    'best_epoch':best_epoch,'validation_losses':losses,
                                    'test':evaluate(expert,prediction,test.fields,slice(None)),
                                    'tasks':{t:evaluate(expert,prediction,test.fields,test.fields['task']==i)
                                             for i,t in enumerate(TASK_ORDER)}}
        torch.save({'state_dict':learned,'state_mean':mean,'state_scale':scale,'target_mean':center,
                    'target_scale':spread,'expert':expert,'tasks':list(TASK_ORDER)}, output/f'{expert}.pt')
        (output/'offline.json').write_text(json.dumps(result,indent=2)+'\n')
        print(expert, json.dumps(result['experts'][expert]['test']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=14)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('At least one training epoch is required')
    args.output.mkdir(parents=True, exist_ok=False)
    fit(args.data, args.output, args.epochs)
