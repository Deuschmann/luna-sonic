"""Audit saved HMG episodes without executing physics or making API requests."""
import argparse
import json
from pathlib import Path

import numpy as np


def audit(folder):
    observations = json.loads((folder / 'observations.json').read_text())
    decisions = json.loads((folder / 'api_decisions.json').read_text())
    with np.load(folder / 'trajectory.npz') as trajectory:
        targets = trajectory['body_targets']
    if len(targets) != len(observations) or len(targets) < 2:
        raise ValueError(f'{folder}: cannot align observations with targets')
    deltas = np.abs(np.diff(targets, axis=0))
    largest = np.max(deltas, axis=1)

    def mode(index):
        decision = decisions[index]['decision']
        return ('teleop' if any(decision[side + '_grasp_position'] is not None
                                for side in ('left', 'right')) else 'motion_reference')

    events = []
    for tick in np.argsort(largest)[-3:][::-1]:
        before, after = observations[tick], observations[tick + 1]
        old, new = before['decision_index'], after['decision_index']
        joint = int(np.argmax(deltas[tick]))
        events.append(dict(
            target_array_index=int(tick + 1), time_s=after['time'], joint_index=joint,
            target_before_rad=float(targets[tick, joint]),
            target_after_rad=float(targets[tick + 1, joint]),
            target_delta_rad=float(largest[tick]),
            decision_before=old + 1, decision_after=new + 1,
            control_mode_before=mode(old), control_mode_after=mode(new),
            mode_changed=mode(old) != mode(new)))
    endpoints = []
    for index, record in enumerate(decisions):
        points = [o for o in observations if o['decision_index'] == index]
        if not points:
            continue
        point = points[-1]
        errors = {side: float(np.linalg.norm(np.asarray(hand['position']) - hand['target']))
                  for side, hand in point['hands'].items() if hand['target'] is not None}
        endpoints.append(dict(decision=index + 1, time_s=point['time'],
                              requested_height_m=record['decision']['height'],
                              measured_base_z_m=point['base'][2],
                              hand_error_to_slewed_goal_m=errors))
    return dict(task=folder.name, samples=len(targets), control_period_s=0.02,
                target_delta_p99_rad=float(np.quantile(largest, .99)),
                largest_target_changes=events, decision_endpoints=endpoints)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episodes', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = dict(
        interpretation='Command changes are not measured joint motion. Hand errors refer to the adapter slew-limited goal.',
        episodes=[audit(folder) for folder in args.episodes])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
