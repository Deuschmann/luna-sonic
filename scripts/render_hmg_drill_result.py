"""Render a recorded HMG Drill Lift trajectory from front and hand cameras."""

import argparse
import json
from pathlib import Path

import cv2
import mujoco
import numpy as np

from luna_sonic.sim.hmg_drill_api import HMGDrillSonic


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or args.run / 'hmg_gpt_sonic_drill_visible.mp4'
    result = json.loads((args.run / 'result.json').read_text())
    qpos = np.load(args.run / 'trajectory.npz')['qpos']
    if not len(qpos):
        raise ValueError('Trajectory has no simulation frames')
    sim = HMGDrillSonic(root.parent / 'SONIC',
                        root.parent / 'humanoidmimicgen/external/source_demo/datasets/05_drill_lift/demo.hdf5')
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'), 12.5, (1280, 480))
    if not writer.isOpened():
        raise RuntimeError('Video writer failed to open')
    try:
        # The source demo makes the robot's visual mesh 10% opaque. Change
        # rendering only; this is a replay of recorded qpos, not a new rollout.
        for i in range(sim.model.ngeom):
            name = sim.model.geom(i).name
            if name.startswith('robot0_') and name.endswith('_vis'):
                sim.model.geom_rgba[i, 3] = 1.
        for i in range(0, len(qpos), 4):
            sim.data.qpos[:] = qpos[i]
            mujoco.mj_forward(sim.model, sim.data)
            views = []
            for camera in ('frontview', 'robot0_right_eef_view'):
                rgb = np.flipud(sim.env.base_env.sim.render(width=640, height=480, camera_name=camera))
                views.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            frame = np.hstack(views)
            cv2.putText(frame, 'Front view', (20, 32), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2)
            cv2.putText(frame, 'Right hand view', (660, 32), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2)
            cv2.putText(frame, f't={i / 50:.1f}s', (20, 460), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
            if result['first_success_tick'] is not None and i + 1 >= result['first_success_tick']:
                cv2.putText(frame, 'HMG task success', (660, 460), cv2.FONT_HERSHEY_SIMPLEX,
                            .7, (0, 255, 0), 2)
            writer.write(frame)
    finally:
        writer.release()
        sim.close()
    print(output)


if __name__ == '__main__':
    main()
