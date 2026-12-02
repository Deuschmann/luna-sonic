"""Render a scored HMG trajectory without invoking the renderer during control."""

import cv2
import mujoco
import numpy as np

from .hmg_ego_pick import CAMERA, HEIGHT, WIDTH


class EpisodeVideo:
    def __init__(self, robot, output, stride):
        self.model = robot.model
        self.output = output
        self.stride = stride
        self.state_kind = (mujoco.mjtState.mjSTATE_QPOS | mujoco.mjtState.mjSTATE_MOCAP_POS
                           | mujoco.mjtState.mjSTATE_MOCAP_QUAT)
        self.state_size = mujoco.mj_stateSize(self.model, self.state_kind)
        self.frames = []
        self.record(robot, 'initial')

    def record(self, robot, stage):
        state = np.empty(self.state_size)
        mujoco.mj_getState(self.model, robot.data, state, self.state_kind)
        self.frames.append((robot.tick, stage, state, self.model.body_pos.copy()))

    def write(self, robot):
        if robot.tick != self.frames[-1][0]:
            self.record(robot, 'terminal')
        fps = 50/self.stride
        data = mujoco.MjData(self.model)
        renderer = mujoco.Renderer(self.model, width=WIDTH, height=HEIGHT)
        scene_option = robot.env.base_env.sim._render_context_offscreen.vopt
        terminal_body_positions = self.model.body_pos.copy()
        try:
            writer = cv2.VideoWriter(str(self.output), cv2.VideoWriter_fourcc(*'mp4v'),
                                     fps, (2*WIDTH, HEIGHT))
            try:
                if not writer.isOpened():
                    raise ValueError('Cannot open recording')
                for tick, stage, state, body_positions in self.frames:
                    self.model.body_pos[:] = body_positions
                    mujoco.mj_setState(self.model, data, state, self.state_kind)
                    mujoco.mj_forward(self.model, data)
                    renderer.update_scene(data, camera='frontview', scene_option=scene_option)
                    outside = renderer.render().copy()
                    renderer.update_scene(data, camera=CAMERA, scene_option=scene_option)
                    image = np.hstack((outside, renderer.render()))
                    cv2.putText(image, f'{tick/50:.2f} s  {stage}', (18, 28),
                                cv2.FONT_HERSHEY_SIMPLEX, .68, (255, 255, 255), 2)
                    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                    repeats = max(1, round(fps)) if len(self.frames) == 1 else 1
                    for _ in range(repeats):
                        writer.write(bgr)
            finally:
                writer.release()
        finally:
            self.model.body_pos[:] = terminal_body_positions
            renderer.close()
