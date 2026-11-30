import json
import unittest

import numpy as np

from luna_sonic.sim.g1_native_api import MotionDecision
from luna_sonic.sim.sonic_native import NativePlanner, sample, slerp


class MotionContractTests(unittest.TestCase):
    def setUp(self):
        self.value = dict(mode='idle', speed=0., movement_yaw=0., facing_yaw=0.,
                          height=.79, seconds=2., left_grasp_position=None,
                          left_wrist_quaternion=None, left_hand_closure=0.,
                          done=False, rationale='等待反馈')

    def parse(self, **changes):
        return MotionDecision.parse(json.dumps(self.value | changes))

    def test_stop_is_idle_not_zero_speed_walking(self):
        self.assertEqual(self.parse().planner_command()[0], 0)
        with self.assertRaises(ValueError):
            self.parse(mode='walk', speed=0.)

    def test_motion_and_heading_are_independent(self):
        command = self.parse(mode='slow_walk', speed=.3, movement_yaw=np.pi/2).planner_command()
        np.testing.assert_allclose(command[2], [0, 1, 0], atol=1e-12)
        np.testing.assert_allclose(command[3], [1, 0, 0])

    def test_rejects_unusable_goals_without_clipping(self):
        for change in (dict(speed=float('nan')), dict(seconds=100), dict(mode='grab'),
                       dict(left_grasp_position=[1, 0, .8]), dict(done='yes'),
                       dict(left_grasp_position=[1, 0, .8], left_wrist_quaternion=[0, 0, 0, 0])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.parse(**change)

    def test_rejects_unexpected_code_or_joint_fields(self):
        with self.assertRaises(ValueError):
            self.parse(joint_targets=[0]*29)

    def test_quaternion_shortest_path(self):
        np.testing.assert_allclose(slerp([1, 0, 0, 0], [-1, 0, 0, 0], .5), [1, 0, 0, 0])
        frames = np.zeros((2, 36)); frames[:, 3] = 1
        frames[1, 0] = 1
        self.assertAlmostEqual(sample(frames, .5)[0], .5)

    def test_planner_discards_padding_and_resamples(self):
        class Session:
            def run(self, names, inputs):
                self.inputs = inputs
                frames = np.full((1, 64, 36), np.nan, np.float32)
                frames[:, :24] = 0
                frames[:, :24, 3] = 1
                frames[0, :24, 0] = np.arange(24)/30
                return frames, np.array([24], np.int32)
        planner = NativePlanner.__new__(NativePlanner)
        planner.session = Session()
        planner.frames = np.zeros((120, 36)); planner.frames[:, 3] = 1
        planner.records = []
        planner.replan(0, (1, .3, (1., 0., 0.), (1., 0., 0.), -1.))
        self.assertEqual(planner.frames.shape, (40, 36))
        self.assertTrue(np.isfinite(planner.frames).all())
        self.assertAlmostEqual(planner.frames[10, 0], .2, places=6)
        self.assertEqual(planner.session.inputs['context_mujoco_qpos'].shape, (1, 4, 36))


if __name__ == '__main__':
    unittest.main()
