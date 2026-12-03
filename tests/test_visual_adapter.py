"""Controller regression tests; run using the existing HMG interpreter."""
import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec('humanoidmimicgen'), 'requires existing HMG environment')
class ShortMotionTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from types import SimpleNamespace
        from luna_sonic.sim.hmg_visual_adapter import ShortMotionAdapter
        self.np = np
        self.body = SimpleNamespace(base=np.array([0., 0., .8]), heading=0.,
                                    quaternion=np.array([1.,0.,0.,0.]),
                                    wrists={'left':np.array([.2,.2,.9]),'right':np.array([.2,-.2,.9])},
                                    wrist_quaternions={s:np.array([1.,0.,0.,0.]) for s in ('left','right')})
        self.robot = SimpleNamespace(tick=0, last_targets=np.zeros(29),
                                     planner=SimpleNamespace(frames=np.zeros((2,36))))
        self.commands = []
        def advance(command, measured_body):
            self.commands.append(command)
            self.robot.tick += 1
        self.robot.advance = advance
        self.adapter = ShortMotionAdapter(self.robot, SimpleNamespace(body=lambda:self.body))

    def test_hold_keeps_heading_reference_despite_measurement_drift(self):
        self.body.heading = .08
        self.adapter.hold()
        self.adapter.tick()
        self.body.heading = -.06
        self.adapter.tick()
        a, b = self.commands
        self.assertEqual(a.planner_command(), b.planner_command())
        self.assertEqual(a.facing_yaw, 0.)

    def test_walk_direction_is_fixed_for_the_short_action(self):
        self.adapter.start('base_forward')
        self.adapter.tick()
        self.body.heading = .07
        self.adapter.tick()
        self.assertEqual(self.commands[0].planner_command(), self.commands[1].planner_command())

    def test_walk_hold_hand_sequence_preserves_active_hand_targets(self):
        self.adapter.start('right_fingers_close')
        for name in ['base_forward', 'hold', 'right_hand_up', 'hold']:
            self.adapter.start(name)
            self.adapter.tick()
            c = self.commands[-1]
            self.assertIsNotNone(c.left_grasp_position)
            self.assertIsNotNone(c.right_grasp_position)
            self.assertAlmostEqual(c.right_hand_closure, .2)

    def test_action_expires_without_opening_fingers(self):
        self.adapter.start('right_fingers_close')
        self.adapter.start('base_forward')
        self.robot.tick = 50
        self.adapter.tick()
        self.assertEqual(self.commands[-1].speed, 0.)
        self.assertAlmostEqual(self.commands[-1].right_hand_closure, .2)

    def test_unreachable_goal_is_rejected_without_accumulation(self):
        self.adapter.positions['right'][0] = .65
        before = self.adapter.positions['right'].copy()
        self.assertEqual(self.adapter.start('right_hand_forward'), 'outside_workspace')
        self.np.testing.assert_array_equal(self.adapter.positions['right'], before)

    def test_navigation_requires_consecutive_low_progress_windows(self):
        for window in range(2):
            self.assertEqual(self.adapter.start('base_forward'), 'accepted')
            feedback = [self.adapter.tick() for _ in range(50)]
            self.assertTrue(all(value is None for value in feedback[:-1]))
            self.assertEqual(feedback[-1], 'movement_stalled' if window else None)

    def test_monocular_triangulation_requires_translation(self):
        from luna_sonic.sim.hmg_rgb_target import triangulate
        np = self.np
        point = np.array([1.4, .1, .9])
        origins = np.array([[0., 0., 1.2], [.2, .04, 1.1], [.48, .02, 1.25]])
        directions = point-origins
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        np.testing.assert_allclose(triangulate(list(zip(origins, directions))), point, atol=1e-10)
        self.assertIsNone(triangulate(list(zip(origins*.01, directions))))

    def test_visual_reach_requires_closer_stance(self):
        from types import SimpleNamespace

        self.adapter.sensors.landmark = SimpleNamespace(estimate=self.np.array([.55, -.08, .93]),
                                                       update_tick=0, pixel=self.np.array([300., 200.]))
        _, options = self.adapter.visual_context()
        self.assertIn('approach_visible_target', options)
        self.assertNotIn('right_hand_clearance', options)
        self.body.base[0] = .10
        _, options = self.adapter.visual_context()
        self.assertIn('right_hand_clearance', options)
        self.assertNotIn('approach_visible_target', options)

    def test_stabilized_reach_checks_attitude_without_restarting_walk(self):
        import json
        from types import SimpleNamespace
        from scipy.spatial.transform import Rotation

        self.adapter.stabilize_reach = True
        target = self.np.array([.54, -.08, .93])
        contact = target-[.102, .055, -.077]
        self.adapter.sensors.landmark = SimpleNamespace(estimate=target, update_tick=0,
                                                       pixel=self.np.array([300., 200.]))
        self.adapter.anchors['right'] = contact.copy()
        self.adapter.clearance_reached['right'] = True
        self.body.wrists['right'] = contact.copy()
        self.body.wrist_quaternions['right'] = Rotation.from_euler('y', -.28).as_quat(scalar_first=True)
        evidence, options = self.adapter.visual_context()
        self.assertTrue(json.loads(json.dumps(evidence))['stance_locked'])
        self.assertIn('right_hand_align', options)
        self.assertNotIn('right_fingers_grip', options)
        self.assertNotIn('approach_visible_target', options)
        self.adapter.tick()
        self.assertGreater(self.adapter.wrist_bias[1], 0.)
        self.body.wrist_quaternions['right'] = self.np.array([1., 0., 0., 0.])
        _, options = self.adapter.visual_context()
        self.assertIn('right_fingers_grip', options)

    def test_short_visual_approach_stops_at_measured_distance(self):
        from types import SimpleNamespace

        self.adapter.stabilize_reach = True
        self.adapter.sensors.landmark = SimpleNamespace(estimate=self.np.array([.56, -.08, .93]),
                                                       update_tick=0, pixel=self.np.array([300., 200.]))
        self.assertEqual(self.adapter.start('approach_visible_target'), 'accepted')
        self.adapter.tick()
        self.assertGreater(self.commands[-1].speed, 0.)
        self.body.base[0] = .14
        self.adapter.tick()
        self.assertEqual(self.commands[-1].speed, 0.)
        _, options = self.adapter.visual_context()
        self.assertNotIn('right_hand_clearance', options)

    def test_stabilized_grip_waits_out_unloaded_finger_lag(self):
        from types import SimpleNamespace

        self.adapter.stabilize_reach = True
        self.adapter.sensors.landmark = SimpleNamespace(estimate=self.np.array([.45, -.08, .93]),
                                                       update_tick=0, pixel=self.np.array([300., 200.]))
        self.adapter.anchors['right'] = self.body.wrists['right'].copy()
        self.adapter.closure['right'] = 1.
        self.adapter.grip_height['right'] = self.body.wrists['right'][2]
        self.adapter.grip_tick['right'] = 0
        self.adapter.closing_resistance = lambda side: .2914
        self.robot.tick = 50
        _, options = self.adapter.visual_context()
        self.assertNotIn('right_hand_raise', options)
        self.assertNotIn('right_fingers_retry', options)
        self.robot.tick = 65
        self.adapter.closing_resistance = lambda side: .0742
        _, options = self.adapter.visual_context()
        self.assertIn('right_fingers_retry', options)
        self.adapter.closing_resistance = lambda side: .23
        _, options = self.adapter.visual_context()
        self.assertIn('right_hand_raise', options)

    def test_grasp_feedback_blocks_two_digit_residual_and_stops_during_lift(self):
        from types import SimpleNamespace

        self.adapter.stabilize_reach = self.adapter.grasp_feedback = True
        self.adapter.sensors.landmark = SimpleNamespace(estimate=self.np.array([.45, -.08, .93]),
                                                       update_tick=125, pixel=self.np.array([300., 200.]))
        self.adapter.anchors['right'] = self.body.wrists['right'].copy()
        self.adapter.closure['right'] = 1.
        self.adapter.grip_height['right'] = self.body.wrists['right'][2]
        self.adapter.grip_tick['right'] = 0
        self.robot.tick = 125
        self.robot.hands = {'right': {'goal': self.adapter.anchors['right'].copy()}}
        self.adapter.digit_residuals = lambda side: self.np.array([.25, .02, .21])
        _, actions = self.adapter.visual_context()
        self.assertNotIn('right_hand_raise', actions)
        self.assertIn('right_fingers_retry', actions)
        self.adapter.digit_residuals = lambda side: self.np.array([.23, .16, .06])
        for _ in range(5):
            self.assertIsNone(self.adapter.tick())
        self.assertEqual(self.adapter.start('right_hand_raise'), 'accepted')
        self.assertEqual(self.adapter.start('right_hand_raise'), 'accepted')
        self.assertAlmostEqual(self.adapter.anchors['right'][2]-self.adapter.lift_origin_z, .12)
        self.assertNotIn('right_hand_raise', self.adapter.visual_context()[1])
        self.adapter.digit_residuals = lambda side: self.np.array([.25, .02, .21])
        for _ in range(4):
            self.assertIsNone(self.adapter.tick())
        self.assertEqual(self.adapter.tick(), 'grip_support_lost')
        evidence, actions = self.adapter.visual_context()
        self.assertNotIn('right_hand_raise', actions)
        self.assertNotIn('right_fingers_retry', actions)
        self.assertTrue(evidence['right_hold_for_retention_check'])
        self.adapter.grip_pixel['right'] = self.adapter.sensors.landmark.pixel.copy()
        self.assertIn('right_fingers_retry', self.adapter.visual_context()[1])


if __name__ == '__main__':
    unittest.main()
