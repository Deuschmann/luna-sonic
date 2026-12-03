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


if __name__ == '__main__':
    unittest.main()
