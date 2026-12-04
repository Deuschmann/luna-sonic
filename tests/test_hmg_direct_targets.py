import math
import unittest

from luna_sonic.sim.hmg_direct_targets import choice_targets, parse_targets


class DirectTargetsTests(unittest.TestCase):
    def test_limits_are_applied_to_both_motion_vectors(self):
        command = parse_targets('{"walk":[1,1],"wrist":[0,0,1],"grip":0.5}')
        self.assertAlmostEqual(math.hypot(*command['walk']), .24)
        self.assertAlmostEqual(math.hypot(*command['wrist']), .08)
        self.assertEqual(command['grip'], .5)

    def test_invalid_targets_are_rejected(self):
        for raw in ('{"choice":"walk"}', '{"walk":[NaN,0],"wrist":[0,0,0],"grip":0}',
                    '{"walk":[0,0],"wrist":[0,0,0],"grip":true}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_targets(raw)

    def test_generic_motion_preserves_current_grip(self):
        self.assertEqual(choice_targets('walk_forward', 1),
                         {'walk': [.24, 0], 'wrist': [0, 0, 0], 'grip': 1})
        self.assertEqual(choice_targets('hand_up', 1),
                         {'walk': [0, 0], 'wrist': [0, 0, .05], 'grip': 1})
        self.assertEqual(choice_targets('open', 1)['grip'], 0)
