import math
import unittest

from luna_sonic.sim.hmg_direct_targets import choice_sample, choice_targets, excluded_actions, parse_targets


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

    def test_feedback_excludes_only_repeated_failures_and_redundant_open(self):
        events = [dict(action='walk_forward', status='blocked'),
                  dict(action='hand_left', status='reached'),
                  dict(action='walk_forward', status='blocked')]
        sample = choice_sample('pick up the drill', {}, 'image.png', 'walk_forward',
                               events, excluded_actions(events, 0))
        options = {item['id'] for item in sample['options']}
        self.assertEqual(sample['allowed_history'], events)
        self.assertNotIn('walk_forward', options)
        self.assertNotIn('open', options)
        self.assertIn('hand_left', options)
        self.assertIn('wrist_left', options)
        self.assertEqual(choice_targets('wrist_left', 1)['grip'], 1)
