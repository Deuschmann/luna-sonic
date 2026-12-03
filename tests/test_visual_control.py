import unittest
from dataclasses import replace

from luna_sonic.visual_control import CATALOG, Strategy, Ticket, available_actions, changes_finger_closure, validate_choice


class VisualContractTests(unittest.TestCase):
    def setUp(self):
        self.ticket = Ticket(1, 2, 4., (0., 0., .8), 0., ((.2, .2, .9), (.2, -.2, .9)))
        self.strategy = dict(subgoal='Reach the visible tool', target='yellow tool',
                             constraints='Keep fingers open until positioned',
                             allowed_actions=['base_forward', 'right_hand_up'], task_complete=False)

    def test_strategy_cannot_inject_an_unknown_action_or_unbounded_script(self):
        self.assertEqual(Strategy.parse(self.strategy).menu()[0].name, 'hold')
        self.assertEqual(Strategy.parse(self.strategy).menu()[1].name, 'replan')
        for actions in [['run_code'], ['hold']*13, ['hold', 'hold'], [True]]:
            with self.subTest(actions=actions), self.assertRaises(ValueError):
                Strategy.parse(dict(self.strategy, allowed_actions=actions))

    def test_old_strategy_reply_cannot_control_new_task(self):
        now = replace(self.ticket, task_version=2, capture_s=4.2)
        self.assertEqual(self.ticket.stale_reason(now, task_version=2), 'task_changed')

    def test_local_reply_cannot_cross_strategy_handoff(self):
        now = replace(self.ticket, strategy_version=3, capture_s=4.2)
        self.assertEqual(self.ticket.stale_reason(now, task_version=1, strategy_version=3), 'strategy_changed')

    def test_only_compatible_strategy_handoffs_preserve_motion(self):
        first = Strategy.parse(self.strategy)
        self.assertTrue(replace(first, target='Yellow tool ').can_continue(first, 'base_forward'))
        self.assertFalse(replace(first, target='other tool').can_continue(first, 'base_forward'))
        self.assertFalse(replace(first, allowed_actions=('hold',)).can_continue(first, 'base_forward'))
        self.assertFalse(replace(first, task_complete=True).can_continue(first, 'base_forward'))

    def test_late_or_displaced_reply_is_rejected(self):
        cases = [(dict(capture_s=6.1), 'observation_expired'),
                 (dict(base=(.2, 0., .8)), 'base_moved'),
                 (dict(heading=.5), 'body_turned'),
                 (dict(wrists=((.4, .2, .9), (.2, -.2, .9))), 'hands_moved')]
        for change, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(self.ticket.stale_reason(replace(self.ticket, **change), task_version=1), expected)

    def test_fresh_reply_is_accepted_and_angles_wrap(self):
        self.assertIsNone(self.ticket.stale_reason(replace(self.ticket, capture_s=4.1), task_version=1))
        source = replace(self.ticket, heading=3.14)
        self.assertIsNone(source.stale_reason(replace(source, heading=-3.14), task_version=1))

    def test_uncertain_choice_holds_without_fake_success(self):
        r = dict(action='base_forward', probabilities={'hold': .4, 'base_forward': .6})
        self.assertEqual(validate_choice(r, ['hold', 'base_forward'], .7), ('hold', .6))
        self.assertEqual(validate_choice(r, ['hold', 'base_forward'], .5), ('base_forward', .6))

    def test_sft_output_is_explicitly_uncalibrated(self):
        r = dict(action='hold', source='sft', probabilities=None, confidence=None)
        self.assertEqual(validate_choice(r, ['hold'], .7), ('hold', None))
        with self.assertRaises(ValueError):
            validate_choice(dict(r, confidence=1.), ['hold'], .7)

    def test_malformed_model_response_never_executes(self):
        cases = [dict(action='run_code', probabilities={'hold': 1.}),
                 dict(action='hold', probabilities={'hold': float('nan')}),
                 dict(action='hold', probabilities={'hold': .2}),
                 dict(action='hold', probabilities={'hold': True}),
                 dict(action='hold', probabilities={'hold': 1., 'base_forward': 0.})]
        for r in cases:
            with self.subTest(response=r), self.assertRaises(ValueError):
                validate_choice(r, ['hold'], .5)

    def test_motion_menu_contains_only_bounded_generic_primitives(self):
        self.assertTrue(all(p.seconds <= 1. for p in CATALOG.values()))
        self.assertTrue(all(abs(p.amount) <= .025 for p in CATALOG.values() if p.kind == 'hand'))
        self.assertNotIn('grasp_drill', CATALOG)
        self.assertNotIn('task_success', CATALOG)

    def test_visual_capabilities_require_a_grounded_hand(self):
        self.assertNotIn('approach_visible_target', available_actions())
        self.assertIn('right_hand_up', available_actions())
        right = available_actions('right')
        self.assertIn('approach_visible_target', right)
        self.assertIn('right_hand_align', right)
        self.assertNotIn('left_hand_align', right)

    def test_saturated_finger_actions_are_no_ops(self):
        pose = {'left': 0., 'right': 1.}
        self.assertFalse(changes_finger_closure(CATALOG['left_fingers_open'], pose))
        self.assertFalse(changes_finger_closure(CATALOG['right_fingers_close'], pose))
        self.assertTrue(changes_finger_closure(CATALOG['both_fingers_open'], pose))
        self.assertTrue(changes_finger_closure(CATALOG['both_fingers_close'], pose))

    def test_choice_generation_only_allows_the_offered_ids(self):
        import json
        from scripts.vision_jev_worker import choice_token_prefixes

        class ByteTokenizer:
            eos_token_id = 256

            def encode(self, value, add_special_tokens=False):
                return list(value.encode())

        allowed, longest = choice_token_prefixes(ByteTokenizer(), [{'id': 'hold'}, {'id': 'move'}])
        outputs = []
        pending = [()]
        while pending:
            prefix = pending.pop()
            for token in allowed[prefix]:
                if token == 256:
                    outputs.append(json.loads(bytes(prefix))['choice'])
                    self.assertLessEqual(len(prefix)+1, longest)
                else:
                    pending.append((*prefix, token))
        self.assertCountEqual(outputs, ['hold', 'move'])


if __name__ == '__main__':
    unittest.main()
