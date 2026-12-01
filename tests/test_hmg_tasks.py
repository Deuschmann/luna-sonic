from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest

from luna_sonic.sim.hmg_tasks import TASKS, TaskDecision
from luna_sonic.sim.hmg_benchmark import aggregate, request_with_retry, RequestBudgetExceeded, safe_error_chain


class HMGContractTests(unittest.TestCase):
    def parse(self, **changes):
        return TaskDecision.parse(json.dumps(asdict(TaskDecision.idle()) | changes))

    def test_both_hands_and_independent_heading(self):
        decision = self.parse(mode='slow_walk', speed=.2, movement_yaw=1., facing_yaw=0.,
                              left_grasp_position=[1,.2,.8], left_wrist_quaternion=[1,0,0,0],
                              right_grasp_position=[1,-.2,.8], right_wrist_quaternion=[1,0,0,0])
        self.assertNotEqual(decision.planner_command()[2], decision.planner_command()[3])
        self.assertEqual(decision.right_grasp_position, [1,-.2,.8])

    def test_reject_bad_commands_before_any_execution(self):
        changes = [dict(seconds=float('nan')), dict(height=float('inf')), dict(height=True),
                   dict(mode='walk', speed=0), dict(done='false'), dict(right_hand_closure=2),
                   dict(left_grasp_position=[1,0,.8]), dict(joint_targets=[0]*29),
                   dict(right_grasp_position=[1,False,.8], right_wrist_quaternion=[1,0,0,0]),
                   dict(right_grasp_position=[1,0,.8], right_wrist_quaternion=[0,0,0,0])]
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.parse(**change)

    def test_all_nine_and_schema_fields(self):
        self.assertEqual(len(TASKS), 9)
        self.assertEqual(set(TaskDecision.schema()['required']), set(asdict(TaskDecision.idle())))

    def test_summary_retains_failure_and_pending(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            tasks = list(TASKS)[:2]
            (root/tasks[0]).mkdir()
            (root/tasks[0]/'result.json').write_text(json.dumps({'outcome':'simulation_error',
                                                              'success':False, 'error':{'type':'RuntimeError'}}))
            summary = aggregate(root,tasks)
            self.assertEqual(summary['completed'], 1)
            self.assertEqual(summary['successes'], 0)
            self.assertEqual(summary['tasks'][1]['outcome'], 'pending')
            (root/tasks[1]).mkdir()
            (root/tasks[1]/'result.json').write_text(json.dumps({'outcome':'running'}))
            self.assertEqual(aggregate(root,tasks)['completed'],1)

    def test_transport_retry_counts_requests_but_returns_one_decision(self):
        state = {'api_calls_started':0, 'api_calls_completed':0}
        error = type('APIConnectionError',(Exception,),{})
        attempts = iter([error(), 'decision'])
        def call():
            value = next(attempts)
            if isinstance(value,Exception): raise value
            return value
        result = request_with_retry(call,state,3,2,lambda:None,sleep=lambda _:None)
        self.assertEqual(result,'decision')
        self.assertEqual(state['api_calls_started'],2)
        self.assertEqual(state['api_calls_completed'],1)

    def test_retry_cannot_exceed_request_budget(self):
        state = {'api_calls_started':0, 'api_calls_completed':0}
        error = type('APIConnectionError',(Exception,),{})
        def call(): raise error()
        with self.assertRaises(RequestBudgetExceeded):
            request_with_retry(call,state,1,2,lambda:None,sleep=lambda _:None)
        self.assertEqual(state['api_calls_started'],1)

    def test_invalid_decision_is_not_retried(self):
        state = {'api_calls_started':0, 'api_calls_completed':0}
        def call(): raise ValueError('invalid motion')
        with self.assertRaises(ValueError):
            request_with_retry(call,state,3,2,lambda:None,sleep=lambda _:None)
        self.assertEqual(state['api_calls_started'],1)

    def test_network_diagnostics_redact_credentials_and_keep_cause(self):
        error = RuntimeError('request failed: fake-private-key')
        error.__cause__ = OSError(111,'connect https://user:password@localhost failed')
        chain = safe_error_chain(error,('fake-private-key',))
        text = json.dumps(chain)
        self.assertNotIn('fake-private-key',text)
        self.assertNotIn('user:password',text)
        self.assertEqual(chain[1]['errno'],111)


if __name__ == '__main__':
    unittest.main()
