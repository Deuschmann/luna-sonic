from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest

from luna_sonic.sim.hmg_tasks import TASKS, TaskDecision
from luna_sonic.sim.hmg_benchmark import aggregate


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


if __name__ == '__main__':
    unittest.main()
