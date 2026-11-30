import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from luna_sonic.api_config import APISettings
from luna_sonic.sim.g1_api_planner import G1APIPlanner, G1Decision


class ConfigTests(unittest.TestCase):
    def test_file_values_and_secret_redaction(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / '.env'
            path.write_text('OPENAI_API_KEY="test-secret"\nLUNA_MODEL=gpt-6-luna\nOPENAI_BASE_URL=\n')
            settings = APISettings.load(path)
        self.assertEqual(settings.api_key, 'test-secret')
        self.assertEqual(settings.model, 'gpt-6-luna')
        self.assertNotIn('test-secret', repr(settings))
        self.assertEqual(settings.base_url, 'https://api.openai.com/v1')

    def test_blank_credentials_stop_before_client_creation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / '.env'
            path.write_text('OPENAI_API_KEY=\nLUNA_MODEL=gpt-6-luna\n')
            with self.assertRaisesRegex(ValueError, 'OPENAI_API_KEY is empty'):
                APISettings.load(path)


class PlannerTests(unittest.TestCase):
    def fake(self, status='completed', text=None):
        calls = []
        def create(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(status=status, output_text=text, id='response-test',
                                   model='gpt-6-luna', usage=None)
        settings = APISettings('test-secret', 'gpt-6-luna', 'https://api.openai.com/v1')
        client = SimpleNamespace(responses=SimpleNamespace(create=create), close=lambda: None)
        return G1APIPlanner(settings, client), calls

    def test_valid_decision_with_image_records_actual_response(self):
        planner, calls = self.fake(text=json.dumps(dict(skill='approach_table', target='table', rationale='接近目标')))
        result = planner.decide('走到桌边', {'stage': 'initial'}, ['approach_table', 'hold'], b'png-test')
        self.assertEqual(result.skill, 'approach_table')
        self.assertFalse(calls[0]['store'])
        self.assertEqual(calls[0]['input'][0]['content'][1]['type'], 'input_image')
        self.assertEqual(planner.last_record['response_id'], 'response-test')
        self.assertNotIn('test-secret', json.dumps(planner.last_record))
        self.assertNotIn('test-secret', json.dumps(calls))

    def test_cannot_grasp_before_skill_is_available(self):
        planner, _ = self.fake(text=json.dumps(dict(skill='grasp_object', target='object', rationale='抓取')))
        with self.assertRaisesRegex(ValueError, 'unavailable skill'):
            planner.decide('抓取', {'stage': 'initial'}, ['approach_table', 'hold'])

    def test_incomplete_response_does_not_become_action(self):
        planner, _ = self.fake(status='incomplete', text='')
        with self.assertRaisesRegex(ValueError, 'no completed decision'):
            planner.decide('抓取', {}, ['hold'])

    def test_unknown_fields_and_wrong_target_are_rejected(self):
        for value in [dict(skill='hold', target='object', rationale=''),
                      dict(skill='hold', target='none', rationale='', motor_command=[1])]:
            with self.assertRaises(ValueError):
                G1Decision.parse(json.dumps(value), ['hold'])


if __name__ == '__main__':
    unittest.main()
