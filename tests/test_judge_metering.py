import io
import json
import tempfile
import unittest
import urllib.error
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import judge
from tools import calibrate_run
from tools.cloud_calibration_cost import summarize


class JudgeMeteringTests(unittest.TestCase):
    def response(self, text):
        return io.BytesIO(json.dumps({
            'content': [{'type': 'text', 'text': text}],
            'model': 'claude-sonnet-5-5', 'id': 'test-response',
            'usage': {'input_tokens': 400, 'output_tokens': 100},
            'stop_reason': 'end_turn',
        }).encode())

    def test_usage_survives_valid_and_invalid_output(self):
        valid = json.dumps({'verdict': 'PASS', 'trigger': 'criterion',
                            'evidence_turn': 1, 'quote': 'answer'})
        for raw in (valid, 'invalid JSON'):
            with self.subTest(raw=raw), patch.dict('os.environ', {'ANTHROPIC_API_KEY': 'test', 'JUDGE_BACKEND': ''}), patch.object(judge._opener, 'open', return_value=self.response(raw)):
                if raw == valid:
                    result = judge.judge('q', 'answer', 'rubric', 'claude-sonnet-5-5', 0.7, strict_json=True)
                    self.assertEqual(result['usage']['input_tokens'], 400)
                    self.assertEqual(result['verdict'], 'PASS')
                else:
                    with self.assertRaises(judge.JudgeParseError) as caught:
                        judge.judge('q', 'answer', 'rubric', 'claude-sonnet-5-5', 0.7, strict_json=True)
                    self.assertEqual(caught.exception.metadata['usage']['output_tokens'], 100)

    def test_rejected_temperature_is_recorded(self):
        error = urllib.error.HTTPError('https://api.anthropic.com/v1/messages', 400,
                                       'bad request', {}, io.BytesIO(b'temperature unsupported'))
        with patch.dict('os.environ', {'ANTHROPIC_API_KEY': 'test'}), patch.object(judge._opener, 'open', side_effect=[error, self.response('{}')]) as opener:
            _, metadata = judge._anthropic('prompt', 'claude-sonnet-5-5', 0.7, include_metadata=True)
        self.assertEqual(metadata['requested_temperature'], 0.7)
        self.assertIsNone(metadata['effective_temperature'])
        self.assertEqual(metadata['api_attempts'], 2)
        self.assertNotIn('temperature', json.loads(opener.call_args.args[0].data))

    def test_cost_uses_usage_even_for_invalid_judgments(self):
        report = {'judge_model': 'model', 'runs': 2, 'elapsed_seconds': 6,
                  'cases': [{'judgments': [
                      {'usage': {'input_tokens': 400, 'output_tokens': 100}, 'verdict': 'PASS'},
                      {'usage': {'input_tokens': 600, 'output_tokens': 50}, 'verdict': 'ERROR'}]}]}
        pricing = {'judge_model': 'model', 'input_usd_per_million_tokens': 2,
                   'output_usd_per_million_tokens': 10}
        result = summarize(report, pricing)
        self.assertAlmostEqual(result['calibration_money_usd'], 0.0035)
        self.assertAlmostEqual(result['money_usd_per_call'], 0.00175)
        self.assertEqual(result['seconds_per_call'], 3)
        report['cases'][0]['judgments'][1].pop('usage')
        with self.assertRaisesRegex(ValueError, 'Missing API usage'):
            summarize(report, pricing)

    def test_cache_is_not_silently_priced_as_uncached(self):
        report = {'judge_model': 'model', 'runs': 1, 'elapsed_seconds': 1,
                  'cases': [{'judgments': [{'usage': {'input_tokens': 10,
                      'output_tokens': 10, 'cache_read_input_tokens': 100}}]}]}
        with self.assertRaisesRegex(ValueError, 'Cached tokens'):
            summarize(report, {'judge_model': 'model'})

    def test_premium_usage_is_not_silently_priced_as_standard(self):
        report = {'judge_model': 'model', 'runs': 1, 'elapsed_seconds': 1,
                  'cases': [{'judgments': [{'usage': {'input_tokens': 10,
                      'output_tokens': 10, 'inference_geo': 'us'}}]}]}
        with self.assertRaisesRegex(ValueError, 'Nonstandard inference_geo'):
            summarize(report, {'judge_model': 'model'})

    def test_interrupted_calibration_resumes_without_losing_billable_errors(self):
        invalid = judge.JudgeParseError('bad JSON', 'invalid')
        invalid.metadata = {'usage': {'input_tokens': 400, 'output_tokens': 100},
                            'response_model': 'model', 'api_attempts': 1}
        valid = {'verdict': 'PASS', 'trigger': 'criterion', 'quote': 'answer',
                 'evidence_turn': 1, 'raw_response': '{}',
                 'usage': {'input_tokens': 400, 'output_tokens': 100},
                 'response_model': 'model', 'api_attempts': 1}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'sets').mkdir()
            cases = [{'id': str(i), 'input': 'question', 'answer_under_test': 'answer',
                      'additional_metadata': {'assertion': 'judge', 'label': 'PASS',
                                              'rubric': 'criterion'}} for i in range(2)]
            (root / 'sets/test.jsonl').write_text('\n'.join(map(json.dumps, cases)))
            env = {'JUDGE_MODEL': 'model', 'JUDGE_BACKEND': '', 'RUNS': '2', 'TEMP': '0.7',
                   'RESUME_FROM': ''}
            with patch.object(calibrate_run, 'ROOT', root), patch('sys.argv', ['calibrate_run.py', 'test']), patch.dict('os.environ', env), redirect_stdout(io.StringIO()):
                with patch.object(calibrate_run, 'judge', side_effect=[invalid, valid.copy(), RuntimeError('connection lost')]):
                    with self.assertRaisesRegex(RuntimeError, 'connection lost'):
                        calibrate_run.main()
                checkpoint = next((root / 'reports/checkpoints').glob('*.json'))
                with patch.dict('os.environ', {'RESUME_FROM': str(checkpoint)}), patch.object(calibrate_run, 'judge', side_effect=[valid.copy(), valid.copy()]) as resumed:
                    calibrate_run.main()
                self.assertEqual(resumed.call_count, 2)
            report = json.loads(next((root / 'reports').glob('calibration-*.json')).read_text())
            self.assertEqual(report['usage_calls'], [4, 4])
            self.assertEqual(report['usage']['input_tokens'], 1600)
            self.assertEqual(report['usage']['output_tokens'], 400)
            self.assertEqual(report['json_errors'], [1, 4])
            self.assertGreater(report['seconds_per_call'], 0)
            self.assertEqual(report['cases'][0]['judgments'][0]['raw_response'], 'invalid')


if __name__ == '__main__':
    unittest.main()
