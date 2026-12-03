"""Checks that aggregation rejects corrupted or incomplete experiment runs."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import summarize_results as summary


class SummaryValidationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / 'example'
        self.path.mkdir()
        self.dataset = [{'answers': ['x', 'y'], 'correct_answer_index': 1},
                        {'answers': ['x', 'y'], 'correct_answer_index': 0}]
        self.rows = [{'index': 0, 'answer': 'B', 'expected': 'B', 'correct': True, 'seconds': 0.1},
                     {'index': 1, 'answer': 'B', 'expected': 'A', 'correct': False, 'seconds': 0.3}]
        (self.path / 'metadata.json').write_text(
            json.dumps({'dataset_sha256': summary.DATASET_SHA256}), encoding='utf-8')
        self.run_spec = patch.dict(summary.RUNS, {'example': ('Example', 'Q4', 'test')})
        self.run_spec.start()
        self.addCleanup(self.run_spec.stop)

    def write_rows(self):
        (self.path / 'answers.jsonl').write_text(
            ''.join(json.dumps(row) + '\n' for row in self.rows), encoding='utf-8')

    def test_aggregate_complete_run(self):
        self.write_rows()
        result = summary.summarize(self.path, self.dataset)
        self.assertEqual((result['questions'], result['correct'], result['valid']), (2, 1, 2))
        self.assertEqual(result['accuracy'], 0.5)
        self.assertAlmostEqual(result['mean_response_seconds'], 0.2)

    def test_duplicate_index_is_rejected(self):
        self.rows[1]['index'] = 0
        self.write_rows()
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            summary.summarize(self.path, self.dataset)

    def test_wrong_expected_answer_is_rejected(self):
        self.rows[0]['expected'] = 'A'
        self.write_rows()
        with self.assertRaisesRegex(ValueError, 'expected answer mismatch'):
            summary.summarize(self.path, self.dataset)

    def test_incomplete_run_is_rejected(self):
        self.rows.pop()
        self.write_rows()
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            summary.summarize(self.path, self.dataset)


if __name__ == '__main__':
    unittest.main()
