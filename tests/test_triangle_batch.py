import argparse
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from src.triangle.batch import (TARGETS, collect_responses, continue_ga,
                                pooled_session, run)
from src.triangle.core import quality
from src.triangle.portable import export_survey
from src.triangle.session import Session


class TriangleBatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.target = Image.new('RGB', (16, 12), '#a45323')

    def tearDown(self):
        self.tmp.cleanup()

    def template(self, name='geometry'):
        s = Session.create(self.root / 'templates' / name / 'collect', self.target,
                           mode='collect', triangles=3, population=4, questions=4, warmup=1)
        export_survey(s.directory, self.root / f'{name}.html')
        return s

    def response(self, session, folder, name, minute=0):
        folder.mkdir(parents=True, exist_ok=True)
        blueprint = json.loads((session.directory / 'survey.json').read_text())
        value = dict(survey_id=blueprint['id'], answers=[
            dict(index=i, choice='left' if i % 2 else 'right',
                 timestamp=f'2026-12-09T00:{minute:02d}:{i:02d}Z') for i in range(4)])
        path = folder / name
        path.write_text(json.dumps(value))
        return path

    def test_deduplicate_records_but_keep_identical_votes_with_different_times(self):
        session = self.template()
        folder = self.root / 'responses'
        first = self.response(session, folder, 'one.json')
        self.response(session, folder, 'two.json', minute=1)
        (folder / 'duplicate.json').write_bytes(first.read_bytes())
        groups, audit, blueprint = collect_responses(session, folder.glob('*.json'))
        self.assertEqual(len(groups), 2)
        self.assertEqual(sum(a['duplicate'] for a in audit), 1)
        pooled_session(session, groups, blueprint, self.root / 'pooled')
        pooled = Session(self.root / 'pooled')
        self.assertEqual(len(pooled.state['answers']), 8)
        self.assertEqual(len({a['respondent'] for a in pooled.state['answers']}), 2)
        bad = json.loads(first.read_text())
        bad['survey_id'] = 'another-survey'
        first.write_text(json.dumps(bad))
        with self.assertRaises(ValueError):
            collect_responses(session, [first])

    def test_ga_fixed_budget_and_reproducible_elitism(self):
        session = self.template()
        reference = np.asarray(session.state['pool'][0])
        a = continue_ga(reference, self.target, 4, 17, 6, self.root / 'ga1')
        b = continue_ga(reference, self.target, 4, 17, 6, self.root / 'ga2')
        np.testing.assert_array_equal(a, b)
        self.assertGreaterEqual(quality(a, self.target), quality(reference, self.target))
        history = json.loads((self.root / 'ga1/history.json').read_text())
        self.assertEqual(history[-1]['evaluations'], 17)

    def test_small_end_to_end_batch(self):
        for name, folder in TARGETS.items():
            session = self.template(name)
            self.response(session, self.root / 'input' / folder, 'one.json')
            self.response(session, self.root / 'input' / folder, 'two.json', minute=1)
        args = argparse.Namespace(input=str(self.root / 'input'), templates=str(self.root / 'templates'),
                                  output=str(self.root / 'experiment'), seeds=[6], steps=2, batch=4, sigma=.06)
        run(args)
        output = Path(args.output)
        completion = json.loads((output / 'completion.json').read_text())
        self.assertTrue(completion['complete'])
        self.assertEqual(completion['runs'], 3)
        self.assertTrue((output / 'comparison.png').exists())
        rows = json.loads((output / 'summary.json').read_text())
        self.assertTrue(all(r['search_scores'] == 11 for r in rows))
        self.assertTrue(all(r['comparisons'] == 8 for r in rows))


if __name__ == '__main__':
    unittest.main()
