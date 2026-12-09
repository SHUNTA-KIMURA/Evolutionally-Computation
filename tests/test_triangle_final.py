import json
from pathlib import Path
import re
import tempfile
import unittest
import uuid

import numpy as np
from PIL import Image

from src.triangle.core import atomic_json, save_best
from src.triangle.final_survey import INSTRUCTION, LABELS, build, decode_reply


class FinalSurveyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.experiment = self.root / 'experiment'
        self.prepared = self.root / 'prepared'
        self.key = self.root / 'private/manifest.json'
        self.page = self.root / 'public/index.html'
        target = Image.new('RGB', (16, 12), '#a45323')
        for name in LABELS:
            directory = self.experiment / name / 'pooled'
            directory.mkdir(parents=True)
            target.save(directory / 'target.png')
            iec = self.prepared / name / 'iec'
            iec.mkdir(parents=True)
            atomic_json(iec / 'session.json', dict(current=None, answers=[{}], budget=1, credit='Fixture credit'))
            for i, path in enumerate((self.experiment / name / 'ga_seed6', iec / 'iec', self.experiment / name / 'rlhf_seed6')):
                save_best(path, np.full((3, 10), i * .1), target, ('ga', 'iec', 'rlhf')[i])

    def tearDown(self):
        self.tmp.cleanup()

    def build(self):
        return build(self.experiment, self.prepared, self.key, self.page)

    def test_public_payload_has_only_blind_codes_and_images(self):
        manifest = self.build()
        html = self.page.read_text()
        self.assertIn(INSTRUCTION, html)
        self.assertIn('返信文をコピー', html)
        payload = json.loads(re.search(r'const survey=(.*?);\nfunction shuffle', html, re.S)[1])
        self.assertEqual(len(payload['questions']), 3)
        codes = []
        for q in payload['questions']:
            self.assertEqual(set(q), {'id', 'label', 'target', 'credit', 'candidates'})
            self.assertEqual(len(q['candidates']), 3)
            for c in q['candidates']:
                self.assertEqual(set(c), {'code', 'image'})
                self.assertTrue(c['image'].startswith('data:image/png;base64,'))
                codes.append(c['code'])
        self.assertEqual(len(set(codes)), 9)
        second = self.build()
        self.assertEqual(manifest, second)

    def test_copied_message_decodes_using_private_key(self):
        manifest = self.build()
        person = str(uuid.uuid4())
        lines = ['三角近似の最終評価', f'評価セット：{manifest["survey_id"]}', f'回答ID：{person}']
        for q in manifest['questions']:
            lines.append(f'{q["label"]}：B［{q["candidates"][2]["code"]}］')
        text = '\n'.join(lines)
        result = decode_reply(manifest, text)
        self.assertEqual(result['respondent_id'], person)
        self.assertTrue(all(a['method'] == 'rlhf' and a['displayed_choice'] == 'B' for a in result['answers']))
        with self.assertRaises(ValueError):
            decode_reply(manifest, text.replace(manifest['survey_id'], 'wrong-set'))
        with self.assertRaises(ValueError):
            decode_reply(manifest, text.replace(manifest['questions'][0]['candidates'][2]['code'], 'ZZZZ'))

    def test_rejects_changed_sources_and_incomplete_iec(self):
        manifest = self.build()
        path = Path(manifest['questions'][0]['candidates'][0]['path'])
        Image.new('RGB', (16, 12), 'white').save(path)
        with self.assertRaises(ValueError):
            self.build()
        state_path = self.prepared / 'cat/iec/session.json'
        atomic_json(state_path, dict(current=[0, 1], answers=[], budget=1))
        with self.assertRaises(ValueError):
            build(self.experiment, self.prepared, self.root / 'new-key.json', self.root / 'new.html')


if __name__ == '__main__':
    unittest.main()
