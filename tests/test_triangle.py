import argparse
import json
from pathlib import Path
import tempfile
import threading
import unittest
import uuid
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

from src.triangle.core import features, fit_reward, initial_population, policy_step, quality, render, target_hash
from src.triangle.session import Session
from src.triangle.server import make_server
from src.triangle.__main__ import train
from src.triangle.portable import export_survey, import_answers


class TriangleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.target = Image.new('RGB', (16, 12), (220, 60, 30))

    def tearDown(self):
        self.tmp.cleanup()

    def create(self, name='session', **kwargs):
        return Session.create(self.root / name, self.target, population=4,
                              triangles=3, warmup=1, questions=7, **kwargs)

    def test_iec_resume_matches_uninterrupted_and_freezes_answers(self):
        a = self.create('a')
        b = self.create('b')
        for i in range(7):
            choice = ['left', 'tie', 'right', 'skip'][i % 4]
            left = a.state['pool'][a.state['current'][0]]
            a.answer(i, choice)
            self.assertEqual(left, a.state['answers'][-1]['left_genome'])
            b = Session(b.directory)
            b.answer(i, choice)
        for key in ['pool', 'current', 'rng', 'generation', 'votes']:
            self.assertEqual(a.state[key], b.state[key])
        self.assertTrue(a.public()['done'])
        self.assertEqual(a.state['generation'], 2)
        self.assertTrue((a.directory / 'iec' / 'best.png').exists())
        with self.assertRaises(ValueError):
            a.answer(7, 'left')

    def test_stale_or_invalid_answers_do_not_mutate(self):
        s = self.create()
        for version, choice in [(5, 'left'), (0, 'bad'), (False, 'left')]:
            with self.assertRaises(ValueError):
                s.answer(version, choice)
            self.assertEqual(s.state['answers'], [])
        s.answer(0, 'left')
        with self.assertRaises(ValueError):
            s.answer(0, 'right')
        self.assertEqual(len(s.state['answers']), 1)

    def test_render_is_deterministic_and_order_matters(self):
        g = np.zeros((2, 10))
        g[:, :6] = [-5, -5, 5, -5, 0, 5]
        g[0, 6:9] = [5, -5, -5]
        g[1, 6:9] = [-5, -5, 5]
        a = render(g, self.target)
        self.assertEqual(a.size, self.target.size)
        self.assertEqual(a.tobytes(), render(g, self.target).tobytes())
        self.assertNotEqual(a.tobytes(), render(g[::-1], self.target).tobytes())
        self.assertTrue(np.isfinite(features(g, self.target)).all())

    def test_reward_pair_reversal_and_learning(self):
        x = np.array([[1., 0], [-1., 0], [.8, 0], [-.8, 0]])
        y = np.array([1, 0, 1, 0])
        w, losses = fit_reward(x, y)
        reverse, _ = fit_reward(-x, 1-y)
        np.testing.assert_allclose(w, reverse)
        self.assertLess(losses[-1], losses[0])
        self.assertGreater(w[0], 0)
        ties, _ = fit_reward(x, np.full(4, .5))
        np.testing.assert_array_equal(ties, 0)

    def test_reinforce_moves_toward_reward_and_constant_reward_has_no_gradient(self):
        rng = np.random.default_rng(6)
        mean = np.zeros((1, 10))
        actions = rng.normal(size=(5000, 1, 10))
        rewards = actions[:, 0, 0]
        new = policy_step(mean, mean, 1, actions, rewards)
        self.assertGreater(new[0, 0], 0)
        self.assertLess(np.linalg.norm(new[0, 1:]), new[0, 0] / 5)
        np.testing.assert_array_equal(policy_step(mean, mean, 1, actions, np.ones(5000)), mean)

    def test_collect_train_and_blind_evaluation(self):
        s = self.create(mode='collect', participant='pilot')
        for i in range(s.state['budget']):
            s.answer(i, ['left', 'right', 'tie', 'skip'][i % 4])
        out = self.root / 'rlhf'
        args = argparse.Namespace(session=str(s.directory), output=str(out),
                                  seed=6, steps=3, batch=4, sigma=.25)
        train(args)
        reward = json.loads((out / 'reward.json').read_text())
        self.assertEqual(reward['comparisons'], 6)
        self.assertEqual(len(json.loads((out / 'history.json').read_text())), 3)
        self.assertEqual(json.loads((out / 'best.json').read_text())['target_sha256'], target_hash(self.target))
        evaluation = Session.create(self.root / 'eval', self.target, mode='evaluate',
                                    candidates=[out / 'best.json', s.directory / 'baseline' / 'best.json'])
        self.assertEqual(evaluation.public()['budget'], 1)
        self.assertNotIn('sources', evaluation.public())
        args.session = str(evaluation.directory)
        args.output = str(self.root / 'bad')
        with self.assertRaises(ValueError):
            train(args)
        with self.assertRaises(ValueError):
            Session.create(self.root / 'mismatch', Image.new('RGB', (16, 12)), mode='evaluate',
                           candidates=[out / 'best.json', s.directory / 'baseline' / 'best.json'])

    def test_http_state_images_csrf_and_duplicate_submission(self):
        s = self.create()
        server = make_server(s.directory, port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f'http://127.0.0.1:{server.server_port}'
        try:
            with urlopen(base + '/') as r:
                html = r.read().decode()
            token = html.split('const token=')[1].split(';')[0].strip('"')
            with urlopen(base + '/image/left?v=0') as r:
                self.assertTrue(r.read().startswith(b'\x89PNG'))
            payload = json.dumps(dict(version=0, choice='left')).encode()
            request = Request(base + '/api/answer', data=payload,
                              headers={'Content-Type': 'application/json'})
            with self.assertRaises(HTTPError) as error:
                urlopen(request)
            self.assertEqual(error.exception.code, 403)
            error.exception.close()
            request.add_header('X-Session-Token', token)
            with urlopen(request) as r:
                self.assertEqual(json.load(r)['answered'], 1)
            with self.assertRaises(HTTPError) as error:
                urlopen(request)
            self.assertEqual(error.exception.code, 400)
            error.exception.close()
            with urlopen(base + '/api/state') as r:
                self.assertEqual(json.load(r)['answered'], 1)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_portable_roundtrip_and_malformed_import_is_atomic(self):
        s = self.create(mode='collect')
        output = self.root / 'survey.html'
        export_survey(s.directory, output)
        html = output.read_text()
        self.assertIn('data:image/png;base64,', html)
        self.assertNotIn('__PAYLOAD__', html)
        self.assertNotIn('__CREDIT__', html)
        blueprint = json.loads((s.directory / 'survey.json').read_text())
        answers = [dict(index=i, choice='left', timestamp='2026-12-09T00:00:00Z')
                   for i in range(s.state['budget'])]
        source = self.root / 'answers.json'
        source.write_text(json.dumps(dict(survey_id=blueprint['id'], answers=answers[:-1])))
        with self.assertRaises(ValueError):
            import_answers(s.directory, source)
        self.assertEqual(Session(s.directory).state['answers'], [])
        source.write_text(json.dumps(dict(survey_id=blueprint['id'], answers=answers)))
        import_answers(s.directory, source)
        imported = Session(s.directory)
        self.assertTrue(imported.public()['done'])
        for pair, answer in zip(blueprint['pairs'], imported.state['answers']):
            self.assertEqual(pair, [answer['left'], answer['right']])
            self.assertIn('responded_at', answer)
        with self.assertRaises(ValueError):
            import_answers(s.directory, source)

    def test_adaptive_mesh_reproducible_and_better_than_random_shapes(self):
        from src.triangle.core import make_demo, load_target
        path = self.root / 'target.png'
        make_demo(path)
        target = load_target(path, 48)
        a = initial_population(np.random.default_rng(6), 4, 32, target)
        b = initial_population(np.random.default_rng(6), 4, 32, target)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.shape, (4, 32, 10))
        random = initial_population(np.random.default_rng(6), 4, 32)
        self.assertGreater(np.mean([quality(g, target) for g in a]),
                           np.mean([quality(g, target) for g in random]) + .05)

    def test_collect_uses_late_candidates_with_quality_floor(self):
        s = Session.create(self.root / 'late', self.target, mode='collect',
                           triangles=8, population=4, warmup=10, questions=4)
        self.assertTrue(all(step >= 8 for step in s.state['pool_generations']))
        baseline = json.loads((s.directory / 'baseline/best.json').read_text())
        self.assertTrue(all(1 - quality(g, self.target) <= baseline['mae'] + .025 + 1e-12
                            for g in s.state['pool']))

    def test_shared_survey_keeps_respondents_separate_and_refuses_overwrite(self):
        s = self.create(mode='collect')
        export_survey(s.directory, self.root / 'shared.html')
        blueprint = json.loads((s.directory / 'survey.json').read_text())
        source = self.root / 'response.json'
        imported = []
        for choice in ('left', 'right'):
            data = dict(survey_id=blueprint['id'], respondent_id=str(uuid.uuid4()),
                        answers=[dict(index=i, choice=choice, timestamp='2026-12-09T00:00:00Z')
                                 for i in range(s.state['budget'])])
            source.write_text(json.dumps(data))
            destination = import_answers(s.directory, source)
            imported.append(destination)
            response = Session(destination)
            self.assertEqual(response.state['participant'], data['respondent_id'])
            self.assertTrue(all(a['choice'] == choice for a in response.state['answers']))
            before = (destination / 'session.json').read_bytes()
            with self.assertRaises(ValueError):
                import_answers(s.directory, source)
            self.assertEqual(before, (destination / 'session.json').read_bytes())
        self.assertNotEqual(*imported)
        self.assertEqual(Session(s.directory).state['answers'], [])
        data['respondent_id'] = '../../escape'
        source.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            import_answers(s.directory, source)


if __name__ == '__main__':
    unittest.main()
