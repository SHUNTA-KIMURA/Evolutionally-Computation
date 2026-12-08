"""Resumable, versioned comparison sessions. All mutations go through server lock."""
import copy
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .core import atomic_json, breed, initial_population, quality, render, save_best, target_hash


class Session:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.state = json.loads((self.directory / 'session.json').read_text())
        self.target = Image.open(self.directory / 'target.png').convert('RGB')
        if target_hash(self.target) != self.state['target_sha256']:
            raise ValueError('Target image does not match session')
        self.rng = np.random.default_rng()
        self.rng.bit_generator.state = self.state['rng']

    @classmethod
    def create(cls, directory, target, mode='iec', seed=6, triangles=24,
               population=8, questions=24, warmup=5, participant='self', candidates=None, credit=''):
        directory = Path(directory)
        if (directory / 'session.json').exists():
            raise ValueError('Session already exists; use serve to resume or another output directory')
        if mode not in ('iec', 'collect', 'evaluate'):
            raise ValueError('Unknown session mode')
        if population < 4 or triangles < 1 or questions < 1 or warmup < 0:
            raise ValueError('Require population >= 4, triangles >= 1, questions >= 1, warmup >= 0')
        rng = np.random.default_rng(seed)
        pop = initial_population(rng, population, triangles, target)
        pool = []
        pool_generations = []
        # Collect only the final fifth of the GA run, never the rough early pool.
        snapshot_steps = set(np.linspace(warmup * 4 // 5, warmup, 5, dtype=int))
        for step in range(warmup + 1):
            if mode == 'collect' and step in snapshot_steps:
                pool.extend(g.tolist() for g in pop)
                pool_generations.extend([step] * len(pop))
            if step < warmup:
                pop = breed(pop, [quality(g, target) for g in pop], rng)
        sources = []
        if mode == 'evaluate':
            if not candidates or len(candidates) < 2:
                raise ValueError('Evaluation needs at least two best.json files')
            pool = []
            for path in candidates:
                item = json.loads(Path(path).read_text())
                if item['target_sha256'] != target_hash(target):
                    raise ValueError('All evaluation candidates must use the same prepared target')
                genome = np.asarray(item['genome'], dtype=float)
                if genome.ndim != 2 or genome.shape[1] != 10 or not np.isfinite(genome).all():
                    raise ValueError('Invalid evaluation genome')
                pool.append(genome.tolist())
                sources.append(dict(path=str(Path(path).resolve()), method=item['method']))
        elif mode == 'iec':
            pool = pop.tolist()
        elif mode == 'collect':
            # Elites recur across snapshots; do not ask people to compare exact duplicates.
            unique = {}
            best_quality = max(quality(g, target) for g in pop)
            for g, step in zip(pool, pool_generations):
                if quality(g, target) >= best_quality - .025:
                    unique.setdefault(render(g, target).tobytes(), (g, step))
            pool = [item[0] for item in unique.values()]
            pool_generations = [item[1] for item in unique.values()]
            if len(pool) < 2:
                raise ValueError('Not enough distinct rendered candidates for collection')
        pairs = []
        if mode != 'iec':
            pairs = [(i, j) for i in range(len(pool)) for j in range(i + 1, len(pool))]
            rng.shuffle(pairs)
            pairs = pairs[:questions]
        directory.mkdir(parents=True, exist_ok=True)
        target.save(directory / 'target.png')
        state = dict(schema=1, mode=mode, participant=participant, seed=seed, credit=credit,
                     target_sha256=target_hash(target), triangles=triangles,
                     warmup=warmup, target_size=list(target.size),
                     initialization=('edge-delaunay-image-color-v1' if triangles >= 8 and triangles % 2 == 0
                                     else 'jittered-grid-image-color-v1'),
                     collection_window='last-20-percent', collection_mae_tolerance=.025,
                     pool_generations=pool_generations if mode == 'collect' else [],
                     population=population, budget=questions if mode == 'iec' else len(pairs),
                     generation=0, pool=pool, pairs=pairs, sources=sources,
                     answers=[], version=0, champion=0, challenger=1,
                     votes=[0.] * len(pool), rng=rng.bit_generator.state, current=None)
        atomic_json(directory / 'session.json', state)
        session = cls(directory)
        session._set_pair()
        session.save()
        save_best(directory / 'baseline', pop[np.argmax([quality(g, target) for g in pop])], target,
                  'ga-mae', seed=seed, warmup=warmup)
        return session

    def save(self):
        self.state['rng'] = self.rng.bit_generator.state
        atomic_json(self.directory / 'session.json', self.state)

    def _set_pair(self):
        s = self.state
        if len(s['answers']) >= s['budget']:
            s['current'] = None
            return
        pair = ([s['champion'], s['challenger']] if s['mode'] == 'iec'
                else list(s['pairs'][len(s['answers'])]))
        if self.rng.random() < .5:
            pair.reverse()
        s['current'] = pair

    def public(self):
        s = self.state
        return dict(mode=s['mode'], answered=len(s['answers']), budget=s['budget'],
                    generation=s['generation'], version=s['version'], done=s['current'] is None)

    def answer(self, version, choice, persist=True):
        s = self.state
        if type(version) is not int or version != s['version'] or s['current'] is None:
            raise ValueError('古い画面です。再読み込みしてください。')
        if choice not in ('left', 'right', 'tie', 'skip'):
            raise ValueError('Invalid choice')
        left, right = s['current']
        record = dict(index=len(s['answers']), generation=s['generation'], left=left, right=right,
                      choice=choice, timestamp=datetime.now(timezone.utc).isoformat())
        # IEC populations change. Preserve the exact genomes the user saw.
        if s['mode'] == 'iec':
            record.update(left_genome=copy.deepcopy(s['pool'][left]),
                          right_genome=copy.deepcopy(s['pool'][right]))
        s['answers'].append(record)
        if s['mode'] == 'iec':
            if choice in ('left', 'right'):
                winner = left if choice == 'left' else right
                s['votes'][winner] += 1
            elif choice == 'tie':
                winner = int(self.rng.choice([left, right]))
                s['votes'][left] += .5
                s['votes'][right] += .5
            else:
                winner = s['champion']
            s['champion'] = winner
            # Save selected current candidate even if budget ends mid-generation.
            save_best(self.directory / 'iec', s['pool'][winner], self.target, 'iec',
                      judgments=len(s['answers']), participant=s['participant'])
            s['challenger'] += 1
            if s['challenger'] >= len(s['pool']) and len(s['answers']) < s['budget']:
                scores = np.asarray(s['votes'])
                scores[winner] = max(scores) + 1
                s['pool'] = breed(np.asarray(s['pool']), scores, self.rng).tolist()
                s.update(generation=s['generation'] + 1, champion=0, challenger=1,
                         votes=[0.] * len(s['pool']))
        s['version'] += 1
        self._set_pair()
        if persist:
            self.save()
        return self.public()

    def image(self, slot, version):
        if version != self.state['version']:
            raise ValueError('Stale image request')
        if slot == 'target':
            return self.target
        if self.state['current'] is None or slot not in ('left', 'right'):
            raise ValueError('No current image')
        index = self.state['current'][0 if slot == 'left' else 1]
        return render(self.state['pool'][index], self.target)
