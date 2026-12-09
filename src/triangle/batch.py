"""Audit downloaded responses, pool each target, run RLHF and a matched-budget GA.

Raw responses and all derived artifacts stay under the ignored results directory.
Held-out results concern respondents on the SAME eight pairs, not unseen images.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .__main__ import train
from .core import atomic_json, breed, features, fit_reward, quality, render, save_best
from .session import Session


TARGETS = {'geometry': '幾何学模様', 'cat': '猫', 'wave': '北斎'}


def collect_responses(template, files):
    """Strict correspondence validation; deduplicate timestamped records, not votes."""
    blueprint = json.loads((template.directory / 'survey.json').read_text())
    records, seen, ids, audit = [], set(), set(), []
    for path in sorted(files):
        raw = json.loads(path.read_text())
        if raw.get('survey_id') != blueprint['id']:
            raise ValueError(f'Wrong questionnaire: {path}')
        answers = raw.get('answers')
        if not isinstance(answers, list) or len(answers) != len(blueprint['pairs']):
            raise ValueError(f'Incomplete response: {path}')
        for i, a in enumerate(answers):
            if (not isinstance(a, dict) or type(a.get('index')) is not int or a['index'] != i
                or a.get('choice') not in ('left', 'right', 'tie', 'skip')
                or not isinstance(a.get('timestamp'), str)):
                raise ValueError(f'Invalid answer in {path}, index {i}')
        normalized = [dict(index=a['index'], choice=a['choice'], timestamp=a['timestamp']) for a in answers]
        digest = hashlib.sha256(json.dumps(normalized, sort_keys=True).encode()).hexdigest()
        duplicate = digest in seen
        audit.append(dict(source=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          response_hash=digest, duplicate=duplicate))
        if duplicate:
            continue
        seen.add(digest)
        identity = raw.get('respondent_id') or digest
        anonymous = hashlib.sha256(identity.encode()).hexdigest()[:16]
        if anonymous in ids:
            raise ValueError(f'Conflicting responses from one respondent in {path}')
        ids.add(anonymous)
        records.append(dict(respondent=anonymous, answers=normalized, source=raw))
    if not records:
        raise ValueError('No responses to train on')
    return records, audit, blueprint


def preference_diagnostics(groups, blueprint, phi):
    """Leave one response file out; report agreement and its majority-vote baseline."""
    x, y, owner, questions = [], [], [], []
    counts = Counter()
    votes = [[] for _ in blueprint['pairs']]
    for group in groups:
        for a, pair in zip(group['answers'], blueprint['pairs']):
            counts[a['choice']] += 1
            if a['choice'] == 'skip':
                continue
            label = {'left': 1., 'right': 0., 'tie': .5}[a['choice']]
            x.append(phi[pair[0]] - phi[pair[1]])
            y.append(label)
            owner.append(group['respondent'])
            questions.append(a['index'])
            votes[a['index']].append(label)
    if len(y) < 2:
        raise ValueError('Too few usable preferences')
    x, y, owner, questions = np.asarray(x), np.asarray(y), np.asarray(owner), np.asarray(questions)
    folds = []
    if len(groups) >= 2:
        for person in sorted(set(owner)):
            test = owner == person
            training = ~test
            if training.sum() < 2:
                continue
            w, _ = fit_reward(x[training], y[training])
            logits = x[test] @ w
            p = 1 / (1 + np.exp(-np.clip(logits, -40, 40)))
            labels = y[test]
            decisive = labels != .5
            majority = []
            for q in questions[test]:
                available = y[training & (questions == q)]
                majority.append(float(available.mean()) if len(available) else .5)
            majority = np.asarray(majority)
            correct = int(np.sum((p[decisive] >= .5) == labels[decisive]))
            baseline = float(np.sum(np.where(majority[decisive] == .5, .5,
                ((majority[decisive] > .5) == labels[decisive]).astype(float))))
            folds.append(dict(respondent=person, decisive=int(decisive.sum()), correct=correct,
                              majority_correct=baseline, brier=float(np.mean((p - labels) ** 2)),
                              log_loss=float(np.mean(np.logaddexp(0, logits) - labels * logits))))
    decisive_count = sum(f['decisive'] for f in folds)
    return dict(response_files=len(groups), unique_pairs=len(blueprint['pairs']), counts=dict(counts),
                usable=int(len(y)), folds=folds,
                held_out_respondent_accuracy=(sum(f['correct'] for f in folds) / decisive_count if decisive_count else None),
                held_out_majority_accuracy=(sum(f['majority_correct'] for f in folds) / decisive_count if decisive_count else None),
                question_votes=[dict(index=i, left=v.count(1.), right=v.count(0.), ties=v.count(.5)) for i, v in enumerate(votes)],
                limitation='Held-out respondents see the same pairs as training. Not unseen-pair or unseen-image validation.'), x, y


def pooled_session(template, groups, blueprint, output):
    output.mkdir(parents=True, exist_ok=False)
    answers = []
    for group in groups:
        for a, pair in zip(group['answers'], blueprint['pairs']):
            answers.append(dict(a, index=len(answers), question_index=a['index'],
                                left=pair[0], right=pair[1], respondent=group['respondent']))
    state = dict(template.state, participant='pooled-anonymous-responses', answers=answers,
                 budget=len(answers), current=None, version=len(answers))
    atomic_json(output / 'session.json', state)
    template.target.save(output / 'target.png')
    for i, group in enumerate(groups):
        atomic_json(output / f'response_{i + 1:02d}.json', group['source'])


def continue_ga(reference, target, count, budget, seed, output):
    """Start every member at the exact shared reference, then evolve under MAE."""
    rng = np.random.default_rng(seed)
    population = np.repeat(reference[None], count, axis=0)
    scores = np.full(count, quality(reference, target))
    evaluations, generation = 0, 0
    history = []
    while evaluations < budget:
        children = breed(population, scores, rng)
        child_scores = scores.copy()
        child_scores[0] = max(scores)
        for i in range(1, count):
            if evaluations >= budget:
                children[i] = population[i]
                continue
            child_scores[i] = quality(children[i], target)
            evaluations += 1
        population, scores = children, child_scores
        generation += 1
        history.append(dict(generation=generation, evaluations=evaluations, best_mae=float(1 - max(scores))))
    best = population[int(np.argmax(scores))]
    save_best(output, best, target, 'ga-mae-continued', seed=seed, search_evaluations=evaluations)
    atomic_json(Path(output) / 'history.json', history)
    return best


def run(args):
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output must be empty; use a new experiment directory')
    if args.steps < 1 or args.batch < 2 or args.sigma <= 0 or len(set(args.seeds)) != len(args.seeds):
        raise ValueError('Invalid experiment parameters')
    # Audit ALL inputs before starting expensive optimization or copying responses.
    audited = {}
    for name, folder in TARGETS.items():
        template = Session(Path(args.templates) / name / 'collect')
        groups, audit, blueprint = collect_responses(template, (Path(args.input) / folder).glob('*.json'))
        audited[name] = (template, groups, audit, blueprint)
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / 'experiment.json', dict(input=str(Path(args.input).resolve()), templates=args.templates,
                seeds=args.seeds, steps=args.steps, batch=args.batch, sigma=args.sigma,
                ga_search_evaluations=1 + args.steps * (args.batch + 1),
                budget_note='GA and RLHF matched on search scoring calls. Reward fitting and shared warmup excluded.',
                code_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}))
    diagnostics, summary = {}, []
    for name, (template, groups, audit, blueprint) in audited.items():
        directory = output / name
        directory.mkdir()
        atomic_json(directory / 'input_audit.json', audit)
        pooled_session(template, groups, blueprint, directory / 'pooled')
        phi = np.array([features(g, template.target) for g in template.state['pool']])
        diag, _, _ = preference_diagnostics(groups, blueprint, phi)
        diagnostics[name] = diag
        atomic_json(directory / 'preferences.json', diag)
        reference = np.asarray(template.state['pool'])[np.argmax([quality(g, template.target) for g in template.state['pool']])]
        save_best(directory / 'shared_start', reference, template.target, 'ga-warmup')
        print(f'{name}: {len(groups)} response files, {diag["usable"]} usable comparisons; starting runs', flush=True)
        for seed in args.seeds:
            rlhf_out = directory / f'rlhf_seed{seed}'
            started = time.perf_counter()
            train(argparse.Namespace(session=str(directory / 'pooled'), output=str(rlhf_out),
                                     steps=args.steps, batch=args.batch, sigma=args.sigma, seed=seed))
            rlhf_seconds = time.perf_counter() - started
            best = json.loads((rlhf_out / 'best.json').read_text())
            reward_model = json.loads((rlhf_out / 'reward.json').read_text())
            history = json.loads((rlhf_out / 'history.json').read_text())
            score = lambda g: float(np.tanh((features(g, template.target) @ np.asarray(reward_model['weights']) - reward_model['center']) / 2))
            ga_out = directory / f'ga_seed{seed}'
            started = time.perf_counter()
            ga = continue_ga(reference, template.target, template.state['population'],
                             1 + args.steps * (args.batch + 1), seed, ga_out)
            ga_seconds = time.perf_counter() - started
            row = dict(target=name, seed=seed, responses=len(groups), comparisons=diag['usable'],
                       start_mae=float(1 - quality(reference, template.target)),
                       rlhf_mae=best['mae'], ga_mae=float(1 - quality(ga, template.target)),
                       rlhf_learned_reward=history[-1]['reward_best'], ga_learned_reward=score(ga),
                       rlhf_seconds=rlhf_seconds, ga_seconds=ga_seconds,
                       search_scores=1 + args.steps * (args.batch + 1))
            summary.append(row)
            atomic_json(directory / f'metrics_seed{seed}.json', row)
            atomic_json(output / 'summary.json', summary)
            print(f'{name} seed={seed} done: start MAE={row["start_mae"]:.4f}, GA={row["ga_mae"]:.4f}, RLHF={row["rlhf_mae"]:.4f}', flush=True)
    with (output / 'summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    atomic_json(output / 'preferences.json', diagnostics)
    preview(output, args.seeds[0])
    atomic_json(output / 'completion.json', dict(complete=True, runs=len(summary), seed_for_preview=args.seeds[0],
                interpretation='Learned reward is not a human final-quality score. IEC and independent final human evaluation remain outstanding.'))
    print(f'Finished all {len(summary)} paired runs: {output}', flush=True)


def preview(output, seed):
    sheet = Image.new('RGB', (1280, 750), '#fffdf8')
    draw = ImageDraw.Draw(sheet)
    for col, label in enumerate(('Target', 'Shared GA start', f'MAE GA / seed {seed}', f'RLHF / seed {seed}')):
        draw.text((col * 320 + 10, 8), label, fill='black')
    for row, name in enumerate(TARGETS):
        images = [Image.open(output / name / 'pooled/target.png'),
                  Image.open(output / name / 'shared_start/best.png'),
                  Image.open(output / name / f'ga_seed{seed}/best.png'),
                  Image.open(output / name / f'rlhf_seed{seed}/best.png')]
        for col, image in enumerate(images):
            tile = ImageOps.contain(image, (300, 200), Image.Resampling.LANCZOS)
            sheet.paste(tile, (col * 320 + (320 - tile.width) // 2, row * 235 + 40))
            draw.text((col * 320 + 10, row * 235 + 26), name, fill='black')
    draw.text((10, 730), 'Cat: Wikipedbeing / CC BY 3.0. Hokusai: The Met / public domain. Source credits: data/triangle/targets/*.json', fill='black')
    sheet.save(output / 'comparison.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--templates', default='results/triangle_ready')
    parser.add_argument('--output', required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[6, 7, 8])
    parser.add_argument('--steps', type=int, default=80)
    parser.add_argument('--batch', type=int, default=24)
    parser.add_argument('--sigma', type=float, default=.06)
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
