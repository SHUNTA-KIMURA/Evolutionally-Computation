"""python -m src.triangle --help"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .core import (atomic_json, features, fit_reward, load_target, make_demo,
                   policy_step, quality, save_best, target_hash)
from .session import Session
from .server import serve
from .portable import export_survey, import_answers


def train(args):
    session = Session(args.session)
    s, target = session.state, session.target
    if s['mode'] != 'collect':
        raise ValueError('Train only on collect sessions; final evaluation data must remain separate')
    usable = [a for a in s['answers'] if a['choice'] != 'skip']
    if len(usable) < 2:
        raise ValueError('Need at least two non-skipped comparisons (pilot only; more data recommended)')
    if args.steps < 1 or args.batch < 2 or args.sigma <= 0:
        raise ValueError('Require steps >= 1, batch >= 2, sigma > 0')
    out = Path(args.output)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Output must be empty; choose a new output directory')
    pool = np.asarray(s['pool'])
    phi = np.array([features(g, target) for g in pool])
    x = np.array([phi[a['left']] - phi[a['right']] for a in usable])
    y = np.array([{'left': 1., 'right': 0., 'tie': .5}[a['choice']] for a in usable])
    weights, losses = fit_reward(x, y)
    # Initial policy is centered at the best MAE candidate already in the pool.
    start = int(np.argmax([quality(g, target) for g in pool]))
    mean = pool[start].copy()
    reference = mean.copy()
    rng = np.random.default_rng(args.seed)
    history = []
    best = mean.copy()
    # Bound learned reward to avoid unbounded linear-score exploitation.
    center = float(phi[start] @ weights)
    def reward(g):
        return float(np.tanh((features(g, target) @ weights - center) / 2))
    best_reward = reward(best)
    for step in range(args.steps):
        actions = mean + rng.normal(0, args.sigma, (args.batch, *mean.shape))
        rewards = np.array([reward(g) for g in actions])
        mean = policy_step(mean, reference, args.sigma, actions, rewards)
        candidate = actions[int(np.argmax(rewards))]
        r = float(max(rewards))
        if r > best_reward:
            best, best_reward = candidate.copy(), r
        r_mean = reward(mean)
        if r_mean > best_reward:
            best, best_reward = mean.copy(), r_mean
        history.append(dict(step=step + 1, reward_mean=float(rewards.mean()),
                            reward_best=best_reward,
                            policy_kl=float(np.sum((mean - reference) ** 2) / (2 * args.sigma ** 2))))
        if step == 0 or (step + 1) % 20 == 0 or step + 1 == args.steps:
            print(f'RLHF seed={args.seed}: {step + 1}/{args.steps}, learned reward={best_reward:.5f}', flush=True)
    out.mkdir(parents=True, exist_ok=True)
    save_best(out, best, target, 'rlhf-bandit', seed=args.seed, comparisons=len(usable))
    target.save(out / 'target.png')
    atomic_json(out / 'reward.json', dict(weights=weights.tolist(), center=center,
                target_sha256=target_hash(target), participant=s['participant'],
                training_loss_initial=losses[0], training_loss_final=losses[-1],
                comparisons=len(usable), evaluation='training fit only; no held-out quality estimate'))
    atomic_json(out / 'policy.json', dict(mean=mean.tolist(), reference=reference.tolist(),
                sigma=args.sigma, algorithm='one-step Gaussian REINFORCE',
                learning_rate=.02, kl_weight=.02, batch=args.batch, steps=args.steps,
                seed=args.seed, rng=rng.bit_generator.state))
    atomic_json(out / 'history.json', history)
    source = (Path(args.session) / 'session.json').read_bytes()
    atomic_json(out / 'provenance.json', dict(source=str(Path(args.session).resolve()),
                session_sha256=hashlib.sha256(source).hexdigest(),
                source_session=json.loads(source),
                files_sha256={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                              for name in ('core.py', 'session.py', '__main__.py')}))
    print(f'Saved RLHF pilot to {out}; {len(usable)} comparisons. Validate with a separate evaluate session.')


def main():
    parser = argparse.ArgumentParser(description='Assignment 06: triangle GA, IEC and offline-feedback RLHF pilot')
    sub = parser.add_subparsers(dest='command', required=True)
    demo = sub.add_parser('demo', help='Create an original geometric target fixture')
    demo.add_argument('--output', required=True)
    init = sub.add_parser('init', help='Prepare a comparison session')
    init.add_argument('--target', required=True)
    init.add_argument('--output', required=True)
    init.add_argument('--mode', choices=['iec', 'collect', 'evaluate'], default='iec')
    init.add_argument('--participant', default='self')
    init.add_argument('--seed', type=int, default=6)
    init.add_argument('--size', type=int, default=64)
    init.add_argument('--triangles', type=int, default=24)
    init.add_argument('--population', type=int, default=8)
    init.add_argument('--questions', type=int, default=24)
    init.add_argument('--warmup', type=int, default=5)
    init.add_argument('--candidates', nargs='+', help='best.json files, evaluate mode only')
    init.add_argument('--credit', help='Image attribution; defaults to adjacent .json metadata credit')
    server = sub.add_parser('serve', help='Resume local comparison UI')
    server.add_argument('--session', required=True)
    server.add_argument('--port', type=int, default=8766)
    training = sub.add_parser('train', help='Fit reward model and run one-step REINFORCE')
    training.add_argument('--session', required=True)
    training.add_argument('--output', required=True)
    training.add_argument('--seed', type=int, default=6)
    training.add_argument('--steps', type=int, default=80)
    training.add_argument('--batch', type=int, default=24)
    training.add_argument('--sigma', type=float, default=.06)
    export = sub.add_parser('export', help='Export standalone HTML questionnaire (no Python needed to answer)')
    export.add_argument('--session', required=True)
    export.add_argument('--output', required=True)
    export.add_argument('--upload-url', help='HTTPS destination for completed response JSON')
    export.add_argument('--label', help='Target name shown next to the upload link')
    export.add_argument('--overwrite', action='store_true', help='Replace HTML, preserving survey ID and pairs')
    importing = sub.add_parser('import', help='Import completed questionnaire JSON')
    importing.add_argument('--session', required=True)
    importing.add_argument('--answers', required=True)
    args = parser.parse_args()
    try:
        if args.command == 'demo':
            path = Path(args.output)
            if path.exists():
                raise ValueError('Demo output already exists')
            path.parent.mkdir(parents=True, exist_ok=True)
            make_demo(path)
        elif args.command == 'init':
            if args.size < 8:
                raise ValueError('size must be >= 8')
            target = load_target(args.target, args.size)
            if min(target.size) < 2:
                raise ValueError('Target must have at least two pixels on each axis')
            sidecar = Path(args.target).with_suffix('.json')
            credit = args.credit
            if credit is None:
                credit = json.loads(sidecar.read_text()).get('credit', '') if sidecar.exists() else ''
            session = Session.create(args.output, target, mode=args.mode, seed=args.seed,
                                     triangles=args.triangles, population=args.population,
                                     questions=args.questions, warmup=args.warmup,
                                     participant=args.participant, candidates=args.candidates, credit=credit)
            print(f'Created {session.state["mode"]} session: {args.output}')
            print(f'Run: python -m src.triangle serve --session "{args.output}"')
        elif args.command == 'serve':
            serve(args.session, args.port)
        elif args.command == 'train':
            train(args)
        elif args.command == 'export':
            export_survey(args.session, args.output, upload_url=args.upload_url,
                          label=args.label, overwrite=args.overwrite)
        elif args.command == 'import':
            import_answers(args.session, args.answers)
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
