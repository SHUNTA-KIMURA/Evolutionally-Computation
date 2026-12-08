"""Prepare three independent IEC sessions and offline friend questionnaires."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.triangle.core import atomic_json, load_target
from src.triangle.portable import export_survey
from src.triangle.session import Session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(ROOT / 'configs/triangle_pilot.json'))
    parser.add_argument('--output', default=str(ROOT / 'results/triangle_pilot'))
    parser.add_argument('--participant', default='friend-pilot', help='Anonymous participant ID')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        parser.error('Output must be empty. Choose a new directory for another participant or experiment.')
    targets = []
    for item in config['targets']:
        path = ROOT / item['path']
        image = load_target(path, config['size'])
        credit = json.loads(path.with_suffix('.json').read_text()).get('credit', '')
        targets.append((item['id'], image, credit))
    for name, image, credit in targets:
        for mode in ('iec', 'collect'):
            directory = output / name / mode
            Session.create(directory, image, mode=mode, seed=config['seed'],
                           triangles=config['triangles'], population=config['population'],
                           questions=config['iec_questions' if mode == 'iec' else 'collect_questions'],
                           warmup=config['warmup'], participant='self' if mode == 'iec' else args.participant,
                           credit=credit)
            if mode == 'collect':
                export_survey(directory, output / 'surveys' / f'{name}.html')
        print(f'IEC: .venv/bin/python -m src.triangle serve --session "{output / name / "iec"}"', flush=True)
    atomic_json(output / 'preparation.json', dict(config=config, participant=args.participant,
                note='Prepared only. No human responses or experimental conclusions.'))
    print(f'Prepared {len(targets)} targets; friend questionnaires: {output / "surveys"}', flush=True)


if __name__ == '__main__':
    main()
