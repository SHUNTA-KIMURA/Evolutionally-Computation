"""Run the discrete Adam-inspired extension against the frozen HC/SA conditions."""
import argparse
import hashlib
import json
import time
from functools import partial
from pathlib import Path
from . import evolution
from .experiment import hardware
from .logging_utils import atomic_json
from .adam_momentum import adam_momentum_search
from .strategies import local_search_strategy


def settings_for(config,mode):
    settings={k:v for k,v in config.items() if k not in ('budget_modes','benchmarks','seeds','algorithms')}
    settings['budget_mode']=mode
    settings['local_search_implementation_sha256']=hashlib.sha256(b''.join(
        (Path(__file__).parent/f).read_bytes() for f in ('adam_momentum.py','strategies.py','momentum_experiment.py'))).hexdigest()
    return settings


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--output',required=True)
    p.add_argument('--baseline',default='results/baseline');p.add_argument('--pilot',action='store_true')
    args=p.parse_args(); config=json.loads(Path(args.config).read_text()); root=Path(args.output); root.mkdir(parents=True,exist_ok=True)
    baseline=Path(args.baseline)
    if not args.pilot:
        sc=json.loads(Path('results/sa/completion.json').read_text())
        assert sc['completed']==260 and not sc['missing'],'Complete SA reference first'
        bc=json.loads((baseline/'manifest.json').read_text())['config']
        expected=len(bc['benchmarks'])*len(bc['seeds'])*3*len(bc['budget_modes'])
        assert len(list(baseline.glob('*/result.json')))==expected,'Complete baseline first'
        for key in ('population_size','max_generations','tournament_size','crossover_rate','mutation_rate','elites',
                    'local_evaluation_budget','evaluation_budget','stop_on_target','budget_modes','seeds','benchmarks'):
            assert config[key]==bc[key],f'Unpaired baseline setting: {key}'
    manifest=root/'manifest.json'
    if manifest.exists(): assert json.loads(manifest.read_text())['config']==config,'Use a new output directory for changed settings'
    else:
        hw=json.loads((baseline/'manifest.json').read_text())['hardware'] if (baseline/'manifest.json').exists() else hardware()
        atomic_json(manifest,{'config':config,'hardware':hw,'baseline':str(baseline),
                    'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})
    benches={b['id']:b for b in json.loads(Path('data/benchmarks.json').read_text())}
    search=partial(adam_momentum_search,beta1=config['adam_beta1'],beta2=config['adam_beta2'],
                   epsilon=config['adam_epsilon'],selection_temperature=config['selection_temperature'],
                   uphill_cap=config['uphill_cap'],support_scale=config['support_scale'],
                   proposals_per_evaluation=config['proposals_per_evaluation'])
    with local_search_strategy(search):
        for mode in config['budget_modes']:
            settings=settings_for(config,mode)
            for bid in config['benchmarks']:
                for seed in config['seeds']:
                    for algorithm in config['algorithms']:
                        name=f'{mode}__{bid}__{algorithm}__s{seed}'
                        r=evolution.run(benches[bid],algorithm,seed,settings,root/name)
                        print(json.dumps({'run':name,'search':'adam_momentum','energy':r['best']['energy'],
                            'evals':r['evaluations'],'seconds':round(r['elapsed_seconds'],3),'success':r['success']}),flush=True)
    expected=[f'{m}__{b}__{a}__s{s}' for m in config['budget_modes'] for b in config['benchmarks']
              for s in config['seeds'] for a in config['algorithms']]
    missing=[n for n in expected if not (root/n/'result.json').exists()]
    atomic_json(root/'completion.json',{'expected':len(expected),'completed':len(expected)-len(missing),'missing':missing})
    print('ALL_MOMENTUM_RUNS_COMPLETE',flush=True)

if __name__=='__main__': main()
