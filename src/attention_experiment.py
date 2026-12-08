"""F-only and F+G, paired with the unchanged HC-based Darwin/Baldwin/Lamarck GA."""
import argparse
import json
import time
from pathlib import Path
from .attention_controller import AttentionController
from .attention_evolution import run
from .logging_utils import atomic_json
from .evolution import ALGORITHMS

def settings_for(config,mode,variant):
    settings={k:v for k,v in config.items() if k not in ('budget_modes','benchmarks','seeds','variants')}
    return {**settings,'budget_mode':mode,'neural_variant':variant}

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--output',required=True);p.add_argument('--pilot',action='store_true')
    args=p.parse_args();config=json.loads(Path(args.config).read_text());root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
    baseline=json.loads(Path('results/baseline/manifest.json').read_text())
    if not args.pilot:
        for key in ('population_size','max_generations','tournament_size','crossover_rate','mutation_rate','elites','local_evaluation_budget','evaluation_budget','stop_on_target','budget_modes','seeds','benchmarks'):
            assert config[key]==baseline['config'][key],key
        assert len(list(Path('results/baseline').glob('*/result.json')))==390
    manifest=root/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())['config']==config,'Config changed; use another output directory'
    else:atomic_json(manifest,{'config':config,'hardware':baseline['hardware'],'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})
    benches={b['id']:b for b in json.loads(Path('data/benchmarks.json').read_text())}
    for variant in config['variants']:
        for mode in config['budget_modes']:
            settings=settings_for(config,mode,variant)
            for bid in config['benchmarks']:
                for seed in config['seeds']:
                    for algorithm in ALGORITHMS:
                        name=f'{mode}__{bid}__{algorithm}__s{seed}';folder=root/variant/name
                        controller=None if (folder/'result.json').exists() else AttentionController(benches[bid]['expanded'],seed,settings)
                        r=run(benches[bid],algorithm,seed,settings,folder,controller)
                        print(json.dumps({'variant':variant,'run':name,'energy':r['best']['energy'],'evaluations':r['evaluations'],
                            'seconds':round(r['elapsed_seconds'],3),'examples':r['neural']['total_examples'],
                            'training_steps':r['neural']['optimizer_steps']}),flush=True)
    expected=[f'{v}/{m}__{b}__{a}__s{s}' for v in config['variants'] for m in config['budget_modes'] for b in config['benchmarks'] for s in config['seeds'] for a in ALGORITHMS]
    missing=[n for n in expected if not (root/n/'result.json').exists()]
    atomic_json(root/'completion.json',{'expected':len(expected),'completed':len(expected)-len(missing),'missing':missing})
    print('ALL_ATTENTION_RUNS_COMPLETE',flush=True)

if __name__=='__main__':main()
