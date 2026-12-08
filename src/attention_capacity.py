"""Plan, explicitly execute, and summarize paired attention capacity ablations.

The default command is read-only: no search, model training, or output creation.
"""
import argparse
import csv
import itertools
from collections import defaultdict
import statistics
import json
from pathlib import Path

from .attention_model import architecture, parameter_counts
from .evolution import ALGORITHMS
from .logging_utils import atomic_json


def prepare(spec_path, selected=None):
    spec_path=Path(spec_path)
    spec=json.loads(spec_path.read_text())
    base=json.loads((spec_path.parent/spec['base_config']).read_text())
    base['benchmarks']=spec.get('benchmarks',base['benchmarks'])
    cases={}
    for case in spec['cases']:
        name=case['name']
        if not name or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_-' for c in name):
            raise ValueError('Invalid case name: '+name)
        if name in cases:raise ValueError('Duplicate case: '+name)
        forbidden=set(case['overrides'])-{'latent_dim','key_dim','token_dim','encoder_hidden','neural_updates_per_generation'}
        if forbidden:raise ValueError('Ablation must preserve search/data budgets: '+str(forbidden))
        config={**base,**case['overrides']}
        config.update(architecture(config))
        if type(config['neural_updates_per_generation']) is not int or config['neural_updates_per_generation']<=0:
            raise ValueError('neural_updates_per_generation must be positive')
        config['parameter_count']=parameter_counts(config)['allocated']
        cases[name]=config
    if 'base' not in cases:raise ValueError('A base case is required')
    if selected:
        unknown=set(selected)-set(cases)
        if unknown:raise ValueError('Unknown cases: '+str(unknown))
        cases={k:v for k,v in cases.items() if k in selected}
    return spec,cases


def jobs(cases,args):
    for case,config in cases.items():
        for variant,mode,bid,seed,algorithm in itertools.product(
                config['variants'],config['budget_modes'],config['benchmarks'],config['seeds'],ALGORITHMS):
            if any(values and value not in values for values,value in (
                    (args.variant,variant),(args.budget_mode,mode),(args.benchmark,bid),
                    (args.seed,seed),(args.algorithm,algorithm))):continue
            settings={k:v for k,v in config.items() if k not in ('variants','budget_modes','benchmarks','seeds')}
            settings.update(budget_mode=mode,neural_variant=variant)
            name=f'{mode}__{bid}__{algorithm}__s{seed}'
            yield case,variant,name,bid,algorithm,seed,settings


def with_controls(planned):
    """One fresh matched Random trial for each condition, shared across all cases."""
    seen=set()
    for _,_,name,bid,algorithm,seed,settings in planned:
        if name in seen:continue
        seen.add(name)
        # Architecture and neural-only settings cannot affect the random control.
        keys={'population_size','max_generations','tournament_size','crossover_rate','mutation_rate',
              'elites','local_evaluation_budget','evaluation_budget','stop_on_target','budget_mode','local_search'}
        control={k:v for k,v in settings.items() if k in keys}
        yield 'random','Random',name,bid,algorithm,seed,control
    yield from planned


def summarize(root,planned):
    rows=[];records={}
    for case,variant,name,*_ in planned:
        path=root/case/variant/name/'result.json'
        if not path.exists():continue
        r=json.loads(path.read_text());records[case,variant,name]=r
    for (case,variant,name),r in records.items():
        nn=r.get('neural') or {};random=records.get(('random','Random',name));base=records.get(('base',variant,name))
        for paired in (random,base):
            if paired:
                for field in ('evaluated_individuals','mean_initial_energy','best_initial_energy','mean_learned_energy','best_learned_energy'):
                    assert r['history'][0][field]==paired['history'][0][field],('Initial population mismatch',name,field)
        row={'case':case,'variant':variant,'run_id':name,'benchmark':r['benchmark']['id'],
             'algorithm':r['algorithm'],'seed':r['seed'],'mode':r['config']['budget_mode'],
             'energy':r['best']['energy'],'evaluations':r['evaluations'],'elapsed_seconds':r['elapsed_seconds'],
             'parameters':nn.get('parameter_count'),'active_parameters':nn.get('active_parameter_count'),
             'training_steps':nn.get('optimizer_steps'),'examples':nn.get('total_examples'),
             'trained_prequential_mse':nn.get('trained_prequential_mse'),
             'neural_training_seconds':nn.get('training_seconds'),'neural_inference_seconds':nn.get('inference_seconds'),
             'delta_vs_random':r['best']['energy']-random['best']['energy'] if random else None,
             'delta_vs_base':r['best']['energy']-base['best']['energy'] if base else None}
        rows.append(row)
    if rows:
        with (root/'capacity_runs.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            groups=defaultdict(list)
        for row in rows:groups[row['case'],row['variant'],row['mode'],row['algorithm']].append(row)
        aggregates=[]
        for key,group in sorted(groups.items()):
            item=dict(zip(('case','variant','mode','algorithm'),key));item['runs']=len(group)
            for field in ('energy','elapsed_seconds','trained_prequential_mse','delta_vs_random','delta_vs_base'):
                values=[r[field] for r in group if r[field] is not None]
                item[field+'_n']=len(values)
                item[field+'_mean']=statistics.mean(values) if values else None
                item[field+'_sd']=statistics.stdev(values) if len(values)>1 else None
            aggregates.append(item)
        with (root/'capacity_summary.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(aggregates[0]));w.writeheader();w.writerows(aggregates)
    status={'expected':len(planned),'completed':len(records),'complete':len(records)==len(planned),
            'missing':[f'{c}/{v}/{n}' for c,v,n,*_ in planned if (c,v,n) not in records]}
    atomic_json(root/'capacity_completion.json',status)
    print(json.dumps({k:v for k,v in status.items() if k!='missing'}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/attention_capacity.json')
    p.add_argument('--output',default='results/attention_capacity')
    p.add_argument('--execute',action='store_true',help='Actually run the planned experiments; absent means plan only')
    p.add_argument('--summarize',action='store_true',help='Only aggregate existing files; no search or training')
    p.add_argument('--case',action='append');p.add_argument('--variant',action='append',choices=['F','FG'])
    p.add_argument('--benchmark',action='append');p.add_argument('--seed',action='append',type=int)
    p.add_argument('--algorithm',action='append',choices=ALGORITHMS)
    p.add_argument('--budget-mode',action='append',choices=['generations','evaluations'])
    args=p.parse_args()
    if args.execute and args.summarize:p.error('--execute and --summarize are mutually exclusive')
    spec,cases=prepare(args.config,args.case)
    raw=list(jobs(cases,args))
    if not raw:p.error('No trials match these filters')
    planned=list(with_controls(raw));root=Path(args.output)
    for case,config in cases.items():
        print(json.dumps({'case':case,'architecture':architecture(config),'parameters':parameter_counts(config),
                          'updates_per_generation':config['neural_updates_per_generation'],
                          'trials':sum(c==case for c,*_ in planned)}))
    print(json.dumps({'total_trials':len(planned),'output':str(root),'execute':args.execute}))
    if args.summarize:
        if not root.is_dir():p.error('Output directory does not exist')
        summarize(root,planned);return
    if not args.execute:return
    # Fail fast if somebody points the new runner at previous completed experiments.
    if (root/'manifest.json').exists():p.error('Use a separate capacity output directory')
    from .attention_controller import AttentionController
    from .attention_evolution import run
    import fcntl
    root.mkdir(parents=True,exist_ok=True)
    with (root/'.capacity.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest={'spec':spec,'cases':cases,'jobs':[{'case':c,'variant':v,'run':n,'config':s} for c,v,n,_,_,_,s in planned]}
        mp=root/'capacity_manifest.json'
        if mp.exists() and json.loads(mp.read_text())!=manifest:
            raise ValueError('Plan changed; use another output directory (including when changing filters)')
        if not mp.exists():atomic_json(mp,manifest)
        environment=root/'capacity_environment.json'
        if not environment.exists():
            from .experiment import hardware
            atomic_json(environment,hardware())
        benches={b['id']:b for b in json.loads(Path('data/benchmarks.json').read_text())}
        for case,variant,name,bid,algorithm,seed,settings in planned:
            folder=root/case/variant/name
            ctrl=None if variant=='Random' or (folder/'result.json').exists() else AttentionController(benches[bid]['expanded'],seed,settings)
            r=run(benches[bid],algorithm,seed,settings,folder,ctrl)
            print(json.dumps({'case':case,'variant':variant,'run':name,'energy':r['best']['energy']}),flush=True)
        # Reuse the full saved-energy, model-shape, and causal-feedback audits.
        from scripts.validate_results import validate
        from scripts.validate_attention import audit
        validate(root/'random'/'Random')
        for case in cases:
            variants=sorted({v for c,v,*_ in planned if c==case})
            if variants:audit(root/case,variants)
        summarize(root,planned)

if __name__=='__main__':main()
