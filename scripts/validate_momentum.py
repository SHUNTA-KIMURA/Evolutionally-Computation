"""Existing conformation/cost audit plus checks of Adam moments and barrier rules."""
import argparse
import gzip
import json
import math
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.validate_results import validate
from src.logging_utils import atomic_json

def audit(root):
    validate(root);records=0;barriers=0;moment_states=0
    def check(ls,cfg):
        nonlocal records,barriers,moment_states
        if 'final_moments' not in ls:return
        records+=1
        assert ls['memory_reset']=='per_individual_search'
        assert ls['moment_observations']==ls['evaluations']
        assert sum(m['observations'] for m in ls['final_moments'].values())==ls['evaluations']
        assert ls['steps']==ls['accepted_uphill']+ls['accepted_neutral']+ls['accepted_improving']
        assert ls['steps']<=ls['evaluations']
        assert len(ls['accepted_barriers'])==ls['accepted_uphill']
        for m in ls['final_moments'].values():
            t=m['observations'];assert t>0 and m['v']>=0
            score=(m['m']/(1-cfg['adam_beta1']**t))/(math.sqrt(m['v']/(1-cfg['adam_beta2']**t))+cfg['adam_epsilon'])
            assert math.isclose(score,m['score'],rel_tol=1e-12,abs_tol=1e-12)
            moment_states+=1
        for b in ls['accepted_barriers']:
            assert 0<b['delta_energy']<=cfg['uphill_cap']
            assert b['score_before']>0 and b['delta_energy']<cfg['support_scale']*b['score_before']
            assert 1<=b['evaluation']<=ls['evaluations'];barriers+=1
    for path in sorted(root.glob('*/result.json')):
        r=json.loads(path.read_text());cfg=r['config']
        for p in r['final_population']:
            check(p['local_search'],cfg)
            assert p['learned_energy']<=p['local_search']['final_state_energy']
        for log in (path.parent/'events').glob('*.jsonl.gz'):
            with gzip.open(log,'rt') as f:line=next(f,None)
            if line:
                e=json.loads(line);check(e['local_search'],cfg)
    report={'status':'passed','local_search_records_checked':records,'moment_states_checked':moment_states,
            'accepted_uphill_records_checked':barriers,'scope':'every final-population search and first offspring in every generation'}
    atomic_json(root/'momentum_validation.json',report);print(json.dumps(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',default='results/momentum');args=p.parse_args();audit(Path(args.input))
