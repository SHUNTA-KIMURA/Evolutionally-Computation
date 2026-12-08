"""Independent checks of saved results and systematic samples of mating events."""
import argparse
import gzip
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.hp_model import decode, energy, valid
from src.logging_utils import atomic_json

def validate(root):
    files=sorted(root.glob('*/result.json')); events=0; sampled=0; structures=0
    code_hashes=set(); initial_stats={}
    for path in files:
        r=json.loads(path.read_text()); code_hashes.add(r.get('implementation_sha256','legacy_pilot'))
        key=(r['benchmark']['id'],r['seed'])
        h=r['history'][0]; values=(h['mean_initial_energy'],h['best_initial_energy'],h['evaluated_individuals'])
        if key in initial_stats: assert initial_stats[key]==values
        else: initial_stats[key]=values
        seq=r['benchmark']['expanded']; cfg=r['config']; algo=r['algorithm']
        assert r['best']['energy']==energy(seq,r['best']['points']),path
        assert r['best']['energy']==energy(seq,decode(r['best']['genotype'])),path
        structures+=2
        assert r['gap']==r['best']['energy']-r['benchmark']['reference_energy']
        assert r['success']==(r['target'] is not None)
        if r['success']:
            assert r['best']['energy']<=r['benchmark']['reference_energy']
            assert r['target']['evaluations']<=r['evaluations']
            assert r['target']['seconds']<=r['elapsed_seconds']
        if cfg['budget_mode']=='evaluations': assert r['evaluations']==cfg['evaluation_budget']
        else: assert r['generations']==cfg['max_generations']
        assert r['evaluations']==sum(h['evaluated_individuals'] for h in r['history'])+r['local_evaluations']
        es=[h['best_energy'] for h in r['history']]; assert all(a>=b for a,b in zip(es,es[1:]))
        ts=[t['energy'] for t in r['trace']]; assert all(a>b for a,b in zip(ts,ts[1:]))
        for p in r['final_population']:
            assert energy(seq,decode(p['initial_genotype']))==p['initial_energy']
            assert energy(seq,decode(p['learned_genotype']))==p['learned_energy']
            assert p['learning_gain']==p['initial_energy']-p['learned_energy']>=0
            expected=p['learned_genotype'] if algo=='lamarckian' else p['initial_genotype']
            assert p['genotype']==expected
            assert p['local_search']['evaluations']<=cfg['local_evaluation_budget']
            structures+=2
        for log in sorted((path.parent/'events').glob('*.jsonl.gz')):
            with gzip.open(log,'rt') as f:
                for i,line in enumerate(f):
                    e=json.loads(line); events+=1
                    assert e['run_id']==r['run_id'] and e['seed']==r['seed']
                    if e['offspring_initial_energy'] is not None:
                        assert e['offspring_learning_gain']==e['offspring_initial_energy']-e['offspring_learned_energy']>=0
                        assert e['inherited_candidate_survives']
                        assert e['offspring_survives']==e['valid']
                    if i!=0: continue  # First event in EVERY generation, across all runs and budgets.
                    sampled+=1
                    assert valid(decode(e['after_mutation']))==e['valid']
                    for key in ('parent_a','parent_b'):
                        p=e[key]
                        assert energy(seq,decode(p['genotype']))==p['actual_genotype_energy']
                        assert energy(seq,decode(p['initial_genotype']))==p['initial_energy']
                        if algo!='lamarckian': assert p['genotype']==p['initial_genotype']
                        else: assert p['actual_genotype_energy']==p['learned_energy']
                        structures+=2
                    if e['offspring_initial_energy'] is not None:
                        assert energy(seq,decode(e['offspring_initial_genotype']))==e['offspring_initial_energy']
                        assert energy(seq,decode(e['offspring_learned_genotype']))==e['offspring_learned_energy']
                        structures+=2
                    if not e['valid']: assert e['offspring_initial_genotype']==e['parent_a']['genotype']
    assert len(code_hashes)<=1,code_hashes
    report={'implementation_hashes':sorted(code_hashes),'paired_initial_statistics':'identical across algorithms and budgets','runs_validated':len(files),'events_scanned':events,'events_geometry_energy_checked':sampled,
            'sampling':'first mating event in every generation, for all completed runs',
            'independent_structure_checks':structures,'status':'passed'}
    atomic_json(root/'validation.json',report); print(json.dumps(report),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--input',required=True); a=p.parse_args(); validate(Path(a.input))
