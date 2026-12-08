"""Saved-result audit and strictly prequential neural-feedback checks."""
import argparse
import gzip
import hashlib
import json
import math
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.validate_results import validate
from src.logging_utils import atomic_json
from src.attention_model import architecture,parameter_counts,parameter_shapes


def audit(root,variants=('F','FG')):
    all_reports=[]
    for variant in variants:
        folder=root/variant;validate(folder)
        scanned=examples=active=0;neural_error=prior_error=0.;rows=[]
        for path in sorted(folder.glob('*/result.json')):
            r=json.loads(path.read_text());nn=r['neural'];arch=architecture(r['config']);counts=parameter_counts(arch)
            assert nn['parameter_count']==counts['allocated']
            assert nn['active_parameter_count']==counts[variant]
            assert nn['buffer_size']<=r['config']['replay_capacity']
            desc=r['neural_state'];mp=path.parent/desc['file']
            assert hashlib.sha256(mp.read_bytes()).hexdigest()==desc['sha256']
            with np.load(mp,allow_pickle=False) as a:
                assert sum(a[k].size for k in a.files if k.startswith('p_'))==counts['allocated']
                for key,shape in parameter_shapes(arch).items():assert a['p_'+key].shape==shape
                assert len(a['reward'])==nn['buffer_size']
                assert all(np.all(np.isfinite(a[k])) for k in a.files)
                assert np.all(a['rgen']<=r['generations'])
                bias=float(a['p_mate_b'][0]);wq=a['p_query'];wk=a['p_key']
            with np.load(path.parent/'embeddings.npz',allow_pickle=False) as e:
                n=len(r['final_population']);assert e['z'].shape==(n,arch['latent_dim'])
                assert e['query'].shape==e['key'].shape==(n,arch['key_dim'])
                # Matrix differs only by a constant learned bias from scaled QK.
                np.testing.assert_allclose(e['query'],e['z']@wq,rtol=2e-5,atol=2e-5)
                np.testing.assert_allclose(e['key'],e['z']@wk,rtol=2e-5,atol=2e-5)
                np.testing.assert_allclose(e['mate_logits'],e['query']@e['key'].T/math.sqrt(arch['key_dim'])+bias,atol=2e-5,rtol=2e-5)
            if variant=='FG':
                with np.load(path.parent/'example_cross_attention.npz',allow_pickle=False) as a:
                    l=r['benchmark']['length']-1;assert a['attention'].shape==(l,l)
                    np.testing.assert_allclose(a['attention'].sum(-1),1,atol=2e-6)
                    assert len(a['cut_logits'])==l-1
            seen=0;run_error=run_active_error=run_prior_error=0.;run_active=0;past_sum=0.;past_n=0;invalid=0
            for log in sorted((path.parent/'events').glob('*.jsonl.gz')):
                batch_rewards=[];prior=past_sum/past_n if past_n else .5
                with gzip.open(log,'rt') as f:
                    for line in f:
                        event=json.loads(line);info=event['neural'];scanned+=1
                        assert info['decision_generation']<event['generation']
                        assert info['replay_examples_available']==past_n
                        assert info['trained_through_generation']<=info['decision_generation']
                        assert info['model_version']<=nn['optimizer_steps']
                        assert 0<=info['mate_attention_probability']<=1+1e-6
                        assert 0<info['mate_proposal_probability']<=1+1e-6
                        if not info['active']:assert info['mate_selection']=='warmup_tournament'
                        if variant=='F':assert info['cut_selection'] in ('random','not_applied')
                        if event['crossover']['applied']:
                            cut=event['crossover']['point'];a=event['parent_a']['genotype'];b=event['parent_b']['genotype']
                            assert 1<=cut<len(a)
                            assert event['after_crossover']==a[:cut]+b[cut:]
                        if not event['crossover']['applied'] or event['offspring_learned_energy'] is None:
                            assert info['observed_reward'] is None and not info['used_for_replay'];continue
                        target=0.
                        if event['valid']:
                            gain=min(event['parent_a']['learned_energy'],event['parent_b']['learned_energy'])-event['offspring_learned_energy']
                            target=1/(1+math.exp(-gain/4))
                        else:invalid+=1
                        assert math.isclose(target,info['observed_reward'],abs_tol=1e-12)
                        assert info['used_for_replay'] and info['feedback_generation']==event['generation']
                        prediction=info['cut_prediction'] if variant=='FG' else info['mate_prediction']
                        assert 0<=prediction<=1
                        err=(prediction-target)**2;run_error+=err;seen+=1;batch_rewards.append(target)
                        if info['active']:
                            run_active_error+=err;run_prior_error+=(prior-target)**2;run_active+=1
                past_sum+=sum(batch_rewards);past_n+=len(batch_rewards)
            assert seen==nn['total_examples'] and invalid==nn['invalid_examples']
            assert math.isclose(run_error/max(1,seen),nn['prequential_mse'] or 0.,rel_tol=1e-8,abs_tol=1e-9)
            if run_active:
                assert math.isclose(run_active_error/run_active,nn['trained_prequential_mse'],rel_tol=1e-8,abs_tol=1e-9)
            for h in nn['history']:assert h['max_feedback_used']<=h['generation']
            examples+=seen;active+=run_active;neural_error+=run_active_error;prior_error+=run_prior_error
            rows.append({'run_id':r['run_id'],'mode':r['config']['budget_mode'],'benchmark':r['benchmark']['id'],'algorithm':r['algorithm'],'seed':r['seed'],
                'examples':seen,'active_predictions':run_active,'prequential_mse':run_error/seen if seen else None,
                'trained_prequential_mse':run_active_error/run_active if run_active else None,
                'past_mean_baseline_mse':run_prior_error/run_active if run_active else None,
                'training_steps':nn['optimizer_steps'],'neural_inference_seconds':nn['inference_seconds'],'neural_training_seconds':nn['training_seconds']})
        report={'variant':variant,'status':'passed','runs':len(rows),'events_scanned':scanned,'replay_examples':examples,
            'active_predictions':active,'trained_prequential_mse':neural_error/active if active else None,
            'past_mean_baseline_mse':prior_error/active if active else None,
            'causality':'predictions precede offspring evaluation; replay labels use only evaluated past outcomes',
            'training_scope':'fresh model and replay per run; no cross-run or offline pretraining'}
        atomic_json(folder/'neural_validation.json',report)
        from src.visualization import write_csv
        write_csv(folder/'neural_runs.csv',rows);all_reports.append(report);print(json.dumps(report),flush=True)
    atomic_json(root/'neural_validation.json',all_reports)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',default='results/attention');args=p.parse_args();audit(Path(args.input))
