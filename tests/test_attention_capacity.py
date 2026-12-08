"""Small capacity checks only; never start the full experiment suite."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from autograd import value_and_grad
from src.attention_model import AttentionModel,initialize,neural_loss,parameter_counts
from src.attention_capacity import prepare,jobs,with_controls
from src.attention_controller import AttentionController
from tests.test_attention import toy_items,BASE,NN,B
from src.attention_evolution import run

ROOT=Path(__file__).resolve().parents[1]

class CapacityTests(unittest.TestCase):
    def test_default_matches_original_weights_and_predictions(self):
        spec=importlib.util.spec_from_file_location('original_attention',ROOT/'references/attention_capacity_original/attention_model.py')
        original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
        old=original.AttentionModel('HPPH',7,True);new=AttentionModel('HPPH',7,True)
        for k in old.params:np.testing.assert_array_equal(old.params[k],new.params[k])
        for _ in range(2):
            self.assertEqual(old.train(toy_items()),new.train(toy_items()))
        for k in old.params:np.testing.assert_array_equal(old.params[k],new.params[k])

    def test_variable_architectures_and_hidden_gradients(self):
        for config in ({'latent_dim':24},{'latent_dim':96,'key_dim':24,'token_dim':12,'encoder_hidden':[16,16]}):
            for cross in (False,True):
                m=AttentionModel('HPPH',3,cross,config=config)
                self.assertEqual(sum(v.size for v in m.params.values()),parameter_counts(config)['allocated'])
                z=m.latent([(0,2,1),(0,0,0)],[[-1,-1,0],[0,0,0]])
                self.assertEqual(z.shape,(2,config['latent_dim']))
                q=z@m.params['query'];k=z@m.params['key']
                np.testing.assert_allclose(m.mating_matrix(z),q@k.T/np.sqrt(q.shape[1])+m.params['mate_b'][0],atol=1e-6)
                scores,attention=m.cut_scores(z[0],z[1],(0,2,1),(0,0,0))
                np.testing.assert_allclose(np.asarray(attention).sum(-1),1,atol=1e-6)
                losses=[m.train(toy_items())[0] for _ in range(3)]
                self.assertTrue(np.isfinite(losses).all())
                if config.get('encoder_hidden'):
                    p={k:v.astype(float) for k,v in m.params.items()};batch=m.make_batch(toy_items())
                    _,grad=value_and_grad(neural_loss)(p,batch,cross,m.hp_index)
                    key='encoder_hidden_0_w';index=(0,0);v=p[key][index];h=1e-5
                    p[key][index]=v+h;plus=neural_loss(p,batch,cross,m.hp_index)
                    p[key][index]=v-h;minus=neural_loss(p,batch,cross,m.hp_index)
                    self.assertAlmostEqual(grad[key][index],float((plus-minus)/(2*h)),delta=2e-6)
                    self.assertGreater(np.linalg.norm(grad[key]),0)

    def test_nondefault_model_replay_resume(self):
        config={**BASE,**NN,'latent_dim':24,'key_dim':6,'token_dim':4,'encoder_hidden':[12,12],
                'neural_updates_per_generation':3,'max_generations':4}
        with tempfile.TemporaryDirectory() as d:
            first=AttentionController(B['expanded'],5,config)
            a=run(B,'lamarckian',5,config,Path(d)/'run',first)
            restored=AttentionController(B['expanded'],5,config)
            restored.load(Path(d)/'run',a['neural_state'])
            self.assertEqual(restored.model.steps,first.model.steps)
            self.assertEqual(restored.rng.getstate(),first.rng.getstate())
            for restored_item,original_item in zip(restored.replay,first.replay):
                self.assertEqual({k:v for k,v in restored_item.items() if k!='reward'},
                                 {k:v for k,v in original_item.items() if k!='reward'})
                self.assertAlmostEqual(restored_item['reward'],original_item['reward'],places=7)
            items=list(first.replay)[:4]
            first.model.train(items);restored.model.train(items)
            for k in first.model.params:
                np.testing.assert_array_equal(first.model.params[k],restored.model.params[k])
            self.assertEqual(a['neural']['active_parameter_count'],parameter_counts(config)['FG'])

    def test_plan_controls_filters_and_no_execution(self):
        _,cases=prepare(ROOT/'configs/attention_capacity.json')
        args=argparse.Namespace(variant=None,budget_mode=None,benchmark=None,seed=None,algorithm=None)
        plan=list(with_controls(list(jobs(cases,args))))
        self.assertEqual(len(plan),5700)
        self.assertEqual(sum(v=='Random' for _,v,*_ in plan),300)
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'must_not_exist'
            p=subprocess.run([sys.executable,'-m','src.attention_capacity','--case','base','--output',str(out)],cwd=ROOT,capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stderr);self.assertFalse(out.exists())
        for bad in ({'latent_dim':0},{'key_dim':-1},{'token_dim':True},{'encoder_hidden':[0]}):
            with self.assertRaises(ValueError):initialize(1,bad)

    def test_miniature_runner_audit_summary_and_rerun(self):
        # Two cases, both budgets, F/FG and all three GAs, only an 8-mer and 6 individuals.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);base=json.loads((ROOT/'configs/attention.json').read_text())
            base.update(population_size=6,elites=1,max_generations=4,evaluation_budget=120,
                        local_evaluation_budget=4,seeds=[0],benchmarks=['short8'],
                        replay_capacity=32,replay_warmup=4,neural_batch_size=4,neural_updates_per_generation=1)
            (root/'base.json').write_text(json.dumps(base))
            spec={'base_config':'base.json','cases':[{'name':'base','overrides':{}},
                  {'name':'small','overrides':{'latent_dim':12,'key_dim':6,'token_dim':4,'encoder_hidden':[8]}}]}
            (root/'suite.json').write_text(json.dumps(spec))
            cmd=[sys.executable,'-m','src.attention_capacity','--config',str(root/'suite.json'),'--output',str(root/'out'),'--execute']
            env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','VECLIB_MAXIMUM_THREADS':'1','MPLCONFIGDIR':str(ROOT/'.mplconfig')}
            for _ in range(2):
                result=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,env=env)
                self.assertEqual(result.returncode,0,result.stdout[-2000:]+result.stderr)
                status=json.loads((root/'out/capacity_completion.json').read_text())
                self.assertTrue(status['complete']);self.assertEqual(status['completed'],30)
            import csv
            with (root/'out/capacity_runs.csv').open() as f:rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),30)
            self.assertTrue(all(r['delta_vs_random']!='' for r in rows))
            self.assertTrue(all(r['delta_vs_base']!='' for r in rows if r['variant']!='Random'))

if __name__=='__main__':unittest.main()
