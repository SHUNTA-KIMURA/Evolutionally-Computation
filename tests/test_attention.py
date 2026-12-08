import copy
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from autograd import value_and_grad
from src.attention_model import *
from src.attention_controller import AttentionController,outcome_reward
from src import attention_evolution as ae
from src import evolution as baseline

B=dict(id='test',expanded='HPPHPPHH',length=8,reference_energy=-3)
BASE=dict(population_size=6,elites=1,tournament_size=3,crossover_rate=.8,mutation_rate=.1,max_generations=3,
          budget_mode='generations',evaluation_budget=71,local_evaluation_budget=4,stop_on_target=False)
NN=dict(neural_variant='FG',replay_capacity=32,replay_warmup=4,neural_batch_size=4,neural_updates_per_generation=1,
        neural_learning_rate=.001,neural_exploration=.2,mate_temperature=.5,cut_temperature=.5)

def toy_items():
    return [{'a':(0,2,1),'b':(2,0,3),'ma':[-1,-1,0],'mb':[-1,-1,0],'cut':1,'reward':.8},
            {'a':(0,0,0),'b':(2,2,2),'ma':[0,0,0],'mb':[0,0,0],'cut':2,'reward':.1}]

def strip_history(r):return [{k:v for k,v in h.items() if k!='seconds'} for h in r['history']]

class AttentionTests(unittest.TestCase):
    def test_parameter_shapes_and_padding(self):
        m=AttentionModel('HPPH',3,True)
        self.assertEqual(sum(v.size for v in m.params.values()),21144)
        x=input_features([(0,2,1)],[[-1,-1,0]],'HPPH')
        self.assertEqual(x.shape,(1,379));self.assertTrue(np.isfinite(x).all())
        self.assertTrue((x[0,:376].reshape(47,8)[3:]==0).all())
        z=m.latent([(0,2,1),(0,0,0)],[[-1,-1,0],[0,0,0]])
        scores=m.mating_matrix(z);self.assertEqual(z.shape,(2,48));self.assertEqual(scores.shape,(2,2))
        q=z@m.params['query'];k=z@m.params['key']
        np.testing.assert_allclose(scores,q@k.T/np.sqrt(12)+m.params['mate_b'][0],rtol=1e-6)
    def test_cross_attention_rows_and_cut_range(self):
        m=AttentionModel('HPPH',2,True);g=(0,2,1);z=m.latent([g],[[-1,-1,0]])[0]
        scores,att=m.cut_scores(z,z,g,g)
        self.assertEqual(scores.shape,(1,2));self.assertEqual(att.shape,(1,3,3))
        np.testing.assert_allclose(np.asarray(att).sum(-1),1,rtol=1e-6)
        self.assertTrue((np.asarray(att)>=0).all())
    def test_cross_attention_gradients_finite_difference(self):
        m=AttentionModel('HPPH',9,True);p={k:v.astype(float) for k,v in m.params.items()};batch=m.make_batch(toy_items())
        batch=(batch[0].astype(float),batch[1].astype(float),*batch[2:])
        loss,grad=value_and_grad(neural_loss)(p,batch,True,m.hp_index)
        probes=[('encoder_w',(0,0)),('query',(0,0)),('key',(0,0)),('direction',(0,0)),('token_q',(0,0)),
                ('token_k',(0,0)),('token_v',(0,0)),('context_a',(0,0)),('context_b',(0,0)),('cut_hidden',(0,0)),('cut_out',(0,0)),('cut_position',(0,))]
        for key,index in probes:
            old=p[key][index];h=1e-5;p[key][index]=old+h;plus=float(neural_loss(p,batch,True,m.hp_index))
            p[key][index]=old-h;minus=float(neural_loss(p,batch,True,m.hp_index));p[key][index]=old
            self.assertAlmostEqual(grad[key][index],(plus-minus)/(2*h),delta=2e-6,msg=key)
        self.assertGreater(float(np.linalg.norm(grad['encoder_w'])),0)
        self.assertGreater(float(np.linalg.norm(grad['token_q'])),0)
    def test_optimizer_learns_toy_and_changes_latent(self):
        m=AttentionModel('HPPH',4,True);items=toy_items();before=m.latent([(0,2,1)],[[-1,-1,0]])
        losses=[m.train(items)[0] for _ in range(35)]
        self.assertLess(losses[-1],losses[0])
        self.assertFalse(np.allclose(before,m.latent([(0,2,1)],[[-1,-1,0]])))
    def test_invalid_and_noncausal_examples_not_credited(self):
        event={'crossover':{'applied':True},'valid':False,'offspring_learned_energy':-30,
               'parent_a':{'learned_energy':-10},'parent_b':{'learned_energy':-12}}
        self.assertEqual(outcome_reward(event),0)
        event['valid']=True;event['offspring_learned_energy']=-12
        self.assertEqual(outcome_reward(event),.5)
        event['crossover']['applied']=False;self.assertIsNone(outcome_reward(event))
        event['crossover']['applied']=True;event['offspring_learned_energy']=None;self.assertIsNone(outcome_reward(event))
    def test_frozen_baseline_control_trajectory(self):
        for algo in baseline.ALGORITHMS:
            for mode in ('generations','evaluations'):
                cfg={**BASE,'budget_mode':mode}
                with tempfile.TemporaryDirectory() as d:
                    a=baseline.run(B,algo,1,cfg,Path(d)/'old');b=ae.run(B,algo,1,cfg,Path(d)/'new')
                    self.assertEqual(a['best']['genotype'],b['best']['genotype'])
                    self.assertEqual(a['final_population'],b['final_population']);self.assertEqual(a['evaluations'],b['evaluations'])
                    self.assertEqual(strip_history(a),strip_history(b))
    def test_warmup_reproduces_random_operators(self):
        cfg={**BASE,**NN,'replay_warmup':100000}
        with tempfile.TemporaryDirectory() as d:
            a=ae.run(B,'lamarckian',2,cfg,Path(d)/'none')
            ctrl=AttentionController(B['expanded'],2,cfg)
            b=ae.run(B,'lamarckian',2,cfg,Path(d)/'cold',ctrl)
            self.assertEqual(a['final_population'],b['final_population']);self.assertEqual(strip_history(a),strip_history(b))
            self.assertEqual(b['neural']['optimizer_steps'],0)
            self.assertIsNone(b['neural']['trained_prequential_mse'])
    def test_replay_model_and_optimizer_resume(self):
        cfg={**BASE,**NN,'max_generations':6}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);original=ae.atomic_json
            def interrupt(path,value):
                original(path,value)
                if str(path).endswith('checkpoint.json') and value['state']['next_generation']==3:raise RuntimeError('interrupted')
            with patch.object(ae,'atomic_json',interrupt):
                with self.assertRaises(RuntimeError):ae.run(B,'lamarckian',3,cfg,root/'resumed',AttentionController(B['expanded'],3,cfg))
            a=ae.run(B,'lamarckian',3,cfg,root/'resumed',AttentionController(B['expanded'],3,cfg))
            b=ae.run(B,'lamarckian',3,cfg,root/'fresh',AttentionController(B['expanded'],3,cfg))
            self.assertEqual(a['best']['genotype'],b['best']['genotype']);self.assertEqual(a['final_population'],b['final_population'])
            self.assertEqual(a['evaluations'],b['evaluations']);self.assertEqual(strip_history(a),strip_history(b))
            self.assertGreater(a['neural']['optimizer_steps'],0)
            self.assertEqual(a['neural']['total_examples'],b['neural']['total_examples'])
            with np.load(root/'resumed/model_final.npz') as x,np.load(root/'fresh/model_final.npz') as y:
                for k in x.files:np.testing.assert_allclose(x[k],y[k],rtol=1e-7,atol=1e-7,err_msg=k)
            for h in a['neural']['history']:self.assertLessEqual(h['max_feedback_used'],h['generation'])
    def test_F_learns_mating_but_keeps_crossover_random(self):
        import gzip
        cfg={**BASE,**NN,'neural_variant':'F','max_generations':6}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);ctrl=AttentionController(B['expanded'],5,cfg)
            before=ctrl.model.params['direction'].copy()
            r=ae.run(B,'darwinian',5,cfg,root,ctrl)
            self.assertGreater(r['neural']['optimizer_steps'],0)
            self.assertEqual(r['neural']['active_parameter_count'],19393)
            np.testing.assert_array_equal(before,ctrl.model.params['direction'])
            used=[]
            for path in (root/'events').glob('*.gz'):
                with gzip.open(path,'rt') as f:
                    for line in f:
                        e=json.loads(line)
                        self.assertIn(e['neural']['cut_selection'],('random','not_applied'))
                        used.append(e['neural']['mate_selection'])
            self.assertIn('attention',used)
    def test_fixed_eval_budget_with_online_learning(self):
        cfg={**BASE,**NN,'budget_mode':'evaluations','evaluation_budget':200}
        with tempfile.TemporaryDirectory() as d:
            r=ae.run(B,'baldwinian',2,cfg,Path(d),AttentionController(B['expanded'],2,cfg))
            self.assertEqual(r['evaluations'],200)
            self.assertEqual(r['evaluations'],sum(h['evaluated_individuals'] for h in r['history'])+r['local_evaluations'])
            self.assertGreater(r['neural']['optimizer_steps'],0)
            self.assertLessEqual(r['neural']['buffer_size'],32)

if __name__=='__main__':unittest.main()
