import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from src.adam_momentum import AdamMemory,accept,feature,group_moves,cumulative_weights,adam_momentum_search
from src.hp_model import Evaluator,decode,energy,valid
from src.genotype import random_walk
from src.strategies import local_search_strategy
from src import evolution

class MomentumTests(unittest.TestCase):
    def test_first_second_moments_and_per_action_bias_correction(self):
        m=AdamMemory();self.assertEqual(m.score('a'),0)
        m.observe('a',2)
        self.assertAlmostEqual(m.states['a'][0],.2)
        self.assertAlmostEqual(m.states['a'][1],.004)
        self.assertAlmostEqual(m.score('a'),2/(2+1e-8))
        m.observe('a',-2)
        self.assertAlmostEqual(m.score('a'),(-.02/.19)/(2+1e-8))
        m.observe('b',3)
        self.assertEqual(m.states['b'][2],1)
        self.assertAlmostEqual(m.score('b'),3/(3+1e-8))
    def test_second_moment_tracks_variability(self):
        m=AdamMemory();n=AdamMemory()
        for reward in (1,1,1):m.observe('a',reward)
        for reward in (4,-2,1):n.observe('a',reward)
        self.assertNotAlmostEqual(m.states['a'][1],n.states['a'][1])
        self.assertLess(n.score('a'),m.score('a'))
    def test_uniform_prior_and_successful_operator_preference(self):
        groups={'a':[1,2],'b':[3]};m=AdamMemory()
        keys,w=cumulative_weights(groups,m,.5)
        self.assertEqual(keys,['a','b']);self.assertEqual(w,[2.,3.])
        m.observe('a',1);_,w=cumulative_weights(groups,m,.5)
        self.assertGreater(w[0]/w[-1],2/3)
    def test_barriers_use_existing_positive_history_and_cap(self):
        self.assertTrue(accept(-1,-1))
        self.assertFalse(accept(0,0));self.assertFalse(accept(1,0))
        self.assertTrue(accept(0,1));self.assertTrue(accept(1,1))
        self.assertFalse(accept(2,10));self.assertFalse(accept(1,.5))
        self.assertFalse(accept(1,1,support_scale=0))
    def test_local_global_budget_and_best_structure(self):
        seq='HPPHPPHH'
        for cap,global_cap in [(0,20),(64,7),(64,1000)]:
            points=decode(random_walk(8,random.Random(5)));ev=Evaluator(seq,global_cap);e=ev(points)
            out=adam_momentum_search(points,e,ev,random.Random(8),cap)
            self.assertLessEqual(out['energy'],e)
            self.assertEqual(out['energy'],energy(seq,out['points']))
            self.assertTrue(valid(out['points']))
            self.assertLessEqual(out['evaluations'],cap);self.assertLessEqual(ev.count,global_cap)
            self.assertEqual(out['moment_observations'],out['evaluations'])
            self.assertEqual(ev.count,1+out['evaluations'])
            self.assertEqual(out['steps'],out['accepted_uphill']+out['accepted_neutral']+out['accepted_improving'])
            for barrier in out['accepted_barriers']:
                self.assertEqual(barrier['delta_energy'],1)
                self.assertGreater(barrier['score_before'],2/3)
    def test_memory_reset_and_seed_reproducibility(self):
        points=decode((0,2,2));outputs=[]
        for _ in range(2):
            ev=Evaluator('HPPH');e=ev(points)
            outputs.append(adam_momentum_search(points,e,ev,random.Random(10),64))
        self.assertEqual(outputs[0],outputs[1])
        self.assertLessEqual(sum(x['observations'] for x in outputs[0]['final_moments'].values()),64)
    def test_inheritance_and_checkpoint_resume(self):
        bench=dict(id='test',expanded='HPPHPPHH',length=8,reference_energy=-3)
        cfg=dict(population_size=8,elites=1,tournament_size=3,crossover_rate=.8,mutation_rate=.1,
                 max_generations=3,budget_mode='evaluations',evaluation_budget=301,
                 local_evaluation_budget=30,stop_on_target=False,local_search='adam_momentum')
        with tempfile.TemporaryDirectory() as d,local_search_strategy(adam_momentum_search):
            g=(0,2,2)
            a=evolution.assess(g,'baldwinian',Evaluator('HPPH'),random.Random(5),64)
            b=evolution.assess(g,'lamarckian',Evaluator('HPPH'),random.Random(5),64)
            self.assertEqual(a['genotype'],g)
            self.assertEqual(b['genotype'],a['learned_genotype'])
            root=Path(d);original=evolution.atomic_json
            def stop(path,value):
                original(path,value)
                if str(path).endswith('checkpoint.json'):raise RuntimeError('simulated interruption')
            with patch.object(evolution,'atomic_json',stop):
                with self.assertRaises(RuntimeError):evolution.run(bench,'lamarckian',2,cfg,root/'resume')
            a=evolution.run(bench,'lamarckian',2,cfg,root/'resume');b=evolution.run(bench,'lamarckian',2,cfg,root/'fresh')
            self.assertEqual(a['best']['genotype'],b['best']['genotype']);self.assertEqual(a['evaluations'],301)
            self.assertEqual(a['final_population'],b['final_population'])
            for x,y in zip(a['history'],b['history']):
                self.assertEqual({k:v for k,v in x.items() if k!='seconds'},{k:v for k,v in y.items() if k!='seconds'})

if __name__=='__main__':unittest.main()
