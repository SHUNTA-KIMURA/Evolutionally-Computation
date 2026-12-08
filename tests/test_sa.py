import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from functools import partial
from src.hp_model import Evaluator,decode,energy,valid
from src.simulated_annealing import simulated_annealing,temperature,metropolis
from src.strategies import local_search_strategy
from src import evolution

class SATests(unittest.TestCase):
    def test_cooling_and_acceptance(self):
        self.assertAlmostEqual(temperature(0,64),1.5)
        self.assertAlmostEqual(temperature(63,64),.05)
        ts=[temperature(i,64) for i in range(64)]
        self.assertTrue(all(a>=b for a,b in zip(ts,ts[1:])))
        class R:
            def __init__(self,value): self.value=value
            def random(self): return self.value
        self.assertTrue(metropolis(1,1,R(.1)))
        self.assertFalse(metropolis(1,1,R(.9)))
        self.assertTrue(metropolis(0,1,R(.99)))
        self.assertTrue(metropolis(-1,1,R(.99)))
        with self.assertRaises(ValueError): temperature(0,64,0,.05)
    def test_uphill_moves_keep_best_structure(self):
        points=decode((0,2,1)); ev=Evaluator('HPPH'); initial=ev(points)
        out=simulated_annealing(points,initial,ev,random.Random(3),64,100,100)
        self.assertGreater(out['accepted_uphill'],0)
        self.assertEqual(out['energy'],-1)
        self.assertEqual(energy('HPPH',out['points']),out['energy'])
        self.assertTrue(valid(out['points']))
        self.assertEqual(ev.count,65)
        self.assertEqual(out['steps'],out['accepted_uphill']+out['accepted_neutral']+out['accepted_improving'])
    def test_global_and_local_budget(self):
        points=decode((0,2,2))
        for cap,global_cap in [(0,10),(64,5),(7,100)]:
            ev=Evaluator('HPPH',global_cap); e=ev(points)
            out=simulated_annealing(points,e,ev,random.Random(4),cap)
            self.assertEqual(ev.count,1+out['evaluations'])
            self.assertLessEqual(ev.count,global_cap)
            self.assertLessEqual(out['evaluations'],cap)
            self.assertLessEqual(out['energy'],e)
        self.assertEqual(out['termination'],'local_budget')
    def test_inheritance_and_strategy_restoration(self):
        original=evolution.assess
        search=partial(simulated_annealing,initial_temperature=1.5,final_temperature=.05)
        g=(0,2,2)
        with local_search_strategy(search):
            a=evolution.assess(g,'baldwinian',Evaluator('HPPH'),random.Random(2),64)
            b=evolution.assess(g,'lamarckian',Evaluator('HPPH'),random.Random(2),64)
        self.assertIs(evolution.assess,original)
        self.assertEqual(a['genotype'],g)
        self.assertEqual(a['learned_genotype'],b['genotype'])
        self.assertEqual(a['learned_energy'],b['learned_energy'])
        self.assertLessEqual(b['learned_energy'],b['initial_energy'])
    def test_reproducibility_resume_and_counting(self):
        bench=dict(id='test',expanded='HPPHPPHH',length=8,reference_energy=-3)
        cfg=dict(population_size=8,elites=1,tournament_size=3,crossover_rate=.8,mutation_rate=.1,
                 max_generations=3,budget_mode='evaluations',evaluation_budget=301,
                 local_evaluation_budget=30,stop_on_target=False,local_search='simulated_annealing')
        search=partial(simulated_annealing,initial_temperature=1.5,final_temperature=.05)
        with tempfile.TemporaryDirectory() as d,local_search_strategy(search):
            root=Path(d); original=evolution.atomic_json
            def stop(path,value):
                original(path,value)
                if str(path).endswith('checkpoint.json'): raise RuntimeError('simulated interruption')
            with patch.object(evolution,'atomic_json',stop):
                with self.assertRaises(RuntimeError): evolution.run(bench,'lamarckian',3,cfg,root/'resume')
            a=evolution.run(bench,'lamarckian',3,cfg,root/'resume')
            b=evolution.run(bench,'lamarckian',3,cfg,root/'fresh')
            self.assertEqual(a['best']['genotype'],b['best']['genotype'])
            self.assertEqual(a['evaluations'],301)
            self.assertEqual(a['evaluations'],sum(h['evaluated_individuals'] for h in a['history'])+a['local_evaluations'])
            self.assertEqual(a['local_terminations'],b['local_terminations'])
            for x,y in zip(a['history'],b['history']):
                self.assertEqual({k:v for k,v in x.items() if k!='seconds'},{k:v for k,v in y.items() if k!='seconds'})

if __name__=='__main__': unittest.main()
