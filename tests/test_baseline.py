import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from src.hp_model import *
from src.genotype import *
from src.local_search import hill_climb, moves, apply_move
from src.evolution import assess, run
from src.operators import offspring

CONFIG=dict(population_size=8,elites=1,tournament_size=3,crossover_rate=.8,mutation_rate=.1,
            max_generations=3,budget_mode='generations',evaluation_budget=101,local_evaluation_budget=30,stop_on_target=False)
BENCH=dict(id='test',expanded='HPPHPPHH',length=8,reference_energy=-3)

class BaselineTests(unittest.TestCase):
    def test_parser(self):
        self.assertEqual(expand('H3P2(HP)2'),'HHHPPHPHP')
        self.assertEqual(expand('((HP)2H)2'),'HPHPHHPHPH')
        for bad in ('','H0','(HP','HP)','()','HX','2H'):
            with self.assertRaises(ValueError): expand(bad)
    def test_benchmarks(self):
        bs=json.loads(Path('data/benchmarks.json').read_text())
        full=[b for b in bs if b['id'].startswith('hp48')]
        self.assertEqual(len(full),10)
        for b in full:
            self.assertEqual(expand(b['compressed']),b['expanded'])
            self.assertEqual(len(b['expanded']),b['length'])
            if b['enabled']: self.assertEqual(b['length'],48)
            else:
                self.assertIn(b['id'],('hp48_01','hp48_10'))
                self.assertEqual(b['length'],47)
                self.assertEqual(b['reference_status'],'unresolved_length_mismatch')
    def test_paper_full_sequences_and_originals(self):
        audit=json.loads(Path('data/benchmark_audit.json').read_text())
        self.assertEqual(len(audit),10)
        self.assertEqual([a['id'] for a in audit if a['changed']],['hp48_01','hp48_10'])
        for a in audit:
            self.assertEqual(a['corrected_expanded'],a['paper_expanded'])
            self.assertEqual(expand(a['corrected_compressed']),a['paper_expanded'])
            self.assertEqual(len(a['paper_expanded']),48)
            self.assertEqual(a['original_length'],47 if a['changed'] else 48)
            self.assertEqual(a['original_matches_table1'],not a['changed'])
            self.assertTrue(a['reference_matches_table1'])
    def test_geometry_energy(self):
        p=decode((0,2,1)); self.assertEqual(energy('HPPH',p),-1)
        self.assertEqual(contacts('HHHH',p),[(0,3)])
        self.assertEqual(Evaluator('HHHH')(p),-1)
        self.assertEqual(energy('HHHH',decode((0,0,0))),0)
        self.assertEqual(encode(p),(0,2,1)); self.assertTrue(valid(p))
        self.assertFalse(valid(decode((0,1))))
        self.assertFalse(valid(((0,0,0),(2,0,0))))
        with self.assertRaises(ValueError): Evaluator('HHH')(decode((0,1)))
    def test_invariance(self):
        p=decode((0,2,1)); g=encode(p)
        self.assertEqual(len(ROTATIONS),24)
        for r in ROTATIONS:
            q=tuple(tuple(v[k]+7 for k in range(3)) for v in (rotate(x,r) for x in p))
            self.assertEqual(energy('HPPH',q),-1)
            self.assertEqual(canonical(encode(q)),canonical(g))
    def test_random_valid(self):
        rng=random.Random(10)
        for _ in range(30): self.assertTrue(valid(decode(random_walk(48,rng)),48))
    def test_fast_energy_matches_reference(self):
        rng=random.Random(5); seq=BENCH['expanded']; ev=Evaluator(seq)
        for _ in range(100):
            p=decode(random_walk(len(seq),rng)); self.assertEqual(ev(p),energy(seq,p))
        self.assertEqual(ev.count,100)
    def test_local_and_budget(self):
        for seed in range(5):
            rng=random.Random(seed); p=decode(random_walk(8,rng)); ev=Evaluator(BENCH['expanded'],20)
            initial=ev(p); out=hill_climb(p,initial,ev,rng,7)
            self.assertLessEqual(out['energy'],initial)
            self.assertEqual(ev.count,1+out['evaluations']); self.assertLessEqual(out['evaluations'],7)
            self.assertTrue(valid(out['points']))
        ev=Evaluator('HPPH',10000); p=decode((0,2,2)); e=ev(p)
        out=hill_climb(p,e,ev,random.Random(1),10000)
        self.assertEqual(out['termination'],'local_optimum')
        self.assertEqual(out['energy'],-1)
        for m in moves(out['points']):
            q=apply_move(out['points'],m)
            if valid(q): self.assertGreaterEqual(energy('HPPH',q),out['energy'])
    def test_learning_inheritance(self):
        g=(0,2,2)
        a=assess(g,'baldwinian',Evaluator('HPPH'),random.Random(1),10000)
        b=assess(g,'lamarckian',Evaluator('HPPH'),random.Random(1),10000)
        self.assertEqual(g,(0,2,2)); self.assertEqual(a['genotype'],g)
        self.assertEqual(a['learned_energy'],-1); self.assertNotEqual(a['learned_genotype'],g)
        self.assertEqual(b['genotype'],a['learned_genotype'])
        self.assertEqual(b['learned_energy'],energy('HPPH',decode(b['genotype'])))
    def test_invalid_fallback(self):
        # Forced crossover makes the child reverse onto its origin.
        class R:
            def random(self): return 0.
            def randrange(self,*a): return 1
        cfg={'crossover_rate':1.,'mutation_rate':0.}
        g,event=offspring((0,0,0),(1,1,1),R(),cfg)
        self.assertFalse(event['valid']); self.assertEqual(g,(0,0,0))
    def test_evaluation_budget_reproducible(self):
        for algo in ('darwinian','baldwinian','lamarckian'):
            with tempfile.TemporaryDirectory() as d:
                cfg={**CONFIG,'budget_mode':'evaluations'}
                a=run(BENCH,algo,3,cfg,Path(d)/'a'); b=run(BENCH,algo,3,cfg,Path(d)/'b')
                self.assertEqual(a['evaluations'],101); self.assertEqual(b['evaluations'],101)
                self.assertEqual(a['best']['energy'],b['best']['energy'])
                self.assertEqual(a['best']['genotype'],b['best']['genotype'])
                for x,y in zip(a['history'],b['history']):
                    self.assertEqual({k:v for k,v in x.items() if k!='seconds'}, {k:v for k,v in y.items() if k!='seconds'})
                self.assertEqual(a['evaluations'],sum(h['evaluated_individuals'] for h in a['history'])+a['local_evaluations'])
    def test_exact(self):
        exact=json.loads(Path('data/exact_short.json').read_text())
        self.assertEqual(exact['short4']['optimum'],-1)
        for r in exact.values(): self.assertEqual(energy(r['sequence'],r['points']),r['optimum'])
    def test_neighborhood_preserves_bonds(self):
        rng=random.Random(91)
        for n in (4,8,12):
            for _ in range(3):
                points=decode(random_walk(n,rng))
                for move in moves(points):
                    q=apply_move(points,move)
                    self.assertEqual(len(q),n)
                    self.assertTrue(all(sum(abs(a[k]-b[k]) for k in range(3))==1
                                        for a,b in zip(q,q[1:])))
    def test_darwinian_never_learns(self):
        def forbidden(*args): raise AssertionError('Darwinian called local search')
        ev=Evaluator('HPPH')
        p=assess((0,2,2),'darwinian',ev,random.Random(1),100,search=forbidden)
        self.assertEqual(ev.count,1)
        self.assertEqual(p['initial_energy'],p['learned_energy'])
        self.assertEqual(p['local_search']['termination'],'not_applied')
    def test_exhausted_evaluator_and_zero_learning_budget(self):
        ev=Evaluator('HPPH',1); points=decode((0,2,2)); e=ev(points)
        with self.assertRaises(BudgetExhausted): ev(points)
        out=hill_climb(points,e,ev,random.Random(1),100)
        self.assertEqual(out['termination'],'global_budget')
        self.assertEqual(ev.count,1)
        ev=Evaluator('HPPH'); e=ev(points)
        out=hill_climb(points,e,ev,random.Random(1),0)
        self.assertEqual(out['termination'],'local_budget')
        self.assertEqual(ev.count,1)
    def test_checkpoint_resume(self):
        import src.evolution as evo
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); original=evo.atomic_json
            def interrupted(path,value):
                original(path,value)
                if str(path).endswith('checkpoint.json'): raise RuntimeError('simulated interruption')
            with patch.object(evo,'atomic_json',interrupted):
                with self.assertRaises(RuntimeError): run(BENCH,'baldwinian',8,CONFIG,root/'resumed')
            resumed=run(BENCH,'baldwinian',8,CONFIG,root/'resumed'); fresh=run(BENCH,'baldwinian',8,CONFIG,root/'fresh')
            self.assertEqual(resumed['evaluations'],fresh['evaluations'])
            self.assertEqual(resumed['best']['genotype'],fresh['best']['genotype'])
            self.assertEqual(resumed['local_terminations'],fresh['local_terminations'])
            self.assertEqual([{k:v for k,v in h.items() if k!='seconds'} for h in resumed['history']],
                             [{k:v for k,v in h.items() if k!='seconds'} for h in fresh['history']])

if __name__=='__main__': unittest.main()
