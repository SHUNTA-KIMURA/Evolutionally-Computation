"""Enumerate every rooted SAW with first bond +x (rotation reduction only)."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.hp_model import DIRECTIONS, energy
from src.logging_utils import atomic_json

def exact(sequence):
    points=[(0,0,0),(1,0,0)]; used=set(points); best=0; best_points=None; count=0
    def visit():
        nonlocal best,best_points,count
        if len(points)==len(sequence):
            count+=1; e=energy(sequence,points)
            if best_points is None or e<best: best=e; best_points=list(points)
            return
        p=points[-1]
        for d in DIRECTIONS:
            q=tuple(p[k]+d[k] for k in range(3))
            if q in used: continue
            points.append(q); used.add(q); visit(); used.remove(q); points.pop()
    visit()
    return {'sequence':sequence,'optimum':best,'points':best_points,'enumerated_walks':count,'method':'all rooted 3D SAWs, first bond fixed to +x'}

if __name__=='__main__':
    path=Path('data/benchmarks.json'); benches=json.loads(path.read_text()); results={}
    for b in benches:
        if b['id'].startswith('short'):
            r=exact(b['expanded']); print(b['id'],r['optimum'],r['enumerated_walks'])
            results[b['id']]=r; b['reference_energy']=r['optimum']; b['reference_status']='verified_exhaustive'
    atomic_json('data/exact_short.json',results); atomic_json(path,benches)
