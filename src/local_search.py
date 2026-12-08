"""Random-order first improvement, strict descent, exhaustive defined neighborhood."""
from .hp_model import DIRECTIONS, valid, encode
from .genotype import NONIDENTITY, pivot

def moves(points):
    n=len(points)
    # Global rotations (pivot zero) do not change contacts, so are excluded.
    out=[('pivot',i,r) for i in range(1,n-1) for r in range(len(NONIDENTITY))]
    out += [('head',0,d) for d in range(6)]
    out += [('corner',i,0) for i in range(1,n-1)
            if sum(abs(points[i-1][k]-points[i+1][k]) for k in range(3))==2
            and sum(points[i-1][k]!=points[i+1][k] for k in range(3))==2]
    return out

def apply_move(points, move):
    kind,i,r=move
    if kind=='pivot': return pivot(points,i,NONIDENTITY[r])
    q=list(points)
    if kind=='head': q[0]=tuple(points[1][k]+DIRECTIONS[r][k] for k in range(3))
    else: q[i]=tuple(points[i-1][k]+points[i+1][k]-points[i][k] for k in range(3))
    return tuple(q)

def hill_climb(points, initial_energy, evaluator, rng, max_evaluations):
    start=evaluator.count; steps=0; proposals=0; current=initial_energy
    def result(reason):
        return {'points':points, 'genotype':encode(points), 'energy':current,
                'steps':steps,'evaluations':evaluator.count-start,
                'proposals':proposals,'termination':reason}
    while True:
        neighborhood=moves(points); rng.shuffle(neighborhood)
        improved=False
        for move in neighborhood:
            candidate=apply_move(points,move); proposals+=1
            # All defined moves preserve unit bonds; only collisions need checking.
            if candidate==points or len(set(candidate))!=len(candidate): continue
            if evaluator.remaining<=0:
                return result('global_budget')
            if evaluator.count-start>=max_evaluations:
                return result('local_budget')
            e=evaluator.evaluate_validated(candidate)
            if e<current:
                points=candidate; current=e; steps+=1; improved=True
                break
        if not improved: return result('local_optimum')

