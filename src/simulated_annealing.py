"""Metropolis annealing over the exact same lattice moves as the HC baseline.

Returns the best visited conformation, not the last (possibly worse) state.
No equilibrium sampling or convergence-to-global-optimum claim is made.
"""
import math
from .hp_model import encode
from .local_search import moves, apply_move


def temperature(index, budget, initial=1.5, final=0.05):
    if initial<=0 or final<=0 or initial<final:
        raise ValueError('Require initial >= final > 0')
    fraction=min(1.,max(0.,index/max(1,budget-1)))
    return initial*(final/initial)**fraction


def metropolis(delta, temp, rng):
    if temp<=0: raise ValueError('Temperature must be positive')
    return delta<=0 or rng.random()<math.exp(-delta/temp)


def simulated_annealing(points, initial_energy, evaluator, rng, max_evaluations,
                        initial_temperature=1.5, final_temperature=0.05,
                        proposals_per_evaluation=200):
    temperature(0,max_evaluations,initial_temperature,final_temperature)
    if max_evaluations<0 or proposals_per_evaluation<1: raise ValueError('Invalid budget')
    start=evaluator.count; current=initial_energy; best_energy=current; best_points=points
    accepted=uphill=neutral=improving=proposals=0
    proposal_limit=max(1000,proposals_per_evaluation*max_evaluations)
    neighborhood=moves(points)
    def result(reason):
        return {'points':best_points,'genotype':encode(best_points),'energy':best_energy,
                'steps':accepted,'evaluations':evaluator.count-start,'proposals':proposals,
                'termination':reason,'accepted_moves':accepted,'accepted_uphill':uphill,
                'accepted_neutral':neutral,'accepted_improving':improving,
                'final_state_energy':current,'proposal_limit':proposal_limit,
                'initial_temperature':initial_temperature,'final_temperature':final_temperature}
    while True:
        if evaluator.remaining<=0: return result('global_budget')
        used=evaluator.count-start
        if used>=max_evaluations: return result('local_budget')
        if proposals>=proposal_limit: return result('proposal_budget')
        if not neighborhood: return result('no_move_descriptions')
        candidate=apply_move(points,rng.choice(neighborhood)); proposals+=1
        # Construction preserves unit bonds; invalid and unchanged proposals consume no energy evaluation.
        if candidate==points or len(set(candidate))!=len(candidate): continue
        temp=temperature(used,max_evaluations,initial_temperature,final_temperature)
        e=evaluator.evaluate_validated(candidate); delta=e-current
        if metropolis(delta,temp,rng):
            accepted+=1; uphill+=int(delta>0); neutral+=int(delta==0); improving+=int(delta<0)
            points=candidate; current=e; neighborhood=moves(points)
            if current<best_energy: best_points=points; best_energy=current
