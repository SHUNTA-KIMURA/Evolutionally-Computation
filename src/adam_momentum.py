"""Discrete Adam-inspired operator selection with history-supported barrier moves.

Not Adam on a differentiable HP energy: reward=-delta_energy substitutes for a
signed observation, not a gradient. Memories are per move family, reset per call.
"""
import math
from collections import defaultdict
from dataclasses import dataclass,field
from .hp_model import encode
from .local_search import moves,apply_move

@dataclass
class AdamMemory:
    beta1: float = .9
    beta2: float = .999
    epsilon: float = 1e-8
    states: dict = field(default_factory=dict)

    def __post_init__(self):
        if not (0<=self.beta1<1 and 0<=self.beta2<1 and self.epsilon>0):
            raise ValueError('Invalid Adam moment parameters')

    def observe(self,key,reward):
        if not math.isfinite(reward):raise ValueError('Nonfinite reward')
        m,v,t=self.states.get(key,(0.,0.,0))
        m=self.beta1*m+(1-self.beta1)*reward
        v=self.beta2*v+(1-self.beta2)*reward*reward
        self.states[key]=(m,v,t+1)

    def score(self,key):
        if key not in self.states:return 0.
        m,v,t=self.states[key]
        corrected_m=m/(1-self.beta1**t)
        corrected_v=v/(1-self.beta2**t)
        return corrected_m/(math.sqrt(corrected_v)+self.epsilon)

    def snapshot(self):
        return {k:{'m':m,'v':v,'observations':t,'score':self.score(k)} for k,(m,v,t) in sorted(self.states.items())}


def feature(move):
    kind,index,rotation=move
    return f'{kind}:{rotation}' if kind in ('pivot','head') else 'corner'


def group_moves(points):
    groups=defaultdict(list)
    for move in moves(points):groups[feature(move)].append(move)
    return dict(groups)


def cumulative_weights(groups,memory,selection_temperature):
    keys=list(groups);scores=[memory.score(k) for k in keys];peak=max(scores,default=0.)
    total=0.;cumulative=[]
    # Multiplicity preserves a uniform distribution over move descriptions when
    # all memories are zero. Every individual move is weighted by exp(score/tau).
    for key,score in zip(keys,scores):
        total+=len(groups[key])*math.exp((score-peak)/selection_temperature)
        cumulative.append(total)
    return keys,cumulative


def accept(delta,score_before,uphill_cap=1,support_scale=1.5):
    # Decisions use PRE-observation history. No thermal acceptance probability.
    return delta<0 or (delta<=uphill_cap and score_before>0 and delta<support_scale*score_before)


def adam_momentum_search(points,initial_energy,evaluator,rng,max_evaluations,
                         beta1=.9,beta2=.999,epsilon=1e-8,
                         selection_temperature=.5,uphill_cap=1,support_scale=1.5,
                         proposals_per_evaluation=200):
    if max_evaluations<0 or selection_temperature<=0 or uphill_cap<0 or support_scale<0 or proposals_per_evaluation<1:
        raise ValueError('Invalid search configuration')
    memory=AdamMemory(beta1,beta2,epsilon)
    start=evaluator.count;current=initial_energy;best=initial_energy;best_points=points
    accepted=uphill=neutral=improving=proposals=0
    proposal_limit=max(1000,proposals_per_evaluation*max_evaluations)
    groups=group_moves(points);keys,cumulative=cumulative_weights(groups,memory,selection_temperature)
    accepted_barriers=[]
    def result(reason):
        return {'points':best_points,'genotype':encode(best_points),'energy':best,
                'steps':accepted,'evaluations':evaluator.count-start,'proposals':proposals,'termination':reason,
                'accepted_moves':accepted,'accepted_uphill':uphill,'accepted_neutral':neutral,
                'accepted_improving':improving,'final_state_energy':current,
                'proposal_limit':proposal_limit,'memory_reset':'per_individual_search',
                'moment_observations':sum(v[2] for v in memory.states.values()),
                'final_moments':memory.snapshot(),'accepted_barriers':accepted_barriers}
    while True:
        if evaluator.remaining<=0:return result('global_budget')
        if evaluator.count-start>=max_evaluations:return result('local_budget')
        if proposals>=proposal_limit:return result('proposal_budget')
        if not keys:return result('no_move_descriptions')
        key=rng.choices(keys,cum_weights=cumulative,k=1)[0]
        candidate=apply_move(points,rng.choice(groups[key]));proposals+=1
        if candidate==points or len(set(candidate))!=len(candidate):continue
        score_before=memory.score(key)
        e=evaluator.evaluate_validated(candidate);delta=e-current
        take=accept(delta,score_before,uphill_cap,support_scale)
        # All valid evaluated candidates teach the memory, including rejected moves.
        memory.observe(key,-delta)
        if take:
            accepted+=1;uphill+=int(delta>0);neutral+=int(delta==0);improving+=int(delta<0)
            if delta>0:accepted_barriers.append({'feature':key,'delta_energy':delta,'score_before':score_before,'evaluation':evaluator.count-start})
            points=candidate;current=e;groups=group_moves(points)
            if e<best:best=e;best_points=points
        keys,cumulative=cumulative_weights(groups,memory,selection_temperature)
