from .hp_model import decode, encode, valid
from .genotype import pivot, NONIDENTITY

def crossover(a,b,rng,rate):
    if len(a)>1 and rng.random()<rate:
        point=rng.randrange(1,len(a))
        return a[:point]+b[point:], {'applied':True,'point':point,'operation':'one_point'}
    return a, {'applied':False,'point':None,'operation':'clone_A'}

def mutate(g,rng,rate):
    if rng.random()>=rate: return g, {'applied':False,'operation':None}
    i=rng.randrange(len(g)); ri=rng.randrange(len(NONIDENTITY))
    return encode(pivot(decode(g),i,NONIDENTITY[ri])), {'applied':True,'operation':'pivot','index':i,'rotation':ri}

def offspring(a,b,rng,config):
    crossed,cross_info=crossover(a,b,rng,config['crossover_rate'])
    mutated,mutation_info=mutate(crossed,rng,config['mutation_rate'])
    ok=valid(decode(mutated))
    # One attempt, then copy parent A. No fitness-biased repair and no energy costs.
    inherited=mutated if ok else a
    return inherited, {'crossover':cross_info,'mutation':mutation_info,
                      'after_crossover':crossed,'after_mutation':mutated,
                      'valid_after_crossover':valid(decode(crossed)),
                      'valid':ok,'fallback':'parent_A' if not ok else None}
