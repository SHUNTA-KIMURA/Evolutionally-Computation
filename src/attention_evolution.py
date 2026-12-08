"""Attention extension of frozen baseline; controller=None reproduces its search trajectory."""
import hashlib
import json
import random
import time
from pathlib import Path
from .hp_model import decode, encode, Evaluator
from .genotype import random_walk, diversity
from .local_search import hill_climb
from .operators import offspring
from .selection import tournament
from .logging_utils import atomic_json, write_events, tuples

ALGORITHMS=('darwinian','baldwinian','lamarckian')

def assess(g, algorithm, evaluator, rng, local_budget, search=hill_climb):
    points=decode(g); initial=evaluator(points)
    if algorithm=='darwinian':
        learned={'points':points,'genotype':g,'energy':initial,'steps':0,'evaluations':0,
                 'proposals':0,'termination':'not_applied'}
    else: learned=search(points,initial,evaluator,rng,local_budget)
    return {'initial_genotype':g,'genotype':learned['genotype'] if algorithm=='lamarckian' else g,
            'learned_genotype':learned['genotype'],'initial_energy':initial,
            'learned_energy':learned['energy'],'learning_gain':initial-learned['energy'],
            'local_search':{k:v for k,v in learned.items() if k not in ('points','genotype','energy')}}

def parent_record(p):
    return {'genotype':p['genotype'],'initial_genotype':p['initial_genotype'],
            'initial_energy':p['initial_energy'],'learned_energy':p['learned_energy'],
            'learning_gain':p['learning_gain'],
            'actual_genotype_energy':p['learned_energy'] if p['genotype']==p['learned_genotype'] else p['initial_energy']}

def run(benchmark, algorithm, seed, config, output, controller=None):
    if algorithm not in ALGORITHMS: raise ValueError(algorithm)
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    core=('hp_model.py','genotype.py','operators.py','local_search.py','selection.py','evolution.py','logging_utils.py','attention_evolution.py','attention_model.py','attention_controller.py','attention_experiment.py')
    code_hash=hashlib.sha256(b''.join((Path(__file__).parent/f).read_bytes() for f in core)).hexdigest()
    signature={'benchmark':benchmark,'algorithm':algorithm,'seed':seed,'config':config,'implementation_sha256':code_hash}
    fingerprint=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    result_path=output/'result.json'; checkpoint=output/'checkpoint.json'
    if result_path.exists():
        completed=json.loads(result_path.read_text())
        if completed['fingerprint']!=fingerprint: raise ValueError('Config mismatch; use a new output directory')
        return completed
    started=time.perf_counter(); elapsed_offset=controller.initialization_seconds if controller is not None else 0.
    init_rng=random.Random(seed); evolution_rng=random.Random(seed+1000003); learning_rng=random.Random(seed+2000003)
    pop_size=config['population_size']
    if not (0<=config['elites']<pop_size): raise ValueError('Invalid elites')
    limit=config.get('evaluation_budget') if config['budget_mode']=='evaluations' else None
    if limit is not None and limit<pop_size: raise ValueError('Budget must cover initial population')
    evaluator=Evaluator(benchmark['expanded'],limit)
    state={'next_generation':0,'population':[{'genotype':random_walk(benchmark['length'],init_rng),'birth':None} for _ in range(pop_size)],
           'history':[],'trace':[],'best':None,'target':None,'invalid_offspring':0,'offspring_attempts':0,
           'local_terminations':{},'local_steps':0,'local_evaluations':0}
    if checkpoint.exists():
        saved=json.loads(checkpoint.read_text())
        if saved['fingerprint']!=fingerprint: raise ValueError('Checkpoint config mismatch')
        state=saved['state']; elapsed_offset=saved['elapsed_seconds']+(controller.initialization_seconds if controller is not None else 0.); evaluator.count=saved['evaluations']
        if controller is not None:
            controller.load(output,saved['neural'])
            for path in output.glob('neural_g*.npz'):
                if path.name!=saved['neural']['file']:path.unlink()
        evolution_rng.setstate(tuples(saved['evolution_rng'])); learning_rng.setstate(tuples(saved['learning_rng']))
        for p in state['population']: p['genotype']=tuple(p['genotype'])
        for path in (output/'events').glob('*.jsonl.gz'):
            if int(path.name.split('.')[0])>=state['next_generation']: path.unlink()
    def elapsed(): return elapsed_offset+time.perf_counter()-started
    generation=state['next_generation']; owner=None
    def observe(e,points,count):
        if state['best'] is None or e<state['best']['energy']:
            state['best']={'energy':e,'genotype':encode(points),'points':points,
                           'initial_genotype':owner,'generation':generation,'evaluations':count,'seconds':elapsed()}
            state['trace'].append({k:state['best'][k] for k in ('energy','generation','evaluations','seconds')})
        if state['target'] is None and e<=benchmark['reference_energy']:
            state['target']={'generation':generation,'evaluations':count,'seconds':elapsed()}
    evaluator.observer=observe
    run_id=output.name
    stop=None
    while True:
        generation=state['next_generation']; assessed=[]; events=[]
        for j,p in enumerate(state['population']):
            if evaluator.remaining<=0: break
            owner=tuple(p['genotype'])
            item=assess(owner,algorithm,evaluator,learning_rng,config['local_evaluation_budget'])
            assessed.append(item)
            ls=item['local_search']; reason=ls['termination']
            state['local_terminations'][reason]=state['local_terminations'].get(reason,0)+1
            state['local_steps']+=ls['steps']; state['local_evaluations']+=ls['evaluations']
            birth=p.get('birth')
            if birth is not None:
                event=dict(birth)
                event.update(run_id=run_id,seed=seed,benchmark_id=benchmark['id'],generation=generation,
                             offspring_initial_genotype=owner,offspring_initial_energy=item['initial_energy'],
                             offspring_learned_genotype=item['learned_genotype'],
                             offspring_learned_energy=item['learned_energy'],offspring_learning_gain=item['learning_gain'],
                             local_search=ls,offspring_survives=bool(event['valid']),
                             inherited_candidate_survives=True)
                if controller is not None:controller.observe(event,generation)
                events.append(event)
        # Account for candidates generated before a global budget ended mid-generation.
        for p in state['population'][len(assessed):]:
            if p.get('birth') is not None:
                event=dict(p['birth']); event.update(run_id=run_id,seed=seed,benchmark_id=benchmark['id'],
                    generation=generation,offspring_initial_genotype=p['genotype'],
                    offspring_initial_energy=None,offspring_learned_energy=None,offspring_learning_gain=None,
                    local_search={'termination':'not_evaluated_global_budget'},
                    offspring_survives=False,inherited_candidate_survives=False)
                if controller is not None:controller.observe(event,generation)
                events.append(event)
        if assessed:
            n=len(assessed)
            state['history'].append({'generation':generation,'evaluated_individuals':n,'complete':n==pop_size,
                'mean_initial_energy':sum(p['initial_energy'] for p in assessed)/n,
                'best_initial_energy':min(p['initial_energy'] for p in assessed),
                'mean_learned_energy':sum(p['learned_energy'] for p in assessed)/n,
                'best_learned_energy':min(p['learned_energy'] for p in assessed),
                'mean_learning_gain':sum(p['learning_gain'] for p in assessed)/n,
                'diversity':diversity([p['genotype'] for p in assessed]),
                'best_energy':state['best']['energy'],'evaluations':evaluator.count,'seconds':elapsed()})
        write_events(output/'events'/f'{generation:06d}.jsonl.gz',events)
        if evaluator.remaining<=0: stop='evaluation_budget'
        elif config['budget_mode']=='generations' and generation>=config['max_generations']: stop='generation_budget'
        elif config.get('stop_on_target',False) and state['target'] is not None: stop='target'
        if controller is not None:controller.finish_generation(generation,train=not bool(stop))
        if stop: break
        parents=assessed
        if controller is not None:controller.prepare(parents,generation)
        next_pop=[{'genotype':p['genotype'],'birth':None} for p in sorted(parents,key=lambda p:p['learned_energy'])[:config['elites']]]
        while len(next_pop)<pop_size:
            a=tournament(parents,evolution_rng,config['tournament_size'])
            if controller is None:
                b=tournament(parents,evolution_rng,config['tournament_size'])
                g,birth=offspring(a['genotype'],b['genotype'],evolution_rng,config)
            else:
                b,neural=controller.choose_mate(a,parents,evolution_rng,config['tournament_size'])
                g,birth=controller.make_offspring(a,b,evolution_rng,config,neural)
            birth.update(parent_a=parent_record(a),parent_b=parent_record(b))
            state['offspring_attempts']+=1; state['invalid_offspring']+=int(not birth['valid'])
            next_pop.append({'genotype':g,'birth':birth})
        state['population']=next_pop; state['next_generation']=generation+1
        neural=controller.save(output,f'neural_g{generation+1:06d}.npz') if controller is not None else None
        atomic_json(checkpoint,{'neural':neural,'fingerprint':fingerprint,'state':state,'evaluations':evaluator.count,
            'elapsed_seconds':elapsed(),'evolution_rng':evolution_rng.getstate(),'learning_rng':learning_rng.getstate()})
        if controller is not None:
            for path in output.glob('neural_g*.npz'):
                if path.name!=neural['file']:path.unlink()
    result={**signature,'fingerprint':fingerprint,'run_id':run_id,'best':state['best'],'target':state['target'],
            'success':state['target'] is not None,'gap':state['best']['energy']-benchmark['reference_energy'],
            'generations':generation,'completed_generations':sum(h['complete'] for h in state['history'])-1,
            'evaluations':evaluator.count,'elapsed_seconds':elapsed(),'termination':stop,
            'history':state['history'],'trace':state['trace'],'local_terminations':state['local_terminations'],
            'local_steps':state['local_steps'],'local_evaluations':state['local_evaluations'],
            'invalid_offspring':state['invalid_offspring'],'offspring_attempts':state['offspring_attempts'],
            'final_population':assessed}
    if controller is not None:
        result['neural']=controller.summary()
        result['neural_state']=controller.save(output,'model_final.npz')
        controller.artifacts(output,assessed)
        atomic_json(output/'neural_history.json',controller.history)
        result['elapsed_seconds']=elapsed()
    atomic_json(result_path,result)
    return json.loads(result_path.read_text())
