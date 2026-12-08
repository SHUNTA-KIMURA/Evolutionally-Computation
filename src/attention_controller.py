"""Causal online replay, attention mating/cuts, and restartable neural state."""
import hashlib
import json
import math
import os
import random
import time
from collections import deque
from pathlib import Path
import numpy as np
from .attention_model import AttentionModel,sigmoid,softmax,parameter_counts
from .evolution import parent_record
from .operators import offspring,mutate
from .hp_model import decode,valid
from .selection import tournament
from .logging_utils import tuples


def metrics(individual):
    r=parent_record(individual)
    return [r['actual_genotype_energy'],r['learned_energy'],r['learning_gain']]


def outcome_reward(event):
    if not event['crossover']['applied'] or event.get('offspring_learned_energy') is None:return None
    if not event['valid']:return 0.
    gain=min(event['parent_a']['learned_energy'],event['parent_b']['learned_energy'])-event['offspring_learned_energy']
    return .5*(math.tanh(gain/8)+1.)  # sigmoid(gain/4); invalid raw child is never credited for fallback.

class AttentionController:
    def __init__(self,sequence,seed,config):
        init_started=time.perf_counter()
        self.config=config;self.variant=config['neural_variant'];self.cross=self.variant=='FG'
        self.model=AttentionModel(sequence,seed+3000003,self.cross,config['neural_learning_rate'],config=config)
        self.rng=random.Random(seed+4000003)
        self.replay=deque(maxlen=config['replay_capacity'])
        self.total_examples=0;self.invalid_examples=0;self.valid_examples=0;self.model_generation=-1
        self.history=[];self.inference_seconds=0.;self.training_seconds=0.
        self.pending_errors=[];self.pending_valid=[];self.pending_self=[];self.pending_mate=[];self.pending_cut=[]
        self.prequential_sum=0.;self.prequential_count=0;self.trained_prequential_sum=0.;self.trained_prequential_count=0
        self.population=None
        self.initialization_seconds=time.perf_counter()-init_started
    @property
    def active(self):return self.total_examples>=self.config['replay_warmup'] and self.model.steps>0
    def prepare(self,population,generation):
        start=time.perf_counter();self.population=population;self.ids={id(p):i for i,p in enumerate(population)}
        self.z=self.model.latent([p['genotype'] for p in population],[metrics(p) for p in population])
        self.mate=self.model.mating_matrix(self.z);self.generation=generation
        energies=[p['learned_energy'] for p in population];n=len(population);k=self.config['tournament_size']
        self.tournament_probs=[]
        for e in energies:
            better=sum(x<e for x in energies);tied=sum(x==e for x in energies)
            self.tournament_probs.append((((n-better)/n)**k-((n-better-tied)/n)**k)/tied)
        self.inference_seconds+=time.perf_counter()-start
    def choose_mate(self,a,population,rng,size):
        start=time.perf_counter();ia=self.ids[id(a)];scores=self.mate[ia]
        probs=np.asarray(softmax(scores/self.config['mate_temperature']),dtype=float)
        if not self.active:
            b=tournament(population,rng,size);mode='warmup_tournament'
        elif rng.random()<self.config['neural_exploration']:
            b=tournament(population,rng,size);mode='exploration_tournament'
        else:
            b=rng.choices(population,weights=probs.tolist(),k=1)[0];mode='attention'
        ib=self.ids[id(b)]
        info={'variant':self.variant,'decision_generation':self.generation,'model_version':self.model.steps,
              'trained_through_generation':self.model_generation,'replay_examples_available':self.total_examples,
              'active':self.active,'mate_selection':mode,'mate_logit':float(scores[ib]),
              'mate_prediction':float(sigmoid(scores[ib])),'mate_attention_probability':float(probs[ib]),
              'mate_proposal_probability':float((1-self.config['neural_exploration'])*probs[ib]+self.config['neural_exploration']*self.tournament_probs[ib]) if self.active else self.tournament_probs[ib],
              'self_mating':ia==ib,'mate_entropy':float(-np.sum(probs*np.log(np.maximum(probs,1e-30))))}
        self.pending_self.append(int(ia==ib));self.pending_mate.append(mode=='attention')
        self.inference_seconds+=time.perf_counter()-start
        return b,info
    def make_offspring(self,a,b,rng,config,info):
        start=time.perf_counter();ga=a['genotype'];gb=b['genotype'];extra=dict(info)
        if not self.cross or not self.active:
            inherited,birth=offspring(ga,gb,rng,config)
            extra.update(cut_selection='random' if birth['crossover']['applied'] else 'not_applied',
                         cut_prediction=extra['mate_prediction'] if birth['crossover']['applied'] else None,
                         cut_probability=1/(len(ga)-1) if birth['crossover']['applied'] else None)
            if self.cross and birth['crossover']['applied']:
                ia=self.ids[id(a)];ib=self.ids[id(b)]
                logits,_=self.model.cut_scores(self.z[ia],self.z[ib],ga,gb);point=birth['crossover']['point']
                extra['cut_prediction']=float(sigmoid(extra['mate_logit']+logits[0,point-1]))
                extra['cut_logit']=float(logits[0,point-1])
        else:
            if len(ga)>1 and rng.random()<config['crossover_rate']:
                ia=self.ids[id(a)];ib=self.ids[id(b)]
                cut_logits,attention=self.model.cut_scores(self.z[ia],self.z[ib],ga,gb)
                logits=np.asarray(cut_logits[0],dtype=float)
                probs=np.asarray(softmax(logits/config['cut_temperature']),dtype=float)
                if rng.random()<config['neural_exploration']:
                    point=rng.randrange(1,len(ga));mode='exploration_random'
                else:
                    point=rng.choices(range(1,len(ga)),weights=probs.tolist(),k=1)[0];mode='cross_attention'
                crossed=ga[:point]+gb[point:]
                cross_info={'applied':True,'point':point,'operation':'one_point'}
                extra.update(cut_selection=mode,cut_logit=float(logits[point-1]),
                    cut_prediction=float(sigmoid(extra['mate_logit']+logits[point-1])),cut_probability=float((1-config['neural_exploration'])*probs[point-1]+config['neural_exploration']/(len(ga)-1)),cut_attention_probability=float(probs[point-1]),
                    cut_entropy=float(-np.sum(probs*np.log(np.maximum(probs,1e-30)))))
                self.pending_cut.append(mode=='cross_attention')
            else:
                crossed=ga;cross_info={'applied':False,'point':None,'operation':'clone_A'}
                extra.update(cut_selection='not_applied',cut_prediction=None,cut_probability=None)
            mutated,mutation_info=mutate(crossed,rng,config['mutation_rate']);ok=valid(decode(mutated))
            inherited=mutated if ok else ga
            birth={'crossover':cross_info,'mutation':mutation_info,'after_crossover':crossed,
                   'after_mutation':mutated,'valid_after_crossover':valid(decode(crossed)),
                   'valid':ok,'fallback':'parent_A' if not ok else None}
        extra.update(parent_a_metrics=metrics(a),parent_b_metrics=metrics(b))
        birth['neural']=extra;self.inference_seconds+=time.perf_counter()-start
        return inherited,birth
    def observe(self,event,generation):
        info=event['neural'];assert info['decision_generation']<generation
        assert info['trained_through_generation']<=info['decision_generation']
        reward=outcome_reward(event);info['observed_reward']=reward;info['feedback_generation']=generation
        info['used_for_replay']=reward is not None
        if reward is None:return
        prediction=info['cut_prediction'] if self.cross else info['mate_prediction']
        err=(prediction-reward)**2;self.prequential_sum+=err;self.prequential_count+=1
        if info['active']:self.trained_prequential_sum+=err;self.trained_prequential_count+=1
        self.pending_errors.append(err);self.pending_valid.append(int(event['valid']))
        self.replay.append({'a':tuple(event['parent_a']['genotype']),'b':tuple(event['parent_b']['genotype']),
            'ma':info['parent_a_metrics'],'mb':info['parent_b_metrics'],'cut':event['crossover']['point'],
            'reward':reward,'feedback_generation':generation})
        self.total_examples+=1;self.valid_examples+=int(event['valid']);self.invalid_examples+=int(not event['valid'])
    def finish_generation(self,generation,train=True):
        start=time.perf_counter();losses=[];norms=[];max_feedback=-1
        if train and self.total_examples>=self.config['replay_warmup'] and len(self.replay)>=self.config['neural_batch_size']:
            items=list(self.replay)
            for _ in range(self.config['neural_updates_per_generation']):
                batch=self.rng.sample(items,self.config['neural_batch_size'])
                max_feedback=max(max_feedback,max(x['feedback_generation'] for x in batch))
                assert max_feedback<=generation
                loss,norm=self.model.train(batch);losses.append(loss);norms.append(norm)
            self.model_generation=generation
        duration=time.perf_counter()-start;self.training_seconds+=duration
        def average(xs):return sum(xs)/len(xs) if xs else None
        self.history.append({'generation':generation,'total_examples':self.total_examples,'buffer_size':len(self.replay),
            'optimizer_steps':self.model.steps,'train_loss':average(losses),'gradient_norm':average(norms),
            'prequential_mse':average(self.pending_errors),'observed_valid_rate':average(self.pending_valid),
            'self_mating_rate':average(self.pending_self),'attention_mating_rate':average(self.pending_mate),
            'cross_attention_cut_rate':average(self.pending_cut),'max_feedback_used':max_feedback,'training_seconds':duration})
        self.pending_errors=[];self.pending_valid=[];self.pending_self=[];self.pending_mate=[];self.pending_cut=[]
    def summary(self):
        return {'variant':self.variant,'parameter_count':sum(v.size for v in self.model.params.values()),
            'architecture':self.model.architecture,
            'active_parameter_count':parameter_counts(self.model.architecture)[self.variant],'optimizer_steps':self.model.steps,
            'total_examples':self.total_examples,'buffer_size':len(self.replay),'valid_examples':self.valid_examples,
            'invalid_examples':self.invalid_examples,'trained_through_generation':self.model_generation,
            'prequential_mse':self.prequential_sum/self.prequential_count if self.prequential_count else None,
            'trained_prequential_mse':self.trained_prequential_sum/self.trained_prequential_count if self.trained_prequential_count else None,
            'trained_prediction_count':self.trained_prequential_count,'inference_seconds':self.inference_seconds,
            'training_seconds':self.training_seconds,'initialization_seconds':self.initialization_seconds,'history':self.history}
    def save(self,root,name):
        root=Path(root);root.mkdir(parents=True,exist_ok=True);path=root/name;tmp=path.with_suffix('.tmp')
        arrays={f'p_{k}':v for k,v in self.model.params.items()}
        arrays.update({f'm_{k}':v for k,v in self.model.m.items()});arrays.update({f'v_{k}':v for k,v in self.model.v.items()})
        replay=list(self.replay);l=len(self.model.sequence)-1
        arrays.update(ra=np.array([x['a'] for x in replay],dtype=np.int8).reshape(-1,l),rb=np.array([x['b'] for x in replay],dtype=np.int8).reshape(-1,l),
            rma=np.array([x['ma'] for x in replay],dtype=np.float32).reshape(-1,3),rmb=np.array([x['mb'] for x in replay],dtype=np.float32).reshape(-1,3),
            rcut=np.array([x['cut'] for x in replay],dtype=np.int16),reward=np.array([x['reward'] for x in replay],dtype=np.float32),
            rgen=np.array([x['feedback_generation'] for x in replay],dtype=np.int32))
        with tmp.open('wb') as f:
            np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
        tmp.replace(path)
        return {'file':name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'rng':self.rng.getstate(),
                'stats':self.summary(),'pending_self':self.pending_self,'pending_mate':self.pending_mate,'pending_cut':self.pending_cut,
                'prequential_sum':self.prequential_sum,'prequential_count':self.prequential_count,
                'trained_prequential_sum':self.trained_prequential_sum,'trained_prequential_count':self.trained_prequential_count}
    def load(self,root,descriptor):
        path=Path(root)/descriptor['file'];assert hashlib.sha256(path.read_bytes()).hexdigest()==descriptor['sha256']
        with np.load(path,allow_pickle=False) as a:
            for k,expected in self.model.params.items():
                for prefix in ('p_','m_','v_'):
                    if a[prefix+k].shape!=expected.shape:raise ValueError('Checkpoint architecture mismatch: '+k)
                self.model.params[k]=a['p_'+k].copy();self.model.m[k]=a['m_'+k].copy();self.model.v[k]=a['v_'+k].copy()
            self.replay.clear()
            for i in range(len(a['reward'])):
                self.replay.append({'a':tuple(map(int,a['ra'][i])),'b':tuple(map(int,a['rb'][i])),
                    'ma':a['rma'][i].tolist(),'mb':a['rmb'][i].tolist(),'cut':int(a['rcut'][i]),
                    'reward':float(a['reward'][i]),'feedback_generation':int(a['rgen'][i])})
        s=descriptor['stats'];self.model.steps=s['optimizer_steps'];self.model_generation=s['trained_through_generation']
        for key in ('total_examples','valid_examples','invalid_examples','inference_seconds','training_seconds','history'):setattr(self,key,s[key])
        for key in ('pending_self','pending_mate','pending_cut','prequential_sum','prequential_count','trained_prequential_sum','trained_prequential_count'):setattr(self,key,descriptor[key])
        self.rng.setstate(tuples(descriptor['rng']))
    def artifacts(self,root,population):
        if not population:return
        z=self.model.latent([p['genotype'] for p in population],[metrics(p) for p in population])
        logits=self.model.mating_matrix(z);q=z@self.model.params['query'];k=z@self.model.params['key']
        np.savez_compressed(Path(root)/'embeddings.npz',z=z,query=q,key=k,mate_logits=logits,
            genotypes=np.array([p['genotype'] for p in population],dtype=np.int8),energies=np.array([metrics(p)[0] for p in population]))
        if self.cross:
            a=min(range(len(population)),key=lambda i:population[i]['learned_energy']);b=int(np.argmax(logits[a]))
            scores,att=self.model.cut_scores(z[a],z[b],population[a]['genotype'],population[b]['genotype'])
            np.savez_compressed(Path(root)/'example_cross_attention.npz',attention=np.asarray(att[0]),cut_logits=np.asarray(scores[0]),
                parent_a=np.array(population[a]['genotype']),parent_b=np.array(population[b]['genotype']),a_index=a,b_index=b)
