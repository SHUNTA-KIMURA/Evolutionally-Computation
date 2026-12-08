"""Configurable CPU encoder, directed Q/K mating, token cross-attention.

Autograd differentiates the neural loss only. No HP energy oracle is called here.
"""
import math
import numpy as np
import autograd.numpy as anp
from autograd import value_and_grad

MAX_BONDS=47
LATENT=48
KEY=12
TOKEN=8

def sigmoid(x):
    return .5*(anp.tanh(.5*x)+1.)

def softmax(x,axis=-1):
    e=anp.exp(x-anp.max(x,axis=axis,keepdims=True))
    return e/anp.sum(e,axis=axis,keepdims=True)

def architecture(config=None):
    config=config or {}
    result={'latent_dim':config.get('latent_dim',LATENT),
            'key_dim':config.get('key_dim',KEY),
            'token_dim':config.get('token_dim',TOKEN),
            'encoder_hidden':list(config.get('encoder_hidden',[]))}
    for name in ('latent_dim','key_dim','token_dim'):
        if type(result[name]) is not int or result[name]<=0:raise ValueError(name+' must be a positive integer')
    if any(type(n) is not int or n<=0 for n in result['encoder_hidden']):
        raise ValueError('encoder_hidden must contain positive integers')
    return result

def parameter_shapes(config=None):
    a=architecture(config);z,k,t=a['latent_dim'],a['key_dim'],a['token_dim']
    hidden=a['encoder_hidden']
    # Preserve legacy parameter order and RNG draws when no hidden layers are requested.
    shapes={'encoder_w':(hidden[-1] if hidden else 379,z),'encoder_b':(z,),
            'query':(z,k),'key':(z,k),'mate_b':(1,),
            'direction':(6,t),'position':(47,t),'hp':(4,t),'context_a':(z,t),'context_b':(z,t),
            'token_q':(t,t),'token_k':(t,t),'token_v':(t,t),'cut_hidden':(2*t,2*t),'cut_hidden_b':(2*t,),
            'cut_out':(2*t,1),'cut_out_b':(1,),'cut_position':(46,)}
    width=379
    for i,n in enumerate(hidden):
        shapes[f'encoder_hidden_{i}_w']=(width,n);shapes[f'encoder_hidden_{i}_b']=(n,);width=n
    return shapes

def parameter_counts(config=None):
    sizes={k:math.prod(v) for k,v in parameter_shapes(config).items()}
    active=sum(v for k,v in sizes.items() if k.startswith('encoder_') or k in ('query','key','mate_b'))
    return {'allocated':sum(sizes.values()),'F':active,'FG':sum(sizes.values())}

def initialize(seed,config=None):
    rng=np.random.default_rng(seed);p={}
    for name,shape in parameter_shapes(config).items():
        if name.endswith('_b') or name=='cut_position':p[name]=np.zeros(shape,dtype=np.float32)
        else:p[name]=rng.normal(0,1/math.sqrt(shape[0]),shape).astype(np.float32)
    return p

def input_features(genotypes,metrics,sequence):
    g=np.asarray(genotypes,dtype=np.int64);b,l=g.shape
    if l!=len(sequence)-1 or l>MAX_BONDS:raise ValueError('Unsupported genotype length')
    x=np.zeros((b,MAX_BONDS,8),dtype=np.float32)
    x[np.arange(b)[:,None],np.arange(l)[None,:],g]=1
    h=np.asarray([c=='H' for c in sequence],dtype=np.float32)
    x[:,:l,6]=h[:-1];x[:,:l,7]=h[1:]
    return np.concatenate([x.reshape(b,-1),np.asarray(metrics,dtype=np.float32)/len(sequence)],axis=1)

def encode(p,x):
    i=0
    while f'encoder_hidden_{i}_w' in p:
        x=anp.tanh(anp.dot(x,p[f'encoder_hidden_{i}_w'])+p[f'encoder_hidden_{i}_b']);i+=1
    return anp.tanh(anp.dot(x,p['encoder_w'])+p['encoder_b'])

def mate_logits(p,za,zb):
    q=anp.dot(za,p['query']);k=anp.dot(zb,p['key'])
    return anp.sum(q*k,axis=-1)/math.sqrt(p['query'].shape[1])+p['mate_b'][0]

def cut_logits(p,za,zb,ga,gb,hp_index,return_attention=False):
    l=ga.shape[1]
    a=p['direction'][ga]+p['position'][:l]+p['hp'][hp_index]+anp.dot(za,p['context_a'])[:,None,:]
    b=p['direction'][gb]+p['position'][:l]+p['hp'][hp_index]+anp.dot(zb,p['context_b'])[:,None,:]
    q=anp.dot(a,p['token_q']);k=anp.dot(b,p['token_k']);v=anp.dot(b,p['token_v'])
    attention=softmax(anp.einsum('bid,bjd->bij',q,k)/math.sqrt(p['token_q'].shape[1]))
    context=anp.einsum('bij,bjd->bid',attention,v)
    hidden=anp.tanh(anp.dot(anp.concatenate([a,context],axis=-1),p['cut_hidden'])+p['cut_hidden_b'])
    logits=anp.dot(hidden,p['cut_out'])[:,:,0]+p['cut_out_b'][0]
    logits=logits[:,:l-1]+p['cut_position'][:l-1]
    return (logits,attention) if return_attention else logits

def neural_loss(p,batch,use_cross_attention,hp_index):
    xa,xb,ga,gb,cuts,targets=batch
    za=encode(p,xa);zb=encode(p,xb);mate=mate_logits(p,za,zb)
    base=anp.mean((sigmoid(mate)-targets)**2)
    if not use_cross_attention:return base
    cutscores=cut_logits(p,za,zb,ga,gb,hp_index)
    selected=cutscores[anp.arange(len(cuts)),cuts-1]
    conditional=anp.mean((sigmoid(mate+selected)-targets)**2)
    return .5*base+.5*conditional

class AttentionModel:
    def __init__(self,sequence,seed,use_cross_attention,learning_rate=.001,config=None):
        self.architecture=architecture(config)
        self.sequence=sequence;self.params=initialize(seed,self.architecture);self.cross=use_cross_attention;self.lr=learning_rate
        h=np.array([c=='H' for c in sequence],dtype=np.int64);self.hp_index=2*h[:-1]+h[1:]
        self.m={k:np.zeros_like(v) for k,v in self.params.items()};self.v={k:np.zeros_like(v) for k,v in self.params.items()}
        self.steps=0;self.loss_grad=value_and_grad(neural_loss)
    def latent(self,gs,metrics):return np.asarray(encode(self.params,input_features(gs,metrics,self.sequence)))
    def mating_matrix(self,z):
        q=np.dot(z,self.params['query']);k=np.dot(z,self.params['key'])
        return q@k.T/math.sqrt(self.params['query'].shape[1])+self.params['mate_b'][0]
    def cut_scores(self,za,zb,ga,gb):
        return cut_logits(self.params,za[None,:],zb[None,:],np.asarray(ga,dtype=int)[None,:],np.asarray(gb,dtype=int)[None,:],self.hp_index,True)
    def make_batch(self,items):
        ga=np.asarray([x['a'] for x in items],dtype=np.int64);gb=np.asarray([x['b'] for x in items],dtype=np.int64)
        xa=input_features(ga,[x['ma'] for x in items],self.sequence);xb=input_features(gb,[x['mb'] for x in items],self.sequence)
        return xa,xb,ga,gb,np.asarray([x['cut'] for x in items],dtype=np.int64),np.asarray([x['reward'] for x in items],dtype=np.float32)
    def train(self,items):
        batch=self.make_batch(items);loss,grad=self.loss_grad(self.params,batch,self.cross,self.hp_index)
        if not np.isfinite(loss) or any(not np.all(np.isfinite(v)) for v in grad.values()):raise FloatingPointError('Nonfinite neural gradient')
        norm=float(np.sqrt(sum(np.sum(v*v) for v in grad.values())));scale=min(1.,1/max(norm,1e-12))
        self.steps+=1
        for key in self.params:
            g=np.asarray(grad[key],dtype=np.float32)*scale
            self.m[key]=.9*self.m[key]+.1*g;self.v[key]=.999*self.v[key]+.001*g*g
            mh=self.m[key]/(1-.9**self.steps);vh=self.v[key]/(1-.999**self.steps)
            self.params[key]-=self.lr*mh/(np.sqrt(vh)+1e-8)
        return float(loss),norm
