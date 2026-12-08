"""Absolute directions; canonical keys quotient the 24 proper cube rotations."""
import itertools
from .hp_model import DIRECTIONS, DIR_INDEX, decode

def parity(p):
    return (-1)**sum(p[i]>p[j] for i in range(3) for j in range(i+1,3))

ROTATIONS = tuple((p,s) for p in itertools.permutations(range(3))
                  for s in itertools.product((-1,1), repeat=3) if parity(p)*s[0]*s[1]*s[2]==1)
IDENTITY = ((0,1,2),(1,1,1))
NONIDENTITY = tuple(r for r in ROTATIONS if r != IDENTITY)

def rotate(v, rotation):
    p,s = rotation
    return tuple(v[p[k]]*s[k] for k in range(3))

ROT_MAPS = tuple(tuple(DIR_INDEX[rotate(d,r)] for d in DIRECTIONS) for r in ROTATIONS)

def canonical(g):
    return min(tuple(m[d] for d in g) for m in ROT_MAPS)

def diversity(genotypes):
    return len({canonical(g) for g in genotypes})/len(genotypes) if genotypes else 0.

def random_walk(length, rng):
    # Kinetic self-avoiding growth, restarted after trapping; not a uniform SAW sampler.
    while True:
        sites={(0,0,0)}; g=[]; p=(0,0,0)
        for _ in range(length-1):
            options=[]
            for d,v in enumerate(DIRECTIONS):
                q=tuple(p[k]+v[k] for k in range(3))
                if q not in sites: options.append((d,q))
            if not options: break
            d,p=rng.choice(options); g.append(d); sites.add(p)
        if len(g)==length-1: return tuple(g)

def pivot(points, index, rotation):
    origin=points[index]; axes,signs=rotation
    a,b,c=axes; sx,sy,sz=signs; ox,oy,oz=origin
    oa,ob,oc=origin[a],origin[b],origin[c]
    return points[:index+1]+tuple((ox+sx*(q[a]-oa),oy+sy*(q[b]-ob),oz+sz*(q[c]-oc))
                                for q in points[index+1:])
