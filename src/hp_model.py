"""Cubic-lattice geometry, strict parser, and counted energy evaluations."""
from dataclasses import dataclass

DIRECTIONS = ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1))
DIR_INDEX = {d:i for i,d in enumerate(DIRECTIONS)}

def expand(text):
    text = ''.join(text.split())
    pos = 0
    def group(nested=False):
        nonlocal pos
        out = ''
        while pos < len(text) and text[pos] != ')':
            char = text[pos]; pos += 1
            if char in 'HP': token = char
            elif char == '(':
                token = group(True)
                if pos >= len(text) or text[pos] != ')': raise ValueError('Unclosed group')
                pos += 1
                if not token: raise ValueError('Empty group')
            else: raise ValueError(f'Unexpected token: {char}')
            start = pos
            while pos < len(text) and text[pos].isdigit(): pos += 1
            count = int(text[start:pos]) if pos > start else 1
            if not 1 <= count <= 10000: raise ValueError('Invalid repetition')
            out += token * count
            if len(out) > 10000: raise ValueError('Sequence too long')
        return out
    result = group()
    if pos != len(text) or not result: raise ValueError('Malformed sequence')
    return result

def decode(genotype):
    points = [(0,0,0)]
    for d in genotype:
        if type(d) is not int or not 0 <= d < 6: raise ValueError('Invalid direction')
        x,y,z = points[-1]; dx,dy,dz = DIRECTIONS[d]
        points.append((x+dx,y+dy,z+dz))
    return tuple(points)

def encode(points):
    return tuple(DIR_INDEX[tuple(b[k]-a[k] for k in range(3))] for a,b in zip(points,points[1:]))

def valid(points, length=None):
    return ((length is None or len(points)==length) and len(set(map(tuple,points)))==len(points)
            and all(sum(abs(b[k]-a[k]) for k in range(3))==1 for a,b in zip(points,points[1:])))

def contacts(sequence, points):
    if len(sequence) != len(points) or not valid(points): raise ValueError('Invalid conformation')
    return [(i,j) for i,a in enumerate(points) if sequence[i]=='H'
            for j in range(i+2,len(points)) if sequence[j]=='H'
            and sum(abs(a[k]-points[j][k]) for k in range(3))==1]

def energy(sequence, points):
    return -len(contacts(sequence, points))

class BudgetExhausted(Exception): pass

@dataclass
class Evaluator:
    sequence: str
    limit: int | None = None
    count: int = 0
    observer: object = None

    @property
    def remaining(self):
        return self.limit-self.count if self.limit is not None else float('inf')

    def __call__(self, points):
        if self.remaining <= 0: raise BudgetExhausted()
        if len(points)!=len(self.sequence) or not valid(points): raise ValueError('Invalid structure')
        return self.evaluate_validated(points)

    def evaluate_validated(self, points):
        """Internal fast path: caller has proved adjacency and self avoidance."""
        if self.remaining <= 0: raise BudgetExhausted()
        # Each nonconsecutive H-H contact is counted only from its lower index.
        sites = {p:i for i,p in enumerate(points) if self.sequence[i]=='H'}
        e = 0
        for (x,y,z),i in sites.items():
            for dx,dy,dz in DIRECTIONS:
                j = sites.get((x+dx,y+dy,z+dz),-1)
                if j > i+1: e -= 1
        self.count += 1
        if self.observer is not None: self.observer(e,points,self.count)
        return e
