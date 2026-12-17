"""Finite Boolean constraint benchmark. No labels/solver results enter features."""
from itertools import product, combinations
import numpy as np
N=6
PAIRS=list(combinations(range(N),2))
ATOMS=[(i,i,b) for i in range(N) for b in (0,1)]+[(i,j,b) for i,j in PAIRS for b in (0,1)]
INDEX={a:i for i,a in enumerate(ATOMS)}
ASSIGN=np.array(list(product((0,1),repeat=N)),dtype=np.int8)
SAT=np.stack([(ASSIGN[:,i]==b) if i==j else ((ASSIGN[:,i]^ASSIGN[:,j])==b) for i,j,b in ATOMS],1)
DIM=len(ATOMS)+N
def solve(atoms,q):
    valid=SAT[:,atoms].all(1)
    vals=np.unique(ASSIGN[valid,q])
    return (-1,'contradictory') if len(vals)==0 else ((-1,'ambiguous') if len(vals)==2 else (int(vals[0]),'answerable'))
def generate(n, rng, seen, kind):
    rows=[]; tries=0
    while len(rows)<n:
        tries+=1
        if tries>n*300: raise RuntimeError('Insufficient unique samples')
        q=int(rng.integers(N)); state=rng.integers(0,2,N)
        if kind=='answerable':
            # Satisfiable constraints drawn from one latent assignment; oracle checks identifiability.
            pool=[k for k,(i,j,b) in enumerate(ATOMS) if b==(state[i] if i==j else state[i]^state[j])]
            atoms=sorted(rng.choice(pool,size=int(rng.integers(3,13)),replace=False).tolist())
        elif kind=='ambiguous':
            pool=[k for k,(i,j,b) in enumerate(ATOMS) if b==(state[i] if i==j else state[i]^state[j])]
            atoms=sorted(rng.choice(pool,size=int(rng.integers(3,9)),replace=False).tolist())
        else:
            # Draw arbitrary constraint sets; reject anything satisfiable.
            atoms=sorted(rng.choice(len(ATOMS),size=int(rng.integers(3,13)),replace=False).tolist())
        label,category=solve(atoms,q)
        if category!=kind: continue
        key=tuple(atoms) # group all queries/orderings of an identical constraint system
        if key in seen: continue
        seen.add(key)
        x=np.zeros(DIM,dtype=np.float32); x[atoms]=1; x[len(ATOMS)+q]=1
        order=rng.permutation(2).tolist()
        rows.append(dict(x=x.tolist(),atoms=atoms,query=q,truth=label,kind=category,choices=order,correct_index=order.index(label) if label>=0 else -1))
    return rows
def splits(seed,ntrain=1600,nval=300,ntest=600):
    rng=np.random.default_rng(seed); seen=set()
    train=generate(ntrain,rng,seen,'answerable')
    val=generate(nval,rng,seen,'answerable')
    cal=generate(nval,rng,seen,'answerable')
    test=generate(ntest//2,rng,seen,'answerable')+generate(ntest//4,rng,seen,'ambiguous')+generate(ntest-ntest//2-ntest//4,rng,seen,'contradictory')
    rng.shuffle(test)
    return dict(train=train,validation=val,calibration=cal,test=test)
