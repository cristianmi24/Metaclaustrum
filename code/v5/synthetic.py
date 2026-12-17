"""Graph constraint generator. Exact enumeration is used ONLY to construct labels.
Every class uses identical constraint-count strata and no opposing duplicate constraints.
"""
import argparse, hashlib, json
from pathlib import Path
from itertools import combinations,product
import numpy as np
import pandas as pd
N=8
PAIRS=[(i,i) for i in range(N)]+list(combinations(range(N),2))
A=np.array(list(product((0,1),repeat=N)),dtype=np.int8)
V=np.stack([A[:,i] if i==j else A[:,i]^A[:,j] for i,j in PAIRS],1)
def oracle(idx,b,q):
    good=(V[:,idx]==b).all(1)
    vals=np.unique(A[good,q])
    return 3 if len(vals)==0 else 2 if len(vals)==2 else int(vals[0])
def key(idx,b):
    return tuple(sorted((int(i),int(v)) for i,v in zip(idx,b)))
def encode(idx,b,q):
    nodes=np.zeros((N,3),np.float32);edges=np.zeros((N,N,2),np.float32)
    nodes[q,2]=1
    for k,v in zip(idx,b):
        i,j=PAIRS[k]
        if i==j:nodes[i,v]=1
        else:edges[i,j,v]=edges[j,i,v]=1
    return nodes,edges
def build(n,counts,rng,seen):
    assert n%(4*len(counts))==0
    data=[];quota=n//(4*len(counts))
    for c in counts:
        for label in range(4):
            done=0;tries=0
            while done<quota:
                tries+=1
                if tries>quota*2000:raise RuntimeError((c,label,done))
                idx=np.sort(rng.choice(len(PAIRS),c,replace=False))
                q=int(rng.integers(N))
                state=int(rng.integers(len(A)))
                b=V[state,idx].copy()
                if label==3:b[int(rng.integers(c))]^=1
                k=key(idx,b)
                if k in seen or oracle(idx,b,q)!=label:continue
                seen.add(k);done+=1
                data.append((idx,b,q,label))
    rng.shuffle(data)
    return data
def save(rows,out,name,pairs=None):
    x,e=zip(*(encode(i,b,q) for i,b,q,y in rows))
    ids=[hashlib.sha256(repr(key(i,b)).encode()).hexdigest() for i,b,q,y in rows]
    np.savez_compressed(out/(name+'.npz'),nodes=x,edges=e,y=[r[3] for r in rows])
    pd.DataFrame({'id':ids,'group':ids if pairs is None else pairs,'truth':[r[3] for r in rows],'depth':[len(r[0]) for r in rows]}).to_csv(out/(name+'.csv.gz'),index=False)
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(2026121705);seen=set()
    sizes=[80,40,40,40,32] if a.smoke else [12000,2000,2000,3000,2400]
    for name,n,c in zip(['train','val','calibration','test','ood'],sizes,[range(4,9)]*4+[range(10,14)]):
        rows=build(n,c,rng,seen);save(rows,a.out,name)
        if name=='test': test=rows
    # Intervention flips one existing constraint, recomputes ground truth, no solver feature.
    pert=[];pairs=[]
    for idx,b,q,y in test:
        for j in rng.permutation(len(b)):
            b2=b.copy();b2[j]^=1;k=key(idx,b2)
            if k in seen:continue
            seen.add(k);pert.append((idx,b2,q,oracle(idx,b2,q)))
            pairs.append(hashlib.sha256(repr(key(idx,b)).encode()).hexdigest());break
    save(pert,a.out,'counterfactual',pairs)
    print('Generated',sizes,'counterfactual',len(pert),flush=True)
if __name__=='__main__':main()
