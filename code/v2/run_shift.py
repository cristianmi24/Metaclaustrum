"""Pre-specified structural shift: 13–15 constraints vs 3–12 in training.
Uses frozen V2 weights and thresholds; no new fitting. Ambiguity is not included
because dense systems rarely leave a queried variable free.
"""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from dataset import N,ATOMS,DIM,solve
from model import Cortex,Hub
from run_experiments import simulate,npy
from metrics import evaluate
def shifted(seed,n):
    rng=np.random.default_rng(seed+73421); rows=[];seen=set()
    for kind in ('answerable','contradictory'):
        count=0
        while count<n:
            state=rng.integers(0,2,N); q=int(rng.integers(N))
            pool=[k for k,(i,j,b) in enumerate(ATOMS) if b==(state[i] if i==j else state[i]^state[j])] if kind=='answerable' else list(range(len(ATOMS)))
            atoms=sorted(rng.choice(pool,size=int(rng.integers(13,16)),replace=False).tolist())
            y,cat=solve(atoms,q)
            if cat!=kind or tuple(atoms) in seen:continue
            seen.add(tuple(atoms)); x=np.zeros(DIM,np.float32);x[atoms]=1;x[len(ATOMS)+q]=1
            choices=rng.permutation(2).tolist();rows.append(dict(x=x.tolist(),atoms=atoms,query=q,truth=y,kind=kind,choices=choices));count+=1
    rng.shuffle(rows);return rows
def main():
    p=argparse.ArgumentParser();p.add_argument('--run',default='results/v2');p.add_argument('--n',type=int,default=200);a=p.parse_args()
    torch.set_num_threads(2);base=Path(a.run);summary=json.loads((base/'summary.json').read_text());layers=summary['config']['layers'];out=[]
    for seed in summary['config']['seeds']:
        root=base/f'seed{seed}'; rows=shifted(seed,a.n);torch.manual_seed(seed)
        ck=torch.load(root/'models.pt',map_location='cpu',weights_only=True);h=torch.load(root/'hub_4.pt',map_location='cpu',weights_only=True)
        m=Cortex(DIM,layers=layers);m.load_state_dict(ck['cortex']);m.eval()
        hub=Hub(4);hub.load_state_dict(h['model']);hub.eval()
        threshold=json.loads((root/'results.json').read_text())['metrics']['local_4']['threshold']
        x=torch.tensor([r['x'] for r in rows]);l,_,b,k=simulate(m,x,hub,h['mean'],h['std'],h['theta'],'local',critical=threshold)
        fl,f,_,_=simulate(m,x,hub,h['mean'],h['std'],h['theta'],'local')
        # Metrics omit ambiguity for this intentionally two-stratum dataset.
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            metrics=evaluate(rows,npy(l),npy(f),npy(b),npy(k),npy(fl))
        metrics.pop('abstain_ambiguous',None);out.append(dict(seed=seed,metrics=metrics,rows=rows))
    (base/'shift.json').write_text(json.dumps(out,indent=2));print([{k:v for k,v in r['metrics'].items()} for r in out])
if __name__=='__main__':main()
