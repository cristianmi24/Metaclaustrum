"""Offline reanalysis of the supplied mouse projection density matrix only."""
import argparse,json
from pathlib import Path
import numpy as np
def energy_share(x,center=False):
    if center: x=x-x.mean(0,keepdims=True)
    s=np.linalg.svd(x,compute_uv=False)
    return float((s[:3]**2).sum()/(s**2).sum())
def main():
    p=argparse.ArgumentParser();p.add_argument('--matrix',default='legacy/datasets/allen_humano/matriz_conectoma.json');p.add_argument('--out',default='results/biology_offline.json');p.add_argument('--bootstrap',type=int,default=100);a=p.parse_args()
    j=json.loads(Path(a.matrix).read_text()); x=np.asarray(j['matrix_projection_density'],float)
    rng=np.random.default_rng(42); reports={}
    for name,m in [('raw',x),('log1p',np.log1p(x))]:
        for center in (False,True):
            v=energy_share(m,center)
            boot=[energy_share(m[rng.integers(len(m),size=len(m))],center) for _ in range(a.bootstrap)]
            reports[name+('_centered' if center else '_uncentered')]=dict(share=v,bootstrap_percentile=np.quantile(boot,[.025,.975]).tolist())
    out=dict(species='Mus musculus; archived filename incorrectly labels it human',shape=list(x.shape),bootstrap=a.bootstrap,seed=42,results=reports,caution='Row resampling assumes exchangeable injection experiments; descriptive sensitivity, not animal-level population inference. Nested targets remain.')
    Path(a.out).write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':main()
