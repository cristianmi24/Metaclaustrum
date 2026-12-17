"""CPU latency of actual single-item software invocation; no energy claim."""
import argparse,json,time,platform
from pathlib import Path
import numpy as np
import torch
from dataset import DIM
from model import Cortex,Hub,Transformer
from run_experiments import simulate
def main():
    p=argparse.ArgumentParser();p.add_argument('--run',default='results/v2');p.add_argument('--n',type=int,default=80);a=p.parse_args()
    torch.set_num_threads(2);root=Path(a.run);cfg=json.loads((root/'summary.json').read_text())['config'];out=[]
    for seed in cfg['seeds']:
        d=root/f'seed{seed}';rows=json.loads((d/'data.json').read_text())['test'][:a.n]
        ck=torch.load(d/'models.pt',map_location='cpu',weights_only=True);h=torch.load(d/'hub_4.pt',map_location='cpu',weights_only=True)
        m=Cortex(DIM,layers=cfg['layers']);m.load_state_dict(ck['cortex']);m.eval()
        tr=Transformer(DIM);tr.load_state_dict(ck['transformer']);tr.eval()
        hub=Hub(4);hub.load_state_dict(h['model']);hub.eval()
        t=json.loads((d/'results.json').read_text())['metrics']['local_4']['threshold']
        fns={'cortex':lambda x:m(x),'transformer':lambda x:tr(x),'local_4':lambda x:simulate(m,x,hub,h['mean'],h['std'],h['theta'],'local',critical=t)}
        samples={k:[] for k in fns}
        with torch.inference_mode():
            x=torch.tensor([r['x'] for r in rows])
            for fn in fns.values():
                for _ in range(10):fn(x[:1])
            for i in range(len(x)):
                # rotate order to reduce systematic ordering effects
                names=list(fns);names=names[i%3:]+names[:i%3]
                for k in names:
                    start=time.perf_counter_ns(); fns[k](x[i:i+1]);samples[k].append((time.perf_counter_ns()-start)/1e6)
        out.append(dict(seed=seed,ms={k:dict(median=float(np.median(v)),p90=float(np.quantile(v,.9)),raw=v) for k,v in samples.items()}))
    obj=dict(torch=torch.__version__,platform=platform.platform(),cpu=Path('/proc/cpuinfo').read_text().split('model name')[1].split('\n')[0].strip(': \t') if Path('/proc/cpuinfo').exists() else platform.processor(),threads=2,n_per_seed=a.n,notes='Warm-up 10 calls per model, same inputs, rotated model order, no serialization or loading, fixed loop even after logical halt; latency is environment-specific.',records=out)
    (root/'latency.json').write_text(json.dumps(obj,indent=2))
    print({k:round(float(np.mean([r['ms'][k]['median'] for r in out])),3) for k in out[0]['ms']})
if __name__=='__main__':main()
