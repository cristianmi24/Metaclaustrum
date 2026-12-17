"""Matched-label experiments; resumable by completed task/seed/mode."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,copy,json,time,hashlib,platform
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
from model import Meta,MODES
from evaluate import metrics
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--task',choices=['synthetic','external'],required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--features',type=Path);p.add_argument('--matrix',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2,3,4]);p.add_argument('--modes',nargs='+',choices=MODES,default=MODES);p.add_argument('--epochs',type=int,default=25);p.add_argument('--batch',type=int,default=256);p.add_argument('--width',type=int,default=96);a=p.parse_args()
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True);dev='cuda' if torch.cuda.is_available() else 'cpu';a.out.mkdir(parents=True,exist_ok=True)
    splits=['train','val','calibration','test']+(['ood','counterfactual'] if a.task=='synthetic' else [])
    M=pd.read_csv(a.matrix,index_col=0).values;assert M.shape==(4,4) and np.all(M>0) and np.allclose(M.sum(1),1)
    D={};T={};hashes={'matrix':sha(a.matrix)}
    for k in splits:
        csv=a.data/(k+'.csv.gz');df=pd.read_csv(csv);D[k]=df
        y=df.truth.to_numpy();hashes[k+'_metadata']=sha(csv)
        if a.task=='synthetic':
            fn=a.data/(k+'.npz');z=np.load(fn);assert np.array_equal(y,z['y']);x=[z['nodes'],z['edges']];dim=3
        else:
            fn=a.features/(k+'.npz');z=np.load(fn);assert np.array_equal(z['ids'],df.id.to_numpy().astype(str));x=[z['features']];assert x[0].shape[1]==4;dim=x[0].shape[-1];y=np.where(y<0,2,y)
        hashes[k+'_features']=sha(fn)
        T[k]=TensorDataset(*(torch.from_numpy(v.astype(np.float32)) for v in x),torch.from_numpy(y.astype(np.int64)))
    groups={k:set(D[k].group) for k in splits if k!='counterfactual'}
    for i,k in enumerate(groups):
        for j in list(groups)[i+1:]:assert not groups[k]&groups[j],(k,j)
    # Same seeds, initialization, inputs, stopping rules and label budget across routing arms.
    sig=dict(task=a.task,epochs=a.epochs,batch=a.batch,width=a.width,hashes=hashes,code={f:sha(Path(__file__).parent/f) for f in ['train.py','model.py','evaluate.py']})
    config=a.out/'config.json'
    if config.exists():assert json.loads(config.read_text())['design']==sig,'Existing directory has a different experiment design; choose new --out'
    else:config.write_text(json.dumps({'design':sig,'device':dev,'torch':torch.__version__,'python':platform.python_version(),'gpu':torch.cuda.get_device_name() if dev=='cuda' else None},indent=2))
    def loader(k,seed=None):
        return DataLoader(T[k],batch_size=a.batch,shuffle=seed is not None,generator=torch.Generator().manual_seed(seed or 0))
    @torch.no_grad()
    def predict(net,k):
        net.eval();ps=[];ys=[];loss=0.;r=np.zeros((4,4))
        for *x,y in loader(k):
            y=y.to(dev);l,w=net(*(v.to(dev) for v in x));loss+=nn.functional.cross_entropy(l,y,reduction='sum').item();ps.append(l.softmax(-1).cpu().numpy());ys.append(y.cpu().numpy());r+=w.sum(0).cpu().numpy()
        return np.concatenate(ps),np.concatenate(ys),loss/len(T[k]),r/len(T[k])
    for seed in a.seeds:
        for mode in a.modes:
            folder=a.out/f'seed{seed}'/mode;folder.mkdir(exist_ok=True,parents=True)
            if (folder/'DONE.json').exists():
                needed=['metrics.csv','history.json','model.pt']+[k+'_predictions.csv.gz' for k in splits if k not in ['train','val','calibration']]
                if all((folder/f).is_file() for f in needed):print('Skipping completed',seed,mode,flush=True);continue
            torch.manual_seed(seed);np.random.seed(seed);net=Meta(a.task,dim,a.width,M,mode).to(dev);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
            best=float('inf');state=None;wait=0;hist=[];start=time.time()
            for ep in range(a.epochs):
                net.train()
                for *x,y in loader('train',seed*1000+ep):
                    y=y.to(dev);opt.zero_grad(set_to_none=True);l,_=net(*(v.to(dev) for v in x));loss=nn.functional.cross_entropy(l,y);assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
                _,_,vl,_=predict(net,'val');hist.append(vl)
                if vl<best:best=vl;state=copy.deepcopy(net.state_dict());wait=0
                else:wait+=1
                if wait>=5:break
            assert state is not None;net.load_state_dict(state);torch.save({k:v.cpu() for k,v in state.items()},folder/'model.pt')
            rows=[];routing={}
            interventions=[mode]+(['off','uniform_adaptive','atlas_perm1_adaptive'] if mode=='atlas_adaptive' else [])
            for intervention in interventions:
                net.mode=intervention;tag=mode if mode==intervention else mode+'__inference_'+intervention
                pc,yc,_,_=predict(net,'calibration');th=np.quantile(pc[yc<2,2:].sum(1),.95,method='higher')
                cframe=D['calibration'][['id','group','depth']].copy();cframe['truth']=yc
                for j in range(pc.shape[1]):cframe[f'p{j}']=pc[:,j]
                cframe.to_csv(folder/('calibration'+('_predictions' if mode==intervention else '_inference_'+intervention)+'.csv.gz'),index=False)
                for k in splits[3:]:
                    pp,yy,_,r=predict(net,k);row=dict(seed=seed,mode=tag,split=k,**metrics(yy,pp,th));rows.append(row);routing[tag+'_'+k]=r.tolist()
                    frame=D[k][['id','group','depth']].copy();frame['truth']=yy
                    for j in range(pp.shape[1]):frame[f'p{j}']=pp[:,j]
                    frame.to_csv(folder/(k+('_predictions' if mode==intervention else '_inference_'+intervention)+' .csv.gz').replace(' ',''),index=False)
                    if a.task=='external':
                        for depth in sorted(frame.depth.unique()):
                            m=frame.depth.to_numpy()==depth
                            rows.append(dict(seed=seed,mode=tag,split=k+'_depth_'+str(depth),**metrics(yy[m],pp[m],th)))
            pd.DataFrame(rows).to_csv(folder/'metrics.csv',index=False)
            (folder/'history.json').write_text(json.dumps({'validation_ce':hist,'seconds':time.time()-start,'parameters':sum(p.numel() for p in net.parameters()),'routing':routing},indent=2))
            (folder/'DONE.json').write_text(json.dumps({'seed':seed,'mode':mode,'best_validation_ce':best}))
            print(seed,mode,'val',round(best,4),'seconds',round(time.time()-start),flush=True)
    frames=[pd.read_csv(f.parent/'metrics.csv') for f in sorted(a.out.glob('seed*/*/DONE.json'))]
    pd.concat(frames,ignore_index=True).to_csv(a.out/'metrics.csv',index=False)
if __name__=='__main__':main()
