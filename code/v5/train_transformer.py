"""Competitive pretrained transformer comparator, identical official split.
Binary clean-only arm and optional supervised 3-class arm (different label budget).
"""
import argparse,json,time,copy,os
from pathlib import Path
import numpy as np,pandas as pd,torch
from torch.utils.data import DataLoader,TensorDataset
from transformers import AutoTokenizer,AutoModelForSequenceClassification
from baseline import metrics
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--model',default='microsoft/deberta-v3-small');p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2]);p.add_argument('--epochs',type=int,default=3);p.add_argument('--batch',type=int,default=16);p.add_argument('--max-length',type=int,default=384);p.add_argument('--three-class',action='store_true');a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);dev='cuda' if torch.cuda.is_available() else 'cpu';assert dev=='cuda','GPU recommended and required for this run'
    d={k:pd.read_csv(a.data/(k+'.csv.gz')) for k in ['train','val','calibration','test']}
    for k in ['train','val']:
        if not a.three_class:d[k]=d[k][d[k].truth>=0].reset_index(drop=True)
    d['calibration']=d['calibration'][d['calibration'].truth>=0].reset_index(drop=True)
    tok=AutoTokenizer.from_pretrained(a.model,revision="a36c739020e01763fe789b4b85e2df55d6180012",use_fast=False)
    def enc(frame):
        # On-the-fly tokenization per batch. Query first; truncate only context.
        return tok(frame['query'].tolist(),frame.context.tolist(),truncation='only_second',max_length=a.max_length,padding=True,return_tensors='pt')
    def labels(frame):return torch.tensor(np.where(frame.truth.to_numpy()<0,2,frame.truth.to_numpy()),device=dev,dtype=torch.long)
    def batches(frame,seed=None):
        idx=np.arange(len(frame)); 
        if seed is not None:np.random.default_rng(seed).shuffle(idx)
        for i in range(0,len(idx),a.batch):yield frame.iloc[idx[i:i+a.batch]]
    allrows=[];n=3 if a.three_class else 2
    for seed in a.seeds:
        torch.manual_seed(seed);np.random.seed(seed);start=time.time()
        model=AutoModelForSequenceClassification.from_pretrained(a.model,revision="a36c739020e01763fe789b4b85e2df55d6180012",num_labels=n).to(dev)
        opt=torch.optim.AdamW(model.parameters(),lr=2e-5);scaler=torch.amp.GradScaler('cuda')
        best=float('inf');path=a.out/f'best_seed{seed}.pt';history=[]
        def predict(frame):
            model.eval();o=[]
            with torch.no_grad():
                for b in batches(frame):
                    inp={k:v.to(dev) for k,v in enc(b).items()}
                    with torch.autocast('cuda',dtype=torch.float16):l=model(**inp).logits
                    o.append(l.float().softmax(-1).cpu().numpy())
            return np.concatenate(o)
        for ep in range(a.epochs):
            model.train()
            for b in batches(d['train'],seed*100+ep):
                inp={k:v.to(dev) for k,v in enc(b).items()};opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16):loss=model(**inp,labels=labels(b)).loss
                scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1);scaler.step(opt);scaler.update()
            v=predict(d['val']);truth=np.where(d['val'].truth.to_numpy()<0,2,d['val'].truth.to_numpy());loss=float(-np.log(np.maximum(v[np.arange(len(v)),truth],1e-8)).mean());history.append(loss)
            if loss<best:best=loss;torch.save(model.state_dict(),path)
        model.load_state_dict(torch.load(path,map_location=dev,weights_only=True))
        c=predict(d['calibration']);t=predict(d['test']);score=t[:,2] if a.three_class else 1-t.max(1);cs=c[:,2] if a.three_class else 1-c.max(1);pred=t[:,:2].argmax(1);y=d['test'].truth.to_numpy()
        pd.DataFrame({'id':d['calibration'].id,'group':d['calibration'].group,'truth':d['calibration'].truth,'score':cs}).to_csv(a.out/f'calibration_seed{seed}.csv.gz',index=False)
        row=dict(seed=seed,mode='deberta_supervised_three' if a.three_class else 'deberta_binary_clean',**metrics(y,pred,score,cs),native_three_class_accuracy=float((np.where(t.argmax(1)==2,-1,t.argmax(1))==y).mean()) if a.three_class else None,seconds=time.time()-start)
        allrows.append(row);pd.DataFrame(allrows).to_csv(a.out/'metrics.csv',index=False)
        pd.DataFrame({'id':d['test'].id,'group':d['test'].group,'truth':y,'depth':d['test'].depth,'score':score,'pred':pred}).to_csv(a.out/f'predictions_seed{seed}.csv.gz',index=False,compression='gzip')
        (a.out/f'run_seed{seed}.json').write_text(json.dumps({'model':a.model,'validation_loss':history,'max_length':a.max_length,'batch_size':a.batch,'seed':seed,'revision':'a36c739020e01763fe789b4b85e2df55d6180012','torch':torch.__version__,'gpu':torch.cuda.get_device_name()}))
        print(row,flush=True)
        (a.out/f'DONE_seed{seed}.json').write_text(json.dumps({'seed':seed,'mode':row['mode']}))
        del model,opt;torch.cuda.empty_cache()
if __name__=='__main__':main()
