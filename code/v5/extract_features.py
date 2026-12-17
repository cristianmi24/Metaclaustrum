"""Frozen pretrained text encoder; input text only, without proof/depth/label annotations."""
import argparse,json,time,os,hashlib
from pathlib import Path
import numpy as np,pandas as pd,torch
from transformers import AutoTokenizer,AutoModel
MODEL='microsoft/deberta-v3-small'
REV='a36c739020e01763fe789b4b85e2df55d6180012'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--batch',type=int,default=32);p.add_argument('--max-length',type=int,default=384);p.add_argument('--probe',action='store_true');a=p.parse_args()
    assert torch.cuda.is_available(),'Enable GPU in Colab';a.out.mkdir(exist_ok=True,parents=True)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REV,use_fast=False)
    model=AutoModel.from_pretrained(MODEL,revision=REV).eval().cuda()
    def enc(df):
        z=tok(df['query'].tolist(),df.context.tolist(),truncation='only_second',max_length=a.max_length,padding=True,return_tensors='pt')
        z={k:v.cuda() for k,v in z.items()}
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
            h=model(**z).last_hidden_state.float();mask=z['attention_mask'].bool().unsqueeze(-1)
            mean=(h*mask).sum(1)/mask.sum(1).clamp_min(1)
            upper=h.masked_fill(~mask,-torch.inf).amax(1)
            lower=h.masked_fill(~mask,torch.inf).amin(1)
            feat=torch.stack([h[:,0],mean,upper,lower],1)
        assert torch.isfinite(feat).all()
        return feat.cpu().numpy().astype(np.float16)
    if a.probe:
        x=enc(pd.read_csv(a.data/'train.csv.gz',nrows=4));print('Preflight OK',x.shape,flush=True);return
    for k in ['train','val','calibration','test']:
        fn=a.out/(k+'.npz');meta=a.out/(k+'.json');src=a.data/(k+'.csv.gz');d=pd.read_csv(src)
        spec={'model':MODEL,'revision':REV,'max_length':a.max_length,'source_sha256':sha(src),'rows':len(d),'dtype':'float16'}
        if fn.exists() and meta.exists() and json.loads(meta.read_text())==spec:
            print('Cached',k,flush=True);continue
        start=time.time();out=[]
        for i in range(0,len(d),a.batch):
            out.append(enc(d.iloc[i:i+a.batch]))
            if i%(a.batch*100)==0:print(k,i,len(d),flush=True)
        tmp=fn.with_suffix('.tmp.npz');np.savez(tmp,features=np.concatenate(out),ids=d.id.astype(str).to_numpy(dtype=str));os.replace(tmp,fn);meta.write_text(json.dumps(spec,indent=2));print('Saved',k,round(time.time()-start),flush=True)
if __name__=='__main__':main()
