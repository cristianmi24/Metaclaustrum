"""Official release, OWA depth-5 only; canonical theory disjointness, fixed split."""
import argparse,hashlib,json,re,zipfile,urllib.request
from pathlib import Path
import pandas as pd,numpy as np
URL='https://aristo-data-public.s3.amazonaws.com/proofwriter/proofwriter-dataset-V2020.12.3.zip'
def canonical(d):
    # Sort textual facts and rules; ignore order, case, whitespace.
    text=[str(v['text']) for k in ('triples','rules') for v in d[k].values()]
    if not text:raise ValueError('empty theory')
    return hashlib.sha256('\n'.join(sorted(set(' '.join(t.lower().split()) for t in text))).encode()).hexdigest()
def load(path,cap_train=1600):
    parts={};seen=set();audit={}
    with zipfile.ZipFile(path) as z:
        for split in ['train','dev','test']:
            p=next(n for n in z.namelist() if n.endswith('/OWA/depth-5/meta-'+split+'.jsonl'))
            records=[json.loads(v) for v in z.open(p)]
            # Fixed hash order, never use labels or performance.
            records.sort(key=lambda r:hashlib.sha256((split+r['id']).encode()).hexdigest())
            rows=[];groups=set();removed=0
            for d in records:
                k=canonical(d)
                if k in seen: removed+=1;continue
                if split=='train' and len(groups)>=cap_train:break
                groups.add(k)
                for qid,v in d['questions'].items():
                    label=v['answer']; y=1 if label is True else 0 if label is False else -1 if label=='Unknown' else None
                    if y is None:raise ValueError(label)
                    rows.append(dict(id=d['id']+':'+qid,group=k,context=d['theory'],query=v['question'],truth=y,depth=v.get('QDep',-1),kind='ambiguous' if y<0 else 'answerable'))
            seen.update(groups);df=pd.DataFrame(rows)
            audit[split]={'theories':len(groups),'questions':len(df),'labels':{str(k):int(v) for k,v in df.truth.value_counts().items()},'overlapping_theories_excluded':removed}
            if split=='dev':
                # Hash-based three-way split: independent selection, reference, calibration.
                for j,name in enumerate(['val','reference','calibration']):
                    parts[name]=df[df.group.map(lambda x:int(x[:8],16)%3==j)].reset_index(drop=True)
            else:parts[split]=df
    assert not any(set(a.group)&set(b.group) for i,a in enumerate(parts.values()) for b in list(parts.values())[i+1:])
    for k,d in parts.items():audit[k+'_used']={'rows':len(d),'groups':int(d.group.nunique()),'labels':{str(k):int(v) for k,v in d.truth.value_counts().items()}}
    return parts,audit
def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--cap-train',type=int,default=1600);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    if not a.archive.exists():urllib.request.urlretrieve(URL,a.archive)
    parts,audit=load(a.archive,a.cap_train)
    for k,d in parts.items():d.to_csv(a.out/(k+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
    audit['source']=URL;audit['archive_sha256']=hashlib.file_digest(a.archive.open('rb'),'sha256').hexdigest();(a.out/'audit.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
