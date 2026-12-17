"""Reconstruct observed injection-by-region counts; no imputed anatomical zones."""
import argparse, collections, hashlib, io, json, re, zipfile
from pathlib import Path
import pandas as pd

KEYS = ['sample_id_from_filename','slice_id_from_filename','injection_id','region_name','cell_area']

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cells',required=True,type=Path)
    p.add_argument('--injections',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    cols=KEYS+['cell_record_count']
    counts=collections.Counter(); dedup=collections.Counter(); files=0; nonempty=0
    coords=collections.Counter(); samples=set()
    with zipfile.ZipFile(a.cells) as z:
        declared=json.loads(z.read('audit_joint.json'))
        prior=pd.read_csv(io.BytesIO(z.read('joint_counts.csv')))
        for member in z.namelist():
            leaf=Path(member).name
            if not leaf.startswith('slice_cells_') or not leaf.endswith('.json'):continue
            m=re.match(r'slice_cells_(.+?)_(\d+)_',leaf)
            if not m:raise ValueError(f'Unexpected name {leaf}')
            sample,section=m.group(1),int(m.group(2))
            rows=json.loads(z.read(member));assert isinstance(rows,list)
            samples.add(sample);files+=1;nonempty+=bool(rows)
            seen=set()
            for r in rows:
                key=(sample,section,str(r['injection_id']),str(r['region_name']),int(r['cell_area']))
                counts[key]+=1
                signature=json.dumps(r,sort_keys=True,separators=(',',':'))
                if signature not in seen:dedup[key]+=1;seen.add(signature)
                coords.update(k for k in ('x','y','rx','ry') if r.get(k) is not None)
        assert counts==collections.Counter({tuple(row[:5]):int(row[5]) for row in prior[cols].itertuples(index=False,name=None)})
    n=sum(counts.values())
    assert n==declared['cell_records']
    df=pd.DataFrame([(*k,v,dedup[k]) for k,v in sorted(counts.items())],columns=cols+['count_exact_dedup'])
    # File named CSV in the source release is an XLSX workbook.
    meta=pd.read_excel(a.injections,engine='openpyxl',dtype=str) if zipfile.is_zipfile(a.injections) else pd.read_csv(a.injections,dtype=str)
    assert meta.injection_id.is_unique
    use=['injection_id','sample_id','injection_area','tracer','hemisphere']
    data=df.merge(meta[use],on='injection_id',how='left',validate='many_to_one',indicator=True)
    data['metadata_matched']=data.pop('_merge').eq('both')
    valid=data[data.metadata_matched].copy()
    unmatched=data[~data.metadata_matched].copy()
    mismatch=valid.sample_id.notna() & (valid.sample_id!=valid.sample_id_from_filename)
    assert not mismatch.any()
    data.to_csv(a.out/'counts_by_sample_slice_injection_region.csv',index=False)
    unmatched.to_csv(a.out/'unmatched_injections.csv',index=False)
    # Keep exact original labels including capitalization and spelling variants.
    labels=sorted(data.region_name.unique())
    def matrix(frame,index,filename,value='cell_record_count'):
        mat=frame.pivot_table(index=index,columns='region_name',values=value,aggfunc='sum',fill_value=0)
        mat=mat.reindex(columns=labels,fill_value=0).astype(int)
        mat.to_csv(a.out/(filename+'_counts.csv'))
        mat.div(mat.sum(axis=1).replace(0,float('nan')),axis=0).to_csv(a.out/(filename+'_fractions.csv'))
        return mat
    m=matrix(data,'injection_id','injection_by_region')
    ar=matrix(valid,'injection_area','target_area_by_region_matched')
    md=matrix(data,'injection_id','injection_by_region_exact_dedup','count_exact_dedup')
    assert int(m.to_numpy().sum())==n
    assert int(ar.to_numpy().sum())==int(valid.cell_record_count.sum())
    assert int(md.to_numpy().sum())==sum(dedup.values())
    coverage=meta[use].copy()
    totals=data.groupby('injection_id').cell_record_count.sum()
    coverage['observed_records']=coverage.injection_id.map(totals)
    coverage['present_in_export']=coverage.injection_id.isin(totals.index)
    coverage.to_csv(a.out/'injection_metadata_coverage.csv',index=False)
    summary={
        'source_doi':'10.12412/BSDC.1714460320.30001',
        'original_archive_sha256':declared['sha256_of_original'],
        'cell_extract_sha256':sha256(a.cells),'injection_metadata_sha256':sha256(a.injections),
        'root_slice_files':files,'nonempty_slice_files':nonempty,'sample_ids_with_slice_files':len(samples),
        'sample_ids_with_cell_records':int(data.sample_id_from_filename.nunique()),
        'raw_cell_records':n,'exact_duplicate_records_within_slice':n-sum(dedup.values()),
        'coordinates_nonmissing':dict(coords),'raw_joint_table_verified':True,
        'injection_ids_export':int(data.injection_id.nunique()),
        'injection_ids_metadata':len(meta),'matched_injection_ids':int(valid.injection_id.nunique()),
        'matched_cell_records':int(valid.cell_record_count.sum()),
        'unmatched_cell_records':int(unmatched.cell_record_count.sum()),
        'unmatched_ids':unmatched.groupby('injection_id').cell_record_count.sum().astype(int).to_dict(),
        'matched_target_area_labels':int(valid.injection_area.nunique()),
        'region_labels':labels,
        'signed_cell_area_counts':data.groupby('cell_area').cell_record_count.sum().astype(int).to_dict(),
        'region_counts':data.groupby('region_name').cell_record_count.sum().astype(int).to_dict(),
        'official_zone_assignment_available':False,
        'interpretation':'Observed retrograde-labelled cell records, not absolute connection weights or unique neurons. Zero indicates no records in this export only. No data imputation, region merging, or four-zone identification.'
    }
    (a.out/'audit.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(summary,indent=2,ensure_ascii=False))

if __name__=='__main__':main()
