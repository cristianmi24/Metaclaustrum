"""Compare a local reproduction with the archived V3 results."""
from pathlib import Path
import json, hashlib
import pandas as pd
root=Path(__file__).resolve().parents[1]
orig=root/'computational/results'; fresh=root/'checks/recomputed'
p=pd.read_csv(orig/'metrics.csv');q=pd.read_csv(fresh/'metrics.csv')
pd.testing.assert_frame_equal(p,q,check_exact=True)
preds=sorted(orig.glob('*predictions.json'))
assert len(preds)==10 and all(f.read_bytes()==(fresh/f.name).read_bytes() for f in preds)
comp=pd.read_csv(fresh/'checkpoint_verification.csv')
assert len(comp)==10 and (comp.original_prediction_agreement==1).all()
a=root/'biological/macaque/results'; b=root/'checks/macaque_recomputed'
tables=sorted(a.glob('*.csv')); assert len(tables)==9
assert all(f.read_bytes()==(b/f.name).read_bytes() for f in tables)
report={'status':'PASS','metrics_rows_exact':len(p),'prediction_json_files_byte_identical':len(preds),'checkpoint_prediction_agreement':comp.original_prediction_agreement.tolist(),'anatomical_csv_files_byte_identical':[f.name for f in tables],'scope':'Frozen V3 re-evaluation and macaque reaggregation from cellular subset; original GPU retraining not rerun; full original all-cells archive not present.'}
(root/'checks/verification.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
