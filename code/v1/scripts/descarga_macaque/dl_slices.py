import requests, sys, json, os, time, collections, concurrent.futures as cf, threading
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
requests.packages.urllib3.disable_warnings()
samples = json.load(open('replication/biological/macaque/spatial_omics/samples.json', encoding='utf-8'))
BASE = "https://macaque.digital-brain.cn/spatial-omics/cla/cell/"
outdir = "replication/biological/macaque/spatial_omics/slices"
os.makedirs(outdir, exist_ok=True)
tl = threading.local()
def sess():
    if not hasattr(tl,'s'):
        tl.s = requests.Session(); tl.s.headers.update({"User-Agent":"Mozilla/5.0 (research)"})
    return tl.s
jobs = []
for x in samples:
    for sl in x['slices']:
        jobs.append(sl['id'])
print("slices:", len(jobs))
def fetch(sid):
    path = os.path.join(outdir, f"{sid}.json")
    if os.path.exists(path):
        return sid, "cached"
    for a in range(3):
        try:
            r = sess().get(BASE + f"{sid}.json", timeout=90)
            if r.status_code == 200 and len(r.content) > 10:
                open(path,'wb').write(r.content)
                return sid, "ok"
        except Exception:
            pass
        time.sleep(2)
    return sid, "FAIL"
fails = []
with cf.ThreadPoolExecutor(max_workers=4) as ex:
    for sid, st in ex.map(fetch, jobs):
        if st == "FAIL":
            fails.append(sid)
print("fails:", fails)
# aggregate per-slice type counts
agg = {}
for sid in jobs:
    p = os.path.join(outdir, f"{sid}.json")
    if not os.path.exists(p): continue
    cells = json.load(open(p, encoding='utf-8'))
    c = collections.Counter(cl['type'] for cl in cells)
    xs = [cl['x'] for cl in cells]; ys = [cl['y'] for cl in cells]
    agg[sid] = {"n_cells": len(cells), "types": dict(c),
                "bbox": [min(xs), min(ys), max(xs), max(ys)] if cells else None}
tot = collections.Counter()
for sid, a in agg.items():
    for t, n in a['types'].items(): tot[t] += n
print("total spatial cells:", sum(tot.values()))
json.dump(agg, open(outdir + "/per_slice_type_counts.json", 'w', encoding='utf-8'), indent=1)
json.dump(dict(tot.most_common()), open(outdir + "/total_type_counts.json", 'w', encoding='utf-8'), indent=1)
for t, n in tot.most_common():
    print(t, n)
