import json, sys, os, time, collections, concurrent.futures as cf
import requests, threading
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
requests.packages.urllib3.disable_warnings()
BASE = "https://macaque.digital-brain.cn/Connectivity-Atlas/cla/srv/api/v0/cell/"
s = threading.local()

def sess():
    if not hasattr(s, 'x'):
        s.x = requests.Session()
        s.x.headers.update({"User-Agent": "Mozilla/5.0 (data-acquisition; research)"})
        s.x.verify = False
    return s.x

todo = json.load(open('scratch/cla_slices_todo.json'))
# flatten: (sample, cellfile)
jobs = [(sid, f) for sid, files in todo.items() for f in files]
print("total slice-cell files to fetch:", len(jobs))
outdir = "scratch/cla_cells"
os.makedirs(outdir, exist_ok=True)
results = collections.defaultdict(lambda: collections.Counter())
lock = threading.Lock()
errors = []

def fetch(job):
    sid, f = job
    path = os.path.join(outdir, f.replace("/", "__"))
    if os.path.exists(path):
        data = json.load(open(path, encoding='utf-8'))
    else:
        for attempt in range(3):
            try:
                r = sess().get(BASE + f, timeout=60)
                if r.status_code != 200:
                    time.sleep(1); continue
                data = r.json()
                with open(path, 'wb') as fh:
                    fh.write(r.content)
                break
            except Exception as e:
                time.sleep(2 * (attempt + 1))
        else:
            with lock: errors.append(f)
            return None
    return (sid, f, data)

start = time.time()
done = 0
with cf.ThreadPoolExecutor(max_workers=6) as ex:
    futs = [ex.submit(fetch, j) for j in jobs]
    for fut in cf.as_completed(futs):
        res = fut.result()
        done += 1
        if done % 100 == 0:
            print(f"{done}/{len(jobs)} elapsed={time.time()-start:.0f}s errors={len(errors)}", flush=True)
        if not res:
            continue
        sid, f, data = res
        iid_cla = f"{sid}-Claustrum-FB" if f"{sid}-Claustrum-FB" else None
        for cell in data:
            iid = cell.get('injection_id')
            if 'Claustrum' in (iid or ''):
                reg = cell.get('region_name') or 'unknown'
                with lock:
                    results[iid][reg] += 1

print("errors:", errors[:20], len(errors))
out = {iid: dict(c.most_common()) for iid, c in results.items()}
json.dump(out, open('scratch/cla_region_counts.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
for iid, c in out.items():
    print("=====", iid, "total cells with region:", sum(c.values()))
    for reg, n in list(c.items())[:40]:
        print(f"   {reg}: {n}")
