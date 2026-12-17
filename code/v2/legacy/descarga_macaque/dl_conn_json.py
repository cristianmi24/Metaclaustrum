import requests, sys, os, json
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
requests.packages.urllib3.disable_warnings()
s = requests.Session()
s.headers.update({"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
base = "https://macaque.digital-brain.cn/Connectivity-Atlas/cla/srv/api/v0/json/"
outdir = "replication/biological/macaque/connectivity"
os.makedirs(outdir, exist_ok=True)
for f in ["samples.json", "injections.json", "matrices.json", "template_region.json"]:
    r = s.get(base + f, timeout=60, verify=False)
    print(f, r.status_code, len(r.content), r.headers.get("Content-Type"))
    if r.status_code == 200:
        with open(os.path.join(outdir, f), "wb") as fh:
            fh.write(r.content)
        try:
            data = json.loads(r.content)
            if isinstance(data, list):
                print("  list of", len(data), "first:", json.dumps(data[0], ensure_ascii=False)[:400] if data else None)
            elif isinstance(data, dict):
                print("  dict keys:", list(data.keys())[:30])
                # peek into first key
                k = list(data.keys())[0]
                print("  sample:", json.dumps(data[k], ensure_ascii=False)[:400] if not isinstance(data[k], (int, float, str)) else data[k])
        except Exception as e:
            print("  parse err", e)
