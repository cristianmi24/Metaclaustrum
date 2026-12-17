import requests, sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
requests.packages.urllib3.disable_warnings()
s = requests.Session()
s.headers.update({"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
base = "https://macaque.digital-brain.cn/Connectivity-Atlas/cla/srv/api/v0/"
paths = ["", "samples", "sample", "slices", "slice", "regions", "region", "cells", "cell",
         "data", "info", "meta", "index", "list", "config", "datasets", "injections", "connectivity"]
for p in paths:
    try:
        r = s.get(base + p, timeout=20, verify=False)
        ct = r.headers.get("Content-Type", "?")
        print(r.status_code, base + p, ct, len(r.content), "::", r.text[:300].replace("\n", " "))
    except Exception as e:
        print("ERR", p, str(e)[:120])
