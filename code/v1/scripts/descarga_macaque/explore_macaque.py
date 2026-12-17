import requests, json, sys
requests.packages.urllib3.disable_warnings()
BASE = "https://macaque.digital-brain.cn"
s = requests.Session()
s.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"})

paths = ["/", "/sitemap.xml", "/robots.txt", "/api", "/api/", "/api/data", "/data", "/index.html",
         "/api/v1/data", "/download", "/downloads", "/help", "/about", "/api/datasets"]
for p in paths:
    try:
        r = s.get(BASE + p, timeout=20, verify=False, allow_redirects=True)
        body = r.text[:300].replace("\n", " ")
        print(f"{r.status_code} {p} len={len(r.content)} ct={r.headers.get('Content-Type','?')} :: {body}")
    except Exception as e:
        print(f"ERR {p}: {type(e).__name__}: {e}")
