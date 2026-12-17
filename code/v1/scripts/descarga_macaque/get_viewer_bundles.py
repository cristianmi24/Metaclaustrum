import requests, re, sys, os
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
requests.packages.urllib3.disable_warnings()
s = requests.Session()
s.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36"})

bundles = {
    "conn_app": "https://macaque.digital-brain.cn/Connectivity-Atlas/claustrum/js/app.js",
    "conn_home": "https://macaque.digital-brain.cn/Connectivity-Atlas/claustrum/js/home.js",
    "conn_vendors": "https://macaque.digital-brain.cn/Connectivity-Atlas/claustrum/js/chunk-vendors.js",
    "so_app": "https://macaque.digital-brain.cn/spatial-omics/claustrum/js/app.js",
    "so_home": "https://macaque.digital-brain.cn/spatial-omics/claustrum/js/home.js",
}
os.makedirs("scratch/cv", exist_ok=True)
# first fetch spatial-omics claustrum html to list its assets
r = s.get("https://macaque.digital-brain.cn/spatial-omics/claustrum", timeout=30, verify=False)
for a in re.findall(r'(?:src|href)=["\']([^"\']+\.(?:js|css))["\']', r.text):
    print("spatial-omics asset:", a)

for name, url in bundles.items():
    try:
        rr = s.get(url, timeout=60, verify=False)
        print(name, rr.status_code, len(rr.content))
        if rr.status_code == 200:
            open(f"scratch/cv/{name}.js", "wb").write(rr.content)
    except Exception as e:
        print(name, "ERR", str(e)[:150])
