import requests, sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
requests.packages.urllib3.disable_warnings()
s = requests.Session()
s.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36"})
urls = [
    "https://macaque.digital-brain.cn/spatial-omics/claustrum",
    "https://macaque.digital-brain.cn/spatial-omics/claustrum/singleCellData",
    "https://macaque.digital-brain.cn/connectivity-atlas/claustrum",
    "https://macaque.digital-brain.cn/spatial-omics/singleCellData",
    "https://www.braindatacenter.cn/",
]
for u in urls:
    try:
        r = s.get(u, timeout=30, verify=False, allow_redirects=True)
        print(r.status_code, r.url, "len=", len(r.content), r.headers.get("Content-Type"))
        # show html head / links
        head = r.text[:1500]
        print(head.replace("\n", " ")[:1200])
        print("----")
    except Exception as e:
        print("ERR", u, type(e).__name__, str(e)[:200])
