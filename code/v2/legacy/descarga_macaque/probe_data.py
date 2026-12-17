import requests, sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
requests.packages.urllib3.disable_warnings()
s = requests.Session()
s.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36",
                  "Accept": "application/json, text/plain, */*",
                  "Referer": "https://macaque.digital-brain.cn/spatial-omics/claustrum/"})
urls = [
    "https://macaque.digital-brain.cn/spatial-omics/cla/cell",
    "https://macaque.digital-brain.cn/spatial-omics/cla/gene",
    "https://macaque.digital-brain.cn/spatial-omics/cla/cell/",
    "https://macaque.digital-brain.cn/spatial-omics/cla/cell/celltype",
    "https://www.braindatacenter.cn/resource/1629164258869/dataset/1710842551940927490/1706651291499872258/504e6e9e4b464af9a6ee5a5566ecaff5/stereoseq/celltypeTransfer/",
    "https://www.braindatacenter.cn/resource/1629164258869/dataset/1710842551940927490/1706651291499872258/504e6e9e4b464af9a6ee5a5566ecaff5/stereoseq/celltypeTransfer/test/stereoseq.celltypeTransfer.2mice.all.tsv.gz",
    "https://www.braindatacenter.cn/datacenter/api/",
]
for u in urls:
    try:
        r = s.get(u, timeout=30, verify=False)
        print(r.status_code, r.url, "len=", len(r.content), r.headers.get("Content-Type"), "::", r.text[:200].replace("\n", " "))
    except Exception as e:
        print("ERR", u, type(e).__name__, str(e)[:150])
# CSTR DOI resolution
for doi in ["33145.11.BSDC.1699432473.1712760331765706754", "33145.11.BSDC.1712543826.1775452935091625986"]:
    try:
        r = s.get(f"https://cstr.cn/{doi}", timeout=30, verify=False, allow_redirects=True)
        print("CSTR", doi, r.status_code, r.url, len(r.content))
        # look for title / dataset links
        import re
        m = re.findall(r'<title>([^<]*)</title>', r.text)
        print("  title:", m)
    except Exception as e:
        print("CSTR ERR", doi, str(e)[:150])
