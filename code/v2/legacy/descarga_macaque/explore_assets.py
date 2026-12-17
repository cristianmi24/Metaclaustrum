import requests, re
requests.packages.urllib3.disable_warnings()
BASE = "https://macaque.digital-brain.cn"
s = requests.Session()
s.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36"})
html = s.get(BASE + "/", timeout=30, verify=False).text
print("HTML:", html)
assets = re.findall(r'(?:src|href)=["\']([^"\']+\.(?:js|css))["\']', html)
print("ASSETS:", assets)
for a in assets:
    url = a if a.startswith("http") else BASE + a
    r = s.get(url, timeout=60, verify=False)
    fn = "scratch/js_" + a.split("/")[-1].replace("?", "_")
    with open(fn, "wb") as f:
        f.write(r.content)
    print("saved", fn, len(r.content))
