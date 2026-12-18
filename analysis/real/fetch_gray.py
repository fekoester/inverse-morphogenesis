"""Download GBIF thumbnails and store luminance arrays (float32) for real_infer.py.
Run with the system python (has PIL): python3 out/real/fetch_gray.py SHELLS_JSON"""
import json, os, sys, time, urllib.request
import numpy as np
from PIL import Image
UA = {"User-Agent": "inverse-morphogenesis-research/0.1 (academic shell-pattern study)"}
os.makedirs("out/real/img", exist_ok=True); os.makedirs("out/real/gray", exist_ok=True)
rows = json.load(open(sys.argv[1]))
n = 0
for r in rows:
    occ, j, hsh = r[0], r[1], r[2]
    dst = f"out/real/img/{occ}_{j}.jpg"
    if not os.path.exists(dst):
        url = f"https://api.gbif.org/v1/image/cache/500x/occurrence/{occ}/media/{hsh}"
        for t in range(4):
            try:
                data = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
                open(dst, "wb").write(data); break
            except Exception:
                time.sleep(5 * (t + 1))
        time.sleep(0.3)
    rgb = np.asarray(Image.open(dst).convert("RGB")).astype(np.float32) / 255
    np.save(f"out/real/gray/{occ}_{j}.npy", rgb @ np.array([0.299, 0.587, 0.114], np.float32))
    n += 1
print("ok", n)
