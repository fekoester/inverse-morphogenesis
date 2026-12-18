"""Download FULL-resolution GBIF images for the shells in SHELLS_JSON, store luminance in out/real/grayfull/, and
write SHELLS_OUT with the crop box rescaled by full_width / thumbnail_width (same rotation angle, same flip).
Run with the system python (has PIL): python3 out/real/fetch_full.py SHELLS_JSON SHELLS_OUT"""
import json, os, sys, time, urllib.request
import numpy as np
from PIL import Image
UA = {"User-Agent": "inverse-morphogenesis-research/0.1 (academic shell-pattern study)"}
os.makedirs("out/real/imgfull", exist_ok=True); os.makedirs("out/real/grayfull", exist_ok=True)
rows = json.load(open(sys.argv[1])); out = []
for r in rows:
    occ, j, hsh = r[0], r[1], r[2]
    dst = f"out/real/imgfull/{occ}_{j}.jpg"
    if not os.path.exists(dst):
        url = f"https://api.gbif.org/v1/image/cache/occurrence/{occ}/media/{hsh}"
        for t in range(3):
            try:
                data = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60).read()
                open(dst, "wb").write(data); break
            except Exception:
                time.sleep(5 * (t + 1))
        time.sleep(0.2)
    if not os.path.exists(dst): continue
    rgb = np.asarray(Image.open(dst).convert("RGB")).astype(np.float32) / 255
    np.save(f"out/real/grayfull/{occ}_{j}.npy", rgb @ np.array([0.299, 0.587, 0.114], np.float32))
    s = rgb.shape[1] / np.load(f"out/real/gray/{occ}_{j}.npy").shape[1]
    out.append(r[:5] + [[int(round(v * s)) for v in r[5]]] + r[6:] + [round(float(s), 4)])
json.dump(out, open(sys.argv[2], "w"))
print("ok", len(out), "median scale", np.median([o[-1] for o in out]))
