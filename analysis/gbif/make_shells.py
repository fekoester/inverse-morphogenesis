"""all3.jsonl + thumbnails -> luminance arrays (gray/*.npy) and shell lists in the ctrl_infer.py format
[occ, j, md5, angle, flipped, box, u8sum, species, inst], split into N shards. System python (PIL).
argv: META_JSONL IMG_DIR GRAY_DIR OUT_PREFIX N_SHARDS"""
import json, os, sys
import numpy as np
from PIL import Image
meta, img, gray, outp, ns = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
os.makedirs(gray, exist_ok=True)
man = {}
for l in open("manifest.jsonl"):
    try: m = json.loads(l)
    except Exception: continue
    man[(m["occ"], m["j"])] = m["cache"].rsplit("/", 1)[1]
rows = []
for l in open(meta):
    m = json.loads(l)
    dst = f"{gray}/{m['occ']}_{m['j']}.npy"
    if not os.path.exists(dst):
        rgb = np.asarray(Image.open(f"{img}/{m['occ']}_{m['j']}.jpg").convert("RGB")).astype(np.float32) / 255
        np.save(dst, rgb @ np.array([0.299, 0.587, 0.114], np.float32))
    sp = (m["species"] or "NA").replace("Conus ", "")
    rows.append([m["occ"], m["j"], man[(m["occ"], m["j"])], m["angle"], int(m["flipped"]), m["box"], m["u8sum"], sp, m["inst"]])
json.dump(rows, open(outp + ".json", "w"))
for k in range(ns): json.dump(rows[k::ns], open(f"{outp}_s{k}.json", "w"))
print("ok", len(rows), "species", len(set(r[7] for r in rows)))
