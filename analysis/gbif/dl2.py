"""Robust GBIF 500px thumbnail downloader. argv: manifest out_dir"""
import json, os, sys, time, random, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
UA = {"User-Agent": "inverse-morphogenesis-research/0.1 (academic shell-pattern study)"}
man, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
seen, rows = set(), []
for l in open(man):
    try: r = json.loads(l)
    except Exception: continue
    if not r.get("inst") or (r["occ"], r["j"]) in seen: continue
    seen.add((r["occ"], r["j"])); rows.append(r)
GOOD = ["MNHN", "NMR", "UF", "AM", "AK", "LI", "NHMD", "MCZ", "UMMZ"]
todo = [r for r in rows if not os.path.exists(f"{out}/{r['occ']}_{r['j']}.jpg")]
random.Random(0).shuffle(todo)
todo.sort(key=lambda r: GOOD.index(r["inst"]) if r["inst"] in GOOD else len(GOOD))
print("rows", len(rows), "todo", len(todo), flush=True)
def fetch(r):
    dst = f"{out}/{r['occ']}_{r['j']}.jpg"
    for t in range(3):
        try:
            data = urllib.request.urlopen(urllib.request.Request(r["cache"], headers=UA), timeout=30).read()
            if len(data) < 2000: return "small"
            open(dst + ".part", "wb").write(data); os.replace(dst + ".part", dst); return "ok"
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code != 429: return f"http{e.code}"
            time.sleep(3 * (t + 1))
        except Exception as e:
            time.sleep(3 * (t + 1))
    return "fail"
cnt, t0 = {}, time.time()
with ThreadPoolExecutor(8) as ex:
    fs = [ex.submit(fetch, r) for r in todo]
    for k, f in enumerate(as_completed(fs)):
        v = f.result(); cnt[v] = cnt.get(v, 0) + 1
        if (k + 1) % 500 == 0: print(k + 1, cnt, f"{(k + 1) / (time.time() - t0):.1f}/s", flush=True)
print("done", cnt, flush=True)
