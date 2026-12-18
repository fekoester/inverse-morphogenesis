"""Harvest GBIF occurrence records (Conus, preserved specimens, with images) -> manifest.jsonl, one line per image."""
import json, hashlib, sys, time, urllib.request, urllib.parse
UA = {"User-Agent": "inverse-morphogenesis-research/0.1 (academic shell-pattern study)"}
OUT = sys.argv[1]
def get(**p):
    u = "https://api.gbif.org/v1/occurrence/search?" + urllib.parse.urlencode(p, doseq=True)
    for t in range(6):
        try: return json.load(urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=120))
        except Exception as e: print("retry", e, flush=True); time.sleep(10 * (t + 1))
    raise RuntimeError(u)
n_img = n_rec = 0
with open(OUT, "w") as f:
    for off in range(0, 100000, 300):
        r = get(taxonKey=9819702, mediaType="StillImage", basisOfRecord="PRESERVED_SPECIMEN", limit=300, offset=off)
        for o in r["results"]:
            n_rec += 1
            imgs = [m for m in o.get("media", []) if m.get("type") == "StillImage" and m.get("identifier")]
            for j, m in enumerate(imgs):
                h = hashlib.md5(m["identifier"].encode()).hexdigest()
                f.write(json.dumps(dict(
                    occ=o["key"], j=j, n_media=len(imgs), species=o.get("species"), sci=o.get("scientificName"),
                    speciesKey=o.get("speciesKey"), dataset=o.get("datasetName") or o.get("datasetKey"),
                    inst=o.get("institutionCode"), cat=o.get("catalogNumber"), country=o.get("countryCode"),
                    license=m.get("license") or o.get("license"), rights=m.get("rightsHolder") or m.get("creator"),
                    title=m.get("title"), desc=(m.get("description") or "")[:120], format=m.get("format"),
                    cache=f"https://api.gbif.org/v1/image/cache/500x/occurrence/{o['key']}/media/{h}",
                    full=f"https://api.gbif.org/v1/image/cache/occurrence/{o['key']}/media/{h}",
                    source=m["identifier"])) + "\n")
                n_img += 1
        print(f"offset {off}: records {n_rec}, images {n_img}", flush=True)
        if r.get("endOfRecords"): break
        time.sleep(0.5)
print("done", n_rec, n_img)
