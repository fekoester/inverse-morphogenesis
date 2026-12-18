"""Select single-shell specimen photos and cut a body-whorl strip in simulator layout.
argv: manifest img_dir out_prefix [species_file|ALL]
Output: out_prefix.npz  (crops uint8 (n,2,128,128): [orientation a, orientation b]), out_prefix.jsonl (meta),
        out_prefix_reject.jsonl (reason per rejected image).
Simulator layout: columns = space (along the growing lip = shell axis), rows = time (growth direction).
Orientation a: shoulder (apex end) on the left, dorsal-view left edge at the bottom; b = vertical flip of a."""
import json, os, sys
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage import measure, morphology, transform

man, d, outp = sys.argv[1:4]
sel = sys.argv[4] if len(sys.argv) > 4 else "ALL"
rows = []
for l in open(man):
    try: rows.append(json.loads(l))
    except Exception: pass
if sel != "ALL":
    keep = set(open(sel).read().split("\n")) - {""}
    rows = [r for r in rows if r["species"] in keep]
rows = [r for r in rows if r.get("inst")]  # Naturalis (no institutionCode) photographs trays
rows = [r for r in rows if os.path.exists(f"{d}/{r['occ']}_{r['j']}.jpg")]

def analyse(path):
    rgb = np.asarray(Image.open(path).convert("RGB")).astype(np.float32) / 255
    H, W, _ = rgb.shape
    b = max(3, int(0.04 * min(H, W)))
    border = np.concatenate([rgb[:b].reshape(-1, 3), rgb[-b:].reshape(-1, 3), rgb[:, :b].reshape(-1, 3), rgb[:, -b:].reshape(-1, 3)])
    bgc = np.median(border, 0)
    bg_dev = np.linalg.norm(border - bgc, axis=1)
    if np.percentile(bg_dev, 75) > 0.12: return None, "busy border"
    dist = np.linalg.norm(rgb - bgc, axis=2)
    thr = max(0.10, np.percentile(bg_dev, 95) * 1.5)
    m = dist > thr
    m = morphology.opening(m, morphology.disk(2))
    m = ndi.binary_fill_holes(morphology.closing(m, morphology.disk(4)))
    lab = measure.label(m)
    props = sorted(measure.regionprops(lab), key=lambda p: -p.area)
    if not props: return None, "no object"
    p = props[0]
    frac = p.area / (H * W)
    if frac < 0.06: return None, f"object too small ({frac:.2f})"
    if frac > 0.80: return None, "object fills frame"
    if len(props) > 1 and props[1].area > 0.25 * p.area: return None, "several objects"
    if p.solidity < 0.85: return None, f"not convex ({p.solidity:.2f})"
    if p.extent > 0.85: return None, f"rectangular, probably a label ({p.extent:.2f})"
    if p.extent < 0.45: return None, f"sparse shape ({p.extent:.2f})"
    el = p.axis_major_length / max(p.axis_minor_length, 1)
    if not 1.25 < el < 4.0: return None, f"elongation {el:.2f}"
    r0, c0, r1, c1 = p.bbox
    if r0 == 0 and r1 == H or c0 == 0 and c1 == W: return None, "touches frame"
    return (rgb, lab == p.label, p, bgc), None

def finish(s):
    """crop (rows along shell axis, cols across) -> 128x128 in [0,1], rows = time, cols = space."""
    import torch
    s = np.ascontiguousarray(s.T[::-1])
    t = torch.nn.functional.interpolate(torch.from_numpy(s.astype(np.float32))[None, None], size=(128, 128),
                                        mode="bilinear", antialias=True, align_corners=False)[0, 0].numpy()
    lo, hi = np.percentile(t, [1, 99])
    return np.clip((t - lo) / max(hi - lo, 1e-3), 0, 1)


def strip(rgb, mask, p, bgc):
    gray = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    # rotate so the long axis is vertical
    ang = np.degrees(p.orientation)          # angle between row axis and major axis
    g = ndi.rotate(gray, -ang, reshape=True, order=1, mode="nearest")
    mk = ndi.rotate(mask.astype(np.float32), -ang, reshape=True, order=0) > 0.5
    er = max(3, int(0.06 * p.axis_minor_length))
    mk_in = ndi.binary_erosion(mk, iterations=er)
    rr = np.nonzero(mk.any(1))[0]
    top, bot = rr[0], rr[-1]
    L = bot - top
    width = mk.sum(1).astype(float)
    # shoulder = the widest row; put it at the top
    wtop = width[top: top + int(0.4 * L)].max(); wbot = width[bot - int(0.4 * L): bot + 1].max()
    flipped = bool(wbot > wtop)
    if flipped:
        g, mk, mk_in, width = g[::-1], mk[::-1], mk_in[::-1], width[::-1]
        rr = np.nonzero(mk.any(1))[0]; top, bot = rr[0], rr[-1]
    sh = top + int(np.argmax(width[top: top + int(0.45 * L)]))
    a, b_ = sh + int(0.08 * (bot - sh)), sh + int(0.62 * (bot - sh))
    if b_ - a < 30: return None, "strip too short"
    cols = np.nonzero(mk[b_])[0]
    if len(cols) < 20: return None, "strip too narrow"
    cc, hw = (cols[0] + cols[-1]) / 2, 0.16 * (cols[-1] - cols[0])
    c0, c1 = int(cc - hw), int(cc + hw)
    if not mk_in[a:b_, c0:c1].all(): return None, "strip leaves shell"
    bgl = float(bgc @ np.array([0.299, 0.587, 0.114]))
    if np.mean(np.abs(g[a:b_, c0:c1] - bgl) < 0.05) > 0.01: return None, "background-coloured pixels in strip"
    s = finish(g[a:b_, c0:c1])
    contrast = float(np.std(s - ndi.gaussian_filter(s, 20)))
    return (s, contrast, (int(a), int(b_), c0, c1), ang, flipped), None

crops, meta, rej = [], [], []
for r in rows:
    res, why = analyse(f"{d}/{r['occ']}_{r['j']}.jpg")
    if res is None: rej.append(dict(occ=r["occ"], j=r["j"], species=r["species"], inst=r["inst"], reason=why)); continue
    out, why = strip(*res)
    if out is None: rej.append(dict(occ=r["occ"], j=r["j"], species=r["species"], inst=r["inst"], reason=why)); continue
    s, contrast, box, ang, flipped = out
    u8 = (s * 255 + 0.5).astype(np.uint8)
    crops.append(np.stack([u8, u8[::-1]]))
    meta.append({k: r[k] for k in ("occ", "j", "n_media", "species", "inst", "cat", "license", "rights", "dataset")} | dict(contrast=round(contrast, 4), box=box, angle=float(ang), flipped=flipped, u8sum=int(u8.astype(np.int64).sum())))
# one view per specimen: keep the most strongly patterned one
best = {}
for i, m in enumerate(meta):
    if m["occ"] not in best or m["contrast"] > meta[best[m["occ"]]]["contrast"]: best[m["occ"]] = i
for i, m in enumerate(meta):
    if best[m["occ"]] != i: rej.append(dict(occ=m["occ"], j=m["j"], species=m["species"], inst=m["inst"], reason="other view of same specimen"))
ix = sorted(best.values()); meta = [meta[i] for i in ix]; crops = [crops[i] for i in ix]
np.savez_compressed(outp + ".npz", crops=np.stack(crops) if crops else np.zeros((0, 2, 128, 128), np.uint8))
with open(outp + ".jsonl", "w") as f: f.writelines(json.dumps(m) + "\n" for m in meta)
with open(outp + "_reject.jsonl", "w") as f: f.writelines(json.dumps(m) + "\n" for m in rej)
from collections import Counter
print(f"kept {len(meta)} of {len(rows)}"); print(Counter(x["reason"].split(" (")[0] for x in rej).most_common())
print("kept by inst:", Counter(m["inst"] for m in meta).most_common()); print("kept by species:", Counter(m["species"] for m in meta).most_common())
