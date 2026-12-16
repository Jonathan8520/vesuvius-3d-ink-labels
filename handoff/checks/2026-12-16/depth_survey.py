"""Pooled CT depth profile (ink - papyrus background) per scroll, normals oriented away from the volume's z axis centre."""
import sys, json, re, os, urllib.request, numpy as np, tifffile
sys.path.insert(0, "/home/user/vesuvius-3d-ink-labels/tools")
from build_r3_labels import Chunks
from lift_surface_labels import load_mesh, place
from scipy.ndimage import gaussian_filter, distance_transform_edt, map_coordinates
B = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
inv = json.load(open(sys.argv[1])); scroll = sys.argv[2]; nseg = int(sys.argv[3]); volname = sys.argv[4]
out = {}
vol = Chunks(B + f"{scroll}/volumes/{volname}")
cy, cx = vol.shape[1] / 2, vol.shape[2] / 2
segs = [s for s, v in inv[scroll].items() if any("reader-v3" in k and re.search(r"-(8\.64|9\.36\d?)um-", k) for k in v["ink"])]
rng = np.random.default_rng(0)
D = np.arange(-10, 11)
for seg in segs[:: max(1, len(segs) // nseg)][:nseg]:
    v = inv[scroll][seg]
    f = [k for k in v["ink"] if "reader-v3" in k and re.search(r"-(8\.64|9\.36\d?)um-", k)][0]
    m = [x for x in v["mesh"] if re.search(r"(8\.64|9\.36\d?)um", x)][0]
    d = f"/tmp/claude-0/s/464152736277/scratchpad/train/survey/{seg.split('/')[-2]}"; os.makedirs(d + "/mesh", exist_ok=True)
    if not os.path.exists(d + "/map.tif"):
        open(d + "/map.tif", "wb").write(urllib.request.urlopen(B + seg + "ink-detection/" + f).read())
        for n in ("meta.json", "x.tif", "y.tif", "z.tif"):
            open(f"{d}/mesh/{n}", "wb").write(urllib.request.urlopen(B + seg + "mesh/" + m + "/" + n).read())
    P, valid, sp = load_mesh(d + "/mesh"); M = tifffile.imread(d + "/map.tif").astype(np.float32)
    H, W = M.shape; T = 512; res = []
    cands = []
    for r0 in range(0, H - T + 1, T):
        for c0 in range(0, W - T + 1, T):
            rr, cc = np.mgrid[r0:r0 + T:16, c0:c0 + T:16]
            if map_coordinates(valid.astype(np.float32), [rr / sp, cc / sp], order=0).mean() < 0.999: continue
            t = M[r0:r0 + T, c0:c0 + T]
            if (t == 0).mean() > 0.001: continue
            cands.append(((t >= 160).mean(), r0, c0))
    cands.sort(reverse=True)
    for ink, r0, c0 in cands[:6]:
        t = gaussian_filter(M[r0:r0 + T, c0:c0 + T], 2)
        far = distance_transform_edt(~(t >= 100)) >= 15
        ip = np.argwhere(t >= 160); bp = np.argwhere((t < 70) & far)
        if len(ip) < 200 or len(bp) < 200: continue
        si = ip[rng.choice(len(ip), min(3000, len(ip)), replace=False)] + [r0, c0]
        sb = bp[rng.choice(len(bp), min(3000, len(bp)), replace=False)] + [r0, c0]
        p0 = place(P, sp, si.astype(float), 0.0); p1 = place(P, sp, si.astype(float), 1.0)
        nrm = (p1 - p0).mean(0); ctr = p0.mean(0)
        sgn = 1.0 if (nrm[1] * (ctr[1] - cy) + nrm[2] * (ctr[2] - cx)) > 0 else -1.0  # +d = away from the axis
        gi = {int(k): vol.sample(place(P, sp, si.astype(float), sgn * k)) for k in D}
        gb = {int(k): vol.sample(place(P, sp, sb.astype(float), sgn * k)) for k in D}
        vol.drop()
        paper = gb[0] >= np.percentile(gi[0], 10)
        res.append({"r0": r0, "c0": c0, "ink": round(float(ink), 3), "prof": [round(float(gi[int(k)].mean() - gb[int(k)][paper].mean()), 2) for k in D],
                    "ink_grey": [round(float(gi[int(k)].mean()), 1) for k in D]})
    out[seg] = res
    pr = np.array([r["prof"] for r in res]) if res else np.zeros((0, len(D)))
    print(seg.split("/")[-2], len(res), "mean prof", np.round(pr.mean(0), 1).tolist() if len(res) else None, flush=True)
json.dump(out, open(f"/tmp/claude-0/s/464152736277/scratchpad/train/survey_{scroll}.json", "w"))
allp = np.array([r["prof"] for v in out.values() for r in v])
print(scroll, "ALL", len(allp), "mean", np.round(allp.mean(0), 1).tolist(), "argmax d =", int(D[np.argmax(allp.mean(0))]))
print("per-tile argmax histogram", np.unique(D[np.argmax(allp, 1)], return_counts=True))
