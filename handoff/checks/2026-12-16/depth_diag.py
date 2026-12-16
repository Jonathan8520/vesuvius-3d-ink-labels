"""Depth profile diagnostics on build_r3_labels tiles: effect of the papyrus filter on the ink - background profile."""
import sys, json, numpy as np, tifffile
sys.path.insert(0, "/home/user/vesuvius-3d-ink-labels/tools")
from build_r3_labels import Chunks
from lift_surface_labels import load_mesh, place
from scipy.ndimage import gaussian_filter, distance_transform_edt
mapf, meshd, vol, tilesf = sys.argv[1:5]
P, valid, sp = load_mesh(meshd)
M = tifffile.imread(mapf).astype(np.float32)
V = Chunks(vol)
D = np.arange(-6, 7)
rng = np.random.default_rng(0)
tiles = json.load(open(tilesf))["tiles"]
T = 512
for t in tiles:
    r0, c0 = t["r0"], t["c0"]
    m = gaussian_filter(M[r0:r0 + T, c0:c0 + T], 2)
    inside = np.zeros_like(m, bool); inside[64:T - 64, 64:T - 64] = True
    far = distance_transform_edt(~(m >= 100)) >= 15
    ip = np.argwhere((m >= 160) & inside); bp = np.argwhere((m < 70) & far & inside)
    if len(ip) < 200 or len(bp) < 200:
        continue
    si = ip[rng.choice(len(ip), min(3000, len(ip)), replace=False)] + [r0, c0]
    sb = bp[rng.choice(len(bp), min(3000, len(bp)), replace=False)] + [r0, c0]
    gi = np.stack([V.sample(place(P, sp, si.astype(float), float(d))) for d in D])
    gb = np.stack([V.sample(place(P, sp, sb.astype(float), float(d))) for d in D])
    V.drop()
    raw = gi.mean(1) - gb.mean(1)
    f0 = gb[6] >= np.percentile(gi[6], 10)
    filt0 = gi.mean(1) - gb[:, f0].mean(1)
    fmax = gb.max(0) >= np.percentile(gi.max(0), 10)
    filtmax = gi.mean(1) - gb[:, fmax].mean(1)
    print(r0, c0, "ink CT", np.round(gi.mean(1)).astype(int).tolist(), "bg CT", np.round(gb.mean(1)).astype(int).tolist())
    for name, p in (("raw", raw), ("filt_d0", filt0), ("filt_max", filtmax)):
        print("   ", name.ljust(8), "argmax", int(D[np.argmax(p)]), np.round(p, 1).tolist())
