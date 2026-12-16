"""Normal orientation inside each segment's render window (the region reader-v3 will see), with two axes: the
volume centre (tools/mesh_orientation.py) and the centroid of the scroll's cross-section at the window's median z,
from level 5 of the masked volume."""
import sys, numpy as np, tifffile, json, urllib.request, urllib.error
pts, url, dirs = sys.argv[1], sys.argv[2].rstrip("/"), sys.argv[3:]
d = np.load(pts)
get = lambda u: urllib.request.urlopen(u, timeout=120).read()
z5 = json.loads(get(f"{url}/5/.zarray")); full = json.loads(get(f"{url}/0/.zarray"))["shape"]
assert z5["compressor"] is None and z5["order"] == "C" and z5["dimension_separator"] == "/"


def slice5(zi):
    S, C = z5["shape"], z5["chunks"][0]
    out = np.zeros(S[1:], np.uint8)
    for cy in range(-(-S[1] // C)):
        for cx in range(-(-S[2] // C)):
            try:
                b = np.frombuffer(get(f"{url}/5/{zi // C}/{cy}/{cx}"), np.uint8).reshape(C, C, C)
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    continue
                raise
            blk = b[zi % C]
            out[cy * C:(cy + 1) * C, cx * C:(cx + 1) * C] = blk[:min(C, S[1] - cy * C), :min(C, S[2] - cx * C)]
    return out

for g, md in enumerate(dirs):
    X, Y, Z = (tifffile.imread(f"{md}/{n}.tif").astype(np.float64) for n in "xyz")
    sc = json.load(open(f"{md}/meta.json"))["scale"][0]
    v = (X != -1) & (Y != -1) & (Z != -1) & np.isfinite(X)
    P = np.stack([Z, Y, X], -1)
    r0, r1, c0, c1 = d["win"][g]
    gy, gx = np.mgrid[0:P.shape[0], 0:P.shape[1]]
    inwin = (gy >= r0 * sc) & (gy < r1 * sc) & (gx >= c0 * sc) & (gx < c1 * sc)
    dr = P[2:, 1:-1] - P[:-2, 1:-1]; dc = P[1:-1, 2:] - P[1:-1, :-2]
    ok = v[2:, 1:-1] & v[:-2, 1:-1] & v[1:-1, 2:] & v[1:-1, :-2] & v[1:-1, 1:-1] & inwin[1:-1, 1:-1]
    n = np.cross(dr, dc)[ok]; n /= np.linalg.norm(n, axis=1, keepdims=True)
    p = P[1:-1, 1:-1][ok]
    zm = int(np.median(p[:, 0]))
    sl = slice5(zm // 32)
    yy, xx = np.nonzero(sl > 0)
    axes = {"volume centre": (full[1] / 2, full[2] / 2), f"scroll centroid z={zm}": (yy.mean() * 32, xx.mean() * 32)}
    for name, (cy, cx) in axes.items():
        rad = np.stack([np.zeros(len(p)), p[:, 1] - cy, p[:, 2] - cx], 1); rad /= np.linalg.norm(rad, axis=1, keepdims=True)
        cos = (n * rad).sum(1)
        print(f"{md} window {list(map(int, d['win'][g]))}: nodes {ok.sum()}, axis {name} ({cy:.0f},{cx:.0f}): outward "
              f"{100 * (cos > 0).mean():.1f} %, mean cos {cos.mean():+.2f} -> sign {-1 if cos.mean() > 0 else 1}")
