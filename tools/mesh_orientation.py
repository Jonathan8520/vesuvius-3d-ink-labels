"""Which way does a tifxyz mesh's normal n = d/drow x d/dcol point: away from the scroll axis or toward it?
The axis is taken as the vertical line through the volume's (y, x) centre (or --axis Y X). Prints the share of
valid mesh nodes where n points outward and the mean cosine. The team's surface volumes put layer 0 on the outer
side (checked on 8 team segments of 6 scrolls), so render with --sign -1 if n points outward, +1 if inward.
usage: python tools/mesh_orientation.py MESHDIR VOLUME_URL [--axis Y X]"""
import sys, json, urllib.request, numpy as np, tifffile
d, url = sys.argv[1], sys.argv[2].rstrip("/")
X, Y, Z = (tifffile.imread(f"{d}/{n}.tif").astype(np.float64) for n in "xyz")
v = (X != -1) & (Y != -1) & (Z != -1) & np.isfinite(X)
if "--axis" in sys.argv:
    i = sys.argv.index("--axis"); cy, cx = float(sys.argv[i + 1]), float(sys.argv[i + 2])
else:
    sh = json.loads(urllib.request.urlopen(f"{url}/0/.zarray", timeout=60).read())["shape"]; cy, cx = sh[1] / 2, sh[2] / 2
P = np.stack([Z, Y, X], -1)
dr = P[2:, 1:-1] - P[:-2, 1:-1]; dc = P[1:-1, 2:] - P[1:-1, :-2]
ok = v[2:, 1:-1] & v[:-2, 1:-1] & v[1:-1, 2:] & v[1:-1, :-2] & v[1:-1, 1:-1]
n = np.cross(dr, dc)[ok]; n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
p = P[1:-1, 1:-1][ok]
rad = np.stack([np.zeros(len(p)), p[:, 1] - cy, p[:, 2] - cx], 1); rad /= np.linalg.norm(rad, axis=1, keepdims=True) + 1e-9
cos = (n * rad).sum(1)
print(f"{d}: nodes {ok.sum()}, axis (y,x)=({cy:.0f},{cx:.0f}), normal outward at {100*(cos>0).mean():.1f}% of nodes, mean cos {cos.mean():+.2f}, "
      f"median distance to axis {np.median(np.hypot(p[:,1]-cy, p[:,2]-cx)):.0f} vx -> render with --sign {-1 if cos.mean() > 0 else 1}")
