"""Render the CT on a tifxyz mesh from the public uncompressed OME-Zarr (raw 128^3 chunks), at pyramid level L.
usage: render_mesh_ct.py MESHDIR VOLURL LEVEL STEP OUT.npy [y0 y1 x0 x1]   (render-px window, default whole)"""
import sys, json, numpy as np, tifffile, urllib.request, os
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import map_coordinates
md, url, L, step, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
P = np.stack([tifffile.imread(f"{md}/{n}.tif").astype(np.float64) for n in "xyz"], -1)
sc = json.load(open(f"{md}/meta.json"))["scale"][0]
H, W = P.shape[0] / sc, P.shape[1] / sc
y0, y1, x0, x1 = (int(v) for v in sys.argv[6:10]) if len(sys.argv) > 9 else (0, int(H), 0, int(W))
yy, xx = np.mgrid[y0:y1:step, x0:x1:step].astype(np.float64)
valid = map_coordinates((P[..., 0] > 0).astype(float), [yy * sc, xx * sc], order=1, mode="constant") > 0.999
xyz = np.stack([map_coordinates(P[..., k], [yy * sc, xx * sc], order=1, mode="nearest") for k in range(3)], -1)
zyx = xyz[..., ::-1] / 2 ** L
meta = json.loads(urllib.request.urlopen(f"{url}/{L}/.zarray").read())
C = meta["chunks"][0]
keys = set(map(tuple, np.floor(zyx[valid] / C).astype(int)))
for dz in (0,): pass
# include neighbours for trilinear
keys = {(a + i, b + j, c + k) for a, b, c in keys for i in (0, 1) for j in (0, 1) for k in (0, 1)}
print(len(keys), "chunks", flush=True)
cache = f"{os.path.dirname(out) or '.'}/chunks_L{L}"; os.makedirs(cache, exist_ok=True)
def get(k):
    f = f"{cache}/{k[0]}_{k[1]}_{k[2]}.npy"
    if os.path.exists(f): return k, np.load(f)
    try:
        b = urllib.request.urlopen(f"{url}/{L}/{k[0]}/{k[1]}/{k[2]}", timeout=120).read()
        a = np.frombuffer(b, np.uint8).reshape(C, C, C)
    except Exception:
        a = np.zeros((C, C, C), np.uint8)
    np.save(f, a); return k, a
with ThreadPoolExecutor(16) as ex: chunks = dict(ex.map(get, sorted(keys)))
lo = np.array([min(k[i] for k in keys) for i in range(3)])
hi = np.array([max(k[i] for k in keys) for i in range(3)]) + 1
vol = np.zeros(tuple((hi - lo) * C), np.uint8)
for k, a in chunks.items():
    o = (np.array(k) - lo) * C
    vol[o[0]:o[0] + C, o[1]:o[1] + C, o[2]:o[2] + C] = a
q = zyx - lo * C
img = map_coordinates(vol, [q[..., 0], q[..., 1], q[..., 2]], order=1, mode="constant").astype(np.float32)
img[~valid] = np.nan
np.save(out, img); print(out, img.shape, np.nanmean(img))
