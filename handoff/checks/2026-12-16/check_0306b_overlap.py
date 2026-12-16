"""Independent check: 3-D distance between the w074_retraced labelled pixels and Prodigle's training tiles and zone."""
import sys, json, numpy as np, tifffile
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
D = sys.argv[1]  # scratch dl dir
def mesh(d):
    P = np.stack([tifffile.imread(f"{d}/{n}.tif").astype(np.float64) for n in "xyz"], -1)
    sc = json.load(open(f"{d}/meta.json"))["scale"][0]
    return P, sc
def to3d(P, sc, ys, xs):
    r, c = ys * sc, xs * sc
    out = np.stack([map_coordinates(P[..., k], [r, c], order=1, mode="nearest") for k in range(3)], -1)
    # reject points touching invalid quads
    v = (P[..., 0] > 0).astype(float)
    ok = map_coordinates(v, [r, c], order=1, mode="constant", cval=0) > 0.999
    return out, ok
P, sc = mesh(f"{D}/claimmesh")
print("V5Rc grid", P.shape[:2], "scale", sc, "render", (P.shape[0] / sc, P.shape[1] / sc))
lab = np.array(Image.open(f"{D}/w074/origin_label.png"))
ys, xs = np.nonzero(lab < 2)
sel = np.arange(0, len(ys), 7)
ys, xs = ys[sel].astype(float), xs[sel].astype(float)
zone = np.load(f"{D}/prodigle/zone.npz"); zk = zone.files[0]; Z = zone[zk].astype(np.float64)
print("zone", zk, Z.shape)
zt = cKDTree(Z[::4])
# training tiles, conservative footprint: [y-64, y+128) x [x-64, x+128) on a 16 px grid
tiles = np.load(f"{D}/prodigle/ez_training_tiles.npz")
T, R = tiles["tiles"], tiles["regions"]
reg = json.load(open(f"{D}/prodigle/ez_tile_regions.json"))["where"]
pts = []
g = np.arange(-64, 129, 16)
for i, r in enumerate(R):
    t = T[T[:, 0] == i]
    Pm, scm = mesh(f"{D}/prodigle/m_{r}")
    oy, ox = reg[str(r)]["offset_yx"]
    yy = (t[:, 1, None, None] + g[None, :, None] + oy) + 0 * g[None, None, :]
    xx = (t[:, 2, None, None] + g[None, None, :] + ox) + 0 * g[None, :, None]
    p, ok = to3d(Pm, scm, yy.ravel().astype(float), xx.ravel().astype(float))
    pts.append(p[ok]); print(r, len(t), "tile footprint pts", ok.sum())
tt = cKDTree(np.concatenate(pts))
vx_mm = 8.64e-3
for name, yy in (("label rows reversed onto the claim render (correct)", P.shape[0] / sc - 1 - ys),):
    p, ok = to3d(P, sc, yy, xs)
    p = p[ok]
    dz, _ = zt.query(p); dt, _ = tt.query(p)
    print(f"{name}: {len(p)} label pts; dist to zone max {dz.max()*vx_mm:.3f} mm (median {np.median(dz)*vx_mm:.3f}); "
          f"dist to nearest training-tile footprint min {dt.min()*vx_mm:.3f} mm, 1st pct {np.percentile(dt,1)*vx_mm:.3f} mm")
dzt, _ = tt.query(Z[::2])
print(f"zone ({len(Z[::2])} pts) to nearest training-tile footprint: min {dzt.min()*vx_mm:.3f} mm")
