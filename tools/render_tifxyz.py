"""Render a tifxyz mesh into a surface volume from the public uncompressed Zarr (trilinear, chunk cache).

usage: python tools/render_tifxyz.py MESHDIR LEVEL STEP DMIN DMAX DSTEP OUT.npy [r0 r1 c0 c1]
  MESHDIR : folder with x.tif y.tif z.tif meta.json (grid scale s => node spacing 1/s voxels)
  LEVEL   : pyramid level to sample (coordinates divided by 2**LEVEL)
  STEP    : output pixel spacing in level-0 voxels along the surface
  DMIN..DMAX by DSTEP : offsets along the unit normal, in level-0 voxels
  r0 r1 c0 c1 : optional window in full-resolution surface pixels
Writes OUT.npy (n_depth, H, W) float32 (nan outside the mesh) and OUT.geom.npz (xyz, normal, valid) at the output grid.
"""
import sys, json, numpy as np, tifffile, requests
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import map_coordinates

VOL = "PHerc0846A/volumes/20250728152254-9.362um-1.2m-113keV-masked.zarr"
BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
S = requests.Session()
C = 128


def load_mesh(d):
    xs, ys, zs = (tifffile.imread(f"{d}/{n}.tif").astype(np.float64) for n in "xyz")
    meta = json.load(open(f"{d}/meta.json"))
    valid = (xs != -1) & (ys != -1) & (zs != -1)
    return np.stack([zs, ys, xs], -1), valid, 1.0 / meta["scale"][0]


def upsample(P, valid, spacing, step, win=None):
    gh, gw = valid.shape
    H = int((gh - 1) * spacing) + 1
    W = int((gw - 1) * spacing) + 1
    r0, r1, c0, c1 = win if win else (0, H, 0, W)
    rr = np.arange(r0, r1, step) / spacing
    cc = np.arange(c0, c1, step) / spacing
    R, Cc = np.meshgrid(rr, cc, indexing="ij")
    out = np.stack([map_coordinates(P[..., k], [R, Cc], order=1, mode="nearest") for k in range(3)], -1)
    # valid only if the 4 surrounding nodes are valid
    v = valid.astype(np.float32)
    ri, ci = np.clip(np.floor(R).astype(int), 0, gh - 2), np.clip(np.floor(Cc).astype(int), 0, gw - 2)
    ok = (v[ri, ci] * v[ri + 1, ci] * v[ri, ci + 1] * v[ri + 1, ci + 1]) > 0
    # normals from the grid derivatives
    du = np.gradient(out, axis=0)
    dv = np.gradient(out, axis=1)
    n = np.cross(du, dv)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    return out, n, ok, (r0, c0)


class Vol:
    def __init__(self, level):
        self.level = level
        m = S.get(f"{BASE}{VOL}/{level}/.zarray", timeout=60).json()
        self.shape = m["shape"]
        self.cache = {}

    def fetch(self, keys):
        need = [k for k in keys if k not in self.cache]

        def get(k):
            for _ in range(4):
                try:
                    r = S.get(f"{BASE}{VOL}/{self.level}/{k[0]}/{k[1]}/{k[2]}", timeout=120)
                    if r.status_code == 200:
                        return k, np.frombuffer(r.content, np.uint8).reshape(C, C, C)
                    return k, None
                except Exception:
                    pass
            return k, None

        with ThreadPoolExecutor(24) as ex:
            for k, a in ex.map(get, need):
                self.cache[k] = a

    def sample(self, pts):
        """trilinear sample at level coordinates pts (N,3) zyx"""
        f = np.floor(pts).astype(np.int64)
        t = pts - f
        out = np.zeros(len(pts), np.float32)
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    q = f + np.array([dz, dy, dx])
                    w = (t[:, 0] if dz else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1]) * (t[:, 2] if dx else 1 - t[:, 2])
                    out += w * self.voxels(q)
        return out

    def voxels(self, q):
        keys = q // C
        res = np.zeros(len(q), np.float32)
        kk = keys[:, 0] * 1_000_000 + keys[:, 1] * 1000 + keys[:, 2]
        for u in np.unique(kk):
            m = kk == u
            k = (int(u // 1_000_000), int(u // 1000 % 1000), int(u % 1000))
            a = self.cache.get(k)
            if a is None:
                continue
            l = q[m] - np.array(k) * C
            res[m] = a[l[:, 0], l[:, 1], l[:, 2]]
        return res


def main():
    d, level, step, dmin, dmax, dstep, out = sys.argv[1:8]
    level, step, dmin, dmax, dstep = int(level), float(step), float(dmin), float(dmax), float(dstep)
    win = tuple(int(v) for v in sys.argv[8:12]) if len(sys.argv) > 8 else None
    P, valid, spacing = load_mesh(d)
    xyz, nrm, ok, origin = upsample(P, valid, spacing, step, win)
    depths = np.arange(dmin, dmax + 1e-6, dstep)
    vol = Vol(level)
    sc = 2.0 ** level
    H, W = ok.shape
    res = np.full((len(depths), H, W), np.nan, np.float32)
    # process in row bands to bound memory
    band = max(1, int(4_000_000 // (W * len(depths))))
    for r in range(0, H, band):
        sl = slice(r, min(H, r + band))
        m = ok[sl]
        p = xyz[sl][m]
        n = nrm[sl][m]
        pts = (p[None] + depths[:, None, None] * n[None]) / sc  # (D,N,3)
        flat = pts.reshape(-1, 3)
        f = np.floor(flat).astype(np.int64)
        keys = set()
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    kq = (f + np.array([dz, dy, dx])) // C
                    keys |= set(map(tuple, np.unique(kq, axis=0).tolist()))
        vol.fetch(sorted(keys))
        vals = vol.sample(flat).reshape(len(depths), -1)
        tmp = res[:, sl]
        tmp[:, m] = vals
        res[:, sl] = tmp
        # drop chunks no longer needed (rows advance monotonically in z only roughly; keep cache bounded)
        if len(vol.cache) > 3000:
            vol.cache.clear()
        print(f"rows {r}-{sl.stop}/{H} chunks {len(vol.cache)}", flush=True)
    np.save(out, res)
    np.savez_compressed(out.replace(".npy", ".geom.npz"), xyz=xyz.astype(np.float32), normal=nrm.astype(np.float32), valid=ok,
                        origin=np.array(origin), step=step, depths=depths)


if __name__ == "__main__":
    main()
