"""Render a tifxyz mesh into a layered surface volume (Zarr v2, uint8, shape (n_slices, H, W)) from a public
uncompressed OME-Zarr scan, in the layout of the team's `surface-volumes/*.zarr` (n_slices layers 1 voxel apart,
chunks (n_slices, 128, 128)), so that `vesuvius.ink_detection.inference.infer` can read it.

usage: python tools/render_surface_volume.py MESHDIR VOLUME_URL OUT.zarr --sign {-1,1} [--slices 28]
                                             [--first -(slices-1)/2] [--window r0 r1 c0 c1] [--workers 8]
  layer k is sampled at mesh + (FIRST + k) * SIGN * unit normal (level-0 voxels, trilinear);
  team convention (checked on 8 team segments): layer k at ((n - 1)/2 - k) voxels along the OUTWARD normal, i.e.
  28 layers at 9.36 um and 31 at 8.64 um, FIRST = -(n - 1)/2, SIGN = -1 for an outward mesh normal, +1 for inward;
  pixel (r, c) of the render is mesh grid (r * scale, c * scale) (bilinear between nodes), H x W = grid / scale.
  Pixels outside the valid mesh are 0. --window renders a sub-rectangle only (its own small zarr).
"""
import argparse, json, os, urllib.error, urllib.request, numpy as np, tifffile
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import map_coordinates

T = 128


class ChunkCache:
    def __init__(self, url, max_chunks=500):
        self.url = url.rstrip("/")
        m = json.loads(urllib.request.urlopen(f"{self.url}/0/.zarray", timeout=60).read())
        assert m["compressor"] is None and m["dtype"] == "|u1" and m["chunks"] == [128, 128, 128], m
        assert m.get("order", "C") == "C" and m.get("dimension_separator", ".") == "/", m
        self.shape, self.max, self.c = m["shape"], max_chunks, OrderedDict()

    def _fetch(self, k):
        if any(k[i] < 0 or k[i] * 128 >= self.shape[i] for i in range(3)):
            return k, None
        for attempt in range(4):
            try:
                b = urllib.request.urlopen(f"{self.url}/0/{k[0]}/{k[1]}/{k[2]}", timeout=120).read()
                return k, np.frombuffer(b, np.uint8).reshape(128, 128, 128)
            except urllib.error.HTTPError as e:
                if e.code == 404:  # chunk not stored: all zero
                    return k, None
            except Exception:
                pass
        raise RuntimeError(f"chunk {k} failed 4 times")

    def box(self, lo, hi, pool):
        keys = [(a, b, c) for a in range(lo[0], hi[0]) for b in range(lo[1], hi[1]) for c in range(lo[2], hi[2])]
        need = [k for k in keys if k not in self.c]
        for k, a in pool.map(self._fetch, need):
            self.c[k] = a
        vol = np.zeros(tuple((np.array(hi) - lo) * 128), np.uint8)
        for k in keys:
            self.c.move_to_end(k)
            a = self.c[k]
            if a is not None:
                o = (np.array(k) - lo) * 128
                vol[o[0]:o[0] + 128, o[1]:o[1] + 128, o[2]:o[2] + 128] = a
        while len(self.c) > self.max:
            self.c.popitem(last=False)
        return vol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh"); ap.add_argument("volume"); ap.add_argument("out")
    ap.add_argument("--slices", type=int, default=28)
    ap.add_argument("--first", type=float, default=None, help="default -(slices - 1) / 2 (layers centred on the mesh)")
    ap.add_argument("--sign", type=float, required=True,
                    help="-1 if the mesh normal (d/drow x d/dcol) points outward, +1 if inward "
                         "(tools/mesh_orientation.py), so that layer 0 lies outside, as in the team's surface volumes")
    ap.add_argument("--window", type=int, nargs=4)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.first is None:
        a.first = -(a.slices - 1) / 2
    X, Y, Z = (tifffile.imread(f"{a.mesh}/{n}.tif").astype(np.float64) for n in "xyz")
    meta = json.load(open(f"{a.mesh}/meta.json"))
    sc = float(meta["scale"][0])
    valid = (X != -1) & (Y != -1) & (Z != -1) & np.isfinite(X)
    P = np.stack([Z, Y, X], -1)
    P[~valid] = 0
    H, W = int(round(P.shape[0] / sc)), int(round(P.shape[1] / sc))
    r0, r1, c0, c1 = a.window if a.window else (0, H, 0, W)
    h, w = r1 - r0, c1 - c0
    os.makedirs(f"{a.out}/0", exist_ok=True)
    json.dump({"zarr_format": 2}, open(f"{a.out}/.zgroup", "w"))
    json.dump({"render": {"mesh": os.path.abspath(a.mesh), "volume": a.volume, "slices": a.slices, "first": a.first,
                          "sign": a.sign, "window": [r0, r1, c0, c1], "full_hw": [H, W], "scale": sc,
                          "offsets_voxels_along_mesh_normal": [a.sign * (a.first + k) for k in range(a.slices)]},
               "multiscales": [{"version": "0.4", "axes": [{"name": n, "type": "space"} for n in "zyx"],
                                "datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1]}]}]}]},
              open(f"{a.out}/.zattrs", "w"))
    json.dump({"zarr_format": 2, "shape": [a.slices, h, w], "chunks": [a.slices, T, T], "dtype": "|u1",
               "compressor": None, "fill_value": 0, "order": "C", "filters": None, "dimension_separator": "/"},
              open(f"{a.out}/0/.zarray", "w"))
    cache = ChunkCache(a.volume)
    vg = valid.astype(np.float32)
    offs = np.array([a.first + k for k in range(a.slices)], np.float64) * a.sign
    done = 0
    with ThreadPoolExecutor(a.workers) as pool:
        for ty in range(0, h, T):
            for tx in range(0, w, T):
                rr, cc = np.mgrid[r0 + ty:r0 + min(ty + T, h), c0 + tx:c0 + min(tx + T, w)].astype(np.float64)
                gr, gc = rr * sc, cc * sc
                # the pixel and its normal stencil (+-0.5 px) must lie between defined mesh nodes only
                ok = np.ones(gr.shape, bool)
                for dr, dc in ((0, 0), (0.5, 0), (-0.5, 0), (0, 0.5), (0, -0.5)):
                    ok &= map_coordinates(vg, [gr + dr * sc, gc + dc * sc], order=1, mode="constant", cval=0) > 0.999
                out = np.zeros((a.slices, T, T), np.uint8)
                if ok.any():
                    at = lambda dr, dc: np.stack([map_coordinates(P[..., k], [gr + dr, gc + dc], order=1, mode="nearest") for k in range(3)], -1)
                    p = at(0, 0)
                    n = np.cross(at(0.5 * sc, 0) - at(-0.5 * sc, 0), at(0, 0.5 * sc) - at(0, -0.5 * sc))
                    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
                    q = p[None] + offs[:, None, None, None] * n[None]          # (S, th, tw, 3) zyx
                    qv = q[:, ok]                                               # (S, N, 3)
                    lo = np.floor(qv.reshape(-1, 3).min(0)).astype(int) // 128
                    hi = (np.floor(qv.reshape(-1, 3).max(0)).astype(int) + 1) // 128 + 1
                    if np.prod(hi - lo) > 64:
                        raise RuntimeError(f"tile {ty},{tx}: {np.prod(hi - lo)} chunks, mesh too folded for one box")
                    vol = cache.box(lo, hi, pool)
                    loc = qv.reshape(-1, 3) - lo * 128
                    vals = map_coordinates(vol, [loc[:, 0], loc[:, 1], loc[:, 2]], order=1, mode="constant", cval=0)
                    th, tw = ok.shape
                    o = np.zeros((a.slices, th, tw), np.float32)
                    o[:, ok] = vals.reshape(a.slices, -1)
                    out[:, :th, :tw] = np.clip(np.rint(o), 0, 255).astype(np.uint8)
                os.makedirs(f"{a.out}/0/0/{ty // T}", exist_ok=True)
                out.tofile(f"{a.out}/0/0/{ty // T}/{tx // T}")
                done += 1
        print(a.out, "tiles", done, "shape", (a.slices, h, w), flush=True)


if __name__ == "__main__":
    main()
