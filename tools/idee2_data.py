"""Idea 2 (handoff/idee2_liste.md, rule 4): training data of the bridge-adapted reader, on CPU, no new label.

  segments  OUT_DIR                 manifest of reader-v2-labels -> segments.json (mesh, scan, canvas, team-normal side)
  candidates OUT_DIR                lattice cubes (256^3, stride 192) whose central 192^3 part holds >= 5000 supervised
                                    canvas pixels of one segment with >= 1 % ink -> candidates.json + walk order
  export OUT_DIR --roll R           walk the order of roll R: cap 4 cubes per segment, check (i) CT correlation, run the
                                    bridge with a recording reader, reproject labels, check (ii) side, write tiles;
                                    stop at 25 kept cubes (all if fewer)
  trial OUT_DIR                     threshold trial of check (i) before the export -> threshold.json
  summary OUT_DIR                   counts for stop (b)

Common options: --labels DIR (extracted reader-v2-dense-native-labels.tar), --manifest manifest.csv, --ericnyt CLONE,
--umbilicus DIR (handoff/checks/2026-12-17/umbilicus), --cache DIR.

Conventions (rule 4): canvas pixel (r, c) = tifxyz grid (r * scale, c * scale), bilinear between nodes, valid when the
four nodes are valid. Team normal n_c = cross product (zyx) of the central differences along grid rows and columns at
the nodes, interpolated bilinearly and normalised; n_hat = -SIGN * n_c where SIGN in {-1, +1} is chosen per segment
(layer k of the team volume at (-(n-1)/2 + k) * SIGN * n_c, as tools/render_surface_volume.py), so that n_hat points
to layer 0. Label layer label_z = n // 2 sits at p + ((n-1)/2 - label_z) * n_hat. Bridge slabs are recorded exactly as
the bridge gives them to its reader (17 layers, crop MAD normalisation, padding to a multiple of 32), by calling the
bridge's own leaf scorer one leaf at a time with a recording module (input_depth 17, total_stride 32, no TTA).
"""
from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

B = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
ROLLS = {  # roll: (object, CT volume key, voxel um, umbilicus file)
    "0139": ("PHerc0139", "PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr", 9.362,
             "chk_PHerc0139__20250728140407.json"),
    "0500P2": ("PHerc0500P2", "PHerc0500P2/volumes/20250820143440-9.362um-1.2m-113keV-masked.zarr", 9.362,
               "PHerc0500P2__20250820143440.json"),
    "0009B": ("PHerc0009B", "PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr", 8.64,
              "PHerc0009B__20250521125136.json"),
    "0814": ("PHerc0814", "PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr", 9.362,
             "PHerc0814__20250804134230.json"),
    "0343P": ("PHerc0343P", "PHerc0343P/volumes/20250521134555-8.640um-1.2m-116keV-masked.zarr", 8.64,
              "PHerc0343P__20250521134555.json"),
    "0172": ("PHerc0172", "PHerc0172/volumes/20241024131838-7.910um-53keV-masked.zarr", 7.91,
             "PHerc0172__20241024131838.json"),
}
CROP, STRIDE, CENTRAL0, CENTRAL1 = 256, 192, 32, 224
MIN_SUP, MIN_INK_FRAC = 5000, 0.01
PER_ROLL, PER_SEG = 25, 4
R_MIN, R_FALLBACK, SIDE_MIN = 0.98, 0.95, 0.90
LABEL_DIST, MIN_TILE_LAB, TILE = 1.5, 2000, 256


def get(url, tries=5):
    for k in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "idee2-data/0.1"}),
                                          timeout=120).read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            err = e
        except Exception as e:  # noqa: BLE001
            err = e
        time.sleep(2 ** k)
    raise RuntimeError(f"{url}: {err}")


def s3_list(prefix, delimiter=True):
    out, token = [], None
    while True:
        q = f"{B}/?list-type=2&prefix={prefix}" + ("&delimiter=/" if delimiter else "")
        if token:
            q += "&continuation-token=" + urllib.request.quote(token)
        t = get(q).decode()
        out += re.findall(r"<Prefix>([^<]+)</Prefix>", t)[1 if delimiter else 0:] if delimiter else \
            re.findall(r"<Key>([^<]+)</Key>", t)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", t)
        if not m:
            return out
        token = m.group(1)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- meshes and canvas geometry
class Mesh:
    def __init__(self, d):
        import tifffile
        x, y, z = (tifffile.imread(f"{d}/{c}.tif").astype(np.float32) for c in "xyz")
        self.meta = json.load(open(f"{d}/meta.json"))
        self.scale = float(self.meta["scale"][0])
        self.valid = ((x != -1) & (y != -1) & (z != -1) & np.isfinite(x) & np.isfinite(y) & np.isfinite(z))
        self.P = np.stack([z, y, x], -1)
        self.P[~self.valid] = 0
        P = self.P.astype(np.float64)
        dr = np.zeros_like(P)
        dc = np.zeros_like(P)
        dr[1:-1] = (P[2:] - P[:-2]) / 2
        dc[:, 1:-1] = (P[:, 2:] - P[:, :-2]) / 2
        n = np.cross(dr, dc)
        ok = self.valid.copy()
        ok[1:-1] &= self.valid[2:] & self.valid[:-2]
        ok[:, 1:-1] &= self.valid[:, 2:] & self.valid[:, :-2]
        ok[0] = ok[-1] = False
        ok[:, 0] = ok[:, -1] = False
        n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
        n[~ok] = 0
        self.N = n.astype(np.float32)
        self.nok = ok

    def canvas_shape(self):
        h, w = self.valid.shape
        return int(round(h / self.scale)), int(round(w / self.scale))

    def pixels(self, rr, cc):
        """positions zyx, unit normal n_c (zyx) and validity of canvas pixels (rr, cc) (1-D arrays)."""
        g = np.vstack([rr * self.scale, cc * self.scale]).astype(np.float64)
        v = ndimage.map_coordinates(self.valid.astype(np.float32), g, order=1, mode="constant") > 0.999
        v &= ndimage.map_coordinates(self.nok.astype(np.float32), g, order=1, mode="constant") > 0.999
        p = np.stack([ndimage.map_coordinates(self.P[..., k], g, order=1, mode="nearest") for k in range(3)], -1)
        n = np.stack([ndimage.map_coordinates(self.N[..., k], g, order=1, mode="nearest") for k in range(3)], -1)
        n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
        return p.astype(np.float32), n.astype(np.float32), v

    def canvas_box_in(self, lo, hi, margin=4):
        """canvas box (r0, r1, c0, c1) of the nodes whose position is inside [lo - margin, hi + margin) (zyx)."""
        m = self.valid & np.all(self.P >= np.asarray(lo, np.float32) - margin, -1) & \
            np.all(self.P < np.asarray(hi, np.float32) + margin, -1)
        if not m.any():
            return None
        r, c = np.nonzero(m)
        H, W = self.canvas_shape()
        s = self.scale
        return (max(0, int((r.min() - 1) / s)), min(H, int((r.max() + 1) / s) + 1),
                max(0, int((c.min() - 1) / s)), min(W, int((c.max() + 1) / s) + 1))


class SurfVol:
    """team surface volume (zarr v2, uint8, uncompressed, chunks (n, 128, 128), separator '/') over HTTPS."""

    def __init__(self, key, cache):
        self.url = f"{B}/{key}/0"
        m = json.loads(get(f"{self.url}/.zarray"))
        assert m["compressor"] is None and m["dtype"] == "|u1" and m["chunks"][1:] == [128, 128], m
        assert m.get("dimension_separator", ".") == "/" and m.get("order", "C") == "C", m
        assert m["chunks"][0] == m["shape"][0], m
        self.shape, self.n = m["shape"], m["shape"][0]
        self.cache = Path(cache) / hashlib.sha1(key.encode()).hexdigest()[:16]
        self.cache.mkdir(parents=True, exist_ok=True)
        self.mem = OrderedDict()

    def chunk(self, cy, cx):
        k = (cy, cx)
        if k in self.mem:
            self.mem.move_to_end(k)
            return self.mem[k]
        f = self.cache / f"{cy}_{cx}.npy"
        if f.exists():
            a = np.load(f)
        else:
            b = get(f"{self.url}/0/{cy}/{cx}")
            a = np.zeros((self.n, 128, 128), np.uint8) if b is None else np.frombuffer(b, np.uint8).reshape(
                self.n, 128, 128)
            np.save(f, a)
        self.mem[k] = a
        while len(self.mem) > 256:
            self.mem.popitem(last=False)
        return a

    def read(self, layers, r0, r1, c0, c1):
        """layers (list) x [r0, r1) x [c0, c1), zero outside the canvas."""
        out = np.zeros((len(layers), r1 - r0, c1 - c0), np.uint8)
        H, W = self.shape[1:]
        keys = [(cy, cx) for cy in range(max(0, r0) // 128, (min(H, r1) - 1) // 128 + 1)
                for cx in range(max(0, c0) // 128, (min(W, c1) - 1) // 128 + 1)]
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda k: self.chunk(*k), [k for k in keys if k not in self.mem]))
        for cy, cx in keys:
            a = self.chunk(cy, cx)
            y0, x0 = cy * 128, cx * 128
            ys, ye = max(r0, y0), min(r1, y0 + 128)
            xs, xe = max(c0, x0), min(c1, x0 + 128)
            if ys < ye and xs < xe:
                out[:, ys - r0:ye - r0, xs - c0:xe - c0] = a[layers][:, ys - y0:ye - y0, xs - x0:xe - x0]
        return out


def label_layers(seg, labels_dir):
    import zarr
    d = Path(labels_dir) / seg["object_dir"] / seg["segment"]
    ink = zarr.open(str(d / f"{seg['segment']}_inklabels.zarr"), mode="r")["0"]
    sup = zarr.open(str(d / f"{seg['segment']}_supervision_mask.zarr"), mode="r")["0"]
    return ink, sup


# ---------------------------------------------------------------- step 1: segments
def cmd_segments(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(a.manifest)))
    assert len(rows) == 70, len(rows)
    segs = []
    pool = ThreadPoolExecutor(8)
    for row in rows:
        roll = row["object"]
        obj, vkey, um, _ = ROLLS[roll]
        sv = row["surface_volume_s3"]
        m = re.match(rf"{obj}/segments/([^/]+)/surface-volumes/(.+)\.zarr$", sv)
        assert m, sv
        segdir = m.group(1)
        scan = re.search(r"volume-(\d+)", sv).group(1)
        assert scan in vkey, (sv, vkey)
        prefs = [p for p in s3_list(f"{obj}/segments/{segdir}/mesh/") if f"-on-{scan}-" in p
                 and p.endswith(".tifxyz/") and not p.endswith("-t2.tifxyz/")]
        assert len(prefs) == 1, (segdir, prefs)
        mdir = Path(a.cache) / "meshes" / segdir
        mdir.mkdir(parents=True, exist_ok=True)
        for f in ("x.tif", "y.tif", "z.tif", "meta.json"):
            if not (mdir / f).exists():
                b = get(f"{B}/{prefs[0]}{f}")
                assert b is not None, (prefs[0], f)
                (mdir / f).write_bytes(b)
        mesh = Mesh(mdir)
        cz = [int(v) for v in row["canvas_zyx"].split("x")]
        ok_shape = list(mesh.canvas_shape()) == cz[1:]
        segs.append({"roll": roll, "object": obj, "object_dir": roll, "segment": row["segment"], "segdir": segdir,
                     "scan": scan, "voxel_um": um, "volume": vkey, "surface_volume": sv, "mesh": prefs[0],
                     "mesh_dir": str(mdir), "mesh_sha256": {f: sha256(mdir / f) for f in ("x.tif", "y.tif", "z.tif")},
                     "canvas_zyx": cz, "label_z": int(row["label_z"]), "grid": list(mesh.valid.shape),
                     "scale": mesh.scale, "shape_ok": ok_shape})
        print(roll, row["segment"], "shape_ok", ok_shape, flush=True)
    for s in segs:
        if s["shape_ok"]:
            s.update(orient(s, a))
            print(s["segment"], "SIGN", s.get("sign"), "r", s.get("orient_r"), flush=True)
    (out / "segments.json").write_text(json.dumps(segs, indent=1))


def ct_source(vkey, cache):
    from recto_stos.infer_3d_crop import VolumeSliceSource
    return VolumeSliceSource(f"{B}/{vkey}", cache_dir=Path(cache) / ("ct_" + hashlib.sha1(vkey.encode()).hexdigest()[:12]))


def ct_at(vol, pts, cache_cubes):
    """trilinear CT (uint8 scale) at level-0 points zyx, reading 128^3-aligned boxes through the bridge's reader."""
    lo = np.floor(pts.min(0)).astype(int) - 2
    hi = np.ceil(pts.max(0)).astype(int) + 3
    lo = np.maximum(lo, 0)
    side = int((hi - lo).max())
    box = np.asarray(vol.read_padded_cube(int(lo[0]), int(lo[1]), int(lo[2]), side), np.float32)
    return ndimage.map_coordinates(box, (pts - lo).T, order=1, mode="constant", cval=0.0)


def orient(s, a):
    """SIGN per segment: which of the two signs of n_c puts our CT on the team's layers 0 and n-1 (rule 4)."""
    mesh = Mesh(s["mesh_dir"])
    ink, sup = label_layers(s, a.labels)
    lz = s["label_z"]
    n = s["canvas_zyx"][0]
    # window: the 128 x 128 team chunk that holds the median supervised pixel (sampled every 16 px)
    S = np.asarray(sup[lz, ::16, ::16]) > 0
    rr, cc = np.nonzero(S)
    if not len(rr):
        return {"sign": None, "orient_note": "no supervised pixel"}
    r_med, c_med = int(np.median(rr) * 16), int(np.median(cc) * 16)
    r0, c0 = (r_med // 128) * 128, (c_med // 128) * 128
    R, C = np.meshgrid(np.arange(r0, r0 + 128), np.arange(c0, c0 + 128), indexing="ij")
    p, nc, v = mesh.pixels(R.ravel().astype(float), C.ravel().astype(float))
    sv = SurfVol(s["surface_volume"], Path(a.cache) / "surfvol")
    team = sv.read([0, n - 1], r0, r0 + 128, c0, c0 + 128).reshape(2, -1).astype(np.float32)
    v &= (team[0] > 0) & (team[1] > 0)
    if v.sum() < 500:
        return {"sign": None, "orient_note": f"only {int(v.sum())} valid pixels in the window"}
    vol = ct_source(s["volume"], a.cache)
    h = (n - 1) / 2.0
    res = {}
    for sign in (-1, 1):
        l0 = ct_at(vol, p[v] + (-h) * sign * nc[v], None)
        ln = ct_at(vol, p[v] + (+h) * sign * nc[v], None)
        res[sign] = 0.5 * (np.corrcoef(l0, team[0][v])[0, 1] + np.corrcoef(ln, team[1][v])[0, 1])
    best = max(res, key=lambda k: res[k])
    return {"sign": int(best) if res[best] >= 0.5 else None, "orient_r": {str(k): float(v_) for k, v_ in res.items()},
            "orient_window": [r0, c0], "orient_n": int(v.sum())}


# ---------------------------------------------------------------- step 2: candidates
def vol_shape(vkey):
    m = json.loads(get(f"{B}/{vkey}/0/.zarray"))
    return [int(x) for x in m["shape"]]


def cmd_candidates(a):
    out = Path(a.out)
    segs = json.load(open(out / "segments.json"))
    shapes = {}
    counts = {}  # (roll, cube) -> {seg_index: [sup, ink]}
    for si, s in enumerate(segs):
        if not s["shape_ok"] or s.get("sign") is None:
            continue
        if s["volume"] not in shapes:
            shapes[s["volume"]] = vol_shape(s["volume"])
        shp = np.asarray(shapes[s["volume"]])
        mesh = Mesh(s["mesh_dir"])
        ink, sup = label_layers(s, a.labels)
        lz, n = s["label_z"], s["canvas_zyx"][0]
        off = (n - 1) / 2.0 - lz
        H, W = s["canvas_zyx"][1:]
        t0 = time.time()
        for r0 in range(0, H, 512):
            r1 = min(H, r0 + 512)
            S = np.asarray(sup[lz, r0:r1, :]) > 0
            if not S.any():
                continue
            I = np.asarray(ink[lz, r0:r1, :]) > 0
            rr, cc = np.nonzero(S)
            p, nc, v = mesh.pixels((rr + r0).astype(float), cc.astype(float))
            nh = -s["sign"] * nc
            q = p + off * nh
            ci = np.floor((q - CENTRAL0) / STRIDE).astype(int)
            inside = v & np.all(q - CENTRAL0 >= 0, 1) & np.all(ci * STRIDE + CROP <= shp, 1)
            inside &= np.all((q - ci * STRIDE >= CENTRAL0) & (q - ci * STRIDE < CENTRAL1), 1)
            ci, ii = ci[inside], I[rr[inside], cc[inside]]
            key = ci[:, 0] * 10 ** 8 + ci[:, 1] * 10 ** 4 + ci[:, 2]
            u, inv = np.unique(key, return_inverse=True)
            ns = np.bincount(inv)
            ni = np.bincount(inv, weights=ii.astype(float))
            for k, a_, b_ in zip(u, ns, ni):
                cube = (int(k // 10 ** 8) * STRIDE, int(k // 10 ** 4 % 10 ** 4) * STRIDE, int(k % 10 ** 4) * STRIDE)
                d = counts.setdefault((s["roll"], cube), {})
                x = d.setdefault(si, [0, 0])
                x[0] += int(a_)
                x[1] += int(b_)
        print(s["roll"], s["segment"], f"{time.time() - t0:.0f}s", flush=True)
    cands = {}
    for (roll, cube), d in counts.items():
        si = max(d, key=lambda k: (d[k][0], -k))
        ns, ni = d[si]
        if ns >= MIN_SUP and ni >= MIN_INK_FRAC * ns:
            cands.setdefault(roll, []).append({"cube": list(cube), "seg": si, "segment": segs[si]["segment"],
                                               "sup": ns, "ink": ni,
                                               "others": {str(k): v for k, v in d.items() if k != si}})
    order = {}
    for roll, L in cands.items():
        L.sort(key=lambda c: (c["segment"], *c["cube"]))
        perm = np.random.default_rng(0).permutation(len(L))
        order[roll] = [L[i] for i in perm]
    (out / "candidates.json").write_text(json.dumps({"order": order, "shapes": shapes,
                                                     "n": {r: len(v) for r, v in order.items()}}, indent=0))
    print({r: len(v) for r, v in order.items()})


# ---------------------------------------------------------------- step 3: export
def recording_bridge(ericnyt, keep_padded=False):
    sys.path.insert(0, str(Path(ericnyt) / "src"))
    import torch
    from torch import nn
    from recto_stos import bridge_distill_3d as bd3
    from recto_stos.crop_recto_bridge import _sample_vol3d_trilinear

    class Recorder(nn.Module):
        input_depth = 17
        total_stride = 32

        def __init__(self):
            super().__init__()
            self.buf = []

        def forward(self, x):
            self.buf.append(x.detach().clone())
            return torch.zeros((x.shape[0], 1, x.shape[-2], x.shape[-1]), dtype=x.dtype)

    orig = bd3.score_foliation_leaves_batched_25d
    rec = Recorder()
    store = []
    axis = [0]

    def hooked(leaves, **kw):
        nphi = kw["n_phi_dev"]
        ax = axis[0]
        axis[0] += 1
        for leaf in leaves:
            rec.buf = []
            kw2 = dict(kw, reader_models=[rec], use_tta=False, reader_weights=None)
            orig([leaf], **kw2)
            assert len(rec.buf) == 1 and rec.buf[0].shape[0] == 1, [b.shape for b in rec.buf]
            k_i, vf0, vf1, uf0, uf1, pts, valid, _ = leaf
            hf, wf = vf1 - vf0, uf1 - uf0
            nb = np.stack([_sample_vol3d_trilinear(nphi[c], pts[..., 0], pts[..., 1], pts[..., 2],
                                                   nearest_border=True, device=kw["dev"]) for c in range(3)], -1)
            nb /= np.maximum(np.linalg.norm(nb, axis=-1, keepdims=True), 1e-6)
            store.append({"slab": rec.buf[0][0, 0, :, :hf, :wf].numpy().astype(np.float32), "pts": pts,
                          "valid": valid, "nb": nb.astype(np.float32), "k": int(k_i), "axis": ax})
            if keep_padded:
                store[-1]["slab_pad"] = rec.buf[0][0, 0].numpy().astype(np.float32)
        return 0

    bd3.score_foliation_leaves_batched_25d = hooked

    def run(cube_u8, origin, voxel_um, umb):
        store.clear()
        axis[0] = 0
        with torch.no_grad():
            bd3.infer_multiaxis_poisson_crop_bridge_3d(
                cube_u8, crop_origin_zyx=origin, voxel_um=voxel_um, umbilicus=umb, reader_models=[rec],
                stos_models=None, surface_m7_prob_dhw=None, cdf_lut_256=None, foliation_step_vox=4.0,
                foliation_axes="auto", depth_offsets=(0.0,), leaf_batch_size=16, tta_flips=False, device="cpu")
        return list(store)
    return run


def canvas_in_cube(s, mesh, origin, labels_dir, block=256):
    """canvas pixels of segment s whose label-layer position lies in the cube: local zyx, n_hat, class, r, c
    (the canvas box is processed by blocks of rows to bound memory; the result does not depend on the block size)."""
    lo = np.asarray(origin, np.float32)
    box = mesh.canvas_box_in(lo, lo + CROP)
    if box is None:
        return None
    r0, r1, c0, c1 = box
    ink, sup = label_layers(s, labels_dir)
    lz, n = s["label_z"], s["canvas_zyx"][0]
    parts = {k: [] for k in ("q", "nh", "cls", "r", "c")}
    for b0 in range(r0, r1, block):
        b1 = min(r1, b0 + block)
        S = np.asarray(sup[lz, b0:b1, c0:c1]) > 0
        I = np.asarray(ink[lz, b0:b1, c0:c1]) > 0
        R, C = np.meshgrid(np.arange(b0, b1), np.arange(c0, c1), indexing="ij")
        p, nc, v = mesh.pixels(R.ravel().astype(float), C.ravel().astype(float))
        nh = -s["sign"] * nc
        q = p + ((n - 1) / 2.0 - lz) * nh - lo
        m = v & np.all((q >= 0) & (q <= CROP - 1), 1)
        cls = np.where(S.ravel() & I.ravel(), 1, np.where(S.ravel(), 0, 2)).astype(np.uint8)
        for k, val in (("q", q[m]), ("nh", nh[m]), ("cls", cls[m]), ("r", R.ravel()[m]), ("c", C.ravel()[m])):
            parts[k].append(val)
    return {k: np.concatenate(v) for k, v in parts.items()}


def cmd_export(a):
    out = Path(a.out)
    segs = json.load(open(out / "segments.json"))
    cand = json.load(open(out / "candidates.json"))
    roll = a.roll
    obj, vkey, um, ufile = ROLLS[roll]
    sys.path.insert(0, str(Path(a.ericnyt) / "src"))
    from recto_stos.crop_recto_bridge import UmbilicusCurve
    umb = UmbilicusCurve.load(str(Path(a.umbilicus) / ufile))
    run = recording_bridge(a.ericnyt)
    vol = ct_source(vkey, a.cache)
    meshes = {}
    rdir = out / "export" / roll
    rdir.mkdir(parents=True, exist_ok=True)
    log = open(rdir / "walk.jsonl", "a")
    done = {json.loads(l)["i"]: json.loads(l) for l in open(rdir / "walk.jsonl")} if (rdir / "walk.jsonl").exists() else {}
    kept = sum(1 for d in done.values() if d.get("kept"))
    per_seg = {}
    for d in done.values():
        if d.get("kept"):
            per_seg[d["segment"]] = per_seg.get(d["segment"], 0) + 1
    r_min = float(json.load(open(out / "threshold.json"))["r_min"])   # set by the trial, before the export
    for i, c in enumerate(cand["order"][roll]):
        if kept >= PER_ROLL or (a.max_cubes and i >= a.max_cubes):
            break
        if i in done:
            continue
        rec = {"i": i, "cube": c["cube"], "segment": c["segment"]}
        if per_seg.get(c["segment"], 0) >= PER_SEG:
            rec["skip"] = "segment cap"
            log.write(json.dumps(rec) + "\n"); log.flush()
            continue
        t0 = time.time()
        origin = tuple(c["cube"])
        cube = np.asarray(vol.read_padded_cube(*origin, CROP)[:CROP, :CROP, :CROP], np.uint8)
        # canvas pixels of every segment of this scan that reaches the cube
        px = {}
        for si, s in enumerate(segs):
            if s["volume"] != vkey or not s["shape_ok"] or s.get("sign") is None:
                continue
            if si not in meshes:
                meshes[si] = Mesh(s["mesh_dir"])
            r = canvas_in_cube(s, meshes[si], origin, a.labels)
            if r is not None and len(r["q"]):
                px[si] = r
        s0 = c["seg"]
        A = px[s0]
        # check (i): our CT at the label layer vs the team's label layer, supervised pixels of the attached segment
        sup_m = A["cls"] < 2
        sv = SurfVol(segs[s0]["surface_volume"], Path(a.cache) / "surfvol")
        rr, cc = A["r"][sup_m], A["c"][sup_m]
        team = sv.read([segs[s0]["label_z"]], int(rr.min()), int(rr.max()) + 1, int(cc.min()), int(cc.max()) + 1)[0]
        tv = team[rr - rr.min(), cc - cc.min()].astype(np.float32)
        ours = ndimage.map_coordinates(cube.astype(np.float32), A["q"][sup_m].T, order=1, mode="nearest")
        ok_t = tv > 0
        r_ct = float(np.corrcoef(ours[ok_t], tv[ok_t])[0, 1]) if ok_t.sum() > 100 else float("nan")
        rec["r_ct"], rec["n_ct"] = r_ct, int(ok_t.sum())
        if not (r_ct >= r_min):
            rec["reject"] = "check (i)"
            rec["sec"] = time.time() - t0
            log.write(json.dumps(rec) + "\n"); log.flush()
            continue
        # bridge leaves (recording reader), then label reprojection
        leaves = run(cube, origin, um, umb)
        allq = np.concatenate([px[k]["q"] for k in px])
        allc = np.concatenate([px[k]["cls"] for k in px])
        alls = np.concatenate([np.full(len(px[k]["q"]), k) for k in px])
        allr = np.concatenate([px[k]["r"] for k in px])
        allcc = np.concatenate([px[k]["c"] for k in px])
        alln = np.concatenate([px[k]["nh"] for k in px])
        tree = cKDTree(allq)
        tiles, tlabs, tmeta, side_num, side_den = [], [], [], 0, 0
        for L in leaves:
            v = L["valid"]
            pts = L["pts"][v]
            d0, j0 = tree.query(pts, k=1, distance_upper_bound=LABEL_DIST + 1e-6)
            near = np.isfinite(d0)
            j0 = np.where(near, j0, 0)
            lab = np.full(len(pts), 255, np.uint8)
            cls0 = np.where(near, allc[j0], 2)
            # disagreement: another segment within LABEL_DIST (ball query, all neighbours) with the other
            # supervised class (amendment 4)
            dis = np.zeros(len(pts), bool)
            cand_i = np.flatnonzero(near & (cls0 < 2))
            if len(cand_i) and len(np.unique(alls)) > 1:
                balls = tree.query_ball_point(pts[cand_i], LABEL_DIST + 1e-6)
                for qi, nb_ in zip(cand_i, balls):
                    nb_ = np.asarray(nb_)
                    o = nb_[(alls[nb_] != alls[j0[qi]]) & (allc[nb_] < 2)]
                    if len(o) and np.any(allc[o] != cls0[qi]):
                        dis[qi] = True
            lab[(cls0 == 1) & ~dis] = 1
            lab[(cls0 == 0) & ~dis] = 0
            labeled = lab < 2
            if labeled.any():
                dots = (L["nb"][v][labeled] * alln[j0[labeled]]).sum(1)
                side_num += int((dots < 0).sum())
                side_den += int(labeled.sum())
            hf, wf = v.shape
            lab_hw = np.full((hf, wf), 255, np.uint8)
            lab_hw[v] = lab
            if int(labeled.sum()) < MIN_TILE_LAB:
                continue
            ys, xs = np.nonzero(lab_hw < 2)
            cy, cx = int(round(ys.mean())), int(round(xs.mean()))
            r0, c0 = cy - TILE // 2, cx - TILE // 2
            slab = L["slab"]
            pad = ((0, 0), (max(0, -r0), max(0, r0 + TILE - hf)), (max(0, -c0), max(0, c0 + TILE - wf)))
            sl = np.pad(slab, pad, mode="reflect") if any(p[0] or p[1] for p in pad[1:]) else slab
            lb = np.pad(lab_hw, pad[1:], mode="constant", constant_values=255)
            rs, cs = r0 + pad[1][0], c0 + pad[2][0]
            tile = sl[:, rs:rs + TILE, cs:cs + TILE]
            tlab = lb[rs:rs + TILE, cs:cs + TILE]
            if int((tlab < 2).sum()) < MIN_TILE_LAB:
                continue
            # matched witness: canvas pixels that labelled this tile, majority segment, centred box
            vv = np.zeros((hf, wf), bool)
            vv[v] = labeled
            jl = np.full((hf, wf), -1, np.int64)
            jl[v] = np.where(labeled, j0, -1)
            jl = np.pad(jl, pad[1:], mode="constant", constant_values=-1)[rs:rs + TILE, cs:cs + TILE]
            used = jl[jl >= 0]
            segs_used = alls[used]
            maj = int(np.bincount(segs_used).argmax())
            um_ = used[segs_used == maj]
            wr, wc = allr[um_], allcc[um_]
            wr0 = int(round((wr.min() + wr.max()) / 2)) - TILE // 2
            wc0 = int(round((wc.min() + wc.max()) / 2)) - TILE // 2
            H, W = segs[maj]["canvas_zyx"][1:]
            wr0, wc0 = int(np.clip(wr0, 0, max(0, H - TILE))), int(np.clip(wc0, 0, max(0, W - TILE)))
            wlab = np.full((TILE, TILE), 255, np.uint8)
            ins = (wr >= wr0) & (wr < wr0 + TILE) & (wc >= wc0) & (wc < wc0 + TILE)
            wlab[wr[ins] - wr0, wc[ins] - wc0] = allc[um_][ins]
            tiles.append(tile.astype(np.float16))
            tlabs.append(tlab)
            tmeta.append({"k": L["k"], "axis": L["axis"], "n_lab": int((tlab < 2).sum()), "n_ink": int((tlab == 1).sum()),
                          "w_seg": maj, "w_segment": segs[maj]["segment"], "w_rc": [wr0, wc0],
                          "w_lab_png": None, "w_n_lab": int((wlab < 2).sum()), "w_n_ink": int((wlab == 1).sum())})
            tmeta[-1]["_wlab"] = wlab
        side = side_num / side_den if side_den else float("nan")
        rec.update({"n_leaves": len(leaves), "side_frac": side, "side_n": side_den, "n_tiles": len(tiles)})
        if side_den == 0:
            rec["reject"] = "no labelled leaf pixel"
        elif not (side >= SIDE_MIN):
            rec["reject"] = "check (ii)"
        else:
            rec["kept"] = True
            kept += 1
            per_seg[c["segment"]] = per_seg.get(c["segment"], 0) + 1
            if tiles:
                wl = np.stack([m.pop("_wlab") for m in tmeta])
                f = rdir / f"cube_{i:05d}_{origin[0]}_{origin[1]}_{origin[2]}.npz"
                np.savez_compressed(f, slab=np.stack(tiles), lab=np.stack(tlabs), wlab=wl)
                rec["file"], rec["tiles"] = f.name, tmeta
                rec["n_lab"] = int(sum(m["n_lab"] for m in tmeta))
                rec["n_ink"] = int(sum(m["n_ink"] for m in tmeta))
        for m in tmeta:
            m.pop("_wlab", None)
        rec["sec"] = time.time() - t0
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(roll, i, rec.get("reject", "kept"), f"r={r_ct:.3f} side={side:.3f} tiles={len(tiles)} "
              f"{rec['sec']:.0f}s kept={kept}", flush=True)


def cmd_trial(a):
    """threshold trial of check (i), before the export: first 4 candidates of each roll's walk order, r on all valid
    mesh pixels of the attached segment in the cube (no label, no mask); fallback 0.95 for all rolls if r >= 0.98
    fails on more than half of the trial cubes of any roll."""
    out = Path(a.out)
    segs = json.load(open(out / "segments.json"))
    cand = json.load(open(out / "candidates.json"))
    res, fallback = {}, False
    for roll, L in cand["order"].items():
        obj, vkey, um, _ = ROLLS[roll]
        vol = ct_source(vkey, a.cache)
        rs = []
        for c in L[:4]:
            s0 = c["seg"]
            s = segs[s0]
            origin = tuple(c["cube"])
            cube = np.asarray(vol.read_padded_cube(*origin, CROP)[:CROP, :CROP, :CROP], np.float32)
            A = canvas_in_cube(s, Mesh(s["mesh_dir"]), origin, a.labels)
            sv = SurfVol(s["surface_volume"], Path(a.cache) / "surfvol")
            rr, cc = A["r"], A["c"]
            team = sv.read([s["label_z"]], int(rr.min()), int(rr.max()) + 1, int(cc.min()), int(cc.max()) + 1)[0]
            tv = team[rr - rr.min(), cc - cc.min()].astype(np.float32)
            ours = ndimage.map_coordinates(cube, A["q"].T, order=1, mode="nearest")
            ok = tv > 0
            rs.append(float(np.corrcoef(ours[ok], tv[ok])[0, 1]) if ok.sum() > 100 else float("nan"))
        res[roll] = rs
        if sum(not (r >= R_MIN) for r in rs) > len(rs) / 2:
            fallback = True
        print(roll, [round(r, 4) for r in rs], flush=True)
    th = {"trial_r": res, "r_min": R_FALLBACK if fallback else R_MIN, "fallback": fallback}
    (out / "threshold.json").write_text(json.dumps(th, indent=1))
    print(th)


def cmd_summary(a):
    out = Path(a.out)
    tot = {"cubes": 0, "rolls": 0, "tiles": 0, "lab": 0, "ink": 0, "noink": 0, "per_roll": {}}
    for d in sorted((out / "export").iterdir()):
        recs = [json.loads(l) for l in open(d / "walk.jsonl")]
        k = [r for r in recs if r.get("kept")]
        pr = {"kept": len(k), "walked": len(recs), "rejects": {}, "tiles": sum(r.get("n_tiles", 0) for r in k),
              "lab": sum(r.get("n_lab", 0) for r in k), "ink": sum(r.get("n_ink", 0) for r in k)}
        for r in recs:
            if "reject" in r:
                pr["rejects"][r["reject"]] = pr["rejects"].get(r["reject"], 0) + 1
        tot["per_roll"][d.name] = pr
        tot["cubes"] += len(k)
        tot["rolls"] += 1 if k else 0
        tot["tiles"] += pr["tiles"]
        tot["lab"] += pr["lab"]
        tot["ink"] += pr["ink"]
    tot["noink"] = tot["lab"] - tot["ink"]
    tot["stop_b_pass"] = tot["cubes"] >= 100 and tot["rolls"] >= 5 and tot["ink"] >= 1e5 and tot["noink"] >= 1e5
    (out / "summary_b.json").write_text(json.dumps(tot, indent=1))
    print(json.dumps(tot, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["segments", "candidates", "trial", "export", "summary"])
    ap.add_argument("out")
    ap.add_argument("--labels")
    ap.add_argument("--manifest")
    ap.add_argument("--ericnyt")
    ap.add_argument("--umbilicus")
    ap.add_argument("--cache", default="idee2_cache")
    ap.add_argument("--roll")
    ap.add_argument("--max-cubes", type=int, default=0)
    a = ap.parse_args()
    if a.ericnyt:
        sys.path.insert(0, str(Path(a.ericnyt) / "src"))
    {"segments": cmd_segments, "candidates": cmd_candidates, "trial": cmd_trial, "export": cmd_export,
     "summary": cmd_summary}[a.cmd](a)
