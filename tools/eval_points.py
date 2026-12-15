"""Score stos checkpoints at labelled 3D points (point AUC and band-max AUC over normal offsets -4..+4).

The window-and-blend loop is stos.infer.infer_surface (ScrollPrize/villa), taking points instead of a tifxyz:
windows of SIDE voxels on a STEP lattice, every covering window blended with a 3D Gaussian (sigma = SIDE/8) in
logit space, a window scores a point only if the voxel nearest to it is inside the scan mask (8x8 tiles).

Point sets are .npz files with zyx (N,3) level-0 voxels, normal (N,3) unit vectors or zeros, label (N,) 0/1,
group (N,) int (segment / sheet id for macro averages).
Needs the stos package (vesuvius.ink_detection.stos) importable, e.g. tools/stos_minipkg.py.
"""
from __future__ import annotations

import argparse, json, math, time, hashlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import torch

from vesuvius.ink_detection.stos.model import load_checkpoint, sample_field, ink_logits
from vesuvius.ink_detection.stos.data import normalize_raw_ct
from vesuvius.ink_detection.stos.infer import _read_aligned_windows

OFFSETS = np.arange(-4, 5, dtype=np.float64)


class HttpVolume:
    """Uncompressed Zarr v2 level read over HTTPS with an in-memory chunk LRU (missing chunks = 0, like the bucket)."""

    def __init__(self, url: str, level: int = 0, cache_gb: float = 6.0, workers: int = 32):
        self.base = f"{url.rstrip('/')}/{level}"
        self.s = requests.Session()
        m = self.s.get(f"{self.base}/.zarray", timeout=60).json()
        assert m.get("compressor") is None and m["dtype"] in ("|u1", "<u1"), m
        self.shape = tuple(m["shape"])
        self.chunks = tuple(m["chunks"])
        self.sep = m.get("dimension_separator", ".")
        self.dtype = np.dtype(np.uint8)
        self.cache: OrderedDict = OrderedDict()
        self.max_chunks = int(cache_gb * 1e9 / np.prod(self.chunks))
        self.workers = workers
        self.fetched = 0

    def _get(self, k):
        url = f"{self.base}/{k[0]}{self.sep}{k[1]}{self.sep}{k[2]}"
        for attempt in range(6):
            try:
                r = self.s.get(url, timeout=120)
                if r.status_code == 200:
                    return k, np.frombuffer(r.content, np.uint8).reshape(self.chunks)
                if r.status_code in (403, 404):
                    return k, None
            except Exception:
                pass
            time.sleep(1 + attempt)
        raise RuntimeError(f"chunk {url} failed")

    def _ensure(self, keys):
        need = [k for k in keys if k not in self.cache]
        if need:
            with ThreadPoolExecutor(self.workers) as ex:
                for k, a in ex.map(self._get, need):
                    self.cache[k] = a
                    self.fetched += 1
        for k in keys:
            self.cache.move_to_end(k)
        while len(self.cache) > self.max_chunks:
            self.cache.popitem(last=False)

    def read(self, z0, y0, x0, z1, y1, x1, out):
        c = self.chunks
        keys = [(a, b, d) for a in range(z0 // c[0], (z1 - 1) // c[0] + 1)
                for b in range(y0 // c[1], (y1 - 1) // c[1] + 1)
                for d in range(x0 // c[2], (x1 - 1) // c[2] + 1)]
        self._ensure(keys)
        for (a, b, d) in keys:
            arr = self.cache[(a, b, d)]
            za, ya, xa = a * c[0], b * c[1], d * c[2]
            gz0, gz1 = max(z0, za), min(z1, za + c[0])
            gy0, gy1 = max(y0, ya), min(y1, ya + c[1])
            gx0, gx1 = max(x0, xa), min(x1, xa + c[2])
            dst = out[gz0 - z0:gz1 - z0, gy0 - y0:gy1 - y0, gx0 - x0:gx1 - x0]
            if arr is None:
                dst[...] = 0
            else:
                dst[...] = arr[gz0 - za:gz1 - za, gy0 - ya:gy1 - ya, gx0 - xa:gx1 - xa]

    def __getitem__(self, sel):
        (z0, z1), (y0, y1), (x0, x1) = [(s.start, s.stop) for s in sel]
        out = np.zeros((z1 - z0, y1 - y0, x1 - x0), np.uint8)
        self.read(z0, y0, x0, z1, y1, x1, out)
        return out

    def read_regions(self, regions, out):
        for (start, size), o in zip(regions, out):
            z0, y0, x0 = start
            self.read(z0, y0, x0, z0 + size[0], y0 + size[1], x0 + size[2], o)


def infer_points(model, volume, pts_P3, *, side, step, batch_size, device, amp_dtype):
    """stos.infer.infer_surface with points in place of the tifxyz grid; returns prob (P,) with nan where unseen."""
    stride = model.config.field_stride
    reach = float(side - stride)
    P = len(pts_P3)
    cell = np.floor(pts_P3 / step).astype(np.int64)
    rem = pts_P3 - step * cell
    max_back = int(reach) // step
    cmin, cmax = cell.min(0), cell.max(0)
    span = cmax - cmin + 1
    csy = int(span[2]) + 1
    csz = (int(span[1]) + 1) * csy

    def pack(c, o, sy, sz):
        s = c - o
        return (s[:, 0] * sz + s[:, 1] * sy + s[:, 2]).astype(np.int64)

    keys = pack(cell, cmin, csy, csz)
    order = np.argsort(keys, kind="stable")
    skeys = keys[order]
    spts = pts_P3[order]
    wmin = cmin - max_back
    wsy = int(span[2]) + max_back + 1
    wsz = (int(span[1]) + max_back + 1) * wsy
    back = range(-max_back, 1)
    parts = []
    for dz in back:
        okz = rem[:, 0] <= reach + dz * step
        for dy in back:
            okzy = okz & (rem[:, 1] <= reach + dy * step)
            for dx in back:
                ok = okzy & (rem[:, 2] <= reach + dx * step)
                if ok.any():
                    parts.append(np.unique(pack(cell[ok] + [dz, dy, dx], wmin, wsy, wsz)))
    uk = np.unique(np.concatenate(parts))
    wz = uk // wsz
    wr = uk - wz * wsz
    wy = wr // wsy
    wx = wr - wy * wsy
    wins = np.stack([wz, wy, wx], 1) + wmin
    fwd = np.array([[a, b, c] for a in range(max_back + 1) for b in range(max_back + 1) for c in range(max_back + 1)])
    total = np.zeros(P)
    weight = np.zeros(P)
    sigma = side / 8.0
    half = (side - 1) / 2.0
    nan_fallbacks = 0
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(wins), batch_size):
            bw = wins[i:i + batch_size]
            B = len(bw)
            origins = [(int(w[0] * step), int(w[1] * step), int(w[2] * step)) for w in bw]
            raw, valid = _read_aligned_windows(volume, origins, side, device)
            if not valid.any():
                continue
            ct = torch.where(valid, normalize_raw_ct(raw), 0.0)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                field = model(ct, valid)
            field = field.float()
            if not torch.isfinite(field).all():
                nan_fallbacks += 1
                field = model(ct, valid).float()
            cand = bw[:, None, :] + fwd[None]
            inb = ((cand >= cmin) & (cand <= cmax)).all(2)
            flat = np.flatnonzero(inb.ravel())
            left = np.zeros(B * len(fwd), np.int64)
            right = np.zeros(B * len(fwd), np.int64)
            if len(flat):
                qk = pack(cand.reshape(-1, 3)[flat], cmin, csy, csz)
                left[flat] = np.searchsorted(skeys, qk, side="left")
                right[flat] = np.searchsorted(skeys, qk, side="right")
            left = left.reshape(B, -1)
            right = right.reshape(B, -1)
            for k in range(B):
                sl = [np.arange(a, b) for a, b in zip(left[k], right[k]) if b > a]
                if not sl:
                    continue
                pos = np.concatenate(sl)
                org = np.array(origins[k], float)
                vox = spts[pos] - org
                inside = ((vox >= 0) & (vox <= reach)).all(1)
                if not inside.any():
                    continue
                pos = pos[inside]
                v32 = vox[inside].astype(np.float32)
                vt = torch.from_numpy(v32).to(device)
                near = torch.floor(vt + 0.5).long().clamp(0, side - 1)
                seen = valid[k, near[:, 0], near[:, 1], near[:, 2]]
                if not seen.any():
                    continue
                sn = seen.cpu().numpy()
                idx = order[pos[sn]]
                feat = sample_field(field[k], vt[seen], stride)
                lg = ink_logits(model.ink, feat).cpu().numpy().astype(np.float64)
                g = np.exp(-((v32[sn].astype(np.float64) - half) ** 2) / (2 * sigma ** 2)).prod(-1)
                total[idx] += g * lg
                weight[idx] += g
    out = np.full(P, np.nan, np.float32)
    s = weight > 0
    out[s] = (total[s] / weight[s]).astype(np.float32)  # logits
    return out, {"windows": int(len(wins)), "seconds": round(time.time() - t0, 1), "nan_fallbacks": nan_fallbacks}


def roc_auc(y, s):
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, np.float64)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ss = s[order]
    i = 0
    r = np.arange(1, len(s) + 1, dtype=np.float64)
    # average ranks for ties
    _, first, counts = np.unique(ss, return_index=True, return_counts=True)
    avg = first + (counts + 1) / 2.0
    ranks[order] = np.repeat(avg, counts)
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", nargs="+", required=True, help="name=path.npz=volume_url")
    ap.add_argument("--checkpoints", nargs="+", required=True, help="name=path.pt")
    ap.add_argument("--side", type=int, default=256)
    ap.add_argument("--step", type=int, default=None, help="default side/2")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--amp", choices=("fp16", "bf16", "none"), default="fp16")
    ap.add_argument("--cache-gb", type=float, default=6.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = {"fp16": torch.float16, "bf16": torch.bfloat16, "none": None}[a.amp] if dev.type == "cuda" else None
    step = a.step or a.side // 2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results = {"side": a.side, "step": step, "amp": a.amp, "device": str(dev), "sets": {}}
    for spec in a.points:
        name, path, url = spec.split("=", 2)
        d = np.load(path)
        zyx, nrm, lab, grp = d["zyx"].astype(np.float64), d["normal"].astype(np.float64), d["label"], d["group"]
        band = (zyx[None] + OFFSETS[:, None, None] * nrm[None]).reshape(-1, 3)
        vol = HttpVolume(url, 0, cache_gb=a.cache_gb)
        rs = {"n_points": int(len(zyx)), "n_ink": int(lab.sum()), "models": {}}
        for cs in a.checkpoints:
            mname, cpath = cs.split("=", 1)
            model, _ = load_checkpoint(cpath, weights="teacher", device=dev)
            model.eval()
            lg, info = infer_points(model, vol, band, side=a.side, step=step, batch_size=a.batch_size, device=dev, amp_dtype=amp)
            L = lg.reshape(len(OFFSETS), -1)
            ok = np.isfinite(L).all(0)
            point = L[4]
            bmax = np.where(ok, np.nanmax(np.where(np.isfinite(L), L, -np.inf), 0), np.nan)
            per = {}
            for g in np.unique(grp):
                m = ok & (grp == g)
                per[int(g)] = {"point_auc": roc_auc(lab[m], point[m]), "band_max_auc": roc_auc(lab[m], bmax[m]), "n": int(m.sum())}
            macro_pt = float(np.nanmean([v["point_auc"] for v in per.values()]))
            macro_bm = float(np.nanmean([v["band_max_auc"] for v in per.values()]))
            rs["models"][mname] = {"macro_point_auc": macro_pt, "macro_band_max_auc": macro_bm, "groups": per,
                                   "scored": int(ok.sum()), **info, "chunks_fetched": vol.fetched}
            np.savez_compressed(out / f"{name}__{mname}.npz", logits=L.astype(np.float16), ok=ok, label=lab, group=grp, zyx=zyx.astype(np.float32))
            print(name, mname, json.dumps(rs["models"][mname]), flush=True)
            del model
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        results["sets"][name] = rs
        json.dump(results, open(out / "results.json", "w"), indent=1)
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
