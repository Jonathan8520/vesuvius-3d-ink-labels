"""Score a mesh-free bridge (ericnyt/vesuvius-3d-recto-stos @c322b77) at labelled 3D points, in the format of
tools/eval_points.py, so that tools/compare_models.py can pair it with any other model on the same points.

The bridge runs only inside global-grid cubes (CROP^3, stride STRIDE) that contain a query, exactly like
`score_pooled_queries_via_cube_fn` of ericnyt's scripts/run_pr2877_exact_benchmark.py (same cube list, same tent
weights toward the cube interior, trilinear read of the cube's probability volume): no mesh is read by the bridge.
Queries are each point moved along its normal by -P..+P voxels; `logits` keeps offsets -4..+4 (band-max as in
Lift9 and PR #2877), `profile` keeps all 2P+1 offsets (idea 3: slab thickness and shifted mesh). Values are the
bridge's probabilities (rank-equivalent to logits for AUC).

Fixed bridge settings (rule 1 of handoff/idee2_liste.md): foliation step 4.0, axes auto, NMS radius 1.5 (default),
depth offset 0, leaf batch 16, horizontal-flip TTA on (the bridge turns it on by itself only on CUDA), no 3D model,
no surface map, no CT table. On CUDA, FP16=1 swaps the bridge's bf16 autocast for fp16 (T4).

  python eval_bridge_points.py PTS.npz OUT_DIR --name SET --arm ARM --reader R --volume URL --voxel-um UM
         --umbilicus U.json --ericnyt CLONE --sha256 HEX [--zmax Z] [--shard i/n] [--profile 10] [--device cpu]
  python eval_bridge_points.py --merge OUT_DIR --name SET --arm ARM PTS.npz      (sum the shards, write SET__ARM.npz)

R is argus-v3 or reader-v3 (fetched to the loader's cache path) or a local .pth in the same layout.
--zmax is required (16198 for PHerc1447, the volume height otherwise): the run is refused before any read if the
last chunk read in z would reach it. --dump-cubes K writes the probability map of the K first cubes of the shard
(prob_dhw, for the identity check of rule 6), without changing any computation.
--sha256 is required and checked on the weights file before it is loaded.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def queries(d, P):
    zyx = d["zyx"].astype(np.float64)
    n = d["normal"].astype(np.float64)
    has_n = np.linalg.norm(n, axis=1) > 0.5
    offs = np.arange(-P, P + 1, dtype=np.float64)
    q = zyx[None, :, :] + offs[:, None, None] * n[None, :, :]          # (O, N, 3)
    return q, has_n, offs


def cube_list(q, shape, crop, stride, tile_starts):
    """ericnyt's active-cube enumeration (same bounds, margins and global grid)."""
    vol_d, vol_h, vol_w = shape
    q_min = np.floor(q.min(axis=0)).astype(np.int64)
    q_max = np.ceil(q.max(axis=0)).astype(np.int64)
    lo = [max(0, int(q_min[i]) - 8) for i in range(3)]
    hi = [min(shape[i], int(q_max[i]) + 9) for i in range(3)]
    zs = tile_starts(lo[0], hi[0], crop, stride, global_grid=True, volume_stop=vol_d)
    ys = tile_starts(lo[1], hi[1], crop, stride, global_grid=True, volume_stop=vol_h)
    xs = tile_starts(lo[2], hi[2], crop, stride, global_grid=True, volume_stop=vol_w)
    out = []
    for z0 in zs:
        mz = (q[:, 0] >= z0) & (q[:, 0] < min(vol_d, z0 + crop))
        if not mz.any():
            continue
        for y0 in ys:
            mzy = mz & (q[:, 1] >= y0) & (q[:, 1] < min(vol_h, y0 + crop))
            if not mzy.any():
                continue
            for x0 in xs:
                m = mzy & (q[:, 2] >= x0) & (q[:, 2] < min(vol_w, x0 + crop))
                idx = np.flatnonzero(m)
                if len(idx):
                    out.append((int(z0), int(y0), int(x0), idx))
    return out


def run(a):
    sys.path.insert(0, str(Path(a.ericnyt).resolve() / "src"))
    import torch
    from scipy import ndimage
    from recto_stos import bridge_distill_3d as bd3
    from recto_stos.crop_recto_bridge import UmbilicusCurve, load_whitelisted_25d_reader
    from recto_stos.infer_3d_crop import VolumeSliceSource, tile_starts

    if a.fp16:
        _ac = torch.autocast

        def _autocast_fp16(*x, **k):
            if k.get("dtype") is torch.bfloat16:
                k["dtype"] = torch.float16
            return _ac(*x, **k)
        torch.autocast = _autocast_fp16
    if a.threads:
        torch.set_num_threads(a.threads)
    d = np.load(a.points)
    q3, has_n, offs = queries(d, a.profile)
    O, N = q3.shape[:2]
    q = q3[:, has_n].reshape(-1, 3)                       # only points with a normal are queried
    cache = Path(a.cache_dir)
    # weights: fetched (if a whitelisted id) to the loader's own cache path, sha256 checked BEFORE loading
    from recto_stos.crop_recto_bridge import WHITELISTED_READER_MODELS
    if not a.sha256:
        raise SystemExit("--sha256 is required (rule 1: weights checked before any loading)")
    if a.zmax is None:
        raise SystemExit("--zmax is required (16198 for PHerc1447, the volume height otherwise)")
    if a.reader in WHITELISTED_READER_MODELS:
        spec = WHITELISTED_READER_MODELS[a.reader]
        wpath = cache / "reader_weights" / f"{spec['model_id']}.pth"
        if not wpath.is_file() or wpath.stat().st_size == 0:
            import urllib.request
            wpath.parent.mkdir(parents=True, exist_ok=True)
            req = urllib.request.Request(spec["url"], headers={"User-Agent": "recto-stos/0.1"})
            with urllib.request.urlopen(req, timeout=240.0) as resp:
                wpath.write_bytes(resp.read())
    else:
        wpath = Path(a.reader)
    wsha = sha256(wpath)
    if wsha != a.sha256:
        raise SystemExit(f"weights sha256 {wsha} != expected {a.sha256}")
    reader, meta = load_whitelisted_25d_reader(a.reader if a.reader in WHITELISTED_READER_MODELS else wpath,
                                               cache_dir=cache / "reader_weights", device=a.device)
    assert Path(meta["source"]).resolve() == wpath.resolve(), "loader read another file"
    umb = UmbilicusCurve.load(a.umbilicus)
    vol = VolumeSliceSource(a.volume, cache_dir=cache / ("zarr_" + hashlib.sha1(a.volume.encode()).hexdigest()[:12]))
    shape = tuple(int(v) for v in vol.shape)
    cubes = cube_list(q, shape, a.crop, a.stride, tile_starts)
    cz = int(vol.chunks[0])
    max_z_read = max(-(-min(shape[0], z0 + a.crop) // cz) * cz for z0, _, _, _ in cubes)   # end of last chunk read
    print(f"[{a.name}] {len(cubes)} active cubes, max level-0 z read {max_z_read}", flush=True)
    if a.zmax is not None and max_z_read > a.zmax:
        raise SystemExit(f"a cube would read z up to {max_z_read} > zmax {a.zmax}: refused")
    si, sn = (int(v) for v in a.shard.split("/"))
    mine_idx = [k for k in range(len(cubes)) if k % sn == si]
    if a.max_cubes:
        mine_idx = mine_idx[:a.max_cubes]   # checks only (rule 6, tool check 2): never used for scores
    mine = [cubes[k] for k in mine_idx]
    infer = functools.partial(
        bd3.infer_multiaxis_poisson_crop_bridge_3d, voxel_um=a.voxel_um, umbilicus=umb, reader_models=[reader],
        foliation_step_vox=4.0, foliation_axes="auto", depth_offsets=(0.0,), leaf_batch_size=16,
        tta_flips=bool(a.tta), device=a.device, stos_models=None, surface_m7_prob_dhw=None, cdf_lut_256=None)
    assert infer.keywords["stos_models"] is None, "rule 1: never a 3D model"
    num = np.zeros(len(q), np.float64)
    den = np.zeros(len(q), np.float64)
    secs = []
    t0 = time.time()
    for ci, (z0, y0, x0, idx) in enumerate(mine, 1):
        tc = time.time()
        rf = Path(a.resume_dir) / f"{a.name}__{a.arm}__{z0}_{y0}_{x0}.npy" if a.resume_dir else None
        if rf is not None and rf.exists():   # resume: this cube's sampled values, kept bit for bit
            v, w = np.load(rf)
            num[idx] += w * v
            den[idx] += w
            continue
        z1, y1, x1 = min(shape[0], z0 + a.crop), min(shape[1], y0 + a.crop), min(shape[2], x0 + a.crop)
        cube = np.asarray(vol.read_padded_cube(z0, y0, x0, a.crop)[: z1 - z0, : y1 - y0, : x1 - x0], np.uint8)
        sd, sh, sw = cube.shape
        lz = np.clip(q[idx, 0] - z0, 0.0, max(0, sd - 1))
        ly = np.clip(q[idx, 1] - y0, 0.0, max(0, sh - 1))
        lx = np.clip(q[idx, 2] - x0, 0.0, max(0, sw - 1))
        w = (np.minimum(lz + 1.0, sd - lz) / max(1.0, 0.5 * sd) * np.minimum(ly + 1.0, sh - ly) / max(1.0, 0.5 * sh)
             * np.minimum(lx + 1.0, sw - lx) / max(1.0, 0.5 * sw))
        w = np.clip(w, 1e-3, 1.0)
        with torch.no_grad():
            res = infer(cube, crop_origin_zyx=(z0, y0, x0))
        if ci <= a.dump_cubes:
            Path(a.out_dir).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(Path(a.out_dir) / f"{a.name}__{a.arm}__cube_{z0}_{y0}_{x0}.npz",
                                prob_dhw=res.prob_dhw, origin=np.array([z0, y0, x0]))
        v = ndimage.map_coordinates(res.prob_dhw, np.vstack([lz, ly, lx]), order=1, mode="nearest")
        num[idx] += w * v.astype(np.float64)
        den[idx] += w
        if rf is not None:
            rf.parent.mkdir(parents=True, exist_ok=True)
            np.save(rf.with_suffix(".tmp.npy"), np.stack([v.astype(np.float64), w]))
            rf.with_suffix(".tmp.npy").rename(rf)
        secs.append(time.time() - tc)
        if ci % 5 == 0 or ci == len(mine):
            print(f"[{a.name}/{a.arm} shard {a.shard}] cube {ci}/{len(mine)} mean {np.mean(secs):.1f}s "
                  f"eta {np.mean(secs) * (len(mine) - ci) / 60:.0f} min", flush=True)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    info = {"points": str(a.points), "points_sha256": sha256(a.points), "n_points": int(N),
            "n_with_normal": int(has_n.sum()), "profile": int(a.profile), "arm": a.arm, "reader": str(a.reader),
            "reader_sha256": wsha, "volume": a.volume, "voxel_um": a.voxel_um, "umbilicus": str(a.umbilicus),
            "umbilicus_sha256": sha256(a.umbilicus), "crop": a.crop, "stride": a.stride, "tta": bool(a.tta),
            "fp16": bool(a.fp16), "device": a.device, "shard": a.shard, "cubes_total": len(cubes),
            "cubes_shard": len(mine), "cube_idx": mine_idx, "max_l0_z_read": int(max_z_read), "zmax": a.zmax, "cube_sec_mean": float(np.mean(secs)) if secs else None,
            "elapsed_s": time.time() - t0, "torch": torch.__version__, "host": platform.node(),
            "ericnyt": str(a.ericnyt)}
    tag = a.shard.replace("/", "of")
    np.savez_compressed(out / f"{a.name}__{a.arm}__shard{tag}.npz", num=num, den=den)
    (out / f"{a.name}__{a.arm}__shard{tag}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


def merge(a):
    d = np.load(a.points)
    q3, has_n, offs = queries(d, a.profile)
    O, N = q3.shape[:2]
    out = Path(a.merge)
    parts = sorted(out.glob(f"{a.name}__{a.arm}__shard*.npz"))
    infos = [json.loads(p.with_suffix(".json").read_text()) for p in parts]
    assert len({i["points_sha256"] for i in infos}) == 1 and infos[0]["points_sha256"] == sha256(a.points)
    assert len({i["reader_sha256"] for i in infos}) == 1, "shards used different weights"
    # coverage: every active cube exactly once over all parts (shards of different sizes allowed, e.g. 2/3 = 2/6 + 5/6)
    tot = infos[0]["cubes_total"]
    cov = []
    for i in infos:
        si, sn = (int(v) for v in i["shard"].split("/"))
        cov += i.get("cube_idx", [k for k in range(tot) if k % sn == si])
    assert sorted(cov) == list(range(tot)), f"cubes not covered exactly once: {len(cov)} for {tot}"
    assert all(i["profile"] == a.profile for i in infos), "profile differs between run and merge"
    for k in ("tta", "fp16", "device", "umbilicus_sha256", "volume", "crop", "stride", "cubes_total", "zmax",
              "voxel_um"):
        assert len({str(i[k]) for i in infos}) == 1, k
    num = sum(np.load(p)["num"] for p in parts)
    den = sum(np.load(p)["den"] for p in parts)
    v = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
    prof = np.full((O, N), np.nan, np.float32)
    prof[:, has_n] = v.reshape(O, -1)
    c = int(np.flatnonzero(offs == 0)[0])
    L = prof[c - 4: c + 5]
    ok = has_n & np.isfinite(L).all(0)
    np.savez_compressed(out / f"{a.name}__{a.arm}.npz", logits=L.astype(np.float32), profile=prof, offsets=offs,
                        ok=ok, label=d["label"], group=d["group"], zyx=d["zyx"].astype(np.float32))
    summ = {"name": a.name, "arm": a.arm, "n": int(N), "ok": int(ok.sum()), "shards": len(parts),
            "cubes_total": infos[0]["cubes_total"], "reader_sha256": infos[0]["reader_sha256"]}
    (out / f"{a.name}__{a.arm}.json").write_text(json.dumps({"summary": summ, "shards": infos}, indent=1))
    print(json.dumps(summ))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("points")
    ap.add_argument("out_dir", nargs="?")
    ap.add_argument("--merge", default=None)
    ap.add_argument("--name", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--reader")
    ap.add_argument("--sha256", default=None)
    ap.add_argument("--volume")
    ap.add_argument("--voxel-um", type=float)
    ap.add_argument("--umbilicus")
    ap.add_argument("--ericnyt")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--profile", type=int, default=10)
    ap.add_argument("--zmax", type=int, default=None, help="refuse if any chunk read reaches this level-0 z (1447: 16198)")
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--stride", type=int, default=192)
    ap.add_argument("--tta", type=int, default=1)
    ap.add_argument("--fp16", type=int, default=int(os.environ.get("FP16", "0")))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--dump-cubes", type=int, default=0)
    ap.add_argument("--max-cubes", type=int, default=0)
    ap.add_argument("--resume-dir", default=None, help="keep each cube's sampled values to resume after a crash")
    ap.add_argument("--cache-dir", default="bridge_cache")
    a = ap.parse_args()
    merge(a) if a.merge else run(a)
