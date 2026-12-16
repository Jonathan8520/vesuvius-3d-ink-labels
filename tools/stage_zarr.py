"""Copy the chunks that stos training will read around a set of labels into a local raw Zarr.

usage: python stage_zarr.py VOLUME_URL LEVEL OUT_DIR labels1.parquet [labels2.parquet ...]
           [--scroll NAME] [--view-side 128] [--margin VOXELS] [--threads 32] [--dry-run]
       python stage_zarr.py VOLUME_URL LEVEL OUT_DIR --bbox Z0 Y0 X0 Z1 Y1 X1     (for stos.infer on a box)

The label coordinates must already be in the voxel frame of LEVEL, which is how stos reads them (it does not
rescale by `resolution`). The default margin is the one stos uses to preload a volume
(`stos.data.required_chunk_coords`): ceil(sqrt(3) * view_side * 1.4) + 8 + 2 voxels, enough for any rotated
and zoomed crop around any label point. Chunks that the bucket does not have (masked air) stay missing; stos reads
them as zeros, like the bucket. Only uncompressed Zarr v2 levels are supported (the Open Data layout).

With --bbox, it copies the chunks of a box (level voxels, end exclusive) plus a margin (default: view_side), so
that `stos.infer --volume OUT_DIR --bbox ...` can run on the local copy without villa's remote reader.
"""
import argparse
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pyarrow.parquet as pq
import requests

ZOOM_MAX = 1.4  # stos.data.ZOOM_RANGE[1]
MASK_TILE = 8  # stos.data.MASK_TILE


def stos_margin(view_side):
    return math.ceil(math.sqrt(3.0) * view_side * ZOOM_MAX) + MASK_TILE + 2


def label_cells(paths, scroll=None, cell=32):
    """Unique `cell`-voxel cells holding label points, read one row group at a time (labels can be huge)."""
    cells = set()
    n = 0
    for path in paths:
        f = pq.ParquetFile(path)
        cols = ["points_zyx"] + (["scroll"] if scroll and "scroll" in f.schema_arrow.names else [])
        for rg in range(f.num_row_groups):
            t = f.read_row_group(rg, columns=cols)
            if len(cols) == 2:
                keep = np.nonzero(t.column("scroll").to_numpy(zero_copy_only=False) == scroll)[0]
                t = t.take(keep)
            if t.num_rows == 0:
                continue
            p = t.column("points_zyx").combine_chunks().flatten().flatten().to_numpy(zero_copy_only=False)
            p = p.reshape(-1, 3)
            n += len(p)
            c = np.unique(np.floor(p / cell).astype(np.int64), axis=0)
            cells.update(map(tuple, c.tolist()))
    return cells, n


def needed_chunks(cells, cell, chunk, shape, margin):
    """Chunks within `margin` voxels of any point of any cell (a cell is a `cell`-voxel cube)."""
    grid_max = (np.asarray(shape) - 1) // np.asarray(chunk)
    keys = set()
    for c in cells:
        c = np.asarray(c)
        lo = np.floor((c * cell - margin) / chunk).astype(int)
        hi = np.floor((c * cell + cell - 1 + margin) / chunk).astype(int)
        if (hi < 0).any() or (lo > grid_max).any():
            continue
        lo, hi = np.clip(lo, 0, grid_max), np.clip(hi, 0, grid_max)
        for z in range(lo[0], hi[0] + 1):
            for y in range(lo[1], hi[1] + 1):
                for x in range(lo[2], hi[2] + 1):
                    keys.add((z, y, x))
    return keys


def bbox_chunks(bbox, chunk, shape, margin):
    """Chunks touching the box [z0, z1) x [y0, y1) x [x0, x1) grown by `margin` voxels, clipped to the volume."""
    b = np.asarray(bbox, dtype=int)
    lo = np.maximum(b[:3] - margin, 0) // np.asarray(chunk)
    hi = (np.minimum(b[3:] + margin, np.asarray(shape[:3])) - 1) // np.asarray(chunk)
    return {(z, y, x) for z in range(lo[0], hi[0] + 1) for y in range(lo[1], hi[1] + 1)
            for x in range(lo[2], hi[2] + 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("level", type=int)
    ap.add_argument("out")
    ap.add_argument("labels", nargs="*")
    ap.add_argument("--bbox", type=int, nargs=6, default=None, metavar=("Z0", "Y0", "X0", "Z1", "Y1", "X1"))
    ap.add_argument("--scroll", default=None)
    ap.add_argument("--view-side", type=int, default=128)
    ap.add_argument("--margin", type=int, default=None)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    url = a.url.rstrip("/")
    if bool(a.labels) == (a.bbox is not None):
        ap.error("give label files or --bbox, not both")
    margin = (a.view_side if a.bbox else stos_margin(a.view_side)) if a.margin is None else a.margin
    s = requests.Session()
    meta = s.get(f"{url}/{a.level}/.zarray", timeout=60).json()
    assert meta.get("compressor") is None and meta.get("zarr_format") == 2, meta
    sep = meta.get("dimension_separator", ".")
    chunk = tuple(meta["chunks"])
    if a.bbox:
        npts, keys = 0, bbox_chunks(a.bbox, chunk, meta["shape"], margin)
    else:
        cells, npts = label_cells(a.labels, a.scroll)
        keys = needed_chunks(cells, 32, chunk, meta["shape"], margin)
    nbytes = math.prod(chunk) * np.dtype(meta["dtype"]).itemsize
    print(json.dumps({"out": a.out, "points": npts, "margin": margin, "chunks": len(keys),
                      "gb_max": round(len(keys) * nbytes / 1e9, 2)}), flush=True)
    if a.dry_run:
        return
    os.makedirs(f"{a.out}/{a.level}", exist_ok=True)
    with open(f"{a.out}/{a.level}/.zarray", "w") as f:
        json.dump(meta, f)
    r = s.get(f"{url}/.zattrs", timeout=60)
    if r.status_code == 200:
        with open(f"{a.out}/.zattrs", "wb") as f:
            f.write(r.content)

    def rel(k):
        return sep.join(str(v) for v in k)

    todo = [k for k in sorted(keys) if not os.path.exists(f"{a.out}/{a.level}/{rel(k)}")]

    def get(k):
        last = None
        for attempt in range(6):
            try:
                r = s.get(f"{url}/{a.level}/{rel(k)}", timeout=120)
                if r.status_code == 200:
                    if len(r.content) != nbytes:
                        raise IOError(f"chunk {k}: {len(r.content)} bytes")
                    path = f"{a.out}/{a.level}/{rel(k)}"
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    with open(path + ".part", "wb") as f:
                        f.write(r.content)
                    os.replace(path + ".part", path)
                    return 1
                if r.status_code in (403, 404):
                    return 0
                last = f"HTTP {r.status_code}"
            except Exception as e:  # network hiccup: retry
                last = e
        raise RuntimeError(f"chunk {k} failed: {last}")

    with ThreadPoolExecutor(a.threads) as ex:
        got = sum(ex.map(get, todo))
    print(json.dumps({"out": a.out, "fetched": len(todo), "present": got}), flush=True)


if __name__ == "__main__":
    sys.exit(main())
