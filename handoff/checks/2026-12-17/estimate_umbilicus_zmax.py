"""Umbilicus from CT only, with ericnyt's estimator (UmbilicusCurve.estimate_from_volume_l3 @c322b77), restricted
in z so that no CT chunk at or above Z_MAX (level-0 voxels) is ever read.

Same rule as the original: first pyramid level among 5, 4, 3, 2 that exists, 9 z slices evenly spaced between 8 % and
92 % of the allowed range, foreground = voxels >= max(18, 0.30 * 85th percentile of the non-zero voxels), centre =
median of the foreground rows and columns, size-3 median filter along z. The only change: the allowed range of
low-res slices stops at the last chunk that ends below Z_MAX at level 0 (whole chunks, since a chunk read decodes all
its slices). No model output is read. Usage:

  python estimate_umbilicus_zmax.py VOLUME_URL OUT.json [--zmax Z] [--levels 5,4,3,2] [--ericnyt PATH_TO_CLONE]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

ap = argparse.ArgumentParser()
ap.add_argument("volume")
ap.add_argument("out")
ap.add_argument("--zmax", type=int, default=None, help="level-0 z limit (exclusive); none = whole volume")
ap.add_argument("--ericnyt", default=None, help="clone of ericnyt/vesuvius-3d-recto-stos at c322b77")
ap.add_argument("--n", type=int, default=9)
ap.add_argument("--levels", default="5,4,3,2", help="pyramid levels to try, in order (ericnyt: 5,4,3,2)")
a = ap.parse_args()
if a.ericnyt:
    sys.path.insert(0, str(Path(a.ericnyt) / "src"))
from recto_stos.infer_3d_crop import VolumeSliceSource  # noqa: E402

base = a.volume.rstrip("/")
v0 = VolumeSliceSource(base, resolution=0)
Z0 = int(v0.shape[0])
zmax = Z0 if a.zmax is None else min(int(a.zmax), Z0)
low, lvl = None, None
for L in [int(t) for t in a.levels.split(",")]:
    try:
        cand = VolumeSliceSource(base, resolution=L)
        if cand.shape[0] >= 2 and cand.shape[1] >= 16 and cand.shape[2] >= 16:
            low, lvl = cand, L
            break
    except Exception:
        continue
assert low is not None, "no low-res level"
f = 1 << lvl
cz = int(low.chunks[0])
slz = int(low.shape[0])
# last low-res slice index allowed: its whole chunk must end (in level-0 z) at or below zmax
n_ok_chunks = (zmax // f) // cz            # chunks whose level-0 span [c*cz*f, (c+1)*cz*f) <= zmax
slz_ok = slz if a.zmax is None else min(slz, n_ok_chunks * cz)
assert slz_ok >= 2, "allowed range too small"
z_lo = max(0, int(round(0.08 * (slz_ok - 1))))
z_hi = min(slz_ok - 1, max(z_lo + 1, int(round(0.92 * (slz_ok - 1)))))
zi_all = np.unique(np.linspace(z_lo, z_hi, a.n, dtype=np.int64))


def read_slice(zi):
    _, sy, sx = (int(v) for v in low.shape)
    _, cy, cx = (int(v) for v in low.chunks)
    out = np.zeros((sy, sx), np.uint8)
    c, lz = zi // cz, zi % cz
    assert a.zmax is None or (c + 1) * cz * f <= zmax, "chunk would cross zmax"
    for iy in range((sy + cy - 1) // cy):
        for ix in range((sx + cx - 1) // cx):
            ch = low._get_chunk_array(c, iy, ix)
            if ch is None:
                continue
            y0, x0 = iy * cy, ix * cx
            y1, x1 = min(sy, y0 + cy), min(sx, x0 + cx)
            out[y0:y1, x0:x1] = ch[lz, : y1 - y0, : x1 - x0]
    return out


zs, ys, xs, rows = [], [], [], []
for zi in zi_all:
    sl = read_slice(int(zi))
    nz = sl > 0
    if not nz.any():
        continue
    th = max(18.0, float(np.percentile(sl[nz], 85.0)) * 0.30)
    fg = sl >= th
    if int(fg.sum()) < 32:
        fg = nz
    yy, xx = np.nonzero(fg)
    zc = (float(zi) + 0.5) * f - 0.5
    yc = (float(np.median(yy)) + 0.5) * f - 0.5
    xc = (float(np.median(xx)) + 0.5) * f - 0.5
    zs.append(zc); ys.append(yc); xs.append(xc)
    rows.append({"z_low": int(zi), "chunk_l0_z": [int(zi // cz * cz * f), int((zi // cz + 1) * cz * f)],
                 "fg_px": int(fg.sum()), "zyx_l0": [zc, yc, xc]})
ys_f, xs_f = np.asarray(ys), np.asarray(xs)
if ys_f.size >= 3:
    ys_f = ndimage.median_filter(ys_f, size=3, mode="nearest")
    xs_f = ndimage.median_filter(xs_f, size=3, mode="nearest")
out = {
    "points_zyx": [[z, y, x] for z, y, x in zip(zs, ys_f.tolist(), xs_f.tolist())],
    "metadata": {
        "volume_url": base, "volume_shape_zyx": [int(v) for v in v0.shape], "coordinate_scale": 1.0,
        "coordinate_level": 0, "low_res_level": lvl, "low_res_chunk_z": cz, "zmax_exclusive_l0": zmax,
        "max_l0_z_read": int(max(r["chunk_l0_z"][1] for r in rows)) if rows else None,
        "method": "ericnyt UmbilicusCurve.estimate_from_volume_l3 rule (c322b77), z restricted to whole low-res "
                  "chunks below zmax; CT only, no model output",
        "estimator_source": "estimated_l3_centroid_zmax", "samples": rows,
        "pr2912_exception": "Exception 1: umbilicus file supplied from outside the crop",
    },
}
Path(a.out).write_text(json.dumps(out, indent=1))
print(json.dumps({"level": lvl, "chunk_z": cz, "slz": slz, "slz_ok": slz_ok, "n": len(zs),
                  "max_l0_z_read": out["metadata"]["max_l0_z_read"], "zmax": zmax}))
