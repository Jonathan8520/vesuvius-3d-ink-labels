"""Rule 2 of handoff/idee2_liste.md: how far our PHerc1447 umbilicus (level 3, z < 16198) is from ericnyt's shipped
file (which uses 3 slices of the reserved top third; coordinates only, no CT), at the z of the test points.

  python compare_umbilicus_1447.py OURS.json ERICNYT.json [MESH_DIR ...]

Prints, for z in [11103, 14488]: the yx distance between the two centres (linear interpolation, as
UmbilicusCurve.center_yx), the angle between the two scroll axes, and, if tifxyz mesh folders are given (w058, w060),
the distance of their defined nodes in that z range to our centre (1st, 50th, 99th percentiles) and the change of
radial direction between the two centres (median, 99th percentile, max).
"""
import json
import sys

import numpy as np


def load(p):
    a = np.array(json.load(open(p))["points_zyx"], float)
    return a[np.argsort(a[:, 0])]


def centre(U, z):
    return np.interp(z, U[:, 0], U[:, 1]), np.interp(z, U[:, 0], U[:, 2])


def axis(U, z, dz=1.0):
    y0, x0 = centre(U, z - dz)
    y1, x1 = centre(U, z + dz)
    t = np.stack([np.full_like(z, 2 * dz), y1 - y0, x1 - x0], -1)
    return t / np.linalg.norm(t, axis=-1, keepdims=True)


ours, eric = load(sys.argv[1]), load(sys.argv[2])
z = np.linspace(11103, 14488, 400)
(ya, xa), (yb, xb) = centre(ours, z), centre(eric, z)
d = np.hypot(ya - yb, xa - xb)
ang = np.degrees(np.arccos(np.clip((axis(ours, z) * axis(eric, z)).sum(-1), -1, 1)))
print(f"centre gap (yx): {d.min():.1f} to {d.max():.1f} voxels; axis angle {ang.min():.1f} to {ang.max():.1f} deg")
if len(sys.argv) > 3:
    import tifffile
    P = []
    for m in sys.argv[3:]:
        x, y, zz = (tifffile.imread(f"{m}/{c}.tif").astype(float) for c in "xyz")
        ok = (x != -1) & (y != -1) & (zz != -1) & np.isfinite(x) & (zz >= 11103) & (zz <= 14488)
        P.append(np.stack([zz[ok], y[ok], x[ok]], -1))
    P = np.concatenate(P)
    ya, xa = centre(ours, P[:, 0])
    yb, xb = centre(eric, P[:, 0])
    ra = np.stack([ya - P[:, 1], xa - P[:, 2]], -1)
    rb = np.stack([yb - P[:, 1], xb - P[:, 2]], -1)
    r = np.linalg.norm(ra, axis=1)
    c = (ra * rb).sum(1) / (np.linalg.norm(ra, axis=1) * np.linalg.norm(rb, axis=1))
    da = np.degrees(np.arccos(np.clip(c, -1, 1)))
    print(f"nodes {len(P)}: distance to our centre p1 {np.percentile(r, 1):.0f}, median {np.median(r):.0f}, "
          f"p99 {np.percentile(r, 99):.0f}; radial direction change median {np.median(da):.1f}, "
          f"p99 {np.percentile(da, 99):.1f}, max {da.max():.1f} deg")
