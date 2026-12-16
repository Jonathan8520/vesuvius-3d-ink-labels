"""Score a 2D ink map (e.g. reader-v3 run on a surface render) at the points of a point set that keeps render pixels.

usage: python score_map_points.py MAP.tif POINTS.npz OUT.npz [--ok-from EVAL.npz ...] [--name reader-v3]

POINTS.npz is a tools/make_eval_points.py set with rc (N, 2) render pixels and hw (1, 2) render size (0306b-w074
keeps them). MAP.tif must be the map of that same render (same H x W, pixel (r, c) = mesh grid (r, c) * scale).
OUT.npz has the fields of a tools/eval_points.py output (logits (9, N) with the map value repeated on the 9 normal
offsets, so its point and band-max scores are both the map value at the pixel; ok; label; group; zyx), so
tools/compare_models.py and tools/gap_share.py can pair it with the 3D models. ok = pixel inside the render (map > 0)
and, with --ok-from, scored by every given 3D model output.
"""
import argparse
import json

import numpy as np
import tifffile


def auc(y, s):
    o = np.argsort(s, kind="mergesort")
    s, y = s[o], y[o]
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    npos, nneg = y.sum(), (~y).sum()
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg)) if npos and nneg else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("map"); ap.add_argument("points"); ap.add_argument("out")
    ap.add_argument("--ok-from", nargs="*", default=[])
    ap.add_argument("--name", default="map")
    a = ap.parse_args()
    M = tifffile.imread(a.map)
    d = np.load(a.points)
    H, W = (int(v) for v in d["hw"][0])
    assert M.shape == (H, W), (M.shape, H, W)
    rc = d["rc"]
    v = M[rc[:, 0], rc[:, 1]].astype(np.float32)
    ok = v > 0
    for f in a.ok_from:
        e = np.load(f)
        assert len(e["ok"]) == len(v) and np.allclose(e["zyx"], d["zyx"]), f"{f}: not the same point set"
        ok &= e["ok"].astype(bool)
    lab = d["label"].astype(bool)
    np.savez_compressed(a.out, logits=np.repeat(v[None], 9, 0).astype(np.float16), ok=ok, label=d["label"],
                        group=d["group"], zyx=d["zyx"])
    rep = {"name": a.name, "points": int(len(v)), "scored": int(ok.sum()), "ink": int(lab[ok].sum()),
           "groups": {int(g): auc(lab[ok & (d["group"] == g)], v[ok & (d["group"] == g)]) for g in np.unique(d["group"])}}
    rep["macro_auc"] = float(np.nanmean(list(rep["groups"].values())))
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
