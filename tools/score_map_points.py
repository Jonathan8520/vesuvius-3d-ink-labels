"""Score a 2D ink map (e.g. reader-v3 run on a surface render) at the points of a point set that keeps render pixels.

usage: python score_map_points.py MAP.tif POINTS.npz OUT.npz [--ok-from EVAL.npz ...] [--name reader-v3]
                                  [--render SV.zarr]

POINTS.npz is a tools/make_eval_points.py set with rc (N, 2) render pixels and hw (1, 2) render size (0306b-w074
keeps them). MAP.tif must be the map of that same render (same H x W, pixel (r, c) = mesh grid (r, c) * scale).
Sets with several segments (0841-rc, 1447-rc) also keep win (G, 4) = r0 r1 c0 c1, the window rendered for segment
g, and rc_ok: then MAP is a pattern with {g} (e.g. r3_0841_g{g}.tif), map g must be (r1 - r0) x (c1 - c0), and a
point also needs rc_ok.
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
    ap.add_argument("--render", help="render zarr (pattern with {g} for several segments) the map was made from: its "
                                     ".zattrs window and full size must equal the point set's win / hw")
    a = ap.parse_args()
    d = np.load(a.points)
    rc = d["rc"]
    if a.render:
        wins = d["win"] if "win" in d.files else [[0, int(d["hw"][0][0]), 0, int(d["hw"][0][1])]]
        for g, w in enumerate(wins):
            r = json.load(open(f"{a.render.format(g=g)}/.zattrs"))["render"]
            assert list(map(int, r["window"])) == list(map(int, w)) and list(map(int, r["full_hw"])) == list(
                map(int, d["hw"][g])), (g, r["window"], r["full_hw"], w)
    if "win" in d.files:
        v = np.zeros(len(rc), np.float32)
        for g, (r0, r1, c0, c1) in enumerate(d["win"]):
            M = tifffile.imread(a.map.format(g=g))
            assert M.shape == (r1 - r0, c1 - c0), (g, M.shape, (r0, r1, c0, c1))
            m = d["group"] == g
            assert (rc[m, 0] >= r0).all() and (rc[m, 0] < r1).all() and (rc[m, 1] >= c0).all() and (rc[m, 1] < c1).all()
            v[m] = M[rc[m, 0] - r0, rc[m, 1] - c0]
        ok = (v > 0) & d["rc_ok"].astype(bool)
    else:
        M = tifffile.imread(a.map)
        H, W = (int(x) for x in d["hw"][0])
        assert M.shape == (H, W), (M.shape, H, W)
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
