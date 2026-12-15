"""Paired block bootstrap of two models scored by tools/eval_points.py on the same point set.

usage: python compare_models.py SET__MODEL_A.npz SET__MODEL_B.npz [--boot 2000] [--block 64] [--seed 0] [--json OUT]

Only points that both models scored are used. Points are grouped into BLOCK^3-voxel blocks inside each group
(segment or sheet); a bootstrap replicate draws the blocks of each group with replacement, so nearby points, which
are not independent, move together. Both models see the same replicate. The statistic is the macro average over
groups of the AUC at the label point ("point") and of the AUC of the maximum logit over normal offsets -4..+4
("band_max"), as in Lift9's evaluator. The report gives A, B, B - A, its 95 % percentile interval and the share of
replicates with B - A <= 0 (a one-sided p-value for "B is better").
"""
import argparse
import json

import numpy as np


def load(path):
    d = np.load(path)
    L = d["logits"].astype(np.float32)
    ok = d["ok"].astype(bool)
    bm = np.where(np.isfinite(L), L, -np.inf).max(0)
    return {"point": L[4], "band_max": bm, "ok": ok, "label": d["label"].astype(bool), "group": d["group"],
            "zyx": d["zyx"]}


def tie_ranks(score):
    _, r = np.unique(score, return_inverse=True)
    return r.ravel()


def wauc(rank, pos, w, nlev):
    """Weighted ROC AUC (ties count one half) from precomputed score ranks."""
    wp = np.bincount(rank, weights=w * pos, minlength=nlev)
    wn = np.bincount(rank, weights=w * ~pos, minlength=nlev)
    below = np.cumsum(wn) - wn
    sp, sn = wp.sum(), wn.sum()
    if sp == 0 or sn == 0:
        return np.nan
    return float((wp * (below + 0.5 * wn)).sum() / (sp * sn))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--block", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    A, B = load(a.a), load(a.b)
    assert len(A["label"]) == len(B["label"]) and (A["label"] == B["label"]).all(), "not the same point set"
    assert np.allclose(A["zyx"], B["zyx"]), "not the same point set"
    keep = A["ok"] & B["ok"]
    lab, grp, zyx = A["label"][keep], A["group"][keep], A["zyx"][keep]
    groups = np.unique(grp)
    prep = []
    for g in groups:
        m = grp == g
        blk = np.floor(zyx[m] / a.block).astype(np.int64)
        _, bid = np.unique(blk, axis=0, return_inverse=True)
        bid = bid.ravel()
        ranks = {}
        for name, M in (("A", A), ("B", B)):
            for metric in ("point", "band_max"):
                r = tie_ranks(M[metric][keep][m])
                ranks[name, metric] = (r, int(r.max()) + 1)
        prep.append((lab[m], bid, int(bid.max()) + 1, ranks))
    rng = np.random.default_rng(a.seed)

    def stat(weights):
        out = {}
        for metric in ("point", "band_max"):
            for name in ("A", "B"):
                vals = [wauc(rk[name, metric][0], pos, w, rk[name, metric][1]) for (pos, _, _, rk), w in zip(prep, weights)]
                out[name, metric] = float(np.nanmean(vals))
        return out

    full = stat([np.ones(len(p[0])) for p in prep])
    boots = []
    for _ in range(a.boot):
        ws = []
        for pos, bid, nb, _ in prep:
            cnt = np.bincount(rng.integers(0, nb, nb), minlength=nb).astype(np.float64)
            ws.append(cnt[bid])
        boots.append(stat(ws))
    rep = {"a": a.a, "b": a.b, "points": int(keep.sum()), "ink": int(lab.sum()), "groups": len(groups),
           "blocks": int(sum(p[2] for p in prep)), "block": a.block, "boot": a.boot, "seed": a.seed}
    for metric in ("point", "band_max"):
        d = np.array([b["B", metric] - b["A", metric] for b in boots])
        rep[metric] = {"A": full["A", metric], "B": full["B", metric], "B_minus_A": full["B", metric] - full["A", metric],
                       "ci95": [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))],
                       "p_B_not_better": float(np.mean(d <= 0))}
    print(json.dumps(rep, indent=1))
    if a.json:
        json.dump(rep, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
