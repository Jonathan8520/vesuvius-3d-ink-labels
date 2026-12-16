# Second computation of the reviewer's extra numbers + bootstrap on local negatives with the project's compare_models.
# 1) region oracle: each point scored by the ink fraction of labelled points 32-96 px away (same group)
# 2) symmetric edge band: ink within R of no-ink and no-ink within R of ink, R = 8
# 3) filtered npz (ok=False outside the local-negative subset) for compare_models (64^3 blocks, 2000 draws, seed 0)
import sys, os, numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata
S = sys.argv[1]; OUT = sys.argv[2]
def auc(y, x):
    r = rankdata(x); n1 = int(y.sum()); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
for s, R in (("0841", 8), ("1447", 4)):
    P = np.load(f"{S}/sec/pts_{s}_rc.npz")
    files = {"v8b": f"{S}/k1b/train_1b/eval_secondary/{s}__v8b.npz", "r3s": f"{S}/k1b/train_1b/eval_secondary/{s}__r3s.npz",
             "r3": f"{S}/k1b/train_1b/reader_v3_secondary/{s}__reader-v3.npz"}
    Z = {k: dict(np.load(f)) for k, f in files.items()}
    ok = P["rc_ok"].copy()
    for z in Z.values(): ok &= z["ok"]
    lab = P["label"] == 1; grp = P["group"]; rc = P["rc"].astype(float)
    sc = {k: z["logits"].astype(np.float32).max(0) for k, z in Z.items()}
    oracle, band, local = [], {k: [] for k in sc}, np.zeros(len(lab), bool)
    orc = np.full(len(lab), np.nan)
    for g in np.unique(grp):
        sel = np.where(ok & (grp == g))[0]
        t = cKDTree(rc[sel])
        inn = t.query_ball_point(rc[sel], 96); inr = t.query_ball_point(rc[sel], 32)
        for i, (a, b) in enumerate(zip(inn, inr)):
            ann = np.setdiff1d(a, b)
            orc[sel[i]] = lab[sel[ann]].mean() if len(ann) else 0.0
        ink = sel[lab[sel]]; neg = sel[~lab[sel]]
        dn, _ = cKDTree(rc[ink]).query(rc[neg]); di, _ = cKDTree(rc[neg]).query(rc[ink])
        local[ink] = True; local[neg[dn <= R]] = True
        bsel = np.concatenate([ink[di <= 8], neg[dn <= 8]])
        for k in sc: band[k].append(auc(lab[bsel], sc[k][bsel]))
        oracle.append((auc(lab[sel], orc[sel]), auc(lab[local & (grp == g) & ok], orc[local & (grp == g) & ok])))
    print(s, "region oracle 32-96 px: all", round(100 * np.mean([o[0] for o in oracle]), 1),
          "local negatives", round(100 * np.mean([o[1] for o in oracle]), 1))
    print(s, "edge band 8 px:", {k: round(100 * np.mean(v), 1) for k, v in band.items()})
    for k, z in Z.items():
        z2 = dict(z); z2["ok"] = z["ok"] & local
        np.savez(f"{OUT}/{s}_local__{k}.npz", **z2)
