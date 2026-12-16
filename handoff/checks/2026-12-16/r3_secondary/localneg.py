# second, independent check of the local-negative AUCs (own code, sklearn AUC)
import sys, numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata
def roc_auc_score(y, x):
    r = rankdata(x); n1 = int((y == 1).sum()); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
S = sys.argv[1]
for s, R in (("0841", 8), ("1447", 4)):
    P = np.load(f"{S}/sec/pts_{s}_rc.npz")
    m = {k: np.load(f) for k, f in (("v8b", f"{S}/k1b/train_1b/eval_secondary/{s}__v8b.npz"),
                                    ("r3s", f"{S}/k1b/train_1b/eval_secondary/{s}__r3s.npz"),
                                    ("r3", f"{S}/k1b/train_1b/reader_v3_secondary/{s}__reader-v3.npz"))}
    ok = P["rc_ok"].copy()
    for z in m.values(): ok &= z["ok"]
    lab, grp, rc = P["label"], P["group"], P["rc"].astype(float)
    sc = {k: z["logits"].astype(np.float32).max(0) for k, z in m.items()}
    for rad in (R, 16, 32, None):
        res = {k: [] for k in sc}
        for g in np.unique(grp):
            sel = ok & (grp == g)
            ink = sel & (lab == 1); neg = sel & (lab == 0)
            d, _ = cKDTree(rc[ink]).query(rc[neg])
            keep = ink.copy()
            idx = np.where(neg)[0][d <= rad] if rad else np.where(neg)[0]
            keep[idx] = True
            for k in sc: res[k].append(roc_auc_score(lab[keep], sc[k][keep]))
        print(s, "R<=", rad, {k: round(100 * np.mean(v), 1) for k, v in res.items()})
