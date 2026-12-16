"""Audit part 3: label-only 'region oracle' (ink fraction of labelled points in an annulus r_in..r_out px around each
point, excluding the point's own neighbourhood) -> AUC achievable from region-level information alone; plus
correlation of reader-v3 score with that region density."""
import json
import numpy as np
from scipy.signal import fftconvolve
from scipy.stats import rankdata, spearmanr

S = "/tmp/claude-0/s/464152736277/scratchpad"
OUT = f"{S}/audit_r3"


def auc_mw(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, np.float64)
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def load_bm(path):
    d = np.load(path)
    L = d["logits"].astype(np.float32)
    return np.where(np.isfinite(L), L, -np.inf).max(0)


res = {}
for s in ("0841", "1447"):
    P = np.load(f"{S}/sec/pts_{s}_rc.npz")
    lab = P["label"].astype(bool); grp = P["group"]; rc = P["rc"].astype(np.int64); win = P["win"]
    keep = np.load(f"{OUT}/keep_{s}.npy")
    dist_neg = np.load(f"{OUT}/dist_{s}.npy")
    rv3 = load_bm(f"{S}/k1b/train_1b/reader_v3_secondary/{s}__reader-v3.npz")
    v8b = load_bm(f"{S}/k1b/train_1b/eval_secondary/{s}__v8b.npz")
    groups = [int(g) for g in np.unique(grp)]
    R = {}
    for rin, rout in ((0, 16), (16, 48), (32, 96), (64, 160), (128, 256)):
        vals, vals_loc, rho = [], [], []
        for g in groups:
            r0, r1, c0, c1 = (int(x) for x in win[g])
            H, W = r1 - r0, c1 - c0
            gm = keep & (grp == g)
            I = np.zeros((H, W)); A = np.zeros((H, W))
            rr, cc = rc[gm, 0] - r0, rc[gm, 1] - c0
            np.add.at(A, (rr, cc), 1.0); np.add.at(I, (rr, cc), lab[gm].astype(float))
            y, x = np.mgrid[-rout:rout + 1, -rout:rout + 1]
            d = np.hypot(y, x)
            K = ((d <= rout) & (d > rin)).astype(float) if rin > 0 else ((d <= rout) & (d > 0)).astype(float)
            ci = fftconvolve(I, K, mode="same"); ca = fftconvolve(A, K, mode="same")
            frac = ci[rr, cc] / np.maximum(ca[rr, cc], 1e-6)
            frac[ca[rr, cc] < 0.5] = np.nan
            ok = np.isfinite(frac)
            y_ = lab[gm]
            vals.append(auc_mw(y_[ok], frac[ok]))
            sel = ok & (y_ | (dist_neg[gm] <= (8 if s == "0841" else 4)))
            vals_loc.append(auc_mw(y_[sel], frac[sel]))
            rho.append(float(spearmanr(frac[ok], rv3[gm][ok]).statistic))
            rho.append(float(spearmanr(frac[ok], v8b[gm][ok]).statistic))
        R[f"annulus_{rin}_{rout}"] = {"auc_macro": float(np.mean(vals)), "auc_per_group": vals,
                                      "auc_local_macro": float(np.mean(vals_loc)),
                                      "spearman_rv3_v8b_per_group": rho}
    res[s] = R
json.dump(res, open(f"{OUT}/audit3.json", "w"), indent=1)
print(json.dumps(res, indent=1))
