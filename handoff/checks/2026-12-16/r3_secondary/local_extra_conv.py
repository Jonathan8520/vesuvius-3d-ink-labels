# same as local_extra.py, memory-light: region oracle by FFT convolution with an annulus (32 < d <= 96 px)
import sys, numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from scipy.signal import fftconvolve
S = sys.argv[1]; OUT = sys.argv[2]; sets = sys.argv[3:]
def auc(y, x):
    r = rankdata(x); n1 = int(y.sum()); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
yy, xx = np.mgrid[-96:97, -96:97]; d = np.hypot(yy, xx); K = ((d > 32) & (d <= 96)).astype(np.float32)
for s in sets:
    R = 8 if s == "0841" else 4
    P = np.load(f"{S}/sec/pts_{s}_rc.npz")
    files = {"v8b": f"{S}/k1b/train_1b/eval_secondary/{s}__v8b.npz", "r3s": f"{S}/k1b/train_1b/eval_secondary/{s}__r3s.npz",
             "r3": f"{S}/k1b/train_1b/reader_v3_secondary/{s}__reader-v3.npz"}
    Z = {k: dict(np.load(f)) for k, f in files.items()}
    ok = P["rc_ok"].copy()
    for z in Z.values(): ok &= z["ok"]
    lab = P["label"] == 1; grp = P["group"]; rc = P["rc"]
    sc = {k: z["logits"].astype(np.float32).max(0) for k, z in Z.items()}
    orc = np.zeros(len(lab)); local = np.zeros(len(lab), bool); band = {k: [] for k in sc}; o_all, o_loc = [], []
    for g in np.unique(grp):
        sel = np.where(ok & (grp == g))[0]
        r0, c0 = rc[sel].min(0) - 100; r1, c1 = rc[sel].max(0) + 100
        Lm = np.zeros((r1 - r0, c1 - c0), np.float32); Im = np.zeros_like(Lm)
        Lm[rc[sel, 0] - r0, rc[sel, 1] - c0] = 1; Im[rc[sel, 0] - r0, rc[sel, 1] - c0] = lab[sel]
        nL = fftconvolve(Lm, K, mode="same"); nI = fftconvolve(Im, K, mode="same")
        v = nI[rc[sel, 0] - r0, rc[sel, 1] - c0] / np.maximum(nL[rc[sel, 0] - r0, rc[sel, 1] - c0], 0.5)
        orc[sel] = np.round(v, 6)
        ink = sel[lab[sel]]; neg = sel[~lab[sel]]
        dn, _ = cKDTree(rc[ink]).query(rc[neg]); di, _ = cKDTree(rc[neg]).query(rc[ink])
        local[ink] = True; local[neg[dn <= R]] = True
        bsel = np.concatenate([ink[di <= 8], neg[dn <= 8]])
        for k in sc: band[k].append(auc(lab[bsel], sc[k][bsel]))
        lsel = sel[local[sel]]
        o_all.append(auc(lab[sel], orc[sel])); o_loc.append(auc(lab[lsel], orc[lsel]))
    print(s, "region oracle 32-96 px: all", round(100 * np.mean(o_all), 1), "local negatives", round(100 * np.mean(o_loc), 1))
    print(s, "edge band 8 px:", {k: round(100 * float(np.mean(v)), 1) for k, v in band.items()})
    for k, z in Z.items():
        z2 = dict(z); z2["ok"] = z["ok"] & local
        np.savez(f"{OUT}/{s}_local__{k}.npz", **z2)
