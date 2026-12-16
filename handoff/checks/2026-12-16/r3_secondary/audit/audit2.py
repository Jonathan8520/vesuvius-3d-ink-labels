"""Audit part 2: tile-stratified AUC, symmetric boundary-band AUC, shift curves (full and local), block bootstrap."""
import json
import numpy as np
import tifffile
from scipy.spatial import cKDTree
from scipy.stats import rankdata

S = "/tmp/claude-0/s/464152736277/scratchpad"
OUT = f"{S}/audit_r3"


def auc_mw(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, np.float64)
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def strat_auc(y, s, strata):
    """Pairs only within the same stratum: sum U_t / sum npos_t nneg_t."""
    y = np.asarray(y, bool)
    o = np.argsort(strata, kind="stable")
    y, s, st = y[o], np.asarray(s, np.float64)[o], strata[o]
    cut = np.flatnonzero(np.diff(st)) + 1
    U = 0.0; P = 0.0
    for a, b in zip(np.r_[0, cut], np.r_[cut, len(st)]):
        yy = y[a:b]; npos = yy.sum(); nneg = len(yy) - npos
        if npos == 0 or nneg == 0:
            continue
        r = rankdata(s[a:b])
        U += r[yy].sum() - npos * (npos + 1) / 2
        P += npos * nneg
    return float(U / P) if P else float("nan"), float(P)


def load_bm(path):
    d = np.load(path)
    L = d["logits"].astype(np.float32)
    return np.where(np.isfinite(L), L, -np.inf).max(0)


res = {}
for s in ("0841", "1447"):
    P = np.load(f"{S}/sec/pts_{s}_rc.npz")
    lab = P["label"].astype(bool); grp = P["group"]; rc = P["rc"].astype(np.int64); win = P["win"]; zyx = P["zyx"]
    keep = np.load(f"{OUT}/keep_{s}.npy")
    dist_neg = np.load(f"{OUT}/dist_{s}.npy")  # no-ink -> nearest ink
    sc = {"v8b": load_bm(f"{S}/k1b/train_1b/eval_secondary/{s}__v8b.npz"),
          "r3s": load_bm(f"{S}/k1b/train_1b/eval_secondary/{s}__r3s.npz"),
          "rv3": load_bm(f"{S}/k1b/train_1b/reader_v3_secondary/{s}__reader-v3.npz")}
    groups = [int(g) for g in np.unique(grp)]
    # distance of ink -> nearest no-ink
    dist_ink = np.full(len(lab), np.nan)
    for g in groups:
        m = grp == g
        t = cKDTree(rc[m & ~lab].astype(float))
        d, _ = t.query(rc[m & lab].astype(float))
        dist_ink[np.where(m & lab)[0]] = d
    R = {}
    R["ink_dist_quantiles"] = {g: {q: float(np.percentile(dist_ink[(grp == g) & lab], q)) for q in (5, 25, 50, 75, 95)}
                               for g in groups}
    # symmetric boundary band: ink within Rr of no-ink and no-ink within Rr of ink
    sym = {}
    for Rr in (8, 16, 32):
        row = {}
        for k, v in sc.items():
            vals = []
            for g in groups:
                gm = keep & (grp == g)
                sel = gm & ((lab & (dist_ink <= Rr)) | (~lab & (dist_neg <= Rr)))
                vals.append(auc_mw(lab[sel], v[sel]))
            row[k] = [float(np.mean(vals))] + vals
        row["n_pos_neg"] = [[int((keep & (grp == g) & lab & (dist_ink <= Rr)).sum()),
                             int((keep & (grp == g) & ~lab & (dist_neg <= Rr)).sum())] for g in groups]
        sym[f"le{Rr}"] = row
    R["symmetric_band"] = sym
    # tile-stratified AUC: pairs only within the same T x T render-pixel tile (same group)
    strat = {}
    for T in (16, 32, 64, 128, 256):
        row = {}
        for k, v in sc.items():
            vals = []; pairs = []
            for g in groups:
                gm = keep & (grp == g)
                tid = (rc[gm, 0] // T) * 100000 + rc[gm, 1] // T
                a, p = strat_auc(lab[gm], v[gm], tid)
                vals.append(a); pairs.append(p)
            row[k] = [float(np.mean(vals))] + vals
        # share of pairs kept vs all pairs
        tot = [float((keep & (grp == g) & lab).sum()) * float((keep & (grp == g) & ~lab).sum()) for g in groups]
        row["pair_frac"] = [p / t for p, t in zip(pairs, tot)]
        strat[f"T{T}"] = row
    R["tile_stratified"] = strat
    # shift curves for reader-v3: read the map at rc + shift (8 directions), average AUC over directions
    maps = {g: tifffile.imread(f"{S}/sec/r3_{s}_g{g}.tif") for g in groups}
    dirs = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    shift = {}
    for sh in (0, 1, 2, 3, 4, 6, 8, 12, 16, 32, 64, 128):
        full_d, loc_d, strat_d = [], [], []
        for dr, dc in (dirs if sh else [(0, 0)]):
            nrm = np.hypot(dr, dc) if sh else 1.0
            off_r = int(round(sh * dr / nrm)); off_c = int(round(sh * dc / nrm))
            fv, lv, sv = [], [], []
            for g in groups:
                r0, r1, c0, c1 = (int(x) for x in win[g])
                Mp = maps[g]
                gm = keep & (grp == g)
                rr = rc[gm, 0] - r0 + off_r; cc = rc[gm, 1] - c0 + off_c
                ins = (rr >= 0) & (rr < Mp.shape[0]) & (cc >= 0) & (cc < Mp.shape[1])
                v = np.full(gm.sum(), np.nan)
                v[ins] = Mp[rr[ins], cc[ins]]
                y = lab[gm]; dn = dist_neg[gm]
                fv.append(auc_mw(y[ins], v[ins]))
                sel = ins & (y | (dn <= 8 if s == "0841" else dn <= 4))
                lv.append(auc_mw(y[sel], v[sel]))
                tid = (rc[gm, 0] // 32) * 100000 + rc[gm, 1] // 32
                sv.append(strat_auc(y[ins], v[ins], tid[ins])[0])
            full_d.append(np.mean(fv)); loc_d.append(np.mean(lv)); strat_d.append(np.mean(sv))
        shift[sh] = {"full": float(np.mean(full_d)), "full_min": float(np.min(full_d)), "full_max": float(np.max(full_d)),
                     "local": float(np.mean(loc_d)), "strat32": float(np.mean(strat_d))}
    R["shift_rv3"] = shift
    # block bootstrap (64^3 zyx blocks within group) of rv3 - v8b and r3s - v8b on: full, local (le8 / le4), strat32
    rng = np.random.default_rng(0)
    Rloc = 8 if s == "0841" else 4
    prep = []
    for g in groups:
        gm = keep & (grp == g)
        _, bid = np.unique(np.floor(zyx[gm] / 64).astype(np.int64), axis=0, return_inverse=True)
        bid = bid.ravel()
        prep.append((gm, bid, int(bid.max()) + 1))

    def wauc(y, s_, w):
        r = rankdata(s_, method="dense").astype(np.int64) - 1
        nl = r.max() + 1
        wp = np.bincount(r, weights=w * y, minlength=nl); wn = np.bincount(r, weights=w * ~y, minlength=nl)
        below = np.cumsum(wn) - wn
        sp, sn = wp.sum(), wn.sum()
        return float((wp * (below + 0.5 * wn)).sum() / (sp * sn)) if sp and sn else np.nan

    def stats(ws):
        out = {}
        for k, v in sc.items():
            f, l = [], []
            for (gm, bid, nb), w in zip(prep, ws):
                y = lab[gm]; vv = v[gm]; dn = dist_neg[gm]
                f.append(wauc(y, vv, w))
                sel = y | (dn <= Rloc)
                l.append(wauc(y[sel], vv[sel], w[sel]))
            out[k] = (np.mean(f), np.mean(l))
        return out

    full = stats([np.ones(len(b)) for _, b, _ in prep])
    boots = []
    for _ in range(300):
        boots.append(stats([np.bincount(rng.integers(0, nb, nb), minlength=nb).astype(float)[bid] for _, bid, nb in prep]))
    bs = {}
    for comp in ("rv3", "r3s"):
        for j, nm in enumerate(("full", f"local_le{Rloc}")):
            d = np.array([b[comp][j] - b["v8b"][j] for b in boots])
            bs[f"{comp}-v8b_{nm}"] = {"value": float(full[comp][j] - full["v8b"][j]),
                                      "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    R["bootstrap300"] = bs
    res[s] = R

json.dump(res, open(f"{OUT}/audit2.json", "w"), indent=1)
print(json.dumps(res, indent=1))
