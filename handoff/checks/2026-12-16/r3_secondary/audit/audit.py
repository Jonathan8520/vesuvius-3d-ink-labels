"""Independent audit of reader-v3 secondary scores (0841, 1447). Own AUC code; no repo imports."""
import json, sys
import numpy as np
import tifffile
from scipy.spatial import cKDTree
from scipy.stats import rankdata

S = "/tmp/claude-0/s/464152736277/scratchpad"
OUT = f"{S}/audit_r3"


def auc_mw(y, s):
    """Mann-Whitney AUC with midranks (ties = 1/2)."""
    y = np.asarray(y, bool)
    s = np.asarray(s, np.float64)
    npos, nneg = int(y.sum()), int((~y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def load_model(path):
    d = np.load(path)
    L = d["logits"].astype(np.float32)
    bm = np.where(np.isfinite(L), L, -np.inf).max(0)
    return dict(point=L[4], bm=bm, ok=d["ok"].astype(bool), label=d["label"].astype(bool), group=d["group"],
                zyx=d["zyx"], L=L)


res = {}
for s in ("0841", "1447"):
    P = np.load(f"{S}/sec/pts_{s}_rc.npz")
    M = {"v8b": load_model(f"{S}/k1b/train_1b/eval_secondary/{s}__v8b.npz"),
         "r3s": load_model(f"{S}/k1b/train_1b/eval_secondary/{s}__r3s.npz"),
         "rv3": load_model(f"{S}/k1b/train_1b/reader_v3_secondary/{s}__reader-v3.npz")}
    lab = P["label"].astype(bool); grp = P["group"]; rc = P["rc"]; win = P["win"]
    for k, m in M.items():
        assert (m["label"] == lab).all() and (m["group"] == grp).all() and np.array_equal(m["zyx"], P["zyx"]), k
    # reader-v3: are the 9 rows identical?
    L = M["rv3"]["L"]
    assert (L == L[4][None]).all()
    keep = M["v8b"]["ok"] & M["r3s"]["ok"] & M["rv3"]["ok"]
    R = {"n": int(len(lab)), "keep": int(keep.sum()), "ok_each": {k: int(m["ok"].sum()) for k, m in M.items()},
         "rc_ok": int(P["rc_ok"].sum())}
    # (1) macro AUC over groups, band-max (for rv3, bm == point == map value)
    groups = np.unique(grp)
    per = {k: {} for k in M}
    for k, m in M.items():
        for g in groups:
            mm = keep & (grp == g)
            per[k][int(g)] = auc_mw(lab[mm], m["bm"][mm])
    R["auc_bm_per_group"] = per
    R["macro_bm"] = {k: float(np.mean(list(v.values()))) for k, v in per.items()}
    # also point AUC and own-ok
    R["macro_point"] = {k: float(np.mean([auc_mw(lab[keep & (grp == g)], m["point"][keep & (grp == g)]) for g in groups]))
                        for k, m in M.items()}
    R["macro_bm_ownok"] = {k: float(np.mean([auc_mw(lab[m["ok"] & (grp == g)], m["bm"][m["ok"] & (grp == g)]) for g in groups]))
                           for k, m in M.items()}
    # dropped points
    drop = ~keep
    R["dropped"] = {"n": int(drop.sum()), "ink": int(lab[drop].sum()),
                    "by_group": {int(g): int((drop & (grp == g)).sum()) for g in groups},
                    "rc_ok_false": int((~P["rc_ok"]).sum())}
    # (2) alignment: map at rc - (r0, c0) vs stored score; window shapes
    rng = np.random.default_rng(12345)
    align = {}
    maps = {}
    for g in groups:
        r0, r1, c0, c1 = (int(x) for x in win[g])
        Mp = tifffile.imread(f"{S}/sec/r3_{s}_g{g}.tif")
        maps[int(g)] = Mp
        za = json.load(open(f"{S}/sec/sv_{s}_g{g}.zarr/.zattrs"))["render"]
        zarr_shape = json.load(open(f"{S}/sec/sv_{s}_g{g}.zarr/0/.zarray"))["shape"]
        m = np.where(grp == g)[0]
        smp = rng.choice(m, size=min(2000, len(m)), replace=False)
        v = Mp[rc[smp, 0] - r0, rc[smp, 1] - c0].astype(np.float32)
        stored = M["rv3"]["point"][smp]
        inside = ((rc[m, 0] >= r0) & (rc[m, 0] < r1) & (rc[m, 1] >= c0) & (rc[m, 1] < c1)).all()
        # distance of points to window edge
        edge = np.minimum.reduce([rc[m, 0] - r0, r1 - 1 - rc[m, 0], rc[m, 1] - c0, c1 - 1 - rc[m, 1]])
        align[int(g)] = {"map_shape": list(Mp.shape), "map_dtype": str(Mp.dtype), "win_hw": [r1 - r0, c1 - c0],
                         "zarr_shape": zarr_shape, "zattrs_window": za["window"], "win": [r0, r1, c0, c1],
                         "full_hw_zattrs": za["full_hw"], "full_hw_pts": [int(x) for x in P["hw"][g]],
                         "all_inside": bool(inside), "sample": int(len(smp)),
                         "sample_equal": int((v == stored).sum()),
                         "sample_max_absdiff": float(np.abs(v - stored).max()),
                         "edge_dist_min": int(edge.min()), "edge_dist_median": float(np.median(edge)),
                         "map_zero_frac": float((Mp == 0).mean()),
                         "map_mean": float(Mp.mean()), "pts_unique_rc": int(len(np.unique(rc[m], axis=0))),
                         "pts": int(len(m))}
        # full check on all points of the group
        vall = Mp[rc[m, 0] - r0, rc[m, 1] - c0].astype(np.float32)
        align[int(g)]["all_equal_where_ok"] = bool((vall[M["rv3"]["ok"][m]] == M["rv3"]["point"][m][M["rv3"]["ok"][m]]).all())
        align[int(g)]["map_zero_at_points"] = int((vall == 0).sum())
        # transposed / flipped alternatives (sanity: the AUC should drop)
        alt = {}
        mk = keep[m]
        yl = lab[m][mk]
        rr, cc = rc[m, 0] - r0, rc[m, 1] - c0
        H, W = Mp.shape
        alt["as_is"] = auc_mw(yl, Mp[rr, cc][mk])
        alt["flip_rows"] = auc_mw(yl, Mp[H - 1 - rr, cc][mk])
        alt["flip_cols"] = auc_mw(yl, Mp[rr, W - 1 - cc][mk])
        align[int(g)]["auc_alt_orientation"] = alt
    R["align"] = align
    # pixel size check: 3D distance between points vs rc distance (same group, nearest neighbour in rc)
    pix = {}
    for g in groups:
        m = np.where(grp == g)[0]
        t = cKDTree(rc[m].astype(float))
        d, i = t.query(rc[m].astype(float), k=2)
        j = i[:, 1]; dd = d[:, 1]
        ok = dd > 0
        d3 = np.linalg.norm(P["zyx"][m][ok] - P["zyx"][m][j[ok]], axis=1)
        pix[int(g)] = {"median_rc_nn": float(np.median(dd[ok])), "median_vox_per_px": float(np.median(d3 / dd[ok])),
                       "frac_shared_pixel": float((dd == 0).mean())}
    R["pixel"] = pix
    # (3) local negatives: distance of no-ink to nearest ink, same group, rc space
    dist = np.full(len(lab), np.nan)
    for g in groups:
        m = (grp == g)
        ink = np.where(m & lab)[0]; neg = np.where(m & ~lab)[0]
        t = cKDTree(rc[ink].astype(float))
        d, _ = t.query(rc[neg].astype(float))
        dist[neg] = d
    np.save(f"{OUT}/dist_{s}.npy", dist)
    qs = [0, 1, 2, 4, 8, 16, 32, 64, 128, 256]
    distr = {}
    for g in groups:
        dn = dist[(grp == g) & ~lab & keep]
        distr[int(g)] = {"n_neg": int(len(dn)), "quantiles_px": {str(q): float(np.percentile(dn, q)) for q in (5, 25, 50, 75, 95)},
                         "frac_le": {str(r): float((dn <= r).mean()) for r in (2, 4, 8, 16, 32, 64, 128)}}
    R["neg_dist"] = distr
    loc = {}
    for Rr in (2, 4, 8, 16, 32, 64, 128):
        row = {}
        for k, m in M.items():
            vals = []; ns = []
            for g in groups:
                gm = keep & (grp == g)
                sel = gm & (lab | (dist <= Rr))
                vals.append(auc_mw(lab[sel], m["bm"][sel]))
                ns.append(int((sel & ~lab).sum()))
            row[k] = {"macro": float(np.nanmean(vals)), "per_group": vals}
        row["n_neg_per_group"] = ns
        loc[f"le{Rr}"] = row
        # far negatives (complement)
        row2 = {}
        for k, m in M.items():
            vals = []; ns = []
            for g in groups:
                gm = keep & (grp == g)
                sel = gm & (lab | (dist > Rr))
                vals.append(auc_mw(lab[sel], m["bm"][sel]))
                ns.append(int((sel & ~lab).sum()))
            row2[k] = {"macro": float(np.nanmean(vals)), "per_group": vals}
        row2["n_neg_per_group"] = ns
        loc[f"gt{Rr}"] = row2
    R["local"] = loc
    res[s] = R
    np.save(f"{OUT}/keep_{s}.npy", keep)

json.dump(res, open(f"{OUT}/audit.json", "w"), indent=1)
print(json.dumps(res, indent=1))
