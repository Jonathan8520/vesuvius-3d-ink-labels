"""Idea 2: final analysis of the single PHerc0306B pass (rule 7 of handoff/idee2_liste.md), and its second,
independently written computation.

  python idee2_final.py final SHARD_DIR PTS_0306B.npz OUT_DIR      refuses to run unless the four arms (fige, adapte,
                                                                   temoin, argus) cover every active cube exactly once
  python idee2_final.py check DEV_DIR OUT_JSON                     the second computation on the development sets, to
                                                                   compare with handoff/idee2_data/gate_c.json
First computation: tools/compare_models.py (blocks 64^3 and 192^3, 2000 draws, seed 0), band-max AUC x 100.
Second computation (this file, own code, seed 12345, 1000 draws): AUC by sorted cumulative weights with ties at one
half, paired bootstrap of the same kind of blocks; it must agree with the first one to rounding on point estimates.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
ARMS = ("fige", "adapte", "temoin", "argus")


def band_max(z):
    L = z["logits"].astype(np.float64)
    return np.where(np.isfinite(L), L, -np.inf).max(0)


class Group:
    """one segment: points sorted by the score of each arm, for fast weighted AUC."""

    def __init__(self, sa, sb, lab, blk):
        self.lab, self.blk = lab, blk
        self.o = [np.argsort(s, kind="mergesort") for s in (sa, sb)]
        self.ends = []
        for s, o in zip((sa, sb), self.o):
            ss = s[o]
            new = np.r_[True, ss[1:] != ss[:-1]]
            self.ends.append((np.cumsum(new) - 1, int(new.sum())))

    def auc(self, k, w):
        o = self.o[k]
        tie, nt = self.ends[k]
        wl = w[o] * self.lab[o]
        wn = w[o] * ~self.lab[o]
        p = np.bincount(tie, wl, nt)
        n = np.bincount(tie, wn, nt)
        below = np.cumsum(n) - n
        return float((p * (below + 0.5 * n)).sum() / (p.sum() * n.sum()))


def second(fa, fb, block, draws=1000, seed=12345):
    a, b = np.load(fa), np.load(fb)
    assert np.array_equal(a["zyx"], b["zyx"]) and np.array_equal(a["label"], b["label"])
    ok = a["ok"].astype(bool) & b["ok"].astype(bool)
    sa, sb, lab, grp, zyx = band_max(a), band_max(b), a["label"].astype(bool), a["group"], a["zyx"]
    G = []
    for g in np.unique(grp[ok]):
        m = ok & (grp == g)
        _, blk = np.unique(np.floor(zyx[m] / block).astype(np.int64), axis=0, return_inverse=True)
        G.append(Group(sa[m], sb[m], lab[m], blk.ravel()))
    one = [np.ones(len(g.lab)) for g in G]
    A = float(np.mean([g.auc(0, w) for g, w in zip(G, one)]))
    B = float(np.mean([g.auc(1, w) for g, w in zip(G, one)]))
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(draws):
        va, vb = [], []
        for g in G:
            nb = int(g.blk.max()) + 1
            w = np.bincount(rng.integers(0, nb, nb), minlength=nb)[g.blk].astype(float)
            if (w[g.lab] > 0).any() and (w[~g.lab] > 0).any():
                va.append(g.auc(0, w))
                vb.append(g.auc(1, w))
        d.append(np.mean(vb) - np.mean(va))
    return {"A": 100 * A, "B": 100 * B, "B_minus_A": 100 * (B - A),
            "ci95": [100 * float(np.percentile(d, 2.5)), 100 * float(np.percentile(d, 97.5))]}


def first(fa, fb, block, js):
    subprocess.run([sys.executable, str(TOOLS / "compare_models.py"), str(fa), str(fb), "--block", str(block),
                    "--boot", "2000", "--seed", "0", "--json", str(js)], check=True, stdout=subprocess.DEVNULL)
    c = json.load(open(js))["band_max"]
    return {"A": 100 * c["A"], "B": 100 * c["B"], "B_minus_A": 100 * c["B_minus_A"],
            "ci95": [100 * c["ci95"][0], 100 * c["ci95"][1]]}


def cmd_check(dev, out):
    res = {}
    for st in ("0841", "1447"):
        for base in ("fige", "temoin", "argus"):
            res[f"{st}_adapte_vs_{base}_b64"] = second(Path(dev) / f"{st}__{base}.npz", Path(dev) / f"{st}__adapte.npz", 64)
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def cmd_final(shards, pts, out):
    shards, out = Path(shards), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:   # every arm complete before any number: merge asserts exact cube coverage
        n = len(list(shards.glob(f"0306B__{arm}__shard*.npz")))
        assert n >= 2, f"arm {arm}: {n} shard(s), the pass is not finished"
    for arm in ARMS:
        subprocess.run([sys.executable, "-I", str(TOOLS / "eval_bridge_points.py"), str(pts), "--merge", str(shards),
                        "--name", "0306B", "--arm", arm], check=True, stdout=subprocess.DEVNULL)
    res = {"first": {}, "second": {}}
    for base in ("fige", "temoin", "argus"):
        fa, fb = shards / f"0306B__{base}.npz", shards / "0306B__adapte.npz"
        for blk in (64, 192):
            res["first"][f"adapte_vs_{base}_b{blk}"] = first(fa, fb, blk, out / f"0306B_adapte_vs_{base}_b{blk}.json")
        res["second"][f"adapte_vs_{base}_b64"] = second(fa, fb, 64)
    lo, hi = res["first"]["adapte_vs_fige_b64"]["ci95"]
    res["main_class"] = "positive" if lo > 0 else "negative" if hi < 0 else "inconclusive"
    res["n_points"] = {arm: int(np.load(shards / f"0306B__{arm}.npz")["ok"].sum()) for arm in ARMS}
    (out / "final_0306B.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"check": cmd_check, "final": cmd_final}[sys.argv[1]](*sys.argv[2:])
