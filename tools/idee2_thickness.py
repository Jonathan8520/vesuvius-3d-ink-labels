"""Idea 3 (annex) of handoff/idee2_liste.md (rule 8): AUC against slab thickness and mesh shift, from the profiles
written by tools/eval_bridge_points.py (key `profile`, offsets -10..+10 along each point's normal).

  python idee2_thickness.py SET.npz ARM_NPZ [ARM_NPZ ...] --umbilicus U.json --json OUT
Convention: s > 0 = toward the recto, i.e. toward the umbilicus axis; each point's normal sign is brought to this
convention (dot with the inward radial direction at the point) before the windows are taken. For k = 0..6 and
s = -3..+3, the score of a point is the max (and the mean) of the profile over offsets [s - k, s + k]; AUC per group
(segment), macro mean, x 100. Reading imposed by rule 8: with the bridge's normal NMS (+/- 1.5 voxels) the curve
measures mostly the gap between mesh and bridge leaf, not the thickness of the ink.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np


def auc(pos, neg):
    """Mann-Whitney ROC AUC with ties counted one half (average ranks)."""
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([pos, neg]))
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("points")
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--umbilicus", required=True)
    ap.add_argument("--ericnyt", required=True)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.ericnyt) / "src"))
    from recto_stos.crop_recto_bridge import UmbilicusCurve
    d = np.load(a.points)
    zyx, n = d["zyx"].astype(np.float64), d["normal"].astype(np.float64)
    umb = UmbilicusCurve.load(a.umbilicus)
    inward = umb.inward_radial_zyx(zyx)
    sgn = np.sign((n * inward).sum(1))
    sgn[sgn == 0] = 1
    out = {"points": a.points, "sign_pos_frac": float((sgn > 0).mean()), "arms": {}}
    for f in a.arms:
        z = np.load(f)
        prof, offs, ok, lab, grp = z["profile"], z["offsets"], z["ok"], z["label"].astype(bool), z["group"]
        c = int(np.flatnonzero(offs == 0)[0])
        P = np.where(sgn[None, :] > 0, prof, prof[::-1])          # rows now ordered along the recto direction
        okp = ok & np.isfinite(P[c - 9:c + 10]).all(0)
        cur = {}
        for agg in ("max", "mean"):
            tab = {}
            for s in range(-3, 4):
                for k in range(0, 7):
                    w = P[c + s - k: c + s + k + 1]
                    sc = w.max(0) if agg == "max" else w.mean(0)
                    vals = []
                    for g in np.unique(grp[okp]):
                        m = okp & (grp == g)
                        vals.append(auc(sc[m & lab], sc[m & ~lab]))
                    tab[f"s{s:+d}_k{k}"] = 100 * float(np.mean(vals))
            cur[agg] = tab
        out["arms"][Path(f).stem] = cur
        print(Path(f).stem, {k: round(v, 2) for k, v in cur["max"].items() if k.startswith("s+0")}, flush=True)
    Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
