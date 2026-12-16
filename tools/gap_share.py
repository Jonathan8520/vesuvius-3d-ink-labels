"""Share of the gap between a start model and a teacher that a student closes, with a paired block bootstrap.

usage: python gap_share.py START.npz STUDENT.npz TEACHER.npz [--boot 2000] [--block 64] [--seed 0] [--json OUT]

Inputs are tools/eval_points.py outputs on the same point set (the teacher may come from tools/score_map_points.py).
Only points scored by all three are used; band-max AUC (for a 2D map it is the map value at the pixel), macro
average over groups, blocks of BLOCK^3 voxels resampled inside each group as in tools/compare_models.py.
share = (student - start) / (teacher - start). The report gives the three AUCs, both differences with their 95 %
percentile intervals, and the share with its interval; the share is reported only when the teacher - start interval
is entirely above 0 (otherwise the ratio is unstable or its sign meaningless).
"""
import argparse
import json

import numpy as np

from compare_models import load, tie_ranks, wauc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("start"); ap.add_argument("student"); ap.add_argument("teacher")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--block", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    M = {k: load(p) for k, p in (("V", a.start), ("S", a.student), ("T", a.teacher))}
    for k in "ST":
        assert (M[k]["label"] == M["V"]["label"]).all() and np.allclose(M[k]["zyx"], M["V"]["zyx"]), "not the same set"
    keep = M["V"]["ok"] & M["S"]["ok"] & M["T"]["ok"]
    lab, grp, zyx = M["V"]["label"][keep], M["V"]["group"][keep], M["V"]["zyx"][keep]
    prep = []
    for g in np.unique(grp):
        m = grp == g
        _, bid = np.unique(np.floor(zyx[m] / a.block).astype(np.int64), axis=0, return_inverse=True)
        bid = bid.ravel()
        rk = {}
        for k in "VST":
            r = tie_ranks(M[k]["band_max"][keep][m])
            rk[k] = (r, int(r.max()) + 1)
        prep.append((lab[m], bid, int(bid.max()) + 1, rk))

    def stat(ws):
        return {k: float(np.nanmean([wauc(rk[k][0], pos, w, rk[k][1]) for (pos, _, _, rk), w in zip(prep, ws)]))
                for k in "VST"}

    full = stat([np.ones(len(p[0])) for p in prep])
    rng = np.random.default_rng(a.seed)
    boots = []
    for _ in range(a.boot):
        boots.append(stat([np.bincount(rng.integers(0, nb, nb), minlength=nb).astype(np.float64)[bid]
                           for _, bid, nb, _ in prep]))
    ds = np.array([b["S"] - b["V"] for b in boots])
    dt = np.array([b["T"] - b["V"] for b in boots])
    ci = lambda x: [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]
    rep = {"start": a.start, "student": a.student, "teacher": a.teacher, "points": int(keep.sum()),
           "ink": int(lab.sum()), "block": a.block, "boot": a.boot, "seed": a.seed,
           "auc": {"start": full["V"], "student": full["S"], "teacher": full["T"]},
           "student_minus_start": {"value": full["S"] - full["V"], "ci95": ci(ds)},
           "teacher_minus_start": {"value": full["T"] - full["V"], "ci95": ci(dt)}}
    if ci(dt)[0] > 0:  # only when the teacher is reliably above the start (decision rule 8)
        rep["share"] = {"value": (full["S"] - full["V"]) / (full["T"] - full["V"]), "ci95": ci(ds / dt)}
    else:
        rep["share"] = {"value": None, "note": "teacher - start interval not entirely above 0: share not reported"}
    print(json.dumps(rep, indent=1))
    if a.json:
        json.dump(rep, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
