"""Rule 6 secondary (idea 2), 21/12: 'background next to ink' on the development sets. Ink points plus the no-ink
points within RADIUS voxels (3D distance between points, same group) of an ink point: 8 on 0841, 4 on 1447. This
replaces the 1b grid neighbours because the render-pixel point files of 1b (pts_*_rc.npz) were not rebuilt here.
Then tools/compare_models.py (64^3, 2000 draws, seed 0) for adapted against frozen, witness and argus-v3.
  python local_background.py DEV_DIR PTS_DIR OUT_JSON
"""
import json, subprocess, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
dev, pts, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
tools = Path(__file__).resolve().parents[3] / "tools"
res = {}
for st, rad in (("0841", 8.0), ("1447", 4.0)):
    d = np.load(pts / f"pts_{st}.npz")
    lab, zyx = d["label"].astype(bool), d["zyx"].astype(float)
    near = np.zeros(len(lab), bool)
    for g in np.unique(d["group"]):
        m = d["group"] == g
        dd, _ = cKDTree(zyx[m & lab]).query(zyx[m & ~lab], distance_upper_bound=rad + 1e-6)
        near[np.flatnonzero(m & ~lab)[np.isfinite(dd)]] = True
    keep = lab | near
    for arm in ("fige", "adapte", "temoin", "argus"):
        z = dict(np.load(dev / f"{st}__{arm}.npz"))
        z["ok"] = z["ok"] & keep
        np.savez_compressed(dev / f"local_{st}__{arm}.npz", **{k: z[k] for k in ("logits", "ok", "label", "group", "zyx")})
    res[st] = {"radius_vox": rad, "ink": int(lab.sum()), "noink_near": int(near.sum()), "noink_all": int((~lab).sum())}
    for base in ("fige", "temoin", "argus"):
        j = dev / f"local_{st}_adapte_vs_{base}.json"
        subprocess.run([sys.executable, str(tools / "compare_models.py"), str(dev / f"local_{st}__{base}.npz"),
                        str(dev / f"local_{st}__adapte.npz"), "--json", str(j)], check=True, stdout=subprocess.DEVNULL)
        c = json.load(open(j))["band_max"]
        res[st][f"adapte_vs_{base}"] = {"A": 100 * c["A"], "B": 100 * c["B"], "B_minus_A": 100 * c["B_minus_A"],
                                        "ci95": [100 * c["ci95"][0], 100 * c["ci95"][1]]}
Path(out).write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
