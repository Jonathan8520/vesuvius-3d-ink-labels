"""Rule 6, tool check (1): pts_0841.npz (sha256 ab065ff1...) holds exactly the points of ericnyt's PR #2877 script.
Same order, |dzyx| <= 0.01 voxel at offset 0, same labels and groups, |n.n'| >= 0.999 (sign reported).
  python check_points_0841.py PTS_0841.npz ERICNYT_CLONE CACHE_DIR   (CACHE_DIR = the benchmark's --cache-dir)
"""
import json, runpy, sys
from pathlib import Path
import numpy as np

pts, eric, cache = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(eric / "src"))
mod = runpy.run_path(str(eric / "scripts" / "run_pr2877_exact_benchmark.py"), run_name="not_main")
prepared, pooled = mod["prepare_pr2877_pooled_queries"](cache / "pr2877_s3_labels")
d = np.load(pts)
zyx, nrm, lab, grp = d["zyx"].astype(np.float64), d["normal"].astype(np.float64), d["label"], d["group"]
off = list(mod["OFFSETS_9UM"])
i0, i1 = off.index(0), off.index(1)
cur, Z, N, L, G = 0, [], [], [], []
for g, item in enumerate(prepared):
    n = int(item["n_pts"])
    blk = pooled[cur: cur + len(off) * n].reshape(len(off), n, 3)
    cur += len(off) * n
    Z.append(blk[i0]); N.append(blk[i1] - blk[i0])
    rr, cc = item["valid_rc"][:, 0], item["valid_rc"][:, 1]
    L.append(item["ink_hw"][rr, cc].astype(np.uint8)); G.append(np.full(n, g))
Z, N, L, G = (np.concatenate(x) for x in (Z, N, L, G))
N /= np.linalg.norm(N, axis=1, keepdims=True)
res = {"n_ours": int(len(zyx)), "n_ericnyt": int(len(Z))}
if len(Z) == len(zyx):
    dots = (N * nrm).sum(1)
    res.update({"max_dzyx": float(np.abs(Z - zyx).max()), "labels_equal": bool((L == lab).all()),
                "groups_equal": bool((G == grp).all()), "min_abs_dot": float(np.abs(dots).min()),
                "dot_sign_pos_frac": float((dots > 0).mean())})
    res["pass"] = res["max_dzyx"] <= 0.01 and res["labels_equal"] and res["groups_equal"] and res["min_abs_dot"] >= 0.999
else:
    res["pass"] = False
print(json.dumps(res))
