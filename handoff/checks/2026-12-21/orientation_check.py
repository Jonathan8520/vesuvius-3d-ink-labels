"""Rule 2 orientation check (idea 2), run on 21/12 (late for 0841 and 1447, before the 0306B pass): for each segment,
share of test points whose mesh normal points toward our umbilicus axis. CT-derived umbilicus and mesh-derived point
normals only; no model output. Meshes of 0841 and 1447 have outward normals, Prodigle's (0306B) inward (idea 1b).
  python orientation_check.py ERICNYT_CLONE PTS_0841 PTS_1447 PTS_0306B UMB_DIR
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(sys.argv[1]) / "src"))
from recto_stos.crop_recto_bridge import UmbilicusCurve
U = Path(sys.argv[5])
res = {}
for name, f, u in [("0841", sys.argv[2], "chk_PHerc0841__20250821151531.json"),
                   ("1447", sys.argv[3], "PHerc1447__20250521151220__zlt16198_L3.json"),
                   ("0306B", sys.argv[4], "PHerc0306B__20250521133212.json")]:
    d = np.load(f)
    umb = UmbilicusCurve.load(str(U / u))
    dots = (d["normal"].astype(float) * umb.inward_radial_zyx(d["zyx"].astype(float))).sum(1)
    res[name] = {int(g): {"n": int((d["group"] == g).sum()), "frac_toward_axis": float((dots[d["group"] == g] > 0).mean())}
                 for g in np.unique(d["group"])}
print(json.dumps(res, indent=1))
