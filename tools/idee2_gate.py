"""Idea 2, gate (c) of handoff/idee2_liste.md (rule 6), from the merged development outputs.

  python idee2_gate.py DEV_DIR OUT_JSON
DEV_DIR holds <set>__<arm>.npz for set in 0841, 1447 and arm in fige, adapte, temoin, argus (tools/eval_bridge_points.py
--merge). For each set: compare_models fige -> adapte (B - A = adapte - fige), blocks 64^3 (gate) and 192^3 (beside),
2000 draws, seed 0; the same for temoin -> adapte and argus -> adapte (declared secondaries). Band-max AUC, macro over
segments, x 100, not rounded. Gate: (d0841 + d1447) / 2 >= +0.50 and each d >= -1.00, d = adapte - fige at 64^3.
Writes OUT_JSON with every number and "go": true / false. Nothing on PHerc0306B is read.
"""
import json
import subprocess
import sys
from pathlib import Path

dev, out = Path(sys.argv[1]), Path(sys.argv[2])
tools = Path(__file__).resolve().parent
res = {"sets": {}}
for st in ("0841", "1447"):
    r = {}
    for base in ("fige", "temoin", "argus"):
        for blk in (64, 192):
            j = dev / f"cmp_{st}_adapte_vs_{base}_b{blk}.json"
            subprocess.run([sys.executable, str(tools / "compare_models.py"), str(dev / f"{st}__{base}.npz"),
                            str(dev / f"{st}__adapte.npz"), "--block", str(blk), "--boot", "2000", "--seed", "0",
                            "--json", str(j)], check=True, stdout=subprocess.DEVNULL)
            c = json.load(open(j))["band_max"]
            r[f"adapte_vs_{base}_b{blk}"] = {"A": 100 * c["A"], "B": 100 * c["B"], "B_minus_A": 100 * c["B_minus_A"],
                                              "ci95": [100 * c["ci95"][0], 100 * c["ci95"][1]]}
    res["sets"][st] = r
d = [res["sets"][s]["adapte_vs_fige_b64"]["B_minus_A"] for s in ("0841", "1447")]
res["mean_gap"] = sum(d) / 2
res["go"] = bool(res["mean_gap"] >= 0.50 and min(d) >= -1.00)
out.write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
