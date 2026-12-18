"""Idea 2, fp16 check of handoff/idee2_liste.md (rule 3), on one Kaggle T4 session.

Scores, in fp16 on the T4 (the bridge's bf16 autocast swapped for fp16, TTA on), each bridge arm that may run on
PHerc0306B (fige, adapte, temoin, argus) at the points of PHerc0841 segment 20260221022814 (group 2 of pts_0841.npz,
10 558 points), with tools/eval_bridge_points.py at REPO_COMMIT. A point's value depends only on the cubes that hold it,
so these values compare directly with the CPU fp32 development values of the same points. The comparison
(|AUC band-max fp16 - fp32| <= 0.005 per arm) is made afterwards, when the development outputs are merged.
"""
import hashlib, json, os, subprocess, sys, time, urllib.request
from pathlib import Path

import numpy as np

REPO_COMMIT = "@@REPO_COMMIT@@"
SHA = {"fige": "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a",
       "argus": "2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3",
       "adapte": "@@SHA_ADAPTE@@", "temoin": "@@SHA_TEMOIN@@"}
HF = {"fige": "domenicor046/reader-v3/reader-v3.pth", "argus": "ruiconte/argus-v3/argus-v3.pth"}
W = Path("/kaggle/working")
RAW = f"https://raw.githubusercontent.com/Jonathan8520/vesuvius-3d-ink-labels/{REPO_COMMIT}/"
VOL = ("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/volumes/"
       "20250821151531-9.366um-1.2m-113keV-masked.zarr")
UMB = "handoff/checks/2026-12-17/umbilicus/chk_PHerc0841__20250821151531.json"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


t0 = time.time()
subprocess.run(["git", "clone", "-q", "https://github.com/ericnyt/vesuvius-3d-recto-stos.git", str(W / "ericnyt")], check=True)
subprocess.run(["git", "-C", str(W / "ericnyt"), "checkout", "-q", "c322b77"], check=True)
for f in ("tools/eval_bridge_points.py", UMB):
    (W / Path(f).name).write_bytes(urllib.request.urlopen(RAW + f, timeout=60).read())
pts = next(Path("/kaggle/input").rglob("pts_0841.npz"))
assert sha256(pts) == "ab065ff139aa4fd9e68190108b9dd163caf37c3ed66cd2eccef49dcd99aec97d"
d = np.load(pts)
g = d["group"] == 2
sub = W / "pts_0841_seg022814.npz"
np.savez_compressed(sub, **{k: d[k][g] for k in ("zyx", "normal", "label", "group")})
summ = {"repo_commit": REPO_COMMIT, "n_points": int(g.sum()), "sub_sha256": sha256(sub), "arms": {}}
for arm in ("fige", "adapte", "temoin", "argus"):
    if arm in HF:
        repo, fname = HF[arm].rsplit("/", 1)
        wp = W / fname
        wp.write_bytes(urllib.request.urlopen(urllib.request.Request(
            f"https://huggingface.co/{repo}/resolve/main/{fname}", headers={"User-Agent": "recto-stos/0.1"}),
            timeout=600).read())
    else:
        wp = next(Path("/kaggle/input").rglob(f"reader-v3-idee2-{arm}.pth"))
    assert sha256(wp) == SHA[arm], arm
    cmd = [sys.executable, "-I", str(W / "eval_bridge_points.py"), str(sub), str(W / "out"), "--name", "0841seg2",
           "--arm", arm, "--reader", str(wp), "--sha256", SHA[arm], "--volume", VOL, "--voxel-um", "9.366",
           "--umbilicus", str(W / Path(UMB).name), "--ericnyt", str(W / "ericnyt"), "--zmax", "19400",
           "--device", "cuda", "--fp16", "1", "--cache-dir", str(W / "cache")]
    t1 = time.time()
    rc = subprocess.run(cmd, stdout=open(W / f"log_{arm}.txt", "w"), stderr=subprocess.STDOUT).returncode
    subprocess.run([sys.executable, "-I", str(W / "eval_bridge_points.py"), str(sub), "--merge", str(W / "out"),
                    "--name", "0841seg2", "--arm", arm], check=False)
    summ["arms"][arm] = {"returncode": rc, "seconds": time.time() - t1}
    if arm in HF:
        wp.unlink()
subprocess.run(["rm", "-rf", str(W / "cache"), str(W / "ericnyt")])
summ["elapsed_s"] = time.time() - t0
(W / "summary.json").write_text(json.dumps(summ, indent=1))
print(json.dumps(summ, indent=1))
