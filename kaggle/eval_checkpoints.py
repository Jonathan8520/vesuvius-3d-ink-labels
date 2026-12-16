"""Kaggle: score saved fine-tuned checkpoints on the test sets (the secondary and exploratory analyses of the
pre-registration addendum).

Inputs: datasets jonathan8520/encre3d-eval-points (pts_*.npz) and jonathan8520/encre3d-ft846a-checkpoints
(ft846a_*.pt, with SHA256SUMS). MODELS (comma list, e.g. "wise05,u750") picks the checkpoints, SETS the test sets.
Code: this repository and ScrollPrize/villa at pinned commits, fetched over HTTPS. Outputs in
/kaggle/working/eval_checkpoints/.
"""
import glob
import hashlib
import os
import subprocess
import sys
import urllib.request

REPO = os.environ.get("REPO_COMMIT", "fb8d80fcfdbebafc3733f33833a764d842536231")
RAW = f"https://raw.githubusercontent.com/Jonathan8520/vesuvius-3d-ink-labels/{REPO}/"
W = "/kaggle/working"
T = "/kaggle/tmp" if os.path.isdir("/kaggle/tmp") else "/tmp"
S3 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
VOL = {
    "846B": S3 + "PHerc0846B/volumes/20250804142305-9.362um-1.2m-113keV-masked.zarr",
    "1447": S3 + "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr",
    "0841": S3 + "PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr",
}
MODELS = os.environ.get("MODELS", "wise05,u750")
SETS = os.environ.get("SETS", "846B,1447,0841")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    tools = os.path.join(T, "tools")
    os.makedirs(tools, exist_ok=True)
    for f in ("eval_points.py", "stos_minipkg.py"):
        p = os.path.join(tools, f)
        if not os.path.exists(p):
            urllib.request.urlretrieve(RAW + "tools/" + f, p)
    pkg = os.path.join(T, "stospkg")
    subprocess.run([sys.executable, os.path.join(tools, "stos_minipkg.py"), pkg], check=True)
    sums = glob.glob("/kaggle/input/**/SHA256SUMS", recursive=True)
    known = {}
    for s in sums:
        for line in open(s):
            h, n = line.split()
            known[n] = (h, os.path.join(os.path.dirname(s), n))
    ck = []
    for m in MODELS.split(","):
        n = f"ft846a_{m}.pt"
        h, p = known[n]
        assert sha256(p) == h, n
        ck.append(f"{m}={p}")
    pts = {os.path.basename(p)[4:-4]: p for p in glob.glob("/kaggle/input/**/pts_*.npz", recursive=True)}
    sets = [f"{s}={pts[s]}={VOL[s]}" for s in SETS.split(",")]
    env = dict(os.environ, PYTHONPATH=pkg)
    cmd = [sys.executable, "-u", os.path.join(tools, "eval_points.py"), "--points", *sets, "--checkpoints", *ck,
           "--side", "256", "--batch-size", "2", "--amp", "fp16", "--cache-gb", "8",
           "--out", os.path.join(W, "eval_checkpoints")]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()
