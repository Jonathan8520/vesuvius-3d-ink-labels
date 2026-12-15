"""Kaggle: score the base stos checkpoint and Lift9 v8b on the four point sets (the "before" numbers).

Inputs: dataset jonathan8520/encre3d-eval-points (pts_*.npz). Code: this repository and ScrollPrize/villa at pinned
commits, fetched over HTTPS. Outputs in /kaggle/working/eval_baseline/.
RENDER=1 also scores both models on the whole-surface point sets of jonathan8520/encre3d-render-points (rpts_*.npz)
and keeps the logits in /kaggle/working/render_baseline/, for the before/after pictures (tools/render_maps.py).
SETS=none skips the labelled sets.
"""
import hashlib, os, subprocess, sys, urllib.request, glob

REPO = os.environ.get("REPO_COMMIT", "fb8d80fcfdbebafc3733f33833a764d842536231")
RAW = f"https://raw.githubusercontent.com/Jonathan8520/vesuvius-3d-ink-labels/{REPO}/"
W = "/kaggle/working"
T = "/kaggle/tmp" if os.path.isdir("/kaggle/tmp") else "/tmp"
CKPTS = {
    "base": ("https://huggingface.co/scrollprize/stos/resolve/38deedbfaee18939b94ecaac7fc7d9d2bd493e6a/stos-25.57m-linear-fs4.pt", "6f6e11ce"),
    "v8b": ("https://huggingface.co/AndreBurnt/stos-9um-3d-ink/resolve/9df48e16e2fc901f0dfdf41a263220bb6f4e177a/stos_9um_v8b_ema.pt", "962646990a5e993e5aa9d5e4d36f7034e1dd20b272853f6accb42a931daf1093"),
}
VOL = {
    "846A": "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0846A/volumes/20250728152254-9.362um-1.2m-113keV-masked.zarr",
    "846B": "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0846B/volumes/20250804142305-9.362um-1.2m-113keV-masked.zarr",
    "1447": "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr",
    "0841": "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr",
}


def fetch(url, path):
    if not os.path.exists(path):
        urllib.request.urlretrieve(url, path)
    return path


def main():
    tools = os.path.join(T, "tools")
    os.makedirs(tools, exist_ok=True)
    for f in ("eval_points.py", "stos_minipkg.py"):
        fetch(RAW + "tools/" + f, os.path.join(tools, f))
    pkg = os.path.join(T, "stospkg")
    subprocess.run([sys.executable, os.path.join(tools, "stos_minipkg.py"), pkg], check=True)
    ck = []
    for name, (url, sha) in CKPTS.items():
        p = fetch(url, os.path.join(T, name + ".pt"))
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        assert h.startswith(sha), (name, h)
        ck.append(f"{name}={p}")
    pts = {os.path.basename(p): p for p in glob.glob("/kaggle/input/**/pts_*.npz", recursive=True)}
    print("points", pts, flush=True)
    names = {"846A_scribbles": "846A", "846A_dense": "846A", "846B": "846B", "1447": "1447", "0841": "0841"}
    sets = [f"{n}={pts[f'pts_{n}.npz']}={VOL[v]}" for n, v in names.items() if f"pts_{n}.npz" in pts]
    only = os.environ.get("SETS")
    if only:
        sets = [s for s in sets if s.split("=")[0] in only.split(",")]
    env = dict(os.environ, PYTHONPATH=pkg)
    cmd = [sys.executable, "-u", os.path.join(tools, "eval_points.py"), "--points", *sets, "--checkpoints", *ck,
           "--side", "256", "--batch-size", "2", "--amp", "fp16", "--cache-gb", "8", "--out", os.path.join(W, "eval_baseline")]
    print(" ".join(cmd), flush=True)
    if sets:
        subprocess.run(cmd, check=True, env=env)
    if os.environ.get("RENDER", "0") == "1":
        rp = {os.path.basename(p)[5:-4]: p for p in glob.glob("/kaggle/input/**/rpts_*.npz", recursive=True)}
        print("render points", rp, flush=True)
        cmd = [sys.executable, "-u", os.path.join(tools, "eval_points.py"), "--points",
               *[f"r{k}={p}={VOL[k]}" for k, p in sorted(rp.items())], "--checkpoints", *ck, "--side", "256",
               "--batch-size", "2", "--amp", "fp16", "--cache-gb", "8", "--out", os.path.join(W, "render_baseline")]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()
