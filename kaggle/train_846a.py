"""Kaggle T4: fine-tune Lift9 v8b on the PHerc0846A prize-sheet ink labels (with replay of the upstream stos human
3D scribbles), pick a checkpoint on the 846A held-out columns, then score it on PHerc0846B and PHerc1447.

The plan (recipe, selection rule, test sets) is fixed in docs/preregistration.md before the run.
Inputs: datasets jonathan8520/encre3d-eval-points (pts_*.npz) and jonathan8520/encre3d-train-replay
(replay_manifest.json + replay_*_L2.parquet, built by tools/make_replay.py). Code and labels: this repository
at REPO_COMMIT and ScrollPrize/villa at a pinned commit, fetched over HTTPS. CT: the public Open Data bucket.

PROBE=1 stages the data, runs a few updates to time the GPU and stops. POST_ONLY=1 skips staging and training and
runs the checkpoint export, selection, tests and pictures on the checkpoints already in TMP_DIR/run (used to test
this script on a CPU; KAGGLE_INPUT, WORK_DIR, TMP_DIR and TOOLS_DIR move its folders).
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

REPO = os.environ.get("REPO_COMMIT", "@@REPO_COMMIT@@")
RAW = f"https://raw.githubusercontent.com/Jonathan8520/vesuvius-3d-ink-labels/{REPO}/"
W = os.environ.get("WORK_DIR", "/kaggle/working")
T = os.environ.get("TMP_DIR", "/kaggle/tmp" if os.path.isdir("/kaggle/tmp") else "/tmp")
INPUT = os.environ.get("KAGGLE_INPUT", "/kaggle/input")
S3 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
VOL = {
    "846A": S3 + "PHerc0846A/volumes/20250728152254-9.362um-1.2m-113keV-masked.zarr",
    "846B": S3 + "PHerc0846B/volumes/20250804142305-9.362um-1.2m-113keV-masked.zarr",
    "1447": S3 + "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr",
    "0841": S3 + "PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr",
}
CKPTS = {
    "base": ("https://huggingface.co/scrollprize/stos/resolve/38deedbfaee18939b94ecaac7fc7d9d2bd493e6a/stos-25.57m-linear-fs4.pt", "6f6e11ce"),
    "v8b": ("https://huggingface.co/AndreBurnt/stos-9um-3d-ink/resolve/9df48e16e2fc901f0dfdf41a263220bb6f4e177a/stos_9um_v8b_ema.pt", "962646990a5e993e5aa9d5e4d36f7034e1dd20b272853f6accb42a931daf1093"),
}
TRAIN_LABELS = ("labels/PHerc0846A_prizesheet/PHerc0846A_prizesheet_train.parquet",
                "9b7df77d5d6186a654428b979738553a56e1d91dc24a6b9248a6b22c8801e8cd")

E = os.environ.get
PROBE = E("PROBE", "0") == "1"
POST_ONLY = E("POST_ONLY", "0") == "1"
CFG = {
    "updates": int(E("UPDATES", "40" if PROBE else "1500")),
    "batch_size": int(E("BATCH", "16")),
    "parts": int(E("PARTS", "4")),
    "workers": int(E("WORKERS", "4")),
    "learning_rate": float(E("LR", "5e-5")),
    "final_learning_rate": float(E("FINAL_LR", "5e-6")),
    "warmup": int(E("WARMUP", "100")),
    "checkpoint_every": int(E("CKPT_EVERY", "250")),
    "precision": E("PRECISION", "float32"),
    "replay_share": float(E("REPLAY_SHARE", "0.5")),
    "seed": int(E("SEED", "0")),
}
CFG["cooldown_from"] = int(E("COOLDOWN_FROM", str(CFG["warmup"])))
CFG["cooldown_updates"] = CFG["updates"] - CFG["cooldown_from"]


def sh(cmd, **kw):
    print("+", " ".join(map(str, cmd)), flush=True)
    return subprocess.run(list(map(str, cmd)), check=True, **kw)


def fetch(url, path):
    local = E("TOOLS_DIR")
    if local and url.startswith(RAW) and os.path.exists(os.path.join(local, url[len(RAW):])):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        shutil.copy(os.path.join(local, url[len(RAW):]), path)
        return path
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
    return path


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def gpu_monitor(path, stop):
    with open(path, "w") as f:
        while not stop.is_set():
            r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"],
                               capture_output=True, text=True)
            f.write(f"{time.time():.0f} {r.stdout.strip()}\n")
            f.flush()
            stop.wait(5)


def export_teacher(src, dst):
    import torch
    ck = torch.load(src, map_location="cpu", weights_only=False)
    out = {k: ck[k] for k in ("teacher", "update", "settings") if k in ck}
    out["provenance"] = {"init_from": "Lift9 v8b " + CKPTS["v8b"][1], "recipe": CFG, "repo_commit": REPO}
    torch.save(out, dst)


def render(tools, env, models, out):
    """Before/after pictures: the models on the whole-surface point sets of the four scroll pieces."""
    rp = {os.path.basename(p)[5:-4]: p for p in glob.glob(f"{INPUT}/**/rpts_*.npz", recursive=True)}
    if not rp:
        print("no render point sets", flush=True)
        return
    fetch(RAW + "tools/render_maps.py", os.path.join(tools, "render_maps.py"))
    dst = os.path.join(out, "render")
    sh([sys.executable, "-u", os.path.join(tools, "eval_points.py"),
        "--points", *[f"r{k}={p}={VOL[k]}" for k, p in sorted(rp.items())],
        "--checkpoints", *[f"{n}={p}" for n, p in models.items()], "--side", 256, "--batch-size", 2,
        "--amp", "fp16", "--cache-gb", 8, "--out", dst], env=env)
    for k, p in sorted(rp.items()):
        sh([sys.executable, os.path.join(tools, "render_maps.py"), p, os.path.join(dst, f"PHerc{k}"),
            *[f"{n}={os.path.join(dst, f'r{k}__{n}.npz')}" for n in models], "--title", f"PHerc{k}"])
        for n in models:  # the logits are kept by default, to redraw the pictures with references
            os.remove(os.path.join(dst, f"r{k}__{n}.npz")) if E("KEEP_RENDER_LOGITS", "1") == "0" else None


def stage_and_train(tools, env, ck, out):
    """Stage the CT around the labels, write the manifest and run the upstream stos trainer."""
    data = os.path.join(T, "data")
    lab = fetch(RAW + TRAIN_LABELS[0], os.path.join(data, "PHerc0846A_prizesheet_train.parquet"))
    assert sha256(lab) == TRAIN_LABELS[1], "846A train labels changed"
    entries = [{"name": "PHerc0846A_prizesheet", "scroll": "PHerc0846A", "volume": os.path.join(T, "z846A"),
                "labels": lab, "resolution": 0, "weight": 1.0 - CFG["replay_share"]}]
    stage = [(VOL["846A"], 0, os.path.join(T, "z846A"), lab)]
    if CFG["replay_share"] > 0:
        man = glob.glob(f"{INPUT}/**/replay_manifest.json", recursive=True)
        assert man, "replay dataset missing"
        rdir = os.path.dirname(man[0])
        for e in json.load(open(man[0])):
            zdir = os.path.join(T, "z_" + e["scroll"])
            lp = os.path.join(rdir, e["labels"])
            stage.append((e["volume"], e["resolution"], zdir, lp))
            entries.append({"name": e["name"], "scroll": e["scroll"], "volume": zdir, "labels": lp,
                            "resolution": e["resolution"], "weight": CFG["replay_share"] * e["weight"]})
    ts = time.time()
    for url, level, zdir, lp in stage:
        sh([sys.executable, os.path.join(tools, "stage_zarr.py"), url, level, zdir, lp])
    print(f"staged in {time.time() - ts:.0f} s", flush=True)
    subprocess.run(["du", "-sh", *[s[2] for s in stage]])
    subprocess.run(["df", "-h", T])
    manifest = os.path.join(data, "manifest.json")
    json.dump(entries, open(manifest, "w"), indent=1)
    shutil.copy(manifest, os.path.join(out, "manifest.json"))

    run = os.path.join(T, "run")
    stop = threading.Event()
    mon = threading.Thread(target=gpu_monitor, args=(os.path.join(out, "gpu.log"), stop), daemon=True)
    mon.start()
    def train_cmd(parts):
        return [sys.executable, "-u", "-m", "vesuvius.ink_detection.stos.train", "--run", run, "--manifest", manifest,
                "--init-from", ck["v8b"], "--updates", CFG["updates"], "--batch-size", CFG["batch_size"],
                "--parts", parts, "--workers", CFG["workers"], "--learning-rate", CFG["learning_rate"],
                "--final-learning-rate", CFG["final_learning_rate"], "--warmup", CFG["warmup"],
                "--cooldown-from", CFG["cooldown_from"], "--cooldown-updates", max(1, CFG["cooldown_updates"]),
                "--precision", CFG["precision"], "--checkpoint-every", CFG["checkpoint_every"],
                "--log-every", 5 if PROBE else 25, "--seed", CFG["seed"], "--device", "cuda"]

    # same batch of 16 crops per update; on a CUDA out-of-memory error, split it into more parts and start again
    parts = CFG["parts"]
    while True:
        ts = time.time()
        shutil.rmtree(run, ignore_errors=True)
        with open(os.path.join(out, "train.log"), "a") as logf:
            p = subprocess.Popen(list(map(str, train_cmd(parts))), env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True)
            oom = False
            for line in p.stdout:
                print(line, end="", flush=True)
                logf.write(line)
                oom |= "out of memory" in line.lower()
            rc = p.wait()
        print(f"train exit {rc} after {time.time() - ts:.0f} s (parts {parts})", flush=True)
        if rc != 0 and oom and parts < CFG["batch_size"]:
            parts *= 2
            continue
        break
    stop.set()
    CFG["parts_used"] = parts
    json.dump({"cfg": CFG, "repo_commit": REPO, "probe": PROBE}, open(os.path.join(out, "config.json"), "w"), indent=1)
    if os.path.exists(os.path.join(run, "log.jsonl")):
        shutil.copy(os.path.join(run, "log.jsonl"), os.path.join(out, "log.jsonl"))
    if rc != 0:
        raise SystemExit(rc)


def main():
    t0 = time.time()
    out = os.path.join(W, "train_846a")
    os.makedirs(out, exist_ok=True)
    json.dump({"cfg": CFG, "repo_commit": REPO, "probe": PROBE}, open(os.path.join(out, "config.json"), "w"), indent=1)
    for c in (["nvidia-smi"], ["df", "-h", W, T], ["free", "-g"], ["nproc"]):
        subprocess.run(c) if shutil.which(c[0]) else None
    tools = os.path.join(T, "tools")
    for f in ("eval_points.py", "stos_minipkg.py", "stage_zarr.py"):
        fetch(RAW + "tools/" + f, os.path.join(tools, f))
    pkg = os.path.join(T, "stospkg")
    sh([sys.executable, os.path.join(tools, "stos_minipkg.py"), pkg])
    env = dict(os.environ, PYTHONPATH=pkg)
    ck = {}
    for name, (url, sha) in CKPTS.items():
        p = fetch(url, os.path.join(T, name + ".pt"))
        assert sha256(p).startswith(sha), name
        ck[name] = p

    run = os.path.join(T, "run")
    if not POST_ONLY:
        stage_and_train(tools, env, ck, out)
    if PROBE:
        return

    cdir = os.path.join(out, "ckpt")
    os.makedirs(cdir, exist_ok=True)
    steps = sorted(int(os.path.basename(p)[11:-3]) for p in glob.glob(os.path.join(run, "checkpoint-*.pt")))
    names = []
    for s in steps:
        dst = os.path.join(cdir, f"ft846a_u{s}.pt")
        export_teacher(os.path.join(run, f"checkpoint-{s}.pt"), dst)
        os.remove(os.path.join(run, f"checkpoint-{s}.pt"))
        names.append((f"u{s}", dst))
    pts = {os.path.basename(p)[4:-4]: p for p in glob.glob(f"{INPUT}/**/pts_*.npz", recursive=True)}
    ev = os.path.join(tools, "eval_points.py")

    def evaluate(sets, models, dst):
        sh([sys.executable, "-u", ev, "--points", *[f"{s}={pts[s]}={VOL[s[:4]]}" for s in sets],
            "--checkpoints", *[f"{n}={p}" for n, p in models], "--side", 256, "--batch-size", 2, "--amp", "fp16",
            "--cache-gb", 8, "--out", dst], env=env)
        return json.load(open(os.path.join(dst, "results.json")))

    # selection: 846A held-out columns only (pre-registered: band-max AUC on 846A_dense, ties -> earlier update)
    sel = evaluate(["846A_dense", "846A_scribbles"], names + [("v8b", ck["v8b"])], os.path.join(out, "eval_select"))
    json.dump(sel, open(os.path.join(out, "select_results.json"), "w"), indent=1)

    def bandmax(res, s, m):
        return res["sets"][s]["models"][m]["macro_band_max_auc"]

    best = max(names, key=lambda nm: (round(bandmax(sel, "846A_dense", nm[0]), 6), -int(nm[0][1:])))
    print("selected", best[0], flush=True)
    shutil.copy(best[1], os.path.join(out, "ft846a_selected.pt"))
    final = evaluate(["846B", "1447", "0841"], [("ft846a", best[1])], os.path.join(out, "eval_final"))
    json.dump({"selected": best[0], "selection": sel, "final": final, "minutes": round((time.time() - t0) / 60, 1)},
              open(os.path.join(out, "summary.json"), "w"), indent=1)
    # base and v8b are drawn by kaggle/eval_baseline.py (RENDER=1) in a parallel session; RENDER_MODELS=base,v8b,ft846a
    # draws all three here
    every = {"base": ck["base"], "v8b": ck["v8b"], "ft846a": best[1]}
    render(tools, env, {n: every[n] for n in E("RENDER_MODELS", "ft846a").split(",")}, out)
    shutil.rmtree(cdir) if E("KEEP_ALL", "1") == "0" else None


if __name__ == "__main__":
    main()
