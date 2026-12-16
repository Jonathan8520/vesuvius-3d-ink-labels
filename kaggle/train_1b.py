"""Kaggle T4, idea 1b: fine-tune Lift9 v8b on reader-v3 labels we made on PHerc0846A and PHerc0846B (with replay of
the upstream stos human 3D scribbles), score the last checkpoint (fixed before training) and v8b on PHerc0841 and
PHerc1447 (human labels, already looked at: secondary results and stop (c)), then, unless stop (c) applies, run the
single final pass on PHerc0306B w074, whose numbers go to a separate file and are not printed.

The plan (labels, split, recipe, selection rule, stops, test sets) is fixed in handoff/idee1_liste.md before the run.
Inputs: datasets with pts_*.npz (0841, 1447, 0306B_w074) and jonathan8520/encre3d-train-replay
(replay_manifest.json + replay_*_L2.parquet, built by tools/make_replay.py). Code and labels: this repository at
REPO_COMMIT and ScrollPrize/villa at a pinned commit, fetched over HTTPS. CT: the public Open Data bucket.

PROBE=1 stages the data, runs a few updates to time the GPU and stops. POST_ONLY=1 skips staging and training and
runs the checkpoint export, selection and test on the checkpoints already in TMP_DIR/run. FINAL=0 stops after the
secondary sets (PHerc0306B is not scored).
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
    "0306": S3 + "PHerc0306B/volumes/20250521133212-8.640um-1.2m-116keV-masked.zarr",
}
CKPTS = {
    "base": ("https://huggingface.co/scrollprize/stos/resolve/38deedbfaee18939b94ecaac7fc7d9d2bd493e6a/stos-25.57m-linear-fs4.pt", "6f6e11ce"),
    "v8b": ("https://huggingface.co/AndreBurnt/stos-9um-3d-ink/resolve/9df48e16e2fc901f0dfdf41a263220bb6f4e177a/stos_9um_v8b_ema.pt", "962646990a5e993e5aa9d5e4d36f7034e1dd20b272853f6accb42a931daf1093"),
}
TRAIN_LABELS = {  # name: (path in this repository, sha256, volume key)
    "PHerc0846A_r3": ("labels/PHerc0846_r3/PHerc0846A_r3_train.parquet", "be2870da0d85a6e7b30d3b4a0bf96841bc955b885d7ebdb761308fc6d24a6703", "846A"),
    "PHerc0846B_r3": ("labels/PHerc0846_r3/PHerc0846B_r3_train.parquet", "e2cc884d75239bbf89e753cf14601fe6e489aa6d5cdb850916fe5ed0e5cc9003", "846B"),
}
GATE_SETS = ("0841", "1447")  # human labels on other scrolls, already looked at (v1); secondary results
STEP = 1500       # the student is the last EMA checkpoint, fixed before training (no step selection)
GO_MEAN = 0.005   # stop (c): go only if the student beats v8b by >= 0.5 point on the mean of 0841 and 1447 ...
GO_FLOOR = -0.01  # ... and is not more than 1 point below v8b on either of them
V8B_REF = {"0841": 0.5830334567261458, "1447": 0.5371857761162886}  # results/eval_baseline (d-point 3: within 0.2 pt)
PTS_SHA = {  # sha256 of the registered point sets (datasets encre3d-eval-points and encre3d-0306b-points)
    "0841": "ab065ff139aa4fd9e68190108b9dd163caf37c3ed66cd2eccef49dcd99aec97d",
    "1447": "7081a02abe2126b9cd55c4d304a5d8bf96512725b33655d69ec995d18453d71a",
    "0306B_w074": "40793e5db03ff0d00197e0ca39e212793faabd47ce7fb1a44bb4834082cd8135",
}
REPLAY_SHA = {  # sha256 of the replay dataset files (jonathan8520/encre3d-train-replay, as used by ft846a)
    "replay_manifest.json": "4039719ce7939fe30879b2afc776fe8b70e62c8f9709151fd12fd52541706cb0",
    "replay_PHerc1667_L2.parquet": "68fc5ea8904efbe709827826c86f12947bead22634e26f090af3a301d0c2f5de",
    "replay_PHerc0139_L2.parquet": "e98b07ab0e7448a02bdf325b7e93d86985b0f918cd3b564aac8ed0e117f9a408",
    "replay_PHercParis4_L2.parquet": "d48ea61958dd0c3ed8b4d19b3edd30303c490442fe02ac5481302cd8fadc3091",
    "replay_PHerc0009B_L2.parquet": "3734e99eede8ce2b92b4a654dc074518132c08c18dc9338a2e26cbfa1ccfb96e",
    "replay_PHerc0500P2_L2.parquet": "4858bf716401434fe2bc5ddfe41dd6ff7de93006f6061df86ce7d21ae39b1f35",
}
GPU_BUDGET_H = 8.0  # stop (d): GPU hours for 1b this week (training, stop (c), PHerc0306B)
PRIOR_GPU_H = float(os.environ.get("PRIOR_GPU_H", "0"))  # GPU hours already spent on 1b in earlier sessions

E = os.environ.get
PROBE = E("PROBE", "0") == "1"
POST_ONLY = E("POST_ONLY", "0") == "1"
FINAL = E("FINAL", "1") == "1"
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
    out["provenance"] = {"init_from": "Lift9 v8b " + CKPTS["v8b"][1], "recipe": CFG, "repo_commit": REPO,
                         "labels": {k: v[1] for k, v in TRAIN_LABELS.items()}, "plan": "handoff/idee1_liste.md"}
    torch.save(out, dst)


def stage_and_train(tools, env, ck, out):
    """Stage the CT around the labels, write the manifest and run the upstream stos trainer."""
    data = os.path.join(T, "data")
    entries, stage = [], []
    for name, (path, want, vk) in TRAIN_LABELS.items():
        lab = fetch(RAW + path, os.path.join(data, os.path.basename(path)))
        assert sha256(lab) == want, name + " train labels changed"
        zdir = os.path.join(T, "z" + vk)
        entries.append({"name": name, "scroll": "PHerc0" + vk, "volume": zdir, "labels": lab, "resolution": 0,
                        "weight": (1.0 - CFG["replay_share"]) / len(TRAIN_LABELS)})
        stage.append((VOL[vk], 0, zdir, lab))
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
    cp = os.path.join(out, "config.json")
    conf = json.load(open(cp))
    conf["cfg"] = CFG
    json.dump(conf, open(cp, "w"), indent=1)
    if os.path.exists(os.path.join(run, "log.jsonl")):
        shutil.copy(os.path.join(run, "log.jsonl"), os.path.join(out, "log.jsonl"))
    if rc != 0:
        raise SystemExit(rc)


def find_points(record=None):
    """The registered point sets, checked before any GPU work (CHECK_PTS=0 only for the CPU dry run on subsets).
    With record (a dict), the full sha256 of each set used and whether the check ran are written into it."""
    pts = {os.path.basename(p)[4:-4]: p for p in glob.glob(f"{INPUT}/**/pts_*.npz", recursive=True)}
    need = list(GATE_SETS) + (["0306B_w074"] if FINAL and not PROBE else [])
    assert all(k in pts for k in need), f"missing point sets: {[k for k in need if k not in pts]}"
    checked = E("CHECK_PTS", "1") != "0"
    hashes = {k: sha256(pts[k]) for k in need}
    if checked:
        for k in need:
            assert hashes[k] == PTS_SHA[k], f"point set {k} is not the registered one"
    if record is not None:
        record.update(pts_sha256=hashes, pts_checked=checked)
    print("point sets", {k: h[:12] for k, h in hashes.items()}, "checked" if checked else "NOT CHECKED", flush=True)
    return pts


def check_replay(record=None):
    """The replay files must be the ones ft846a used (sha256 pinned), checked before any GPU work."""
    if CFG["replay_share"] <= 0 or POST_ONLY:  # POST_ONLY reads no replay data
        return
    man = glob.glob(f"{INPUT}/**/replay_manifest.json", recursive=True)
    assert man, "replay dataset missing"
    rdir = os.path.dirname(man[0])
    got = {f: sha256(os.path.join(rdir, f)) for f in REPLAY_SHA}
    bad = [f for f in REPLAY_SHA if got[f] != REPLAY_SHA[f]]
    assert not bad, f"replay files changed: {bad}"
    if record is not None:
        record.update(replay_sha256=got)


def main():
    t0 = time.time()
    inputs = {}
    find_points(inputs)
    check_replay(inputs)
    out = os.path.join(W, "train_1b")
    os.makedirs(out, exist_ok=True)
    json.dump({"cfg": CFG, "repo_commit": REPO, "probe": PROBE, "inputs": inputs, "prior_gpu_h": PRIOR_GPU_H},
              open(os.path.join(out, "config.json"), "w"), indent=1)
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
        dst = os.path.join(cdir, f"r3s_u{s}.pt")
        export_teacher(os.path.join(run, f"checkpoint-{s}.pt"), dst)
        os.remove(os.path.join(run, f"checkpoint-{s}.pt"))
        names.append((f"u{s}", dst))
    pts = find_points(inputs)
    ev = os.path.join(tools, "eval_points.py")

    def evaluate(sets, models, dst):
        sh([sys.executable, "-u", ev, "--points", *[f"{s}={pts[s]}={VOL[s[:4]]}" for s in sets],
            "--checkpoints", *[f"{n}={p}" for n, p in models], "--side", 256, "--batch-size", 2, "--amp", "fp16",
            "--cache-gb", 8, "--out", dst], env=env)
        return json.load(open(os.path.join(dst, "results.json")))

    # rule 6: no step selection, the student is checkpoint STEP. Stop (c) and secondary results: v8b and the student
    # on PHerc0841 and PHerc1447 (v8b must reproduce 58.30 / 53.72 within 0.2, d-point 3).
    student = dict(names)[f"u{STEP}"]
    gate = evaluate(list(GATE_SETS), [("v8b", ck["v8b"]), ("r3s", student)], os.path.join(out, "eval_secondary"))
    json.dump(gate, open(os.path.join(out, "secondary_results.json"), "w"), indent=1)

    def bm(nm, st):
        return gate["sets"][st]["models"][nm]["macro_band_max_auc"]

    gains = {st: bm("r3s", st) - bm("v8b", st) for st in GATE_SETS}
    gain = sum(gains.values()) / len(gains)
    repro = all(abs(bm("v8b", st) - V8B_REF[st]) <= 0.002 for st in GATE_SETS)
    go = repro and gain >= GO_MEAN and min(gains.values()) >= GO_FLOOR
    print("student", f"u{STEP}", "v8b", {st: round(bm("v8b", st), 4) for st in GATE_SETS},
          "student", {st: round(bm("r3s", st), 4) for st in GATE_SETS}, "v8b reproduced" if repro else
          "v8b NOT reproduced (evaluation code check failed)", "go" if go else "stop", flush=True)
    shutil.copy(student, os.path.join(out, "r3s_u%d.pt" % STEP))
    summary = {"student": f"u{STEP}", "gains": gains, "mean_gain": gain, "v8b_reproduced": repro, "go": go,
               "inputs": inputs,
               "secondary": gate,
               "minutes": round((time.time() - t0) / 60, 1)}
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    if not go or not FINAL:
        return
    gpu_h = PRIOR_GPU_H + (time.time() - t0) / 3600 + 0.1  # + about 5 min for the 0306B pass
    if gpu_h > GPU_BUDGET_H:  # stop (d): over budget before PHerc0306B, nothing is run on it
        summary.update(go=False, stop="d", gpu_hours=round(gpu_h, 2))
        json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
        print(f"stop (d): {gpu_h:.2f} GPU hours > {GPU_BUDGET_H}, PHerc0306B not used", flush=True)
        return
    # single final pass (rule 8): PHerc0306B w074, v8b and the fixed student u1500, into its own folder, not printed
    models = [("v8b", ck["v8b"]), ("r3s", student)]
    test = os.path.join(out, "eval_0306B")
    os.makedirs(test, exist_ok=True)
    with open(os.path.join(test, "stdout.txt"), "w") as f:
        cmd = [sys.executable, "-u", ev, "--points", f"0306B_w074={pts['0306B_w074']}={VOL['0306']}",
               "--checkpoints", *[f"{n}={p}" for n, p in models], "--side", 256, "--batch-size", 2,
               "--amp", "fp16", "--cache-gb", 8, "--out", test]
        print("+ 0306B final pass (output not printed)", flush=True)
        subprocess.run(list(map(str, cmd)), env=env, check=True, stdout=f, stderr=subprocess.STDOUT)
    summary.update(minutes=round((time.time() - t0) / 60, 1), test_0306B="eval_0306B/results.json (not printed)")
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    shutil.rmtree(cdir) if E("KEEP_ALL", "1") == "0" else None


if __name__ == "__main__":
    main()
