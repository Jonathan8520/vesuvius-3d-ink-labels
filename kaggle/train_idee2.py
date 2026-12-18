"""Idea 2 (handoff/idee2_liste.md, rule 5): fine-tune reader-v3 into the bridge-adapted reader and its matched witness,
on one Kaggle T4 session, one arm after the other, same batch plan.

Data (private dataset, every file checked against manifest.json sha256 before the first step):
  bridge_slab.npy  (N, 17, 256, 256) float16  bridge slabs exactly as the bridge gives them to its reader
  bridge_lab.npy   (N, 256, 256)     uint8    0 no ink, 1 ink, 255 ignored (reprojected reader-v2-labels)
  witness_img.npy  (N, 17, 256, 256) uint8    team surface-volume tile carrying the same labelled pixels (layers
                                              label_z - 8 .. label_z + 8)
  witness_lab.npy  (N, 256, 256)     uint8    same classes, only the canvas pixels that labelled bridge tile i
  replay_img.npy   (M, 21, 256, 256) uint8    replay pool (team surface volumes, layers label_z - 10 .. label_z + 10)
  replay_lab.npy   (M, 256, 256)     uint8
  plan.npz         per step: bridge (S, 4) tile ids, replay (S, 4) pool ids, jitter (S, 4) in -2..2,
                   rot (S, 8) quarter turns, flip (S, 8) 0/1, gain (S, 8), shift (S, 8)   (slots 0-3 bridge/witness,
                   4-7 replay; the two arms use the same plan)
Recipe (fixed): reader-v3 start (sha256 checked), BCE with label smoothing 0.5 + soft Dice, on labelled pixels only;
fp16 autocast + GradScaler; SGD lr 2.5e-4, momentum 0.99, Nesterov, weight decay 3e-5, gradient clip 1.0; 200
warm-up steps then cosine to 0 at step 3000; batch 8; no EMA; the last step is the model. Per-tile robust MAD
normalisation (p1-p99 clip, median, 1.4826 MAD over the tile's non-zero voxels) for witness and replay tiles; bridge
slabs are used as recorded. Augmentations: quarter turns and horizontal flip in the plane, gain and shift of the
normalised intensities; the layer order is never flipped.
Failure (rule 5): crash (out of memory included: the Dice is taken over the whole batch, so the batch is not split),
non-finite loss 100 steps in a row, or non-finite weights at the end -> the arm is rerun once identically; a second
failure is recorded and the kernel moves on. Weights get their final name only after the reload check.
"""
import hashlib, json, math, os, subprocess, sys, time, urllib.request
from pathlib import Path

import numpy as np

REPO_COMMIT = "@@REPO_COMMIT@@"
ERICNYT_COMMIT = "c322b77"
R3_SHA = "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a"
MANIFEST_SHA = "@@MANIFEST_SHA@@"   # sha256 of the data manifest, noted in the journal before the kernel is pushed
DATA = Path(os.environ.get("IDEE2_DATA", "/kaggle/input/encre3d-idee2-data"))
if not (DATA / "manifest.json").exists():   # Kaggle mount layouts vary: find the folder that holds plan.npz
    import glob
    _c = sorted({str(Path(p).parent) for p in glob.glob("/kaggle/input/**/plan.npz", recursive=True)})
    assert len(_c) == 1, f"data folder not found: {_c}"
    DATA = Path(_c[0])
W = Path(os.environ.get("IDEE2_OUT", "/kaggle/working"))
STEPS = int(os.environ.get("IDEE2_STEPS", "3000"))
LR = float(os.environ.get("IDEE2_LR", "2.5e-4"))
ARMS = os.environ.get("IDEE2_ARMS", "adapte,temoin").split(",")
DEVICE = os.environ.get("IDEE2_DEVICE", "cuda")
WARMUP, MOM, WD, CLIP, SMOOTH = 200, 0.99, 3e-5, 1.0, 0.5


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def setup():
    eric = W / "ericnyt"
    if not eric.exists():
        subprocess.run(["git", "clone", "-q", "https://github.com/ericnyt/vesuvius-3d-recto-stos.git", str(eric)],
                       check=True)
        subprocess.run(["git", "-C", str(eric), "checkout", "-q", ERICNYT_COMMIT], check=True)
    sys.path.insert(0, str(eric / "src"))
    wp = W / "reader-v3.pth"
    if not wp.exists():
        wp.write_bytes(urllib.request.urlopen(urllib.request.Request(
            "https://huggingface.co/domenicor046/reader-v3/resolve/main/reader-v3.pth",
            headers={"User-Agent": "recto-stos/0.1"}), timeout=600).read())
    assert sha256(wp) == R3_SHA, "reader-v3 sha256"
    return wp


def mad_norm(t):
    """per-tile robust normalisation of a uint8 tile (D, H, W) -> float32, zero where the tile is 0."""
    t = t.astype(np.float32)
    nz = t > 0
    if nz.sum() < 64:
        return np.zeros_like(t)
    v = t[nz]
    lo, hi = np.percentile(v, [1.0, 99.0])
    c = np.clip(v, lo, hi)
    med = float(np.median(c))
    mad = float(np.median(np.abs(c - med)))
    sc = 1.4826 * mad
    if sc < max(1e-5, 0.1 * float(np.std(c))):
        sc = max(float(np.std(c)), 1e-4)
    out = (np.clip(t, lo, hi) - med) / sc
    return np.where(nz, out, 0.0).astype(np.float32)


def augment(x, y, rot, flip, gain, shift):
    x = np.rot90(x, int(rot), axes=(-2, -1))
    y = np.rot90(y, int(rot), axes=(-2, -1))
    if flip:
        x, y = x[..., ::-1], y[..., ::-1]
    return np.ascontiguousarray(x * gain + shift, dtype=np.float32), np.ascontiguousarray(y)


def batch(arm, s, D, plan):
    xs, ys = [], []
    for j in range(4):
        i = int(plan["bridge"][s, j])
        if arm == "adapte":
            x, y = D["bridge_slab"][i].astype(np.float32), D["bridge_lab"][i]
        else:
            x, y = mad_norm(D["witness_img"][i]), D["witness_lab"][i]
        x, y = augment(x, y, plan["rot"][s, j], plan["flip"][s, j], plan["gain"][s, j], plan["shift"][s, j])
        xs.append(x); ys.append(y)
    for j in range(4):
        i, jit = int(plan["replay"][s, j]), int(plan["jitter"][s, j])
        x = mad_norm(D["replay_img"][i][2 + jit: 2 + jit + 17])
        x, y = augment(x, D["replay_lab"][i], plan["rot"][s, 4 + j], plan["flip"][s, 4 + j],
                       plan["gain"][s, 4 + j], plan["shift"][s, 4 + j])
        xs.append(x); ys.append(y)
    return np.stack(xs)[:, None], np.stack(ys)


def lr_at(s):
    if s < WARMUP:
        return LR * (s + 1) / WARMUP
    p = (s - WARMUP) / max(1, STEPS - WARMUP)
    return LR * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))


def loss_fn(torch, logit, y):
    m = (y < 2).float()
    t = (y == 1).float()
    tgt = t * (1 - SMOOTH) + 0.5 * SMOOTH
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logit, tgt, reduction="none")
    n = m.sum().clamp(min=1.0)
    bce = (bce * m).sum() / n
    p = torch.sigmoid(logit) * m
    dice = 1.0 - (2.0 * (p * t).sum() + 1.0) / (p.sum() + (t * m).sum() + 1.0)
    return bce + dice, bce, dice


def train_arm(arm, wp, D, plan, log):
    import torch
    from recto_stos.crop_recto_bridge import load_whitelisted_25d_reader
    torch.manual_seed(42)
    model, _ = load_whitelisted_25d_reader(str(wp), device=DEVICE)
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOM, nesterov=True, weight_decay=WD)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")
    bad, t0, hist = 0, time.time(), []
    for s in range(STEPS):
        for g in opt.param_groups:
            g["lr"] = lr_at(s)
        x, y = batch(arm, s, D, plan)
        x = torch.from_numpy(x).to(DEVICE)
        y = torch.from_numpy(y.astype(np.int64)).to(DEVICE)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=DEVICE == "cuda"):
            logit = model(x)[:, 0]
        loss, bce, dice = loss_fn(torch, logit.float(), y)
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            bad += 1
            if bad >= 100:
                raise RuntimeError("non-finite loss 100 steps in a row")
            continue
        bad = 0
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        scaler.step(opt)
        scaler.update()
        hist.append([s, float(loss.detach()), float(bce.detach()), float(dice.detach()), lr_at(s)])
        if s % 50 == 0 or s == STEPS - 1:
            print(f"[{arm}] step {s} loss {float(loss):.4f} bce {float(bce):.4f} dice {float(dice):.4f} "
                  f"lr {lr_at(s):.2e} {time.time() - t0:.0f}s", flush=True)
    sd = {k: v.detach().float().cpu() for k, v in model.state_dict().items()}
    assert all(torch.isfinite(v).all() for v in sd.values()), "non-finite weights"
    cfg = torch.load(str(wp), map_location="cpu", weights_only=False).get("config", {})
    out = W / f"reader-v3-idee2-{arm}.pth"
    tmp = W / f"unchecked-{arm}.pth"
    torch.save({"model": sd, "config": cfg}, str(tmp))
    # reload check: the bridge's own loader gives back the same weights, and the output differs from reader-v3
    m2, _ = load_whitelisted_25d_reader(str(tmp), device="cpu")
    same = all(torch.equal(m2.state_dict()[k].float(), sd[k]) for k in sd)
    r3, _ = load_whitelisted_25d_reader(str(wp), device="cpu")
    xb = torch.from_numpy(D["bridge_slab"][0].astype(np.float32))[None, None]
    with torch.no_grad():
        diff = float((m2(xb) - r3(xb)).abs().max())
    rec = {"arm": arm, "steps": STEPS, "sha256": sha256(tmp), "reload_identical": same, "max_abs_diff_vs_r3": diff,
           "seconds": time.time() - t0, "final_loss": hist[-1] if hist else None}
    np.save(W / f"loss_{arm}.npy", np.asarray(hist, np.float32))
    log[arm] = rec
    print(json.dumps(rec), flush=True)
    assert same and diff > 0, rec
    tmp.rename(out)   # only checked weights get the final name


def main():
    import torch
    wp = setup()
    if not MANIFEST_SHA.startswith("@@"):
        assert sha256(DATA / "manifest.json") == MANIFEST_SHA, "data manifest is not the journaled one"
    man = json.load(open(DATA / "manifest.json"))
    got = {f: sha256(DATA / f) for f in man["files"]}
    bad = [f for f in man["files"] if got[f] != man["files"][f]]
    assert not bad, f"data files changed: {bad}"
    D = {k: np.load(DATA / f"{k}.npy", mmap_mode="r") for k in
         ("bridge_slab", "bridge_lab", "witness_img", "witness_lab", "replay_img", "replay_lab")}
    plan = dict(np.load(DATA / "plan.npz"))
    assert plan["bridge"].shape[0] >= STEPS
    log = {"repo_commit": REPO_COMMIT, "data_sha256": got, "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "steps": STEPS, "lr": LR, "arms": ARMS}
    for arm in ARMS:
        for attempt in (1, 2):
            try:
                train_arm(arm, wp, D, plan, log)
                log[arm]["attempt"] = attempt
                break
            except Exception as e:  # noqa: BLE001
                log.setdefault("failures", []).append({"arm": arm, "attempt": attempt, "error": repr(e)})
                print("FAILED", arm, attempt, repr(e), flush=True)
        (W / "train_log.json").write_text(json.dumps(log, indent=1))
    (W / "train_log.json").write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
