# 3D ink predictions of stos-family checkpoints on boxes of public 9 um scans (Kaggle GPU script).
#
# Reads the uncompressed level-0 chunks from the public bucket, runs each checkpoint with the window-and-blend
# scheme of vesuvius.ink_detection.stos.infer.infer_bbox (Gaussian weights in logit space, output stride 4, 8x8 mask
# tiles), and writes per region: the probability grid (npz), XZ / XY slice plates, and "face-flattened" maps that
# follow the outer face of the papyrus (useful where the sheets lie roughly parallel to it).
# The network code is ScrollPrize/villa vesuvius/src/vesuvius/ink_detection/stos/model.py (MIT), fetched at a pinned
# commit. CT data: "Vesuvius Challenge - CT Scans of Herculaneum Papyri", CC BY-NC 4.0.
import hashlib
import json
import os
import sys
import time
import types
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

WORK = os.environ.get("OUT_DIR", "/kaggle/working")
os.makedirs(WORK, exist_ok=True)
T0 = time.time()
LOG = open(os.path.join(WORK, "log.txt"), "a")


def log(*a):
    line = f"[{time.time() - T0:7.0f}s] " + " ".join(str(x) for x in a)
    print(line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()


VILLA_COMMIT = "c7de81c8636873ab51e2d16b2b1bedc640914077"
MODEL_URL = f"https://raw.githubusercontent.com/ScrollPrize/villa/{VILLA_COMMIT}/vesuvius/src/vesuvius/ink_detection/stos/model.py"
BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
CHECKPOINTS = {
    "base": ("https://huggingface.co/scrollprize/stos/resolve/38deedbfaee18939b94ecaac7fc7d9d2bd493e6a/stos-25.57m-linear-fs4.pt",
             "6f6e11ce85b8f0fa744e4d1630354747669bd83b2e9136248b095184558f94ba"),
    "v8b": ("https://huggingface.co/AndreBurnt/stos-9um-3d-ink/resolve/9df48e16e2fc901f0dfdf41a263220bb6f4e177a/stos_9um_v8b_ema.pt",
            "962646990a5e993e5aa9d5e4d36f7034e1dd20b272853f6accb42a931daf1093"),
}
V846A = "PHerc0846A/volumes/20250728152254-9.362um-1.2m-113keV-masked.zarr"
# Boxes [z0, y0, x0, z1, y1, x1] in level-0 voxels. "face": side of the outer face along y ("low" = small y).
REGIONS = json.loads(os.environ.get("REGIONS_JSON", "null")) or [
    {"name": "846A_A", "volume": V846A, "box": [12816, 3136, 3216, 13584, 3648, 3984], "face": "low"},
    {"name": "846A_B", "volume": V846A, "box": [12216, 3008, 2416, 12984, 3520, 3184], "face": "low"},
    {"name": "846A_C", "volume": V846A, "box": [13116, 3008, 4216, 13884, 3520, 4984], "face": "low"},
    {"name": "846A_D", "volume": V846A, "box": [11916, 2976, 3016, 12684, 3488, 3784], "face": "low"},
]
SIDE = int(os.environ.get("SIDE", "256"))
STEP = int(os.environ.get("STEP", "128"))
MODELS = os.environ.get("MODELS", "base,v8b").split(",")
MASK_TILE = 8
OS = 4  # output stride


def fetch(url, path, sha=None):
    if not os.path.exists(path):
        log("download", url)
        urllib.request.urlretrieve(url, path)
    if sha:
        h = hashlib.sha256(open(path, "rb").read()).hexdigest()
        if h != sha:
            raise SystemExit(f"sha256 mismatch for {path}: {h}")
    return path


def import_model_module():
    src = urllib.request.urlopen(MODEL_URL, timeout=120).read().decode()
    mod = types.ModuleType("stos_model")
    mod.__file__ = "stos_model.py"
    sys.modules["stos_model"] = mod
    exec(compile(src, "stos_model.py", "exec"), mod.__dict__)
    return mod


def read_box(volume, z0, y0, x0, z1, y1, x1, workers=16):
    import requests
    s = requests.Session()
    meta = s.get(f"{BASE}{volume}/0/.zarray", timeout=60).json()
    c = meta["chunks"][0]
    out = np.zeros((z1 - z0, y1 - y0, x1 - x0), np.uint8)
    jobs = [(a, b, d) for a in range(max(0, z0) // c, (z1 - 1) // c + 1) for b in range(max(0, y0) // c, (y1 - 1) // c + 1)
            for d in range(max(0, x0) // c, (x1 - 1) // c + 1)]

    def get(j):
        r = s.get(f"{BASE}{volume}/0/{j[0]}/{j[1]}/{j[2]}", timeout=180)
        return j, (np.frombuffer(r.content, np.uint8).reshape(c, c, c) if r.status_code == 200 else None)

    with ThreadPoolExecutor(workers) as ex:
        for (a, b, d), arr in ex.map(get, jobs):
            if arr is None:
                continue
            za, ya, xa = a * c, b * c, d * c
            sz = slice(max(z0, za), min(z1, za + c)); sy = slice(max(y0, ya), min(y1, ya + c)); sx = slice(max(x0, xa), min(x1, xa + c))
            out[sz.start - z0:sz.stop - z0, sy.start - y0:sy.stop - y0, sx.start - x0:sx.stop - x0] = \
                arr[sz.start - za:sz.stop - za, sy.start - ya:sy.stop - ya, sx.start - xa:sx.stop - xa]
    return out, meta["shape"]


def tile_validity(raw_BDHW):
    B, D, H, W = raw_BDHW.shape
    t = MASK_TILE
    holds = raw_BDHW.reshape(B, D, H // t, t, W // t, t).amax(dim=(3, 5)) != 0
    return holds.repeat_interleave(t, dim=2).repeat_interleave(t, dim=3)


def gaussian_window(side, reach, device):
    sigma = side / 8.0
    centers = torch.arange(reach, dtype=torch.float32, device=device) * float(OS) + (OS - 1) / 2.0
    g = torch.exp(-((centers - (side - 1) / 2.0) ** 2) / (2.0 * sigma ** 2))
    return g[:, None, None] * g[None, :, None] * g[None, None, :]


def tile_starts(start, stop, span, step):
    starts = list(range(start, max(start + 1, stop - span + 1), step))
    last = max(start, stop - span)
    if starts[-1] < last:
        starts.append(last)
    return starts


def shifted_field_logits(M, model, field):
    B, C, D, H, W = field.shape
    logit = M.ink_logits(model.ink, field.permute(0, 2, 3, 4, 1).reshape(-1, C)).view(B, D, H, W)
    a = (OS - 1) / (2.0 * OS); b = 1.0 - a
    out = b * logit[:, :-1] + a * logit[:, 1:]
    out = b * out[:, :, :-1] + a * out[:, :, 1:]
    return b * out[:, :, :, :-1] + a * out[:, :, :, 1:]


def infer_box(M, model, vol, origin, device, amp_dtype):
    """vol: uint8 array holding the box (already padded with SIDE/2 context and aligned to the 8-voxel tiles)."""
    Z, Y, X = vol.shape
    span = SIDE // OS - 1
    cz1, cy1, cx1 = Z // OS, Y // OS, X // OS
    sz_ = tile_starts(0, cz1, span, STEP // OS); sy_ = tile_starts(0, cy1, span, STEP // OS); sx_ = tile_starts(0, cx1, span, STEP // OS)
    total = np.zeros((cz1, cy1, cx1), np.float32); weight = np.zeros_like(total)
    win = gaussian_window(SIDE, span, device).cpu().numpy()
    grid = [(a, b, c) for a in sz_ for b in sy_ for c in sx_]
    nan_fallbacks = 0
    with torch.no_grad():
        for (a, b, c) in grid:
            raw = vol[a * OS:a * OS + SIDE, b * OS:b * OS + SIDE, c * OS:c * OS + SIDE]
            if raw.shape != (SIDE, SIDE, SIDE):
                raw = np.pad(raw, [(0, SIDE - raw.shape[0]), (0, SIDE - raw.shape[1]), (0, SIDE - raw.shape[2])])
            raw_t = torch.from_numpy(np.ascontiguousarray(raw))[None].to(device)
            valid = tile_validity(raw_t)
            if not valid.any():
                continue
            ct = torch.where(valid, raw_t.float() / 255.0, 0.0)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                field = model(ct, valid)
            if not torch.isfinite(field).all():
                nan_fallbacks += 1
                field = model(ct, valid)
            logit = shifted_field_logits(M, model, field.float()).cpu().numpy()[0]
            lim = span * OS
            vmask = valid[:, :lim, :lim, :lim].reshape(1, span, OS, span, OS, span, OS).any(dim=(2, 4, 6)).cpu().numpy()[0]
            oz1, oy1, ox1 = min(cz1, a + span), min(cy1, b + span), min(cx1, c + span)
            lz, ly, lx = oz1 - a, oy1 - b, ox1 - c
            w = np.where(vmask[:lz, :ly, :lx], win[:lz, :ly, :lx], 0.0)
            total[a:oz1, b:oy1, c:ox1] += w * logit[:lz, :ly, :lx]
            weight[a:oz1, b:oy1, c:ox1] += w
    prob = np.zeros_like(total)
    seen = weight > 0
    prob[seen] = 1.0 / (1.0 + np.exp(-np.clip(total[seen] / weight[seen], -40, 40)))
    return prob, len(grid), nan_fallbacks


def face_map(ct, face):
    from scipy.ndimage import gaussian_filter
    m = gaussian_filter(ct.astype(np.float32), 2) > 70
    if face == "low":
        ys = np.argmax(m, axis=1).astype(np.float32)
    else:
        ys = (m.shape[1] - 1 - np.argmax(m[:, ::-1, :], axis=1)).astype(np.float32)
    return gaussian_filter(ys, 8)


def plates(name, ct, probs, face, out):
    from PIL import Image
    from scipy.ndimage import map_coordinates
    nz = ct[ct > 0]
    lo, hi = (np.percentile(nz, [1, 99.5]) if nz.size else (0, 255))
    g = lambda a: np.clip((a.astype(np.float32) - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    pv = lambda p: (np.clip(p, 0, 1) * 255).astype(np.uint8)
    ys = face_map(ct, face)
    Z, Y, X = ct.shape
    zz, xx = np.meshgrid(np.arange(Z), np.arange(X), indexing="ij")
    rows = []
    for d in (8, 16, 24, 32, 48, 64):
        yi = ys + (d if face == "low" else -d)
        ct_l = map_coordinates(ct.astype(np.float32), [zz, yi, xx], order=1)
        tiles = [g(ct_l)]
        for key in probs:
            p = probs[key]
            # probability grid cell j is centred at level-0 coordinate 4j + 1.5
            pl = map_coordinates(p, [(zz - 1.5) / OS, (yi - 1.5) / OS, (xx - 1.5) / OS], order=1, mode="nearest")
            tiles.append(pv(pl))
        rows.append(np.concatenate([np.pad(t, ((0, 4), (0, 4)), constant_values=255) for t in tiles], 1))
        Image.fromarray(rows[-1]).save(os.path.join(out, f"{name}_face_d{d:03d}.png"))
    Image.fromarray(np.concatenate(rows[:4], 0)).resize((rows[0].shape[1] // 2, sum(r.shape[0] for r in rows[:4]) // 2)).save(os.path.join(out, f"{name}_face_plate.png"))
    # band max over depths 4..40 below the face
    for key in probs:
        p = probs[key]
        acc = np.zeros((Z, X), np.float32)
        for d in range(4, 41, 2):
            yi = ys + (d if face == "low" else -d)
            acc = np.maximum(acc, map_coordinates(p, [(zz - 1.5) / OS, (yi - 1.5) / OS, (xx - 1.5) / OS], order=1, mode="nearest"))
        Image.fromarray(pv(acc)).save(os.path.join(out, f"{name}_{key}_bandmax.png"))
        np.save(os.path.join(out, f"{name}_{key}_bandmax.npy"), acc.astype(np.float16))
    np.save(os.path.join(out, f"{name}_face_y.npy"), ys.astype(np.float32))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = None
    if device.type == "cuda":
        amp = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    log("device", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "", "amp", amp, "torch", torch.__version__)
    M = import_model_module()
    models = {}
    for key in MODELS:
        url, sha = CHECKPOINTS[key]
        path = fetch(url, os.path.join(WORK, os.path.basename(url)), sha)
        model, ck = M.load_checkpoint(path, device=device)
        model.eval()
        models[key] = model
        log("loaded", key, "view_side", model.config.view_side, "field_stride", model.config.field_stride)
        os.remove(path)
    summary = []
    for reg in REGIONS:
        z0, y0, x0, z1, y1, x1 = reg["box"]
        pad = SIDE // 2
        bz0, by0, bx0 = (z0 - pad) // 8 * 8, (y0 - pad) // 8 * 8, (x0 - pad) // 8 * 8
        bz1, by1, bx1 = -(-(z1 + pad) // 8) * 8, -(-(y1 + pad) // 8) * 8, -(-(x1 + pad) // 8) * 8
        t = time.time()
        vol, shape = read_box(reg["volume"], max(0, bz0), max(0, by0), max(0, bx0), bz1, by1, bx1)
        log(reg["name"], "read", vol.shape, f"{time.time() - t:.0f}s", "nonzero", round(float((vol > 0).mean()), 3))
        oz, oy, ox = max(0, bz0), max(0, by0), max(0, bx0)
        probs = {}
        for key, model in models.items():
            t = time.time()
            prob, n, nf = infer_box(M, model, vol, (oz, oy, ox), device, amp)
            log(reg["name"], key, "windows", n, "nan_fallbacks", nf, f"{time.time() - t:.0f}s")
            # crop back to the requested box (stride-4 grid)
            cz0, cy0, cx0 = (z0 - oz) // OS, (y0 - oy) // OS, (x0 - ox) // OS
            cz1, cy1, cx1 = (z1 - oz) // OS, (y1 - oy) // OS, (x1 - ox) // OS
            probs[key] = prob[cz0:cz1, cy0:cy1, cx0:cx1]
            np.savez_compressed(os.path.join(WORK, f"{reg['name']}_{key}_prob_s4.npz"), prob=(probs[key] * 255).astype(np.uint8),
                                origin_zyx=np.array([z0, y0, x0]), stride=OS, note="cell j centred at origin + 4j + 1.5")
            summary.append({"region": reg["name"], "model": key, "mean": float(probs[key].mean()), "p>0.5": float((probs[key] > 0.5).mean())})
        ct = vol[z0 - oz:z1 - oz, y0 - oy:y1 - oy, x0 - ox:x1 - ox]
        plates(reg["name"], ct, probs, reg.get("face", "low"), WORK)
        log(reg["name"], "plates done")
        del vol
    json.dump({"regions": REGIONS, "models": MODELS, "summary": summary, "villa_commit": VILLA_COMMIT,
               "seconds": round(time.time() - T0)}, open(os.path.join(WORK, "resume.json"), "w"), indent=2)
    log("done")


if __name__ == "__main__":
    main()
