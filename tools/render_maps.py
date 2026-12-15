"""Draw model outputs on a render point set (tools/make_render_points.py) as flat pictures, one panel per model.

usage: python render_maps.py RENDER_SET.npz OUT_PREFIX NAME=EVAL_OUTPUT.npz [...] [--metric band_max|point]
           [--ref GROUP=PICTURE.png:FACTOR] [--title TEXT] [--flip-cols] [--width PX] [--mark-col COL ...]

EVAL_OUTPUT.npz are tools/eval_points.py outputs on that set (SET__MODEL.npz). Each panel shows the band-max
logit (maximum over normal offsets -4..+4; or the logit at the surface with --metric point), stretched between
its own 1st and 99.5th percentiles (--stretch), so models with different calibration can be compared by eye: white is ink.
A reference picture (labels or another reading) can be put on top: FACTOR is its pixel size in render pixels
(it is resized to the panel). --smooth blurs each panel (NaN-aware) before the stretch. --mark-col draws a dashed vertical line at that render column on every panel (for
example the edge of the training columns). Writes OUT_PREFIX_g{GROUP}.png per group, plus one image per model.
"""
import argparse

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def smooth(img, sigma):
    """Gaussian blur that ignores missing pixels (NaN) and keeps them missing."""
    from scipy.ndimage import gaussian_filter
    ok = np.isfinite(img)
    num = gaussian_filter(np.where(ok, img, 0.0), sigma)
    den = gaussian_filter(ok.astype(np.float32), sigma)
    return np.where(ok, num / np.maximum(den, 1e-6), np.nan)


def stretch(v, lo_pct=1.0, hi_pct=99.5):
    lo, hi = np.nanpercentile(v, [lo_pct, hi_pct])
    return np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1)


def label(img, text):
    w = img.width
    bar = Image.new("RGB", (w, 28), (20, 20, 20))
    d = ImageDraw.Draw(bar)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    d.text((8, 4), text, fill=(240, 240, 240), font=font)
    out = Image.new("RGB", (w, img.height + 28))
    out.paste(bar, (0, 0))
    out.paste(img.convert("RGB"), (0, 28))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("render_set")
    ap.add_argument("out")
    ap.add_argument("models", nargs="+")
    ap.add_argument("--metric", default="band_max", choices=("band_max", "point"))
    ap.add_argument("--ref", action="append", default=[])
    ap.add_argument("--title", default="")
    ap.add_argument("--flip-cols", action="store_true")
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--mark-col", type=int, action="append", default=[])
    ap.add_argument("--stretch", type=float, nargs=2, default=(1.0, 99.5), metavar=("LO_PCT", "HI_PCT"))
    ap.add_argument("--smooth", type=float, default=0.0, help="Gaussian sigma in render pixels (0: none)")
    a = ap.parse_args()
    R = np.load(a.render_set)
    rc, hw, grp = R["rc"], R["hw"], R["group"]
    refs = {}
    for item in a.ref:
        g, rest = item.split("=", 1)
        refs[int(g)] = rest
    panels = {}
    for spec in a.models:
        name, path = spec.split("=", 1)
        d = np.load(path)
        assert len(d["ok"]) == len(rc), f"{path} was not scored on {a.render_set}"
        L = d["logits"].astype(np.float32)
        v = L[4] if a.metric == "point" else np.where(np.isfinite(L), L, -np.inf).max(0)
        v = np.where(d["ok"] & np.isfinite(v), v, np.nan)
        panels[name] = v
    for g in np.unique(grp):
        m = grp == g
        h, w = hw[g]
        tiles = []
        if int(g) in refs:
            path, factor = refs[int(g)].rsplit(":", 1)
            ref = Image.open(path).convert("L")
            ref = ref.resize((w, h), Image.BILINEAR) if float(factor) > 0 else ref
            tiles.append(("reference", ref))
        for name, v in panels.items():
            img = np.full((h, w), np.nan, np.float32)
            img[rc[m, 0], rc[m, 1]] = v[m]
            if a.smooth > 0:
                img = smooth(img, a.smooth)
            img = np.where(np.isfinite(img), stretch(img, *a.stretch), np.nan)
            rgb = np.where(np.isnan(img)[..., None], np.array([60, 40, 40], np.uint8),
                           (np.nan_to_num(img)[..., None] * 255).astype(np.uint8).repeat(3, -1))
            tiles.append((name, Image.fromarray(rgb)))
        scale = a.width / w
        out = []
        for name, t in tiles:
            if a.flip_cols:
                t = t.transpose(Image.FLIP_LEFT_RIGHT)
            t = t.resize((a.width, max(1, round(h * scale))), Image.LANCZOS).convert("RGB")
            d = ImageDraw.Draw(t)
            for c in a.mark_col:
                x = round(((w - 1 - c) if a.flip_cols else c) * scale)
                for y0 in range(0, t.height, 12):
                    d.line([(x, y0), (x, min(t.height, y0 + 6))], fill=(255, 200, 0), width=2)
            t = label(t, f"{a.title} {name}".strip())
            t.save(f"{a.out}_g{g}_{name}.png")
            out.append(t)
        sheet = Image.new("RGB", (a.width, sum(t.height for t in out)), (0, 0, 0))
        y = 0
        for t in out:
            sheet.paste(t, (0, y))
            y += t.height
        sheet.save(f"{a.out}_g{g}.png")
        print(f"{a.out}_g{g}.png", sheet.size)


if __name__ == "__main__":
    main()
