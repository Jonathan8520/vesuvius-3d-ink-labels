"""Second, independent check of the point -> render pixel mapping (0841-rc, 1447-rc): CT read directly at the
point (trilinear, level 0) against the render's middle layer (d = 0, odd layer count) or two middle layers (d = +-0.5) at the point's pixel. A wrong pixel
would give a correlation near 0; the right one, high. Also against a pixel shifted by 8 px (control)."""
import sys, json, numpy as np
sys.path.insert(0, "/home/user/vesuvius-3d-ink-labels/tools")
from build_r3_labels import Chunks
pts, url, pattern = sys.argv[1], sys.argv[2], sys.argv[3]
d = np.load(pts)
rng = np.random.default_rng(0)
ch = Chunks(url)
for g, (r0, r1, c0, c1) in enumerate(d["win"]):
    m = np.nonzero((d["group"] == g) & d["rc_ok"])[0]
    m = rng.choice(m, min(3000, len(m)), replace=False)
    zarr_dir = pattern.format(g=g)
    za = json.load(open(f"{zarr_dir}/0/.zarray")); S, T = za["shape"][0], za["chunks"][1]
    def render_at(rr, cc):
        out = np.full(len(rr), np.nan)
        for i, (r, c) in enumerate(zip(rr - r0, cc - c0)):
            if 0 <= r < r1 - r0 and 0 <= c < c1 - c0:
                b = np.fromfile(f"{zarr_dir}/0/0/{r // T}/{c // T}", np.uint8).reshape(S, T, T)
                out[i] = (b[S // 2, r % T, c % T] if S % 2 else b[S // 2 - 1:S // 2 + 1, r % T, c % T].mean())  # d = 0 (odd S) or +-0.5
        return out
    ct = ch.sample(d["zyx"][m].astype(np.float64))
    rc = d["rc"][m]
    rv = render_at(rc[:, 0], rc[:, 1])
    sh = render_at(rc[:, 0] + 8, rc[:, 1] + 8)
    ok = np.isfinite(rv) & np.isfinite(sh)
    print(f"group {g}: n {ok.sum()}, corr(CT at point, render at pixel) {np.corrcoef(ct[ok], rv[ok])[0, 1]:.3f}, "
          f"shifted 8 px {np.corrcoef(ct[ok], sh[ok])[0, 1]:.3f}, mean abs diff {np.abs(ct[ok] - rv[ok]).mean():.1f} "
          f"(CT mean {ct[ok].mean():.1f})", flush=True)
