"""Correlate reader-v3 846A maps (forward / reverse) with the Chen reference panel of docs/figures (stop (a) check)."""
import sys, numpy as np, tifffile
from PIL import Image
from scipy.ndimage import gaussian_filter
fig, maps = sys.argv[1], sys.argv[2:]
im = np.array(Image.open(fig).convert("L")).astype(np.float32)
ref = im[17:415]          # top panel (header rows 0..16)
h, w = ref.shape
print("panel", ref.shape)
valid = ref > 30          # grey background outside the sheet is ~61 in the jpg? keep sheet pixels by a mask below
for p in maps:
    m = tifffile.imread(p).astype(np.float32)[:2161, :5441]
    ms = np.array(Image.fromarray(m).resize((w, h), Image.BILINEAR))
    sheet = (ms > 0) & (np.abs(ref - 61) > 3)
    for sig in (0, 2):
        a = gaussian_filter(ms, sig) if sig else ms
        b = gaussian_filter(ref, sig) if sig else ref
        r = np.corrcoef(a[sheet], b[sheet])[0, 1]
        # also per text band: rows of the 3 lines (25-35 %, 45-55 %, 70-80 % of the panel)
        print(p.split("/")[-1], "sigma", sig, "r", round(float(r), 3), "n", int(sheet.sum()))
    # shift search +-6 px to see if the peak is at 0
    best = max(((np.corrcoef(np.roll(np.roll(ms, dy, 0), dx, 1)[sheet], ref[sheet])[0, 1], dy, dx)
                for dy in range(-6, 7, 2) for dx in range(-6, 7, 2)))
    print("  best shift", [round(float(best[0]), 3), best[1], best[2]])
