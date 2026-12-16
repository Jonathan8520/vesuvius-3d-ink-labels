"""Find the integer offset of our mesh render inside a reference render (CT only), by normalised cross-correlation."""
import sys, numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve
Image.MAX_IMAGE_PIXELS = None
ours = np.load(sys.argv[1]); step = int(sys.argv[3])
ref = np.array(Image.open(sys.argv[2])).astype(np.float32)
if len(sys.argv) > 4 and sys.argv[4] == "flip": ref = ref[::-1]
ref = ref[: ref.shape[0] // step * step, : ref.shape[1] // step * step].reshape(ref.shape[0] // step, step, ref.shape[1] // step, step).mean((1, 3))
def hp(a, m):
    a = np.where(m, a, 0); w = gaussian_filter(m.astype(float), 6) + 1e-6
    b = a - gaussian_filter(a, 6) / w
    b[~m] = 0
    return b / (b[m].std() + 1e-6)
mo = np.isfinite(ours) & (np.nan_to_num(ours) > 0); mr = ref > 0
A = hp(np.nan_to_num(ours), mo); B = hp(ref, mr)
# correlate: position of ours inside ref (ours top-left at (dy,dx) in ref, possibly negative)
num = fftconvolve(B, A[::-1, ::-1], mode="full")
cnt = fftconvolve(mr.astype(float), mo[::-1, ::-1].astype(float), mode="full")
ncc = num / np.maximum(cnt, 0.3 * cnt.max())
i = np.unravel_index(np.argmax(ncc), ncc.shape)
dy, dx = i[0] - (A.shape[0] - 1), i[1] - (A.shape[1] - 1)
s = np.sort(ncc.ravel())[::-1]
print(f"offset of ours in ref (coarse px): dy={dy} dx={dx}  -> render px dy={dy*step} dx={dx*step}; peak {s[0]:.3f}, overlap {cnt[i]/mo.sum():.2f}")
# second-best away from the peak
y, x = np.ogrid[: ncc.shape[0], : ncc.shape[1]]
far = (np.abs(y - i[0]) > 5) | (np.abs(x - i[1]) > 5)
print("best elsewhere", ncc[far].max())
