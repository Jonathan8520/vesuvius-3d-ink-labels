import json, numpy as np, tifffile
from PIL import Image
DL = '/tmp/claude-0/s/464152736277/scratchpad/dl'; VX = 0.00864
def load_mesh(d):
    P = np.stack([tifffile.imread(f'{d}/{a}.tif').astype(np.float64) for a in 'xyz'], -1)
    return P, np.all(P > 0, -1), float(json.load(open(f'{d}/meta.json'))['scale'][0])
def px2xyz(M, ys, xs, oy=0, ox=0):
    P, V, s = M; H, W = V.shape
    gy = (np.asarray(ys, np.float64) + oy) * s; gx = (np.asarray(xs, np.float64) + ox) * s
    i = np.clip(np.floor(gy).astype(np.int64), 0, H - 2); j = np.clip(np.floor(gx).astype(np.int64), 0, W - 2)
    a = (gy - i)[:, None]; b = (gx - j)[:, None]
    ok = (gy >= 0) & (gx >= 0) & (gy <= H - 1) & (gx <= W - 1) & V[i, j] & V[i + 1, j] & V[i, j + 1] & V[i + 1, j + 1]
    p = (1 - a) * (1 - b) * P[i, j] + a * (1 - b) * P[i + 1, j] + (1 - a) * b * P[i, j + 1] + a * b * P[i + 1, j + 1]
    p[~ok] = np.nan; return p, ok
L = np.array(Image.open(f'{DL}/w074/origin_label.png'))[::-1]
claim = load_mesh(f'{DL}/claimmesh'); M = load_mesh(f'{DL}/prodigle/m_w052')
print('label class at (2641,4143):', L[2641, 4143])
pa, _ = px2xyz(claim, [2641], [4143]); pb, _ = px2xyz(M, [1220], [5888])
print('pair distance mm', np.linalg.norm(pa - pb) * VX)
ys, xs = np.nonzero((L == 0) | (L == 1)); lp, ok = px2xyz(claim, ys, xs); lp = lp[ok]
# all footprint px of w052 tiles extended [-64,128) within +-100 px window of (1220,5888), full res
T = np.load(f'{DL}/prodigle/ez_training_tiles.npz'); t = T['tiles']; t = t[t[:, 0] == 1]
yy, xx = np.mgrid[1120:1321, 5788:5989]; yy = yy.ravel(); xx = xx.ravel()
inF = np.zeros(len(yy), bool)
for _, Y, X in t:
    inF |= (yy >= Y - 64) & (yy < Y + 128) & (xx >= X - 64) & (xx < X + 128)
yy, xx = yy[inF], xx[inF]; q, okq = px2xyz(M, yy, xx); q = q[okq]
# brute force: restrict label pts to within 5 mm of the window centre
near = np.linalg.norm(lp - pb, axis=1) * VX < 5; lpn = lp[near]
from scipy.spatial import cKDTree
d, _ = cKDTree(lpn).query(q, k=1)
print("kd exact min over window", d.min() * VX)
best = np.inf
for k in []:
    d = np.sqrt(((q[k:k + 2000, None, :] - lpn[None, ::1, :]) ** 2).sum(-1)).min() if len(lpn) < 20000 else None
    if d is None: break
    best = min(best, d)
print('window footprint px', len(q), 'label pts within 5 mm', len(lpn), 'brute min mm', best * VX if np.isfinite(best) else 'skipped (too many)')
