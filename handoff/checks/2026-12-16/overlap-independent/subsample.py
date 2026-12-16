# distance from the 1-in-4 eval grid points (as tools/make_eval_points.py 0306b-w074 builds them) to the [-64,+128) footprints
import json, time, numpy as np, tifffile
from PIL import Image
from scipy.spatial import cKDTree
DL = '/tmp/claude-0/s/464152736277/scratchpad/dl'; VX = 0.00864; t0 = time.time()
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
claim = load_mesh(f'{DL}/claimmesh')
R, C = np.mgrid[0:4900:4, 0:7780:4]; R, C = R.ravel(), C.ravel(); cls = L[R, C]
k = (cls == 0) | (cls == 1); R, C, cls = R[k], C[k], cls[k]
p, ok = px2xyz(claim, R, C)
print('grid labelled', len(R), 'ink', int((cls == 1).sum()), 'with mesh', int(ok.sum()), 'ink with mesh', int((cls[ok] == 1).sum()))
tree = cKDTree(p[ok])
T = np.load(f'{DL}/prodigle/ez_training_tiles.npz'); tiles = T['tiles']; regions = [str(r) for r in T['regions']]
TR = json.load(open(f'{DL}/prodigle/ez_tile_regions.json'))
res = {}
for ext in ((-64, 128), (-32, 96), (0, 64)):
    a, b = ext; best = np.inf
    for ri, r in enumerate(regions):
        if r not in ('w052', 'w053', 'A6'): continue
        M = load_mesh(f'{DL}/prodigle/m_{r}'); oy, ox = TR['where'][r]['offset_yx']
        Y = tiles[tiles[:, 0] == ri, 1].astype(np.int64); X = tiles[tiles[:, 0] == ri, 2].astype(np.int64)
        by, bx = Y.min() + a, X.min() + a; H, W = int(Y.max() + b - by), int(X.max() + b - bx)
        D = np.zeros((H + 1, W + 1), np.int32)
        np.add.at(D, (Y + a - by, X + a - bx), 1); np.add.at(D, (Y + a - by, X + b - bx), -1)
        np.add.at(D, (Y + b - by, X + a - bx), -1); np.add.at(D, (Y + b - by, X + b - bx), 1)
        mask = D.cumsum(0).cumsum(1)[:H, :W] > 0; del D
        ys, xs = np.nonzero(mask[::2, ::2]); ys *= 2; xs *= 2
        q, okq = px2xyz(M, ys + by, xs + bx, oy, ox)
        d, _ = tree.query(q[okq], k=1, workers=2, distance_upper_bound=4.0 / VX)
        dm = float(d.min() * VX); best = min(best, dm); res[f'{ext}_{r}'] = round(dm, 4)
        print(ext, r, round(dm, 4), f'{time.time()-t0:.0f}s', flush=True)
    res[f'{ext}_min'] = round(best, 4)
print(res)
