# Independent re-derivation of min 3D distance: w074 labelled pixels (on Prodigle V5Rc render) -> Prodigle training tile footprints.
import json, sys, time
import numpy as np, tifffile
from PIL import Image
from scipy.spatial import cKDTree

DL = '/tmp/claude-0/s/464152736277/scratchpad/dl'
OUT = '/tmp/claude-0/s/464152736277/scratchpad/verify/overlap-independent'
VX = 0.00864
BOUND_MM = 5.0
t0 = time.time()

def load_mesh(d):
    P = np.stack([tifffile.imread(f'{d}/{a}.tif').astype(np.float64) for a in 'xyz'], -1)
    s = float(json.load(open(f'{d}/meta.json'))['scale'][0])
    return P, np.all(P > 0, -1), s

def px2xyz(M, ys, xs, oy=0, ox=0):
    P, V, s = M; H, W = V.shape
    gy = (np.asarray(ys, np.float64) + oy) * s; gx = (np.asarray(xs, np.float64) + ox) * s
    i = np.clip(np.floor(gy).astype(np.int64), 0, H - 2); j = np.clip(np.floor(gx).astype(np.int64), 0, W - 2)
    a = (gy - i)[:, None]; b = (gx - j)[:, None]
    ok = (gy >= 0) & (gx >= 0) & (gy <= H - 1) & (gx <= W - 1) & V[i, j] & V[i + 1, j] & V[i, j + 1] & V[i + 1, j + 1]
    p = (1 - a) * (1 - b) * P[i, j] + a * (1 - b) * P[i + 1, j] + (1 - a) * b * P[i, j + 1] + a * b * P[i + 1, j + 1]
    p[~ok] = np.nan
    return p, ok

res = {}
lab = np.array(Image.open(f'{DL}/w074/origin_label.png'))
res['label_shape'] = list(lab.shape); res['label_dtype'] = str(lab.dtype)
u, c = np.unique(lab, return_counts=True); res['label_classes'] = {int(k): int(v) for k, v in zip(u, c)}
claim = load_mesh(f'{DL}/claimmesh')
res['claim_grid'] = list(claim[1].shape); res['claim_scale'] = claim[2]

def label_points(flip):
    L = lab[::-1] if flip else lab
    ys, xs = np.nonzero((L == 0) | (L == 1))
    p, ok = px2xyz(claim, ys, xs)
    return p[ok], ys, xs, ok, L

lp, lys, lxs, lok, Lf = label_points(True)
res['labelled_px'] = int(len(lys)); res['labelled_px_no_mesh'] = int((~lok).sum())
res['labelled_bbox_render_yx_flipped'] = [int(lys.min()), int(lys.max()), int(lxs.min()), int(lxs.max())]
# claim frame u,v of the labelled area (render px -> u=-36+x/115.741, v=-21+y/115.741)
K = 115.741
res['labelled_uv_mm'] = dict(u=[round(-36 + lxs.min() / K, 3), round(-36 + lxs.max() / K, 3)], v=[round(-21 + lys.min() / K, 3), round(-21 + lys.max() / K, 3)])
ltree = cKDTree(lp)
print("label pts", len(lp), 'no mesh', res['labelled_px_no_mesh'], f'{time.time()-t0:.0f}s', flush=True)

# (b) label inside zone
zp = np.load(f'{DL}/prodigle/zone.npz')
res['zone_keys'] = list(zp.files)
zpts = zp['pts'].astype(np.float64); res['zone_n'] = int(len(zpts))
ztree = cKDTree(zpts)
dz, _ = ztree.query(lp, k=1, workers=2)
dz = dz * VX
res['label_to_zone_mm'] = dict(max=round(float(dz.max()), 4), p99=round(float(np.percentile(dz, 99)), 4), median=round(float(np.median(dz)), 4),
                               n_over_0p105=int((dz > 0.105).sum()), n_over_0p05=int((dz > 0.05).sum()))
# per class
for cl in (0, 1):
    m = (Lf[lys[lok], lxs[lok]] == cl)
    res[f'label_to_zone_mm_class{cl}_max'] = round(float(dz[m].max()), 4)
del ztree
print('zone', res['label_to_zone_mm'], f'{time.time()-t0:.0f}s', flush=True)

T = np.load(f'{DL}/prodigle/ez_training_tiles.npz')
tiles = T['tiles']; regions = [str(r) for r in T['regions']]
TR = json.load(open(f'{DL}/prodigle/ez_tile_regions.json'))
res['tiles_total'] = int(len(tiles)); res['tiles_per_region'] = {r: int((tiles[:, 0] == i).sum()) for i, r in enumerate(regions)}
meshes = {r: load_mesh(f'{DL}/prodigle/m_{r}') for r in regions}

def footprint_min(tree, ext, step=4, thr_refine=0.15, tag=''):
    a, b = ext
    out = {}
    best = (np.inf, None)
    for ri, r in enumerate(regions):
        Y = tiles[tiles[:, 0] == ri, 1].astype(np.int64); X = tiles[tiles[:, 0] == ri, 2].astype(np.int64)
        oy, ox = TR['where'][r]['offset_yx']
        by, bx = Y.min() + a, X.min() + a
        H, W = int(Y.max() + b - by), int(X.max() + b - bx)
        D = np.zeros((H + 1, W + 1), np.int32)
        np.add.at(D, (Y + a - by, X + a - bx), 1); np.add.at(D, (Y + a - by, X + b - bx), -1)
        np.add.at(D, (Y + b - by, X + a - bx), -1); np.add.at(D, (Y + b - by, X + b - bx), 1)
        mask = D.cumsum(0).cumsum(1)[:H, :W] > 0; del D
        cy, cx = np.nonzero(mask[::step, ::step]); cy = cy * step; cx = cx * step
        p, ok = px2xyz(meshes[r], cy + by, cx + bx, oy, ox)
        d = np.full(len(cy), np.inf)
        d[ok], _ = tree.query(p[ok], k=1, workers=2, distance_upper_bound=BOUND_MM / VX)
        d *= VX
        dmin_c = float(d.min())
        if not np.isfinite(dmin_c):
            out[r] = dict(min_mm=None, note=f'no footprint point within {BOUND_MM} mm', footprint_px=int(mask.sum()), coarse_pts=int(len(cy)), coarse_no_mesh=int((~ok).sum()))
            print(tag, ext, r, 'none within bound', f'{time.time()-t0:.0f}s', flush=True); continue
        # refine at 1 px around coarse candidates
        sel = np.nonzero(d < dmin_c + thr_refine)[0]
        ry, rx = [], []
        for k in sel:
            yy, xx = np.mgrid[cy[k] - step:cy[k] + step + 1, cx[k] - step:cx[k] + step + 1]
            yy = yy.ravel(); xx = xx.ravel()
            g = (yy >= 0) & (xx >= 0) & (yy < H) & (xx < W)
            yy, xx = yy[g], xx[g]; g = mask[yy, xx]; ry.append(yy[g]); rx.append(xx[g])
        ry = np.concatenate(ry); rx = np.concatenate(rx)
        q = np.unique(ry * (W + 1) + rx); ry, rx = q // (W + 1), q % (W + 1)
        p2, ok2 = px2xyz(meshes[r], ry + by, rx + bx, oy, ox)
        d2, idx2 = tree.query(p2[ok2], k=1, workers=2, distance_upper_bound=BOUND_MM / VX); d2 *= VX
        k2 = int(np.argmin(d2)); dmin = float(d2[k2])
        py, px_ = int(ry[ok2][k2] + by), int(rx[ok2][k2] + bx)
        # which tile(s) contain the closest footprint pixel
        tin = np.nonzero((Y + a <= py) & (py < Y + b) & (X + a <= px_) & (px_ < X + b))[0]
        li = int(idx2[k2])
        out[r] = dict(min_mm=round(dmin, 4), coarse_min_mm=round(dmin_c, 4), footprint_px=int(mask.sum()), coarse_pts=int(len(cy)),
                      coarse_no_mesh=int((~ok).sum()), refined_pts=int(ok2.sum()),
                      closest_render_px_yx=[py, px_], closest_tiles_topleft=[[int(Y[t]), int(X[t])] for t in tin[:3]],
                      closest_label_render_px_yx=[int(lys[lok][li]), int(lxs[lok][li])] if tree is ltree else None,
                      closest_xyz=[round(float(v), 1) for v in p2[ok2][k2]])
        if dmin < best[0]: best = (dmin, r)
        print(tag, ext, r, out[r]['min_mm'], out[r]['coarse_min_mm'], f'{time.time()-t0:.0f}s', flush=True)
    return dict(per_region=out, min_mm=round(best[0], 4), region=best[1])

res['ext_m64_p128'] = footprint_min(ltree, (-64, 128), tag='label')
res['ext_m32_p96_ssr_window'] = footprint_min(ltree, (-32, 96), tag='label')
res['ext_0_64_tile'] = footprint_min(ltree, (0, 64), tag='label')
json.dump(res, open(f'{OUT}/overlap_result.json', 'w'), indent=1)

# sensitivity: no row flip
lp0, _, _, ok0, _ = label_points(False)
t0tree = cKDTree(lp0)
res['NOFLIP_ext_m64_p128'] = footprint_min(t0tree, (-64, 128), tag='noflip')
json.dump(res, open(f'{OUT}/overlap_result.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict) or 'min_mm' in v or k.startswith('label')}, indent=1, default=str))
