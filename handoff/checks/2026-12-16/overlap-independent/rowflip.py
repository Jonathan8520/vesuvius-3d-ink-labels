import numpy as np, zarr, json
from PIL import Image
DL = '/tmp/claude-0/s/464152736277/scratchpad/dl'
z = zarr.open(f'{DL}/w074/layers.zarr', mode='r')
print('zarr', z.shape, z.chunks, z.dtype)
im = Image.open(f'{DL}/prodigle/ct_surface_layer20.png'); print('png', im.mode, im.size)
P = np.array(im); print('png arr', P.shape, P.dtype, P.min(), P.max())
if P.ndim == 3: P = P[..., 0]
Pf = P[::-1]
res = {}
for cj in (12, 13, 14, 15):
    y0, y1, x0, x1 = 9 * 256, 10 * 256, cj * 256, (cj + 1) * 256
    blk = np.asarray(z[:, y0:y1, x0:x1]).astype(np.float64)
    def corr(a, b):
        a = a.ravel() - a.mean(); b = b.ravel() - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
    r = {}
    for L in range(blk.shape[0]):
        r[L] = dict(flip=round(corr(blk[L], Pf[y0:y1, x0:x1].astype(np.float64)), 4), noflip=round(corr(blk[L], P[y0:y1, x0:x1].astype(np.float64)), 4))
    best = max(r, key=lambda k: r[k]['flip'])
    # identical values?
    eq = float(np.mean(blk[10] == Pf[y0:y1, x0:x1])); mad = float(np.mean(np.abs(blk[10] - Pf[y0:y1, x0:x1])))
    # shift search +-5 px for flip layer 10
    sh = {}
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            if y0 + dy < 0: continue
            sh[(dy, dx)] = corr(blk[10], Pf[y0 + dy:y1 + dy, x0 + dx:x1 + dx].astype(np.float64))
    bs = max(sh, key=sh.get)
    res[cj] = dict(layer10=r[10], best_layer_flip=best, best_corr=r[best]['flip'], layer9=r[9], layer11=r[11], equal_frac_l10=round(eq, 4), mean_abs_diff_l10=round(mad, 3),
                   best_shift_dy_dx=list(bs), best_shift_corr=round(sh[bs], 4), zero_shift_corr=round(sh[(0, 0)], 4), mean_png=float(Pf[y0:y1, x0:x1].mean()), mean_zarr10=float(blk[10].mean()))
    print(cj, res[cj], flush=True)
json.dump(res, open('/tmp/claude-0/s/464152736277/scratchpad/verify/overlap-independent/rowflip_result.json', 'w'), indent=1)
