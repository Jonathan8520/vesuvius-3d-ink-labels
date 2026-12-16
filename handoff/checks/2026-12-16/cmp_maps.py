import numpy as np, tifffile, glob, sys
M = tifffile.imread(glob.glob('../train/maps/*reader-v3*')[0])[2560:3712, 4096:5248].astype(np.float32)
c = lambda a, b: np.corrcoef(a[200:-200, 200:-200].ravel(), b[200:-200, 200:-200].ravel())[0, 1]
for f in sorted(glob.glob('map_*.tif')):
    a = tifffile.imread(f).astype(np.float32)
    print(f, a.shape, a.dtype, 'range', a.min(), a.max(), '| corr with S3 team map %.3f' % c(a, M), '| mean abs diff %.1f' % np.abs(a - M)[200:-200, 200:-200].mean())
f = tifffile.imread('map_team_sv.tif').astype(np.float32); r = tifffile.imread('map_team_sv_reverse.tif').astype(np.float32)
print('mean(fwd,rev) vs S3: %.3f   max: %.3f' % (c((f + r) / 2, M), c(np.maximum(f, r), M)))
