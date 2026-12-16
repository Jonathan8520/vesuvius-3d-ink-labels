import sys, numpy as np, tifffile
src, dst, dy, dx = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
m = tifffile.imread(src)
tifffile.imwrite(dst, np.roll(m, (dy, dx), axis=(0, 1)))
