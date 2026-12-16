import numpy as np
from PIL import Image
DL = '/tmp/claude-0/s/464152736277/scratchpad/dl'
lab = np.array(Image.open(f'{DL}/w074/origin_label.png')); ct = np.array(Image.open(f'{DL}/prodigle/ct_surface_layer20.png')).astype(np.float32)
def blk(a, b=35):
    h, w = a.shape[0] // b * b, a.shape[1] // b * b
    return a[:h, :w].reshape(h // b, b, w // b, b).mean((1, 3))
C = blk(ct)
for name, L in (('flip', lab[::-1]), ('noflip', lab)):
    papy = (L != 255).astype(np.float32); B = blk(papy)
    r = np.corrcoef(B.ravel(), C.ravel())[0, 1]
    m = {int(c): float(ct[L == c].mean()) for c in (0, 1, 2, 255)}
    print(name, 'corr(block papyrus-mask, block CT)=%.3f' % r, 'mean CT by class', {k: round(v, 1) for k, v in m.items()})
