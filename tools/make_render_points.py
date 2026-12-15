"""Point sets that cover whole surfaces, to draw model outputs as flat pictures (before/after images).

  846a MESHDIR DEPTH_TILES.json OUT.npz [STEP]     the PHerc0846A prize sheet, every STEP-th map pixel (default 4),
                                                    at the per-tile ink depth of the labels
  846b SURFACE_DIR PROVENANCE.json OUT.npz [STEP]  vincentl065's PHerc0846B z11lasagna page, every STEP-th picture
                                                    pixel (default 4), in the picture frame of that dataset
  1447 W058_DIR W060_DIR OUT.npz [STEP]             every STEP-th vertex (default 2) of the two PHerc1447 windings

Each file holds what tools/eval_points.py reads (zyx, normal, label, group; label is 0 everywhere) plus `rc`
(row, column of each point in its picture, already divided by STEP) and `hw` (picture height and width per
group). tools/render_maps.py turns eval_points outputs on these sets into images.
"""
import json
import sys

import numpy as np
import tifffile
from scipy.ndimage import map_coordinates

from make_eval_points import mesh, place


def save(out, zyx, n, grp, rc, hw):
    np.savez_compressed(out, zyx=zyx.astype(np.float32), normal=n.astype(np.float32),
                        label=np.zeros(len(zyx), np.uint8), group=grp.astype(np.int16), rc=rc.astype(np.int32),
                        hw=np.asarray(hw, np.int32))
    print(out, len(zyx), "points, pictures", hw)


def main():
    cmd = sys.argv[1]
    if cmd == "846a":
        md, dtf, out = sys.argv[2:5]
        step = int(sys.argv[5]) if len(sys.argv) > 5 else 4
        P, valid, sp = mesh(md)
        H, W = (valid.shape[0] - 1) * round(sp) + 1, (valid.shape[1] - 1) * round(sp) + 1
        R, C = np.mgrid[0:H:step, 0:W:step]
        R, C = R.ravel(), C.ravel()
        # a pixel is kept when the 4 mesh nodes around it are valid
        r0, c0 = np.floor(R / sp).astype(int), np.floor(C / sp).astype(int)
        r1, c1 = np.minimum(r0 + 1, valid.shape[0] - 1), np.minimum(c0 + 1, valid.shape[1] - 1)
        keep = valid[r0, c0] & valid[r1, c0] & valid[r0, c1] & valid[r1, c1]
        R, C = R[keep], C[keep]
        D = np.array(json.load(open(dtf))["depth"])
        i = np.clip((R * D.shape[0] / H).astype(int), 0, D.shape[0] - 1)
        j = np.clip((C * D.shape[1] / W).astype(int), 0, D.shape[1] - 1)
        zyx, n = place(P, sp, np.stack([R, C], 1).astype(float), D[i, j])
        hw = [[len(range(0, H, step)), len(range(0, W, step))]]
        save(out, zyx, n, np.zeros(len(R)), np.stack([R // step, C // step], 1), hw)
    elif cmd == "846b":
        sd, prov, out = sys.argv[2:5]
        step = int(sys.argv[5]) if len(sys.argv) > 5 else 4
        pv = json.load(open(prov))
        h, w = pv["size_hw"]
        gh = pv["picture_frame"]["grid_full_hw"][0]
        oy, ox = pv["picture_frame"]["offset_yx"]
        P, valid, sp = mesh(sd)
        Y, X = np.mgrid[0:h:step, 0:w:step]
        Y, X = Y.ravel(), X.ravel()
        # the dataset's formula (grid_row = H - 1 - (y + oy), grid_col = x + ox, node = grid / 4), with node centres
        # at grid (4k + 1.5): this matches the label points of labels_3d/points.npz to ~1 voxel (median)
        gr, gc = gh - 1 - (Y + oy) - 1.5, X + ox - 1.5
        r0, c0 = np.floor(gr / sp).astype(int), np.floor(gc / sp).astype(int)
        inb = (r0 >= 0) & (c0 >= 0) & (r0 + 1 < valid.shape[0]) & (c0 + 1 < valid.shape[1])
        Y, X, gr, gc, r0, c0 = Y[inb], X[inb], gr[inb], gc[inb], r0[inb], c0[inb]
        keep = valid[r0, c0] & valid[r0 + 1, c0] & valid[r0, c0 + 1] & valid[r0 + 1, c0 + 1]
        Y, X, gr, gc = Y[keep], X[keep], gr[keep], gc[keep]
        zyx, n = place(P, sp, np.stack([gr, gc], 1).astype(float))  # on the surface (depth 0), like the labels
        hw = [[len(range(0, h, step)), len(range(0, w, step))]]
        save(out, zyx, n, np.zeros(len(Y)), np.stack([Y // step, X // step], 1), hw)
    elif cmd == "1447":
        dirs, out = sys.argv[2:4], sys.argv[4]
        step = int(sys.argv[5]) if len(sys.argv) > 5 else 2
        Z, N, G, RC, HW = [], [], [], [], []
        for g, d in enumerate(dirs):
            P, valid, sp = mesh(f"{d}/tifxyz")
            sub = np.zeros_like(valid)
            sub[::step, ::step] = True
            rc = np.argwhere(valid & sub)
            zyx, n = place(P, 1.0, rc.astype(float))
            Z.append(zyx); N.append(n); G.append(np.full(len(rc), g)); RC.append(rc // step)
            HW.append([len(range(0, valid.shape[0], step)), len(range(0, valid.shape[1], step))])
        save(out, np.concatenate(Z), np.concatenate(N), np.concatenate(G), np.concatenate(RC), HW)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
