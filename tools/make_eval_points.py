"""Build labelled 3D point sets (.npz: zyx, normal, label, group) for tools/eval_points.py.

  846a-scribbles EVAL.parquet MESHDIR OUT.npz      points of the held-out 846A scribbles (normals from the mesh)
  846a-dense MESHDIR MAP.npy DEPTH_TILES.json COL0 OUT.npz
                                                   every 4th surface pixel of the prize sheet at columns >= COL0:
                                                   ink where the Chen map z > 1.3, background where z < 0
  846b POINTS.npz OUT.npz [STEP]                   vincentl065 hand strokes on PHerc0846B (labels_3d/points.npz),
                                                   picture pixels on a STEP grid (default 4)
  1447 W058_DIR W060_DIR OUT.npz                   YoussefMoNader PHerc1447 windings: tifxyz vertices inside the
                                                   certainty mask, ink = inklabels > 127 (Lift9's PHerc1447 set)
"""
import sys, json, numpy as np, tifffile
from scipy.ndimage import map_coordinates, gaussian_filter


def mesh(d):
    xs, ys, zs = (tifffile.imread(f"{d}/{n}.tif").astype(np.float64) for n in "xyz")
    meta = json.load(open(f"{d}/meta.json"))
    valid = (xs != -1) & (ys != -1) & (zs != -1) & np.isfinite(xs)
    return np.stack([zs, ys, xs], -1), valid, 1.0 / meta["scale"][0]


def place(P, sp, rc, depth=0.0):
    r, c = rc[:, 0] / sp, rc[:, 1] / sp
    at = lambda rr, cc: np.stack([map_coordinates(P[..., k], [rr, cc], order=1, mode="nearest") for k in range(3)], -1)
    p = at(r, c)
    n = np.cross(at(r + 0.5, c) - at(r - 0.5, c), at(r, c + 0.5) - at(r, c - 0.5))
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    return p + np.asarray(depth).reshape(-1, 1) * n, n


def save(out, zyx, n, lab, grp):
    np.savez_compressed(out, zyx=zyx.astype(np.float32), normal=n.astype(np.float32), label=lab.astype(np.uint8), group=grp.astype(np.int16))
    print(out, len(zyx), "ink", int(lab.sum()), "groups", np.unique(grp).tolist())


def main():
    cmd = sys.argv[1]
    if cmd == "846a-scribbles":
        import pyarrow.parquet as pq
        pqf, md, out = sys.argv[2:5]
        P, valid, sp = mesh(md)
        t = pq.read_table(pqf)
        pts = t.column("points_zyx").to_pylist()
        labs = t.column("label").to_pylist()
        zyx = np.concatenate([np.array(p) for p in pts])
        lab = np.concatenate([np.full(len(p), l == "ink") for p, l in zip(pts, labs)])
        # normal of the nearest mesh node
        G = P[valid]
        rc = np.argwhere(valid)
        from scipy.spatial import cKDTree
        tr = cKDTree(G)
        _, i = tr.query(zyx)
        _, n = place(P, 1.0, rc[i].astype(float))
        save(out, zyx, n, lab, np.zeros(len(zyx)))
    elif cmd == "846a-dense":
        md, mapf, dtf, col0, out = sys.argv[2:7]
        P, valid, sp = mesh(md)
        M = np.load(mapf).astype(np.float32)
        H, W = M.shape
        zs = gaussian_filter(np.where(np.isfinite(M), M, 0), 2)
        R, C = np.mgrid[0:H:4, int(col0):W:4]
        R, C = R.ravel(), C.ravel()
        v = map_coordinates(valid.astype(np.float32), [R / sp, C / sp], order=0) > 0.5
        z = zs[R, C]
        keep = v & np.isfinite(M[R, C]) & ((z > 1.3) | (z < 0))
        R, C, z = R[keep], C[keep], z[keep]
        t = json.load(open(dtf))
        D = np.array(t["depth"])
        i = np.clip((R * D.shape[0] / H).astype(int), 0, D.shape[0] - 1)
        j = np.clip((C * D.shape[1] / W).astype(int), 0, D.shape[1] - 1)
        zyx, n = place(P, sp, np.stack([R, C], 1).astype(float), D[i, j])
        save(out, zyx, n, (z > 1.3), np.zeros(len(R)))
    elif cmd == "846b":
        src, out = sys.argv[2:4]
        step = int(sys.argv[4]) if len(sys.argv) > 4 else 4
        d = np.load(src)
        pyx = d["picture_yx"]
        keep = (pyx[:, 0] % step == 0) & (pyx[:, 1] % step == 0)
        save(out, d["zyx"][keep], d["normal_zyx"][keep], d["label"][keep] == 1, np.zeros(int(keep.sum())))
    elif cmd == "1447":
        dirs, out = sys.argv[2:4], sys.argv[4]
        from PIL import Image
        Z, N, L, G = [], [], [], []
        for g, d in enumerate(dirs):
            P, valid, sp = mesh(f"{d}/tifxyz")
            lab = np.array(Image.open(f"{d}/labels/inklabels.png").convert("L"))
            msk = np.array(Image.open(f"{d}/labels/mask.png").convert("L"))
            rc = np.argwhere(valid)
            pr, pc = (rc[:, 0] * sp).astype(int), (rc[:, 1] * sp).astype(int)
            inb = (pr < lab.shape[0]) & (pc < lab.shape[1])
            rc, pr, pc = rc[inb], pr[inb], pc[inb]
            m = msk[pr, pc] > 0
            rc, pr, pc = rc[m], pr[m], pc[m]
            zyx, n = place(P, 1.0, rc.astype(float))
            Z.append(zyx); N.append(n); L.append(lab[pr, pc] > 127); G.append(np.full(len(rc), g))
        save(out, np.concatenate(Z), np.concatenate(N), np.concatenate(L), np.concatenate(G))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
