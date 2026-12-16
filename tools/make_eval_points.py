"""Build labelled 3D point sets (.npz: zyx, normal, label, group) for tools/eval_points.py.

  846a-scribbles EVAL.parquet MESHDIR OUT.npz      points of the held-out 846A scribbles (normals from the mesh)
  846a-dense MESHDIR MAP.npy DEPTH_TILES.json COL0 OUT.npz
                                                   every 4th surface pixel of the prize sheet at columns >= COL0:
                                                   ink where the Chen map z > 1.3, background where z < 0
  846b POINTS.npz OUT.npz [STEP]                   vincentl065 hand strokes on PHerc0846B (labels_3d/points.npz),
                                                   picture pixels on a STEP grid (default 4)
  1447 W058_DIR W060_DIR OUT.npz                   YoussefMoNader PHerc1447 windings: tifxyz vertices inside the
                                                   certainty mask, ink = inklabels > 127 (Lift9's PHerc1447 set)
  0306b-w074 LABEL.png MESHDIR OUT.npz [STEP]       PHerc0306B w074_retraced (vincentl065 ink-labels-clean
                                                   origin_label.png: 1 ink, 0 background ring), rows reversed onto
                                                   Prodigle's claim render, placed on his claim mesh; every STEP-th
                                                   render pixel (default 4); keeps rc and hw for 2D maps
  0841 DIR OUT.npz [RENDER_OUT.npz]                PHerc0841 at 9.366 um: the held-out surface benchmark of villa PR
                                                   #2877 (surface_benchmark.py, sha256 0c4c0d8a...), which Lift9
                                                   scores: strict points of the 3 labelled segments in the 6 default
                                                   5 mm tiles. DIR holds <segment>/mesh_{2.403um,9.366um}.tifxyz and
                                                   <segment>/labels/{inklabels,supervision,validation}/{zarr.json,c00}
                                                   (level 0 of the organisers' sharded Zarr v3 labels). RENDER_OUT
                                                   gets every 2nd defined grid point of the 3 segments, for pictures.
  0841-rc DIR PTS.npz OUT.npz [MARGIN]             the 0841 set (same points, same order, checked) with, for each
  1447-rc W058_DIR W060_DIR PTS.npz OUT.npz [MARGIN]  point, its pixel rc in the render of its segment's mesh
                                                   (tools/render_surface_volume.py: 9.366 um mesh for 0841, the
                                                   8.64 um tifxyz for 1447), hw = full render size per segment, win =
                                                   render window per segment (box of its points + MARGIN px, default
                                                   192, clipped), rc_ok = the pixel and its normal stencil lie between
                                                   defined nodes (as in the render), rc_err = distance in voxels from
                                                   the point to the 3D position of its render pixel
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


SEG0841 = ("20260220213127-w00", "20260220214732-auto_grown_20260220144552896",
           "20260221022814-auto_grown_20260220174252405")
TILES0841 = {  # surface_benchmark.DEFAULT_TILES: top-left mesh index of 104 x 104 cells
    "20260220213127-w00": [[312, 624], [416, 624], [520, 520]],
    "20260220214732-auto_grown_20260220144552896": [[520, 312], [156, 416]],
    "20260221022814-auto_grown_20260220174252405": [[208, 468]],
}


def read_shard_v3(d):
    """Level 0 of a single-shard Zarr v3 array (sharding_indexed, bytes + blosc inner codecs, index at the end)."""
    from numcodecs import Blosc
    meta = json.load(open(f"{d}/zarr.json"))
    H, W = meta["shape"]
    SH, SW = meta["chunk_grid"]["configuration"]["chunk_shape"]
    cfg = meta["codecs"][0]["configuration"]
    assert meta["codecs"][0]["name"] == "sharding_indexed" and cfg["index_location"] == "end"
    ch, cw = cfg["chunk_shape"]
    raw = open(f"{d}/c00", "rb").read()
    ny, nx = SH // ch, SW // cw
    idx = np.frombuffer(raw[-(ny * nx * 16 + 4):-4], dtype="<u8").reshape(ny, nx, 2)
    out = np.zeros((SH, SW), np.uint8)
    for i in range(ny):
        for j in range(nx):
            off, nb = idx[i, j]
            if off != 2 ** 64 - 1:
                out[i * ch:(i + 1) * ch, j * cw:(j + 1) * cw] = np.frombuffer(
                    Blosc().decode(raw[off:off + nb]), np.uint8).reshape(ch, cw)
    return out[:H, :W]


def xyz_mesh(d):
    """(H, W, 3) xyz with NaN where any coordinate is -1, and the grid scale (surface_benchmark.read_mesh)."""
    xyz = np.stack([tifffile.imread(f"{d}/{n}.tif").astype(np.float64) for n in "xyz"], -1)
    xyz[(xyz == -1).any(-1)] = np.nan
    return xyz, json.load(open(f"{d}/meta.json"))["scale"][0]


def bilinear_nan(g, fy, fx):
    H, W = g.shape[:2]
    y0, x0 = np.floor(fy).astype(np.int64), np.floor(fx).astype(np.int64)
    inside = (y0 >= 0) & (x0 >= 0) & (y0 + 1 < H) & (x0 + 1 < W)
    y0, x0 = np.clip(y0, 0, H - 2), np.clip(x0, 0, W - 2)
    wy, wx = (fy - y0)[..., None], (fx - x0)[..., None]
    out = (g[y0, x0] * (1 - wy) * (1 - wx) + g[y0 + 1, x0] * wy * (1 - wx) + g[y0, x0 + 1] * (1 - wy) * wx
           + g[y0 + 1, x0 + 1] * wy * wx)
    out[~inside] = np.nan
    return out


def bench0841(root, out, render_out=None):
    """Same points, labels, normals and offsets as surface_benchmark.segment_points + DEFAULT_TILES, 9.366 um."""
    Z, N, L, G, RZ, RN, RG, RC, HW = [], [], [], [], [], [], [], [], []
    for g, seg in enumerate(SEG0841):
        xyz24, s24 = xyz_mesh(f"{root}/{seg}/mesh_2.403um.tifxyz")
        xyz9, s9 = xyz_mesh(f"{root}/{seg}/mesh_9.366um.tifxyz")
        lab = {k: read_shard_v3(f"{root}/{seg}/labels/{k}") > 0 for k in ("inklabels", "supervision", "validation")}
        Hc, Wc = lab["inklabels"].shape
        H, W = xyz24.shape[:2]
        H9, W9 = xyz9.shape[:2]
        iy, ix = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        cy = np.clip(np.rint(iy / s24).astype(np.int64), 0, Hc - 1)
        cx = np.clip(np.rint(ix / s24).astype(np.int64), 0, Wc - 1)
        g9y, g9x = (iy + 0.5) * (H9 / H) - 0.5, (ix + 0.5) * (W9 / W) - 0.5
        p9 = bilinear_nan(xyz9, g9y, g9x)
        defined = np.isfinite(xyz24).all(-1) & np.isfinite(p9).all(-1)
        strict = lab["supervision"][cy, cx] & lab["validation"][cy, cx] & defined
        n = np.cross(np.gradient(p9, axis=1), np.gradient(p9, axis=0))
        with np.errstate(invalid="ignore", divide="ignore"):
            n = n / np.linalg.norm(n, axis=-1, keepdims=True)
        tiles = np.zeros((H, W), bool)
        for y, x in TILES0841[seg]:
            tiles[y:y + 104, x:x + 104] = True
        pts = strict & tiles & np.isfinite(n).all(-1)
        Z.append(p9[pts][:, ::-1]); N.append(n[pts][:, ::-1]); L.append(lab["inklabels"][cy, cx][pts])
        G.append(np.full(int(pts.sum()), g))
        print(seg, "strict in tiles", int((strict & tiles).sum()), "with normal", int(pts.sum()),
              "ink", float(L[-1].mean()))
        if render_out:  # every 2nd grid point (96 um) of each segment
            rp = defined & np.isfinite(n).all(-1) & (iy % 2 == 0) & (ix % 2 == 0)
            RZ.append(p9[rp][:, ::-1]); RN.append(n[rp][:, ::-1]); RG.append(np.full(int(rp.sum()), g))
            RC.append(np.argwhere(rp) // 2); HW.append([(H + 1) // 2, (W + 1) // 2])
    save(out, np.concatenate(Z), np.concatenate(N), np.concatenate(L), np.concatenate(G))
    if render_out:
        np.savez_compressed(render_out, zyx=np.concatenate(RZ).astype(np.float32),
                            normal=np.concatenate(RN).astype(np.float32),
                            label=np.zeros(sum(len(r) for r in RZ), np.uint8),
                            group=np.concatenate(RG).astype(np.int16), rc=np.concatenate(RC).astype(np.int32),
                            hw=np.asarray(HW, np.int32))
        print(render_out, sum(len(r) for r in RZ), "render points")


def render_px(P, valid, sc, gy, gx):
    """Render pixel of fractional grid positions (gy, gx), as tools/render_surface_volume.py lays it out (pixel (r, c)
    = grid (r * sc, c * sc)): rc, rc_ok (pixel and its +-0.5 px stencil between defined nodes) and the 3D position of
    that pixel (zyx, P with 0 at undefined nodes)."""
    r, c = np.rint(gy / sc).astype(np.int64), np.rint(gx / sc).astype(np.int64)
    vg = valid.astype(np.float32)
    ok = np.ones(len(r), bool)
    for dr, dc in ((0, 0), (0.5, 0), (-0.5, 0), (0, 0.5), (0, -0.5)):
        ok &= map_coordinates(vg, [(r + dr) * sc, (c + dc) * sc], order=1, mode="constant", cval=0) > 0.999
    P0 = np.where(valid[..., None], P, 0.0)
    q = np.stack([map_coordinates(P0[..., k], [r * sc, c * sc], order=1, mode="nearest") for k in range(3)], -1)
    return np.stack([r, c], 1), ok, q


def with_rc(pts, out, per_group, margin):
    """per_group[g] = (P zyx grid, valid, scale, candidate zyx (M, 3), candidate grid y, grid x). Each point of group g
    is matched to its candidate (exact rebuild: distance < 1e-3 voxel asserted), then to its render pixel."""
    from scipy.spatial import cKDTree
    d = np.load(pts)
    Z, grp = d["zyx"].astype(np.float64), d["group"]
    assert set(np.unique(grp).tolist()) == set(range(len(per_group))), "every group needs its mesh"
    RC = np.zeros((len(Z), 2), np.int32); OK = np.zeros(len(Z), bool); ERR = np.zeros(len(Z), np.float32)
    HW, WIN = [], []
    for g, (P, valid, sc, cand, gy, gx) in enumerate(per_group):
        m = grp == g
        keep = np.isfinite(cand).all(1)
        cand, gy, gx = cand[keep], gy[keep], gx[keep]
        dist, i = cKDTree(cand).query(Z[m])
        assert dist.max() < 1e-3, (g, float(dist.max()))
        assert len(np.unique(i)) == m.sum(), (g, "two points on one candidate")
        rc, ok, q = render_px(P, valid, sc, gy[i], gx[i])
        H, W = int(round(P.shape[0] / sc)), int(round(P.shape[1] / sc))
        RC[m], OK[m], ERR[m] = rc, ok, np.linalg.norm(q - Z[m], axis=1)
        lo, hi = rc.min(0) - margin, rc.max(0) + 1 + margin
        WIN.append([max(0, lo[0]), min(H, hi[0]), max(0, lo[1]), min(W, hi[1])]); HW.append([H, W])
        print("group", g, "points", int(m.sum()), "match max", float(dist.max()), "render", (H, W), "window", WIN[-1],
              "rc_ok", int(ok.sum()), "rc_err max", round(float(ERR[m].max()), 3), "median",
              round(float(np.median(ERR[m])), 3))
    np.savez_compressed(out, **{k: d[k] for k in d.files}, rc=RC, hw=np.asarray(HW, np.int32),
                        win=np.asarray(WIN, np.int32), rc_ok=OK, rc_err=ERR)
    print(out, len(Z), "points with rc")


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
    elif cmd == "0306b-w074":
        # vincentl065 ink-labels-clean w074_retraced origin_label.png (classes 1 ink, 0 background ring), rows reversed
        # onto Prodigle's claim render (label row y = render row 4899 - y), placed on Prodigle's claim mesh
        # (render pixel (r, c) = mesh grid (r * scale, c * scale)). Every STEP-th render pixel, only where the 4 mesh
        # nodes around it are defined. Keeps rc (render pixel) and hw so a 2D map of the same render can be scored.
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        lab_png, md, out = sys.argv[2:5]
        step = int(sys.argv[5]) if len(sys.argv) > 5 else 4
        P, valid, sp = mesh(md)
        L = np.array(Image.open(lab_png))[::-1]
        H, W = L.shape
        assert (H, W) == (round(P.shape[0] * sp), round(P.shape[1] * sp)), (L.shape, P.shape, sp)
        R, C = np.mgrid[0:H:step, 0:W:step]
        R, C = R.ravel(), C.ravel()
        v = map_coordinates(valid.astype(np.float32), [R / sp, C / sp], order=1, mode="constant", cval=0) > 0.999
        cls = L[R, C]
        keep = v & ((cls == 0) | (cls == 1))
        print("label px ink", int((L == 1).sum()), "bg", int((L == 0).sum()), "| grid points ink", int((cls == 1).sum()),
              "bg", int((cls == 0).sum()), "| kept ink", int((keep & (cls == 1)).sum()), "bg", int((keep & (cls == 0)).sum()))
        R, C, cls = R[keep], C[keep], cls[keep]
        zyx, n = place(P, sp, np.stack([R, C], 1).astype(float))
        np.savez_compressed(out, zyx=zyx.astype(np.float32), normal=n.astype(np.float32), label=(cls == 1).astype(np.uint8),
                            group=np.zeros(len(R), np.int16), rc=np.stack([R, C], 1).astype(np.int32),
                            hw=np.asarray([[H, W]], np.int32))
        print(out, len(R), "ink", int((cls == 1).sum()))
    elif cmd == "0841":
        bench0841(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
    elif cmd == "0841-rc":
        root, pts, out = sys.argv[2:5]
        margin = int(sys.argv[5]) if len(sys.argv) > 5 else 192
        per = []
        for seg in SEG0841:  # candidates: every 2.403 um grid node in the tiles, mapped as bench0841 does
            xyz24, s24 = xyz_mesh(f"{root}/{seg}/mesh_2.403um.tifxyz")
            xyz9, s9 = xyz_mesh(f"{root}/{seg}/mesh_9.366um.tifxyz")
            H, W = xyz24.shape[:2]
            H9, W9 = xyz9.shape[:2]
            tiles = np.zeros((H, W), bool)
            for y, x in TILES0841[seg]:
                tiles[y:y + 104, x:x + 104] = True
            iy, ix = np.nonzero(tiles)
            g9y, g9x = (iy + 0.5) * (H9 / H) - 0.5, (ix + 0.5) * (W9 / W) - 0.5
            cand = bilinear_nan(xyz9, g9y, g9x)[:, ::-1]
            P9, valid9, sc9 = mesh(f"{root}/{seg}/mesh_9.366um.tifxyz")
            per.append((P9, valid9, 1.0 / sc9, cand, g9y, g9x))
        with_rc(pts, out, per, margin)
    elif cmd == "1447-rc":
        dirs, pts, out = sys.argv[2:4], sys.argv[4], sys.argv[5]
        margin = int(sys.argv[6]) if len(sys.argv) > 6 else 192
        per = []
        for d in dirs:  # candidates: every defined tifxyz node (the 1447 points are nodes, place() at integer rc)
            P, valid, sp = mesh(f"{d}/tifxyz")
            gy, gx = np.nonzero(valid)
            per.append((P, valid, 1.0 / sp, P[gy, gx], gy.astype(float), gx.astype(float)))
        with_rc(pts, out, per, margin)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
