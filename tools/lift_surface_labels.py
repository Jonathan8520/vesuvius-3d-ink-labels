"""Lift a 2D ink map drawn on a tifxyz surface into 3D scribbles (encre3d JSON, then tools/to_stos.py -> stos Parquet).

ink    : centre lines of the letter strokes (skeleton of map > T_REGION, kept where map > T_CORE)
no_ink : short horizontal lines in clear papyrus (map < T_BG, at least BG_DIST px from any map > T_NEAR, inside the mesh)
Each surface pixel (r, c) is placed at mesh(r, c) + depth * unit normal (level-0 voxels, zyx).
"""
import argparse, json, datetime, numpy as np, tifffile
from scipy.ndimage import map_coordinates, gaussian_filter, distance_transform_edt, binary_erosion, label as cc_label
from skimage.morphology import skeletonize


def load_mesh(d):
    xs, ys, zs = (tifffile.imread(f"{d}/{n}.tif").astype(np.float64) for n in "xyz")
    meta = json.load(open(f"{d}/meta.json"))
    valid = (xs != -1) & (ys != -1) & (zs != -1)
    return np.stack([zs, ys, xs], -1), valid, 1.0 / meta["scale"][0]


def place(P, spacing, rc, depth):
    """rc (N,2) full-res surface pixels -> zyx (N,3) at the given depth along the unit normal"""
    r, c = rc[:, 0] / spacing, rc[:, 1] / spacing
    def at(rr, cc):
        return np.stack([map_coordinates(P[..., k], [rr, cc], order=1, mode="nearest") for k in range(3)], -1)
    p = at(r, c)
    du = at(r + 0.5, c) - at(r - 0.5, c)
    dv = at(r, c + 0.5) - at(r, c - 0.5)
    n = np.cross(du, dv)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    d = depth(rc) if callable(depth) else depth
    return p + np.asarray(d).reshape(-1, 1) * n


def chains(skel):
    """split a skeleton into simple ordered pixel chains (junction pixels removed)"""
    s = skel.copy()
    k = np.ones((3, 3), int)
    from scipy.ndimage import convolve
    nb = convolve(s.astype(int), k, mode="constant") - s
    s[(nb >= 3) & s] = False
    lab, n = cc_label(s, structure=np.ones((3, 3)))
    out = []
    idx = np.argwhere(s)
    labs = lab[s]
    order = np.argsort(labs)
    idx, labs = idx[order], labs[order]
    starts = np.searchsorted(labs, np.arange(1, n + 1))
    ends = np.append(starts[1:], len(labs))
    for a, b in zip(starts, ends):
        pts = idx[a:b]
        if len(pts) < 2:
            continue
        S = {tuple(p) for p in pts}
        def nbrs(p):
            return [(p[0] + i, p[1] + j) for i in (-1, 0, 1) for j in (-1, 0, 1) if (i or j) and (p[0] + i, p[1] + j) in S]
        ends_ = [p for p in S if len(nbrs(p)) == 1]
        cur = ends_[0] if ends_ else next(iter(S))
        seq, seen = [cur], {cur}
        while True:
            nx = [q for q in nbrs(cur) if q not in seen]
            if not nx:
                break
            cur = nx[0]; seq.append(cur); seen.add(cur)
        out.append(np.array(seq, float))
    return out


def rdp(pts, tol):
    if len(pts) < 3:
        return pts
    a, b = pts[0], pts[-1]
    ab = b - a
    L = np.linalg.norm(ab)
    if L < 1e-9:
        d = np.linalg.norm(pts - a, axis=1)
    else:
        d = np.abs(ab[0] * (pts[:, 1] - a[1]) - ab[1] * (pts[:, 0] - a[0])) / L
    i = int(np.argmax(d))
    if d[i] > tol:
        return np.vstack([rdp(pts[: i + 1], tol)[:-1], rdp(pts[i:], tol)])
    return np.vstack([a, b])


def densify(pts, step):
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        L = np.linalg.norm(b - a)
        k = max(1, int(np.ceil(L / step)))
        for t in range(1, k + 1):
            out.append(a + (b - a) * t / k)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--map", required=True, help="2D ink map .npy on the full-resolution mesh grid")
    ap.add_argument("--depth", type=float, default=0.5)
    ap.add_argument("--depth-tiles", help="json {tile_rows, tile_cols, depth: [[...]]} overriding --depth per tile")
    ap.add_argument("--t-region", type=float, default=1.3)
    ap.add_argument("--t-core", type=float, default=1.6)
    ap.add_argument("--t-bg", type=float, default=0.2)
    ap.add_argument("--t-near", type=float, default=0.6)
    ap.add_argument("--bg-dist", type=float, default=30)
    ap.add_argument("--edge", type=float, default=20, help="px kept away from the mesh border")
    ap.add_argument("--min-len", type=float, default=12)
    ap.add_argument("--bg-spacing", type=int, default=28)
    ap.add_argument("--bg-len", type=int, default=60)
    ap.add_argument("--split-col", type=int, default=None, help="columns >= split+gap go to the eval file")
    ap.add_argument("--gap", type=int, default=150)
    ap.add_argument("--gap-band", type=int, default=0, help="if >0: no_ink only in rows of each column band where the share of map > t_near is below --gap-max (interline gaps)")
    ap.add_argument("--gap-max", type=float, default=0.015)
    ap.add_argument("--gaps", help="json with gaps: [[slope, intercept], ...] row = slope*col + intercept (interline centre lines)")
    ap.add_argument("--gap-half", type=float, default=60)
    ap.add_argument("--bg-rows", type=int, nargs=2, default=None, help="no_ink only between these surface rows (the text block)")
    ap.add_argument("--meta", required=True, help="json with scroll, volume, volume_shape_zyx, annotator, source note")
    ap.add_argument("--out", required=True, help="prefix: writes <out>_train.json and <out>_eval.json")
    a = ap.parse_args()

    P, valid, spacing = load_mesh(a.mesh)
    M = np.load(a.map).astype(np.float32)
    H, W = M.shape
    R, C = np.mgrid[0:H, 0:W]
    v = map_coordinates(valid.astype(np.float32), [R / spacing, C / spacing], order=0) > 0.5
    v &= np.isfinite(M)
    inside = distance_transform_edt(v) > a.edge
    zs = gaussian_filter(np.where(np.isfinite(M), M, 0), 2)

    region = (zs > a.t_region) & inside
    skel = skeletonize(region) & (zs > a.t_core)
    ink_lines = [rdp(ch, 0.7) for ch in chains(skel)]
    ink_lines = [l for l in ink_lines if np.linalg.norm(np.diff(l, axis=0), axis=1).sum() >= a.min_len]

    near = distance_transform_edt(~(zs > a.t_near)) >= a.bg_dist
    bg = (zs < a.t_bg) & inside & near
    if a.gap_band > 0:
        hot = (zs > a.t_near) & inside
        allowed = np.zeros_like(bg)
        for c0 in range(0, W, a.gap_band):
            c1 = min(W, c0 + a.gap_band)
            inn = inside[:, c0:c1].sum(1)
            prof = hot[:, c0:c1].sum(1) / np.maximum(inn, 1)
            prof = np.convolve(prof, np.ones(31) / 31, 'same')
            ok = (prof < a.gap_max) & (inn > 0.5 * (c1 - c0))
            allowed[ok, c0:c1] = True
        bg &= allowed
    if a.gaps:
        g = json.load(open(a.gaps))["gaps"]
        allowed = np.zeros_like(bg)
        for sl, ic in g:
            allowed |= np.abs(R - (sl * C + ic)) < a.gap_half
        bg &= allowed
    if a.bg_rows:
        bg[: a.bg_rows[0]] = False
        bg[a.bg_rows[1]:] = False
    bg_lines = []
    for r in range(a.bg_spacing // 2, H, a.bg_spacing):
        row = bg[r]
        c = 0
        while c < W:
            if not row[c]:
                c += 1; continue
            c0 = c
            while c < W and row[c] and c - c0 < a.bg_len:
                c += 1
            if c - c0 >= 20:
                bg_lines.append(np.array([[r, c0], [r, c - 1]], float))
            c += 8

    depth = a.depth
    excluded = None
    if a.depth_tiles:
        t = json.load(open(a.depth_tiles))
        D = np.array(t["depth"], float)
        def depth(rc, D=D, tr=t["tile_rows"], tc=t["tile_cols"]):
            i = np.clip((rc[:, 0] * D.shape[0] / H).astype(int), 0, D.shape[0] - 1)
            j = np.clip((rc[:, 1] * D.shape[1] / W).astype(int), 0, D.shape[1] - 1)
            return D[i, j]
        if "exclude_ink" in t:
            EX = np.array(t["exclude_ink"], bool)
            def excluded(rc, EX=EX):
                i = np.clip((rc[:, 0] * EX.shape[0] / H).astype(int), 0, EX.shape[0] - 1)
                j = np.clip((rc[:, 1] * EX.shape[1] / W).astype(int), 0, EX.shape[1] - 1)
                return EX[i, j].mean() > 0.5

    meta = json.load(open(a.meta))
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    sets = {"train": [], "eval": []}
    n = 0
    for lab, lines in (("ink", ink_lines), ("no_ink", bg_lines)):
        for l in lines:
            mid = l[:, 1].mean()
            if a.split_col is None or mid < a.split_col:
                part = "train"
            elif mid >= a.split_col + a.gap:
                part = "eval"
            else:
                continue
            if a.split_col is not None and part == "train" and l[:, 1].max() >= a.split_col:
                continue
            pts = densify(l, 2.0)
            if lab == "ink" and excluded is not None and excluded(pts):
                continue
            zyx = place(P, spacing, pts, depth)
            n += 1
            sets[part].append({
                "id": f"{meta['id_prefix']}-{lab}-{n:05d}", "label": lab, "certain": True, "plane": "surface",
                "slice": None, "created_at": now,
                "display": {"surface_rc": [[round(float(x), 1) for x in p] for p in l]},
                "points_zyx": [[round(float(x), 2) for x in p] for p in zyx],
            })
    for part, sc in sets.items():
        doc = {"format": "encre3d-scribbles", "format_version": 1, "app": "lift_labels.py", "app_version": "0.1.0",
               "scroll": meta["scroll"], "volume": meta["volume"], "resolution": 0, "voxel_size_um": meta["voxel_size_um"],
               "volume_shape_zyx": meta["volume_shape_zyx"], "coordinates": "level-0 voxel indices zyx, integer = voxel centre",
               "annotator": meta["annotator"], "exported_at": now, "active_seconds": 0, "source": meta["source"],
               "split": part, "scribbles": sc}
        json.dump(doc, open(f"{a.out}_{part}.json", "w"))
        c = {k: sum(1 for s in sc if s["label"] == k) for k in ("ink", "no_ink")}
        print(part, c, "points", sum(len(s["points_zyx"]) for s in sc))
    np.savez_compressed(f"{a.out}_masks.npz", skel=skel, bg=bg, region=region, inside=inside)


if __name__ == "__main__":
    main()
