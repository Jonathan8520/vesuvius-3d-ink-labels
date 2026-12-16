"""Lift a team reader-v3 9 um ink map (public S3 `ink-detection/*reader-v3*.tif`) into 3D scribbles on a few tiles of
one segment, at the depth where the CT shows the ink (encre3d JSON, then tools/to_stos.py -> stos Parquet).

Per segment:
1. Tiles of TILE x TILE surface pixels that lie fully inside the mesh are ranked by their share of map >= T_CORE;
   the N_TILES best (at most one per 2 x 2 block of tiles, so they spread out) are kept.
2. Depth: in each tile, up to 4000 ink pixels (map >= T_CORE) and 4000 background pixels (map < T_BG, BG_DIST px
   from any map >= T_NEAR) are placed at d = -4..+4 voxels along the mesh normal, and the CT grey levels are read
   (level 0, trilinear). Background pixels darker at d = 0 than the 10th percentile of the ink pixels are left out
   (cracks, air: they would measure papyrus against no papyrus, not ink against papyrus). d* = argmax of
   mean(ink) - mean(background). A tile whose peak is under MIN_CONTRAST grey levels is dropped.
3. Scribbles: as tools/lift_surface_labels.py (ink = centre lines of map >= T_REGION kept where map >= T_CORE,
   chains of MIN_LEN px or more; no_ink = horizontal runs of 20 to 60 px where map < T_BG and BG_DIST px from map >= T_NEAR,
   every BG_SPACING rows), each point placed at mesh + d* x normal. A no_ink run whose mean CT at d* is under the
   same papyrus threshold (10th percentile of the ink pixels at d*) is dropped.
The map is never resampled: map pixel (r, c) is mesh grid (r * scale, c * scale) (map shape = grid / scale, checked).
All map thresholds apply to the map smoothed by a Gaussian of sigma 2 px. --fixed-depth D skips the depth choice
(the profile is still measured and reported) and places every label at D; --ink-runs N adds ink runs inside
map >= T_CORE every N rows.
"""
import argparse, json, datetime, os, sys, urllib.error, urllib.request, numpy as np, tifffile
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import map_coordinates, gaussian_filter, distance_transform_edt
from skimage.morphology import skeletonize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lift_surface_labels import load_mesh, place, chains, rdp, densify  # noqa: E402


class Chunks:
    """level-0 raw (uncompressed) 128^3 chunks of a public OME-Zarr v2 volume, read on demand"""
    def __init__(self, url):
        self.url = url.rstrip("/")
        m = json.loads(urllib.request.urlopen(f"{self.url}/0/.zarray", timeout=60).read())
        assert m["compressor"] is None and m["dtype"] == "|u1", m
        self.C, self.shape, self.cache = m["chunks"][0], m["shape"], {}

    def _get(self, k):
        if any(k[i] < 0 or k[i] * self.C >= self.shape[i] for i in range(3)):
            return k, np.zeros((self.C,) * 3, np.uint8)
        for attempt in range(4):
            try:
                b = urllib.request.urlopen(f"{self.url}/0/{k[0]}/{k[1]}/{k[2]}", timeout=120).read()
                return k, np.frombuffer(b, np.uint8).reshape(self.C, self.C, self.C)
            except urllib.error.HTTPError as e:
                if e.code == 404:  # chunk not stored: all zero
                    return k, np.zeros((self.C,) * 3, np.uint8)
            except Exception:
                pass
        raise RuntimeError(f"chunk {k} failed 4 times")

    def sample(self, zyx):
        """trilinear CT grey levels at level-0 zyx (N,3); voxels outside the volume are clamped (mode nearest).
        Memory stays small whatever the spread of the points: corners are looked up chunk by chunk."""
        C, shp = self.C, np.array(self.shape)
        base = np.floor(zyx).astype(np.int64)
        frac = (zyx - base).astype(np.float32)
        corners = [np.clip(base + o, 0, shp - 1) for o in np.ndindex(2, 2, 2)]
        keys, inv = np.unique(np.concatenate(corners) // C, axis=0, return_inverse=True)
        need = [tuple(int(v) for v in k) for k in keys if tuple(int(v) for v in k) not in self.cache]
        with ThreadPoolExecutor(16) as ex:
            self.cache.update(dict(ex.map(self._get, need)))
        allc = np.concatenate(corners)
        vals = np.empty(len(allc), np.float32)
        inv = inv.ravel()
        order = np.argsort(inv, kind="stable")
        bounds = np.searchsorted(inv[order], np.arange(len(keys) + 1))
        for j, k in enumerate(keys):
            sel = order[bounds[j]:bounds[j + 1]]
            loc = allc[sel] - k * C
            vals[sel] = self.cache[tuple(int(v) for v in k)][loc[:, 0], loc[:, 1], loc[:, 2]]
        vals = vals.reshape(8, len(zyx))
        out = np.zeros(len(zyx), np.float32)
        for i, o in enumerate(np.ndindex(2, 2, 2)):
            w = np.ones(len(zyx), np.float32)
            for ax in range(3):
                w *= frac[:, ax] if o[ax] else 1 - frac[:, ax]
            out += w * vals[i]
        return out

    def drop(self):
        self.cache = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", required=True)
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--volume", required=True, help="OME-Zarr URL (level 0 = the scan the mesh is on)")
    ap.add_argument("--meta", required=True, help="json: scroll, volume, voxel_size_um, volume_shape_zyx, annotator, source, id_prefix")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--n-tiles", type=int, default=5, help="0 = every tile that passes the checks")
    ap.add_argument("--no-spread", action="store_true", help="do not limit to one tile per 2 x 2 block")
    ap.add_argument("--cols", type=int, nargs=2, default=None, metavar=("C0", "C1"),
                    help="only tiles lying fully in map columns [C0, C1); the tile grid starts at C0")
    ap.add_argument("--split", default="train", help="split name written in the encre3d file")
    ap.add_argument("--t-region", type=float, default=128)
    ap.add_argument("--t-core", type=float, default=160)
    ap.add_argument("--t-bg", type=float, default=70)
    ap.add_argument("--t-near", type=float, default=100)
    ap.add_argument("--bg-dist", type=float, default=15)
    ap.add_argument("--bg-spacing", type=int, default=32)
    ap.add_argument("--edge", type=int, default=64, help="px kept away from the mesh border and the tile border")
    ap.add_argument("--min-tile-ink", type=float, default=0.01)
    ap.add_argument("--min-contrast", type=float, default=3.0)
    ap.add_argument("--min-len", type=float, default=8)
    ap.add_argument("--fixed-depth", type=float, default=None,
                    help="place every label at this depth (voxels along the mesh normal) instead of searching the CT "
                         "profile; the profile is still measured and reported, and the contrast check is skipped")
    ap.add_argument("--ink-runs", type=int, default=0,
                    help="also add ink runs (horizontal runs of 6 to 60 px where map >= T_CORE) every N rows; 0 = off")
    a = ap.parse_args()

    P, valid, spacing = load_mesh(a.mesh)
    M = tifffile.imread(a.map).astype(np.float32)
    assert M.shape == (round(P.shape[0] * spacing), round(P.shape[1] * spacing)), (M.shape, P.shape, spacing)
    H, W = M.shape
    T = a.tile
    c_lo, c_hi = (a.cols if a.cols else (0, W))
    c_hi = min(c_hi, W)
    # exact per-pixel mesh validity: all 4 mesh nodes around the pixel are defined
    rr_all, cc_all = np.mgrid[0:H, 0:W]
    validpx = map_coordinates(valid.astype(np.float32), [rr_all / spacing, cc_all / spacing], order=1,
                              mode="constant", cval=0) > 0.999
    del rr_all, cc_all
    # inside-mesh mask on the tile grid (coarse check on the mesh grid, exact per pixel below)
    vg = valid.astype(np.float32)
    cand = []
    for r0 in range(0, H - T + 1, T):
        for c0 in range(c_lo, c_hi - T + 1, T):
            rr, cc = np.mgrid[r0:r0 + T:16, c0:c0 + T:16]
            if map_coordinates(vg, [rr / spacing, cc / spacing], order=0).mean() < 0.999:
                continue
            m = M[r0:r0 + T, c0:c0 + T]
            if (m == 0).mean() > 0.001:
                continue
            ink = (m >= a.t_core).mean()
            if ink >= a.min_tile_ink:
                cand.append((ink, r0, c0))
    cand.sort(reverse=True)
    used, tiles = set(), []
    for ink, r0, c0 in cand:
        b = (r0 // (2 * T), (c0 - c_lo) // (2 * T))
        if b in used and not a.no_spread:
            continue
        used.add(b); tiles.append((r0, c0, ink))
        if len(tiles) == a.n_tiles:
            break
    tiles.sort(key=lambda t: (t[0], t[1]))
    vol = Chunks(a.volume)
    meta = json.load(open(a.meta))
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    rng = np.random.default_rng(0)
    D = np.arange(-4, 5)
    scribbles, report, n = [], [], 0
    for r0, c0, ink in tiles:
        m = gaussian_filter(M[r0:r0 + T, c0:c0 + T], 2)
        inside = np.zeros_like(m, bool); e = a.edge
        inside[e:T - e, e:T - e] = True
        inside &= validpx[r0:r0 + T, c0:c0 + T]
        far = distance_transform_edt(~(m >= a.t_near)) >= a.bg_dist
        inkpx = np.argwhere((m >= a.t_core) & inside)
        bgpx = np.argwhere((m < a.t_bg) & far & inside)
        rec = {"r0": r0, "c0": c0, "ink_share": round(float(ink), 4), "n_ink_px": len(inkpx), "n_bg_px": len(bgpx)}
        if len(inkpx) < 200 or len(bgpx) < 200:
            rec["dropped"] = "too few ink or background pixels"; report.append(rec); continue
        si = inkpx[rng.choice(len(inkpx), min(4000, len(inkpx)), replace=False)] + [r0, c0]
        sb = bgpx[rng.choice(len(bgpx), min(4000, len(bgpx)), replace=False)] + [r0, c0]
        gi = {int(d): vol.sample(place(P, spacing, si.astype(float), float(d))) for d in D}
        gb = {int(d): vol.sample(place(P, spacing, sb.astype(float), float(d))) for d in D}
        paper = gb[0] >= np.percentile(gi[0], 10)
        rec["bg_papyrus_share"] = round(float(paper.mean()), 3)
        if paper.sum() < 200:
            vol.drop(); rec["dropped"] = "too few background pixels on papyrus"; report.append(rec); continue
        prof = [float(gi[int(d)].mean() - gb[int(d)][paper].mean()) for d in D]
        k = int(np.argmax(prof)); dstar = float(D[k])
        rec.update(depth_profile=[round(x, 2) for x in prof], profile_peak=dstar, contrast=round(prof[k], 2))
        if a.fixed_depth is not None:
            dstar = float(a.fixed_depth)
        thr = float(np.percentile(gi[int(round(dstar))] if int(round(dstar)) in gi else
                                  vol.sample(place(P, spacing, si.astype(float), dstar)), 10))
        rec.update(depth=dstar, papyrus_grey=round(thr, 1))
        if a.fixed_depth is None and prof[k] < a.min_contrast:
            vol.drop(); rec["dropped"] = f"peak contrast {prof[k]:.2f} < {a.min_contrast}"; report.append(rec); continue
        region = (m >= a.t_region) & inside
        skel = skeletonize(region) & (m >= a.t_core)
        lines = [rdp(ch, 0.7) for ch in chains(skel)]
        lines = [("ink", l) for l in lines if np.linalg.norm(np.diff(l, axis=0), axis=1).sum() >= a.min_len]
        if a.ink_runs:
            core = (m >= a.t_core) & inside
            for r in range(a.ink_runs // 2, T, a.ink_runs):
                row, c = core[r], 0
                while c < T:
                    if not row[c]:
                        c += 1; continue
                    c1 = c
                    while c1 < T and row[c1] and c1 - c < 60:
                        c1 += 1
                    if c1 - c >= 6:
                        lines.append(("ink", np.array([[r, c], [r, c1 - 1]], float)))
                    c = c1 + 2
        bg = (m < a.t_bg) & far & inside
        for r in range(a.bg_spacing // 2, T, a.bg_spacing):
            row, c = bg[r], 0
            while c < T:
                if not row[c]:
                    c += 1; continue
                c1 = c
                while c1 < T and row[c1] and c1 - c < 60:
                    c1 += 1
                if c1 - c >= 20:
                    lines.append(("no_ink", np.array([[r, c], [r, c1 - 1]], float)))
                c = c1 + 8
        cnt = {"ink": 0, "no_ink": 0, "no_ink_dropped_dark": 0}
        for lab, l in lines:
            pts = densify(l + [r0, c0], 2.0)
            zyx = place(P, spacing, pts, dstar)
            if lab == "no_ink" and vol.sample(zyx).mean() < thr:
                cnt["no_ink_dropped_dark"] += 1; continue
            n += 1; cnt[lab] += 1
            scribbles.append({
                "id": f"{meta['id_prefix']}-{lab}-{n:05d}", "label": lab, "certain": True, "plane": "surface",
                "slice": None, "created_at": now,
                "display": {"surface_rc": [[round(float(x), 1) for x in p] for p in l + [r0, c0]]},
                "points_zyx": [[round(float(x), 2) for x in p] for p in zyx],
            })
        vol.drop()
        rec.update(scribbles=cnt)
        report.append(rec)
    doc = {"format": "encre3d-scribbles", "format_version": 1, "app": "build_r3_labels.py", "app_version": "0.1.0",
           "scroll": meta["scroll"], "volume": meta["volume"], "resolution": 0, "voxel_size_um": meta["voxel_size_um"],
           "volume_shape_zyx": meta["volume_shape_zyx"], "coordinates": "level-0 voxel indices zyx, integer = voxel centre",
           "annotator": meta["annotator"], "exported_at": now, "active_seconds": 0, "source": meta["source"],
           "split": a.split, "scribbles": scribbles}
    json.dump(doc, open(f"{a.out}_train.json", "w"))
    json.dump({"map": os.path.basename(a.map), "settings": {k: v for k, v in vars(a).items() if k not in ("map", "mesh", "meta", "out")},
               "tiles": report}, open(f"{a.out}_tiles.json", "w"), indent=1)
    kept = [t for t in report if "dropped" not in t]
    print(os.path.basename(a.out), "tiles kept", len(kept), "of", len(report), "scribbles",
          {k: sum(t["scribbles"][k] for t in kept) for k in ("ink", "no_ink")},
          "depths", [t["depth"] for t in kept], "contrasts", [t["contrast"] for t in kept])


if __name__ == "__main__":
    main()
