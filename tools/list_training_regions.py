"""List every CT region the fine-tune could read during training, with coordinates.

usage: python list_training_regions.py MANIFEST.json [MANIFEST2.json ...] --out regions.json [--md regions.md]

A manifest is a JSON list of entries {"scroll", "volume" (URL of the OME-Zarr), "labels" (Parquet, paths relative
to the manifest), "resolution" (level)}, like the one the training kernel writes (with Open Data URLs in place of
the staged copies). For each entry, the regions are the 128^3 chunks that tools/stage_zarr.py stages, i.e. every
chunk within the stos preload margin of a label point. They are merged into connected boxes and given both in the
voxels of the level that was read and in level-0 voxels (level L voxel i covers level-0 voxels 2^L i .. 2^L i +
2^L - 1). Nothing outside these boxes is ever read by the trainer.

For a Grand Prize 2027 volume, the box must end below the reserved top third; the script fails if it does not.
"""
import argparse
import json
import os
import sys

import numpy as np
import requests
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stage_zarr import label_cells, needed_chunks, stos_margin  # noqa: E402

GP2027 = {"PHerc0125", "PHerc0191", "PHerc0211", "PHerc0257", "PHerc0268", "PHerc0358", "PHerc0800",
          "PHerc0813", "PHerc0826", "PHerc1203", "PHerc1218", "PHerc1447", "PHerc1545"}


def boxes(keys, chunk, shape):
    """Connected (26-neighbour) groups of chunk keys, as [lo, hi) voxel boxes clipped to the volume."""
    k = np.array(sorted(keys))
    lo0 = k.min(0)
    grid = np.zeros(k.max(0) - lo0 + 1, bool)
    grid[tuple((k - lo0).T)] = True
    lab, n = ndimage.label(grid, structure=np.ones((3, 3, 3)))
    out = []
    for sl in ndimage.find_objects(lab):
        a = (np.array([s.start for s in sl]) + lo0) * chunk
        b = np.minimum((np.array([s.stop for s in sl]) + lo0) * chunk, shape)
        out.append((a.tolist(), b.tolist()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifests", nargs="+")
    ap.add_argument("--view-side", type=int, default=128)
    ap.add_argument("--out", required=True)
    ap.add_argument("--md", default=None)
    a = ap.parse_args()
    margin = stos_margin(a.view_side)
    s = requests.Session()
    res = []
    for man in a.manifests:
        for e in json.load(open(man)):
            url = e["volume"].rstrip("/")
            level = int(e["resolution"])
            meta = s.get(f"{url}/{level}/.zarray", timeout=60).json()
            shape0 = s.get(f"{url}/0/.zarray", timeout=60).json()["shape"]
            chunk = np.array(meta["chunks"])
            lp = os.path.join(os.path.dirname(os.path.abspath(man)), e["labels"])
            cells, npts = label_cells([lp], e.get("scroll"))
            keys = needed_chunks(cells, 32, chunk, meta["shape"], margin)
            f = 2 ** level
            regions = []
            for lo, hi in boxes(keys, chunk, meta["shape"]):
                lo0 = [v * f for v in lo]
                hi0 = [min(v * f, m) for v, m in zip(hi, shape0)]
                regions.append({"level_zyx_lo": lo, "level_zyx_hi": hi, "level0_zyx_lo": lo0, "level0_zyx_hi": hi0})
            zmax0 = max(r["level0_zyx_hi"][0] for r in regions)
            item = {"scroll": e["scroll"], "volume": url, "level": level, "level_shape": meta["shape"],
                    "level0_shape": shape0, "labels": os.path.basename(lp), "label_points": npts,
                    "chunks": len(keys), "margin_voxels": margin, "regions": regions,
                    "level0_z_max": zmax0}
            if e["scroll"] in GP2027:
                start = shape0[0] - shape0[0] // 3
                item["reserved_z_start"] = start
                assert zmax0 <= start, f"{e['scroll']}: training region reaches z {zmax0} >= reserved {start}"
            res.append(item)
            print(json.dumps({k: item[k] for k in ("scroll", "level", "label_points", "chunks", "level0_z_max")}),
                  len(regions), "boxes", flush=True)
    json.dump({"note": "[lo, hi) boxes; every chunk the trainer may read lies inside one of them",
               "view_side": a.view_side, "volumes": res}, open(a.out, "w"), indent=1)
    if a.md:
        with open(a.md, "w") as f:
            f.write("| scroll | volume | level | label points | 128³ chunks | boxes | level-0 z range | level-0 y range | level-0 x range |\n")
            f.write("|---|---|---:|---:|---:|---:|---|---|---|\n")
            for it in res:
                r = np.array([[*x["level0_zyx_lo"], *x["level0_zyx_hi"]] for x in it["regions"]])
                rng = [f"{r[:, i].min()}–{r[:, i + 3].max()}" for i in range(3)]
                f.write(f"| {it['scroll']} | `{it['volume'].split('/')[-1]}` | {it['level']} | {it['label_points']:,} | "
                        f"{it['chunks']} | {len(it['regions'])} | {rng[0]} | {rng[1]} | {rng[2]} |\n")


if __name__ == "__main__":
    sys.exit(main())
