"""Rule 6, tool checks (2) and (3).
(2) For the first K cubes of a point set, the probability map written by tools/eval_bridge_points.py (--dump-cubes)
    equals, within 1e-6, a direct call of infer_multiaxis_poisson_crop_bridge_3d with exactly the arguments of
    _infer_stock in ericnyt's run_pr2877_exact_benchmark.py (lines 915-927) plus tta_flips=True, same umbilicus and
    voxel size.
(3) reader-v3 loaded from the local file gives the same map as reader-v3 from the loader's whitelist, on 1 cube.
  python check_tool_identity.py DUMP_DIR NAME ARM VOLUME_URL VOXEL_UM UMBILICUS ERICNYT WEIGHTS [--whitelist-id ID]
"""
import glob, json, sys
from pathlib import Path
import numpy as np

dump, name, arm, vol_url, um, umbf, eric, weights = sys.argv[1:9]
wl = sys.argv[sys.argv.index("--whitelist-id") + 1] if "--whitelist-id" in sys.argv else None
sys.path.insert(0, str(Path(eric) / "src"))
import torch
from recto_stos import bridge_distill_3d as bd3
from recto_stos.crop_recto_bridge import UmbilicusCurve, load_whitelisted_25d_reader
from recto_stos.infer_3d_crop import VolumeSliceSource

umb = UmbilicusCurve.load(umbf)
vol = VolumeSliceSource(vol_url, cache_dir=Path(dump) / "zcache")
readers = {"local": load_whitelisted_25d_reader(weights, device="cpu")[0]}
if wl:
    readers["whitelist"] = load_whitelisted_25d_reader(wl, cache_dir=Path(dump) / "wl", device="cpu")[0]
res = []
for k, f in enumerate(sorted(glob.glob(f"{dump}/{name}__{arm}__cube_*.npz"))):
    z = np.load(f)
    z0, y0, x0 = (int(v) for v in z["origin"])
    shape = vol.shape
    z1, y1, x1 = min(shape[0], z0 + 256), min(shape[1], y0 + 256), min(shape[2], x0 + 256)
    cube = np.asarray(vol.read_padded_cube(z0, y0, x0, 256)[: z1 - z0, : y1 - y0, : x1 - x0], np.uint8)
    out = {"cube": [z0, y0, x0]}
    for rn, rm in readers.items():
        if rn == "whitelist" and k > 0:
            continue
        with torch.no_grad():
            r = bd3.infer_multiaxis_poisson_crop_bridge_3d(
                cube, crop_origin_zyx=(z0, y0, x0), voxel_um=float(um), umbilicus=umb, reader_models=[rm],
                reader_weights=None, foliation_step_vox=4.0, foliation_axes="auto", depth_offsets=(0.0,),
                leaf_batch_size=16, device="cpu", tta_flips=True)
        out[f"max_abs_diff_{rn}"] = float(np.abs(r.prob_dhw - z["prob_dhw"]).max())
    res.append(out)
    print(out, flush=True)
ok = all(r["max_abs_diff_local"] <= 1e-6 for r in res) and all(r.get("max_abs_diff_whitelist", 0) <= 1e-6 for r in res)
print(json.dumps({"name": name, "arm": arm, "cubes": res, "pass": ok}))
