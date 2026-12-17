"""Rule 4 of handoff/idee2_liste.md: the recording reader keeps exactly what the bridge gives its reader.

On the first N cubes of a roll's walk order: (1) the bridge with reader-v3 (tta_flips=False), its leaf logits read
from l_leaves after each call of the leaf scorer; (2) the recording bridge of tools/idee2_data.py; reader-v3 applied
to each recorded (padded) slab must give the same leaf logits on valid pixels, max |diff| <= 1e-5.
  python check_recorder.py OUT_DIR ROLL N --ericnyt CLONE --umbilicus DIR --weights reader-v3.pth --cache DIR
"""
import json, sys
from pathlib import Path
import numpy as np

out, roll, ncubes = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
kw = dict(zip(sys.argv[4::2], sys.argv[5::2]))
sys.path.insert(0, str(Path(kw["--ericnyt"]) / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import torch
import idee2_data as D
from recto_stos import bridge_distill_3d as bd3
from recto_stos.crop_recto_bridge import UmbilicusCurve, load_whitelisted_25d_reader

obj, vkey, um, ufile = D.ROLLS[roll]
umb = UmbilicusCurve.load(str(Path(kw["--umbilicus"]) / ufile))
r3, _ = load_whitelisted_25d_reader(kw["--weights"], device="cpu")
vol = D.ct_source(vkey, kw["--cache"])
cand = json.load(open(out / "candidates.json"))["order"][roll][:ncubes]
orig = bd3.score_foliation_leaves_batched_25d
res = []
for c in cand:
    origin = tuple(c["cube"])
    cube = np.asarray(vol.read_padded_cube(*origin, D.CROP)[:D.CROP, :D.CROP, :D.CROP], np.uint8)
    ref = []

    def capture(leaves, **k):
        n = orig(leaves, **k)
        for (k_i, vf0, vf1, uf0, uf1, pts, valid, _) in leaves:
            ref.append((k["l_leaves"][k_i, vf0:vf1, uf0:uf1].copy(), valid))
        return n
    bd3.score_foliation_leaves_batched_25d = capture
    with torch.no_grad():
        bd3.infer_multiaxis_poisson_crop_bridge_3d(
            cube, crop_origin_zyx=origin, voxel_um=um, umbilicus=umb, reader_models=[r3], stos_models=None,
            surface_m7_prob_dhw=None, cdf_lut_256=None, foliation_step_vox=4.0, foliation_axes="auto",
            depth_offsets=(0.0,), leaf_batch_size=16, tta_flips=False, device="cpu")
    bd3.score_foliation_leaves_batched_25d = orig
    run = D.recording_bridge(kw["--ericnyt"], keep_padded=True)
    leaves = run(cube, origin, um, umb)
    bd3.score_foliation_leaves_batched_25d = orig
    assert len(leaves) == len(ref), (len(leaves), len(ref))
    md = 0.0
    for L, (lref, valid) in zip(leaves, ref):
        hf, wf = valid.shape
        with torch.no_grad():
            o = r3(torch.from_numpy(L["slab_pad"])[None, None])[0, 0, :hf, :wf].clamp(-30, 30).numpy()
        md = max(md, float(np.abs(o[valid] - lref[valid]).max()))
    res.append({"cube": c["cube"], "leaves": len(leaves), "max_abs_diff": md})
    print(res[-1], flush=True)
ok = all(r["max_abs_diff"] <= 1e-5 for r in res)
print(json.dumps({"roll": roll, "cubes": res, "pass": ok}))
