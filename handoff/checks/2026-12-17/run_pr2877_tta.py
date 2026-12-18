"""Run ericnyt's scripts/run_pr2877_exact_benchmark.py (c322b77) unchanged, except that the bridge is called with
tta_flips=TTA (env, default 1). On CUDA the bridge turns horizontal-flip TTA on by itself (tta_flips=None -> cuda),
so the published 0.8117 (NVIDIA L4) used it; on CPU it is off unless forced. Precision: the bridge uses bf16 autocast
only on CUDA; on CPU everything is fp32. FP16=1 (CUDA only) swaps the bf16 autocast for fp16 (T4 has no bf16).
Usage: ERICNYT=<clone> python run_pr2877_tta.py <benchmark args>
"""
import functools, os, runpy, sys
from pathlib import Path

root = Path(os.environ["ERICNYT"]).resolve()
sys.path.insert(0, str(root / "src"))
import torch  # noqa: E402
from recto_stos import bridge_distill_3d as bd3  # noqa: E402

tta = os.environ.get("TTA", "1") == "1"
bd3.infer_multiaxis_poisson_crop_bridge_3d = functools.partial(bd3.infer_multiaxis_poisson_crop_bridge_3d, tta_flips=tta)
# CUBE_CACHE=<dir>: keep each cube's probability map (float32, compressed) so that a killed run resumes where it
# stopped; a cached cube is read back bit for bit. The benchmark only uses res.prob_dhw.
cache = os.environ.get("CUBE_CACHE")
if cache:
    import types
    import numpy as np
    Path(cache).mkdir(parents=True, exist_ok=True)
    _bridge = bd3.infer_multiaxis_poisson_crop_bridge_3d

    def _cached(ct_u8_dhw, *, crop_origin_zyx, **kw):
        f = Path(cache) / ("cube_%d_%d_%d_%dx%dx%d.npz" % (*crop_origin_zyx, *np.shape(ct_u8_dhw)))
        if f.exists():
            return types.SimpleNamespace(prob_dhw=np.load(f)["prob_dhw"])
        res = _bridge(ct_u8_dhw, crop_origin_zyx=crop_origin_zyx, **kw)
        tmp = f.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, prob_dhw=np.asarray(res.prob_dhw, np.float32))
        tmp.rename(f)
        return res
    bd3.infer_multiaxis_poisson_crop_bridge_3d = _cached
if os.environ.get("FP16", "0") == "1":
    _ac = torch.autocast

    def _autocast_fp16(*a, **k):
        if k.get("dtype") is torch.bfloat16:
            k["dtype"] = torch.float16
        return _ac(*a, **k)
    torch.autocast = _autocast_fp16
print(f"[wrapper] tta_flips={tta} fp16_swap={os.environ.get('FP16', '0')} cuda={torch.cuda.is_available()} "
      f"cube_cache={cache}", flush=True)
sys.argv = [str(root / "scripts" / "run_pr2877_exact_benchmark.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
