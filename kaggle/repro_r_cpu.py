"""Idea 2, check (R) of handoff/idee2_liste.md (rule 3), on a Kaggle CPU session (no GPU).

Runs ericnyt's scripts/run_pr2877_exact_benchmark.py at c322b77, unchanged, through our wrapper
handoff/checks/2026-12-17/run_pr2877_tta.py (TTA=1: horizontal-flip TTA forced, as on the GPU run of 0.8117), with
argus-v3 whose sha256 is checked before it is loaded: --reader-models argus-v3 --stock-foliation-step 4.0
--depth-offsets=0 --device cpu, fp32. Pass if the 3-segment band-max mean is within 0.8117 +/- 0.0100.
"""
import hashlib, json, os, subprocess, sys, time, urllib.request
from pathlib import Path

REPO_COMMIT = "@@REPO_COMMIT@@"
ERICNYT_COMMIT = "c322b77"
ARGUS_SHA = "2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3"
W = Path("/kaggle/working")
t0 = time.time()
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "zstandard", "numcodecs", "tifffile"], check=False)
subprocess.run(["git", "clone", "-q", "https://github.com/ericnyt/vesuvius-3d-recto-stos.git", str(W / "ericnyt")], check=True)
subprocess.run(["git", "-C", str(W / "ericnyt"), "checkout", "-q", ERICNYT_COMMIT], check=True)
head = subprocess.run(["git", "-C", str(W / "ericnyt"), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
wrap = W / "run_pr2877_tta.py"
wrap.write_bytes(urllib.request.urlopen(
    f"https://raw.githubusercontent.com/Jonathan8520/vesuvius-3d-ink-labels/{REPO_COMMIT}/handoff/checks/2026-12-17/run_pr2877_tta.py",
    timeout=60).read())
cache = W / "cache"
(cache / "reader_weights").mkdir(parents=True, exist_ok=True)
wp = cache / "reader_weights" / "argus-v3.pth"
wp.write_bytes(urllib.request.urlopen(urllib.request.Request(
    "https://huggingface.co/ruiconte/argus-v3/resolve/main/argus-v3.pth", headers={"User-Agent": "recto-stos/0.1"}),
    timeout=600).read())
h = hashlib.sha256(wp.read_bytes()).hexdigest()
assert h == ARGUS_SHA, f"argus-v3 sha256 {h}"
import torch  # noqa: E402
env = dict(os.environ, ERICNYT=str(W / "ericnyt"), TTA="1", FP16="0", CUDA_VISIBLE_DEVICES="")
cmd = [sys.executable, "-I", str(wrap), "--reader-models", "argus-v3", "--stock-foliation-step", "4.0",
       "--depth-offsets=0", "--device", "cpu", "--cache-dir", str(cache), "--out", str(W / "pr2877_cpu_fp32_tta.json"),
       "--out-md", str(W / "pr2877_cpu_fp32_tta.md")]
with open(W / "run.log", "w") as log:
    rc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
summ = {"repo_commit": REPO_COMMIT, "ericnyt_head": head, "argus_sha256": h, "torch": torch.__version__,
        "cpu_count": os.cpu_count(), "returncode": rc, "elapsed_s": time.time() - t0, "cmd": cmd[2:]}
if (W / "pr2877_cpu_fp32_tta.json").exists():
    r = json.load(open(W / "pr2877_cpu_fp32_tta.json"))["arms"]["stock"]
    summ["mean_band_max_auc"] = r["mean_band_max_auc"]
    summ["segments"] = {k: v["9.366um_band_max"] for k, v in r["segments"].items()}
    summ["R_pass"] = abs(r["mean_band_max_auc"] - 0.8117) <= 0.0100
(W / "summary.json").write_text(json.dumps(summ, indent=1))
print(json.dumps(summ, indent=1))
