"""Idea 2 (handoff/idee2_liste.md, rule 6): one shard of the development scoring, on a Kaggle CPU session (fp32).

Scores the bridge (ericnyt c322b77, rule 1, TTA on) with one reader at the registered points of PHerc0841 (PR #2877)
or PHerc1447 (w058 + w060, z <= 14 488; --zmax 16198), through tools/eval_bridge_points.py at REPO_COMMIT, and writes
the shard's sums (num, den) and its json. Shards are merged afterwards with `eval_bridge_points.py --merge`.
Weights are checked by sha256 before they are loaded; the point set by sha256 before anything runs.
"""
import hashlib, json, os, subprocess, sys, time, urllib.request
from pathlib import Path

REPO_COMMIT = "@@REPO_COMMIT@@"
SET, ARM, SHARD = "@@SET@@", "@@ARM@@", "@@SHARD@@"
WEIGHTS = {  # arm: (source, sha256)
    "fige": ("hf:domenicor046/reader-v3/reader-v3.pth", "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a"),
    "argus": ("hf:ruiconte/argus-v3/argus-v3.pth", "2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3"),
    "adapte": ("input:@@TRAIN_DIR@@/reader-v3-idee2-adapte.pth", "@@SHA_ADAPTE@@"),
    "temoin": ("input:@@TRAIN_DIR@@/reader-v3-idee2-temoin.pth", "@@SHA_TEMOIN@@"),
}
SETS = {  # set: (points file, sha256, volume, voxel um, umbilicus file in the repo, zmax)
    "0841": ("pts_0841.npz", "ab065ff139aa4fd9e68190108b9dd163caf37c3ed66cd2eccef49dcd99aec97d",
             "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/volumes/"
             "20250821151531-9.366um-1.2m-113keV-masked.zarr", 9.366,
             "handoff/checks/2026-12-17/umbilicus/chk_PHerc0841__20250821151531.json", 19400),
    "1447": ("pts_1447.npz", "7081a02abe2126b9cd55c4d304a5d8bf96512725b33655d69ec995d18453d71a",
             "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/"
             "20250521151220-8.640um-1.2m-116keV-masked.zarr", 8.64,
             "handoff/checks/2026-12-17/umbilicus/PHerc1447__20250521151220__zlt16198_L3.json", 16198),
    # final single pass (rule 7), CPU fp32 as development (Jonathan, 21/12)
    "0306B": ("pts_0306B_w074.npz", "40793e5db03ff0d00197e0ca39e212793faabd47ce7fb1a44bb4834082cd8135",
              "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0306B/volumes/"
              "20250521133212-8.640um-1.2m-116keV-masked.zarr", 8.64,
              "handoff/checks/2026-12-17/umbilicus/PHerc0306B__20250521133212.json", 15898),
}
W = Path("/kaggle/working")
RAW = f"https://raw.githubusercontent.com/Jonathan8520/vesuvius-3d-ink-labels/{REPO_COMMIT}/"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


t0 = time.time()
subprocess.run(["git", "clone", "-q", "https://github.com/ericnyt/vesuvius-3d-recto-stos.git", str(W / "ericnyt")], check=True)
subprocess.run(["git", "-C", str(W / "ericnyt"), "checkout", "-q", "c322b77"], check=True)
for f in ("tools/eval_bridge_points.py", SETS[SET][4]):
    (W / Path(f).name).write_bytes(urllib.request.urlopen(RAW + f, timeout=60).read())
pts_name, pts_sha, vol, um, ufile, zmax = SETS[SET]
pts = next(Path("/kaggle/input").rglob(pts_name))
assert sha256(pts) == pts_sha, "point set changed"
src, wsha = WEIGHTS[ARM]
if src.startswith("hf:"):
    repo, fname = src[3:].rsplit("/", 1)
    wp = W / fname
    wp.write_bytes(urllib.request.urlopen(urllib.request.Request(
        f"https://huggingface.co/{repo}/resolve/main/{fname}", headers={"User-Agent": "recto-stos/0.1"}),
        timeout=600).read())
else:
    wp = next(Path("/kaggle/input").rglob(Path(src[6:]).name))
assert sha256(wp) == wsha, f"weights sha256 of {ARM}"
cmd = [sys.executable, "-I", str(W / "eval_bridge_points.py"), str(pts), str(W / "out"), "--name", SET, "--arm", ARM,
       "--reader", str(wp), "--sha256", wsha, "--volume", vol, "--voxel-um", str(um),
       "--umbilicus", str(W / Path(ufile).name), "--ericnyt", str(W / "ericnyt"), "--zmax", str(zmax),
       "--shard", SHARD, "--device", "cpu", "--cache-dir", str(W / "cache")]
with open(W / "run.log", "w") as log:
    rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
(W / "summary.json").write_text(json.dumps({"repo_commit": REPO_COMMIT, "set": SET, "arm": ARM, "shard": SHARD,
                                            "returncode": rc, "elapsed_s": time.time() - t0, "cmd": cmd[2:]}, indent=1))
subprocess.run(["rm", "-rf", str(W / "cache"), str(W / "ericnyt")])
if src.startswith("hf:"):
    wp.unlink()   # keep the kernel output small: only the shard sums, its json, the log and the summary
