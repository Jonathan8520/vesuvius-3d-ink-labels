"""Write the folders of the development kernels (rule 6): one Kaggle CPU kernel per (set, arm, shard).
  python make_dev_kernels.py OUT_DIR REPO_COMMIT ARMS [--sha-adapte S --sha-temoin S]
Shards: 0841 in 2, 1447 in 6 (cubes dealt round-robin by tools/eval_bridge_points.py --shard; the merge checks that
every cube is covered exactly once, so a 1447 shard 2/3 run elsewhere stands for 2/6 and 5/6).
"""
import argparse, json
from pathlib import Path

SHARDS = {"0841": 2, "1447": 6, "0306B": 2}   # Kaggle CPU: about 386 s per cube (measured by (R)), 12 h per session
ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("commit"); ap.add_argument("arms")
ap.add_argument("--sha-adapte", default="@@"); ap.add_argument("--sha-temoin", default="@@")
ap.add_argument("--sets", default="0841,1447")
ap.add_argument("--skip", default="", help="comma list of set-arm-i to leave out (covered elsewhere)")
a = ap.parse_args()
src = (Path(__file__).parent / "eval_idee2_dev.py").read_text()
for st, n in SHARDS.items():
    if st not in a.sets.split(","):
        continue
    for arm in a.arms.split(","):
        for i in range(n):
            if f"{st}-{arm}-{i}" in a.skip.split(","):
                continue
            kid = (f"encre3d-idee2-final-0306b-{arm}-{i}of{n}" if st == "0306B"
                   else f"encre3d-idee2-dev-{st}-{arm}-{i}of{n}")
            d = Path(a.out) / kid
            d.mkdir(parents=True, exist_ok=True)
            code = (src.replace("@@REPO_COMMIT@@", a.commit).replace("@@SET@@", st).replace("@@ARM@@", arm)
                    .replace("@@SHARD@@", f"{i}/{n}").replace("@@TRAIN_DIR@@", "encre3d-idee2-train")
                    .replace("@@SHA_ADAPTE@@", a.sha_adapte).replace("@@SHA_TEMOIN@@", a.sha_temoin))
            (d / "eval_idee2_dev.py").write_text(code)
            meta = {"id": f"jonathan8520/{kid}", "title": kid.replace("-", " "), "code_file": "eval_idee2_dev.py",
                    "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": False,
                    "enable_tpu": False, "enable_internet": True,
                    "dataset_sources": ["jonathan8520/encre3d-0306b-points" if st == "0306B"
                                        else "jonathan8520/encre3d-eval-points"], "competition_sources": [],
                    "kernel_sources": ["jonathan8520/encre3d-idee2-train"] if arm in ("adapte", "temoin") else [],
                    "model_sources": []}
            (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
            print(d)
