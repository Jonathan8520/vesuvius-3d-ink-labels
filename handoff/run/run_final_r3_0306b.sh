#!/bin/bash
# Idea 1b, rule 8: reader-v3 on PHerc0306B w074 (CPU), ONLY if the kernel's stop (c) gave go and the kernel ran the
# 0306B pass (summary.json "go": true, eval_0306B/results.json present). Fixed before training. Single pass: run once.
# Usage: bash run_final_r3_0306b.sh KERNEL_OUT
set -euo pipefail
K=$(realpath "$1")
S=${S:-/tmp/claude-0/s/464152736277/scratchpad}
R=$(cd "$(dirname "$0")/../.." && pwd)
python3 -c "import json,sys; d=json.load(open('$K/summary.json')); sys.exit(0 if d.get('go') and 'test_0306B' in d else 1)" \
  || { echo "stop (c) or (d): PHerc0306B is not used"; exit 1; }
B=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com
mkdir -p "$S/final0306b" && cd "$S/final0306b"
echo "e6f14ec22d3c5cf2b37836cbb9141bae08c55b5bc1f89f4e07c202d424d64c29  $S/dl/claimmesh/x.tif
40793e5db03ff0d00197e0ca39e212793faabd47ce7fb1a44bb4834082cd8135  $S/pts/pts_0306B_w074.npz
ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a  $S/weights/reader-v3.pth" | sha256sum -c
# rule 1: whole claim render, 31 layers, normal inward on this mesh (4.7 % outward) -> sign +1
[ -d sv_0306B.zarr ] || python3 "$R/tools/render_surface_volume.py" "$S/dl/claimmesh" \
  $B/PHerc0306B/volumes/20250521133212-8.640um-1.2m-116keV-masked.zarr sv_0306B.zarr --slices 31 --first -15 --sign 1
[ -f r3_0306B.tif ] || "$S/venv314/bin/python" -I -m vesuvius.ink_detection.inference.infer sv_0306B.zarr \
  "$S/weights/reader-v3.pth" r3_0306B.tif --overlap 0.5 --blend-mode hann --direction forward --no-compile \
  --num-workers 3 --batch-size 2 > infer_0306B.log 2>&1
E="$K/eval_0306B"
python3 "$R/tools/score_map_points.py" r3_0306B.tif "$S/pts/pts_0306B_w074.npz" "$E/0306B_w074__reader-v3.npz" \
  --ok-from "$E/0306B_w074__v8b.npz" "$E/0306B_w074__r3s.npz" --name reader-v3 --render sv_0306B.zarr > "$E/reader-v3_score.json"
# main result (criterion fixed in rule 8): student - v8b, band-max, blocks 64^3, 2000 draws, seed 0
python3 "$R/tools/compare_models.py" "$E/0306B_w074__v8b.npz" "$E/0306B_w074__r3s.npz" --json "$E/student_vs_v8b.json" > /dev/null
python3 "$R/tools/gap_share.py" "$E/0306B_w074__v8b.npz" "$E/0306B_w074__r3s.npz" "$E/0306B_w074__reader-v3.npz" \
  --json "$E/gap_share.json" > /dev/null
echo "done: results in $E (read them once, all published)"
