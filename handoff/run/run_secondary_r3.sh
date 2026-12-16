#!/bin/bash
# Idea 1b, rule 8: reader-v3 on the secondary sets PHerc0841 and PHerc1447 (CPU), after the Kaggle kernel and
# whatever stop (c) gives. Fixed before training (handoff/idee1_liste.md). Usage: bash run_secondary_r3.sh KERNEL_OUT
# KERNEL_OUT = the kernel's train_1b folder (it holds eval_secondary/{0841,1447}__{v8b,r3s}.npz).
set -euo pipefail
K=$(realpath "$1")
S=${S:-/tmp/claude-0/s/464152736277/scratchpad}   # scratch with venv314, weights/reader-v3.pth, sec/
R=$(cd "$(dirname "$0")/../.." && pwd)            # repository root
cd "$S/sec"
# 1. point sets with render pixels (rebuild from public data if missing; sha256 must match)
[ -f pts_0841_rc.npz ] || python3 "$R/tools/make_eval_points.py" 0841-rc 0841 "$S/dry/input/pts/pts_0841.npz" pts_0841_rc.npz
[ -f pts_1447_rc.npz ] || python3 "$R/tools/make_eval_points.py" 1447-rc 1447/w058 1447/w060 "$S/dry/input/pts/pts_1447.npz" pts_1447_rc.npz
echo "aa159890af21ff3b6b44a1d7c1242648d11127ac08a62aaea134a166897aadd6  pts_0841_rc.npz
babab86c6459592831d4645147fc9a1409a23648e87a3cc38a1b1b499bf7216d  pts_1447_rc.npz" | sha256sum -c
# 2. CT renders of the 5 windows (rule 1), if missing
[ -d sv_1447_g1.zarr ] || bash "$R/handoff/checks/2026-12-16/run_render_secondaries.sh"
# 3. reader-v3 forward maps
echo "ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a  $S/weights/reader-v3.pth" | sha256sum -c
for x in 0841_g0 0841_g1 0841_g2 1447_g0 1447_g1; do
  [ -f r3_$x.tif ] || "$S/venv314/bin/python" -I -m vesuvius.ink_detection.inference.infer sv_$x.zarr \
    "$S/weights/reader-v3.pth" r3_$x.tif --overlap 0.5 --blend-mode hann --direction forward --no-compile \
    --num-workers 3 --batch-size 2 > infer_$x.log 2>&1
done
# 4. score at the points' pixels, pair with the kernel's 3D outputs, gap share
mkdir -p "$K/reader_v3_secondary"
for s in 0841 1447; do
  python3 "$R/tools/score_map_points.py" "r3_${s}_g{g}.tif" pts_${s}_rc.npz "$K/reader_v3_secondary/${s}__reader-v3.npz" \
    --ok-from "$K/eval_secondary/${s}__v8b.npz" "$K/eval_secondary/${s}__r3s.npz" --name reader-v3 \
    --render "sv_${s}_g{g}.zarr" | tee "$K/reader_v3_secondary/${s}_score.json"
  python3 "$R/tools/compare_models.py" "$K/eval_secondary/${s}__v8b.npz" "$K/eval_secondary/${s}__r3s.npz" \
    --json "$K/reader_v3_secondary/${s}_student_vs_v8b.json" > /dev/null
  python3 "$R/tools/gap_share.py" "$K/eval_secondary/${s}__v8b.npz" "$K/eval_secondary/${s}__r3s.npz" \
    "$K/reader_v3_secondary/${s}__reader-v3.npz" --json "$K/reader_v3_secondary/${s}_gap_share.json" > /dev/null
done
echo done
