#!/bin/bash
# Idea 2, rule 7 of handoff/idee2_liste.md: the single final pass on PHerc0306B w074. Committed before any result of
# (c) and before any output on 0306B. Runs ONLY if gate (c) said go (handoff/idee2_data/gate_c.json, "go": true).
# Closed list of arms, in this order: (1) bridge + reader-v3 frozen, (2) bridge + adapted reader, (3) bridge + witness,
# (4) reader-v3 2D on the 31-layer render of Prodigle's mesh (ceiling, scored at the pixel), (5) bridge + argus-v3;
# (6-8) public bridges only through their own commands, committed before launch (handoff/run/), else not run.
# Arms 1, 2, 3 and 5 are never cut. No output is read before the last arm has finished; then the comparisons below.
# Bridge arms on CPU (fp32) unless the fp16 check of rule 3 passed for that arm (then DEVICE=cuda with FP16=1).
#
# usage: bash run_final_idee2_0306b.sh PTS_0306B.npz MESHDIR WEIGHTS_DIR OUT_DIR [DEVICE]
#   PTS_0306B.npz  jonathan8520/encre3d-0306b-points (sha256 40793e5d...)
#   MESHDIR        Prodigle's claim mesh (x.tif sha256 e6f14ec2..., as in 1b), x/y/z.tif + meta.json only
#   WEIGHTS_DIR    reader-v3.pth, argus-v3.pth, reader-v3-idee2-adapte.pth, reader-v3-idee2-temoin.pth
set -euo pipefail
PTS=$(realpath "$1"); MESH=$(realpath "$2"); WD=$(realpath "$3"); OUT=$(realpath -m "$4"); DEV=${5:-cpu}
R=$(cd "$(dirname "$0")/../.." && pwd)
E=${ERICNYT:?clone of ericnyt/vesuvius-3d-recto-stos at c322b77}
python3 -c "import json,sys; d=json.load(open('$R/handoff/idee2_data/gate_c.json')); sys.exit(0 if d.get('go') is True else 1)" \
  || { echo "gate (c) did not say go: PHerc0306B is not used"; exit 1; }
SHA_A=$(python3 -c "import json; print(json.load(open('$R/handoff/idee2_data/train_sha.json'))['adapte'])")
SHA_T=$(python3 -c "import json; print(json.load(open('$R/handoff/idee2_data/train_sha.json'))['temoin'])")
echo "40793e5db03ff0d00197e0ca39e212793faabd47ce7fb1a44bb4834082cd8135  $PTS
e6f14ec22d3c5cf2b37836cbb9141bae08c55b5bc1f89f4e07c202d424d64c29  $MESH/x.tif
ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a  $WD/reader-v3.pth
2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3  $WD/argus-v3.pth
$SHA_A  $WD/reader-v3-idee2-adapte.pth
$SHA_T  $WD/reader-v3-idee2-temoin.pth" | sha256sum -c
B=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com
VOL=$B/PHerc0306B/volumes/20250521133212-8.640um-1.2m-116keV-masked.zarr
UMB=$R/handoff/checks/2026-12-17/umbilicus/PHerc0306B__20250521133212.json
mkdir -p "$OUT" && cd "$OUT"
run_arm() {  # $1 arm name, $2 weights file, $3 sha256
  [ -f "$OUT/0306B_w074__$1.npz" ] && return 0
  for sh in 0/1; do
    FP16=$([ "$DEV" = cuda ] && echo 1 || echo 0) python3 -I "$R/tools/eval_bridge_points.py" "$PTS" "$OUT" \
      --name 0306B_w074 --arm "$1" --reader "$2" --sha256 "$3" --volume "$VOL" --voxel-um 8.64 --umbilicus "$UMB" \
      --ericnyt "$E" --zmax 15898 --shard $sh --device "$DEV" --cache-dir "$OUT/cache" > "$OUT/log_$1.txt" 2>&1
  done
  python3 -I "$R/tools/eval_bridge_points.py" "$PTS" --merge "$OUT" --name 0306B_w074 --arm "$1" > /dev/null
}
run_arm fige "$WD/reader-v3.pth" ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a
run_arm adapte "$WD/reader-v3-idee2-adapte.pth" "$SHA_A"
run_arm temoin "$WD/reader-v3-idee2-temoin.pth" "$SHA_T"
# arm 4: reader-v3 2D on the claim render, 31 layers, inward mesh normal -> sign +1 (rule 1 of 1b), villa inference
[ -d sv_0306B.zarr ] || python3 "$R/tools/render_surface_volume.py" "$MESH" "$VOL" sv_0306B.zarr --slices 31 --first -15 --sign 1
[ -f r3_0306B.tif ] || ${VILLA_PY:?python with villa vesuvius installed} -I -m vesuvius.ink_detection.inference.infer \
  sv_0306B.zarr "$WD/reader-v3.pth" r3_0306B.tif --overlap 0.5 --blend-mode hann --direction forward --no-compile \
  --num-workers 3 --batch-size 2 > infer_0306B.log 2>&1
python3 "$R/tools/score_map_points.py" r3_0306B.tif "$PTS" "$OUT/0306B_w074__reader-v3-2d.npz" \
  --ok-from "$OUT/0306B_w074__fige.npz" "$OUT/0306B_w074__adapte.npz" --name reader-v3-2d --render sv_0306B.zarr \
  > "$OUT/reader-v3-2d_score.json"
run_arm argus "$WD/argus-v3.pth" 2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3
# comparisons fixed in rule 7 (B - A), blocks 64^3 (main) and 192^3 (beside), 2000 draws, seed 0
for blk in 64 192; do
  python3 "$R/tools/compare_models.py" "$OUT/0306B_w074__fige.npz" "$OUT/0306B_w074__adapte.npz" --block $blk \
    --json "$OUT/adapte_vs_fige_b$blk.json" > /dev/null
  python3 "$R/tools/compare_models.py" "$OUT/0306B_w074__temoin.npz" "$OUT/0306B_w074__adapte.npz" --block $blk \
    --json "$OUT/adapte_vs_temoin_b$blk.json" > /dev/null
  python3 "$R/tools/compare_models.py" "$OUT/0306B_w074__argus.npz" "$OUT/0306B_w074__adapte.npz" --block $blk \
    --json "$OUT/adapte_vs_argus_b$blk.json" > /dev/null
done
echo "done: results in $OUT (read once, all published)"
