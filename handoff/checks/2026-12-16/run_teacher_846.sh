set -e
B=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com
S=/tmp/claude-0/s/464152736277/scratchpad
cd $S/t1b
python3 /home/user/vesuvius-3d-ink-labels/tools/render_surface_volume.py $S/dl/chen/PRIZESHEET_11_16_tifxyz $B/PHerc0846A/volumes/20250728152254-9.362um-1.2m-113keV-masked.zarr sv_846A.zarr --slices 28 --first -13.5 --sign -1
python3 /home/user/vesuvius-3d-ink-labels/tools/render_surface_volume.py $S/dl/846b/surface.tifxyz $B/PHerc0846B/volumes/20250804142305-9.362um-1.2m-113keV-masked.zarr sv_846B.zarr --slices 28 --first -13.5 --sign 1
for s in 846A 846B; do
  $S/venv314/bin/python -I -m vesuvius.ink_detection.inference.infer sv_$s.zarr $S/weights/reader-v3.pth r3_$s.tif --overlap 0.5 --blend-mode hann --direction both --no-compile --num-workers 3 --batch-size 2 > infer_$s.log 2>&1
done
echo DONE
