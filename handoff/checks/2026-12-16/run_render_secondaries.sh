set -e
B=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com
R=/home/user/vesuvius-3d-ink-labels/tools/render_surface_volume.py
S=/tmp/claude-0/s/464152736277/scratchpad/sec
cd $S
V41=$B/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr
V47=$B/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr
python3 $R 0841/20260220213127-w00/mesh_9.366um.tifxyz $V41 sv_0841_g0.zarr --slices 28 --sign -1 --window 1400 3380 2468 3915
python3 $R 0841/20260220214732-auto_grown_20260220144552896/mesh_9.366um.tifxyz $V41 sv_0841_g1.zarr --slices 28 --sign -1 --window 601 3358 1401 2848
python3 $R 0841/20260221022814-auto_grown_20260220174252405/mesh_9.366um.tifxyz $V41 sv_0841_g2.zarr --slices 28 --sign -1 --window 868 1781 2202 3115
python3 $R 1447/w058/tifxyz $V47 sv_1447_g0.zarr --slices 31 --sign -1 --window 2676 4512 480 4625
python3 $R 1447/w060/tifxyz $V47 sv_1447_g1.zarr --slices 31 --sign -1 --window 488 4141 1184 4385
echo DONE
