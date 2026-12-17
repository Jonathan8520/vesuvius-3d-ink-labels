set -u
# Umbilicus files of idea 2 (rule 2 of handoff/idee2_liste.md), CT only. Outputs moved to umbilicus/ afterwards.
# Checks against ericnyt's shipped files (c322b77), run first, same script, no z limit (identical points, max diff 0.0):
#   python -I estimate_umbilicus_zmax.py $B/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr chk_PHerc0841__20250821151531.json --ericnyt $E
#   python -I estimate_umbilicus_zmax.py $B/PHerc0139/volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr chk_PHerc0139__20250728140407.json --ericnyt $E
#   (0009B: compared with the PHerc0009B__20250521125136.json written below)
. /tmp/claude-0/s/152533235159/scratchpad/venv/bin/activate
B=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com; E=/tmp/claude-0/s/152533235159/scratchpad/ext/ericnyt
P=/home/user/vesuvius-3d-ink-labels/handoff/checks/2026-12-17/estimate_umbilicus_zmax.py
V1447=$B/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr
python -I $P $V1447 PHerc1447__20250521151220__zlt16198_L5.json --zmax 16198 --ericnyt $E
python -I $P $V1447 PHerc1447__20250521151220__zlt16198_L3.json --zmax 16198 --levels 3 --ericnyt $E
for v in PHerc0306B/volumes/20250521133212-8.640um-1.2m-116keV-masked.zarr PHerc0814/volumes/20250804134230-9.362um-1.2m-113keV-masked.zarr PHerc0500P2/volumes/20250820143440-9.362um-1.2m-113keV-masked.zarr PHerc0009B/volumes/20250521125136-8.640um-1.2m-116keV-masked.zarr PHerc0343P/volumes/20250521134555-8.640um-1.2m-116keV-masked.zarr PHerc0172/volumes/20241024131838-7.910um-53keV-masked.zarr; do
  o=${v%%/*}; id=$(basename $v); id=${id%%-*}
  python -I $P $B/$v ${o}__${id}.json --ericnyt $E
done
echo ALLDONE
