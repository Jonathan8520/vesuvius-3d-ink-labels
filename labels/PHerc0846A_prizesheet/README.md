# PHerc0846A prize sheet: 3D ink scribbles lifted from a 2D ink map (stos format)

3D ink / no-ink scribbles on the **PHerc. 846A First Letters prize sheet**, lifted from a 2D ink map laid on a
surface mesh, in the level-0 voxel frame of
`PHerc0846A/volumes/20250728152254-9.362um-1.2m-113keV-masked.zarr`, written in the exact Parquet schema of
`stos` (`scroll, scribble_id, label, grown, parent_id, points_zyx`). They can be passed to
`python -m vesuvius.ink_detection.stos.train` as they are.

**These labels are automatic and AI-made, not hand-traced.** The lift was made by Claude (an AI model,
Anthropic) under the direction of Jonathan8520. It carries the 2D ink reading of the prize-winning ensemble of Jeff Chen and
David Chen into 3D, at the depth along the mesh normal where the scan's grey levels are highest under that
reading (step 3 below). That reading was confirmed by the Vesuvius Challenge papyrology team
(τούτου ἀνθρώπου, "of this man"). Lift9 lifts 2D maps into 3D in a similar way; other public 3D ink labels at
9.362 µm exist on PHerc0846B (vincentl065, hand strokes on a flattened surface).

| file | scribbles | ink | no_ink | points |
|---|---:|---:|---:|---:|
| `PHerc0846A_prizesheet_train.parquet` | 936 | 229 | 707 | 25,568 |
| `PHerc0846A_prizesheet_eval.parquet` (held out) | 284 | 39 | 245 | 8,093 |

## Sources

- Surface: `PRIZESHEET_11_16_tifxyz` (x/y/z.tif, meta.json; grid step 20 voxels), from Jeff Chen's public
  Drive folder linked in the prize announcement and in [HercUeNet](https://github.com/jeff-j-chen/HercUeNet) (MIT).
- 2D ink map: `PRIZESHEET_11_16/ensemble_z_score.npy` (2161 × 5441, one pixel per voxel on the surface), the
  z-score ensemble of three models (reader-v3 finetune, v8-in finetune, HercUeNet).
- Training data of those three models (added 2026-12-16): the corpus `mix28` of HercUeNet commit `d671acd`
  (2026-11-17, the commit whose prize sheet is `PRIZESHEET_11_16`). Besides PHerc0846A sheets it holds donor segments
  of other scrolls, among them PHerc0841 `20260220213127` (w00) and `20260221022814` and PHerc1447 `20260930144760`
  (w060), but no PHerc0846B segment. Models trained on these labels should not be called unseen on those PHerc0841
  and PHerc1447 segments. See the [report, section 7](../../docs/report.md#7-limits).
- sha256: x.tif `832520a7…beb0`, y.tif `2cc13e16…c4ff`, z.tif `c3c39bc5…a070`, meta.json `6f046442…1e23`,
  ensemble_z_score.npy `41cba60d…0204`.

## Method (`tools/lift_surface_labels.py`)

1. **Ink**: the map is smoothed (σ = 2 px), thresholded at z > 1.3, skeletonized, and the skeleton is kept where
   z > 1.6. The skeleton is split at junctions into simple chains; chains shorter than 12 px are dropped. Each chain
   is one `ink` scribble along the centre line of a letter stroke, 20 px or more inside the mesh.
2. **No ink**: only in the two **interline gaps**. The three text lines are fitted as straight lines on the
   column-band peaks of the map (`lines.json`). The gap centre lines lie half-way between them. A pixel qualifies
   within ±60 px of a gap centre line, where z < 0, at least 30 px from any z > 0.4 and 20 px inside the mesh.
   Each `no_ink` scribble is a horizontal run of 20–60 px, on rows 12 px apart.
3. **Depth**: every surface pixel is placed at `mesh(r, c) + d · n`, where n is the unit mesh normal
   (`cross(∂/∂row, ∂/∂col)`, pointing to −y here). d is measured from the CT itself
   (`tools/render_tifxyz.py`, level 0). On the whole sheet, CT(ink) − CT(background) peaks sharply at
   d = 0…+1 voxel: +7.5 grey levels at full resolution, back to ≈ 0 at ±8. `depth_tiles.json` repeats the
   measurement on 3 × 6 tiles. Each tile uses its own peak (within ±4 voxels) when the contrast is ≥ 6, else
   d = 0.6.
4. **CT support**: tiles where that contrast is below 3 grey levels (4 of 18: the CT does not confirm the map there)
   get no `ink` scribble.
5. **Split**: scribbles whose mean column is < 4100 go to `train`. Those at ≥ 4250 go to `eval`. Nothing is kept
   in between (a 150 px gap, ≈ 1.4 mm). Train scribbles may not cross column 4100.

Reproduce:

```bash
python tools/lift_surface_labels.py --mesh PRIZESHEET_11_16_tifxyz --map ensemble_z_score.npy \
  --meta labels/PHerc0846A_prizesheet/meta846a.json --split-col 4100 --t-bg 0.0 --t-near 0.4 --bg-dist 30 \
  --gaps labels/PHerc0846A_prizesheet/lines.json --gap-half 60 --bg-spacing 12 \
  --depth-tiles labels/PHerc0846A_prizesheet/depth_tiles.json --out lift
python tools/to_stos.py lift_train.json --out PHerc0846A_prizesheet_train.parquet --check-volume
python tools/to_stos.py lift_eval.json --out PHerc0846A_prizesheet_eval.parquet --check-volume
```

## Limits

- **The labels inherit the ensemble's errors.** Very faint ink that the ensemble does not see is never labelled
  `no_ink`, because no_ink is restricted to interline gaps. Ink outside letter cores is not labelled.
- **The mesh decides the sheet.** The sheet is in an extremely dense region (layers ≈ 8 voxels apart). The CT
  contrast peak says the mesh lies on the inked surface on average. Locally it may sit a voxel or two off.
- **One sheet of one scroll** (≈ 0.85 cm²). The `eval` split is spatially held out, but it comes from the same
  sheet.
- PHerc0846A is no longer eligible for First Letters (prize awarded in November 2026). It is not one of the
  thirteen 2027 Grand Prize volumes, so the reserved top-third rule does not apply to it.

## Credits and licence

Ink reading and surface: Jeff Chen and David Chen (Shoddy Ink Detection), from the public folder linked from
[HercUeNet](https://github.com/jeff-j-chen/HercUeNet). HercUeNet is under the MIT licence; the folder states no
separate licence for its data. Scan: Vesuvius Challenge open data (CC BY-NC 4.0). These derived labels are
released under CC BY-NC 4.0. Please credit the Chens' prize-sheet reading and this repository.
