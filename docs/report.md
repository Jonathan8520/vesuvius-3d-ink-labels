# 3D ink labels for PHerc. 846A and a pre-registered fine-tune of Lift9 v8b

**Draft, results pending (the training run is in progress).**

December 2026 Progress Prize submission by Jonathan8520. The labels, the training runs and this report were made
by an AI model (Claude, Anthropic) working for Jonathan8520; nothing here was traced by hand.

## Summary

@@SUMMARY@@

## 1. What this adds

- **3D ink labels on PHerc. 846A** (9.362 µm scan), in the exact `stos` Parquet schema (as of 2026-12-15 we found
  no other public 3D ink labels on this piece):
  936 training scribbles and 284 held-out ones on the First Letters prize sheet. They are automatic: the 2D ink
  reading of Jeff Chen and David Chen is carried into the scan at the depth where the scan's grey levels peak
  under it. Details: [`labels/PHerc0846A_prizesheet/README.md`](../labels/PHerc0846A_prizesheet/README.md).
- **A fine-tune of Lift9 v8b that runs on a free Kaggle T4**, with the unmodified upstream `stos` trainer
  (ScrollPrize/villa `c7de81c8`) and a replay of the upstream human 3D scribbles of five other scrolls, so that the
  model keeps what it knew.
- **A pre-registered test on three other scrolls or pieces**: PHerc0846B (vincentl065's hand strokes), PHerc0841
  (the organisers' labels, villa PR #2877 benchmark, rebuilt point for point) and PHerc1447 (Lift9's set). The plan
  was committed before training ([`docs/preregistration.md`](preregistration.md)); one dated change added PHerc0841.
- **Before/after pictures** of the base `stos` model, Lift9 v8b and the fine-tune on whole surfaces of four scroll
  pieces.

## 2. Labels

| file | scribbles | ink | no_ink | points |
|---|---:|---:|---:|---:|
| `PHerc0846A_prizesheet_train.parquet` | 936 | 229 | 707 | 25,568 |
| `PHerc0846A_prizesheet_eval.parquet` (held out) | 284 | 39 | 245 | 8,093 |

How they are made (`tools/lift_surface_labels.py`, all parameters in the labels README):

1. **Ink** scribbles follow the centre lines of the letter strokes of the Chens' 2D ensemble map (z-score > 1.6
   on the skeleton of z > 1.3), split into simple chains of 12 px or more.
2. **No-ink** scribbles are short horizontal runs in the two gaps between the three text lines, far from any ink
   signal (z < 0, 30 px from any z > 0.4).
3. **Depth**: each surface pixel is moved along the mesh normal by d voxels. d is read from the CT, not assumed:
   the grey-level difference between ink and background pixels, as a function of d, peaks at d = 0…+1 voxel with
   +7.5 grey levels, and falls to about 0 at ±8 voxels. It is measured again on 3 × 6 tiles, each tile using its
   own peak.
4. **CT support**: the 3 tiles of 18 where that difference is under 3 grey levels get no ink scribble.
5. **Split**: mean mesh column < 4100 for training, ≥ 4250 for the held-out set, nothing in between.

The training labels pass the upstream `stos` loader (`load_labels`, tube radius 1) unchanged.

## 3. Training

The recipe is the pre-registered one ([`docs/preregistration.md`](preregistration.md)):

| Setting | Value |
|---|---|
| Start | Lift9 v8b EMA (`stos_9um_v8b_ema.pt`, sha256 `96264699…a1093`) |
| Trainer | upstream `vesuvius.ink_detection.stos.train`, villa `c7de81c8`, unmodified |
| Data | 50 % 846A prize sheet (level 0), 50 % replay of upstream human scribbles of PHerc1667, 0139, Paris4, 0009B, 0500P2 (level 2, ≈ 9.6 µm) |
| Updates | 1500, batch 16 crops of 128³ |
| Learning rate | warm-up to 5e-5 over 100 updates, cosine to 5e-6 |
| Checkpoints | EMA teacher every 250 updates |
| Hardware | one Kaggle Tesla T4, float32 |

**Replay** (`tools/make_replay.py`). The upstream scribbles are scattered over whole scrolls. Staging them all
would not fit in a Kaggle session, so the builder picks compact clusters of scribbles per scroll under a fixed
budget of 128³ chunks, moves them to level 2 (`p2 = (p0 − 1.5) / 4`), merges duplicate voxels and drops grown
voxels claimed by both classes:

| scroll | sites | chunks | rows | points |
|---|---:|---:|---:|---:|
| PHerc1667 | 26 | 2310 | 552 | 345,933 |
| PHerc0139 | 30 | 2338 | 190 | 104,257 |
| PHercParis4 | 6 | 924 | 46 | 18,498 |
| PHerc0009B | 5 | 497 | 14 | 3,543 |
| PHerc0500P2 | 4 | 448 | 12 | 10,982 |

**Staging** (`tools/stage_zarr.py`) copies only the 128³ chunks the trainer can read around the labels (the
trainer's own margin of 321 voxels) into local raw Zarr, about 19 GB in 207 s on Kaggle.

**Timing probe.** A 40-update run measured 13.2 s per update (GPU fully used, 13.7 of 15.4 GB, no out-of-memory),
so 1500 updates take about 5.5 h and the whole session, with evaluation and pictures, fits in Kaggle's 12 h. The
number of updates was not changed.

## 4. Evaluation protocol

- **Selection**: the checkpoint with the highest macro band-max AUC on `846A_dense` (every 4th surface pixel of
  the prize sheet at mesh columns ≥ 4250, 81,608 points), ties to the earlier update. No other scroll is looked at.
- **Tests**, run once on the selected checkpoint:

| set | labels | points (ink) |
|---|---|---:|
| `846B` | vincentl065's hand strokes on PHerc0846B, every 4th pixel | 237,425 (43,960) |
| `0841` | the organisers' labels, villa PR #2877 benchmark, rebuilt point for point | 60,213 (16,041) |
| `1447` | YoussefMoNader's windings w058 and w060, certainty mask | 443,292 (111,061) |

- **Metrics**: Lift9's. The point AUC is read at the label point; the band-max AUC takes the maximum logit over
  offsets of −4 to +4 voxels along the surface normal, which forgives a mesh that sits a voxel or two off the ink.
  Both are macro averages over segments or sheets.
- **Uncertainty**: paired bootstrap over 64³ blocks (2000 resamples), 95 % interval (`tools/compare_models.py`).
- **Check of the evaluator**: on PHerc1447 our band-max scores of base and v8b (0.521 and 0.537) agree within 0.002 with the values
  Lift9 published (0.523 and 0.537); our PHerc0841 point set has exactly the 60,213 points of PR #2877.

## 5. Results

@@RESULTS@@

## 6. Pictures

Each picture is a flattened surface: one pixel per render point (every 4th surface pixel on PHerc0846A and
PHerc0846B, every 2nd on PHerc0841 and PHerc1447), white where the model says ink. The settings were fixed on
2026-12-15 from the base and v8b pictures only, before any picture of the fine-tuned model existed:
band-max logit (maximum over normal offsets −4..+4 voxels), Gaussian blur σ = 1 render pixel ignoring missing
points, then a stretch from the 50th to the 99.7th percentile of each panel, so that models with different
calibration can be compared by eye. The top panel of each sheet is the reference: the Chens' 2D ink map on
PHerc0846A, vincentl065's strokes on PHerc0846B, the organisers' labels on PHerc0841 and YoussefMoNader's labels
on PHerc1447. On PHerc0846A, the dashed lines mark mesh columns 4100 and 4250: training labels lie left of the
first, the held-out columns right of the second.

@@PICTURES_RESULTS@@

## 7. Limits

@@LIMITS@@

## 8. Reproduce

@@REPRODUCE@@

## 9. Credits and licences

- Ink reading and surface of the PHerc. 846A prize sheet: Jeff Chen and David Chen (Shoddy Ink Detection),
  [HercUeNet](https://github.com/jeff-j-chen/HercUeNet) (MIT); their data folder states no separate licence.
- `stos` model, trainer and human 3D scribbles: Vesuvius Challenge / ScrollPrize villa.
- Lift9 v8b: andreBurnt, [stos-9um-3d-ink](https://github.com/andreBurnt/stos-9um-3d-ink) (MIT).
- PHerc0846B hand strokes: vincentl065, `herculaneum-ink-labels` (CC BY-NC 4.0).
- PHerc0841 benchmark: villa PR #2877 (`surface_benchmark.py`) and the organisers' ink labels.
- PHerc1447 windings and labels: YoussefMoNader.
- Scans: Vesuvius Challenge open data (CC BY-NC 4.0).
- Code here: MIT. Labels and model weights here: CC BY-NC 4.0.
