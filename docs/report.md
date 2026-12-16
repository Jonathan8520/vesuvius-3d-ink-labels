# 3D ink labels for PHerc. 846A and a pre-registered fine-tune of Lift9 v8b

December 2026 Progress Prize submission by Jonathan8520, who directed the work: goal, working rules (measured
claims only, tests fixed before training, every result published), choice of the test scrolls and releases. The
code, the labels, the training runs and this report were made by an AI model (Claude, Anthropic) under his
direction; nothing here was traced by hand.

## Summary

- **Labels.** 1,220 automatic 3D ink / no-ink scribbles on the PHerc. 846A prize sheet (9.362 µm), in the exact
  `stos` Parquet schema, made by lifting the Chens' 2D ink reading into the scan at the depth where the CT
  grey levels peak under it.
- **Fine-tune.** Lift9 v8b, 1500 updates with the unmodified upstream `stos` trainer on one free Kaggle T4
  (5.3 h), half 846A labels and half replay of the upstream human scribbles of five other scrolls. Plan, selection
  rule and tests were committed before the run.
- **Main result (pre-registered).** On PHerc0846B, the other piece of the same scroll, labelled by hand by
  another person (vincentl065) and never used here for training or selection, the band-max AUC rises from
  0.576 (v8b) to **0.655**: **+7.9 points, 95 % interval [+5.4, +10.4]**. Base `stos`: 0.539.
- **Other scrolls.** PHerc1447: +1.2 [−0.3, +2.8] over v8b. PHerc0841: −1.1 [−3.6, +1.5]. The pre-registered
  rule allowed a drop of at most 1 point; on PHerc0841 the drop is 1.1 points, so **that criterion is not met**,
  although the interval includes zero. The gain is specific to PHerc. 846, not general. The models that made our
  846A labels had been trained on parts of both of these test sets, so these two tests are not independent of the
  labels (section 7, *Lineage of the labels*, added 2026-12-16).
- **Weight average (secondary, registered before it was computed).** Averaging v8b and the fine-tune
  (WiSE-FT, α = 0.5) keeps +6.1 [+4.4, +7.8] on PHerc0846B and stays within the 1-point limit on both other
  scrolls (PHerc0841 −0.5, PHerc1447 +1.0).
- **Pictures.** On the PHerc. 846A sheet the fine-tune shows the text lines and many letter strokes, also in the
  held-out columns, where base and v8b show none. On PHerc0846B, PHerc0841 and PHerc1447 no model shows a readable
  letter.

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
voxels claimed by both classes (the chunk column is the builder's budget count; the chunks actually staged with
the trainer's margin are listed, with coordinates, in [`training_regions.json`](training_regions.json)):

| scroll | sites | chunks (budget) | rows | points |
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

Band-max AUC (macro over segments or sheets; ×100). Differences with the paired 64³-block bootstrap, 95 %
interval. `ft846a` is the selected checkpoint (update 750).

| set | base | v8b | ft846a | ft846a − v8b | ft846a − base |
|---|---:|---:|---:|---|---|
| **PHerc0846B** (test, main) | 53.85 | 57.57 | **65.48** | **+7.91 [+5.44, +10.40]** | +11.63 [+8.68, +14.33] |
| PHerc0841 (test, other scroll) | 54.52 | 58.30 | 57.17 | −1.13 [−3.64, +1.45] | +2.65 [−0.64, +6.00] |
| PHerc1447 (test, other scroll) | 52.12 | 53.72 | 54.96 | +1.24 [−0.30, +2.75] | +2.84 [+1.04, +4.53] |
| 846A held-out columns (selection) | 74.73 | 75.00 | 89.13 | +14.13 [+10.69, +17.73] | +14.40 [+9.85, +19.88] |
| 846A held-out scribbles | 83.08 | 84.44 | 94.09 | +9.66 [+4.88, +14.37] | +11.01 [+4.38, +18.79] |

Point AUC (×100), same models:

| set | base | v8b | ft846a | ft846a − v8b |
|---|---:|---:|---:|---|
| PHerc0846B | 54.81 | 57.45 | 66.39 | +8.94 [+6.62, +11.35] |
| PHerc0841 | 54.50 | 57.15 | 57.00 | −0.15 [−2.71, +2.51] |
| PHerc1447 | 52.37 | 53.43 | 55.34 | +1.91 [+0.42, +3.41] |

Per segment (band-max ×100, v8b → ft846a): PHerc0841 `w00` 59.16 → 54.66, first auto-grown segment
60.04 → 56.55, second 55.71 → 60.31; PHerc1447 `w058` 53.00 → 53.11, `w060` 54.43 → 56.81.

**Against the pre-registered criteria**

| criterion | result |
|---|---|
| Gain on PHerc0846B over v8b, interval above zero (main claim) | **met**: +7.91 [+5.44, +10.40] |
| No drop of more than 1 point on PHerc1447 | met: +1.24 |
| No drop of more than 1 point on PHerc0841 | **not met**: −1.13 (interval [−3.64, +1.45]) |
| Gain on an unseen scroll with interval above zero (second claim) | not met (PHerc1447 band-max interval includes zero; its point AUC gain, +1.91 [+0.42, +3.41], is not the registered metric) |

**Training run.** 1500 updates in 19,144 s (12.8 s per update, batch 16 in 4 parts, no out-of-memory error); the
loss fell from about 1.0 to about 0.25–0.35. Selection curve (band-max on the 846A held-out columns): 87.18 at
update 250, 88.12 at 500, **89.13 at 750**, 88.93 at 1000, 88.89 at 1250, 88.67 at 1500. The whole Kaggle session
(staging, training, selection, tests, pictures of the fine-tune) took 7.5 h.

**Checks.** On PHerc0841 our scores of base and v8b (band-max 54.52 and 58.30) agree within 0.1 point with
Lift9's published values (54.53 and 58.21); on PHerc1447 within 0.2 point.

### Secondary analysis: WiSE-FT weight average (registered after the main result, before it was computed)

`ft846a_wise05` averages every weight of v8b and the selected checkpoint (α = 0.5, not tuned; dated addendum in
the pre-registration). Band-max AUC ×100, paired block bootstrap:

| set | v8b | ft846a (u750) | wise05 | wise05 − v8b | wise05 − u750 |
|---|---:|---:|---:|---|---|
| PHerc0846B | 57.57 | 65.48 | 63.66 | **+6.08 [+4.36, +7.77]** | −1.82 [−3.19, −0.54] |
| PHerc0841 | 58.30 | 57.17 | 57.81 | −0.50 [−2.30, +1.41] | +0.63 [−0.74, +1.93] |
| PHerc1447 | 53.72 | 54.96 | 54.74 | +1.02 [−0.01, +2.09] | −0.22 [−0.96, +0.54] |

Judged by the same criteria, the average keeps most of the PHerc0846B gain (main criterion met) and stays within
the 1-point limit on both other scrolls (PHerc0841 −0.50, PHerc1447 +1.02); the gain on PHerc1447 has an interval
that just reaches zero, so there is no second claim. For use on scrolls other than PHerc. 846, `ft846a_wise05.pt`
is the safer of the two. The same session rescored u750 and gave the main run's numbers to four decimals.

### Exploratory: every saved checkpoint on the tests

Not used to choose anything (dated addendum). Band-max AUC ×100:

| checkpoint | 846A held-out columns (selection) | PHerc0846B | PHerc0841 | PHerc1447 |
|---|---:|---:|---:|---:|
| v8b (start) | 75.00 | 57.57 | 58.30 | 53.72 |
| u250 | 87.18 | 64.24 | 57.10 | 54.62 |
| u500 | 88.12 | 65.92 | 57.26 | 54.60 |
| **u750 (selected)** | **89.13** | 65.48 | 57.17 | 54.96 |
| u1000 | 88.93 | 64.66 | 56.97 | 55.16 |
| u1250 | 88.89 | 64.84 | 57.13 | 55.21 |
| u1500 | 88.67 | 64.67 | 56.77 | 55.18 |

The PHerc0846B gain is there from update 250 and stays between 64.2 and 65.9. On PHerc0841 every checkpoint lies
1.0 to 1.5 points under v8b, so the drop comes with the fine-tuning itself, not with the choice of checkpoint;
another pre-registered choice would not have met the 1-point limit either. PHerc1447 moves little (54.6 to 55.2).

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

What they show:

- **PHerc0846A** ([figure](figures/PHerc0846A_prizesheet.jpg)). Base and v8b show no text. The fine-tune shows the
  three text lines and many letter strokes, on both sides of the dashed lines. The left part is where its training
  labels are; the right part (columns ≥ 4250) was held out, but it is the same sheet.
- **PHerc0846B** ([figure](figures/PHerc0846B.jpg), [zoom on the labelled lines](figures/PHerc0846B_zoom_ref_v8b_ft846a.jpg)).
  The fine-tune's map has more contrast, with bright patches along the text lines of vincentl065's labels. No
  letter is readable in any model's panel.
- **PHerc0841** ([w00](figures/PHerc0841_w00.jpg), [auto-grown 1](figures/PHerc0841_auto_grown_1.jpg),
  [auto-grown 2](figures/PHerc0841_auto_grown_2.jpg)) and **PHerc1447** ([w058](figures/PHerc1447_w058.jpg),
  [w060](figures/PHerc1447_w060.jpg)). No model shows a readable letter. The fine-tune's maps are smoother than
  v8b's.

Check of the pictures: on PHerc0841, the AUC computed from the picture pixels against the reference picture is
close to the benchmark AUC at zero shift, and shifting the reference by up to 12 render pixels does not raise it
consistently, so the references are aligned with the model panels.

## 7. Limits

- **The labels are automatic.** They come from a 2D model ensemble, not from a person, and carry its errors.
  No-ink labels exist only between text lines.
- **Lineage of the labels (added 2026-12-16).** The 2D map lifted into our 846A labels
  (`PRIZESHEET_11_16/ensemble_z_score.npy`) is the ensemble of three models of Jeff Chen and David Chen: a reader-v3
  fine-tune, a v8-in fine-tune and HercUeNet. In their repository at the commit tied to that prize sheet
  ([HercUeNet `d671acd`, `utils/mix6.py`](https://github.com/jeff-j-chen/HercUeNet/blob/d671acd057aebccd4c1783fe0fff94fba914a422/utils/mix6.py),
  2026-11-17: `PRIZE_SHEET = "PRIZESHEET_11_16"`, runs tagged `_ps6`), the three models train on its default corpus, `mix28`.
  Its donor segments, each with a label and a train mask in that repository, include:
  - PHerc0841 `20260220213127` (w00) and `20260221022814`: two of the three segments of our PHerc0841 test set
    (30,905 and 10,558 of its 60,213 points);
  - PHerc1447 `20260930144760`, their id for winding w060: one of the two windings of our PHerc1447 test set
    (201,925 of its 443,292 points).

  They train only inside their hand-painted masks of these segments; we have not measured how many of our test
  points fall inside those masks. So **our PHerc0841 and PHerc1447 results are not independent of the models that
  made the labels**, and they are not results on scrolls unseen by the whole chain. The fine-tune's only gain on
  PHerc0841 is on `20260221022814` (band-max 55.71 → 60.31) and most of its gain on PHerc1447 is on w060
  (54.43 → 56.81): both are segments the label models trained on.

  PHerc0846B: no PHerc0846B segment is in that corpus. The Chens' later corpora (`mix28x`, from 2026-11-18, made
  for their later prize sheet `PRIZESHEET_11_19`) add PHerc0846B sheets, but those later models did not make the
  map used here. The base models of the ensemble do not list PHerc0846B, PHerc0841 or PHerc1447 either: reader-v3
  (scrolls in the training config stored in its checkpoint: 0139, 1667, Paris 4, 0814, 0009B, 0343P, 0500P2, 0172)
  and v8-in (model card: Scroll 1, Scroll 5, PHerc. 1667, 0139, 0814, 0500P2 and a fragment). As far as these
  published lists show, the PHerc0846B test is independent of the label models.
- **One sheet of one scroll** for training. The main gain is measured on another piece of the same scroll
  (PHerc0846B, same scan protocol: 9.362 µm, 113 keV), labelled independently. On two other scrolls there is no
  clear gain, and a 1.1-point drop on PHerc0841. The fine-tune is a PHerc. 846 model, not a better general model.
- **One run, one seed.** Seed-to-seed variation was not measured. Lift9 reports that four runs of one recipe land
  within about 1 point of band-max AUC on PHerc0841.
- **AUC values on the other scrolls are close to 0.5** for every model: none of them reads text there.
- **Selection on the same sheet** as the training labels (held-out columns), as pre-registered; the selection
  numbers are optimistic for that reason and are not a claim.
- **Bootstrap.** 64³-voxel blocks; if spatial correlation reaches further, the intervals are too narrow.

## 8. Reproduce

Everything runs from this repository at a pinned commit; the Kaggle scripts fetch their tools from it.

1. Labels: `tools/lift_surface_labels.py` then `tools/to_stos.py` (commands in the
   [labels README](../labels/PHerc0846A_prizesheet/README.md)).
2. Replay: `python tools/make_replay.py stos_ink_labels.parquet manifest.json replay/` (upstream files pinned by
   sha256 in the script).
3. Test points: `tools/make_eval_points.py` (`846a-scribbles`, `846a-dense`, `846b`, `1447`, `0841`); render
   points: `tools/make_render_points.py`.
4. Kaggle (one T4): `kaggle/eval_baseline.py` (base and v8b), `kaggle/train_846a.py` (staging, training,
   selection, tests, pictures of the fine-tune), `kaggle/eval_checkpoints.py` (secondary analyses). Their inputs are
   the Kaggle datasets `jonathan8520/encre3d-eval-points`, `encre3d-train-replay`, `encre3d-render-points` and
   `encre3d-ft846a-checkpoints`.
5. Comparisons: `python tools/compare_models.py SET__v8b.npz SET__ft846a.npz`; pictures:
   `python tools/render_maps.py rpts_SET.npz OUT base=... v8b=... ft846a=... --ref 0=REF.png:1 --metric band_max
   --stretch 50 99.7 --smooth 1`.
6. Raw results (scores, trainer logs, bootstrap outputs): [`results/`](../results/README.md).
7. Training regions with coordinates: `python tools/list_training_regions.py MANIFEST.json --out
   docs/training_regions.json`.

Weights: `ft846a_u750.pt` (sha256 `5d3b3d9b…c55c688`), EMA teacher only, loadable by the unmodified
`stos.infer`. With a full villa install (its remote reader and OME-Zarr writer):

```bash
python -m vesuvius.ink_detection.stos.infer --checkpoint ft846a_u750.pt --resolution 0 \
  --volume https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0846B/volumes/20250804142305-9.362um-1.2m-113keV-masked.zarr \
  --bbox Z0 Y0 X0 Z1 Y1 X1 --out pred.ome.zarr
```

With only the minimal package of `tools/stos_minipkg.py`, copy the box first (`tools/stage_zarr.py URL 0 DIR
--bbox ...`) and write `.npz`; the tested commands are in the [README](../README.md#use-the-weights).

## 9. Credits and licences

- Ink reading and surface of the PHerc. 846A prize sheet: Jeff Chen and David Chen (Shoddy Ink Detection),
  [HercUeNet](https://github.com/jeff-j-chen/HercUeNet) (MIT); their data folder states no separate licence.
- `stos` model, trainer and human 3D scribbles: Vesuvius Challenge / ScrollPrize villa.
- Lift9 v8b: andreBurnt, [stos-9um-3d-ink](https://github.com/andreBurnt/stos-9um-3d-ink) (MIT).
- PHerc0846B hand strokes: vincentl065, `herculaneum-ink-labels` (CC BY-NC 4.0).
- PHerc0841 benchmark: villa PR #2877 (`surface_benchmark.py`) and the organisers' ink labels.
- PHerc1447 windings and labels: YoussefMoNader, `ink-8um-pherc1447-surfaces` (CC BY-NC 4.0).
- Scans: Vesuvius Challenge open data (CC BY-NC 4.0).
- Code here: MIT. Labels and model weights here: CC BY-NC 4.0.
