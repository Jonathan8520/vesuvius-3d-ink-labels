# Pre-registration: fine-tuning Lift9 v8b on the PHerc0846A prize-sheet labels

Written on 2026-12-15, before any training run. The commit that adds this file is the timestamp. Changes made
after a run starts are listed at the end, with the reason.

## Question

Can the 9 µm 3D ink model Lift9 v8b ([andreBurnt/stos-9um-3d-ink](https://github.com/andreBurnt/stos-9um-3d-ink))
be improved with the PHerc0846A prize-sheet labels of this repository? The test is whether the model gets better
on another scroll piece labelled by someone else (PHerc0846B), without getting worse on two scrolls it has never
seen (PHerc0841 and PHerc1447).

## Model and trainer

- Start: the v8b EMA weights, `stos_9um_v8b_ema.pt`, sha256
  `962646990a5e993e5aa9d5e4d36f7034e1dd20b272853f6accb42a931daf1093`.
- Trainer: upstream `vesuvius.ink_detection.stos.train` from ScrollPrize/villa at commit
  `c7de81c8636873ab51e2d16b2b1bedc640914077`, unmodified. `tools/stos_minipkg.py` builds the package. The only
  stub is `vc_reader`, which is not used because all volumes are staged as local raw Zarr.
- Hardware: one Kaggle Tesla T4 with float32 (the T4 has no bfloat16 tensor cores).

## Training data

| Source | Share of crops | Content |
|---|---:|---|
| `labels/PHerc0846A_prizesheet/PHerc0846A_prizesheet_train.parquet` (sha256 `9b7df77d…01e8cd`) | 50 % | 936 scribbles (229 ink, 707 no_ink), mesh columns < 4100 of the prize sheet, 9.362 µm scan, level 0 |
| Replay: upstream stos human 3D scribbles (`scrollprize/datasets`, `stos/stos_ink_labels.parquet`, sha256 `cca25004…3151b8`) | 50 % | compact regions of PHerc1667, PHerc0139, PHercParis4, PHerc0009B and PHerc0500P2, moved to level 2 (~9.6 µm) by `tools/make_replay.py` (seed 0); the split between scrolls follows the upstream manifest weights |

The replay is there so the model keeps what it learned on other scrolls. Lift9's v7 to v11 runs use the same kind
of replay. None of these scrolls is a Grand Prize 2027 volume, so no data from the reserved top third of any such
volume is used. PHerc0846A is not in the First Letters 2027 list; its First Letters prize was awarded in
November 2026.

## Recipe

| Setting | Value |
|---|---|
| Updates | 1500 |
| Batch | 16 crops of 128³ (4 parts of 4) |
| Learning rate | linear warm-up to 5e-5 over 100 updates, then cosine to 5e-6 at update 1500 |
| EMA momentum, weight decay | 0.994, 0.04 (upstream defaults) |
| Tube radius, papyrus threshold | 1 voxel, 0.25 (upstream defaults) |
| Seed | 0 |
| Checkpoints | EMA teacher every 250 updates (250, 500, …, 1500) |

A short probe run measures the T4 speed first. If 1500 updates do not fit in one Kaggle session (12 h, with
evaluation), the number of updates will be lowered before the main run, with the same schedule shape. That
change, if any, will be listed below. The selection rule does not change.

## Checkpoint selection (846A held-out columns only)

The selected checkpoint is the one with the highest macro band-max AUC on `846A_dense`. Ties go to the earlier
update. `846A_dense` holds every 4th surface pixel of the prize sheet at mesh columns ≥ 4250, built by
`tools/make_eval_points.py 846a-dense`. These columns are never in the training labels, which stop at column 4100.
The set has 81,608 points, 6,399 of them ink. The 846A held-out scribbles (`846A_scribbles`, 8,093 points) are
also reported, but they select nothing. No other scroll is looked at before the selection.

## Tests (run once, on the selected checkpoint)

| Set | Labels | Points |
|---|---|---:|
| `846B` | vincentl065's hand strokes on PHerc0846B (Hugging Face `vincentl065/herculaneum-ink-labels`), every 4th pixel | 237,425 (43,960 ink) |
| `0841` | the organisers' human ink labels of PHerc0841, 9.366 µm scan: the held-out surface benchmark of villa PR #2877 (`surface_benchmark.py`, sha256 `0c4c0d8a…bffdc`), strict points of its 3 segments in its 6 default 5 mm tiles; this is Lift9's main benchmark | 60,213 (16,041 ink) |
| `1447` | YoussefMoNader's PHerc1447 windings w058 and w060, the vertices inside the certainty mask; this is Lift9's PHerc1447 set | 443,292 (111,061 ink) |

PHerc0846A and PHerc0846B are two pieces of the same scroll, PHerc. 846. PHerc0841 and PHerc1447 are other
scrolls, never used for training here or in Lift9.

`tools/make_eval_points.py 0841` rebuilds the PHerc0841 points from the public meshes and labels with the same rules
as `surface_benchmark.py` (labels, strict mask, canvas map to the 9.366 µm mesh, normals, tiles); it gives the same
60,213 points. PHerc1447 is a Grand Prize 2027 volume. It is used for evaluation only, and its points lie at
z 11,103 to 14,488, below its reserved top third, which starts at z 16,198. PHerc0841 is not a Grand Prize 2027
volume.

The metrics are those of Lift9's evaluator. The point AUC is read at the label point. The band-max AUC is the
maximum over normal offsets of −4 to +4 voxels. Both are macro averages over the groups of a set (segments or
sheets). The references are the base stos checkpoint and v8b, scored by the same code (`kaggle/eval_baseline.py`).
Differences come with a paired 64³-block bootstrap (2000 resamples, 95 % interval; `tools/compare_models.py`).

Before/after pictures: base, v8b and the selected checkpoint drawn on whole surfaces of PHerc0846A (prize sheet),
PHerc0846B (z11lasagna page), PHerc0841 (the 3 benchmark segments) and PHerc1447 (w058, w060)
(`tools/make_render_points.py`, `tools/render_maps.py`).

## What counts as a result

- The model gets better on PHerc0846B: the band-max AUC rises over v8b, with a bootstrap interval above zero.
  This is the main claim.
- It does not get worse on the unseen scrolls PHerc0841 and PHerc1447: on each, the band-max AUC does not drop more
  than 1 point under v8b. A gain there, with a bootstrap interval above zero, would be a second claim.
- A gain on the 846A held-out columns alone is reported, but it is not a claim, because those columns lie on the
  same sheet as the training labels.

All numbers are published, whatever they are.

## Changes after the start

- **2026-12-15, before the main run (only a 40-update timing probe had started, and no test set had been scored
  with a fine-tuned model):** PHerc0841 is added as a third test scroll, with before/after pictures, because
  PHerc0846A and PHerc0846B are two pieces of one scroll. The question and the result criteria now name it. The
  recipe and the selection rule do not change.

## Note on lineage (2026-12-16, after all results; changes no number or criterion)

"Never used for training here or in Lift9" above stays true, but the models that made the 846A labels (the Chens'
reader-v3 and v8-in fine-tunes and HercUeNet, corpus `mix28` of HercUeNet commit `d671acd`) were trained on two of
the three PHerc0841 test segments (`20260220213127`, `20260221022814`) and on PHerc1447 w060. Those two tests are
therefore not independent of the labels. No PHerc0846B segment is in that corpus. Details: report, section 7.

## Addendum: secondary analyses, registered after the main result

- **2026-12-16, after the main test results were known, before any of the following was computed:** two
  analyses are added. They do not change the selected checkpoint, the main result or the claims above.
  1. **Secondary, pre-specified here:** a WiSE-FT weight average of v8b and the selected checkpoint (u750), with
     α = 0.5 (each teacher tensor = 0.5 · v8b + 0.5 · u750; the default of WiSE-FT and the value Lift9 used for its
     soups). It is scored once on the three tests and judged by the same criteria as the main model. α is not
     tuned.
  2. **Exploratory:** every saved checkpoint (u250 to u1500) is scored on the three tests, to show how the test
     scores move during training. No checkpoint is chosen from these numbers.
