# Idea 1b: teaching a 3D ink model from a 2D surface reader on PHerc. 846 (negative result)

AI disclosure: run and written by Claude (Anthropic, Claude Opus 5.5) via Claude Code, directed by Jonathan8520.
Model output; treat it as a proposal to verify. Date: 2026-12-16.

## In one paragraph

We fine-tuned a public 3D ink model (Lift9 v8b) on 3D labels taken from the public 2D surface reader reader-v3, which
we ran on two surfaces of PHerc. 846. The rule, the gate and the test were committed before training.

The student failed the pre-registered gate on the two control scrolls: −1.8 [−5.8, +2.0] AUC points on PHerc0841
and −1.3 [−3.2, +0.5] on PHerc1447 against v8b. Both intervals include zero, so the data show no transfer gain,
not a proven loss. There is no sign that the student moved toward its teacher: it closes −0.07 and −0.05 of the gap. On the
same points (PHerc1447: 66 fewer), reader-v3 scores 85.4 and 81.5, against 58.3 and 53.7 for v8b.

Because the gate failed, we ran no model on our reserved test (PHerc0306B w074). It stays our held-out test.

## What was done

- **Student:** Lift9 v8b EMA (`andreBurnt/stos-9um-3d-ink`) fine-tuned with the unmodified `stos.train` (villa
  `c7de81c8`) for 1500 updates.
  - The training settings are those of our earlier `ft846a` run. Its published checkpoint is update 750, chosen on
    held-out 846A columns; here the student is fixed at update 1500 (EMA), with no choice of step.
- **Teacher:** the public reader-v3 checkpoint (`domenicor046/reader-v3`, sha256 `ea405417…efe984d8a`), forward
  direction, run by us with villa's inference on our own 28-layer surface renders (`tools/render_surface_volume.py`).
  - It is not the Chens' fine-tunes of reader-v3, which trained on 2 of the 3 PHerc0841 segments and on PHerc1447
    w060. Those are not used in 1b.
- **Labels:** 3D ink / no-ink scribbles placed on the mesh (d = 0), from thresholds on the teacher's map
  (`tools/build_r3_labels.py`, settings in `handoff/idee1_liste.md`, rule 3).

  | Surface | ink strokes | ink points | no-ink strokes | no-ink points |
  |---|---|---|---|---|
  | PHerc0846A (`PRIZESHEET_11_16`) | 442 | 10,013 | 396 | 10,566 |
  | PHerc0846B (`z11lasagna`) | 209 | 4,682 | 335 | 9,411 |

  Files: `labels/PHerc0846_r3/`.
- **Mix:** 25 % PHerc0846A, 25 % PHerc0846B, and 50 % replay of the upstream `stos` human scribbles and their
  "grown" regions (PHerc1667, PHerc0139, PHercParis4, PHerc0009B, PHerc0500P2).
- **Compute:** one free Kaggle T4 session, 407.8 min in all, of which 22,825 s of training
  (`results/train_1b/kernel.log`).
- **Integrity:** the kernel checked the point sets and replay files by sha256 before any GPU work.

## Rule fixed before training

The rule is in `handoff/idee1_liste.md`. It changed in ten commits, all before training (the kernel was pushed at
14:56 UTC, after `d348dc4`). The three key versions are:

1. **`8ef97ac`, first version.** The original gate was at least +2 points over v8b on held-out 846 scribbles.
2. **`cefc757`, amendment.** A no-GPU trial of the committed label rule showed that it did not hold on the data:
   CT depth was unstable from tile to tile, only 39 ink strokes were left for training, and the held-out
   part was empty. The amendment put labels on the mesh,
   dropped the held-out part and moved the gate to PHerc0841 and PHerc1447.
3. **`d348dc4`, final version.** This is the commit the Kaggle kernel ran. In between, `dd05532` added the
   success criterion, what is published on a stop and the gap-share condition used below.

The final rule:

- **Gate (stop c):** score v8b and the student on two control scrolls:
  - PHerc0841: the villa PR #2877 benchmark, 60,213 points;
  - PHerc1447: YoussefMoNader's windings w058 and w060, 443,292 points, z 11,103 to 14,488, below the reserved top
    third, which starts at z 16,198.

  v8b must reproduce our earlier numbers (58.30 and 53.72) within 0.20. Continue only if the mean gain is at least
  +0.50 point and neither gain is below −1.00.
- **Test, only if the gate passes:** PHerc0306B w074 (vincentl065's `w074_retraced` labels), scored once, with
  reader-v3 on the same points.
- **Declared beforehand:** both control scrolls had already been looked at in our earlier work, so they are
  secondary results, not an independent test.

## Results

The 3D models (v8b and the student) are scored by band-max AUC ×100: the maximum over normal offsets −4…+4 voxels,
macro-averaged over segments. reader-v3 is scored by its 2D map read at each point's render pixel
(`tools/score_map_points.py`). On PHerc1447 it is scored on 443,226 points: 66 no-ink points of w058 are left out
because their normal stencil touches a hole in the mesh. Intervals come from a paired 64³ block bootstrap, 2000
draws, seed 0 (`tools/compare_models.py`).

| Scroll | v8b | student | student − v8b | reader-v3 (teacher) | reader-v3 − v8b |
|---|---|---|---|---|---|
| PHerc0841 | 58.30 | 56.53 | −1.8 [−5.8, +2.0] | 85.44 | +27.1 [+22.5, +31.6] |
| PHerc1447 | 53.72 | 52.40 | −1.3 [−3.2, +0.5] | 81.46 | +27.7 [+25.7, +29.7] |

- **v8b reproduced:** v8b gives exactly 58.30 and 53.72 again.
- **Gate failed:** the mean gain is −1.55, and both gains are below −1.00 (point estimates, as the rule states).
  We ran no model on PHerc0306B, and this student will never be scored on it.
- **Gap closed by the student:** the reader-v3 − v8b intervals are entirely above 0, so the rule allows the gap
  share to be given (`tools/gap_share.py`). The student closes −0.07 [−0.23, +0.07] of the v8b to reader-v3 gap on
  PHerc0841 and −0.05 [−0.12, +0.02] on PHerc1447.

## Checks on the reader-v3 numbers (after the result, outside the rule)

Each number below was computed twice, both times by AI: once by a Claude sub-agent with its own code, once by the
main Claude session with separate code. No human has rechecked them. No bug was found.

- **Scoring:**
  - every point's score equals the map at its pixel, and the AUCs reproduce to 10⁻³;
  - the map flipped along rows or columns drops to 50–57 (47–63 per segment; `flip.txt`).
- **Published numbers:** the reader-v3 author reports 84.8 (PHerc0841) and 80.7 (PHerc1447), as per-window AUCs on
  windows of the same labelled segments, with their own renders (`DomRusso2/reader-v3`, `results/suite_reader-v3.json`).
- **Part of the lead is finding text regions:**
  - A score built only from labels 32 to 96 px away, with no image at all, already reaches 85.5 (PHerc0841) and
    89.9 (PHerc1447). The full-set AUC alone is therefore weak evidence of reading strokes.
  - The reader-v3 map shifted by 32 px (about 0.3 mm) along rows or columns still scores 75–78.
  - Shifted by 128 px (np.roll, 8 directions), it averages 48.7 and 52.1 (on PHerc1447, 61.5 and 62.1 along the
    text lines). The reviewer's label-shift method gives similar means (50.3 and 54.2).
- **But a lead remains next to the strokes.** The next table keeps all ink points and only the no-ink points next
  to ink: the direct and diagonal grid neighbours on PHerc0841 (grid step 5 px, within 8 px), the direct neighbours
  on PHerc1447 (grid step 4 px, within 4 px). The label-only score above falls to 56.4 and 57.3 there. Compared
  with all points, reader-v3's lead over v8b shrinks by about 39 % on PHerc0841 and 57 % on PHerc1447 (52 % with
  the same 8 px radius, `localneg_1447_r8_out.txt`).

| Scroll | v8b | student | reader-v3 | student − v8b | reader-v3 − v8b |
|---|---|---|---|---|---|
| PHerc0841 | 55.0 | 57.2 | 71.6 | +2.1 [−1.2, +5.4] | +16.6 [+12.0, +21.3] |
| PHerc1447 | 52.6 | 52.2 | 64.6 | −0.4 [−2.0, +1.2] | +12.1 [+10.0, +14.1] |

- **At label edges:** in a symmetric 8 px band around label edges, reader-v3 scores only 57.7 and 56.0 (v8b 51.4
  and 50.5). At this scale neither the map nor the labels separate ink from background; the 1447 labels are brush
  strokes about 0.6 mm wide.
- **A likely label offset:** on PHerc0841 segment `20260221022814`, reader-v3 scores better when its map is read 20 rows
  away (80.1 against 76.9, `offset_0841_g2.txt`; the reviewer found 80.2). This would lower every model's score there, not inflate reader-v3.

All files are in `handoff/checks/2026-12-16/r3_secondary/`:

| File | Content |
|---|---|
| `localneg_out.txt`, `localneg_1447_r8_out.txt` | the local-negative AUCs |
| `local_boot_out.txt` and `local_boot/` | the intervals in the table above |
| `local_extra_out.txt` | the label-only score and the edge band |
| `shift32.txt`, `shift128.txt` | the shifted maps |
| `flip.txt` | the flipped maps |
| `audit/`, `audit_workflow_result.json` | the reviewer's scripts and report |

## What could make this wrong or misleading

1. **The labels favour 2D surface readers.**
   - The PHerc0841 labels are the organisers', drawn on a render of the 2.4 µm scan. Their documented labelling
     method has a model in the loop: "an existing model is run …, a human inspects the predictions, labels the
     regions where letter strokes are clearly visible" (villa `scrollprize.org/docs/07_tutorial5.md`, line 101).
     No document specific to PHerc0841 says which model was used.
   - The PHerc1447 labels are "refined ink labels". They were probably guided by the 2D model v8-in; this is our
     inference, not stated in the dataset card.
   - reader-v3 was trained on neither scroll (checkpoint, manifests and cards agree). Its author did evaluate
     releases on both.
   - Part of the reader-v3 lead may therefore come from label style.
2. **Unequal depth range in scoring.** reader-v3 integrates 28 to 31 layers, about ±14 voxels around the mesh. The
   3D models read 256-voxel crops, but their score is taken within ±4 voxels of the mesh. Where the mesh sits off
   the ink, this favours reader-v3.
3. **The PHerc0841 half of the gate was hard for any v8b fine-tune.**
   - v8b was chosen on PHerc0841: it "was the best of seven official-protocol looks" on that benchmark when it was
     named (Lift9 README, Selection).
   - Our earlier fine-tune with the same settings was 1.0 to 1.5 points under v8b on PHerc0841 at every checkpoint
     (`docs/report.md`).
   - PHerc1447 is the less biased half: −1.3 [−3.2, +0.5].
4. **The teacher was not validated on the training surfaces.**
   - Its 846A map matches the Chens' reference map only at r = 0.706, and it shows almost nothing on the right
     part of 846A, where the reference shows 3 lines.
   - The CT gave no stable ink depth under its map, so the labels sit on the mesh at d = 0 (CT profiles in
     `labels/PHerc0846_r3/*_tiles.json`).
   - Noisy or misplaced labels are a possible cause of the failure.
5. **One recipe, one run.** This run of this recipe (846 only, 1500 updates, this mix, labels at d = 0) failed
   the gate. It does not show that distilling a surface reader into a 3D model cannot work.

## What was seen by what (lineage)

According to published sources, no link in the 1b training chain (weights, teacher, labels, replay) saw PHerc0306B.
The table with sources is in `handoff/idee1_liste.md`, section a. Two exceptions are declared:

- **The Chens' reference map of PHerc0846A.** Their training corpus contains the w074 surface. The map was used
  only for a yes/no check that the teacher's map shows the 846A letters.
- **The mesh geometry of PHerc0846A (chosen by the Chens) and PHerc0846B (vincentl065).** These sheet choices may
  have been guided by models that saw w074.

On PHerc0306B we opened no model map or prediction. We used only CT, meshes, CT renders and label images, to build
the test points and check the layer direction, plus one published reader-v3 contrast figure for w074 (vincentl065,
0.329 against 0.000). The surface is not untouched in the community: for example, the Chens' training corpus
contains it.

## Files and reproduction

- **Kernel:** `kaggle/train_1b.py` at `d348dc4` (private Kaggle kernel `jonathan8520/encre3d-train-1b`, version 1).
- **Outputs:** `results/train_1b/`:
  - summary, config, training logs and kernel log;
  - per-set results, bootstrap and gap-share JSON;
  - sha256 of the checkpoint and of the per-point outputs.
- **Not published:** the student weights and the per-point files, only their hashes. The checks above read them
  from a local copy.
- **reader-v3 on the control scrolls:** `handoff/run/run_secondary_r3.sh`.
- **Rule, journal and checklist:** `handoff/idee1_liste.md`.

Lift9 tried a related idea before. Its "v12" run ported `ink_9um` 2.5D maps into 3D and also failed on unseen
scrolls (Lift9 README, `andreBurnt/stos-9um-3d-ink`).
