# Idea 1b: teaching a 3D ink model from a 2D surface reader on PHerc. 846 (negative result)

AI disclosure: run and written by Claude (Anthropic, Claude Opus 5.5) via Claude Code, directed by Jonathan8520.
Model output; treat it as a proposal to verify. Date: 2026-12-16.

## In one paragraph

We fine-tuned a public 3D ink model (Lift9 v8b) on 3D labels taken from the 2D surface reader reader-v3, run by us
on two surfaces of PHerc. 846. The rule, the gate and the test were committed before training. The 3D student did
**not** improve on the two control scrolls: −1.8 [−5.8, +2.0] AUC points on PHerc0841 and −1.3 [−3.2, +0.5] on
PHerc1447 against v8b. The gate failed, so the reserved test (PHerc0306B w074) was never used: no model was run on
it. On the same points the teacher, reader-v3, scores 85.4 and 81.5, against 58.3 and 53.7 for v8b. The student
did not move toward its teacher.

## What was done

- **Student:** Lift9 v8b EMA (`andreBurnt/stos-9um-3d-ink`) fine-tuned with the unmodified `stos.train` (villa
  `c7de81c8`), 1500 updates, the same recipe as our earlier `ft846a` run. The student is the EMA checkpoint at update
  1500, fixed before training (no step selection).
- **Teacher:** reader-v3 (`domenicor046/reader-v3`, sha256 `ea405417…efe984d8a`), forward direction, run by us with
  villa's inference on our own 28-layer surface renders (`tools/render_surface_volume.py`).
- **Labels:** 3D ink / no-ink scribbles placed on the mesh (d = 0), from thresholds on the teacher's map
  (`tools/build_r3_labels.py`, settings in `handoff/idee1_liste.md`, rule 3).
  - PHerc0846A (`PRIZESHEET_11_16`): 442 ink strokes (10,013 points) and 396 no-ink strokes (10,566 points).
  - PHerc0846B (`z11lasagna`): 209 ink strokes (4,682 points) and 335 no-ink strokes (9,411 points).
  - Files: `labels/PHerc0846_r3/`.
- **Mix:** 25 % PHerc0846A, 25 % PHerc0846B, 50 % replay of the upstream `stos` human scribbles (PHerc1667,
  PHerc0139, PHercParis4, PHerc0009B, PHerc0500P2).
- **Compute:** one free Kaggle T4 session, 407.8 min in all (training 22,825 s). Point sets and replay files were
  checked by sha256 inside the kernel before any GPU work.

## Rule fixed before training

The rule is in `handoff/idee1_liste.md`, first committed in `8ef97ac`, amended before any training in `cefc757`
(labels on the mesh, no held-out part, gate on PHerc0841 and PHerc1447), and finalised in `d348dc4`, the commit the
Kaggle kernel ran.

- **Gate (stop c):** score v8b and the student on PHerc0841 (villa PR #2877 benchmark, 60,213 points) and PHerc1447
  (YoussefMoNader's windings w058 and w060, 443,292 points).
  - v8b must reproduce our earlier numbers (58.30 and 53.72) within 0.20.
  - Continue only if the mean gain is at least +0.50 point and neither gain is below −1.00.
- **Test, only if the gate passes:** PHerc0306B w074 (vincentl065's `w074_retraced` labels), scored once, with
  reader-v3 on the same points.
- **Declared beforehand:** these two control scrolls had already been looked at in our earlier work, so they are
  secondary results, not an independent test.

## Results

Band-max AUC ×100 (max over normal offsets −4…+4 voxels), macro over segments. Intervals: paired 64³ block
bootstrap, 2000 draws, seed 0 (`tools/compare_models.py`).

| Scroll | v8b | student | student − v8b | reader-v3 (teacher) |
|---|---|---|---|---|
| PHerc0841 | 58.30 | 56.53 | −1.8 [−5.8, +2.0] | 85.44 |
| PHerc1447 | 53.72 | 52.40 | −1.3 [−3.2, +0.5] | 81.46 |

- **v8b reproduced:** v8b gives exactly 58.30 and 53.72 again, so the evaluation code and environment are
  consistent.
- **Gate failed:** mean gain −1.55, and both gains are below −1.00. PHerc0306B was not used, and this student
  will never be scored on it.
- **How reader-v3 is scored:** its 2D map is read at each point's render pixel (`tools/score_map_points.py`), while
  the 3D models are scored at ±4 voxels.
  - On PHerc1447, 66 points of w058 have no render pixel and are left out of the three-way comparison.
- **Gap closed by the student:** the share of the v8b to reader-v3 gap that the student closes
  (`tools/gap_share.py`) is −0.07 [−0.23, +0.07] on PHerc0841 and −0.05 [−0.12, +0.02] on PHerc1447.

## Checks on the reader-v3 numbers (after the result, outside the rule)

The 27-point gap was checked twice: once by an independent reviewer (an AI sub-agent), once with separate code. No
bug was found.

- **Scoring:** every point's score equals the map at its pixel, and the AUCs reproduce to 10⁻³. The map flipped
  along rows or columns drops to 50–57 (47–63 per segment; `flip.txt`).
- **Comparison with published numbers:** the reader-v3 author reports 84.8 (PHerc0841) and 80.7 (PHerc1447) on these
  label sets with their own renders (`DomRusso2/reader-v3`, `results/suite_reader-v3.json`).
- **Not only text regions:** the map shifted by 32 px (about 0.3 mm) still scores 75–78. Shifted by 128 px in 8
  directions, it averages 48.7 (PHerc0841) and 52.1 (PHerc1447). So part of the lead comes from finding text
  regions. But keeping only the no-ink points next to ink (within 8 px on PHerc0841, 4 px on PHerc1447, the nearest
  grid neighbours) gives:

| Scroll | v8b | student | reader-v3 |
|---|---|---|---|
| PHerc0841 | 55.0 | 57.2 | 71.6 |
| PHerc1447 | 52.6 | 52.2 | 64.6 |

  The surface reader keeps a lead of about 12–17 points between strokes.

Files: `handoff/checks/2026-12-16/r3_secondary/` (`localneg_out.txt`, `shift32.txt`, `shift128.txt`, `flip.txt`, the reviewer's
scripts and report).

## What could make this wrong or misleading

1. **The labels favour 2D surface readers.**
   - The PHerc0841 labels are the organisers', drawn on a render of the 2.4 µm scan. The organisers' documented
     labelling method has a model in the loop: "an existing model is run …, a human inspects the predictions, labels the regions
     where letter strokes are clearly visible" (scrollprize.org tutorial 5).
   - The PHerc1447 labels are "refined ink labels". They were probably guided by the 2D model v8-in; this is our
     inference, not stated in the dataset card.
   - reader-v3 was trained on neither scroll (checkpoint, manifests and cards agree). Its author did, however,
     evaluate releases on both.
   - So part of the 27-point gap may come from label style. This does not change the student result, which is
     compared with v8b on the same labels.
2. **Unequal depth context.** reader-v3 reads 28–31 layers (about ±14 voxels around the mesh), while the 3D models
   are scored at ±4 voxels. Where the mesh sits off the ink, this favours reader-v3.
3. **One recipe, one run.** This shows that this recipe (846 only, 1500 updates, this mix, labels at d = 0) does
   not transfer. It does not show that distilling a surface reader into a 3D model cannot work. Both control
   scrolls had been looked at before; the decision rule was fixed before training.

## What was seen by what (lineage)

The table of every link in the training chain (weights, teacher, labels, replay), with sources, is in
`handoff/idee1_liste.md`, section a. Two exceptions are declared:

- the Chens' reference map of PHerc0846A (their training corpus contains the w074 surface) was used only for a
  yes/no check that the teacher's map shows the 846A letters;
- the mesh geometry of PHerc0846A (chosen by the Chens) and PHerc0846B (vincentl065) was used.

No model was run on PHerc0306B for 1b.

## Files and reproduction

- **Kernel:** `kaggle/train_1b.py` at `d348dc4` (private Kaggle kernel `jonathan8520/encre3d-train-1b`, version 1).
- **Outputs:** `results/train_1b/` (summary, config, training log, per-set results, bootstrap and gap-share JSON,
  sha256 of the checkpoint and per-point outputs).
- **reader-v3 on the control scrolls:** `handoff/run/run_secondary_r3.sh`.
- **Rule, journal and checklist:** `handoff/idee1_liste.md`.

Lift9 tried a related idea before ("v12", porting `ink_9um` 2.5D maps into 3D) and also saw it fail on unseen
scrolls (Lift9 README, `andreBurnt/stos-9um-3d-ink`).
