# Idea 2: a 2D ink reader fine-tuned on the images of a mesh-free 3D bridge (negative result)

AI disclosure: run and written by Claude (Anthropic, Claude Opus 5.5) via Claude Code, directed by Jonathan8520. Model
output; treat it as a proposal to verify. Date: 2026-12-22.

## In one paragraph

A "bridge" reads ink inside a single CT cube of 256³ voxels without any mesh: it estimates sheet-following leaves from
the CT alone and lets a 2D surface reader read them. We asked whether the 2D reader gets better inside such a bridge
if it is fine-tuned on the bridge's own leaf images instead of mesh renders. We fine-tuned reader-v3 on bridge leaves
of 6 permitted scrolls (existing labels reprojected, no new label), with a matched witness fine-tuned on mesh renders
of the same regions and labels. The rule, the gate and the single held-out test (PHerc0306B w074) were committed
before training.

On the two development scrolls the adapted reader was ahead of the frozen reader-v3 inside the bridge by
+0.28 [−1.17, +1.69] and +2.95 [+2.02, +3.85] AUC points (only the second interval is above 0; the gate uses point
estimates), which passed the gate to the single test. It did not beat argus-v3 on either scroll. With only the no-ink
points next to the ink, its lead was gone on PHerc1447 (+0.04 [−0.98, +1.02]) and reversed on PHerc0841
(−1.89 [−3.48, −0.27]).

**On the single held-out test, PHerc0306B w074, the adapted reader is worse than the frozen reader-v3 inside the same
bridge: −6.75 [−8.70, −4.85] AUC points, a negative result.** It is also worse than its matched witness
(−1.47 [−2.18, −0.82]) and does not beat argus-v3 (+0.17 [−1.35, +1.60]). All three fine-tunes, argus-v3 included, are
5 to 7 points below the frozen reader on this test. Most of that lead comes from the band maximum: at the label point
itself, adapted − frozen is −0.64 [−3.49, +2.18].

## What was done

- **Bridge:** `ericnyt/vesuvius-3d-recto-stos` at `c322b77` (MIT), code unchanged, called with the settings of its
  published PR #2877 benchmark (256³ cubes, stride 192, global grid, Poisson foliation every 4 voxels, axes `auto`,
  normal NMS radius 1.5, depth offset 0, 16 leaves per batch). Two changes only, through a wrapper. First, horizontal-
  flip TTA is forced on wherever the bridge scores: (R), development and PHerc0306B (the bridge turns it on by itself
  only on CUDA, and the published 0.8117 was computed on a GPU); the pass that records the training images runs
  without it, which does not change the slabs. Second, fp16 replaces bf16 autocast on a T4, which was used only for
  an fp16 check: every bridge score reported here was computed on CPU in fp32. No 3D model is ever loaded. The
  bridge's repository also distils a 3D model on a corpus that includes PHerc0306B; it is never loaded or trained here.
- **Reproduction check (R), before any GPU:** the bridge with argus-v3, in fp32 on CPU, on the PR #2877 PHerc0841
  benchmark (60,213 points), had to land within 0.8117 ± 0.0100. It gave **0.81121** (segments 0.81766 / 0.83681 /
  0.77915, published 0.8179 / 0.8380 / 0.7791). Files: `handoff/checks/2026-12-17/R/`.
- **Umbilicus (sheet orientation), CT only:** ericnyt's estimator, rewritten to stop below a z limit; it reproduces his
  shipped files exactly (0841, 0139, 0009B). For PHerc1447, the umbilicus read CT only below z 14,336 (the scoring cubes
  read up to z 14,720, all below the reserved top third, which starts at z 16,198); ericnyt's 1447 file, whose
  coordinates partly come from the reserved third, was read only to compare centres, not used. For PHerc0306B: CT only,
  no model output. Orientation check (rule 2): at the test points, the direction to our axis agrees with each mesh's
  inward normal for more than 99.97 % of points on every segment (`handoff/checks/2026-12-21/orientation_check.json`).
- **Training data (no new label):**
  - the 70 segments of `domenicor046/reader-v2-labels` (model maps from finer scans, aligned to within 30 px according
    to its card) on their native scans: PHerc0139, 0500P2, 0009B, 0814, 0343P and 0172, none of them in the Grand
    Prize 2027 or First Letters lists, none of them 0306B, 0841 or 1447;
  - lattice cubes holding at least 5,000 supervised canvas pixels with at least 1 % ink, drawn at random (seed 0),
    at most 4 per segment and 25 per scroll, each kept only if (i) our CT matches the team's surface volume at the
    label layer (r ≥ 0.95, a fallback fixed in advance) and (ii) the bridge reads the sheet from the same side as the
    team's layer order on at least 90 % of the labelled leaf pixels: **129 cubes** on the 6 scrolls (fragments lose
    many cubes to check (ii), as expected when the umbilicus of a fragment is not a true scroll axis);
  - the bridge is run on each cube with a recording reader that keeps exactly what the bridge gives its reader
    (checked on 2 cubes: reader-v3 on the recorded slabs reproduces the bridge's leaf logits within 1.2e-6, journal of
    `handoff/idee2_liste.md`); each leaf pixel takes the label of the nearest canvas pixel within 1.5 voxels,
    otherwise it is ignored;
  - **3,550 tiles** of 256 px, 3,105,374 ink pixels and 18,300,071 no-ink pixels.
- **Training (one T4 session, about 1.3 h):** reader-v3 (`domenicor046/reader-v3`, sha256 `ea405417…`), its own loss
  (BCE with label smoothing 0.5 plus Dice, on labelled pixels), fp16, SGD (momentum 0.99, Nesterov, weight decay
  3e-5, gradient clip 1.0), learning rate 2.5e-4 (the rate of two of argus-v3's four fine-tunes), 200 warm-up steps
  then cosine, batch 8, 3,000 steps fixed in advance, last step kept, seed 42, no EMA; quarter turns, flips and mild
  intensity changes, never a flip of the layer order.
  - **Adapted reader:** each batch has 4 bridge tiles and 4 replay tiles (mesh renders of the same 70 segments).
  - **Matched witness:** the same batch plan and the same replay tiles; each bridge tile is replaced by the mesh-render
    tile that carries the same labelled pixels: 14,557,172 labelled pixels (2,249,329 ink) against 21,405,445
    (3,105,374) for the bridge tiles, that is 68 %, because several leaf pixels can fall on one canvas pixel and the
    witness tile cuts some of them. Witness tiles are normalised per tile, bridge leaves per cube (as the bridge does).
    The adapted − witness difference is therefore mostly the image (bridge leaf against mesh render), at equal regions
    and replay, with nearly equal labels.
- **Development scoring:** the bridge with each reader at the registered points of PHerc0841 (PR #2877, 60,213 points;
  the organisers' labels, made with a model in the loop) and PHerc1447 (w058 and w060, 443,292 points; labels by
  YoussefMoNader, probably guided by a 2D model, our inference), band-max AUC over offsets −4…+4 voxels along the mesh
  normal (as PR #2877 and Lift9), macro over segments, ×100; paired 64³ block bootstrap (2000 draws, seed 0), with
  192³ blocks beside. The scoring tool was checked against ericnyt's script (same 60,213 points; identical maps on
  3 + 3 cubes). Both scrolls had been looked at in our earlier work, and reader-v3's author evaluated releases on both:
  they are development sets, not tests.

## Rule fixed before training

The full rule, its amendments (each dated) and the journal are in `handoff/idee2_liste.md`. Key points:

- **Gate (c):** go to PHerc0306B only if (gain 0841 + gain 1447)/2 ≥ +0.50 and each gain ≥ −1.00, gain = adapted −
  frozen reader-v3 inside the bridge, 64³ blocks, point estimates.
- **Single final test, PHerc0306B w074** (vincentl065's `w074_retraced` labels, ink against a background ring, placed
  on Prodigle's mesh in our idea 1b; 51,158 points, 13,851 ink), only if the gate passes: closed list of arms run in
  one pass. Main result: adapted − frozen; positive, negative or inconclusive by its 95 % interval.
- **Declared secondary results:** adapted − witness ("adaptation to bridges" may be claimed only if this interval is
  above 0 too), and **adapted − argus-v3**: argus-v3 is already a public fine-tune of reader-v3 on the same labels, so
  if the adapted reader does not beat it, the text says so wherever a gain is mentioned.

## Results

### Development scrolls (already looked at; gate (c))

Band-max AUC ×100 of the bridge with each reader, all registered points (`results/idee2/dev/gate_c.json`):

| Scroll | frozen reader-v3 | adapted | witness | argus-v3 |
|---|---|---|---|---|
| PHerc0841 (60,213 points) | 79.77 | 80.05 | 81.24 | 81.12 |
| PHerc1447 (443,292 points) | 71.84 | 74.79 | 73.98 | 75.49 |

Differences, paired bootstrap, 95 % intervals with 64³ blocks (192³ blocks in brackets after; no class changes):

| Scroll | adapted − frozen (gate) | adapted − witness | adapted − argus-v3 |
|---|---|---|---|
| PHerc0841 | +0.28 [−1.17, +1.69] ([−1.87, +2.26]) | −1.19 [−1.86, −0.53] ([−2.30, −0.25]) | −1.07 [−2.36, +0.19] ([−2.66, +1.00]) |
| PHerc1447 | +2.95 [+2.02, +3.85] ([+1.62, +4.23]) | +0.82 [+0.39, +1.23] ([+0.31, +1.37]) | −0.69 [−1.52, +0.08] ([−1.69, +0.34]) |

- **Gate (c) passed:** mean of the point estimates +1.62 ≥ +0.50, and no gain below −1.00. On PHerc0841 the interval
  includes 0.
- **The adapted reader does not beat argus-v3 on either development scroll** (both intervals include 0, point
  estimates below 0). argus-v3 is a public fine-tune of reader-v3 on the same labels, without bridge images.
- **Against the matched witness the sign differs between scrolls:** worse on PHerc0841, better on PHerc1447.
- **Next to the ink, the lead is gone or reversed.** Keeping all ink points and only the no-ink points within 8 voxels
  (PHerc0841, 2,936 points) or 4 voxels (PHerc1447, 5,604 points) of an ink point (3D distance between points;
  `handoff/checks/2026-12-21/local_background.py`, `results/idee2/dev/local_background.json`): adapted − frozen is
  −1.89 [−3.48, −0.27] on PHerc0841 and +0.04 [−0.98, +1.02] on PHerc1447; adapted − argus-v3 is −0.20 [−1.59, +1.27]
  and −0.26 [−1.16, +0.58]. The lead on all points therefore comes from no-ink points more than 8 or 4 voxels (about
  75 or 35 µm) from any ink point, not from a sharper separation of ink from the background right next to it.
- **Consistency:** the argus-v3 arm gives 81.12 on PHerc0841, the same as the reproduction check run with ericnyt's
  own script (0.81121); a second, independently written AUC computation reproduces every number of the first table to
  0.01, and a third one (`tools/idee2_final.py`, own bootstrap) the gate differences
  (`results/idee2/dev/second_computation.json`).

### Final test, PHerc0306B w074 (single pass, run once)

- **Run:** CPU fp32, same tool and settings as the development scrolls. This was Jonathan's choice, stricter than the
  rule: the fp16 check on PHerc0841 segment `20260221022814` had passed for all four arms (fp16 − fp32 = −0.01 frozen,
  +0.39 adapted, +0.17 witness, −0.03 argus-v3; tolerance 0.5; `handoff/idee2_data/fp16_check.json`), but fp16 moved the
  adapted arm the most. 51,158 points (13,851 ink), 114 cubes, 8 fragments. No AUC was computed before all four arms
  had finished.
- **Arms:** frozen reader-v3, adapted, witness, argus-v3. The closed list also had reader-v3 2D on Prodigle's mesh
  (ceiling) and three public bridges, planned as comparison points. All four were cut before launch, in the order fixed
  by the rule, but not for budget or time. The public bridges were cut because their lineage had not been established
  from their code and no command for them had been committed; the rule runs a public bridge only after both. The
  ceiling was cut because the download source of Prodigle's mesh is not recorded in the repository (the test points
  were built on this same mesh, sha256 `e6f14ec2…`, in idea 1b), and finding it again means reopening a repository
  that also holds model outputs on PHerc0306B. So no ceiling and no public bridge are given.

Band-max AUC ×100 (`results/idee2/final/final_0306B.json`):

| frozen reader-v3 | adapted | witness | argus-v3 |
|---|---|---|---|
| 86.10 | 79.35 | 80.82 | 79.18 |

| Difference (64³ blocks, 95 %; 192³ after) | value | class |
|---|---|---|
| **adapted − frozen (main result)** | **−6.75 [−8.70, −4.85]** ([−9.52, −4.19]) | **negative** |
| adapted − witness | −1.47 [−2.18, −0.82] ([−2.29, −0.73]) | entirely below 0 |
| adapted − argus-v3 | +0.17 [−1.35, +1.60] ([−1.57, +1.89]) | inconclusive |

- **Reading fixed in advance:** the bridge-adapted reader is worse than the frozen reader-v3 on the held-out scroll.
  Since adapted − witness is entirely below 0, the bridge images hurt compared with fine-tuning on mesh renders only
  (for the registered band-max metric; see the label point below). The adapted reader does not beat argus-v3.
- **Not independent evidence of reading quality.** The w074 labels (vincentl065's `w074_retraced`) follow a prize image
  made with TRACE v3B × A-hn, and A-hn learned from machine labels that average v8-in, reader-v3, reader-v2 and TRACE
  v3B elsewhere on PHerc0306B (`handoff/idee1_liste.md`, section d, point 1). The labels may therefore favour the frozen
  reader-v3; this was not measured. All three fine-tunes lose 5 to 7 points against the frozen reader here, while on
  the development scrolls their point estimates were above it. Whether label style explains part of this gap is a
  hypothesis we did not test.
- **At the label point (offset 0; idea-3 curves of rule 8, no class):** frozen 79.38, adapted 78.74, witness 78.17,
  argus-v3 80.12. Adapted − frozen is −0.64 [−3.49, +2.18], adapted − witness +0.57 [−0.34, +1.57] and adapted −
  argus-v3 −1.38 [−3.10, +0.28] (64³ blocks, key `point` of `results/idee2/final/0306B_adapte_vs_*_b64.json`), so the
  reading "the bridge images hurt" holds for the registered band-max metric only. Widening the band from k = 0 to 4,
  the frozen reader rises from 79.38 to 86.10 (best single offset, 1 voxel toward the recto: 81.0), the witness from
  78.17 to 80.82, the adapted reader barely (78.74 to 79.35), and argus-v3 falls (80.12 to 79.18)
  (`results/idee2/final/thickness_0306B.json`).
- **Checks:** two independently written computations agree (`tools/idee2_final.py`: same point estimates, intervals
  within 0.2); the thickness tool reproduces the four AUCs at k = 4.

### Annex (idea 3): slab thickness

AUC of the maximum over ±k voxels around the mesh, adapted reader, mean of the two development scrolls: 70.25 (k = 0),
72.69, 74.66, 76.33, 77.42, 77.89, 77.96 (k = 6). Declared thickness by the fixed rule (smallest k within 0.5 point of
the best k ≤ 6): **±5 voxels**, about ±47 µm at 9.366 µm and ±43 µm at 8.64 µm. On PHerc0306B the adapted reader's
curve is flat (78.74 at k = 0, 79.35 at k = 4, 78.45 at k = 6) while the frozen reader's rises to 86.18 at k = 5.
Because the bridge suppresses non-maxima within ±1.5 voxels of each leaf, these curves mostly measure the gap between
the mesh and the bridge's leaf, not the thickness of the ink (`results/idee2/dev/thickness_*.json`,
`results/idee2/final/thickness_0306B.json`, with shifted-mesh curves).

## What was seen by what (lineage)

According to published sources (read on 17 December), no link in the chain of the adapted reader (start weights,
labels, bridge images, replay) saw PHerc0306B. The training of the team's 2 µm model that made 66 of the 70 label maps
is not published; the open data has no 2 µm scan of PHerc0306B (only 8.64 µm volumes), so, as far as the open data
shows, it did not read PHerc0306B at 2 µm. The bridge's own 3D distillation, whose corpus includes 0306B, is never
loaded. Table and sources: `handoff/idee2_liste.md`, section a.

Contacts with PHerc0306B (full list in `handoff/idee2_liste.md`, section a, and `handoff/idee1_liste.md`). In idea 1b:
the w074 labels, Prodigle's mesh and CT renders used to build the test points; a team segment of 0306B (CT, render and
mesh) for the layer direction; the Chens' hand label of w074, opened only to measure its overlap; and one published
reader-v3 contrast figure for w074 (vincentl065, 0.329 against 0.000). In this idea: the CT (umbilicus, level 5,
9 slices); the test points with their mesh normals (orientation check); the test-point coordinates (distance to
Grudgeboy's training windows, 16 December); and, once all four arms had finished, the four arms' scores at those
points. Jonathan mentioned a OneSheet result on w074 orally on 17 December; it was never opened, cited or used. No
third-party model map or prediction on PHerc0306B was opened.

Prior work: argus-v3 (a public fine-tune of reader-v3 on reader-v2-labels) and ericnyt's bridge. OneSheet
(`praysimanjuntak/onesheet`), a reader-v3 fine-tune published on 16 December, reports results on w074 with the same
labels as our test; we did not open them.

## Departures from the rule (all declared in the journal)

- The orientation check of rule 2 was run late for PHerc0841 and PHerc1447 (after gate (c), before the test), on the
  test points' normals instead of the mesh nodes; it passed everywhere (more than 99.97 % of points).
- The "background next to ink" analysis uses 3D distance between points instead of the 1b grid neighbours, because the
  1b point files with render pixels were not rebuilt; the change was made together with the computation, after
  gate (c).
- The secondary scoring of the readers on mesh renders (rule 6) was not run.
- Arms 4, 6, 7 and 8 were cut before launch for reasons other than budget or time (see Arms): no public bridge and no
  ceiling on PHerc0306B.
- The cube list was committed after the green light (rule 4 asked before), and the final-pass command
  (`handoff/run/run_final_idee2_0306b.sh`) after the green light instead of before it; both before any result. The
  pass itself ran in 8 fragments through the development kernels (`kaggle/eval_idee2_dev.py`), with the same tool and
  settings, following a plan committed before launch (`1751f0f`); the comparisons were made by `tools/idee2_final.py`
  and `compare_models.py`, both committed before any output was read.
- PHerc0306B was scored on CPU in fp32 instead of the planned T4 (Jonathan's choice, stricter than rule 3).
- The weights of both readers and the batch order (`plan.npz`) are public since 2026-12-22 (rule 10), on Kaggle, CC BY-NC
  4.0: [`jonathan8520/encre3d-idee2-checkpoints`](https://www.kaggle.com/datasets/jonathan8520/encre3d-idee2-checkpoints).

## What could make this wrong or misleading

1. A gain or loss may come from fine-tuning on these labels rather than from the bridge images: hence the matched
   witness and the argus-v3 comparison. The bridge settings were chosen by its author on PHerc0841 and PHerc1447, so
   development numbers are optimistic for every arm.
2. Geometry and labels: a leaf can follow the wrong sheet; reader-v2-labels are model maps aligned to within 30 px;
   leaf pixels away from the labelled sheet are never supervised; normalisation is per cube in the bridge and per tile
   in the replay and witness.
3. The test itself (`handoff/idee1_liste.md`, section d, point 2): w074 is one segment with one labelled text line
   (3.6 mm high), so intervals are wide. Its background is a ring around the strokes (median 0.29 mm from the nearest
   stroke, at most 0.73 mm), so the test measures the sharpness of stroke edges, not false alarms far from the text.
   The labels may also favour readers close to reader-v3 (see the final test).
4. Statistics: bridge errors are correlated at the cube scale while the main bootstrap draws 64³ blocks (192³ shown
   beside, same classes).

## Files and reproduction

- Data: `tools/idee2_data.py`, `tools/idee2_pack.py`; lists and logs in `handoff/idee2_data/` (`candidates.json.gz`,
  `tiles.json.gz`, `replay.json.gz`, `walk_*.jsonl.gz`, `manifest.json`); the packed data and the batch order
  (`plan.npz`, sha256 in `manifest.json`) are in the private data set
  `jonathan8520/encre3d-idee2-data`; `plan.npz` is also public, next to the weights.
- Training: `kaggle/train_idee2.py` (private Kaggle kernel `jonathan8520/encre3d-idee2-train`), logs in
  `results/idee2/train/`, weight hashes in `handoff/idee2_data/train_sha.json`; weights:
  [`jonathan8520/encre3d-idee2-checkpoints`](https://www.kaggle.com/datasets/jonathan8520/encre3d-idee2-checkpoints)
  on Kaggle (`reader-v3-idee2-adapte.pth`, `reader-v3-idee2-temoin.pth`; CC BY-NC 4.0).
- Scoring: `tools/eval_bridge_points.py`, `kaggle/eval_idee2_dev.py`, gate `tools/idee2_gate.py`, final analysis
  `tools/idee2_final.py`, checks in `handoff/checks/2026-12-17/` and `handoff/checks/2026-12-21/`; results in
  `results/idee2/`.
