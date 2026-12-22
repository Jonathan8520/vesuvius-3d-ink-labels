# Idea 2: a 2D ink reader fine-tuned on the images of a mesh-free 3D bridge (negative result)

AI disclosure: run and written by Claude (Anthropic) via Claude Code, directed by Jonathan8520. Model output; treat it
as a proposal to verify. Date: 2026-12-22.

## In one paragraph

A "bridge" reads ink inside a single CT cube of 256³ voxels without any mesh: it estimates sheet-following leaves from
the CT alone and lets a 2D surface reader read them. We asked whether the 2D reader gets better inside such a bridge
if it is fine-tuned on the bridge's own leaf images instead of mesh renders. We fine-tuned reader-v3 on bridge leaves
of 6 permitted scrolls (existing labels reprojected, no new label), with a matched witness fine-tuned on mesh renders
of the same regions and labels. The rule, the gate and the single held-out test (PHerc0306B w074) were committed
before training. On the two development scrolls the adapted reader beat the frozen reader-v3 inside the bridge
(+0.28 and +2.95 AUC points), which passed the gate to the single test, but it did not beat argus-v3, and its gain
disappeared next to the ink. **On the single held-out test, PHerc0306B w074, the adapted reader is worse than the
frozen reader-v3 inside the same bridge: −6.75 [−8.70, −4.85] AUC points, a negative result.** It is also worse than its
matched witness (−1.47 [−2.18, −0.82]) and does not beat argus-v3 (+0.17 [−1.35, +1.60]).

## What was done

- **Bridge:** `ericnyt/vesuvius-3d-recto-stos` at `c322b77` (MIT), code unchanged, called with the settings of its
  published PR #2877 benchmark (256³ cubes, stride 192, global grid, Poisson foliation every 4 voxels, axes `auto`,
  normal NMS radius 1.5, depth offset 0, 16 leaves per batch). Two changes only, through a wrapper: horizontal-flip TTA
  forced on everywhere the bridge reads (the bridge turns it on by itself only on CUDA, and the published 0.8117 was
  computed on a GPU), and fp16 instead of bf16 autocast on the T4. No 3D model is ever loaded. The bridge's
  repository also distils a 3D model on a corpus that includes PHerc0306B; it is never loaded or trained here.
- **Reproduction check (R), before any GPU:** the bridge with argus-v3, in fp32 on CPU, on the PR #2877 PHerc0841
  benchmark (60,213 points), had to land within 0.8117 ± 0.0100. It gave **0.81121** (segments 0.81766 / 0.83681 /
  0.77915, published 0.8179 / 0.8380 / 0.7791). Files: `handoff/checks/2026-12-17/R/`.
- **Umbilicus (sheet orientation), CT only:** ericnyt's estimator, rewritten to stop below a z limit; it reproduces
  his shipped files exactly (0841, 0139, 0009B). For PHerc1447, only CT below z 16,198 was read (no chunk above
  z 14,336); ericnyt's 1447 file, which uses slices of the reserved top third, is not used. For PHerc0306B: CT only,
  no model output.
- **Training data (no new label):**
  - the 70 segments of `domenicor046/reader-v2-labels` on their native scans: PHerc0139, 0500P2, 0009B, 0814, 0343P
    and 0172, none of them in the Grand Prize 2027 or First Letters lists, none of them 0306B, 0841 or 1447;
  - lattice cubes holding at least 5,000 supervised canvas pixels with at least 1 % ink, drawn at random (seed 0),
    at most 4 per segment and 25 per scroll, each kept only if (i) our CT matches the team's surface volume at the
    label layer (r ≥ 0.95, a fallback fixed in advance) and (ii) the bridge reads the sheet from the same side as the
    team's layer order on at least 90 % of the labelled leaf pixels: **129 cubes** on the 6 scrolls (fragments lose
    many cubes to check (ii), as expected when the umbilicus of a fragment is not a true scroll axis);
  - the bridge is run on each cube with a recording reader that keeps exactly what the bridge gives its reader
    (checked: reader-v3 on the recorded slabs reproduces the bridge's leaf logits within 1.2e-6); each leaf pixel takes
    the label of the nearest canvas pixel within 1.5 voxels, otherwise it is ignored;
  - **3,550 tiles** of 256 px, 3,105,374 ink pixels and 18,300,071 no-ink pixels.
- **Training (one T4 session, 1.3 h):** reader-v3 (`domenicor046/reader-v3`, sha256 `ea405417…`), its own loss
  (BCE with label smoothing 0.5 plus Dice), fp16, SGD (momentum 0.99, Nesterov), learning rate 2.5e-4 (argus-v3's),
  batch 8, 3,000 steps fixed in advance, last step kept.
  - **Adapted reader:** each batch has 4 bridge tiles and 4 replay tiles (mesh renders of the same 70 segments).
  - **Matched witness:** the same batch plan and the same replay tiles; each bridge tile is replaced by the mesh-render
    tile that carries the same labelled pixels (14,557,172 labelled pixels, 2,249,329 ink: several leaf pixels can fall
    on one canvas pixel). The adapted − witness difference is therefore mostly the image (bridge leaf against mesh
    render), at equal regions and replay.
- **Development scoring:** the bridge with each reader at the registered points of PHerc0841 (PR #2877, 60,213
  points) and PHerc1447 (w058 and w060, 443,292 points, below z 16,198), band-max AUC over offsets −4…+4 voxels along
  the mesh normal (as PR #2877 and Lift9), macro over segments, ×100; paired 64³ block bootstrap (2000 draws, seed 0),
  with 192³ blocks shown beside. The scoring tool was checked against ericnyt's script (same points, identical maps).
  Both scrolls had been looked at in our earlier work: they are development sets, not tests.

## Rule fixed before training

The full rule, its amendments (all made before the results they touch) and the journal are in
`handoff/idee2_liste.md`. Key points:

- **Gate (c):** go to PHerc0306B only if (gain 0841 + gain 1447)/2 ≥ +0.50 and each gain ≥ −1.00, gain = adapted −
  frozen reader-v3 inside the bridge, 64³ blocks.
- **Single final test, PHerc0306B w074** (51,158 points), only if the gate passes: closed list of arms run in one pass.
  Main result: adapted − frozen; positive, negative or inconclusive by its 95 % interval.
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

Differences, paired 64³ block bootstrap, 95 % intervals (192³ blocks in the JSON):

| Scroll | adapted − frozen (gate) | adapted − witness | adapted − argus-v3 |
|---|---|---|---|
| PHerc0841 | +0.28 [−1.17, +1.69] | −1.19 [−1.86, −0.53] | −1.07 [−2.36, +0.19] |
| PHerc1447 | +2.95 [+2.02, +3.85] | +0.82 [+0.39, +1.23] | −0.69 [−1.52, +0.08] |

- **Gate (c) passed:** mean gain +1.62 ≥ +0.50, and no gain below −1.00.
- **The adapted reader does not beat argus-v3 on either development scroll** (both intervals include 0, point
  estimates below 0). argus-v3 is a public fine-tune of reader-v3 on the same labels, without bridge images.
- **Against the matched witness the sign differs between scrolls:** worse on PHerc0841, better on PHerc1447.
- **Next to the ink, the gain disappears.** Keeping all ink points and only the no-ink points within 8 voxels
  (PHerc0841) or 4 voxels (PHerc1447) of an ink point (3D distance between points): adapted − frozen is
  −1.89 [−3.48, −0.27] on PHerc0841 and +0.04 [−0.98, +1.02] on PHerc1447 (`results/idee2/dev/local_background.json`).
  The gain on all points therefore comes from background far from the text, not from a sharper separation of ink
  from the background next to it.
- **Consistency:** the argus-v3 arm gives 81.12 on PHerc0841, the same as the reproduction check run with ericnyt's
  own script (0.81121); an independent second AUC computation (`tools/idee2_thickness.py`, k = 4) reproduces every
  number of the first table to 0.01.

### Final test, PHerc0306B w074 (single pass, run once)

- **Run:** CPU fp32, same tool and settings as the development scrolls (Jonathan's choice, stricter than the rule:
  on the check segment, fp16 moved the adapted arm by +0.39 point and the frozen arm by −0.01). 51,158 points
  (13,851 ink), 114 cubes. No AUC was computed before all four arms had finished.
- **Arms:** frozen reader-v3, adapted, witness, argus-v3. The closed list also had reader-v3 2D on Prodigle's mesh
  (ceiling) and three public bridges; they were cut before launch, in the order fixed by the rule: the public bridges'
  lineage was not established from their code, and the mesh's source was not recorded (finding it again means
  reopening a repository that holds model outputs on PHerc0306B). So no ceiling is given.

Band-max AUC ×100 (`results/idee2/final/final_0306B.json`):

| frozen reader-v3 | adapted | witness | argus-v3 |
|---|---|---|---|
| 86.10 | 79.35 | 80.82 | 79.18 |

| Difference (64³ blocks, 95 %) | value | class |
|---|---|---|
| **adapted − frozen (main result)** | **−6.75 [−8.70, −4.85]** (192³: [−9.52, −4.19]) | **negative** |
| adapted − witness | −1.47 [−2.18, −0.82] | entirely below 0 |
| adapted − argus-v3 | +0.17 [−1.35, +1.60] | inconclusive |

- **Reading fixed in advance:** the bridge-adapted reader is worse than the frozen reader-v3 on the held-out scroll.
  Since adapted − witness is entirely below 0, the bridge images hurt compared with fine-tuning on mesh renders
  only. The adapted reader does not beat argus-v3.
- **Not independent evidence of reading quality.** The w074 labels were traced on images that favour readers close to
  reader-v3. All three fine-tunes lose 5 to 7 points against the frozen reader here, while on the development
  scrolls they gained; part of the gap may come from label style rather than ink.
- **At the label point (descriptive, outside the rule):** the gap is smaller: frozen 79.38, adapted 78.74, witness
  78.17, argus-v3 80.12. The frozen reader's score rises with the band (its best single offset, 1 voxel toward the
  recto, gives 81.0); the fine-tuned readers' scores stay flat (`results/idee2/final/thickness_0306B.json`).
- **Checks:** two independently written computations agree (`tools/idee2_final.py`: same point estimates, intervals
  within 0.2); the thickness tool reproduces the four AUCs at k = 4.

### Annex (idea 3): slab thickness

AUC of the maximum over ±k voxels around the mesh, adapted reader, mean of the two development scrolls: 70.25 (k = 0),
72.69, 74.66, 76.33, 77.42, 77.89, 77.96 (k = 6). Declared thickness by the fixed rule (smallest k within 0.5 point of
the best k ≤ 6): **±5 voxels**, about ±47 µm at 9.366 µm and ±43 µm at 8.64 µm. Because the bridge suppresses
non-maxima within ±1.5 voxels of each leaf, this curve mostly measures the gap between the mesh and the bridge's leaf,
not the thickness of the ink (`results/idee2/dev/thickness_*.json`, with shifted-mesh curves).

## What was seen by what (lineage)

According to published sources, no link in the chain of the adapted reader (start weights, labels, bridge images,
replay) saw PHerc0306B; the training of the team's 2 µm model that made 66 of the 70 label maps is not published, but
0306B has no 2 µm scan. The bridge's own 3D distillation, whose corpus includes 0306B, is never loaded. Table and
sources: `handoff/idee2_liste.md`, section a. On PHerc0306B we opened only CT, the mesh-derived test points, and,
once all four arms had finished, the four arms' scores at those points.

## Departures from the rule (all declared in the journal)

- The orientation check of rule 2 was run late for PHerc0841 and PHerc1447 (after gate (c), before the test); it
  passed everywhere (more than 99.97 % of points).
- The "background next to ink" analysis uses 3D distance between points instead of the 1b grid neighbours.
- The secondary scoring of the readers on mesh renders (rule 6) was not run.
- The final-pass command was committed after the green light instead of before it (still before any result).

## What could make this wrong or misleading

1. A gain may come from fine-tuning on these labels rather than from the bridge images (argus-v3 already gains in the
   bridge): hence the matched witness and the argus-v3 comparison. The bridge settings were chosen by its author on
   PHerc0841 and PHerc1447, so development numbers are optimistic for every arm.
2. Geometry and labels: a leaf can follow the wrong sheet; reader-v2-labels are model maps aligned to within 30 px;
   leaf pixels away from the labelled sheet are never supervised; normalisation is per cube in the bridge and per tile
   in the replay.
3. Statistics: bridge errors are correlated at the cube scale while the main bootstrap draws 64³ blocks (192³ shown
   beside).

## Files and reproduction

- Data: `tools/idee2_data.py`, `tools/idee2_pack.py`, lists and logs in `handoff/idee2_data/`.
- Training: `kaggle/train_idee2.py` (private Kaggle kernel `jonathan8520/encre3d-idee2-train`), logs in
  `results/idee2/train/`, weight hashes in `handoff/idee2_data/train_sha.json`.
- Scoring: `tools/eval_bridge_points.py`, `kaggle/eval_idee2_dev.py`, gate `tools/idee2_gate.py`, final analysis
  `tools/idee2_final.py`; results in `results/idee2/`.
