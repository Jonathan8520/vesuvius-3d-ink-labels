# Brouillons pour Jonathan (Discord + formulaire Progress Prize, décembre 2026)

Lien : https://github.com/Jonathan8520/vesuvius-3d-ink-labels (main fusionnée le 16/12)

## Message Discord (salon #robots, en anglais, à coller tel quel)

AI disclosure: Jonathan8520 directed this project (goal, rules, pre-registered criteria, review, releases); the code, labels, training and this post were produced by Claude (Anthropic), an AI model, under his direction.

**3D ink labels for PHerc. 846A + a pre-registered fine-tune of Lift9 v8b on a free Kaggle T4**
- Labels: 1,220 automatic 3D ink / no-ink scribbles on the 846A prize sheet (9.362 µm), exact `stos` Parquet schema. Not hand-traced: the Chens' 2D reading is lifted into the scan at the depth where the CT contrast peaks (+7.5 grey levels at d = 0…+1 voxel).
- Fine-tune: unmodified `stos.train` (villa c7de81c8), 1500 updates, 50 % 846A + 50 % replay of the upstream human scribbles of 5 other scrolls. Plan, selection rule and tests committed before the run.
- Result (band-max AUC ×100, 95 % block bootstrap): PHerc0846B (vincentl065's strokes, never trained on) 57.6 → 65.5, **+7.9 [+5.4, +10.4]**. Unseen scrolls: PHerc1447 +1.2 [−0.3, +2.8]; PHerc0841 −1.1 [−3.6, +1.5], which misses the pre-registered 1-point limit. A WiSE-FT average with v8b (α = 0.5, registered before it was computed) keeps +6.1 [+4.4, +7.8] on 846B and stays within the limit on both unseen scrolls (0841 −0.5, 1447 +1.0).
- Pictures: on the 846A sheet the fine-tune shows the lines and letter strokes, also in held-out columns; no model shows readable letters on 846B, 0841 or 1447.
- Weights (CC BY-NC): kaggle.com/datasets/jonathan8520/encre3d-ft846a-checkpoints (`ft846a_u750.pt`, `ft846a_wise05.pt`), loadable by unmodified `stos.infer`.
- Also: every CT region read in training, with coordinates; Lift9-compatible evaluator (base/v8b within 0.1–0.2 point of Lift9's numbers); PR #2877 0841 benchmark rebuilt point for point.
Report: https://github.com/Jonathan8520/vesuvius-3d-ink-labels/blob/main/docs/report.md
Thanks to Jeff & David Chen, andreBurnt, vincentl065, YoussefMoNader and the villa team.

## Formulaire (réponses en anglais)

**1. Full name:** (toi)

**2. Team description:** Solo: Jonathan8520. I directed the project: the goal, the working rules (measured claims only, tests fixed before training, every result published), the choice of test scrolls and every release. The code, labels, training runs and report were produced by an AI model, Claude (Anthropic), under my direction; this is stated in the repository and the report.

**3. Discord display name:** (toi)

**4. URL(s):**
- https://github.com/Jonathan8520/vesuvius-3d-ink-labels (code, labels, report: docs/report.md, pre-registration: docs/preregistration.md)
- Kaggle datasets: jonathan8520/encre3d-ft846a-checkpoints (weights), encre3d-eval-points, encre3d-render-points, encre3d-train-replay

**5. Contribution:**

(1) Scroll data used. Training: PHerc0846A, 9.362 µm scan 20250728152254 (prize-sheet labels made here), plus a replay of the upstream stos human scribbles on PHerc1667, PHerc0139, PHercParis4, PHerc0009B and PHerc0500P2 (2.4 µm scans read at level 2). Tests only: PHerc0846B (20250804142305, vincentl065's labels), PHerc0841 (20250821151531, villa PR #2877 benchmark), PHerc1447 (20250521151220, YoussefMoNader's labels, below the reserved top third). No training data from any Grand Prize 2027 volume; every region read in training is listed with coordinates (docs/training_regions.json).

(2) How it increases the probability of reading. 3D ink labels at 9 µm are scarce. This adds 1,220 of them on PHerc. 846A with a documented, reusable way to lift any 2D ink map into 3D at a measured depth, and shows that fine-tuning a public 3D ink model on such labels raises its band-max AUC on an independently hand-labelled piece of the same scroll (PHerc0846B) by 7.9 points [+5.4, +10.4]; a weight average with the original model keeps +6.1 [+4.4, +7.8] there while staying within 1 point of it on two unseen scrolls. It also measures honestly where it does not help: no clear gain on those unseen scrolls.

(3) What it enables. Adapting a 3D ink model to one scroll on a free Kaggle T4 in about 7.5 h with the unmodified upstream trainer, by staging only the CT chunks the trainer can read (about 19 GB instead of whole scans). An evaluator that matches Lift9's published numbers, a paired block bootstrap, a rebuilt PR #2877 benchmark set and before/after pictures on four scroll pieces, all reusable for other 3D ink models.

(4) Evidence. Pre-registration committed before training (with one dated change and one dated addendum); results table with 95 % intervals against base and v8b; before/after figures on PHerc0846A, 0846B, 0841 and 1447 (docs/figures); full logs and weights. All in docs/report.md.

**6. T&C:** à cocher par toi.
