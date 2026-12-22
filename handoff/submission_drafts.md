# Brouillons pour Jonathan (Discord + formulaire Progress Prize, décembre 2026)

Lien : https://github.com/Jonathan8520/vesuvius-3d-ink-labels (main fusionnée le 16/12)

## Message Discord (salon #robots, en anglais, à coller tel quel)

AI disclosure: Jonathan8520 directed this project (goal, rules, pre-registered criteria, review, releases); the code, labels, training and this post were produced by Claude (Anthropic), an AI model, under his direction.

**3D ink labels for PHerc. 846A + a pre-registered fine-tune of Lift9 v8b on a free Kaggle T4**
- Labels: 1,220 automatic 3D ink / no-ink scribbles on the 846A prize sheet (9.362 µm), exact `stos` Parquet schema. Not hand-traced: the Chens' 2D reading is lifted into the scan at the depth where the CT contrast peaks (+7.5 grey levels at d = 0…+1 voxel).
- Fine-tune: unmodified `stos.train` (villa c7de81c8), 1500 updates, 50 % 846A + 50 % replay of the upstream human scribbles of 5 other scrolls. Plan, selection rule and tests committed before the run.
- Result (band-max AUC ×100, 95 % block bootstrap): PHerc0846B (vincentl065's strokes, never trained on) 57.6 → 65.5, **+7.9 [+5.4, +10.4]**. Unseen scrolls: PHerc1447 +1.2 [−0.3, +2.8]; PHerc0841 −1.1 [−3.6, +1.4], which misses the pre-registered 1-point limit. A WiSE-FT average with v8b (α = 0.5, registered before it was computed) keeps +6.1 [+4.4, +7.8] on 846B and stays within the limit on both unseen scrolls (0841 −0.5, 1447 +1.0).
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


## Correction du 16/12 (lignée des étiquettes 846A), publiée par Jonathan le 16/12

État publié, d'après le message de Jonathan du 16/12 (ses mots) : « le post #robots a été modifié (pas de réponse
dans le fil) avec « Other scrolls » et une ligne « Correction (Dec 16) » ; le formulaire ne permet pas de modifier
une réponse, donc j'ai envoyé une 2e réponse marquée « CORRECTION … please use this one instead » ».
- Discord #robots : la réponse de fil ci-dessous n'a donc pas été postée telle quelle ; elle reste ici comme
  source du contenu. Le texte exact du post modifié n'est pas recopié ici (non fourni).
- Formulaire : le contenu exact de la 2e réponse n'est pas recopié ici (non fourni) ; le brouillon de champ 5
  ci-dessous en est la source probable, sans certitude.
- Arrondi : borne haute 0841 ft846a = +1,449 (`results/bootstrap/0841_ft_vs_v8b.json`), soit **+1,4** et non
  +1,5. Corrigé le 16/12 dans le rapport (`main`, `a179c55`) et dans le brouillon ci-dessus ; le post publié dit
  encore +1.5, Jonathan le corrigera à la prochaine modification. Même jour, audit de tous les chiffres du rapport
  (deux relecteurs) : deux autres erreurs corrigées sur `main` (`f10a151`), absentes du post et du formulaire :
  base `stos` sur 846B 0,538 et non 0,539 ; 4 tuiles sur 18 sans encre faute de contraste, et non 3.

Commit sur `main` : `7cbc711` (rapport section 7, README, README des étiquettes, note datée dans la pré-inscription).
Vérifié le 16/12 : HercUeNet commit `d671acd` (`utils/mix6.py`, corpus par défaut `mix28`, `PRIZE_SHEET =
"PRIZESHEET_11_16"`, étiquettes et masques présents pour `20260220213127`, `20260221022814`, `20260930144760`) ;
config de `reader-v3.pth` (sha256 `ea405417…efe984d8a`) ; fiche `YoussefMoNader/ink-8um-v8in` ; nombres de points
recopiés de `results/train_846a/eval_final_results.json`.

### Réponse dans le fil #robots (non postée ; source du contenu de la modification)

AI disclosure: run and written by Claude (Anthropic, Claude Opus 5.5) via Claude Code, directed by Jonathan8520, posted with his approval. Model output; treat it as a proposal to verify.

**Correction: two of our three tests were not independent of the labels**
The 2D map we lifted into the 846A labels comes from the Chens' reader-v3 and v8-in fine-tunes and HercUeNet. At their commit for that prize sheet (HercUeNet d671acd, 2026-11-17, corpus mix28), those models trained on two of the three PHerc0841 benchmark segments (20260220213127 = w00 and 20260221022814: 41,463 of 60,213 points) and on PHerc1447 w060 (201,925 of 443,292 points). So our 0841 and 1447 numbers are results on "other scrolls", not on unseen ones. The fine-tune's only 0841 gain is on 20260221022814 and most of its 1447 gain is on w060.
No PHerc0846B segment is in that corpus (846B sheets enter the Chens' corpora on 11-18, for a later prize sheet), and the base models (reader-v3, v8-in) do not list 846B. So the main result, 846B +7.9 [+5.4, +10.4] band-max AUC over v8b, stays independent as far as the published training lists show. Not measured: how many test points fall inside the Chens' train masks.
Report updated (section 7): https://github.com/Jonathan8520/vesuvius-3d-ink-labels/blob/main/docs/report.md#7-limits

### Champ 5 « Contribution » du formulaire, corrigé (remplace la version ci-dessus)

(1) Scroll data used. Training: PHerc0846A, 9.362 µm scan 20250728152254 (prize-sheet labels made here), plus a replay of the upstream stos human scribbles on PHerc1667, PHerc0139, PHercParis4, PHerc0009B and PHerc0500P2 (2.4 µm scans read at level 2). Tests only: PHerc0846B (20250804142305, vincentl065's labels), PHerc0841 (20250821151531, villa PR #2877 benchmark), PHerc1447 (20250521151220, YoussefMoNader's labels, below the reserved top third). No training data from any Grand Prize 2027 volume; every region read in training is listed with coordinates (docs/training_regions.json). Lineage: the Chens' models that made the 2D map behind our 846A labels (HercUeNet commit d671acd, corpus mix28) were trained on two of the three PHerc0841 test segments and on PHerc1447 w060, so those two tests are not independent of the labels; no PHerc0846B segment is in that corpus (report, section 7).

(2) How it increases the probability of reading. 3D ink labels at 9 µm are scarce. This adds 1,220 of them on PHerc. 846A with a documented, reusable way to lift any 2D ink map into 3D at a measured depth, and shows that fine-tuning a public 3D ink model on such labels raises its band-max AUC on an independently hand-labelled piece of the same scroll (PHerc0846B) by 7.9 points [+5.4, +10.4]; a weight average with the original model keeps +6.1 [+4.4, +7.8] there while staying within 1 point of it on two other scrolls. It also measures honestly where it does not help: no clear gain on those other scrolls, whose tests are moreover not independent of the label models.

(3) What it enables. Adapting a 3D ink model to one scroll on a free Kaggle T4 in about 7.5 h with the unmodified upstream trainer, by staging only the CT chunks the trainer can read (about 19 GB instead of whole scans). An evaluator that matches Lift9's published numbers, a paired block bootstrap, a rebuilt PR #2877 benchmark set and before/after pictures on four scroll pieces, all reusable for other 3D ink models.

(4) Evidence. Pre-registration committed before training (with one dated change, one dated addendum and a dated lineage note); results table with 95 % intervals against base and v8b; before/after figures on PHerc0846A, 0846B, 0841 and 1447 (docs/figures); full logs and weights. All in docs/report.md.

## Résultat 1b (négatif) : brouillon pour #robots, non posté (Jonathan décide)

Texte long dans le dépôt : `docs/result_1b.md` (branche `claude/amazing-goodall-qvlbby`, pas encore sur `main` ; le
lien ci-dessous pointe sur le commit `cfd8f95`, qui ne bouge plus). Chiffres copiés de `results/train_1b/` et
`handoff/checks/2026-12-16/r3_secondary/` ; sources dans le texte long. Relu deux fois par IA le 16/12 (chiffres et
sources, lecture hostile, puis relecture de la version corrigée), corrections faites.

AI disclosure: run and written by Claude (Anthropic, Claude Opus 5.5) via Claude Code, directed by Jonathan8520, posted with his approval. Model output; treat it as a proposal to verify.

**Negative result, pre-registered: teaching a 3D ink model from reader-v3 on PHerc. 846 showed no transfer gain**
- Student: Lift9 v8b fine-tuned with unmodified `stos.train` (1500 updates, one free Kaggle T4 session, 6.8 h) on 3D labels from the public reader-v3, which we ran on two PHerc. 846 surfaces, plus 50 % replay of the stos scribbles. Rule, gate and test committed before training.
- Gate on PHerc0841 and PHerc1447 (looked at in our earlier work, so secondary): student − v8b = −1.8 [−5.8, +2.0] and −1.3 [−3.2, +0.5] band-max AUC points (needed: mean ≥ +0.5 and each ≥ −1.0). Both intervals include zero: no gain shown, not a proven loss. The gate failed, so we ran no model on our reserved test (PHerc0306B w074).
- Teacher on the same points (1447: 66 fewer): reader-v3 85.4 and 81.5, v8b 58.3 and 53.7. Checked twice by AI, no bug. Part of that lead is finding text regions; with only the no-ink points next to ink, the reader still leads by +16.6 [+12.0, +21.3] and +12.1 [+10.0, +14.1].
- Caveats: the organisers' labelling method puts a model in the loop (0841), and the 1447 labels were probably guided by a 2D model (our inference). reader-v3 reads about ±14 voxels around the mesh; the 3D models are scored within ±4. The teacher was not validated on the 846 training surfaces. The 0841 half was hard for any v8b fine-tune (v8b was selected on 0841); 1447 is the cleaner half.
- One recipe, one run: this does not show that distilling a surface reader into 3D cannot work.
- Write-up, files and checks: https://github.com/Jonathan8520/vesuvius-3d-ink-labels/blob/cfd8f95859822934eaf65387ed6326573e142937/docs/result_1b.md

## Résultat idée 2 (négatif) : texte final pour #robots, non posté (Jonathan décide)

Version courte du 22/12, demandée par Jonathan : corps sous 1 950 caractères, ligne « AI disclosure » comprise, titre de
fil séparé. Elle remplace le brouillon de 2 331 caractères (gardé dans l'historique, commit `d639df8`). Texte long :
`docs/result_idee2.md`. Chiffres recomparés aux fichiers de `results/idee2/`. Relue par deux agents IA (chiffres et
sources ; lecture hostile), corrigée, puis relue une troisième fois par un agent dans sa version corrigée.

Longueur (`len()` en Python) : titre 94, corps 1824 avec le vrai lien de commit et un lien Hugging Face de
63 caractères. À recompter avec le vrai lien. Avant de poster : publier les poids, corriger les deux mentions « not
public yet » de `docs/result_idee2.md`, puis refaire le lien figé.

Titre du fil :

Negative result: fine-tuning reader-v3 on mesh-free 3D bridge images hurt on a held-out scroll

Corps :

AI disclosure: run by Claude Opus 5.5, text by Claude Opus 5.6 (Anthropic, via Claude Code), directed by Jonathan8520, posted with his approval. Model output; treat it as a proposal to verify.

Does a 2D ink reader get better inside a mesh-free 3D bridge if it is fine-tuned on the bridge's own images? Pre-registered, one held-out test, run once. Here: no.

- **Setup:** ericnyt's vesuvius-3d-recto-stos (`c322b77`), code unchanged, TTA forced on for scoring. reader-v3 fine-tuned for 3000 steps, half on bridge images (129 cubes, 6 permitted scrolls, reader-v2-labels), half on mesh renders. A matched witness saw mesh renders only.
- **Main result, PHerc0306B w074** (51,158 points, band-max AUC ×100, 95% block bootstrap): frozen 86.10, adapted 79.35. Adapted − frozen = **−6.75 [−8.70, −4.85]**. The witness (80.82) and argus-v3 (79.18) also lose, so most of the loss is not specific to bridge images.
- **Secondary:** adapted − witness = −1.47 [−2.18, −0.82]: bridge images did worse than mesh renders. Adapted − argus-v3 (a public reader-v3 fine-tune on reader-v2-labels) = +0.17 [−1.35, +1.60]: no better.
- **Development:** adapted − frozen = +0.28 [−1.17, +1.69] on PHerc0841, +2.95 [+2.02, +3.85] on PHerc1447; not better than argus-v3 on either.
- **Label caveat:** the w074 labels follow a prize image made with a model trained on machine labels that include reader-v3 outputs elsewhere on PHerc0306B. They may favour the frozen reader (not measured).
- **Limits:** at the label point the gaps are unclear: −0.64 [−3.49, +2.18] vs frozen, +0.57 [−0.34, +1.57] vs witness. One text line, background only next to strokes, one recipe.

Write-up and checks: https://github.com/Jonathan8520/vesuvius-3d-ink-labels/blob/ee654d1c81cbb76dd4ccdd87529e1c8e7ea03672/docs/result_idee2.md
Weights: (lien Hugging Face à venir, voir plus haut)
