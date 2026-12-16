# vesuvius-3d-ink-labels

3D ink labels for **PHerc. 846A** in the label format of the
[`stos`](https://github.com/ScrollPrize/villa/tree/main/vesuvius/src/vesuvius/ink_detection/stos) 3D ink model
(ScrollPrize/villa), a pre-registered fine-tune of the 9 µm model Lift9 v8b on them, and a browser tool to trace
3D labels by hand.

**The published labels are automatic. They were made by an AI model (Claude, Anthropic) for Jonathan8520, not
drawn by hand.** They lift the 2D ink reading of Jeff Chen and David Chen's PHerc. 846A First Letters prize sheet
into the 3D scan, at the depth where the scan's grey levels peak under that reading. No hand-traced labels are
published here.

**Who did what.** Jonathan8520 directed the project: the goal, the working rules (measured claims only, plan of
the tests fixed before training, every result published), the choice of PHerc0841 as a third test scroll after a
review of the work, GitHub Pages and the Kaggle account, and every release decision. Claude (Anthropic), an AI
model working under his direction, wrote the code, made the labels, ran the training and wrote the texts.

| Part | Where | State |
|---|---|---|
| Automatic 3D ink / no-ink scribbles on the 846A prize sheet (936 train, 284 held out) | [`labels/PHerc0846A_prizesheet/`](labels/PHerc0846A_prizesheet/README.md) | published |
| Fine-tune of Lift9 v8b with these labels, scored on PHerc0846B, PHerc0841 and PHerc1447 | [`docs/report.md`](docs/report.md), [`docs/preregistration.md`](docs/preregistration.md), [`kaggle/`](kaggle) | done; plan fixed before training |
| Every CT region read in training, with coordinates | [`docs/training_regions.json`](docs/training_regions.json) | published |
| Evaluation tools (point and band-max AUC as in Lift9, paired block bootstrap, flat pictures of model outputs) | [`tools/`](tools) | published |
| Browser tracing tool (XY/XZ/YZ slices, stylus) and its converter to `stos` | `index.html`, `tools/to_stos.py` | published, not used for the labels above |

- **Scan:** PHerc. 846A, `20250728152254-9.362um-1.2m-113keV-masked.zarr` (9.362 µm, 113 keV), public bucket
  `vesuvius-challenge-open-data`. PHerc. 846A is not on the First Letters or 2027 Grand Prize lists
  (`prizeEligibility.json`, ScrollPrize/villa, read 2026-12-15): its First Letters prize was awarded in
  November 2026.
- **Other public 3D ink labels** (searched 2026-12-15 on Hugging Face, the public S3 bucket, GitHub and the
  Vesuvius Challenge posts): the six-scroll `stos` set of human 3D scribbles (`scrollprize/datasets`, `stos/`),
  all on ~2.4 µm scans; and since 2026-12-12, vincentl065's hand strokes on **PHerc0846B** at 9.362 µm, drawn on a
  flattened surface and carried into 3D (Hugging Face `vincentl065/herculaneum-ink-labels`). Lift9
  ([andreBurnt/stos-9um-3d-ink](https://github.com/andreBurnt/stos-9um-3d-ink)) also lifts 2D ink maps into 3D to
  train its model. No 3D ink labels for PHerc. 846A were found. Here, vincentl065's PHerc0846B strokes are used
  only to test the model, never to train it.

## Result in one table

Band-max AUC ×100 (Lift9's metric), fine-tune selected at update 750 on the 846A held-out columns, paired block
bootstrap 95 % interval. Full report: [`docs/report.md`](docs/report.md).

| test set | v8b | fine-tune | difference |
|---|---:|---:|---|
| PHerc0846B (same scroll, other piece, labelled by vincentl065) | 57.57 | 65.48 | **+7.91 [+5.44, +10.40]** |
| PHerc0841 (other scroll, villa PR #2877 benchmark) | 58.30 | 57.17 | −1.13 [−3.64, +1.45] |
| PHerc1447 (other scroll, YoussefMoNader's labels) | 53.72 | 54.96 | +1.24 [−0.30, +2.75] |

The gain holds on PHerc. 846; on the two other scrolls there is no clear change, and the pre-registered limit of
a 1-point drop is missed on PHerc0841 by 0.13 point. A weight average of v8b and the fine-tune (WiSE-FT, α = 0.5,
registered before it was computed) keeps +6.08 [+4.36, +7.77] on PHerc0846B and stays within the limit on both
other scrolls (PHerc0841 −0.50, PHerc1447 +1.02). Weights: Kaggle dataset
[`jonathan8520/encre3d-ft846a-checkpoints`](https://www.kaggle.com/datasets/jonathan8520/encre3d-ft846a-checkpoints)
(`ft846a_u750.pt`, `ft846a_wise05.pt`; CC BY-NC 4.0).

**Lineage (added 2026-12-16).** The Chens' models that made the 2D map behind our labels were trained on two of the
three PHerc0841 test segments (w00 and `20260221022814`) and on PHerc1447 w060, so the PHerc0841 and PHerc1447
results are not independent of the labels. No PHerc0846B segment is in their training corpus for that map. Details
and sources: [report, section 7](docs/report.md#7-limits).

![PHerc0846A prize sheet: reference map, base, v8b, fine-tune](docs/figures/PHerc0846A_prizesheet.jpg)

### Before / after on the three test scrolls

Same picture settings for every model (band-max, light smoothing, contrast stretch 50–99.7 %), fixed before any
picture of the fine-tune existed. No model shows readable letters on these three scrolls.

PHerc0846B, zoom on vincentl065's labelled lines; left to right: labels, v8b, fine-tune.

![PHerc0846B: labels, v8b, fine-tune](docs/figures/PHerc0846B_zoom_ref_v8b_ft846a.jpg)

PHerc0841 (villa PR #2877 benchmark, left) and PHerc1447 (right); top to bottom: labels, base, v8b, fine-tune.

<p><img src="docs/figures/PHerc0841_w00.jpg" width="49%" alt="PHerc0841: labels, base, v8b, fine-tune">
<img src="docs/figures/PHerc1447_w058.jpg" width="49%" alt="PHerc1447: labels, base, v8b, fine-tune"></p>

All pictures and what they show: [report, section 6](docs/report.md#6-pictures).

## Use the weights

`ft846a_wise05.pt` stayed within 1 point of v8b on both other test scrolls; `ft846a_u750.pt` is the best on
PHerc. 846. Both load in the unmodified `stos.infer`. Tested on CPU (8 s for a 128³ box) with the minimal `stos`
package this repository builds:

```bash
pip install numpy torch pyarrow requests kaggle
kaggle datasets download jonathan8520/encre3d-ft846a-checkpoints -f ft846a_wise05.pt
python tools/stos_minipkg.py stospkg      # stos from ScrollPrize/villa, pinned commit
python tools/stage_zarr.py https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0846B/volumes/20250804142305-9.362um-1.2m-113keV-masked.zarr \
  0 vol846b --bbox 4800 3500 3600 4928 3628 3728      # local copy of the box + 128 voxels around it
PYTHONPATH=stospkg python -m vesuvius.ink_detection.stos.infer --checkpoint ft846a_wise05.pt \
  --volume vol846b --resolution 0 --bbox 4800 3500 3600 4928 3628 3728 --out pred.npz
```

`pred.npz` holds `prob_DHW`, the ink probability of every voxel of the box. The minimal package has no remote
reader and no OME-Zarr writer, hence the local copy and the `.npz` output; a full villa install has both.

## Tracing tool

The labels above were not made with this tool. Open the page (GitHub Pages) on a tablet with a stylus, or on a
computer with a mouse:
`https://jonathan8520.github.io/vesuvius-3d-ink-labels/`

- Reads the uncompressed level-0 chunks (128³, uint8) straight from the public S3 bucket (CORS is open), so no
  server and no account are needed. A zone is a cube of 128³, 256³ or 384³ voxels.
- Three linked slices (XY, XZ, YZ), adjustable window, gamma and slab averaging; the large view is the one you draw on.
- Stylus tip draws, stylus side button (or the eraser tool) erases, one finger pans, two fingers zoom, a long
  press moves the crosshair. Labels: `ink` / `no_ink`, each stroke marked sure or uncertain.
- Every stroke is saved in the browser (IndexedDB) as soon as it is drawn; "Exporter" writes a JSON file.
- Strokes over masked voxels (outside the scroll) are rejected. Scrolls on the First Letters or Grand Prize lists
  are refused.

Coordinates are level-0 voxel indices `[z, y, x]`, the integer being the voxel centre, which is the convention
`stos` uses when it rasterises scribbles into tubes.

## Convert to the stos format

```bash
pip install pyarrow
python tools/to_stos.py exports/*.json --out labels/PHerc0846A_scribbles.parquet --check-volume
```

Writes the Parquet file with the exact schema of `stos_ink_labels.parquet`
(`scroll, scribble_id, label, grown, parent_id, points_zyx: list<fixed_size_list<float32>[3]>`), a one-scroll stos
manifest (`*.manifest.json`) and a provenance file (`*.provenance.json`: inputs, annotator, counts, hashes).
Uncertain strokes are left out unless `--include-uncertain` is given. Tests: `python tests/test_to_stos.py`.

Train or fine-tune with the unmodified `stos` trainer, for example:

```bash
python -m vesuvius.ink_detection.stos.train --run runs/846a --labels labels/PHerc0846A_scribbles.parquet \
  --volume https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0846A/volumes/20250728152254-9.362um-1.2m-113keV-masked.zarr \
  --scroll PHerc0846A
```

## Licences

Code: MIT. CT data: Vesuvius Challenge, CC BY-NC 4.0 ("Vesuvius Challenge - CT Scans of Herculaneum Papyri").
Labels: CC BY-NC 4.0, like the scans. The 846A labels are derived from Jeff Chen and David Chen's prize-sheet
mesh and ink map, taken from the public folder linked from their repository
[HercUeNet](https://github.com/jeff-j-chen/HercUeNet). That repository is under the MIT licence; the folder
states no separate licence for its data. Credit them when you use these labels.

---

### En bref (FR)

Projet dirigé par Jonathan8520 (but, règles de travail, critères de test fixés avant l'entraînement, choix de
publier) et réalisé avec une IA (Claude, Anthropic), qui a écrit le code, fait les étiquettes, l'entraînement et
les textes. Les étiquettes publiées ici sont automatiques : tirées de la carte d'encre 2D des Chen, placées en 3D
dans le scan. Elles ne sont pas tracées à la main. Le modèle Lift9 v8b affiné avec elles
gagne 7,9 points d'AUC sur PHerc0846B (autre morceau du même rouleau), mais rien de net sur deux autres rouleaux
(rapport : `docs/report.md`). La page de tracé reste disponible : ouvrir
le lien ci-dessus, « ? » explique les gestes. « Exporter » produit le fichier JSON que `tools/to_stos.py`
convertit au format `stos`.
