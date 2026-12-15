# vesuvius-3d-ink-labels

Hand-drawn **3D ink scribbles** traced directly in the CT volume of a Herculaneum scroll, in the label format of the
[`stos`](https://github.com/ScrollPrize/villa/tree/main/vesuvius/src/vesuvius/ink_detection/stos) 3D ink model
(ScrollPrize/villa), and the browser tool used to trace them.

- **Scroll:** PHerc. 846A, scan `20250728152254-9.362um-1.2m-113keV-masked.zarr` (9.362 µm, 113 keV), public
  bucket `vesuvius-challenge-open-data`. PHerc. 846A is not on the First Letters or 2027 Grand Prize lists
  (`prizeEligibility.json`, ScrollPrize/villa, read 2026-12-15): its First Letters prize was awarded on 2026-11-24.
- **Why:** the only public 3D (native-volume) ink scribbles are the six-scroll `stos` set (`scrollprize/datasets`,
  `stos/`), all on ~2.4 µm scans. No 3D ink labels for PHerc. 846A were found (searched 2026-12-15: Hugging Face,
  the public S3 bucket, GitHub, Vesuvius Challenge posts).
- **Status:** tracing tool ready; labels not yet collected.

## Tracing tool

Open the page (GitHub Pages) on a tablet with a stylus, or on a computer with a mouse:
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
Labels, once published here: CC BY-NC 4.0, like the scans they are drawn on.

---

### En bref (FR)

Page de tracé pour tablette : ouvrir le lien ci-dessus, « ? » explique les gestes. Le stylet trace, le bouton du
stylet efface, un doigt déplace, deux doigts zooment, un appui long vise. « Exporter » produit le fichier JSON que
`tools/to_stos.py` convertit au format `stos`.
