# Idée 1 : liste de contrôle et journal des essais (16/12/2026)

## Rouleau de test choisi avant tout entraînement : PHerc0306B, segment w074 (ligne du prix First Letters)

Règle de décision, fixée ici avant tout entraînement :
- Étiquettes : `origin_label.png` de `vincentl065/herculaneum-ink-labels`, entrée `PHerc0306B/w074_retraced`
  (« hand re-traced from the PHerc0306B prize image », `provenance.json`). Classes 1 = encre, 0 = fond (anneau
  autour des traits), le reste ignoré.
- Placement : lignes inversées (y → 4899 − y) sur le rendu de Prodigle, puis maillage de Prodigle
  (`SirProdigle/pherc0306b-first-letters`, `submission/mesh/PHerc0306B_20250521133212_w074own_touchup_V5Rc`,
  `x.tif` sha256 `e6f14ec2…`, le même que dans leur `zone.json`), pixel de rendu = grille / 0,05. Vérifié par le CT
  seul : la couche 10 de `layers.zarr` de vincentl065 = la couche 20 du rendu de Prodigle, lignes inversées
  (corrélation 1,000 sur 4 blocs) ; notre rendu de leur maillage retombe sur leur image à 1 pixel grossier près
  (pic 0,43 contre 0,07 ailleurs). Le maillage S3 du même segment est paramétré autrement (grille 227 × 368 au lieu
  de 245 × 389) : ne pas l'utiliser.
- Mesure : AUC band-max (`tools/eval_points.py`) ; comparaison au modèle de départ par bootstrap par blocs 64³
  (`tools/compare_models.py`), intervalle à 95 %. Un seul passage, sur le modèle final seulement.
- Aucune sortie de modèle sur 0306B n'a été ouverte (ni la carte reader-v3 de S3 pour ce segment, ni les cartes
  de `Prodigle/pherc0306b-first-letters/results`).

## a. Tableau « vu par » (sources lues le 16/12)

| maillon | rouleaux vus à l'entraînement | source | 0306B ? |
|---|---|---|---|
| Lift9 v8b (poids de départ) | étiquettes reader-v2-labels portées en 3D (0139, 0814, 0500P2, 0009B, 0343P, 0172) ; gribouillis humains stos de 5 rouleaux ; Tier-2 0139 et 0500P2 ; validation 0814 | README `andreBurnt/stos-9um-3d-ink` (Method, tableau des règles) | non |
| `scrollprize/stos` (base de v8b) | 1667, 0139, Paris4, 0814, 0009B, 0500P2 | fiche HF `scrollprize/stos` | non |
| reader-v2-labels (étiquettes de v8b) | cartes de l'équipe sur les scans 2,2–2,4 µm de 0139, 0814, 0500P2, 0009B, 0343P ; carte même scan pour 0172 | fiche HF `domenicor046/reader-v2-labels` | non |
| modèle 2 µm de l'équipe (`ink_canonical_2um`, a fait ces cartes) | non publié | fiche HF ; S3 : 0306B n'a aucun scan à ~2 µm (seulement 8,64 µm `20250521133212` et sa reconstruction vctomo `20261202112005`) | ne peut pas l'avoir lu à 2 µm |
| reader-v3 (professeur prévu) | reader-v2 entraîné plus longtemps sur des tuiles plus grandes, mêmes données : 0139, 1667, Paris4, 0814, 0009B, 0343P, 0500P2, 0172 | README GitHub `DomRusso2/reader-v3` ; `target_batch_counts` du point de contrôle (sha256 `ea405417…`) | non |
| reader-v2 (départ de reader-v3) | mêmes 8 rouleaux ; part de ink9um-dense affiné 12k pas à 116 keV sur 0009B | `train_config.json` de `domenicor046/reader-v2` ; `scripts/p009b_train_config.py` | non |
| ink9um-dense (départ de reader-v2) | 29 représentations de 0139, 1667, Paris4, 0814 ; pseudo-étiquettes du modèle 2 µm sur ces segments | fiche HF et README `DomRusso2/ink9um-dense` | non |
| `scrollprize/ink_9um` (corpus de ink9um-dense) | 0139, 1667, Paris4, 0814 | fiche HF | non |
| `timesformer_scroll5_july_retreat` (pseudo-étiquettes 0172 du corpus reader-v3) | 0172 | fiche HF ; README reader-v3 | non |
| rappel (si utilisé) | gribouillis humains stos de 1667, 0139, Paris4, 0009B, 0500P2 | `stos_ink_labels.parquet` (`docs/report.md`) | non |

Exclus de la chaîne : nos étiquettes 846A et les poids ft846a et wise05 (le corpus mix28 des Chen contient
`p306b_letters`, une feuille 0306B enregistrée le 4/11 : HercUeNet `d671acd`, `utils/mix6.py`) ; tous les modèles
des Chen ; v8-in et ses dérivés (A-hn, `Prodigle/pherc0306b-ink-ahn`, entraîné sur 0306B ; le v8-in des Chen en
part) ; TRACE v3B (dans l'image du prix) ; Studio.

Recouvrement avec l'entraînement de Prodigle : distance 3D minimale entre les pixels étiquetés de w074_retraced et
l'emprise de leurs 23 331 tuiles d'entraînement (5 surfaces, maillages publiés, emprise élargie à [−64, +128) px
autour de chaque tuile) = 2,594 mm. Leur propre audit donne 2,925 mm. Aucun recouvrement.

## d. Ce qui peut rendre le résultat faux ou trompeur

1. Les étiquettes suivent l'image du prix (TRACE v3B × A-hn), et A-hn a appris sur des étiquettes machine qui
   moyennent v8-in, reader-v3, reader-v2 et TRACE v3B ailleurs sur 0306B : la forme des traits favorise un peu
   les modèles qui ressemblent à reader-v3. À déclarer ; comparer toujours au modèle de départ sur les mêmes points.
2. Le fond est un anneau de 0,3 mm autour des traits : le test mesure surtout la netteté des bords, pas les
   fausses alarmes loin du texte. À déclarer.
3. Une seule ligne de 11 lettres sur un seul segment : intervalle large ; une erreur de placement ruinerait tout
   (vérifié ci-dessus par le CT seul, sans modèle).

## Journal des essais

- 16/12, essai 1 de l'idée 1 (étiquettes reader-v3 portées en 3D à la profondeur mesurée dans le CT) : arrêté
  avant tout entraînement, 0 h de GPU.
  - Profondeur : profil moyen « encre − fond sur papyrus » le long de la normale (orientée vers l'extérieur),
    d = −10…+10 voxels. PHerc0814, 4 segments, 20 tuiles : pic +3,4 niveaux de gris à d = +4, minima −9,8 à
    d = −7 ; PHerc0009B, 4 segments, 22 tuiles : pic +5,0 à d = +3 et +4,4 à d = −7. Le profil oscille avec
    l'écart entre feuilles ; le pic par tuile se disperse de −10 à +10. Pas de profondeur d'encre fiable à 9 µm
    sur ces rouleaux (sur 846A : +7,5 à d = 0…+1). PHerc0343P : non mesuré (erreur mémoire dans l'échantillonneur).
  - Données : les cartes reader-v3 de l'équipe sur des rouleaux permis n'existent que sur 0814 (12 segments),
    0009B (18), 0343P (8), déjà appris par v8b via de meilleures cartes à 2 µm, plus 1 segment sur 0211 et 1 sur 0343.
  - Conclusion : l'élève n'apprendrait presque rien de neuf. Idée 1 abandonnée sous cette forme.
