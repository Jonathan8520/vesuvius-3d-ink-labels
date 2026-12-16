# Idée 1, variante 1b : liste de contrôle, règle de décision, journal (16/12/2026)

Variante 1b (accord de Jonathan le 16/12) : l'élève 3D (départ Lift9 v8b) apprend de **reader-v3 lancé par nous**
sur deux surfaces de PHerc0846 (846A et 846B), à la profondeur mesurée dans le CT, avec le même rappel que ft846a.
Plus aucune étiquette des Chen ni aucun poids ft846a. 846B passe de test (v1) à entraînement.

## Règle de décision (fixée avant tout entraînement, commitée)

1. **Professeur.** reader-v3 (`domenicor046/reader-v3`, sha256 `ea405417…d984d8a`), inférence de villa
   (`vesuvius.ink_detection.inference.infer`, villa `8ff06f76`), `--overlap 0.5 --blend-mode hann --direction forward`,
   sur nos rendus de surface (`tools/render_surface_volume.py`) : 28 couches pour un scan de 9,36 µm, 31 pour
   8,64 µm, couche k à ((n − 1)/2 − k) voxels le long de la normale **sortante** (convention de l'équipe, vérifiée
   sur 8 segments de 6 rouleaux ; sens de la normale par `tools/mesh_orientation.py`).
2. **Surfaces d'entraînement.** 846A : `PRIZESHEET_11_16` (maillage des Chen, `x.tif` sha256 `832520a7…`), scan
   `20250728152254`. 846B : `z11lasagna` de vincentl065 (`x.tif` sha256 `ef2cb04c…`), scan `20250804142305`.
3. **Étiquettes** (`tools/build_r3_labels.py`, réglages par défaut écrits dans le fichier) : tuiles de 512 px
   entièrement dans le maillage ; profondeur par tuile = pic de « encre − fond sur papyrus » dans le CT pour
   d = −4…+4 voxels, tuile rejetée sous 3 niveaux de gris ; encre = lignes centrales de carte ≥ 128 gardées où
   carte ≥ 160 ; pas d'encre = segments horizontaux où carte < 70 à 15 px au moins de toute carte ≥ 100, sur papyrus.
4. **Mise de côté pour choisir l'étape.** 846A : colonnes ≥ 4250 (comme v1), entraînement < 4100. 846B : colonnes
   ≥ 85 % de la largeur, entraînement < 85 % − 150 px. Les tuiles à cheval sont ignorées.
5. **Entraînement.** Recette ft846a inchangée (`stos.train` de villa `c7de81c8`, départ v8b EMA sha256 `96264699…`,
   1500 mises à jour, point de contrôle EMA toutes les 250), données 25 % 846A + 25 % 846B + 50 % rappel stos.
6. **Choix de l'étape.** AUC band-max contre les gribouillis mis de côté (moyenne 846A et 846B). On garde la
   meilleure étape. Mesure « l'élève suit-il son professeur » sur du papyrus non vu à l'entraînement, rien d'autre.
7. **Arrêts.** (a) Sur 846A, la carte reader-v3 en sens direct doit montrer les lettres du prix, sinon arrêt.
   (b) Moins de la moitié des tuiles avec un pic de profondeur ≥ 3 : arrêt. (c) Meilleure étape < v8b + 2 points
   sur les gribouillis mis de côté : arrêt, **0306B n'est pas utilisé**, échec rapporté. (d) ≤ 8 h de GPU cette semaine.
8. **Passage final unique** (une seule fois, sur l'étape choisie, après l'entraînement) :
   - **Principal : PHerc0306B w074.** Étiquettes `origin_label.png` de vincentl065 (`w074_retraced`), lignes inversées
     sur le rendu de Prodigle, maillage de Prodigle (`x.tif` sha256 `e6f14ec2…`), classes 1 (encre) et 0 (anneau de
     fond). Trois scores sur les mêmes points : **v8b**, **l'élève** (AUC band-max, `tools/eval_points.py`) et
     **reader-v3** lui-même (sa carte 2D au pixel de chaque point, rendu à 31 couches de la même surface, sens par la
     règle 1). Écart élève − v8b avec bootstrap par blocs 64³ (`tools/compare_models.py`), intervalle à 95 %, et part
     de l'écart v8b → reader-v3 que l'élève comble.
   - **Lecture imposée :** « l'élève 3D se rapproche-t-il de son professeur sur un rouleau qu'aucun maillon n'a
     vu ». Pas une preuve indépendante : les étiquettes de w074 favorisent les modèles proches de reader-v3 (point d1).
   - **Secondaires, déjà regardés :** PHerc0841 (banc PR #2877, 3 segments) et PHerc1447 (w058, w060), mêmes trois
     modèles. Déclarés comme déjà regardés : leurs chiffres v1 sont publiés et ils servent désormais au réglage.
     Le corpus mix28 des Chen contenait 2 des 3 segments de 0841 et 1447 w060 ; il n'est pas dans la chaîne de 1b.
   - Images avant/après sur 0306B, 0841 et 1447 avec les réglages figés de v1.

## a. Tableau « vu par » pour 1b (sources lues le 16/12)

| maillon | rôle | rouleaux vus à l'entraînement | source | 0306B ? |
|---|---|---|---|---|
| Lift9 v8b | poids de départ | étiquettes reader-v2-labels portées en 3D (0139, 0814, 0500P2, 0009B, 0343P, 0172) ; gribouillis humains stos de 5 rouleaux ; Tier-2 0139 et 0500P2 ; validation 0814 | README `andreBurnt/stos-9um-3d-ink` | non |
| `scrollprize/stos` | base de v8b | 1667, 0139, Paris4, 0814, 0009B, 0500P2 | fiche HF | non |
| reader-v2-labels | étiquettes de v8b | cartes de l'équipe sur les scans 2,2–2,4 µm de 0139, 0814, 0500P2, 0009B, 0343P ; carte même scan pour 0172 | fiche HF `domenicor046/reader-v2-labels` | non |
| modèle 2 µm de l'équipe (`ink_canonical_2um`) | a fait ces cartes | non publié | fiche HF ; S3 : 0306B n'a aucun scan à ~2 µm | ne peut pas l'avoir lu à 2 µm |
| reader-v3 | professeur (lancé par nous sur 846A et 846B) | reader-v2 continué sur des tuiles plus grandes, mêmes données : 0139, 1667, Paris4, 0814, 0009B, 0343P, 0500P2, 0172 | README GitHub `DomRusso2/reader-v3` ; `target_batch_counts` et `description` du point de contrôle | non |
| reader-v2 | départ de reader-v3 | mêmes 8 rouleaux ; part de ink9um-dense affiné 12k pas à 116 keV sur 0009B | `train_config.json` ; `scripts/p009b_train_config.py` | non |
| ink9um-dense | départ de reader-v2 | 29 représentations de 0139, 1667, Paris4, 0814 ; pseudo-étiquettes du modèle 2 µm | fiche HF, README GitHub | non |
| `scrollprize/ink_9um` | corpus de ink9um-dense | 0139, 1667, Paris4, 0814 | fiche HF | non |
| `timesformer_scroll5_july_retreat` | pseudo-étiquettes 0172 du corpus reader-v3 | 0172 | fiche HF ; README reader-v3 | non |
| **étiquettes 1b** | données d'entraînement | **846A** (`PRIZESHEET_11_16`) et **846B** (`z11lasagna`), cartes reader-v3 faites par nous | ce fichier | non |
| maillage 846A (Chen) | géométrie des étiquettes, pas d'encre | 846A | Drive public des Chen ; sha256 vérifiées | non |
| maillage 846B (vincentl065) | géométrie des étiquettes | 846B ; au milieu, des traits gardés de sa version v1.1 parce qu'elle « lit mieux » (une lecture d'encre, modèle non nommé, a guidé le choix de surface sur 846B) | `meta.json` du maillage | non |
| rappel | données d'entraînement | gribouillis humains stos de 1667, 0139, Paris4, 0009B, 0500P2 | `docs/report.md` | non |

Exclus : nos étiquettes 846A v1 et les poids ft846a et wise05 ; tous les modèles des Chen (leur `mix28` contient
`p306b_letters`, une feuille 0306B du 4/11, HercUeNet `d671acd`, `utils/mix6.py`) ; v8-in et ses dérivés (A-hn,
`Prodigle/pherc0306b-ink-ahn`, entraîné sur 0306B ; le v8-in des Chen en part) ; TRACE v3B ; Studio ; les traits à
la main de vincentl065 sur 846B (ni entraînement ni choix d'étape).

Recouvrement avec l'entraînement de Prodigle : distance 3D minimale entre les pixels étiquetés de w074_retraced et
l'emprise de leurs 23 331 tuiles (5 surfaces, emprise élargie à [−64, +128) px) = 2,594 mm ; leur audit : 2,925 mm.

## Vérifications faites le 16/12 (CT seul pour 0306B, aucune sortie de modèle ouverte sur 0306B)

- Placement des étiquettes de test : couche 10 de `layers.zarr` de vincentl065 = couche 20 du rendu de Prodigle,
  lignes inversées (corrélation 1,000 sur 4 blocs) ; notre rendu du maillage de Prodigle retombe sur leur image de
  surface (pic 0,43 contre 0,07 ailleurs) et sur leur rendu à 41 couches couche par couche (r = 0,96 à 0,98, sans
  décalage). Le maillage S3 du même segment est paramétré autrement : pas utilisé.
- Sens des couches : sur 8 segments de l'équipe (0814 ×2, 0009B ×2, 0343P, 0841, 0306B, 0343), la couche 0 de
  l'équipe est toujours du côté de +normale ; la normale est sortante sur les 6 autres (cosinus moyen 0,52 à 0,98,
  axe pris au centre du volume) ; les 2 de 0009B, un fragment sans axe, donnent +0,20 et −0,03.
  Le maillage de Prodigle a la normale rentrante (4,7 % de nœuds sortants) et sa couche 0 est à −20 voxels le long
  de cette normale, donc dehors : même convention. vincentl065 rapporte pour reader-v3 sur ce rendu un contraste de
  0,329 dans cet ordre contre 0,000 dans l'autre (`provenance.json`).
- Reproduction de reader-v3 : notre rendu + notre inférence redonnent la carte publiée par l'équipe avec r = 0,974
  (0814, 9,36 µm) et r = 0,962 (0343P, 8,64 µm) ; sur le rendu de l'équipe, r = 0,993 et 0,986. Le sens inverse
  donne r ≈ 0.

## d. Ce qui peut rendre le résultat faux ou trompeur

1. Les étiquettes de w074 suivent l'image du prix (TRACE v3B × A-hn), et A-hn a appris d'étiquettes machine qui
   moyennent v8-in, reader-v3, reader-v2 et TRACE v3B ailleurs sur 0306B : elles favorisent les modèles proches de
   reader-v3, et 1b apprend de reader-v3. Un gain sur 0306B peut en venir en partie. Parade : reader-v3 noté sur les
   mêmes points, lecture « se rapproche de son professeur », jamais « preuve indépendante ».
2. Le fond de w074 est un anneau de 0,3 mm autour des traits : le test mesure la netteté des bords, pas les fausses
   alarmes loin du texte ; une seule ligne de 11 lettres, intervalle large. À déclarer.
3. Fuite ou mauvais placement : vérifiés ci-dessus (tableau, distance à l'entraînement de Prodigle, placement par le
   CT seul). Reste possible : une erreur dans notre code d'évaluation ; parade : v8b doit retrouver sur 0841 et 1447
   ses chiffres de v1 (58,30 et 53,72) à 0,2 point près avant toute lecture du chiffre 0306B.

## Journal des essais

- 16/12, essai 1 de l'idée 1 (étiquettes reader-v3 de l'équipe sur 0814, 0009B et 0343P, à la profondeur mesurée
  dans le CT) : arrêté avant tout entraînement, 0 h de GPU.
  - Profondeur : profil moyen « encre − fond sur papyrus » le long de la normale (orientée vers l'extérieur),
    d = −10…+10 voxels. PHerc0814, 4 segments, 20 tuiles : pic +3,4 niveaux de gris à d = +4, minimum −9,8 à
    d = −7 ; PHerc0009B, 4 segments, 22 tuiles : pic +5,0 à d = +3 et +4,4 à d = −7. Le profil oscille avec
    l'écart entre feuilles ; le pic par tuile se disperse de −10 à +10. Pas de profondeur d'encre fiable à 9 µm
    sur ces rouleaux (sur 846A : +7,5 à d = 0…+1). PHerc0343P : non mesuré (erreur mémoire dans l'échantillonneur).
  - Données : les cartes reader-v3 de l'équipe sur des rouleaux permis n'existent que sur 0814 (12 segments),
    0009B (18), 0343P (8), déjà appris par v8b via de meilleures cartes à 2 µm, plus 1 segment sur 0211 et 1 sur 0343.
  - Conclusion : l'élève n'apprendrait presque rien de neuf. Idée 1 abandonnée sous cette forme.
- 16/12, préparation de 1b (sans GPU) : outils `render_surface_volume.py`, `mesh_orientation.py` ; reproduction de
  reader-v3 et règle de sens des couches (ci-dessus). Cartes reader-v3 sur 846A et 846B : en cours (CPU).
