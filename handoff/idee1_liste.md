# Idée 1, variante 1b : liste de contrôle, règle de décision, journal (16/12/2026)

Variante 1b (accord de Jonathan le 16/12) : l'élève 3D (départ Lift9 v8b) apprend de **reader-v3 lancé par nous**
sur deux surfaces de PHerc0846 (846A et 846B), avec le même rappel que ft846a. Plus aucune étiquette des Chen ni
aucun poids ft846a. 846B passe de test (v1) à entraînement.

**Amendement du 16/12 (après les cartes du professeur, avant tout entraînement, aucune sortie de modèle sur 0306B).** La règle
commitée dans `8ef97ac` ne tenait pas sur les données d'entraînement (détail et chiffres dans le journal) :
profondeur par le CT instable d'une tuile à l'autre, 39 traits d'encre à l'entraînement (44 avec la mise de
côté), mise de côté vide (846A : 0 tuile
avec 1 % d'encre ; 846B : bande de 487 px, plus étroite qu'une tuile). Changements : étiquettes posées sur le
maillage (d = 0) avec des segments d'encre en plus des lignes centrales ; plus de mise de côté ni de choix
d'étape (l'élève est la dernière étape, fixée d'avance) ; arrêt (c) jugé sur 0841 et 1447, qui restent des
résultats secondaires déclarés comme déjà regardés. Le reste est inchangé.

## Règle de décision (fixée avant tout entraînement, commitée)

1. **Professeur.** reader-v3 (`domenicor046/reader-v3`, sha256 `ea405417…efe984d8a`), inférence de villa
   (`vesuvius.ink_detection.inference.infer`, villa `8ff06f76`), `--overlap 0.5 --blend-mode hann`, `--direction both`
   pour 846 (carte directe utilisée), `--direction forward` pour 0306B et les secondaires,
   sur nos rendus de surface (`tools/render_surface_volume.py`) : 28 couches pour un scan de 9,36 µm, 31 pour
   8,64 µm, couche k à ((n − 1)/2 − k) voxels le long de la normale **sortante** (convention de l'équipe : couche 0
   du côté de +normale sur 8 segments, normale sortante établie sur 6 segments de 5 rouleaux ; normale = produit
   vectoriel des vecteurs zyx d/dligne × d/dcolonne, sens par `tools/mesh_orientation.py`). Commandes exactes :
   `handoff/checks/2026-12-16/run_*.sh` (846, rendus des secondaires), `handoff/run/run_secondary_r3.sh` (reader-v3
   sur 0841 et 1447) et `handoff/run/run_final_r3_0306b.sh` (reader-v3 sur 0306B, refuse de tourner sans le feu
   vert de (c) dans `summary.json`). Commandes :
   846A `--slices 28 --first -13.5 --sign -1` ; 846B `--slices 28 --first -13.5 --sign 1` ; 0306B (passage final)
   `--slices 31 --first -15 --sign 1`. Secondaires (précisé le 16/12, avant tout entraînement) : 0841, maillages
   9,366 µm des 3 segments du banc, `--slices 28 --sign -1`, fenêtres `--window` 1400 3380 2468 3915 (w00),
   601 3358 1401 2848 (`20260220214732`), 868 1781 2202 3115 (`20260221022814`) ; 1447, `tifxyz` de w058 et w060,
   `--slices 31 --sign -1`, fenêtres 2676 4512 480 4625 et 488 4141 1184 4385. Fenêtre = boîte des points de test
   + 192 px (`tools/make_eval_points.py 0841-rc` et `1447-rc` ; `pts_0841_rc.npz` sha256 `aa159890…`,
   `pts_1447_rc.npz` sha256 `babab86c…`, vérifiés par `run_secondary_r3.sh`). Sens : normale sortante sur 75 à 85 % des nœuds de
   chaque maillage ; dans les fenêtres, 98,5 à 100 % avec l'axe au centre de la section du rouleau (niveau 5 du
   scan) ; w00 est le maillage du segment d'équipe `PHerc0841_20260220213127` (même `x.tif`) déjà vérifié contre le
   rendu de l'équipe. Maillages de 1447 entre z 11 000 et 14 500, sous le tiers réservé (z ≥ 16 198).
2. **Surfaces d'entraînement.** 846A : `PRIZESHEET_11_16` (maillage des Chen, `x.tif` sha256 `832520a7…`), scan
   `20250728152254`. 846B : `z11lasagna` de vincentl065 (`x.tif` sha256 `ef2cb04c…`), scan `20250804142305`.
3. **Étiquettes** (amendé) : `tools/build_r3_labels.py --n-tiles 0 --no-spread --fixed-depth 0 --ink-runs 8`, autres
   réglages par défaut (seuils sur la carte lissée, σ = 2 px). Toutes les tuiles de 512 px entièrement dans le
   maillage avec au moins 1 % de carte ≥ 160 ;
   encre = lignes centrales de carte ≥ 128 gardées où carte ≥ 160, plus des segments horizontaux de 6 à 60 px où
   carte ≥ 160, une ligne sur 8 ; pas d'encre = segments horizontaux où carte < 70 à 15 px au moins de toute
   carte ≥ 100, sur papyrus ; tout est posé sur le maillage (d = 0). Le profil CT est mesuré et rapporté, pas utilisé.
   Résultat : `labels/PHerc0846_r3/` (846A : 838 traits, 442 encre, 20 579 points, sha256 `be2870da…`; 846B :
   544 traits, 209 encre, 14 093 points, sha256 `e2cc884d…`), passés par `tools/to_stos.py --check-volume`.
4. **Mise de côté** (amendé) : aucune. Les deux surfaces entières servent à l'entraînement.
5. **Entraînement.** Recette ft846a inchangée (`stos.train` de villa `c7de81c8`, départ v8b EMA sha256 `96264699…`,
   1500 mises à jour, point de contrôle EMA toutes les 250), données 25 % 846A + 25 % 846B + 50 % rappel stos.
   Script : `kaggle/train_1b.py`, noyau Kaggle privé `jonathan8520/encre3d-train-1b` (T4), `REPO_COMMIT` = le commit
   de ce dépôt qui fixe le code et les étiquettes (noté au journal au lancement), réglages par défaut du script
   (`FINAL=1`, `PRIOR_GPU_H=0`, aucune variable modifiée). Le noyau vérifie les sha256 des jeux de points et du
   rappel avant tout GPU. Mémoire : le lot de 16 coupes par mise à jour est traité en 4 parts ; sur une erreur
   « out of memory », le script relance l'entraînement depuis le début en 8 puis 16 parts (même lot effectif,
   même graine) ; le nombre de parts utilisé est écrit dans `config.json`.
6. **Élève** (amendé) : le point de contrôle EMA de la mise à jour 1500, fixé d'avance. Pas de choix d'étape.
   Si l'entraînement n'atteint pas 1500, il est relancé une fois à l'identique (même script, graine 0) dans la
   limite de (d) ; aucun autre point de contrôle ne le remplace ; deux échecs : arrêt. Si l'évaluation plante
   après l'entraînement, elle est relancée une fois à l'identique sur le même u1500, pris dans la sortie du
   noyau ; aucun résultat partiel n'est ouvert avant. Les points de contrôle 250 à 1250 (gardés) ne sont jamais
   notés sur 0306B.
7. **Arrêts.** (a) Sur 846A, la carte reader-v3 en sens direct doit montrer les lettres du prix : passé (voir
   journal). (b) (amendé ; seuils fixés après avoir vu les comptes : contrôle de quantité, pas un test) Au moins
   100 traits d'encre et 2000 points d'encre par surface : passé (442 et 10 013 ; 209 et 4 682). (c) (amendé) v8b
   et l'élève notés sur PHerc0841 (`pts_0841.npz`, 60 213 points, 3 segments) et PHerc1447 (`pts_1447.npz`,
   443 292 points, 2 enroulements), mêmes fichiers (sha256 vérifiés par le noyau) et réglages que v1
   (`tools/eval_points.py --side 256 --amp fp16`, T4) ; mesure : AUC band-max, moyenne macro sur les segments, ×100.
   v8b doit retrouver 58,30 et 53,72 à 0,20 près. Si non : arrêt de la passe ; la cause est cherchée sans rien
   lancer sur 0306B ; une correction (commit daté, raison écrite, sans changer les points, la mesure ni l'élève
   u1500, gardé dans la sortie du noyau) permet de renoter v8b et le même élève sur 0841 et 1447 une seule fois,
   puis (c) s'applique aux nouveaux chiffres ; les deux passages sont publiés. On passe à 0306B seulement si
   (écart 0841 + écart 1447)/2 ≥ 0,50 et chaque écart ≥ −1,00 (écart = élève − v8b, v8b remesuré dans la même
   passe). Sinon arrêt, **0306B n'est pas utilisé**. (d) ≤ 8 h de GPU cette semaine pour l'entraînement, (c) et
   0306B (prévu : environ 5 h 30, 20 min, 5 min) ; dépassement avant 0306B : arrêt. Les images avant/après sont
   hors de ce budget et faites après les chiffres.
   En cas d'arrêt (b), (c) ou (d), ou de deux entraînements échoués, on publie : AUC de v8b et de l'élève sur 0841 et 1447, les deux écarts avec
   bootstrap (`compare_models.py`), reader-v3 sur 0841 et 1447 (règle 8), le journal d'entraînement et la raison
   de l'arrêt. Aucun modèle (v8b, élève, reader-v3) n'est alors lancé sur 0306B pour 1b, et cet élève ne l'est
   jamais plus tard.
8. **Passage final unique** (une seule fois, sur l'élève, si (c) le permet) :
   - **Principal : PHerc0306B w074.** Étiquettes `origin_label.png` de vincentl065 (`w074_retraced`, sha256
     `af37d079…`), lignes inversées sur le rendu de Prodigle, maillage de Prodigle (`x.tif` sha256 `e6f14ec2…`),
     classes 1 (encre) et 0 (anneau de fond), un pixel sur 4 dans chaque sens : 51 158 points dont 13 851 d'encre
     (`tools/make_eval_points.py 0306b-w074`). Trois scores sur les mêmes points : **v8b**, **l'élève** (AUC
     band-max, `tools/eval_points.py`) et **reader-v3** lui-même (sa carte 2D au pixel de chaque point,
     `tools/score_map_points.py`, rendu à 31 couches de la même surface, règle 1). Écart élève − v8b avec bootstrap
     par blocs 64³ (`tools/compare_models.py`), intervalle à 95 %, et part de l'écart v8b → reader-v3 que l'élève
     comble (`tools/gap_share.py`, donnée seulement si l'intervalle de reader-v3 − v8b est entièrement > 0). Note :
     reader-v3 est noté au pixel (2D), les modèles 3D au maximum sur ±4 voxels.
   - **Critère fixé d'avance :** résultat principal = écart élève − v8b en AUC band-max sur les points 0306B
     (`compare_models.py v8b.npz élève.npz`, blocs 64³, 2000 tirages, graine 0, points notés par les deux).
     **Positif** si l'intervalle à 95 % est entièrement > 0, **négatif** s'il est entièrement < 0, sinon **non
     concluant**. L'AUC au point est secondaire. reader-v3 : carte directe (uint8) de notre rendu à 31 couches,
     lue au pixel de chaque point (`score_map_points.py --ok-from` des deux sorties 3D) ; un point où la carte vaut
     0 (non lu par l'inférence) est retiré de la comparaison à trois (`gap_share.py`), et leur nombre est donné.
     Points : sha256 `40793e5d…` (vérifié par le noyau), scan `20250521133212-8.640um`.
     Le résultat 0306B est publié quelle que soit sa classe : les trois AUC, l'écart élève − v8b et son
     intervalle, la part comblée si elle est donnée, le nombre de points retirés.
   - **Lecture imposée :** « l'élève 3D se rapproche-t-il de son professeur sur un rouleau qu'aucun maillon de
     l'entraînement (poids, professeur, étiquettes, rappel) n'a vu, selon les sources publiées ; exceptions
     déclarées : la carte de référence des Chen pour l'arrêt (a), la géométrie des maillages 846A et 846B ».
     Pas une preuve indépendante : les étiquettes de w074 favorisent les modèles proches de reader-v3 (point d1).
     Si l'intervalle de reader-v3 − v8b n'est pas entièrement > 0, on donne seulement l'écart élève − v8b, sans
     la lecture « se rapproche », et toujours pas comme preuve indépendante.
   - **Secondaires, déjà regardés :** PHerc0841 (banc PR #2877, 3 segments) et PHerc1447 (w058, w060), v8b et
     l'élève (les chiffres de l'arrêt (c), calculés par le noyau), plus reader-v3 (précisé le 16/12) : après le
     noyau et quelle que soit l'issue de (c), sur CPU, rendus de la règle 1, carte `--direction forward`, puis
     `tools/score_map_points.py 'r3_0841_g{g}.tif' pts_0841_rc.npz …` (de même pour 1447) avec `--ok-from` les
     sorties v8b et élève du noyau, `compare_models` et `gap_share` comme pour 0306B. Points : les ensembles déjà
     utilisés, inchangés (mêmes zyx, étiquettes et groupes, vérifié), plus le pixel de rendu de chaque point
     (`0841-rc` : distance point-pixel ≤ 0,77 voxel, médiane 0,4 ; `1447-rc` : 0 ; 66 points de 1447 w058 dont le
     gabarit de normale touche un trou ne sont pas notés pour reader-v3). Déclarés comme déjà regardés : leurs
     chiffres v1 sont publiés. Le corpus mix28 des Chen contenait 2 des 3 segments de 0841 et 1447 w060 ; il n'est
     pas dans la chaîne de 1b. reader-v3 sur 0306B, lui, seulement si (c) le permet, dans le passage final.
   - Images avant/après sur 0306B, 0841 et 1447 avec les réglages figés de v1, faites après les chiffres, sans
     changer aucun choix.

## a. Tableau « vu par » pour 1b (sources lues le 16/12)

| maillon | rôle | rouleaux vus à l'entraînement | source | 0306B ? |
|---|---|---|---|---|
| Lift9 v8b | poids de départ | étiquettes reader-v2-labels portées en 3D (0139, 0814, 0500P2, 0009B, 0343P, 0172) ; gribouillis humains stos de 1667, 0139, Paris4, 0009B, 0500P2 ; Tier-2 0139 et 0500P2 ; validation 0814 seulement | README GitHub `andreBurnt/stos-9um-3d-ink` (Method, Data split policy), `reserved_regions.json`, `scripts/build_tier1_replay.py` | non |
| `scrollprize/stos` | base de v8b et professeur Tier-2 de v8b | 1667, 0139, Paris4, 0814, 0009B, 0500P2 (initialisation non documentée) | fiche HF ; `manifest.json` du bucket stos | non |
| reader-v2-labels | étiquettes de v8b | 70 cartes : 66 de l'équipe sur les scans 2,2–2,4 µm de 0139, 0814, 0500P2, 0009B, 0343P ; 4 cartes même scan pour 0172 (`timesformer_scroll5_july_retreat`) | fiche HF et `manifest.csv` de `domenicor046/reader-v2-labels` | non |
| modèle 2 µm de l'équipe (`ink_canonical_2um`) | a fait les 66 cartes de 0139, 0814, 0500P2, 0009B, 0343P (nom de recette `new_canon_autoresearch_recipe` dans les fichiers) | non publié | fiche HF ; S3 : les données ouvertes n'ont aucun scan de PHerc0306B à 2 µm (seulement des volumes à 8,64 µm) | ne peut pas l'avoir lu à 2 µm |
| reader-v3 | professeur (lancé par nous sur 846A et 846B) | reader-v2 continué sur des tuiles plus grandes, mêmes données : 0139, 1667, Paris4, 0814, 0009B, 0343P, 0500P2, 0172 | README GitHub `DomRusso2/reader-v3` ; `target_batch_counts` et `description` du point de contrôle | non |
| reader-v2 | départ de reader-v3 | mêmes 8 rouleaux ; part de ink9um-dense affiné 12k pas sur son corpus (0139, 1667, Paris4, 0814) plus 0009B à 116 keV | `train_config.json` ; `scripts/p009b_train_config.py` | non |
| ink9um-dense | départ de reader-v2 | 29 représentations de 0139, 1667, Paris4, 0814 ; pseudo-étiquettes du modèle 2 µm | fiche HF, README GitHub | non |
| `scrollprize/ink_9um` | corpus de ink9um-dense | 0139, 1667, Paris4, 0814 | fiche HF | non |
| `timesformer_scroll5_july_retreat` | a fait les 4 cartes 0172 de reader-v2-labels (donc corpus reader-v2/v3 et étiquettes de v8b) | 0172 (initialisation non documentée ; poids de 2025, avant tout segment public de 0306B) | fiche HF ; `manifest.csv` de reader-v2-labels | non |
| **étiquettes 1b** | données d'entraînement | **846A** (`PRIZESHEET_11_16`) et **846B** (`z11lasagna`), cartes reader-v3 faites par nous | ce fichier | non |
| maillage 846A (Chen) | géométrie des étiquettes | 846A ; feuille choisie par les Chen, sans doute guidés par leurs cartes (modèles mix28, qui ont vu 0306B) : géométrie seulement, aucune valeur d'encre des Chen n'entre dans 1b | Drive public des Chen ; sha256 vérifiées ; HercUeNet `d671acd` | non (maillage) ; lecture qui a guidé : modèles des Chen |
| maillage 846B (vincentl065) | géométrie des étiquettes | 846B ; v1.1 gardée à gauche, hors de la fenêtre des lettres et sous les traits que v1.1 « lit mieux » (lecture non précisée) | `meta.json` du maillage ; `provenance.json` (« trois lectures d'encre 2D et une lecture 3D » en fond) | non (maillage) ; lecture qui a guidé : non nommée, peut inclure un modèle qui a vu 0306B (non vérifiable) |
| carte de référence 846A des Chen (modèles mix28, `d671acd`) | arrêt (a) seulement (oui ou non) | 846A et des donneurs d'autres rouleaux (0009B, 1447 w060, 0841, 0172, 0343, 0139, 1667, 0500P2), dont 0306B (w074) ; aucun 846B | `assemble_training_segments.py`, `utils/mix6.py` de `d671acd` | **oui** : `p306b_letters` = la surface w074 ; aucune valeur n'entre dans 1b |
| rappel | données d'entraînement | gribouillis humains et régions agrandies (« grown », méthode non documentée) publiés avec stos, de 1667, 0139, Paris4, 0009B, 0500P2 | `manifest.json` du bucket stos, lu par `tools/make_replay.py` ; `docs/report.md` | non |

Exclus : nos étiquettes 846A v1 et les poids ft846a et wise05 ; tous les modèles des Chen (leur `mix28` contient
`p306b_letters`, le rendu à 41 couches de la surface w074 de Prodigle, c'est-à-dire **la surface de test
elle-même**, étiqueté à la main le 4/11 : 92 % des pixels d'encre de w074 tombent dans leur étiquette dilatée ;
HercUeNet `d671acd`, `assemble_training_segments.py`, `utils/mix6.py`) ; v8-in et ses dérivés (A-hn,
`Prodigle/pherc0306b-ink-ahn`, entraîné sur 0306B ; le v8-in des Chen en part) ; TRACE v3B ; Studio ; les traits à
la main de vincentl065 sur 846B (ni entraînement ni arrêt ; vus seulement pour juger le sens de la carte 846B).

Contacts avec 0306B hors entraînement : la règle de sens des couches a été vérifiée sur un segment 0306B de
l'équipe (CT, rendu et maillage seulement) ; le sens de reader-v3 pour le passage final s'appuie sur le contraste
rapporté par vincentl065 sur w074 (0,329 contre 0,000, avec « Reader V3 (V3_t512) », sha256 `a06d656c…`, un autre
fichier que le nôtre, `ea405417…` ; le sens repose d'abord sur la règle de convention). S3 contient déjà des
cartes de l'équipe (reader-v3 et autres) pour le segment w074 : noms de fichiers vus, aucune ouverte.
`style_A.png` de vincentl065 (dont la classe « ignorer » dépend en partie de lectures de modèles) ouvert
seulement pour compter les pixels 255. **La carte de référence 846A des Chen** (modèles mix28, qui ont vu w074)
a servi à l'arrêt (a) sur 846A (oui ou non, passé) ; aucune de ses valeurs n'entre dans l'entraînement.
L'étiquette à la main des Chen pour w074 (`dilated_inklabels/20261104000001.png` à `d671acd`) a été ouverte pour
mesurer son recouvrement avec w074 (92,4 %). Le dépôt de Prodigle cloné contient les images d'encre du prix : non
ouvertes comme images, seule une recherche de texte les a parcourues.

Recouvrement avec l'entraînement de Prodigle : distance 3D minimale, de surface à surface, entre les 818 462 pixels
étiquetés de w074_retraced et l'emprise de leurs 23 331 tuiles (5 surfaces), élargie à [−64, +128) px = 2,586 mm
(surface w052 ; 2,588 mm sur les 51 158 points de test). À [−32, +96), la fenêtre réellement lue par leur
entraînement : 2,69 mm. Sans marge : 2,93 mm, comme leur audit (2,925 mm, de toute la zone aux tuiles). L'épaisseur
que lit leur modèle de part et d'autre de la surface (environ ±0,1 mm) laisse plus de 2,3 mm. Cela ne touche que
l'origine des étiquettes : A-hn n'est pas dans la chaîne 1b. Recalculé
deux fois de façon indépendante le 16/12 (les deux donnent 2,586 mm ; l'ancien 2,594 venait d'une grille de 16 px).
La distance ne dépend presque pas du sens des lignes (2,57 à 2,58 mm sans inversion) : le sens est établi par les
contrôles d'alignement (Vérifications, premier point). Couverture : les modèles de leur image (hn4 s0 à s2) et
leurs comparaisons (self_main, hn4B) utilisent exactement ces 23 331 tuiles ; leur contrôle « decoy » (hn4_decoy,
hors de l'image) a une autre liste de 13 536 tuiles sur les mêmes 5 surfaces, non mesurée ici ; leur code met à
zéro tout CT d'entraînement à moins de 2,2 mm de la zone (non revérifié). Usage de `w074_retraced` par d'autres
pour entraîner : rôle « reference » (évaluation) dans le jeu de vincentl065, aucun modèle HF ne déclare ce jeu ;
un usage non publié ne peut pas être exclu. Pixel de w074 : 8,64 µm (rendu de Prodigle ; le « 9.362 » de
`provenance.json` est la valeur nominale du jeu, non utilisée).

## Vérifications faites le 16/12 (CT seul pour 0306B : aucune carte ni prédiction de modèle ouverte sur 0306B ; seul le contraste publié par vincentl065 lu)

- Placement des étiquettes de test : couche 10 de `layers.zarr` de vincentl065 = couche 20 du rendu de Prodigle,
  lignes inversées (identique sur les 4 blocs disponibles, corrélation 1,000 ; sans inversion −0,06 à 0,31 selon le bloc ; sur toute
  l'image, la classe « hors papyrus » tombe sur le CT nul : corrélation 0,935 contre 0,33 sans inversion) ; notre rendu du maillage de Prodigle retombe sur leur image de
  surface (pic 0,43 contre 0,07 ailleurs) et sur leur rendu à 41 couches couche par couche (r = 0,96 à 0,98, sans
  décalage entier ; contre les rendus de l'équipe, un décalage constant d'environ 0,5 px sous le pixel). Le maillage S3 du même segment est paramétré autrement : pas utilisé.
- Sens des couches : sur 8 segments de l'équipe (0814 ×2, 0009B ×2, 0343P, 0841, 0306B, 0343), la couche 0 de
  l'équipe est toujours du côté de +normale ; la normale est sortante sur les 6 autres (cosinus au centre de la
  fenêtre 0,52 à 0,98 ; moyennes sur tout le maillage +0,38 à +0,78 ; axe pris au centre du volume) ; les 2 de 0009B, un fragment sans axe, donnent +0,20 et −0,03.
  Le maillage de Prodigle a la normale rentrante (4,7 % de nœuds sortants) et sa couche 0 est à −20 voxels le long
  de cette normale, donc dehors : même convention. vincentl065 rapporte pour reader-v3 sur ce rendu un contraste de
  0,329 dans cet ordre contre 0,000 dans l'autre (`provenance.json`).
- Reproduction de reader-v3 : notre rendu + notre inférence redonnent la carte publiée par l'équipe avec r = 0,974
  (0814, 9,36 µm) et r = 0,962 (0343P, 8,64 µm) ; sur le rendu de l'équipe, r = 0,993 et 0,986. Le sens inverse
  donne r ≈ 0.
- Points de test 0306B (étiquettes, maillage et CT seulement) : 51 158 points dont 13 851 d'encre, tous entre des
  nœuds définis du maillage, aucun dont le gabarit de la normale touche un trou ; z 9037 à 9764 sur 15 898.
  CT moyen à d = 0 : 94,9 (encre) et 97,4 (fond), du papyrus des deux côtés. 24 328 pixels de fond (4,1 %) sont
  marqués « hors papyrus » dans le style A du même jeu (air ou bord) : gardés tels quels, comme le veut la règle 8.
- Étiquettes 1b reproduites à l'identique (mêmes sha256) après le durcissement du code (lecture des blocs CT avec
  reprise, erreur franche sauf bloc absent).
- Vérification indépendante en double (8 relectures, 16/12, deux par sujet) : tableau « vu par » contre les sources
  locales et en ligne (aucun maillon de l'entraînement n'a vu 0306B selon les sources publiées ; 846, 0306B, 0841
  hors des listes First Letters et Grand Prix de `prizeEligibility.json`) ; règle contre le code ; relecture ligne
  à ligne des outils ; distance à l'entraînement de Prodigle (deux calculs indépendants : 2,586 mm) ; textes (deux
  lectures, dont une hostile). Rien de bloquant. Corrections reportées ici : hash de reader-v3, sources des lignes
  timesformer et modèle 2 µm, réserves sur les maillages, mise de côté vide (amendement), reader-v3 sur 0841/1447
  rendu exécutable, sections b et c, profondeurs de v1, anneau de w074, critère de succès fixé d'avance, cas
  d'échec et de reprise, `p306b_letters` = la surface de test elle-même (recompté : 92,4 % de l'encre de w074 dans
  l'étiquette des Chen à `d671acd`), carte de référence des Chen déclarée pour l'arrêt (a). Seconde passe (deux
  relectures, code ajouté et règle finale) : rien de bloquant dans la règle ; reportés : budget (d) appliqué par
  le noyau, sha256 complets des points et du rappel vérifiés par le noyau, rendu contrôlé par `score_map_points
  --render`, relance sur manque de mémoire déclarée, reprise de l'évaluation, publication de 0306B quelle que soit
  sa classe, formulation de la lecture avec ses exceptions, ligne des Chen précisée (aucun 846B ; donneurs
  revérifiés dans `utils/mix6.py` à `d671acd`).
- Points 0841 et 1447 avec pixel de rendu : contrôle indépendant du CT lu au point contre le rendu au pixel trouvé
  (couche d = 0, ou les deux couches à ±0,5) : 0841 r = 0,991 / 0,988 / 0,991, 1447 r = 1,000 / 1,000 (nœuds
  exacts), contre 0,23 à 0,43 avec un décalage de 8 px (`handoff/checks/2026-12-16/check_rc_ct.py`, 3000 points par
  segment). Rendus CT des 5 fenêtres faits (CT seulement). Essai à blanc du noyau modifié sur CPU repassé (export,
  notation, arrêt (c), résumé ; contrôles des jeux de points testés en échec volontaire).

## b. Affirmations publiques prévues et leur source (chacune relue le jour du texte)

- « Aucun maillon de l'entraînement de 1b (poids, professeur, étiquettes, rappel) n'a vu 0306B, selon les sources
  publiées ; exceptions déclarées : la carte de référence des Chen pour l'arrêt (a), la géométrie des maillages
  846A et 846B » : tableau a, colonne source de chaque ligne (relu deux fois le 16/12, sources locales et en ligne).
- « 846, 0306B et 0841 ne sont ni éligibles First Letters ni volumes du Grand Prix 2027 ; 1447 en est un, lu
  seulement sous z 16 198 » : `prizeEligibility.json` de villa (lu en ligne le 16/12), `docs/preregistration.md`,
  `meta.json` des maillages 1447 (z ≤ 14 500).
- « Étiquettes de test : `w074_retraced` de vincentl065, à 2,586 mm au moins de l'entraînement de Prodigle » :
  `provenance.json` du jeu HF `vincentl065/herculaneum-ink-labels` ; `ez_training_tiles.npz`, `ez_zone.json` et
  `exclusion_audit_v7.py` de Prodigle ; calcul dans `handoff/checks/2026-12-16/`.
- « Notre rendu et notre inférence reproduisent la carte reader-v3 de l'équipe (r = 0,974 et 0,962) » : section
  Vérifications ; cartes de l'équipe sur S3.
- « Porter des cartes 2D en 3D a déjà échoué sur des rouleaux non vus (Lift9 v12) » : README de
  `andreBurnt/stos-9um-3d-ink`, ligne 531.
- Divulgation IA et limites (points d1 à d3) dans chaque texte.

## c. Chiffres et fichier d'où chacun est copié

- v8b 58,30 (0841), 53,72 (1447) : `macro_band_max_auc` de `results/eval_baseline/results_0841.json`
  et `results/eval_baseline/results_846A_846B_1447.json` ; mêmes valeurs dans `V8B_REF` de `kaggle/train_1b.py`.
  57,57 (846B) : chiffre de v1, plus utilisé (846B est de l'entraînement dans 1b).
- Écarts ft846a et wise05 contre v8b : `results/bootstrap/*_vs_v8b.json`.
- Étiquettes 1b (traits, points, tuiles, sha256) : `labels/PHerc0846_r3/*_tiles.json`, `*.provenance.json`, parquets.
- Points 0306B (51 158, 13 851 d'encre, z 9037 à 9764) : sortie de `tools/make_eval_points.py 0306b-w074`,
  recomptée par une relecture.
- Distance à Prodigle (2,586 ; 2,69 ; 2,93 ; 2,571 sans inversion) : `handoff/checks/2026-12-16/overlap-independent/
  overlap_result.json` ; second calcul sur les points de test (2,5878) : `subsample_out.txt` ; contrôles de
  placement : `rowflip_result.json` (−0,06 à 0,31 sans inversion) et `labelct_out.txt` (0,935 contre 0,334) du
  même dossier.
- Points 0841 et 1447 avec pixel de rendu (correspondance, fenêtres, 66 points sans gabarit) : sortie de
  `make_eval_points.py 0841-rc` et `1447-rc`, recopiée dans la règle 1 et la règle 8 ; sens des maillages :
  `handoff/checks/2026-12-16/orient_window.py`.
- Arrêt (a) (r = 0,706 et 0,572) : `handoff/checks/2026-12-16/cmp_ref846a.py` sur nos cartes (gardées hors dépôt).
- Lift9 v12 (−2,58 [−4,37 ; −0,72] ; −0,38) : README de Lift9, ligne 531.
- Profondeurs v1 : `labels/PHerc0846A_prizesheet/depth_tiles.json` ; essai de la règle commitée : sorties
  `*_tiles.json` de l'essai (hors dépôt), recomptées par une relecture.

## d. Ce qui peut rendre le résultat faux ou trompeur

1. Les étiquettes de w074 suivent l'image du prix (TRACE v3B × A-hn), et A-hn a appris d'étiquettes machine qui
   moyennent v8-in, reader-v3, reader-v2 et TRACE v3B ailleurs sur 0306B : elles favorisent les modèles proches de
   reader-v3, et 1b apprend de reader-v3. Un gain sur 0306B peut en venir en partie. Parade : reader-v3 noté sur les
   mêmes points, lecture « se rapproche de son professeur », jamais « preuve indépendante ».
2. Le fond de w074 est un anneau autour des traits (distance au trait le plus proche : médiane 0,29 mm, 95 % sous
   0,53 mm, au plus 0,73 mm ; mesuré sur `origin_label.png`) : le test mesure la netteté des bords, pas les fausses
   alarmes loin du texte. Une seule ligne de texte étiquetée (3,6 mm de haut), donc intervalle large. Déclaré dans
   tout texte public.
3. Fuite ou mauvais placement : vérifiés ci-dessus (tableau, distance à l'entraînement de Prodigle, placement par le
   CT seul). Reste possible : une erreur dans notre code d'évaluation ; parade : v8b doit retrouver sur 0841 et 1447
   ses chiffres de v1 (58,30 et 53,72, `results/eval_baseline/`) à 0,20 près avant toute lecture du chiffre 0306B.
   Ce contrôle couvre `eval_points.py` et l'environnement Kaggle, pas le code propre à 0306B ; celui-ci est couvert
   par le placement vérifié par le CT, les points reconstruits à l'identique (deux fois), et `score_map_points.py`
   et `gap_share.py` testés sur des données synthétiques.

## Journal des essais

- 16/12, essai 1 de l'idée 1 (étiquettes reader-v3 de l'équipe sur 0814, 0009B et 0343P, à la profondeur mesurée
  dans le CT) : arrêté avant tout entraînement, 0 h de GPU.
  - Profondeur : profil moyen « encre − fond sur papyrus » le long de la normale (orientée vers l'extérieur),
    d = −10…+10 voxels. PHerc0814, 4 segments, 20 tuiles : pic +3,4 niveaux de gris à d = +4, minimum −9,8 à
    d = −7 ; PHerc0009B, 4 segments, 22 tuiles : pic +5,0 à d = +3 et +4,4 à d = −7. Le profil oscille avec
    l'écart entre feuilles ; le pic par tuile se disperse de −10 à +10. Pas de profondeur d'encre fiable à 9 µm
    sur ces rouleaux (sur 846A : +7,5 à d = 0…+1). PHerc0343P : non mesuré (points
    posés sur des nœuds invalides du maillage, d'où une boîte de lecture énorme ; corrigé depuis).
  - Données : les cartes reader-v3 de l'équipe sur des rouleaux permis n'existent que sur 0814 (12 segments),
    0009B (18), 0343P (8), déjà appris par v8b via de meilleures cartes à 2 µm, plus 1 segment sur 0211 et 1 sur 0343.
  - Conclusion : l'élève n'apprendrait presque rien de neuf. Idée 1 abandonnée sous cette forme.
- 16/12, préparation de 1b (sans GPU) : outils `render_surface_volume.py`, `mesh_orientation.py` ; reproduction de
  reader-v3 et règle de sens des couches (ci-dessus).
- 16/12, cartes du professeur (CPU, 11:02 à 11:40) : rendus 846A 28 × 2180 × 5460 et 846B 28 × 1980 × 3248, reader-v3
  dans les deux sens. Arrêt (a) : sur 846A, la carte directe recoupe la carte de référence des Chen (panneau du haut
  de `docs/figures/PHerc0846A_prizesheet.jpg`, ramené à 1000 × 398 px) avec r = 0,706 (sens inverse : 0,572), pic au
  décalage 0 ; les « O » de la ligne 2 et les traits des lignes 1 et 3 tombent à leur place, plus flous. Mais la
  partie droite (colonnes ≥ 4250) a moins de 1 % de carte ≥ 160 sur chaque tuile, alors que la référence y montre
  3 lignes. Sur 846B, la carte directe montre des lignes de texte (celles déjà tracées par vincentl065), la carte
  inverse non (5,7 % contre 0,65 % de pixels ≥ 160 ; r direct/inverse 0,395).
- 16/12, étiquettes selon la règle commitée (`8ef97ac`), essai sans GPU : 846A colonnes < 4100 : 15 tuiles, 8 gardées
  (pic ≥ 3), profondeurs +3, −3, +3, −3, −2, −3, +2, −4 ; 30 traits d'encre (1 118 points), 226 sans encre. 846A
  mis de côté : 0 tuile (encre < 1 %). 846B < 2586 : 6 tuiles, 4 gardées, profondeurs +3, −1, −3, +4 ; 9 traits
  d'encre (320 points). 846B mis de côté (colonnes ≥ 2736, une tuile de large, et non ≥ 85 % = 2761 comme écrit
  dans `8ef97ac`) : 2 tuiles, 5 traits d'encre. Diagnostic (profils bruts, sans le
  filtre papyrus, d = −6…+6) : le pic du CT sous l'encre du professeur va de d = −5 à +2 selon la tuile, filtre ou
  pas ; le CT ne donne pas de profondeur stable pour cette carte. (v1, avec la carte des Chen, n'était pas plus
  stable par tuile : pic de −3,0 à +1,8 sur les 12 tuiles mesurées, 6 autres à 0,6 par défaut,
  `labels/PHerc0846A_prizesheet/depth_tiles.json` ; seul le profil d'ensemble était net, +7,5 à d = 0…+1.) Les
  règles 3, 4 et 6 ne tenaient donc pas ; l'arrêt (b) passait (8 tuiles sur 15, 4 sur 6) mais ne voyait pas cette
  instabilité : amendement (en tête de fichier).
- 16/12, étiquettes amendées (d = 0, segments d'encre) : 846A 14 tuiles sur 16, 442 traits d'encre (10 013 points),
  396 sans encre (10 566) ; 846B 8 tuiles sur 9, 209 traits d'encre (4 682 points), 335 sans encre (9 411). Pour
  comparaison, v1 : 936 traits, 25 568 points.
- 16/12, noyau préparé (sans GPU) : `jonathan8520/encre3d-train-1b`, `REPO_COMMIT` = `d348dc4` ; étiquettes 1b et
  outils lus sur GitHub à ce commit identiques aux fichiers locaux (sha256 de 8 fichiers). Essai à blanc sur CPU
  du même code (sous-ensembles de points, contrôle des sha256 coupé, sans 0306B) : export, notation, arrêt (c) et
  résumé passent, sha256 des points écrits dans `summary.json`. Non lancé : attend le feu vert de Jonathan.
- 16/12, lancement (accord de Jonathan, qui accepte les deux exceptions déclarées) : jeu privé
  `jonathan8520/encre3d-0306b-points` envoyé à 14:56 UTC (sha256 relu après envoi : `40793e5d…` ; sha256 de
  `pts_0841.npz` et `pts_1447.npz` du jeu `encre3d-eval-points` relus : identiques aux valeurs fixées) ; noyau
  `jonathan8520/encre3d-train-1b` version 1 poussé à 14:56 UTC, script identique à `kaggle/train_1b.py` de
  `d348dc4` avec `REPO_COMMIT` = `d348dc4638332679510b1490468c763e540bf65c`, réglages par défaut.
- 16/12, résultat du noyau (fini vers 21:45 UTC ; sorties dans `results/train_1b/`) : entraînement 22 825 s
  (1500 mises à jour, 4 parts, sans manque de mémoire), 407,8 min en tout. Jeux de points et rappel vérifiés par
  sha256 (`pts_checked: true`). v8b retrouve 58,30 (0841) et 53,72 (1447). Élève u1500 : 56,53 et 52,40 ; écarts
  −1,8 [−5,8 ; +2,0] et −1,3 [−3,2 ; +0,5] (`compare_models`, `reader_v3_secondary/*_student_vs_v8b.json`) ;
  moyenne −1,55 et deux écarts < −1,00 : **arrêt (c), 0306B non utilisé** (aucun modèle lancé dessus pour 1b ;
  cet élève ne le sera jamais). reader-v3 sur 0841 et 1447 (règle 8, après le noyau, CPU, `run_secondary_r3.sh`) :
  AUC 85,44 et 81,46 sur les mêmes points (1447 : 443 226 points notés, 66 sans gabarit) ; écart reader-v3 − v8b
  +27,1 [+22,5 ; +31,6] et +27,7 [+25,7 ; +29,7] ; part comblée par l'élève −0,07 [−0,23 ; +0,07] et
  −0,05 [−0,12 ; +0,02] (`*_gap_share.json`).
- 16/12 soir, contrôles de reader-v3 sur 0841 et 1447 (hors règle, après coup ; `handoff/checks/2026-12-16/
  r3_secondary/`), chacun fait deux fois (un sous-agent, puis moi avec mon propre code) :
  - Aucun bug : AUC refaites à 10⁻³ près ; la note de chaque point = la carte à son pixel (100 % des points) ;
    tailles des cartes, fenêtres et rendus concordantes ; carte retournée : 47 à 63.
  - Ordre de grandeur confirmé par l'auteur de reader-v3 (`DomRusso2/reader-v3`, `results/suite_reader-v3.json`,
    lu le 16/12) : 84,8 (0841) et 80,7 (1447) avec ses propres rendus. La PR #2877 donne 0,875 sur ces 60 213 points
    (lu par le sous-agent seulement).
  - Carte décalée : 32 px (environ 0,3 mm) garde 75 à 78 ; 128 px dans 8 directions : 0841 moyenne 48,7 (45,9 à
    53,5), 1447 moyenne 52,1 (47,0 à 62,1 ; 62,1 seulement le long des lignes) (`shift128.txt`).
  - Fond proche de l'encre seulement (points sans encre à ≤ 8 px d'un point d'encre sur 0841, ≤ 4 px sur 1447 ;
    `localneg_out.txt`) : v8b / élève / reader-v3 = 55,0 / 57,2 / 71,6 (0841) et 52,6 / 52,2 / 64,6 (1447).
    reader-v3 garde donc +17 et +12 points sur v8b contre le fond voisin de l'encre ; environ 39 % (0841) et 57 % (1447) de son
    avance totale vient du fond loin du texte. Sur une bande de 8 px de part et d'autre des bords : 56 à 58, bords
    flous (sous-agent, puis `local_extra_out.txt`).
  - Origine des étiquettes (sous-agents, sources dans `audit_workflow_result.json`) : 0841 = étiquettes de l'équipe
    dessinées sur un rendu du scan à 2,4 µm, méthode documentée « un modèle prédit, un humain marque les traits
    visibles, on réentraîne » (modèles de surface 2,4 µm de l'équipe, pas reader-v3) ; 1447 = « refined ink labels »
    de Youssef Nader, traits au pinceau d'environ 0,6 mm, sans doute guidés par son modèle 2D v8-in (inférence, non
    écrit dans la source). Aucune ne vient de reader-v3, qui n'a pas été entraîné sur 0841 ni 1447 (point de
    contrôle, manifestes, fiches) ; son auteur a seulement évalué ses versions dessus. Ces étiquettes favorisent
    les lecteurs 2D de surface par leur style, sans fuite connue.
  - Réserves : reader-v3 lit 28 à 31 couches (±13,5 à ±15 voxels), les modèles 3D ±4 voxels ; segment 0841
    `20260221022814` : meilleur score de reader-v3 avec un décalage de +20 lignes (étiquettes sans doute décalées
    d'environ 20 px sur ce segment ; vu par le sous-agent seulement, cela baisse reader-v3, ne le gonfle pas).
- Bilan 1b : l'élève 3D ne se rapproche pas de son professeur sur les deux rouleaux de contrôle (part comblée
  −0,07 et −0,05). Sur ces étiquettes humaines, le lecteur 2D reader-v3 dépasse de loin les modèles 3D (+27 points,
  +12 à +17 contre le fond voisin de l'encre). Nous n'avons lancé aucun modèle sur 0306B w074 : il reste notre
  test mis de côté (seuls CT, maillages, rendus CT et images d'étiquettes ouverts ; un contraste publié lu).
- Précédent à connaître : Lift9 a essayé de porter en 3D des cartes 2,5D (`ink_9um`, noyau gaussien en profondeur ;
  son `v12`, README de Lift9). Sur des rouleaux non vus, c'était un échec : 0841 −2,58 [−4,37 ; −0,72] point contre
  v8b, 1447 −0,38 contre v11a. Notre v1 (carte
  2D des Chen sur 846A) : +7,9 sur 846B, rien de net ailleurs. D'où l'arrêt (c) sur 0841 et 1447 avant 0306B.
- 22/12 : formulation corrigée à la demande de Jonathan, sans effet sur la règle ni les résultats : « 0306B n'a aucun
  scan à 2 µm » devient « les données ouvertes n'ont aucun scan de PHerc0306B à 2 µm (seulement des volumes à 8,64 µm) ». Vérifié le même jour en
  listant seulement `PHerc0306B/volumes/` sur le S3 public : deux volumes, tous deux à 8,64 µm,
  `20250521133212-8.640um-1.2m-116keV-masked.zarr` (celui de nos tests) et
  `20261202112005-8.640um-1.2m-116keV-vctomo-pag1000-masked.zarr` (nouvelle reconstruction), plus une copie compressée
  (`…vcd3d.zarr`) de chacun.
