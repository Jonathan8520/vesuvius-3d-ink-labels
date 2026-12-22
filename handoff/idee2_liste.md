# Idée 2 : lecteur adapté aux ponts, liste de contrôle, règle de décision, journal (17/12/2026)

Décision de Jonathan du 17/12 (citée dans `RULES.md`) : affiner reader-v3 (modèle 2D) sur les images qu'un pont sans
maillage fabrique à l'intérieur d'un cube 256³, avec un bras témoin apparié, et en annexe l'épaisseur de tranche à
déclarer au jury. Test unique : PHerc0306B w074, noté une seule fois à la fin. Les ponts publics notés sur 0306B ne
sont que des points de comparaison ; le pont de Grudgeboy est hors du résultat principal ; le pont qui fabrique les
images d'entraînement n'utilise aucun modèle ayant vu 0306B. Plus de modèle 3D natif appris sur un seul rouleau.

Correspondance des numéros : idée 2 du projet = ton idée 1 du 16/12 (lecteur adapté) ; ton idée 2 (ponts publics)
est gardée seulement comme points de comparaison (règle 7) ; idée 3 = ton idée 3 (épaisseur, annexe, règle 8).

**État : brouillon commité le 17/12, avant la fin de (R) et avant tout compte de (b).** Les seuils de (R), du
contrôle fp16, de (b) et des contrôles de l'outil sont figés par ce commit ; le feu vert de Jonathan fige le reste.
Toute modification ultérieure est un amendement daté, avec sa raison, écrit avant de lire le résultat qu'il touche.
**Feu vert de Jonathan le 17/12** pour cette liste et trois choix (témoin apparié, barrière sur 0841 et 1447 avant
0306B, développement sur CPU), avec un ajout fait avant tout résultat : l'écart adapté − argus-v3 est publié comme
résultat secondaire déclaré (règles 6, 7 et 10). Amendement du 17/12 (troisième relecture), avant tout
résultat (ni (R) ni (b) connus) : précisions des règles 1 à 10, repli fixé d'avance pour le seuil (i), sections a à c.

## Règle de décision

1. **Pont (fixé).** `ericnyt/vesuvius-3d-recto-stos` au commit `c322b77` (MIT), code inchangé. Nos outils appellent
   directement `bridge_distill_3d.infer_multiaxis_poisson_crop_bridge_3d`, comme le script PR #2877 d'ericnyt :
   cubes 256³, pas 192, grille globale, feuilletage de Poisson tous les 4 voxels (`--stock-foliation-step 4.0` du
   banc), axes `auto`, suppression des non-maxima r = 1,5 (défaut), une seule profondeur (`depth_offsets = 0`, le
   réglage du 0,8117), lots de 16 feuilles. Deux seuls changements, par enveloppe : `tta_flips=True` partout où le pont
   lit, (R), dev et 0306B (le pont l'active seul sur CUDA et pas sur CPU ; le 0,8117 a été fait sur GPU, donc avec ;
   l'enregistreur de la règle 4 tourne sans TTA, qui ne change pas les tranches) et, sur T4 seulement, l'autocast
   bf16 remplacé par fp16 (le T4 n'a pas de bf16). Jamais de modèle 3D : `stos_models=None` (vérifié par assert),
   `load_frozen_3d_ink_checkpoint` jamais appelé, lanceur colab jamais utilisé (il charge seul
   `checkpoints/stos-9um-v2-ensemble.json` ou `stos-9um-v1.pt`) ; ni carte de surface (`surface_m7_prob_dhw=None`)
   ni table de CT (`cdf_lut_256=None`). Jamais `infer_crop_bridge_3d` ni `stream_bridge_volume_z_roi` (autres
   défauts). Poids vérifiés par sha256 avant tout chargement par notre outil (identifiant ou chemin local ; (R) a chargé
   argus-v3 par son identifiant depuis le cache du banc, et le sha256 de ce fichier a été vérifié pendant (R) ; tout
   second essai le vérifie avant le lancement) : argus-v3
   `2d887d2bffaadcefae1507bea269e04e1e79c47a6320cce6071d701b4089bbe3` (`ruiconte/argus-v3`, révision `dc8eaad`,
   inchangée depuis le 17-18/11, donc le fichier du 0,8117 du 13/12) ; reader-v3
   `ea405417450abd8ace1b8ff79ebce3adb646c5e48ab95da46844d77efe984d8a` (révision `aee1d64`).
2. **Ombilics (CT seul).** Estimateur d'ericnyt (`UmbilicusCurve.estimate_from_volume_l3` : centre médian du premier
   plan sur 9 coupes basse résolution), réécrit dans `handoff/checks/2026-12-17/estimate_umbilicus_zmax.py` pour
   s'arrêter sous une limite en z (blocs entiers). Il redonne exactement les fichiers d'ericnyt pour 0841, 0139 et
   0009B (écart 0,0 voxel). Fichiers (`handoff/checks/2026-12-17/umbilicus/`) : 0841 = fichier d'ericnyt (identique
   au nôtre) ; **1447 = notre estimation au niveau 3, z < 16 198 seulement** (`PHerc1447__20250521151220__zlt16198_L3.json`,
   aucun bloc lu au-dessus de z 14 336 ; la version niveau 5 n'est pas utilisée) ;
   le fichier d'ericnyt n'est pas utilisé : 3 de ses 9 coupes sont dans le tiers réservé (z 17 232, 19 792, 22 352).
   **0306B = notre estimation sur le CT seul** (niveau 5, 9 coupes, aucune sortie de modèle). Rouleaux
   d'entraînement : nos estimations (0139 et 0009B identiques à celles d'ericnyt). Écart entre notre 1447 et celui
   d'ericnyt aux z des points (11 103 à 14 488) : 109 à 189 voxels sur le centre (plan yx, interpolation linéaire du
   pont), axe du rouleau différent de 1,4 à 4,9° ; les nœuds de w058 et w060 sont à 458 à 1 684 voxels du centre (1er
   au 99e centile, médiane 1 094), direction radiale changée de 4,5° en médiane, 15,7° au 99e centile, 35,1° au plus
   (`compare_umbilicus_1447.py`, sortie `umbilicus/compare_1447.txt`). L'ombilic fixe le sens des
   normales (recto) et l'axe du rouleau, donc l'orientation des feuilles et le choix des axes de feuilletage. L'ombilic
   est toujours passé en fichier : ne sont jamais appelés `estimate_from_volume_l3`,
   `load_pherc1447_public_eval_segments`, `harvest_teacher_distill_cubes`, ni aucun script de `colab_jobs` (ils
   estimeraient l'ombilic de 1447 jusqu'à z ≈ 22 352).
   **Contrôle de sens (CT et maillages seulement, avant (c) pour 0841 et 1447, avant le passage final pour 0306B) :**
   sur les nœuds définis des maillages de test dans leurs fenêtres (0841 : 3 segments ; 1447 : w058, w060 ; 0306B :
   maillage de Prodigle), la direction vers notre axe doit concorder avec la normale rentrante pour au moins 90 % des nœuds
   (normale rentrante = côté opposé à la couche 0 des rendus de 1b, règle 1 de 1b, pour chaque maillage). Échec : arrêt avant l'étape concernée, compte rendu à Jonathan.
3. **Contrôle de reproduction (R), sur CPU.** Script d'ericnyt `scripts/run_pr2877_exact_benchmark.py` inchangé, via
   `handoff/checks/2026-12-17/run_pr2877_tta.py` (`TTA=1`), `--reader-models argus-v3 --stock-foliation-step 4.0
   --depth-offsets=0 --device cpu`, fp32. La moyenne des 3 segments de 0841 (AUC band-max, 60 213 points) doit
   tomber dans **0,8117 ± 0,0100**. Une correction ne peut toucher que notre enveloppe ou l'environnement, jamais les
   réglages de la règle 1 ; elle est datée et commitée, puis un second essai. Si le chiffre publié n'est pas
   reproductible avec le code de `c322b77` : arrêt de l'idée 2, compte rendu à Jonathan avec notre chiffre ; aucun
   réglage n'est changé pour retrouver 0,8117. **Contrôle fp16 (après le feu vert, sur T4) :** segment
   `20260221022814`, AUC band-max de chaque bras qui ira sur 0306B en fp16, comparée à sa valeur CPU fp32 de dev ;
   |écart| ≤ 0,005 pour chacun, sinon 0306B passe entièrement sur CPU.
4. **Données d'entraînement (CPU, aucune nouvelle étiquette).**
   - Rouleaux : les 70 segments de `domenicor046/reader-v2-labels` (0139 ×20, 0500P2 ×18, 0009B ×14, 0814 ×8,
     0343P ×6, 0172 ×4), sur leurs scans natifs (0139 `20250728140407`, 0500P2 `20250820143440`, 0009B
     `20250521125136`, 0814 `20250804134230`, 0343P `20250521134555`, 0172 `20241024131838`). Aucun n'est dans les
     listes Grand Prix 2027 ni First Letters (`prizeEligibility.json` de villa `3f7e0de`, lu le 17/12) ; aucun
     n'est 0306B, 0841 ou 1447.
   - Maillage de chaque segment : dossier pris dans `surface_volume_s3` du manifeste (la colonne `segment` est
     tronquée), fichier `<horodatage>-on-<scan>-<µm>.tifxyz` sans `-t2`. Contrôle : taille de la grille / échelle =
     taille du canevas du manifeste, sinon le segment est retiré.
   - Position 3D d'un pixel du canevas : point du maillage + ((n − 1)/2 − label_z) × n̂, n = nombre de couches du
     canevas, label_z = n // 2 (−0,5 voxel pour 28 couches, 0 pour un nombre impair). n̂ = normale de l'équipe :
     produit vectoriel zyx d/dligne × d/dcolonne du tifxyz, orientée vers le côté de la couche 0 de son volume
     (convention vérifiée en 1b sur 8 segments), qu'elle soit sortante ou non ; ce côté est choisi par segment comme
     celui des deux signes qui donne la meilleure corrélation entre notre CT et les couches 0 et n − 1 du volume de
     l'équipe, sur un échantillon de pixels du canevas, et noté au journal.
   - Cubes candidats : cubes du treillis global (256³, pas 192, celui de l'évaluation) dont la partie centrale 192³
     contient au moins 5 000 pixels supervisés d'un même segment, dont au moins 1 % d'encre ; chaque cube est
     rattaché au segment qui y a le plus de pixels supervisés et n'apparaît qu'une fois.
   - Contrôles par cube, sur tous les candidats avant le tirage : (i) CT lu par nous (trilinéaire) à la position de la
     couche label_z, comparé à la couche label_z du volume de surface de l'équipe sur les pixels supervisés :
     r ≥ 0,98 ; (ii) sens : la couche 0 des tranches du pont (côté −normale du pont, la normale du pont visant
     l'ombilic) et la couche 0 de l'équipe (côté +n̂) sont du même côté de la feuille pour au moins 90 % des pixels
     de feuille étiquetés. Cube retiré sinon ; retraits comptés par
     rouleau (0009B, 0343P et 0500P2, fragments, signalés à part). Le seuil (i) est d'abord essayé, avant l'export, sur un segment
     par rouleau, sur tous les pixels valides du maillage (sans étiquette ni masque). Repli fixé d'avance : si
     r ≥ 0,98 retire plus de la moitié des cubes d'un rouleau, le seuil devient 0,95 pour tous les rouleaux, une
     seule fois, noté au journal. Aucun autre changement.
   - Tirage : par rouleau, candidats gardés triés par (segment, z, y, x), permutés par
     `numpy.random.default_rng(0)`, pris dans cet ordre tant que leur segment a moins de 4 cubes, jusqu'à 25 par
     rouleau (0172 : 16 au plus ; 0343P : 24 au plus), sans remise. La liste des cubes est commitée avant le feu vert.
   - Images : le pont tourne sur chaque cube (règle 1, ombilic de la règle 2) avec un « lecteur » enregistreur :
     `nn.Module` avec `input_depth = 17` et `total_stride = 32` (comme reader-v3, sinon le bourrage diffère), appelé
     avec `tta_flips=False` (la TTA ne change que la lecture, pas les tranches), qui garde exactement ce que le pont
     donne à lire (17 couches normalisées MAD, bourrage compris) et rend une sortie nulle. La position 3D de chaque
     pixel (`pts_hw3`, `valid_hw`) est prise par un crochet sur `score_foliation_leaves_batched_25d`, sans changer
     aucun calcul. Contrôle avant tout GPU, sur 2 cubes : reader-v3 appliqué aux tranches enregistrées redonne, à 1e-5
     près, les logits de feuille (`l_leaves`) du pont lancé avec reader-v3 et `tta_flips=False`. Crochet posé sur le
     nom importé dans `bridge_distill_3d` ; `pts_hw3` est en coordonnées du cube (origine ajoutée). Échec : cause,
     correction datée, second essai ; deux échecs : arrêt avant (b).
   - Étiquettes reprojetées : chaque pixel valide de feuille reçoit l'étiquette du pixel de canevas le plus proche en
     3D, parmi les canevas de tous les segments de reader-v2-labels présents dans le cube, s'il est à 1,5 voxel au
     plus ; encre si l'étiquette vaut 255, pas d'encre si le pixel est supervisé sans encre ; ignoré sinon (non
     supervisé, trop loin, ce qui couvre les autres spires, ou deux canevas en désaccord).
   - Tuiles du pont : une tuile de 256 px par feuille enregistrée, centrée sur le barycentre de ses pixels étiquetés
     (bourrage par réflexion si la feuille est plus petite), gardée si elle a au moins 2 000 pixels étiquetés.
   - **Arrêt (b), contrôle de quantité fixé avant de voir les comptes :** au moins 100 cubes gardés sur au moins
     5 rouleaux, au moins 10⁵ pixels d'encre et 10⁵ pixels sans encre dans les tuiles du pont. Sinon arrêt avant tout
     GPU. Seules les tuiles retenues sont stockées (taille au journal).
5. **Entraînement (GPU T4, après le feu vert de Jonathan).**
   - Départ : reader-v3 (sha256 ci-dessus), architecture `Local3DStem2DUNet` du chargeur d'ericnyt (celle que le pont
     lit). Boucle écrite par nous (`kaggle/train_idee2.py`, à écrire ; le `train.py` de villa ne lit pas
     directement les tranches du pont), testée sur CPU avant : à taux nul, sortie identique à reader-v3 (1e-6).
   - Recette fixée : perte BCE (lissage 0,5) plus Dice (sans lissage) comme reader-v3, calculées seulement sur les
     pixels étiquetés ; fp16 mixte ; SGD, élan 0,99, Nesterov (défauts de villa `3f7e0de`), décroissance des poids
     3e-5, coupure du gradient à 1,0 ; 200 pas de montée puis cosinus jusqu'à 0. Réglages repris d'argus-v3 (affinage
     public de reader-v3, meilleur lecteur dans le pont sur le banc interne d'ericnyt : 0,7115 contre 0,6875 pour
     reader-v3) : tuiles 256 px, lot 8, taux 2,5e-4 (celui de 2 de ses 4 affinages ; les 2 autres à 5e-4). Choix à
     nous, fixés d'avance : **3000 pas** (argus-v3 : 12 000 par affinage, puis moyenne de 4), seul le dernier pas est
     gardé, graine 42, un seul affinage par bras, sans moyenne de poids ni EMA.
   - Augmentations, identiques dans les deux bras (mêmes tirages) : rotations de 90° et retournement dans le plan,
     gain ×[0,9 ; 1,1] et décalage [−0,1 ; +0,1] d'intensité ; jamais d'inversion de l'ordre des couches.
   - **Lecteur adapté** : lot = 4 tuiles du pont + 4 tuiles de rappel. Rappel = rendus de maillage des 70 segments
     (volumes de surface de l'équipe) : rouleau tiré au hasard uniforme parmi les 6, puis segment, puis position avec
     au moins 10 % de pixels supervisés ; 17 couches centrées sur label_z, décalées au hasard de −2 à +2 (comme
     reader-v3) ; normalisation MAD p1-p99 par tuile (notre choix ; reader-v3 utilise `robust_mad` p1-p99, portée
     non vérifiée).
   - **Témoin apparié** (rendus de maillage seulement) : même plan de lots, même graine, mêmes tuiles de rappel dans
     le même ordre ; dans chaque lot, chaque tuile du pont est remplacée par la tuile de 256 px du volume de surface de
     l'équipe qui porte les mêmes pixels étiquetés (centrée sur le barycentre, dans le canevas du segment majoritaire,
     des pixels de canevas qui ont étiqueté la tuile du pont ; 17 couches centrées sur label_z, sans décalage ;
     normalisation par tuile ; supervision limitée à ces mêmes pixels, mêmes valeurs). Ainsi adapté − témoin
     diffère surtout par l'image (pont contre maillage), à régions et rappel égaux et à étiquettes presque égales :
     seuls les pixels du canevas majoritaire qui tombent dans la tuile du témoin sont supervisés. Les nombres de pixels
     étiquetés et d'encre vus par chaque bras sont publiés.
   - Tuiles du pont dans les lots : liste de toutes les tuiles gardées, triée par (rouleau, segment, cube, feuille),
     mélangée par `numpy.random.default_rng(42)`, parcourue dans l'ordre à 4 par lot, remélangée avec le même
     générateur à chaque fin de liste ; pas d'équilibrage par rouleau ni par cube. Le témoin suit le même ordre.
   - Listes de tuiles et ordre des lots (augmentations comprises) écrits en fichiers ; sha256 au journal, vérifiés
     par le noyau avant le premier pas. Poids sauvés en `{"model": état, "config": config de reader-v3}`, sans autre
     clé (le chargeur d'ericnyt prend `ema_model` avant `model`). Après chaque entraînement : sha256 du fichier au
     journal ; le fichier rechargé par le chargeur d'ericnyt est identique aux poids en mémoire et donne une sortie
     différente de reader-v3 sur une feuille fixe.
   - Échec d'un entraînement : plantage, perte non finie 100 pas de suite, ou poids non finis à la fin ; relance une
     fois à l'identique ; manque de mémoire : lot coupé en parts (même lot effectif). Lecteur adapté en échec deux
     fois : arrêt, 0306B non utilisé. Témoin seul en échec deux fois : (c) s'applique au lecteur adapté et, sur
     0306B, la lecture « adaptation aux ponts » est exclue. Aucun point intermédiaire n'est jamais noté.
6. **Développement, déjà regardés (barrière (c)).** PHerc0841 (banc PR #2877, `pts_0841.npz`, 60 213 points, sha256
   `ab065ff1…`) et PHerc1447 w058 et w060 (`pts_1447.npz`, 443 292 points, z ≤ 14 488, sha256 `7081a02a…`). Bras :
   pont + reader-v3 figé, pont + lecteur adapté, pont + témoin, pont + argus-v3 (secondaire, ajout de Jonathan). Outil : `tools/eval_bridge_points.py` (cubes et
   mélange du script d'ericnyt). Il écrit pour chaque bras un fichier au format de `compare_models.py` : `logits` =
   9 lignes, décalages −4 à +4 dans l'ordre (ligne 4 = décalage 0), plus `ok`, `label`, `group`, `zyx` ; le profil
   −10 à +10 va sous la clé `profile`. Il refuse de tourner sans `--zmax` (16 198 pour 1447, hauteur du volume sinon),
   journalise la fin du dernier bloc lu en z et s'arrête avant toute lecture si elle dépasse `--zmax` ; ce chiffre
   est recopié en section c. Mesure : AUC band-max, moyenne macro sur les segments. Écarts : `compare_models.py figé.npz
   adapté.npz` (B − A = adapté − figé), blocs 64³, 2000 tirages, graine 0, ×100, non arrondi.
   **On passe à 0306B seulement si (écart 0841 + écart 1447)/2 ≥ +0,50 et chaque écart ≥ −1,00.** Sinon arrêt,
   0306B n'est pas utilisé et ces lecteurs ne le seront jamais.
   - Contrôles de l'outil, avant (c) : (1) les points de `pts_0841.npz` sont ceux du script d'ericnyt
     (`prepare_pr2877_pooled_queries` sur son cache) : même ordre, |Δzyx| ≤ 0,01 voxel au décalage 0, étiquettes et
     groupes identiques, |n·n'| ≥ 0,999 (signe noté pour l'idée 3) ; échec : les points d'ericnyt servent pour 0841,
     noté au journal. (2) Sur 3 cubes de 0841 et 3 de 1447, la carte `prob_dhw` de l'outil (argus-v3, CPU,
     `tta_flips=True`, même nombre de fils, option `--dump-cubes`) est identique, à 1e-6 près, à celle d'un appel
     direct de `infer_multiaxis_poisson_crop_bridge_3d` avec exactement les arguments de `_infer_stock` (l. 915 à 927
     du script d'ericnyt), plus `tta_flips=True` comme dans `run_pr2877_tta.py`, avec l'ombilic et la taille de
     voxel du jeu. (3) reader-v3 chargé depuis le fichier local
     donne la même carte que reader-v3 de la liste blanche sur 1 cube. Échec : cause, correction datée, second
     essai ; deux échecs : arrêt avant (c).
   - Aussi calculés et publiés, sans effet sur la barrière : adapté − témoin ; **adapté − argus-v3**
     (`compare_models.py argus.npz adapté.npz`, mêmes réglages, résultat secondaire déclaré, voir règle 7) ; les mêmes écarts avec des blocs 192³
     (`--block 192`, car le pont normalise et feuillette par cube) ; fond proche de l'encre (points sans encre à
     ≤ 8 px d'un point d'encre sur 0841, ≤ 4 px sur 1447, comme l'audit 1b) ; les trois lecteurs sur les rendus de
     maillage (rendus et commande de `run_secondary_r3.sh`, `pts_0841_rc.npz`, `pts_1447_rc.npz`).
   - Plantage d'une évaluation : relancée une fois à l'identique (mêmes poids, mêmes points) ; aucune sortie partielle
     ouverte avant la fin de tous les bras ; deux plantages : arrêt, publié avec la cause.
7. **Passage final unique sur 0306B w074** (si (c) le permet, et après le contrôle de sens de la règle 2) : points
   `encre3d-0306b-points` (51 158 points dont 13 851 d'encre, sha256 `40793e5d…`, vérifié avant), scan
   `20250521133212-8.640um`, ombilic de la règle 2.
   - **Liste fermée des bras, dans cet ordre :** (1) pont + reader-v3 figé ; (2) pont + lecteur adapté ; (3) pont +
     témoin ; (4) reader-v3 2D sur le rendu à 31 couches du maillage de Prodigle (plafond, règle 1 de 1b, noté au
     pixel, pas en band-max) ; (5) pont + argus-v3 ; (6) pont de yuichi916 `3c3020c` ; (7) pont d'AmfixXx `3dfb434` ;
     (8) pont de Grudgeboy `1d6c2bb`, à part, déclaré (son modèle de surface a vu 0306B). Tous tournent dans un seul
     passage ; aucune sortie 0306B n'est ouverte avant la fin du dernier bras. Si le budget ou le temps ne couvre pas
     toute la liste, elle est coupée avant le lancement (coupure notée au journal) en retirant, dans cet ordre, les
     bras 8, 7, 6 puis 4 ; **les bras 1, 2, 3 et 5 ne sont jamais coupés** ; aucun bras n'est ajouté ensuite. Tout ce qui a tourné sur 0306B est publié.
   - Bras 4 : commande de `handoff/run/run_final_r3_0306b.sh` sans sa porte 1b (rendu à 31 couches, `--first -15
     --sign 1`, inférence de villa, `score_map_points.py --ok-from` des sorties des bras 1 et 2), dans
     `handoff/run/run_final_idee2_0306b.sh`, commité avant le feu vert. Bras 6 à 8 : code du commit cité, réglages par
     défaut de son code, son lecteur par défaut si la lignée le permet ; sortie lue aux mêmes points, avec les mêmes
     cubes (256³, pas 192) et le même mélange que notre outil ; commande exacte commitée avant le lancement. Un bras
     qui ne peut pas tourner ainsi est retiré de la liste avant le lancement (noté au journal).
   - Lignée des ponts publics (6 à 8) : établie seulement à partir du code et des fichiers de configuration du
     commit (recherche de texte sur les noms de rouleaux, de poids et de jeux), par un sous-agent qui ne rapporte que
     la lignée ; ni README, ni résultats, ni images, ni journaux ouverts. Lignée impossible à établir ainsi : le pont
     n'est pas lancé (noté au journal).
   - **Critère fixé d'avance :** écart adapté − figé en AUC band-max (`compare_models.py figé.npz adapté.npz`,
     blocs 64³, 2000 tirages, graine 0, points notés par les deux). **Positif** si l'intervalle à 95 % est
     entièrement > 0, **négatif** s'il est entièrement < 0, sinon **non concluant**. Publié quelle que soit la classe.
     Publié à côté, sans effet sur la classe : le même écart avec des blocs 192³ ; si la classe change, le texte le
     dit dans la même phrase.
   - **Résultat secondaire déclaré (ajout de Jonathan du 17/12, avant tout résultat) :** écart adapté − argus-v3
     (bras 2 contre bras 5) sur 0841, 1447 et 0306B, même bootstrap (blocs 64³, 2000 tirages, graine 0 ; blocs 192³
     à côté). argus-v3 est déjà un affinage de reader-v3 sur les mêmes étiquettes. Si l'intervalle n'est pas
     entièrement > 0 sur un ensemble, le texte public dit clairement, pour cet ensemble, que le lecteur adapté ne bat
     pas argus-v3 (« fait moins bien » si l'intervalle est entièrement < 0), et cette phrase accompagne toute mention
     d'un gain du lecteur adapté, dans le résumé comme dans le corps du texte.
   - **Lecture imposée :** « adaptation aux ponts » seulement si adapté − témoin a aussi un intervalle entièrement
     > 0 ; si cet intervalle est entièrement < 0, on écrit que les images du pont nuisent par rapport à l'affinage sur
     maillage seul ; sinon le gain éventuel se lit « affiner reader-v3 sur ces étiquettes aide dans le pont » (ce
     qu'argus-v3 suggère déjà). Le témoin n'est jamais présenté comme résultat principal, même s'il fait mieux.
     Jamais « preuve indépendante » : les étiquettes de w074 favorisent les lecteurs proches de reader-v3 (point d1).
8. **Idée 3, en annexe (aucun calcul en plus).** Avec les profils de la règle 6 : convention s > 0 = vers le recto
   (vers l'ombilic) pour tous les ensembles, le signe de chaque normale de point ramené à cette convention avant le
   calcul. Pour chaque bras : AUC du maximum et de la moyenne sur [s − k, s + k], k = 0 à 6 voxels, maillage décalé
   de s = −3 à +3. Sur 0841 et 1447 ; sur 0306B seulement dans le passage final, mêmes prédictions. Épaisseur
   déclarée : plus petit k dont l'AUC (s = 0, maximum) est à 0,5 point au plus du meilleur k ≤ 6, en moyenne sur 0841
   et 1447, pour le lecteur adapté (reader-v3 figé si (c) échoue), en voxels et en µm. Lecture imposée : avec la
   suppression des non-maxima du pont (±1,5 voxel), la courbe mesure surtout l'écart entre le maillage et la feuille
   du pont, pas l'épaisseur de l'encre ; c'est écrit à côté de la courbe.
9. **Matériel et budget (d).** (R), dev et contrôles sur CPU fp32 (ce conteneur et noyaux Kaggle CPU en parallèle,
   par fragments de cubes ; environ 120 s par cube et par bras avec TTA, mesuré ici ; dev ≈ 57 h de CPU en tout).
   Le GPU ne sert qu'aux deux affinages (environ 1 à 2 h), au contrôle fp16 et à 0306B (environ 2,5 à 4 h pour les
   bras 1 à 5). Dev : 4 bras (figé, adapté, témoin, argus-v3). GPU : ≤ 8 h avant la remise à zéro hebdomadaire, ≤ 20 h en tout pour l'idée 2. **Arrêt (d)** : seulement si
   le budget GPU ne suffit pas aux deux affinages ; alors 0306B n'est pas utilisé. Une fois les affinages faits, tout
   dépassement fait seulement passer le reste sur CPU. Date : le 26/12, on publie avant le 28/12 ce qui est fini, sans
   aucune sortie 0306B (publication d'étape, pas un arrêt) ; un passage final en cours continue jusqu'au dernier bras
   sans rien ouvrir ; s'il n'a pas commencé, il démarre ensuite, une seule fois, règle inchangée, puis il est publié.
   Dev : 120 s × cubes actifs comptés par l'outil × 4 bras, recalculé dès le comptage.
10. **Ce qui est publié dans chaque cas** (`docs/result_idee2.md` et brouillon #robots ; divulgation IA en tête ;
    Jonathan poste lui-même) :
    - dans tous les cas : chiffre de (R), contrôle fp16 et comptes de (b) s'ils existent, journaux, raison de
      tout arrêt ;
    - arrêt (R) ou (b) : rien d'autre n'est lancé ;
    - arrêt (c), arrêt (d) (budget GPU insuffisant pour les affinages), ou entraînement échoué : les bras disponibles sur 0841 et 1447, écarts et intervalles (64³ et
      192³), dont adapté − argus-v3 si le lecteur adapté existe, avec la phrase de la règle 7 ; annexe idée 3 sur
      0841 et 1447 ; 0306B inutilisé ;
    - passage final : en plus, tout bras qui a tourné sur 0306B, avec ses AUC, l'écart principal et sa classe,
      adapté − témoin, adapté − argus-v3 (avec la phrase de la règle 7), le plafond ;
    - poids, code et listes (cubes avec coordonnées, tuiles, ordre des lots) publiés dès qu'un modèle a été entraîné.

## Amendement d'exécution du 17/12 (après le feu vert, avant l'export et avant tout compte de (b))

Le code (`tools/idee2_data.py`, `tools/idee2_pack.py`, `kaggle/train_idee2.py`) a obligé à préciser ces points ; aucun
ne dépend d'un résultat de (b), de (c) ni de 0306B.

1. Tirage (règle 4) : la liste complète des candidats d'un rouleau, triée par (segment, z, y, x), est permutée par
   `numpy.random.default_rng(0)`, puis parcourue dans cet ordre ; un cube dont le segment a déjà 4 cubes est sauté ; un
   cube qui échoue (i) ou (ii) est sauté ; arrêt à 25 cubes gardés. Les contrôles sont donc faits au fil du parcours
   (les faire sur des milliers de candidats avant le tirage demanderait le pont sur chacun), la permutation étant
   appliquée avant les contrôles et non après.
2. Essai du seuil (i) (commande `trial`) : les 4 premiers cubes de l'ordre de chaque rouleau, r sur tous les pixels
   valides du maillage du segment rattaché dans le cube (sans étiquette ni masque). Repli à 0,95 pour tous les rouleaux
   si r ≥ 0,98 échoue sur plus de la moitié de ces cubes dans un rouleau. Le seuil retenu est écrit dans
   `threshold.json`, lu par l'export.
3. Normale de l'équipe : différences centrales aux nœuds du tifxyz, produit vectoriel, interpolée bilinéairement puis
   normalisée. Côté de la couche 0 par segment : bloc 128 × 128 de l'équipe qui contient le pixel supervisé médian ;
   corrélation de notre CT avec les couches 0 et n − 1 pour les deux signes ; segment retiré si la meilleure est
   < 0,5. Résultat (avant tout cube) : les 70 segments ont un côté net (0,93 à 0,98 contre −0,12 à +0,08), même
   signe partout, tailles de canevas toutes conformes.
4. Désaccord entre canevas (règle 4) : seulement entre classes supervisées (encre contre pas d'encre) de deux segments
   différents à 1,5 voxel ou moins ; le pixel le plus proche décide sinon.
5. Rappel : réserve fixe de 16 tuiles par segment (ordre du manifeste), alignées sur la grille des blocs de 128 px,
   avec au moins 10 % de pixels supervisés sur la couche label_z, tirées par un seul `default_rng(0)` ; 21 couches
   (label_z − 10 à + 10) gardées pour le décalage de −2 à +2. Plan des lots : rouleau uniforme parmi les 6, segment
   uniforme dans le rouleau, tuile uniforme dans la réserve du segment, décalage uniforme (`default_rng(43)`) ; ordre
   des tuiles du pont par `default_rng(42)` (règle 5) ; augmentations par `default_rng(44)` (quart de tour uniforme,
   retournement avec probabilité 0,5, gain U(0,9 ; 1,1), décalage U(−0,1 ; 0,1)). Les deux bras suivent ce plan.
6. Témoin : tuile de 256 px dans le canevas du segment majoritaire, centrée sur le milieu de la boîte des pixels de
   canevas utilisés, ramenée dans le canevas ; image = couches label_z − 8 à + 8 du volume de l'équipe.
7. Tuiles du pont stockées en float16 (arrondi relatif d'environ 1e-3 sur les valeurs que lit le lecteur).
8. Perte : BCE moyenne sur les pixels étiquetés, plus Dice douce calculée sur le lot entier (pixels étiquetés,
   lissage 1). Les deux bras tournent l'un après l'autre (adapté, puis témoin) dans un seul noyau T4.
9. (R) passe sur un noyau Kaggle CPU (`kaggle/repro_r_cpu.py`, `jonathan8520/encre3d-idee2-repro-r`, même commande,
   sha256 d'argus-v3 vérifié avant chargement) : le conteneur a redémarré pendant le premier essai local (arrêté au
   cube 23, aucun chiffre) et un second essai local a été arrêté pour libérer le CPU. Aucun chiffre de (R) n'est connu.
10. Tests sur CPU de `kaggle/train_idee2.py` (données factices) : à taux nul, poids et sortie identiques à reader-v3
    (écart 0,0) ; à taux normal, 3 pas sur chaque bras, rechargement identique par le chargeur d'ericnyt.
11. Après une relecture indépendante du code (aucun bug bloquant ; crochet, repères, sens de (ii), classes, découpe
    des tuiles et alignement du témoin vérifiés, en partie par des tests synthétiques) : tuiles triées par (rouleau,
    segment, cube, axe de feuilletage, feuille) avant le mélange de la règle 5 ; désaccord entre canevas cherché sur
    tous les voisins à 1,5 voxel ou moins ; un cube sans aucun pixel de feuille étiqueté est retiré sous son propre
    motif (« aucun pixel étiqueté »), compté à part de (ii) ; le Dice étant pris sur le lot entier, un manque de
    mémoire compte comme un échec d'entraînement (relance identique une fois), sans découpe du lot (marge estimée :
    4 à 7 Go sur 16) ; le noyau vérifie le sha256 du manifeste des données, noté au journal avant l'envoi ; les poids
    ne prennent leur nom final qu'après le contrôle de rechargement.

## a. Tableau « vu par » (sources lues le 17/12 sauf mention)

| maillon | rôle | rouleaux vus à l'entraînement | source | 0306B ? |
|---|---|---|---|---|
| pont d'ericnyt `c322b77` (tenseur de structure, Poisson, tranches, suppression des non-maxima) | fabrique les images d'entraînement et lit à l'évaluation | aucun pour le chemin utilisé : formules fixes, seuls les poids du lecteur sont chargés (`load_whitelisted_25d_reader`). Le dépôt contient aussi une distillation 3D dont le corpus (`default_distill_8scroll_corpus`) inclut PHerc0306B, z 512 à 15 200 (ce qui couvre les points de test) : jamais chargée ni entraînée ici | `bridge_distill_3d.py` l. 186-280 (0306B l. 253), 664-970 ; `torch.load` seulement dans le chargeur de lecteurs (utilisé, sha256 vérifié) et dans le modèle 3D figé, la distillation et l'entraînement stos (coupés, règle 1) | non pour le chemin utilisé ; **oui** pour la distillation, coupée |
| ombilics | sens des normales, axe | aucun : centre du CT | `estimate_umbilicus_zmax.py`, identique aux fichiers d'ericnyt pour 0841, 0139, 0009B | non (CT de 0306B lu, rien d'appris) |
| volumes CT « masked » de l'équipe | entrée | masque de l'équipe, méthode non documentée ici | S3 | sans objet (donnée d'entrée, la même pour tous) |
| maillages tifxyz de l'équipe (70 segments) | placent les étiquettes en 3D | géométrie de 6 rouleaux ; outils de segmentation de l'équipe (modèles éventuels non documentés) | S3 `segments/<seg>/mesh/` | non (maillage) ; lecture qui a guidé : non documentée |
| reader-v2-labels | étiquettes | 66 cartes du modèle 2 µm de l'équipe (0139, 0814, 0500P2, 0009B, 0343P), 4 cartes timesformer (0172) | fiche HF, `manifest.csv` (70 lignes, relu le 17/12) | non |
| modèle 2 µm de l'équipe (`new_canon_autoresearch_recipe`) | a fait 66 cartes | non publié | fiche HF ; S3 : les données ouvertes n'ont aucun scan de PHerc0306B à 2 µm (seulement des volumes à 8,64 µm) | ne peut pas l'avoir lu à 2 µm ; entraînement non publié |
| `timesformer_scroll5_july_retreat` | a fait 4 cartes (0172) | 0172 (initialisation non documentée ; poids de 2025, avant tout segment public de 0306B) | fiche HF, `manifest.csv` | non |
| reader-v3 | poids de départ, bras figé | reader-v2 continué sur tuiles 256 puis 384, mêmes données (0139, 1667, Paris4, 0814, 0009B, 0343P, 0500P2, 0172) | `train_config.json` (`DomRusso2/reader-v3`, relu le 17/12) | non |
| reader-v2, ink9um-dense, `scrollprize/ink_9um` | lignée de reader-v3 | voir 1b | `idee1_liste.md`, tableau a | non |
| rappel (rendus de maillage) | données d'entraînement | 70 segments de reader-v2-labels | ce fichier | non |
| argus-v3 | contrôle (R) et contrôles de l'outil ; bras secondaire en dev (0841, 1447) et bras 5 sur 0306B (écart adapté − argus-v3 déclaré) | moyenne uniforme de 4 affinages de reader-v3, chacun sur 30 % des 70 segments ; le 4e aussi sur des rendus 2,4 µm de 0139, 1667, Paris4, 0814 convertis par un noyau ajusté sur 0814 ; jamais 0841 ni 1447 | fiche HF `ruiconte/argus-v3` (lue le 17/12), sha256 `2d887d2b…` | non (selon la fiche) |
| lecteur adapté, témoin | bras | reader-v3 (8 rouleaux, voir sa ligne), puis affinage sur les 6 rouleaux de reader-v2-labels | ce fichier | non |
| pont de Grudgeboy (`1d6c2bb`) | comparaison seulement (bras 8), hors résultat principal | son modèle de surface `atlas-mini-h-allowed` a été entraîné sur 1 629 fenêtres de 0306B, à 5,8 voxels des points de test | note privée du 17/12 (session du 16/12), à revérifier dans son code à `1d6c2bb` (règle 7) avant tout texte | **oui** |
| ponts de yuichi916 (`3c3020c`) et AmfixXx (`3dfb434`) | comparaison seulement (bras 6, 7) | à établir par le code seul (règle 7) | | à établir |

Exclus de toute la chaîne : la liste de 1b (modèles des Chen, dont `mix28` contient la surface w074 ; HercUeNet
`d671acd` ; v8-in et dérivés, dont A-hn `Prodigle/pherc0306b-ink-ahn` ; TRACE v3B ; Studio ; nos poids ft846a et
wise05), plus, pour l'idée 2 : modèles entraînés sur le jeu de vincentl065, `atlas-mini-h(-allowed)`, DINOVOL,
ATLAS-15k, reader-v4 (non utilisé), et la distillation 3D d'ericnyt (voit 0306B).

Contacts avec 0306B avant le passage final : ceux déclarés pour 1b (`idee1_liste.md` : étiquettes, maillage et rendus
CT de w074, segment de l'équipe pour le sens des couches, étiquette à la main des Chen pour le recouvrement, contraste
de reader-v3 sur w074 publié par vincentl065, 0,329 contre 0,000, lu). Pendant l'idée 2 : CT seul pour l'ombilic
(niveau 5, 9 coupes) ; maillage de Prodigle pour le contrôle de sens (règle 2) ; coordonnées des points de test pour la
distance aux fenêtres de Grudgeboy (session du 16/12) ; mention orale par Jonathan, le 17/12, d'un résultat de OneSheet
sur w074, jamais citée ni utilisée. Aucune carte ni prédiction ouverte.

## b. Affirmations publiques prévues et leur source (chacune relue le jour du texte)

- « Aucun maillon de la chaîne du lecteur adapté (poids de départ, étiquettes, images du pont, rappel) n'a vu 0306B,
  selon les sources publiées ; l'entraînement du modèle 2 µm de l'équipe, qui a fait 66 des 70 cartes d'étiquettes,
  n'est pas publié, mais les données ouvertes n'ont aucun scan de PHerc0306B à 2 µm (seulement des volumes à 8,64 µm) » : tableau a, colonne source.
- « Le pont fabrique ses images sans aucun modèle appris ; sa distillation 3D, qui a vu 0306B, n'est jamais
  chargée » : code d'ericnyt à `c322b77` (règle 1, tableau a).
- « Les rouleaux d'entraînement ne sont ni Grand Prix 2027 ni First Letters ; 1447 lu seulement sous z 16 198, ombilic
  et cubes compris » : `prizeEligibility.json` de villa ; `max_l0_z_read` de l'ombilic et le plus grand z journalisé
  par l'outil (règle 6).
- « Notre reproduction du pont donne X sur le banc PR #2877 (ericnyt : 0,8117) » : sortie de (R).
- Antériorité : argus-v3 (affinage de reader-v3 sur reader-v2-labels) ; pont d'ericnyt ; OneSheet (affinage de
  reader-v3 publié le 16/12 ; ses résultats portent sur w074, notre test : non ouverts, rien n'en est dit) ; rien de publié sur un lecteur affiné sur les images d'un pont (vérifié par Jonathan le
  17/12, à revérifier le jour du texte).

## c. Chiffres et fichier d'où chacun est copié

- 0,8117 et ses segments (0,8179 / 0,8380 / 0,7791 ; 163 cubes ; 13,5 s par cube sur L4) :
  `eval/pr2877_pherc0841_exact.json` d'ericnyt à `c322b77` (0,81166 ; 0,81793 ; 0,83798 ; 0,77906).
- 0,6875 et 0,7115 (pont + reader-v3, pont + argus-v3, banc interne à 2 segments) : README d'ericnyt à `c322b77`.
- Ombilics : `handoff/checks/2026-12-17/umbilicus/*.json` et `run_umbilicus.log` ; écarts de 1447 :
  `compare_umbilicus_1447.py`, sortie `umbilicus/compare_1447.txt`.
- Plus grand z lu sur 1447 (ombilic 14 336 ; cubes de l'évaluation : `max_l0_z_read` des sorties de l'outil).
- 120 s par cube et par bras avec TTA (66 s sans) : journal de (R), ce conteneur.
- Nombres de cubes (0841, 1447, 0306B) : sortie de l'outil (cubes actifs). Grudgeboy (1 629 fenêtres, 5,8 voxels)
  et décalage d'environ 7 px des étiquettes de reader-v2-labels : venus de la note privée du 17/12, source à
  retrouver et citer avant tout texte, sinon retirés. Alignement de reader-v2-labels à 30 px près : fiche HF
  (porte d'alignement).
- Comptes des données, chiffres de dev et de 0306B : fichiers de sortie (noms au journal).

## d. Ce qui peut rendre le résultat faux ou trompeur

1. Le gain peut venir de l'affinage sur ces étiquettes, pas des images du pont (argus-v3 gagne déjà 2,4 points dans le
   pont sur le banc interne d'ericnyt) : parade, le témoin apparié et la lecture imposée. Biais connus : 0841 et 1447
   ont servi à ericnyt pour régler le pont (pas 4, profondeur 0, argus-v3) et à l'auteur de reader-v3 pour choisir
   ses versions, donc les chiffres de dev sont optimistes pour tous les bras ; les étiquettes de w074 favorisent les
   lecteurs proches de reader-v3, ce qui joue contre le lecteur adapté.
2. Géométrie et étiquettes : feuille sur la mauvaise spire ; face lue à l'envers si l'ombilic est faux (0009B est un
   fragment sans axe ; 0306B n'a pas de fichier d'ericnyt) ; pixels de feuille hors spire jamais supervisés ;
   étiquettes de reader-v2-labels alignées seulement à 30 px près (porte d'alignement de la fiche HF) ; normalisation par cube dans le pont, par tuile dans le
   rappel. Parades : contrôles de sens par cube et d'ombilic par les maillages, tout publié, y compris un échec.
3. Statistique et code : le fond de w074 est un anneau autour des traits (le test mesure la netteté des bords ; une
   seule ligne de texte, intervalle large) ; les erreurs du pont sont liées à l'échelle du cube alors que le bootstrap
   tire des blocs 64³ (blocs 192³ publiés à côté) ; outil contrôlé à l'identique contre le script d'ericnyt sur 0841
   et 1447, poids rechargés contrôlés, 0306B noté une seule fois.

## Journal

- 17/12 : lecture de la passation. Pont d'ericnyt cloné à `c322b77` ; contrôle hors ligne du script PR #2877 passé
  sur CPU (AUC synthétique 0,998). Constats : le 0,8117 est obtenu avec argus-v3 (pas reader-v3), sur GPU, donc avec
  retournement horizontal (TTA) ; le lanceur colab charge seul un modèle 3D stos s'il en trouve un ; le pont accepte
  une carte de surface optionnelle ; le dépôt distille un modèle 3D sur un corpus qui contient 0306B. Tous coupés ou
  fixés par la règle 1.
- 17/12 : ombilics estimés sur le CT seul (règle 2) ; estimateur contrôlé contre 3 fichiers d'ericnyt (écart 0,0).
  Hygiène : le fichier d'ombilic 1447 d'ericnyt a été lu (coordonnées seulement, dont une partie vient du tiers
  réservé ; aucun CT lu par nous au-dessus de z 14 336) ; il ne sert à rien d'autre qu'à la comparaison de la règle 2.
- 17/12 : reproduction (R) lancée sur CPU (argus-v3, fp32, TTA), 163 cubes, commande de la règle 3, cache dans le
  scratch du conteneur. Un premier essai sans TTA a été arrêté au cube 6, aucun chiffre vu. Le fichier argus-v3 du
  cache a le bon sha256 (relu par une relecture).
- 17/12 : première version relue deux fois de façon indépendante (sources et lignée ; relecture hostile de la règle) :
  49 constats (7 bloquants, dont 2 en double entre les deux relectures ; 31 importants ; 11 mineurs), tous reportés ici (chiffres de l'ombilic 1447, réglages d'argus-v3, liste fermée
  des bras 0306B, lignée des ponts publics par le code seul, témoin vraiment apparié, recette complète, contrôles de
  sens, de l'outil et des poids, cas d'échec, budget, publication). Ce commit fige les seuils de (R), du contrôle
  fp16, de (b) et des contrôles de l'outil, avant tout résultat.
- 17/12 : commande exacte de (R) : `ERICNYT=<clone c322b77> TTA=1 python -I handoff/checks/2026-12-17/run_pr2877_tta.py
  --reader-models argus-v3 --stock-foliation-step 4.0 --depth-offsets=0 --device cpu --cache-dir <cache> --out
  <json> --out-md <md>`.
- 17/12 : troisième relecture indépendante de la version commitée (`50b6297`) : 9 points importants et 13 mineurs
  (règle de date et arrêt (d), contrôle (2) de l'outil infaisable tel qu'écrit, `--zmax` facultatif, repli du seuil
  (i), sens n̂ pour les fragments, bras 4 et 6 à 8, témoin « presque » apparié, ordre des lots, OneSheet, contacts,
  sources), tous reportés dans cet amendement, avant tout résultat ; outil corrigé (`--zmax` obligatoire, cartes de
  cubes pour le contrôle (2), fusion vérifiée) ; script des écarts d'ombilic 1447 sauvé.
- 17/12 : feu vert de Jonathan (cité) : « Feu vert pour la liste de l'idée 2 et tes trois choix (témoin apparié,
  barrière sur 0841 et 1447 avant 0306B, développement sur CPU). Un ajout avant tout résultat : publie aussi l'écart
  adapté − argus-v3 (bras 5), avec le même bootstrap, sur 0841, 1447 et 0306B, comme résultat secondaire déclaré.
  argus-v3 est déjà un affinage de reader-v3 sur les mêmes étiquettes : si l'adapté ne le bat pas, le texte public
  doit le dire clairement. » Ajout reporté (règles 6, 7, 9, 10, tableau a) et commité avant la préparation des
  données ; (R) en cours, aucun résultat connu.
- 17/12 : essai du seuil (i) (`handoff/idee2_data/threshold.json`) : sous 0,98 sur 4 cubes sur 4 pour 0172 et 3 sur 4
  pour 0814, donc repli prévu à **0,95 pour tous les rouleaux**.
- 17/12 : contrôle de l'enregistreur (règle 4, `check_recorder.py`) : 2 cubes de 0139 (68 et 142 feuilles), écart
  maximal 1,2e-6 entre reader-v3 sur les tranches enregistrées et les logits de feuille du pont : **passé** (≤ 1e-5).
- 17/12 : contrôle (1) de l'outil (`check_points_0841.py`) : `pts_0841.npz` = les points du script d'ericnyt (60 213,
  même ordre, |Δzyx| ≤ 0,0005 voxel, étiquettes et groupes égaux, normales identiques et de même signe) : **passé**.
- 17/12 : export (règle 4) : **129 cubes gardés** (0139 25, 0814 25, 0500P2 25, 0009B 25, 0172 16 = plafond de ses 4
  segments, 0343P 13 après ses 148 candidats). Retraits (ii) : 0343P 88, 0500P2 48, 0009B 28, 0814 1, 0172 1 ; retraits
  (i) : 0500P2 7, 0172 1. Sur les fragments, l'ombilic tombe souvent sur la mauvaise face (sens 0,00 à 0,15 pour les
  retirés, ≥ 0,95 pour les gardés) : retraits prévus par la règle. Incidents : 5 processus tués par manque de mémoire
  (3 exports en parallèle) ; chaque rouleau a repris à son cube en cours, refait à l'identique ; mémoire bornée par
  blocs de lignes (même résultat). Journaux : `handoff/idee2_data/walk_*.jsonl.gz`, comptes `summary_b.json`.
- 17/12 : **arrêt (b) passé** : 129 cubes sur 6 rouleaux, 3 550 tuiles du pont, 3 105 374 pixels d'encre et
  18 300 071 sans encre (seuils : 100 cubes, 5 rouleaux, 10⁵ et 10⁵).
- 17/12 : assemblage (`tools/idee2_pack.py`) : témoin 14 557 172 pixels étiquetés dont 2 249 329 d'encre (68 % de ceux du
  pont : plusieurs pixels de feuille tombent sur un même pixel de canevas, et la tuile du témoin en coupe une partie) ;
  rappel 1 120 tuiles (16 par segment). Contrôle visuel de 3 tuiles (pont, témoin, étiquettes) : cohérent. Manifeste
  `handoff/idee2_data/manifest.json`, sha256 `c5f9a52bbf08309c37e42e677ff63992f8082e0499a53da644137e281a81430d`,
  jeu privé `jonathan8520/encre3d-idee2-data` (13 Go). Assemblage relancé une fois (lenteur, sans effet sur le contenu).
- 17/12 : contrôle (2) de l'outil : un premier essai a été tué par manque de mémoire après 1 cube de 0841 (écart 0,0
  sur ce cube) ; refait seul ensuite (résultat au journal).
- 17/12 : contrôles (2) et (3) de l'outil (`handoff/checks/2026-12-17/tool_checks/`) : sur 3 cubes de 0841 et 3 de
  1447, carte de l'outil (argus-v3) = appel direct avec les arguments de `_infer_stock` plus TTA, écart 0,0 ;
  reader-v3 en fichier local = reader-v3 de la liste blanche, écart 0,0 : **passés**. Cubes actifs de dev (profil
  −10 à +10) : 0841 170, 1447 447 ; plus grand z lu sur 1447 : 14 656 (< 16 198).
- 17/12 : lecture de dev (règle 6) sur noyaux Kaggle CPU (`kaggle/eval_idee2_dev.py`, `kaggle/make_dev_kernels.py`) :
  0841 en 2 fragments, 1447 en 3, un noyau par (ensemble, bras, fragment). Bras figé et argus-v3 lancés avant la fin
  de l'entraînement (ils n'en dépendent pas) ; aucune sortie n'est ouverte avant que les 4 bras soient finis.
- 17/12 : commande du passage final (`handoff/run/run_final_idee2_0306b.sh`, bras 1 à 5 dans l'ordre de la règle 7,
  comparaisons fixées) commitée **en retard** : la règle 7 la voulait avant le feu vert ; elle l'est avant tout
  résultat de (c) et avant toute sortie sur 0306B. Le maillage de Prodigle est désigné par son sha256 (`e6f14ec2…`,
  comme en 1b) ; sa source sera notée au moment du passage.
- 17/12 soir : le noyau Kaggle CPU de (R) a été arrêté par Kaggle à 12 h, au cube 111 sur 163 (386 s par cube, plus de
  3 fois plus lent que ce conteneur ; aucun chiffre produit). (R) est refait dans ce conteneur (même commande, sha256
  d'argus-v3 vérifié avant). Un premier essai local de secours a été tué par manque de mémoire au cube 1 (aucun
  chiffre). Lecture de dev : 1447 redécoupé en 6 fragments (environ 75 cubes) au lieu de 3, pour tenir dans les 12 h
  de Kaggle ; le fragment figé 2/3 de 1447, fait dans ce conteneur (149 cubes, 126 s par cube), couvre exactement les
  fragments 2/6 et 5/6 ; la fusion vérifie maintenant que chaque cube est couvert une fois et une seule. Le noyau argus
  1447 0/3, lancé avant le constat, a été supprimé sans sortie lue.
- 18/12, 01 h UTC : le conteneur a redémarré et a tué l'essai local de (R) au cube 146 sur 163 (aucun chiffre produit).
  L'enveloppe `run_pr2877_tta.py` garde maintenant, avec `CUBE_CACHE`, la carte de chaque cube (float32 compressé,
  relue au bit près) pour reprendre après un arrêt ; le calcul est inchangé. (R) relancé depuis le début, dans une
  boucle de reprise.
- 18/12, 08 h 40 UTC : **(R) passé**. Banc PR #2877, argus-v3, fp32 sur CPU, TTA : moyenne band-max **0,81121**
  (publié 0,8117 ; écart −0,0005 ; tolérance ±0,0100) ; segments 0,81766 / 0,83681 / 0,77915 (publiés 0,8179 /
  0,8380 / 0,7791) ; au point 0,74991 (publié 0,7503). Calcul repris une fois après un redémarrage du conteneur (145
  cubes relus depuis le cache, au bit près, puis 18 calculés). Fichiers : `handoff/checks/2026-12-17/R/`.
- 18/12, 08 h 45 UTC : noyau d'entraînement T4 `jonathan8520/encre3d-idee2-train` envoyé (version 1 ;
  `kaggle/train_idee2.py` avec `REPO_COMMIT` = `0dda751592b54879af52186ca35b3ecc66f11e47` et le sha256 du manifeste
  `c5f9a52b…` ; adapté puis témoin, 3000 pas chacun). L'outil d'évaluation peut reprendre cube par cube
  (`--resume-dir`, valeurs gardées au bit près, testé : sommes identiques) pour les fragments de dev faits dans ce
  conteneur.
- 18/12, 09 h 50 UTC : entraînement fini (T4, 4 642 s de session ; adapté 2 074 s, témoin 2 470 s ; 3000 pas chacun,
  premier essai, aucun échec). Contrôles intégrés passés : poids rechargés à l'identique par le chargeur d'ericnyt,
  sortie différente de reader-v3 (écart maximal 1,35 et 0,69 sur une tuile fixe). sha256 : adapté
  `8d575598b285af35625514b9716fc972037683a3146d0fbe2974063afe0f28d7`, témoin
  `989d5b83ad2c584efe30ecba8e1e54437394eac6b200a7ae71828f093a74af25` (`handoff/idee2_data/train_sha.json`).
  Perte moyenne des 100 premiers et des 100 derniers pas : adapté 1,330 → 1,274, témoin 1,324 → 1,271 (relevé
  seulement, aucun choix n'en dépend). Journal et pertes : `results/idee2/train/`. GPU utilisé cette semaine pour
  l'idée 2 : environ 1 h 20.
- 18/12 : demande de Jonathan (citée) : « Quand la barrière (c) est calculée, montre-moi ses chiffres et la décision
  avant de lancer le passage final sur 0306B. » Donc : après (c), chiffres et décision montrés à Jonathan ; le passage
  final 0306B (règle 7) ne démarre qu'avec son accord, même si (c) dit go.
- 18-21/12 : mode économe demandé par Jonathan jusqu'à lundi (réveils seulement pour relancer les noyaux). Le réveil
  du 19/12 à 11 h a été délivré avec 45 h de retard (le 21/12 à 8 h) : file Kaggle arrêtée pendant ce temps. Contrôle
  fp16 (`jonathan8520/encre3d-idee2-fp16`) fini et rapatrié, pas encore comparé. 21/12 : 24 noyaux de dev sur 29
  finis, aucun échec ; restent les 6 fragments 1447 du témoin (5 sur Kaggle, 1 dans ce conteneur). Fusions des 7 bras
  complets faites (couverture exacte des cubes : 170 pour 0841, 447 pour 1447 ; tous les points notés) ; aucune AUC
  calculée avant que les 4 bras soient complets.
- 21/12, 16 h 30 UTC : lecture de dev complète (4 bras, 0841 et 1447, fusions à couverture exacte). **Barrière (c) :
  adapté − figé = +0,28 [−1,17 ; +1,69] sur 0841 et +2,95 [+2,02 ; +3,85] sur 1447 (blocs 64³) ; moyenne +1,62 ≥ +0,50
  et chaque écart ≥ −1,00 : go** (`handoff/idee2_data/gate_c.json`). Secondaires déclarés (blocs 64³) : adapté −
  témoin −1,19 [−1,86 ; −0,53] (0841) et +0,82 [+0,39 ; +1,23] (1447) ; adapté − argus-v3 −1,07 [−2,36 ; +0,19]
  (0841) et −0,69 [−1,52 ; +0,08] (1447) : le lecteur adapté ne bat argus-v3 sur aucun des deux. Contrôle fp16
  (segment `20260221022814`) passé pour les 4 bras (écarts −0,01 à +0,39 point, tolérance 0,5 ;
  `handoff/idee2_data/fp16_check.json`). Passage final 0306B en attente de l'accord de Jonathan (sa demande du 18/12).
- 21/12 : **feu vert de Jonathan pour le passage unique sur 0306B** (cité) : « Feu vert pour le passage unique sur
  0306B, mais sur CPU fp32, dans les mêmes conditions que le dev et la barrière (c). Raison : sur le segment de
  contrôle, le fp16 donne +0,39 point à l'adapté contre −0,01 au figé, ce qui gonflerait l'écart principal d'environ
  0,4. C'est plus strict que la règle 3 : note-le au journal et commite avant de lancer. Fragments en parallèle
  (noyaux Kaggle CPU et conteneur), aucune AUC calculée avant que tous les bras soient complets. »
  Donc : 0306B en **CPU fp32**, même outil et mêmes réglages que le dev (TTA, profil −10 à +10), bien que le contrôle
  fp16 ait passé (amendement plus strict que la règle 3, fait avant toute sortie sur 0306B).
- 21/12 : **contrôle de sens de la règle 2, fait en retard pour 0841 et 1447** (la règle le voulait avant (c) ; oubli de
  ma part, vu en relisant la règle avant 0306B) et à temps pour 0306B. CT, maillages et points seulement : part des
  points dont la normale va vers notre axe, par segment : 0841 0,0002 / 0,0000 / 0,0000 ; 1447 0,0003 / 0,0002 ;
  0306B 1,0000. Les maillages de 0841 et 1447 ont la normale sortante et celui de Prodigle la normale rentrante (1b) :
  la direction vers notre axe concorde avec la normale rentrante pour plus de 99,97 % des points partout. **Passé.**
- 21/12 : **liste des bras de 0306B coupée avant le lancement**, dans l'ordre fixé par la règle 7 : bras 8, 7 et 6
  (ponts publics : lignée non établie par leur code, aucune commande commitée), puis bras 4 (reader-v3 2D sur le
  maillage de Prodigle : la source de ce maillage n'est pas notée dans le dépôt, et le retrouver demande de rouvrir un
  dépôt qui contient des sorties de modèles sur 0306B). Restent les bras 1 (figé), 2 (adapté), 3 (témoin) et 5
  (argus-v3), que la règle ne coupe jamais. Le plafond reader-v3 sur maillage n'est donc pas donné.
- 21/12 : exécution : `tools/eval_bridge_points.py` sur `pts_0306B_w074.npz` (sha256 `40793e5d…`, 51 158 points),
  volume `20250521133212-8.640um`, ombilic `PHerc0306B__20250521133212.json` (CT seul), `--zmax 15898`, 114 cubes
  actifs, 2 fragments par bras ; noyaux Kaggle CPU `jonathan8520/encre3d-idee2-final-0306b-<bras>-<i>of2`
  (`kaggle/eval_idee2_dev.py`) et ce conteneur (`--resume-dir`) ; fusion à couverture exacte ; puis les comparaisons
  de la règle 7 (`compare_models.py`, figé → adapté pour le résultat principal, témoin → adapté, argus-v3 → adapté ;
  blocs 64³ et 192³, 2000 tirages, graine 0). Aucune sortie 0306B ouverte avant la fin des 4 bras.
- 21/12 : secondaires de dev (règle 6) et annexe idée 3 (règle 8), sur 0841 et 1447 seulement :
  - **fond proche de l'encre** (points d'encre et points sans encre à 8 voxels au plus d'un point d'encre sur 0841, 4 sur
    1447 ; distance 3D entre points, au lieu des voisins de grille de l'audit 1b : écart de définition déclaré) :
    adapté − figé −1,89 [−3,48 ; −0,27] (0841, 2 936 points sans encre) et +0,04 [−0,98 ; +1,02] (1447, 5 604) ;
    adapté − témoin −0,82 [−1,64 ; −0,05] et −0,11 [−0,52 ; +0,33] ; adapté − argus-v3 −0,20 [−1,59 ; +1,27] et
    −0,26 [−1,16 ; +0,58] (`results/idee2/dev/local_background.json`). Le gain de dev sur tous les points vient donc
    du fond loin du texte, pas d'une meilleure séparation encre / fond voisin.
  - **idée 3** : AUC du maximum sur ±k autour de la normale (k = 4 = la mesure principale, retrouvée à l'identique par
    un second calcul indépendant) ; épaisseur déclarée pour le lecteur adapté : **k = 5 voxels** (meilleur k ≤ 6 :
    77,96 à k = 6 ; 77,89 à k = 5), soit ±47 µm à 9,366 µm et ±43 µm à 8,64 µm
    (`results/idee2/dev/thickness_*.json`, `idee3_declared.json`). Lecture imposée : avec la suppression des
    non-maxima du pont, la courbe mesure surtout l'écart entre le maillage et la feuille du pont.
  - pas encore fait : les lecteurs sur les rendus de maillage (règle 6), qui demandent l'inférence de villa et des
    rendus à refaire.
- 22/12, 01 h UTC : **passage unique sur 0306B fini** (8 fragments, CPU fp32, TTA, 4 bras, 51 158 points chacun,
  couverture exacte des 114 cubes ; 5 fragments Kaggle et 3 dans ce conteneur). Aucune AUC calculée avant. Résultats
  (`results/idee2/final/final_0306B.json`, `tools/idee2_final.py`, deux calculs indépendants concordants) :
  AUC band-max : figé 86,10 ; adapté 79,35 ; témoin 80,82 ; argus-v3 79,18.
  **Résultat principal : adapté − figé = −6,75 [−8,70 ; −4,85] (blocs 64³) ; classe NÉGATIF** (192³ :
  [−9,52 ; −4,19], même classe ; second calcul : [−8,74 ; −4,87]).
  Secondaires déclarés : adapté − témoin −1,47 [−2,18 ; −0,82] (entièrement < 0 : selon la lecture imposée, les
  images du pont nuisent par rapport à l'affinage sur maillage seul) ; adapté − argus-v3 +0,17 [−1,35 ; +1,60] (non
  concluant : l'adapté ne bat pas argus-v3).
- 22/12 : texte public `docs/result_idee2.md` et brouillon #robots relus deux fois de façon indépendante (chiffres
  recalculés depuis les fichiers par un relecteur : aucun chiffre faux ; lecture hostile) : 6 points bloquants et
  31 autres, tous reportés (résumé sans « beat » pour 0841, liste complète des contacts avec 0306B, explication par le
  style des étiquettes donnée comme hypothèse non testée, risque de l'anneau de fond de w074, « courbes plates » faux
  pour le témoin et argus-v3, chiffres au point avec intervalles, raisons de coupe des bras, écarts à la règle
  complétés, recette complète). Scripts du contrôle de sens et du fond proche de l'encre commités
  (`handoff/checks/2026-12-21/`, sorties identiques). Correction : le plus grand z lu sur 1447 par l'évaluation est
  14 720 (fin du dernier bloc de 128 ; 14 656 était la fin du dernier cube), sous 16 198.
- 22/12 : formulation corrigée à la demande de Jonathan, sans effet sur la règle ni les résultats : « 0306B n'a aucun
  scan à 2 µm » devient « les données ouvertes n'ont aucun scan de PHerc0306B à 2 µm (seulement des volumes à 8,64 µm) ». Vérifié le même jour en
  listant seulement `PHerc0306B/volumes/` sur le S3 public : deux volumes, tous deux à 8,64 µm,
  `20250521133212-8.640um-1.2m-116keV-masked.zarr` (celui de nos tests) et
  `20261202112005-8.640um-1.2m-116keV-vctomo-pag1000-masked.zarr` (nouvelle reconstruction), plus une copie compressée
  (`…vcd3d.zarr`) de chacun.
- 22/12 : poids publiés (règle 10) sur Kaggle, `jonathan8520/encre3d-idee2-checkpoints`, CC BY-NC 4.0 sur décision de
  Jonathan (pas MIT, pas de Hugging Face) : adapté, témoin et `plan.npz`, sha256 recontrôlés après téléchargement depuis
  le noyau d'entraînement et identiques à `train_sha.json` et `train_log.json`.
