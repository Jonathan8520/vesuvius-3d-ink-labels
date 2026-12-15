# Vesuvius : état et plan (étiquettes d'encre 3D sur PHerc. 846A)

Dernière mise à jour : 15/12/2026, 16 h (UTC).

## Objectif

- **Progress Prizes de décembre 2026** : échéance le 31/12 à 23 h 59, heure du Pacifique (1er janvier, 8 h 59 à Paris).
- Contribution (décision de Jonathan du 15/12, option A) : des étiquettes d'encre 3D **automatiques, faites par
  IA et déclarées comme telles**, sur la feuille primée de PHerc. 846A (scan 9,362 µm), au format `stos`, puis un
  réentraînement de Lift9 v8b pré-enregistré, testé sur PHerc0846B, PHerc0841 et PHerc1447, avec images
  avant/après. Jonathan ne trace pas : **pas de test d'une heure**.
- Hors cible mais à connaître : **3D Ink Detection Prize**, 150 000 $, échéance le 10/01/2027 (modèle qui lit
  l'encre dans le volume 3D, jugé sur le tiers haut en z des 13 rouleaux du Grand Prix 2027).

## Règles

- Commits au seul nom de `Jonathan8520 <103694268+Jonathan8520@users.noreply.github.com>`, sans ligne
  Co-Authored-By ni Claude-Session.
- Aucun secret dans le dépôt (public). Kaggle : variable `KAGGLE_API_TOKEN` de l'environnement cloud, jamais écrite.
- Pas de sous-agents. Jonathan écrit lui-même Discord et les formulaires ; la session prépare les faits.
- Jamais d'étiquettes sur un rouleau éligible à First Letters (`prizeEligibility.json` de villa). Jamais de
  données d'entraînement dans le tiers haut en z des rouleaux du Grand Prix 2027.
- Réponses courtes : Jonathan lit sur téléphone.
- Ne jamais écrire que l'encre de 846A est invisible à l'œil (le billet du 6/12 sur le prix 3D cite 846A comme
  exemple d'encre visible : craquelures, zones claires). N'écrire que ce qui a été mesuré.
- Avant la soumission : retirer le dossier `claude/` du dépôt public (sans réécrire l'historique).

## Fait le 15/12

1. **Antériorité** (S3, Hugging Face, GitHub, posts du challenge) : aucune étiquette 3D de 846A publiée.
   - Les seules étiquettes 3D natives publiques sont celles de `stos` (6 rouleaux, tous à ~2,4 µm).
   - Lift9 (andreBurnt/stos-9um-3d-ink) écrit le 10/12 que 846A n'a pas encore de segments publics.
   - Jeff Chen a des étiquettes **2D** sur des feuilles de 846A (maillages chiffrés dans son dépôt HercUeNet) ;
     prix de 250 $ en novembre pour « PHerc0846 training data ».
   - 846A a eu son prix First Letters le 24/11 : il n'est plus dans la liste d'éligibilité. Règle respectée.
   - 846A et 846B ne sont pas parmi les 13 volumes du Grand Prix 2027 : la règle du tiers supérieur en z ne
     s'applique pas à eux (liste `prizeEligibility.json` du site).
   - **2e vérification (15/12, après « t'es sûr ? »)** : jeux Hugging Face modifiés depuis le 15/11, recherche
     GitHub (PHerc0846A, 846A, 3D ink, stos), README de Lift9 (inchangé), dépôts « 3D ink » de décembre (ericnyt,
     yuichi916, AmfixXx, axiom-archivist, VividhDesign, williamshermer-pixel, stantheman0128). **Toujours rien en
     3D sur 846A.** Mais :
     - **vincentl065/herculaneum-ink-labels** (HF, 12/12) : 359 traits tracés à la main sur **846B** au
       9,362 µm, sur une surface aplatie puis portés en 3D (`labels_3d/points.npz`, `voxels.npz`), CC BY-NC 4.0.
       Même idée que nous, sur l'autre moitié. Leur liste « encore éligible First Letters » cite 846A : elle est
       périmée (page des gagnants : 846A primé en novembre).
     - Jeff Chen (HercUeNet) : 14 feuilles 846A étiquetées à la main + 45 feuilles HerculeX, maillages chiffrés
       (`tifxyz_0846A.tar.enc`) : pas de 3D public, mais il pourrait le faire vite.
     - karansaptarshi/vesuvius-paired-surfaces : 10 surfaces tifxyz natives de 846A publiques (sans encre).
     - villa issue #192 « Accurate 3d ink labels » : ouverte, candidate Progress Prize. Notre piste y répond.
       PR #1714 : prototype d'outil d'annotation avec profondeur (à citer).
     - Ce qui reste à nous : premières étiquettes 3D de **846A**, tracées directement sur coupes sans surface,
       au format `stos` prêt à l'entraînement, avec un Lift9 réentraîné et mesuré. Idée : ajouter les traits
       846B de vincentl065 (convertis en `stos`, crédités) au mélange d'entraînement.
2. **Outil de tracé** : `index.html` (GitHub Pages), XY/XZ/YZ liés, contraste, gamma, épaisseur, S Pen
   (pointe = trace, bouton = gomme), doigts = déplacer/zoomer/viser, encre / pas d'encre, sûr / incertain,
   sauvegarde automatique (IndexedDB), export JSON, vraies modales (`<dialog>`). Testé sous Chromium (paysage
   1000×600, portrait 600×1000, stylet simulé, gomme, annulation, rechargement).
3. **Conversion** : `tools/to_stos.py` écrit le schéma exact du Parquet `stos` publié (vérifié sur son en-tête),
   un manifeste et une provenance. Tests : `python tests/test_to_stos.py`.
4. **Observation du scan** : 846A est écrasé ; dans la partie étroite (z ≈ 12 000 à 13 900), les feuilles sont à
   peu près parallèles au plan XZ près de la face y basse. Les signets « Face externe A à D » y mènent, vue XZ en
   grand. À l'œil, sur 4 zones aplaties à pleine résolution, je n'ai pas vu de lettres nettes : seulement les
   fibres et des grains très clairs (minéraux). Mesure ensuite sur la feuille primée : sous la carte d'encre des
   Chen, le scan est plus clair de +7,5 niveaux de gris à d = 0 à +1 voxel du maillage.
5. **Kaggle** : script `kaggle/infer_regions.py` (stos de base et Lift9 v8b sur les 4 zones, cartes aplaties le
   long de la face). Sert d'images « avant » et de repérage. Noyau `jonathan8520/encre3d-846a-stos-infer`.

## Fait le 15/12 (suite : Claude fait tout, Jonathan ne trace pas)

1. **Étiquettes 846A** (`labels/PHerc0846A_prizesheet/`) : portage en 3D de la carte d'encre 2D de Jeff et
   David Chen (feuille primée, dossier Drive public) sur leur maillage, à la profondeur où le scan montre
   l'encre (+7,5 niveaux de gris à d = 0 à +1). 936 traits d'entraînement (colonnes < 4100) et 284 traits gardés
   pour l'évaluation (colonnes ≥ 4250). Déclaré comme étiquettes faites par IA, pas tracées à la main.
2. **Mesure** : `tools/eval_points.py` (AUC au point et « band-max » de Lift9), jeux de points
   846A (gardé), 846B (traits de vincentl065), 1447 (jeu de Lift9). `tools/compare_models.py` : bootstrap
   apparié par blocs de 64³. Noyau Kaggle `encre3d-eval-baseline` : chiffres « avant » (base, v8b).
3. **Entraînement** : entraîneur `stos` d'origine (villa c7de81c8), paquet minimal `tools/stos_minipkg.py`,
   données copiées en Zarr local (`tools/stage_zarr.py`), rappel des étiquettes humaines `stos` de 5 rouleaux
   au niveau 2 (`tools/make_replay.py`). Protocole figé avant tout essai : `docs/preregistration.md`.
   Noyau `encre3d-train-846a` (d'abord un essai court pour chronométrer le T4).
4. **Images avant/après** : `tools/make_render_points.py` + `tools/render_maps.py` (surfaces entières de 846A,
   846B, 1447), lancées à la fin du noyau d'entraînement.
5. Jeux Kaggle privés : `encre3d-eval-points`, `encre3d-train-replay`, `encre3d-render-points`.

## Plan (mise à jour)

1. Lire les chiffres « avant » ; vérifier que 1447 retombe près de Lift9 (base ≈ 0,523, v8b ≈ 0,537).
2. Essai court : vitesse du T4. Ajuster le nombre de pas si besoin (le noter dans la préinscription).
3. Entraînement complet, choix du point de contrôle sur 846A gardé, test 846B et 1447, images.
4. Page oui/non pour Jonathan : abandonnée. La carte de Jeff est trop floue (taches, pas de lettres nettes)
   pour qu'un humain juge « lettre ou pas », et l'encre n'est pas visible à l'œil dans le scan.
5. Rapport anglais, faits Discord et réponses du formulaire pour Jonathan avant le 31/12.

## Ce qu'on peut gagner (réaliste)

- Repères de novembre 2026 : jeux de données et outils d'encre modestes primés de 250 à 1 000 $
  (« PHerc0846 training data » 250 $, ScribblePU + Reader V4 1 000 $). 20 000 $ pour un très gros jeu de données
  (ATLAS-15k).
- Une vingtaine à quelques centaines de traits 3D sur un rouleau + un Lift9 réentraîné : **250 à 1 000 $** si le
  gain est mesuré sur plusieurs rouleaux ; 0 $ si aucun gain. Le prix 3D à 150 000 $ n'est pas atteignable par
  cette seule piste.

## Plan pour la nouvelle session

1. Lire ce fichier, puis `README.md` et `docs/preregistration.md`.
2. Suivre les noyaux Kaggle (`encre3d-eval-baseline`, `encre3d-train-846a`) ; sorties avec
   `kaggle kernels output <noyau> -p <dossier>`.
3. Suivre le pré-enregistrement à la lettre ; tout changement y est daté.
4. Rapport anglais (`docs/report.md`), texte Discord et réponses du formulaire pour Jonathan avant le 31/12.
5. Retirer `claude/` du dépôt public avant la soumission.

## Risques

- Étiquettes faites par IA à partir de la carte des Chen : valeur plus faible qu'un tracé humain ; la valeur
  dépend du gain mesuré sur les autres rouleaux.
- Lift9 a observé (v12) que des cartes 2D portées en 3D peuvent faire baisser le score sur des rouleaux non vus :
  d'où le rappel des étiquettes humaines `stos` et le test sur 0841 et 1447.
- Peu de traits : effet mesurable incertain sur Lift9 (déjà proche du hasard sur un rouleau non vu).
- Le jury décourage les outils isolés : la valeur est dans les données et le gain mesuré.
- Concurrence : quelqu'un (vincentl065, Jeff Chen) peut publier du 3D sur 846A avant nous. Aller vite.
