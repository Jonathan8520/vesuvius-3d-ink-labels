# État au 16/12/2026 (mis à jour l'après-midi)

## 18/12 (idée 2), état à 10 h UTC

- Fait : (R) passé (0,81121 contre 0,8117) ; données (arrêt (b) passé) ; lecteur adapté et témoin entraînés sur T4
  (3000 pas, `handoff/idee2_data/train_sha.json`, sorties du noyau `jonathan8520/encre3d-idee2-train`) ; contrôles de
  l'enregistreur et de l'outil passés. Journal complet : `handoff/idee2_liste.md`.
- En cours : lecture de dev (règle 6), 4 bras × (0841 en 2 fragments, 1447 en 6) sur noyaux Kaggle CPU
  `jonathan8520/encre3d-idee2-dev-<set>-<bras>-<i>of<n>` (5 sessions au plus, environ 6 à 8 h chacune) et dans le
  conteneur. Le fragment figé 2/3 de 1447 (fait ici) remplace figé 2/6 et 5/6. Contrôle fp16 sur T4 :
  `jonathan8520/encre3d-idee2-fp16`. Aucune sortie de dev n'a été ouverte (on attend les 4 bras).
- Machinerie (scratch du conteneur, perdue s'il est recréé ; les dossiers se refont par `kaggle/make_dev_kernels.py`) :
  `kernels/queue.txt` (file), `scheduler.sh` (pousse la tête de file), `collector.sh` (télécharge les noyaux finis
  dans `devout/<noyau>/out/`), `local_runner.sh` (prend la queue de file, `--resume-dir`).
- Ensuite : fusion par bras (`tools/eval_bridge_points.py --merge`, couverture exacte des cubes), contrôle fp16,
  barrière (c) (`tools/idee2_gate.py` → `handoff/idee2_data/gate_c.json`), annexe idée 3
  (`tools/idee2_thickness.py`), puis montrer à Jonathan les chiffres de (c) et la décision ; 0306B seulement si go
  ET avec son accord (`handoff/run/run_final_idee2_0306b.sh`).

## Mis à jour le 16/12

- Correction de lignée sur `main` (`7cbc711`) : les modèles des Chen derrière nos étiquettes 846A (corpus `mix28`,
  HercUeNet `d671acd`) ont vu 2 des 3 segments de test de 0841 et 1447 w060 ; pas 846B.
- Publiée par Jonathan le 16/12 : post #robots d'origine **modifié** (« Other scrolls », ligne « Correction
  (Dec 16) »), pas de réponse dans le fil ; formulaire : **2e réponse** marquée « CORRECTION … please use this one
  instead » (une réponse ne se modifie pas). Détail : `handoff/submission_drafts.md`.
- Liste de contrôle obligatoire (a–d) dans `handoff/RULES.md`. Idée 1 : `handoff/idee1_liste.md` (test PHerc0306B
  w074 choisi avant tout entraînement ; essai 1 arrêté sans GPU ; variante 1b acceptée par Jonathan, liste à lui
  montrer avant le premier entraînement).
- Jonathan a activé « ultracode » le 16/12 : sous-agents permis (confirmé en fin d'après-midi), tout vérifier au moins 2 fois.
- 1b, 16/12 après-midi : cartes reader-v3 faites (CPU) sur 846A et 846B ; règle amendée avant tout entraînement
  (étiquettes sur le maillage, pas de mise de côté, élève = étape 1500, 0306B seulement si l'élève gagne ≥ 0,5 point
  en moyenne sur 0841 et 1447 sans perdre > 1 point sur l'un). Étiquettes `labels/PHerc0846_r3/`, script
  `kaggle/train_1b.py` (essai à blanc sur CPU passé, 0306B désactivé), points 0306B prêts en local
  (`make_eval_points.py 0306b-w074`, pas encore sur Kaggle). **Aucun entraînement lancé : attend le feu vert de
  Jonathan sur la liste remplie.** Cartes et images de 846B gardées hors dépôt (lettres déjà tracées par vincentl065).
- 1b, suite : reader-v3 sera aussi noté sur 0841 et 1447 (règle 8 précisée) ; points avec pixel de rendu
  (`make_eval_points.py 0841-rc` / `1447-rc`, à refaire depuis les données publiques si le conteneur est perdu),
  rendus CT faits en local (`handoff/checks/2026-12-16/run_render_secondaries.sh`). Noyau Kaggle prêt en local, non
  envoyé ; jeu privé `encre3d-0306b-points` prêt, non envoyé.
- 1b, fin d'après-midi : seconde relecture appliquée (liste et noyau, commit `d348dc4`). Noyau
  `jonathan8520/encre3d-train-1b` préparé avec `REPO_COMMIT` = `d348dc4` (8 fichiers lus sur GitHub à ce commit
  identiques aux locaux). Scripts reader-v3 après le noyau : `handoff/run/run_secondary_r3.sh` (0841, 1447) et
  `handoff/run/run_final_r3_0306b.sh` (0306B, seulement si `summary.json` dit go).
- **1b lancé** avec l'accord de Jonathan (16/12, il accepte les deux exceptions déclarées) : jeu privé Kaggle
  `jonathan8520/encre3d-0306b-points` envoyé (sha256 relu après envoi : `40793e5d…`), noyau privé
  `jonathan8520/encre3d-train-1b` version 1 poussé à 14:56 UTC (`REPO_COMMIT` `d348dc4`). Fin prévue vers 21 h UTC.
  Ensuite : `kaggle kernels output`, `run_secondary_r3.sh`, et `run_final_r3_0306b.sh` seulement si go.
- **1b fini, arrêt (c)** (16/12 soir) : élève −1,8 [−5,8 ; +2,0] sur 0841 et −1,3 [−3,2 ; +0,5] sur 1447 contre
  v8b (reproduit à l'identique) ; 0306B non utilisé, toujours jamais regardé. reader-v3 sur les mêmes points :
  85,4 et 81,5 (+27 sur v8b ; +17 et +12 entre les traits), vérifié deux fois, sans bug ; étiquettes de style
  « lecteur 2D » (détail et sources dans le journal de `idee1_liste.md`). Sorties : `results/train_1b/`. À faire :
  texte public du résultat négatif (avant le 28/12), prochaine idée.
- **17/12, décision de Jonathan pour la suite (idée 2)** : en principal, un **lecteur adapté aux ponts** (affiner
  reader-v3, modèle 2D, sur les images qu'un pont sans maillage fabrique dans le cube, sur plusieurs rouleaux
  permis, avec un bras témoin), plus l'**épaisseur de tranche à déclarer au jury** en annexe ; les ponts publics
  notés sur 0306B servent seulement de points de comparaison ; Grudgeboy hors du résultat principal ; le pont qui
  fabrique les images d'entraînement ne doit utiliser aucun modèle ayant vu 0306B (au tableau « vu par ») ; liste
  de contrôle montrée à Jonathan avant tout GPU. Détail, sources et pièges : note privée sur amd-vm,
  `~/vesuvius-notes/2026-12-17_idee2.md` (lire `~/CLAUDE.md` de la VM d'abord), et l'invite de `README.md`.
- Hygiène 0306B (ne jamais ouvrir) : images du classement de jamiejmann (Discord, 15/12), résultats w074 de
  `praysimanjuntak/onesheet` (mêmes étiquettes que notre test), cartes 0306B du data browser et de S3, carte vitrine
  de reader-v4, sorties 0306B publiées par d'autres dépôts (liste dans la note privée).
- Kaggle : environ 22 h de GPU utilisées cette semaine (≈ 15 h les 15-16/12 + 6,8 h pour 1b), donc environ 8 h
  jusqu'à la remise à zéro hebdomadaire (date à vérifier sur Kaggle). Noyau privé `encre3d-train-1b` ; jeu privé
  `encre3d-0306b-points` (points du test, sha256 `40793e5d…`).
- Perdu avec le conteneur (scratch) : poids reader-v3, rendus des fenêtres secondaires, cartes reader-v3 0841/1447,
  sorties point par point de reader-v3. Tout se refait : `handoff/run/run_secondary_r3.sh` (poids
  `domenicor046/reader-v3`), sorties du noyau par `kaggle kernels output jonathan8520/encre3d-train-1b`.
- En attente de Jonathan : poster ou non le résultat 1b (brouillon dans `submission_drafts.md`, texte
  `docs/result_1b.md` sur la branche, pas sur `main`) ; corriger « +1.5 » en « +1.4 » dans son post à la prochaine
  modification.
- 16/12 nuit : texte du résultat négatif écrit (`docs/result_1b.md`, brouillon #robots dans `submission_drafts.md`),
  relu deux fois par IA ; Jonathan décide s'il le poste. Trois idées pour la suite proposées à Jonathan (détail gardé
  hors du dépôt public jusqu'à son choix : scratch `research/idee2_propositions.md`). Rien lancé.
- Rapport corrigé sur `main` le 16/12 (`a179c55`, `f10a151`) : borne 0841 +1,4 ; base 846B 0,538 ; 4 tuiles sur 18.


## Ce qui est fait et publié

Dépôt public `Jonathan8520/vesuvius-3d-ink-labels`, `main` = commit `f10a151` (tout le travail de v1, corrections du 16/12). La branche
`claude/amazing-goodall-qvlbby` = `main` + ce dossier `handoff/` (jamais à fusionner dans `main`) + le code et les
étiquettes de 1b (`kaggle/train_1b.py`, `labels/PHerc0846_r3/`, outils `build_r3_labels.py`, `gap_share.py`,
`mesh_orientation.py`, `render_surface_volume.py`, `score_map_points.py`, `make_eval_points.py` étendu), à porter
dans `main` avec l'accord de Jonathan.

- `labels/PHerc0846A_prizesheet/` : 936 + 284 gribouillis 3D encre / pas encre (format stos), automatiques, tirés
  de la carte 2D des Chen, profondeur mesurée dans le CT (+7,5 niveaux de gris à d = 0…+1 voxel).
- `docs/preregistration.md` : plan daté (+ ajout de PHerc0841 daté, + addendum daté WiSE / courbe).
- `docs/report.md` : rapport complet. `docs/figures/` : images avant/après. `results/` : JSON bruts (scores,
  journaux, bootstrap). `docs/training_regions.json` : chaque zone du CT lue à l'entraînement, avec coordonnées.
- `kaggle/` : `train_846a.py` (préparation des données, entraînement, sélection, tests, images ; `POST_ONLY=1`
  pour tester la fin sur CPU), `eval_baseline.py` (base et v8b ; `RENDER=1` pour les images), `eval_checkpoints.py`.
- `tools/` : `stage_zarr.py` (copie seulement les blocs 128³ lisibles par l'entraîneur), `stos_minipkg.py`
  (paquet stos de villa `c7de81c8`), `make_replay.py`, `make_eval_points.py`, `make_render_points.py`,
  `eval_points.py` (AUC point et band-max comme Lift9), `compare_models.py` (bootstrap par blocs 64³),
  `render_maps.py`, `list_training_regions.py`, `lift_surface_labels.py`, `to_stos.py`.

## Résultats (AUC band-max ×100, intervalle 95 %)

| test | v8b | ft846a (u750) | wise05 (moyenne 0,5) |
|---|---:|---:|---:|
| PHerc0846B | 57,57 | 65,48 (+7,91 [+5,44 ; +10,40]) | 63,66 (+6,08 [+4,36 ; +7,77]) |
| PHerc0841 | 58,30 | 57,17 (−1,13 [−3,64 ; +1,45]) | 57,81 (−0,50 [−2,30 ; +1,41]) |
| PHerc1447 | 53,72 | 54,96 (+1,24 [−0,30 ; +2,75]) | 54,74 (+1,02 [−0,01 ; +2,09]) |

Conclusion : gain net sur le rouleau 846 seulement. Toutes les étapes (u250…u1500) sont 1,0 à 1,5 point sous v8b
sur 0841. Aucune lettre lisible hors de 846A sur les images. L'évaluateur retrouve les chiffres publiés par Lift9
à 0,1–0,2 point près.

## Kaggle (compte jonathan8520)

Jeux de données publics : `encre3d-eval-points` (pts_*.npz + SHA256SUMS), `encre3d-render-points` (rpts_*),
`encre3d-train-replay` (rappel stos niveau 2 + manifest), `encre3d-ft846a-checkpoints` (u250…u1500, `wise05`).
Privé : `encre3d-eval-outputs` (sorties point par point de tous les modèles, images de référence `refs/`, brouillons
Discord/formulaire `drafts/`). Téléchargement : `kaggle datasets download jonathan8520/encre3d-eval-outputs -p d
--unzip` (fichiers déjà dépliés par dossier ; si un `.tar` apparaît, `tar xf`).

Noyaux : `encre3d-train-846a` (v2 = la vraie session), `encre3d-eval-baseline` (v3 = images base/v8b ; les sorties
de v1/v2 ne sont plus téléchargeables, elles sont dans `encre3d-eval-outputs`), `encre3d-eval-ckpt-a`, `-b`.
`kaggle kernels output ID -p dir` ne rend que la dernière version.

Pour pousser un noyau : copier le script dans un dossier avec `kernel-metadata.json` (modèle :
`kaggle/kernel-metadata.example.json`, `enable_internet: true`, `machine_shape: NvidiaTeslaT4`). Kaggle ne passe pas
de variables d'environnement : changer les valeurs par défaut dans la copie (sed). `train_846a.py` contient
`@@REPO_COMMIT@@` à remplacer par le commit poussé ; les outils sont lus sur raw.githubusercontent à ce commit.

## Pièges connus

- 2 sessions GPU Kaggle en même temps au maximum ; 12 h par session ; quota GPU hebdomadaire d'environ 30 h
  (environ 15 h utilisées les 15 et 16/12).
- T4 : pas de bfloat16. Entraînement en float32 (12,8 s par mise à jour, lot de 16 en 4 parts, 13,7 Go sur 15,4).
  Évaluation en fp16. Préparation des données ≈ 3,5 min (19 Go, 207 s). Image d'un modèle sur les 4 rouleaux
  ≈ 60–85 min (v8b 61, base 70, ft846a 85 ; `results/*/render_results.json`).
- Tester la fin d'un script long en local sur CPU (`POST_ONLY=1`, petits jeux de points) avant de lancer 7 h.
- Commande en arrière-plan : 2 h maximum ; Monitor : 30 min, à réarmer.
- Images : réglages figés (`--metric band_max --smooth 1 --stretch 50 99.7`), références dans
  `encre3d-eval-outputs/refs`, `--mark-col 1025 --mark-col 1062` pour 846A.
- La forme des points 846B et 0841 vient de `tools/make_eval_points.py` ; les sources (maillages, étiquettes) se
  retéléchargent (S3 public, Hugging Face `vincentl065/herculaneum-ink-labels`, `YoussefMoNader/ink-8um-pherc1447-surfaces`).

## Antériorité connue

- Lift9 (andreBurnt/stos-9um-3d-ink) : affine stos à 9 µm avec des cartes 2D passées en 3D ; sa v12 a trouvé que
  ces cartes nuisent aux rouleaux inconnus. Banc PHerc0841 (PR villa #2877) et PHerc1447.
- vincentl065 : traits 3D à la main sur PHerc0846B depuis le 12/12/2026.
- Billet Substack « Both halves of PHerc. 846 give up their first letters » : les modèles d'encre saturent en
  moins d'une époque sur ce rouleau.
- Une analyse publique dit que le signal de 846A s'explique surtout par des espaces entre couches : à retrouver et
  à discuter (notre gain sur 846B, étiquettes à la main d'une autre personne, y répond en partie).

## Soumission de décembre

Publié : post #robots et formulaire envoyés par Jonathan ; correction de lignée publiée le 16/12 (post modifié,
2e réponse au formulaire marquée CORRECTION).

Textes Discord et formulaire : `handoff/submission_drafts.md` (version à jour ; la copie de
`encre3d-eval-outputs/drafts` est plus ancienne). Le message Discord commence par une ligne « AI disclosure: » et
se poste seulement dans #robots (règle du serveur, #rules, 29/07/2026). Jonathan poste et soumet lui-même.

Vérifié le 16/12 contre la page des prix : 6 champs du formulaire couverts ; avant/après sur plusieurs rouleaux ;
exemple d'usage des poids testé (CPU, 8 s pour 128³ : `stage_zarr.py --bbox` puis `stos.infer --out pred.npz`).
Poussés sur `main` le 16/12 avec l'accord de Jonathan (`3bfcd6e`, puis `b122f86` : rôle de Jonathan écrit dans
README, rapport et README des étiquettes). Jonathan a dirigé le projet et travaillé en parallèle : ne jamais écrire
que l'IA a tout fait seule ; ne jamais lui attribuer ce qu'il n'a pas fait (code, étiquettes, entraînement).
