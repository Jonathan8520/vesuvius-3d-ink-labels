# État (dernière mise à jour : 22/12/2026, session de reprise)

## Reprise du 22/12, après la session de l'idée 2 : à lire en tout premier

La section suivante (« Reprise : à lire en premier ») reste valable, avec ces changements.

- **Branche.** Cette session ne peut pousser que sur `claude/project-thread-4w4wrt`, partie de
  `claude/amazing-goodall-qvlbby` (`d639df8`). Pour réunir les deux : avance rapide, sans réécrire l'historique, si Jonathan le veut.
- **Point 1 fait.** Texte court et titre dans la dernière section de `submission_drafts.md`. Rien posté.
- **Point 2 fait.** Formulation corrigée partout, vérifiée sur S3 (journal d'`idee2_liste.md`). La fin
  de la phrase (« so, as far as the open data shows, it did not read PHerc0306B at 2 µm ») est appliquée à la demande
  de Jonathan dans `docs/result_idee2.md`.
- **Point 3, décision du 22/12 (Jonathan) :** « Poids de l'idée 2 : publie-les sur Kaggle, comme ft846a, en CC BY-NC 4.0 et
  pas en MIT (le MIT était une erreur, le CT est en CC BY-NC). Pas de Hugging Face. » Jeu public
  `jonathan8520/encre3d-idee2-checkpoints` : les deux poids, `plan.npz` (règle 10) et la fiche.
- **Point 4 fait** après la publication des poids (lien dans `submission_drafts.md`).
- **Point 5, prix 3D : arrêté par Jonathan le 22/12** (« ni A, ni B, ni C. On arrête cette piste, aucun GPU »). La
  recherche reste dans les fichiers du projet Claude de Jonathan, `prix3d/2026-12-22_pistes.md`. Règles relues le 22/12
  dans la source du site (villa `adbc99a`) et sur la page en ligne, identiques.
- **Progress Prizes de janvier : recherche d'une seule idée, sans calcul, réponse « rien de solide »** (22/12). Idées
  écartées et sources dans la section « Idées écartées » plus bas. Pause.
- **Kaggle depuis cet environnement.** Le jeton est un « Network secret » pour `api.kaggle.com` : invisible ici, ajouté
  par le proxy. La commande `kaggle` refuse un jeton factice ; passer par `kagglesdk` ou par l'API directement, avec une valeur
  factice `KGAT_` suivie de 32 zéros. Beaucoup de réponses 429 : espacer les
  essais. Les sorties de noyau sont servies par `www.kaggleusercontent.com` (autorisé le 22/12).
- **À ne pas oublier.** 10 des 13 volumes GP 2027 sont aussi éligibles à First Letters (tous sauf 0211, 0358 et 1447 ;
  `prizeEligibility.json` de villa, 22/12) : la règle « jamais d'étiquettes » s'y applique, même dans leurs deux tiers bas.

## Idées écartées le 22/12 pour les Progress Prizes de janvier (aucun calcul fait)

Conditions de Jonathan : une idée au plus, un gain visible en images sur plusieurs rouleaux, rien d'équivalent en public,
un test court avec règle d'arrêt. Recherche faite côté encre seulement, pas côté déroulage. Sources lues dans le texte des dépôts, aucune carte de 0306B ouverte.
`mc` = maximcoc/vesuvius-ink-readability (`13a7396`, `REPORT.md`), `kh` = khj1222/vesuvius-challenge (`07063f8`,
`README.md`), `gb` = greenbrettmichael/vesuvius-3d-ink (`e45daee`).

| Idée | Pourquoi elle est écartée |
|---|---|
| Rapprocher le spectre du scan de celui des scans d'entraînement | déjà testé : +0,005 F1 (`kh`, bras A) |
| Rendre l'image plus nette avant lecture (déconvolution, filtre inverse) | déjà testé : −0,001 AUC (`mc`, 31) ; filtre inverse déjà dans `gb`, effet neutre |
| Débruiter le scan | déjà testé : +0,000 à −0,026 (`mc`, 13) ; l'équipe débruite à la source (`vc_tomography`) |
| Enlever les artefacts en anneaux | mesure publique défavorable : pas d'excès d'anneaux (`mc`, 23) |
| Fusionner deux scans du même rouleau | deux scans comparables n'existent que pour quelques rouleaux déjà lus (0139, 0009B, Paris 4 ; liste S3 du 22/12, et `mc`, 8) |
| Choisir ou pondérer les lecteurs sans étiquettes | critère peu fiable : l'entropie baisse quand la qualité baisse (`kh`, bras B) ; des cartes fausses s'accordent entre elles (pscamillo/ink-or-hallucination) |
| Adapter un lecteur à un rouleau sans étiquettes | déjà testé, négatif ou au niveau du bruit (`kh`, C et D ; protonjls sur 1447) |
| Fusionner plusieurs surfaces de la même feuille | existe : deux surfaces mélangées dans `gb` et dans ozisautonomoussystems/vesuvius-rectoink-16 |
| Super-résolution de 9 à 2,4 µm avant lecture | existe : SuperOptimizer/mega (`sr4`) |

## Reprise : à lire en premier (22/12)

**Où on en est.** Idée 2 finie, résultat **négatif**, rien publié, rien sur `main`. Branche
`claude/amazing-goodall-qvlbby` (le dernier commit de cette session suit `a453464`). Journal complet de l'idée 2 :
`handoff/idee2_liste.md` (règles 1 à 10, amendements datés, journal jour par jour).

Chiffres 0306B w074 (AUC band-max ×100, 51 158 points, CPU fp32, `results/idee2/final/final_0306B.json`) : figé
86,10 ; adapté 79,35 ; témoin 80,82 ; argus-v3 79,18. Adapté − figé −6,75 [−8,70 ; −4,85] (négatif) ; adapté − témoin
−1,47 [−2,18 ; −0,82] ; adapté − argus-v3 +0,17 [−1,35 ; +1,60]. Au point (k = 0) : adapté − figé −0,64 [−3,49 ; +2,18].
Dev (barrière (c), `results/idee2/dev/gate_c.json`) : +0,28 [−1,17 ; +1,69] sur 0841, +2,95 [+2,02 ; +3,85] sur 1447.

**Demande de Jonathan du 22/12 (il la redonne à la nouvelle session ; l'essentiel ici, avec ce qu'il faut savoir).**
Ordre conseillé : point 2, puis point 3 (lien et sha256 dans les deux textes), commit et push, puis point 4 (lien
figé), puis point 1 (compter les caractères avec le lien réel), puis point 5.

1. Brouillon #robots (dernière section de `handoff/submission_drafts.md`, 2 331 caractères, ligne en gras comprise) :
   corps sous 1 950 caractères, ligne « AI disclosure » comprise, plus un titre de fil séparé de 100 caractères au
   plus (la ligne en gras sort du corps et devient le titre, à raccourcir : elle fait 132 caractères). Garder le
   résultat principal avec son intervalle, les deux secondaires et la mise en garde sur les étiquettes de w074.
   Compter avec `len()` en Python sur le texte exact, liens réels compris (lien de commit environ 121 caractères,
   lien HF environ 60) : il faut couper environ 550 caractères. Règle 7 : si un gain de dev reste dans le texte, il
   garde « not better than argus-v3 » ; jamais « independent evidence ». (R), fp16 et les comptes de (b) peuvent
   rester dans le texte long seulement (règle 10), renvoyé par le lien. Ligne AI disclosure : nommer le modèle qui
   écrit cette version. Deux relectures indépendantes du texte raccourci.
2. Remplacer « 0306B has no 2 µm scan » par « the open data has no 2 µm scan of PHerc0306B (only 8.64 µm volumes) »
   partout. Occurrences (22/12) : `docs/result_idee2.md` l. 187 ; `handoff/idee2_liste.md` l. 303 et 329 ;
   `handoff/idee1_liste.md` l. 126 (en français : « les données ouvertes n'ont aucun scan de PHerc0306B à 2 µm
   (seulement des volumes à 8,64 µm) »). `idee1_liste.md` et `idee2_liste.md` sont des listes pré-enregistrées :
   corriger, puis ajouter au journal une ligne datée (« 22/12 : formulation corrigée à la demande de Jonathan, sans
   effet sur la règle ni les résultats »). Vérifier le jour même en listant **seulement** le préfixe
   `PHerc0306B/volumes/` de `https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/` (list-type=2,
   delimiter=/) ; n'ouvrir ni le data browser ni les autres dossiers de 0306B (hygiène). Noter la liste et la date au
   journal. S'il n'existe qu'un volume, écrire « only an 8.64 µm volume » et le dire à Jonathan. Volume utilisé :
   `20250521133212-8.640um-1.2m-116keV-masked.zarr`. Avec la nouvelle formulation, la fin de la phrase (« so it cannot
   have read 0306B at 2 µm ») ne découle plus (l'équipe peut avoir des scans non publiés) : proposer à Jonathan, sans
   l'appliquer d'office, « so, as far as the open data shows, it did not read PHerc0306B at 2 µm ».
3. Publier sur Hugging Face les poids de l'adapté et du témoin, avec leurs sha256 (`handoff/idee2_data/train_sha.json` :
   adapté `8d575598…f28d7`, témoin `989d5b83…74af25`), comme le demande la règle 10, et mettre le lien dans le texte.
   - **Licence, à vérifier avant tout :** Jonathan demande MIT « comme reader-v3 ». Or le CT est en CC BY-NC 4.0 et nos
     poids précédents ont été publiés en CC BY-NC (`docs/report.md` l. 307) ; la licence de `domenicor046/reader-v2-labels`
     (nos étiquettes) n'est notée nulle part. Lire le jour même les fiches de `domenicor046/reader-v3` et de
     `domenicor046/reader-v2-labels`. Si MIT ne colle pas avec ces sources, montrer l'écart à Jonathan et le laisser
     choisir ; rien publier avant sa réponse.
   - **Action de Jonathan, à lui dire avant (« Si ça demande une action de ma part, dis-le-moi avant ») :** écrire à
     Jonathan et finir le tour, sans appeler `request_credential` avant sa réponse. Lui demander : le nom de son compte
     Hugging Face, un dépôt ou deux, leurs noms, publics ou non ; puis un jeton en écriture par le formulaire sécurisé
     (`request_credential`, hôte `huggingface.co`, jamais dans le chat), ou qu'il crée lui-même les dépôts. L'envoi de
     261 Mo peut aussi passer par les hôtes de stockage de HF (Xet ou LFS), peut-être bloqués par le réseau du
     conteneur : ce serait une 2e action de sa part (le dire d'avance). Seule la lecture de huggingface.co a été
     testée (22/12, réponse 200).
   - Poids : `kaggle kernels output jonathan8520/encre3d-idee2-train` (noyau COMPLETE, sorties gardées par Kaggle ;
     vérifier que `KAGGLE_API_TOKEN` existe sans l'afficher), fichiers `reader-v3-idee2-adapte.pth` et
     `reader-v3-idee2-temoin.pth` (261 Mo chacun) ; recontrôler les sha256.
   - Fiche HF : divulgation IA, résultat négatif et lien vers `docs/result_idee2.md` (lien figé du point 4), données et
     lignée, sha256, licence. Règle 10 : joindre aussi l'ordre des lots `plan.npz` (sha256 `106bbb07…`, dans
     `results/idee2/train/train_log.json` ; fichier dans le jeu privé Kaggle `jonathan8520/encre3d-idee2-data`) ou
     déclarer qu'il reste privé. Corriger `docs/result_idee2.md` l. 219 et 242 (« not public yet »).
4. Remplacer « (link to be fixed after Jonathan's review) » par le lien vers le commit final, après toutes les
   modifications : `https://github.com/Jonathan8520/vesuvius-3d-ink-labels/blob/<sha complet>/docs/result_idee2.md`
   (modèle : le lien de 1b dans `submission_drafts.md`), sur la branche, jamais `main` (le texte renvoie à `handoff/`,
   qui n'est jamais fusionné). Remettre ce lien dans la fiche HF. **Ne rien poster sur Discord** : envoyer à Jonathan
   le texte final et le titre.
5. Ensuite, **prix 3D** (150 000 $, échéance le 10/01/2027 à 23 h 59 heure du Pacifique). Recherche d'abord : règles
   à jour (pas de segmentation, tiers supérieur en z réservé, une seule zone de 2,5 mm de côté au plus par inférence,
   texte lisible dans au moins 5 régions réservées, versement partiel possible ; relire la page du prix le jour même,
   elle fait foi, et noter la date de lecture : `PLAN.md` date du 16/12 et parle de « 5 rouleaux » et de « 10 lettres »)
   et tout ce qui existe (ponts publics, Lift9, stos, fils Discord du prix). Tenir compte de notre résultat (reader-v3
   figé dans le pont était le meilleur bras sur 0306B : affiner le lecteur ne paie pas). Proposer 2 ou 3 pistes,
   chacune avec ses chances réalistes, son coût GPU et ce qui la distingue des ponts publics, et **les montrer à
   Jonathan avant tout calcul GPU**. Garder le détail des pistes hors du dépôt public tant qu'il n'a pas choisi : note
   privée sur amd-vm (`~/vesuvius-notes/`), pas le scratch (perdu quand le conteneur s'arrête).
   - **Hygiène 0306B et recherche :** les fils Discord et les README ou images des ponts publics peuvent montrer des
     cartes de 0306B (interdit : images du classement de jamiejmann, Discord 15/12, etc. ; liste complète dans
     `~/vesuvius-notes/2026-12-17_idee2.md` sur amd-vm). Le test de 0306B est consommé : demander d'abord à Jonathan
     s'il lève l'hygiène pour cette recherche. Sinon : lignée des ponts par leur code et leur texte, aucune image ni
     carte de 0306B ouverte. Discord : aucun accès prévu depuis la session ; demander à Jonathan de coller les fils
     utiles.

**Ce qui sert pour le prix 3D (acquis de l'idée 2).**
- Pont d'ericnyt (`ericnyt/vesuvius-3d-recto-stos` @`c322b77`, MIT) reproduit en CPU fp32 avec TTA forcée : 0,81121
  sur le banc PR #2877 de 0841 (publié 0,8117). Enveloppe : `handoff/checks/2026-12-17/run_pr2877_tta.py`.
- Outil de notation du pont aux points enregistrés : `tools/eval_bridge_points.py` (cubes 256 pas 192 sur grille
  globale, fusion par fragments à couverture exacte, `--resume-dir`, `--zmax` obligatoire, sha256 vérifié avant
  chargement) ; `kaggle/eval_idee2_dev.py` + `kaggle/make_dev_kernels.py` pour des noyaux Kaggle CPU en fragments ;
  analyse finale `tools/idee2_final.py` (deux calculs indépendants) ; bootstrap `tools/compare_models.py`.
- Ombilic sous une limite de z (CT seul) : `handoff/checks/2026-12-17/estimate_umbilicus_zmax.py`, fichiers dans
  `handoff/checks/2026-12-17/umbilicus/` (1447 : z < 16 198 ; 0306B).
- Points de test : 0841 (banc PR #2877), 1447 w058/w060 (z < 16 198), 0306B w074 (jeu privé Kaggle
  `jonathan8520/encre3d-0306b-points`). **0841, 1447 et maintenant 0306B ont tous été regardés** : aucun n'est plus un
  test vierge. L'hygiène 0306B (ne pas ouvrir les cartes ou prédictions des autres) reste en vigueur tant que
  Jonathan ne l'a pas levée.
- Lecture du résultat : sur 0306B, l'avance du figé vient surtout de la bande ±4 voxels (au point, écart non
  significatif) ; les étiquettes de w074 peuvent favoriser reader-v3 (hypothèse non testée). Épaisseur déclarée
  (idée 3) : ±5 voxels.

**Pièges pratiques appris (17-22/12).**
- Kaggle CPU : environ 386 s par cube 256³ (3 fois plus lent que ce conteneur, 120 à 160 s) ; 5 sessions CPU à la
  fois, 12 h maximum par session (un noyau a été coupé à 12 h) : découper en fragments.
- Le conteneur s'arrête quand la session est inactive : tout calcul long doit être reprenable (caches `--resume-dir`,
  `CUBE_CACHE`). Les rappels programmés (`send_later`) ne sont pas fiables (un est arrivé avec 45 h de retard).
- Mémoire (16 Go) : au plus 2 exports en parallèle, 1 évaluation 1447 locale à la fois. Tuiles LZW : installer
  `imagecodecs`. Téléchargements Kaggle limités en débit : réessayer en espaçant.
- GPU Kaggle utilisé pour l'idée 2 : environ 1 h 20 de T4 (deux affinages) + le contrôle fp16. Vérifier le quota
  hebdomadaire restant sur Kaggle avant de proposer un coût.

**Perdu avec le conteneur de cette session (scratch), et comment le refaire.** Sorties point par point (npz) des
fragments calculés dans le conteneur : 0306B adapté, témoin, argus-v3 fragment 1/2 ; 1447 figé fragment 2/3 ; un
fragment 1447 du témoin (journal, 21/12). Les fragments Kaggle restent téléchargeables (`kaggle kernels output
jonathan8520/encre3d-idee2-<dev|final>-...`). Les chiffres sont tous dans `results/idee2/` ; pour recalculer un
fragment local : `tools/eval_bridge_points.py --shard i/n` avec les arguments de `handoff/run/run_final_idee2_0306b.sh`
(ce script, en un seul fragment, exige le sha256 du maillage de Prodigle, dont la source n'est pas notée) ; environ
2 h par fragment 0306B dans le conteneur. Aussi perdus : clone d'ericnyt (refaire au commit `c322b77`), venv, caches de
cubes, poids (Kaggle, Hugging Face).

## 22/12 (idée 2), terminée : résultat négatif

- Barrière (c) passée (adapté − figé +0,28 sur 0841, +2,95 sur 1447) ; passage unique 0306B fait en CPU fp32 (choix de
  Jonathan) : adapté − figé = −6,75 [−8,70 ; −4,85], **négatif** ; adapté − témoin −1,47 [−2,18 ; −0,82] ; adapté −
  argus-v3 +0,17 [−1,35 ; +1,60]. 0306B est maintenant utilisé (plus un test mis de côté).
- Texte public `docs/result_idee2.md` et brouillon #robots (`handoff/submission_drafts.md`) relus deux fois, corrigés,
  **non publiés** : Jonathan décide. Rien sur `main`. La version corrigée n'a pas eu de troisième relecture.
- Restes possibles : lecteurs sur rendus de maillage (secondaire de la règle 6, non fait), poids non publiés (règle 10,
  demandé le 22/12), dossier du prix 3D avant le 10/01.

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
